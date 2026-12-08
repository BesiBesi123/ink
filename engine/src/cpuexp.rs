//! CPU expert engine for Qwen4 on the Ryzen 7 5700X3D: AVX2 integer dot products of IQ4_XS / Q4_K / Q5_K weight rows
//! against Q8_K-quantized activations (what ggml's CPU backend does, so results match the answer key), a fused
//! gate|up -> SiLU -> down per layer, and a pool of pinned spinning threads (one per physical core) so a layer's
//! experts start within a microsecond of the router's decision.
//!
//! Work split for one token and one layer (k experts): phase 1 spreads the k*(512+512) gate/up rows over the threads;
//! phase 2 gives each thread a slice of the 2048 output rows and walks the k experts' down rows for it, so the
//! weighted sum needs no reduction.

use crate::gguf::GType;
use crate::quants::KVALUES_IQ4NL;
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

// ------------------------------------------------------------------------------------------------ Q8_K activations

/// Activations in Q8_K form: per 256 values an f32 scale, 256 int8 values and 16 sums of 16 values.
pub struct Q8K {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
    pub bsums: Vec<i16>,
    /// IQ4_XS order: per 64 values [lo16(ib) lo16(ib+1) hi16(ib) hi16(ib+1)], and its absolute values
    pub qp: Vec<i8>,
    pub qpa: Vec<i8>,
}

impl Q8K {
    pub fn new(n: usize) -> Self {
        Q8K { d: vec![0.0; n / 256], q: vec![0; n], bsums: vec![0; n / 16], qp: vec![0; n], qpa: vec![0; n] }
    }
    /// ggml's quantize_row_q8_K_ref: the signed max sets iscale = -127/max.
    pub fn quantize(&mut self, x: &[f32]) {
        for (b, xb) in x.chunks_exact(256).enumerate() {
            let (mut amax, mut max) = (0f32, 0f32);
            for &v in xb {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            let qb = &mut self.q[b * 256..(b + 1) * 256];
            if amax == 0.0 {
                self.d[b] = 0.0;
                qb.iter_mut().for_each(|q| *q = 0);
                self.bsums[b * 16..(b + 1) * 16].iter_mut().for_each(|s| *s = 0);
                continue;
            }
            let iscale = -127.0 / max;
            for (q, &v) in qb.iter_mut().zip(xb) {
                *q = ((iscale * v).round() as i32).min(127) as i8;
            }
            for j in 0..16 {
                self.bsums[b * 16 + j] = qb[j * 16..(j + 1) * 16].iter().map(|&q| q as i16).sum();
            }
            self.d[b] = 1.0 / iscale;
        }
        for (src, (dp, da)) in self.q.chunks_exact(64).zip(self.qp.chunks_exact_mut(64).zip(self.qpa.chunks_exact_mut(64))) {
            for i in 0..16 {
                dp[i] = src[i];
                dp[16 + i] = src[32 + i];
                dp[32 + i] = src[16 + i];
                dp[48 + i] = src[48 + i];
            }
            for (a, &v) in da.iter_mut().zip(dp.iter()) {
                *a = v.unsigned_abs().min(127) as i8;
            }
        }
    }
}

#[inline(always)]
fn f16(b: &[u8]) -> f32 {
    // F16C
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([b[0], b[1]]) as i32))) }
}

/// Prefetch distance in bytes ahead of the weight stream (INKCPP_PF overrides, for tuning).
fn pf_dist() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("INKCPP_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(1024))
}

#[inline(always)]
unsafe fn pf(p: *const u8, bytes: usize) {
    let d = pf_dist();
    if d == 0 {
        return;
    }
    let mut o = 0;
    while o < bytes {
        _mm_prefetch(p.add(d + o) as *const i8, _MM_HINT_T0);
        o += 64;
    }
}

#[inline(always)]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

/// signed x signed int8, pairs summed and multiplied by the i16 scales `sc`, summed to i32 x 8.
#[inline(always)]
unsafe fn dot_i8_sc(x: __m256i, y: __m256i, sc: __m256i) -> __m256i {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), sc)
}

/// unsigned int8 (0..31) x signed int8, pairs summed, times the i16 scale `sc` -> i32 x 8.
#[inline(always)]
unsafe fn dot_u8_sc(x: __m256i, y: __m256i, sc: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(x, y), sc)
}

/// One IQ4_XS row (cols/256 super-blocks of 136 bytes) . Q8_K activations.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_iq4xs(w: &[u8], a: &Q8K) -> f32 {
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    for (ib, b) in w.chunks_exact(136).enumerate() {
        pf(b.as_ptr(), 136);
        let d = f16(b) * a.d[ib];
        let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
        let sl = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let qs = b.as_ptr().add(8);
        let ap = a.qp.as_ptr().add(ib * 256);
        let aa = a.qpa.as_ptr().add(ib * 256);
        let mut sumi = _mm256_setzero_si256();
        for p in 0..4 {
            // sub-blocks 2p and 2p+1, one per 128-bit lane; |a| carries the magnitude, a's sign moves onto the table value
            let q = _mm256_loadu_si256(qs.add(p * 32) as *const __m256i);
            let lo = _mm256_shuffle_epi8(table, _mm256_and_si256(q, m4));
            let hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
            let alo = _mm256_loadu_si256(ap.add(p * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(ap.add(p * 64 + 32) as *const __m256i);
            let blo = _mm256_loadu_si256(aa.add(p * 64) as *const __m256i);
            let bhi = _mm256_loadu_si256(aa.add(p * 64 + 32) as *const __m256i);
            let plo = _mm256_maddubs_epi16(blo, _mm256_sign_epi8(lo, alo));
            let phi = _mm256_maddubs_epi16(bhi, _mm256_sign_epi8(hi, ahi));
            let s0 = (((sl >> (8 * p)) & 0x0F) | (((sh >> (4 * p)) & 3) << 4)) as i16 - 32;
            let s1 = (((sl >> (8 * p + 4)) & 0x0F) | (((sh >> (4 * p + 2)) & 3) << 4)) as i16 - 32;
            let sc = _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_madd_epi16(plo, sc), _mm256_madd_epi16(phi, sc)));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps(acc)
}

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (i32, i32) {
    if j < 4 {
        ((q[j] & 63) as i32, (q[j + 4] & 63) as i32)
    } else {
        (((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)) as i32, ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i32)
    }
}

/// One Q4_K row . Q8_K activations.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4k(w: &[u8], a: &Q8K) -> f32 {
    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = 0f32;
    for (ib, b) in w.chunks_exact(144).enumerate() {
        pf(b.as_ptr(), 144);
        let (d, dmin) = (f16(&b[0..2]) * a.d[ib], f16(&b[2..4]) * a.d[ib]);
        let sc = &b[4..16];
        let qs = b.as_ptr().add(16);
        let ap = a.q.as_ptr().add(ib * 256);
        let bs = &a.bsums[ib * 16..ib * 16 + 16];
        let mut sumi = _mm256_setzero_si256();
        let mut summ = 0i32;
        for j in 0..4 {
            let (s1, m1) = scale_min_k4(2 * j, sc);
            let (s2, m2) = scale_min_k4(2 * j + 1, sc);
            let q = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
            let lo = _mm256_and_si256(q, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            let alo = _mm256_loadu_si256(ap.add(j * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(ap.add(j * 64 + 32) as *const __m256i);
            sumi = _mm256_add_epi32(sumi, dot_u8_sc(lo, alo, _mm256_set1_epi16(s1 as i16)));
            sumi = _mm256_add_epi32(sumi, dot_u8_sc(hi, ahi, _mm256_set1_epi16(s2 as i16)));
            summ += m1 * (bs[4 * j] as i32 + bs[4 * j + 1] as i32) + m2 * (bs[4 * j + 2] as i32 + bs[4 * j + 3] as i32);
        }
        acc += d * hsum_ps(_mm256_cvtepi32_ps(sumi)) - dmin * summ as f32;
    }
    acc
}

/// One Q5_K row . Q8_K activations.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q5k(w: &[u8], a: &Q8K) -> f32 {
    let m4 = _mm256_set1_epi8(0x0F);
    let m16 = _mm256_set1_epi8(0x10);
    let mut acc = 0f32;
    for (ib, b) in w.chunks_exact(176).enumerate() {
        pf(b.as_ptr(), 176);
        let (d, dmin) = (f16(&b[0..2]) * a.d[ib], f16(&b[2..4]) * a.d[ib]);
        let sc = &b[4..16];
        let qh = _mm256_loadu_si256(b.as_ptr().add(16) as *const __m256i);
        let qs = b.as_ptr().add(48);
        let ap = a.q.as_ptr().add(ib * 256);
        let bs = &a.bsums[ib * 16..ib * 16 + 16];
        let mut sumi = _mm256_setzero_si256();
        let mut summ = 0i32;
        for j in 0..4 {
            let (s1, m1) = scale_min_k4(2 * j, sc);
            let (s2, m2) = scale_min_k4(2 * j + 1, sc);
            let q = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
            let b1 = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
            let b2 = _mm256_set1_epi8((2u8 << (2 * j)) as i8);
            let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b1), b1), m16);
            let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b2), b2), m16);
            let lo = _mm256_or_si256(_mm256_and_si256(q, m4), h1);
            let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), h2);
            let alo = _mm256_loadu_si256(ap.add(j * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(ap.add(j * 64 + 32) as *const __m256i);
            sumi = _mm256_add_epi32(sumi, dot_u8_sc(lo, alo, _mm256_set1_epi16(s1 as i16)));
            sumi = _mm256_add_epi32(sumi, dot_u8_sc(hi, ahi, _mm256_set1_epi16(s2 as i16)));
            summ += m1 * (bs[4 * j] as i32 + bs[4 * j + 1] as i32) + m2 * (bs[4 * j + 2] as i32 + bs[4 * j + 3] as i32);
        }
        acc += d * hsum_ps(_mm256_cvtepi32_ps(sumi)) - dmin * summ as f32;
    }
    acc
}

pub type DotFn = unsafe fn(&[u8], &Q8K) -> f32;

unsafe fn touch(w: &[u8], _a: &Q8K) -> f32 {
    let mut s = 0u32;
    let mut i = 0;
    while i < w.len() {
        s = s.wrapping_add(*w.get_unchecked(i) as u32);
        i += 64;
    }
    s as f32 * 1e-30
}

pub fn dot_fn(ty: GType) -> DotFn {
    if std::env::var_os("INKCPP_TOUCH").is_some() {
        return touch;
    }
    match ty {
        GType::IQ4_XS => dot_iq4xs,
        GType::Q4_K => dot_q4k,
        GType::Q5_K => dot_q5k,
        t => panic!("no CPU expert kernel for {t:?}"),
    }
}

// ------------------------------------------------------------------------------------------------ thread pool

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn SetProcessWorkingSetSizeEx(h: isize, min: usize, max: usize, flags: u32) -> i32;
    fn GetProcessWorkingSetSizeEx(h: isize, min: *mut usize, max: *mut usize, flags: *mut u32) -> i32;
    fn VirtualLock(p: *const u8, n: usize) -> i32;
    fn GetLastError() -> u32;
    fn GetCurrentThread() -> isize;
    fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
    fn SetThreadPriority(h: isize, prio: i32) -> i32;
}

/// Logical CPU for pool thread t: INKCPP_PIN = even (2t, default) | odd (2t+1) | lin (t) | none.
fn cpu_of(t: usize, n: usize) -> Option<usize> {
    match std::env::var("INKCPP_PIN").as_deref() {
        Ok("none") => None,
        Ok("lin") => Some(t),
        Ok("odd") => Some(2 * t + 1),
        _ => Some(if n <= 8 { 2 * t } else { t }),
    }
}

fn pin(cpu: Option<usize>) {
    let Some(cpu) = cpu else { return };
    // SAFETY: plain Win32 calls on the current thread
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
        SetThreadPriority(GetCurrentThread(), 2); // THREAD_PRIORITY_HIGHEST
    }
}

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    n: usize,
    gen: AtomicUsize,
    done: AtomicUsize,
    job: UnsafeCell<Option<Job>>,
    quit: std::sync::atomic::AtomicBool,
}
// SAFETY: `job` is written by the caller of `run` before the generation bump (release) and read by workers after
// they observe it (acquire); `run` does not return until every worker finished with it.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// Spinning workers pinned one per physical core (logical CPUs 2i on this SMT box); the caller is worker 0.
pub struct Pool {
    sh: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Pool {
    pub fn new(n: usize) -> Self {
        let sh = Arc::new(Shared {
            n,
            gen: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            quit: Default::default(),
        });
        pin(cpu_of(0, n));
        let threads = (1..n)
            .map(|t| {
                let sh = sh.clone();
                std::thread::spawn(move || {
                    pin(cpu_of(t, n));
                    let mut seen = 0usize;
                    let mut idle = 0u32;
                    loop {
                        let g = sh.gen.load(Ordering::Acquire);
                        if g == seen {
                            if sh.quit.load(Ordering::Relaxed) {
                                return;
                            }
                            idle += 1;
                            if idle < 200_000 {
                                std::hint::spin_loop();
                            } else {
                                // long idle (between requests): stop burning a core
                                std::thread::sleep(std::time::Duration::from_micros(200));
                            }
                            continue;
                        }
                        idle = 0;
                        seen = g;
                        // SAFETY: see Shared
                        let job = unsafe { (*sh.job.get()).unwrap() };
                        unsafe { (*job)(t) };
                        sh.done.fetch_add(1, Ordering::AcqRel);
                    }
                })
            })
            .collect();
        Pool { sh, threads }
    }

    pub fn n(&self) -> usize {
        self.sh.n
    }

    /// Run `f(thread_index)` on every thread; returns when all are done.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        let sh = &self.sh;
        // SAFETY: the 'static is a lie the workers never act on past this call (we wait for all of them)
        let job: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) };
        unsafe { *sh.job.get() = Some(job) };
        sh.done.store(0, Ordering::Relaxed);
        sh.gen.fetch_add(1, Ordering::AcqRel);
        f(0);
        while sh.done.load(Ordering::Acquire) != sh.n - 1 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.quit.store(true, Ordering::Relaxed);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

// ------------------------------------------------------------------------------------------------ MoE layer

/// One layer's routed experts in memory: gate/up [n_exp][ff rows of n_embd], down [n_exp][n_embd rows of ff].
#[derive(Clone, Copy)]
pub struct ExpertMats<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub gu_ty: GType,
    pub dn_ty: GType,
    pub n_embd: usize,
    pub ff: usize,
    pub n_exp: usize,
}

/// Keep `buf` in RAM: grow the process working-set minimum by its size, then lock it (no privilege needed up to the
/// working-set minimum). Without this Windows trims the cold experts to the page file / compressed store and every
/// token pays page faults.
pub fn lock_ram(buf: &[u8]) -> bool {
    // SAFETY: Win32 calls on this process and a buffer we own
    unsafe {
        let h = GetCurrentProcess();
        let (mut mn, mut mx, mut fl) = (0usize, 0usize, 0u32);
        GetProcessWorkingSetSizeEx(h, &mut mn, &mut mx, &mut fl);
        let want = mn + buf.len() + (64 << 20);
        // QUOTA_LIMITS_HARDWS_MAX_DISABLE (0x8): no hard maximum
        if SetProcessWorkingSetSizeEx(h, want, mx.max(want + (256 << 20)), 0x8) == 0 {
            eprintln!("SetProcessWorkingSetSizeEx({} MB) failed: {}", want >> 20, GetLastError());
            return false;
        }
        if VirtualLock(buf.as_ptr(), buf.len()) == 0 {
            eprintln!("VirtualLock({} MB) failed: {}", buf.len() >> 20, GetLastError());
            return false;
        }
        true
    }
}

/// A layer's experts repacked for streaming: one contiguous unit per (expert, 256-slice of the hidden layer) holding
/// the slice's 256 gate rows, 256 up rows and the matching super-block of every down row.
pub struct Packed {
    pub data: Vec<u8>,
    pub unit: usize,
    pub gr: usize,
    pub dsb: usize,
    pub ns: usize,
    pub gu_ty: GType,
    pub dn_ty: GType,
    pub n_embd: usize,
    /// expert id -> slot in `data` (experts not packed here are None)
    pub slot: Vec<Option<usize>>,
}

impl Packed {
    /// Pack the experts `which` of `m` (all of them when None).
    pub fn new(m: &ExpertMats, which: Option<&[usize]>) -> Self {
        let (n, ff) = (m.n_embd, m.ff);
        let ns = ff / 256;
        let (gr, dr) = (m.gu_row(), m.dn_row());
        let dsb = dr / ns;
        let unit = 512 * gr + n * dsb;
        let list: Vec<usize> = which.map(|w| w.to_vec()).unwrap_or_else(|| (0..m.n_exp).collect());
        let mut data = vec![0u8; list.len() * ns * unit];
        let mut slot = vec![None; m.n_exp];
        for (si, &e) in list.iter().enumerate() {
            slot[e] = Some(si);
            for sl in 0..ns {
                let u = &mut data[(si * ns + sl) * unit..(si * ns + sl + 1) * unit];
                let g0 = (e * ff + sl * 256) * gr;
                u[..256 * gr].copy_from_slice(&m.gate[g0..g0 + 256 * gr]);
                u[256 * gr..512 * gr].copy_from_slice(&m.up[g0..g0 + 256 * gr]);
                for r in 0..n {
                    let o = (e * n + r) * dr + sl * dsb;
                    u[512 * gr + r * dsb..512 * gr + (r + 1) * dsb].copy_from_slice(&m.down[o..o + dsb]);
                }
            }
        }
        if std::env::var_os("INKCPP_NOLOCK").is_none() {
            lock_ram(&data);
        }
        Packed { data, unit, gr, dsb, ns, gu_ty: m.gu_ty, dn_ty: m.dn_ty, n_embd: n, slot }
    }
}

impl ExpertMats<'_> {
    fn gu_row(&self) -> usize {
        let (be, bb) = self.gu_ty.block().unwrap();
        self.n_embd / be as usize * bb as usize
    }
    fn dn_row(&self) -> usize {
        let (be, bb) = self.dn_ty.block().unwrap();
        self.ff / be as usize * bb as usize
    }
}

struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Per-thread scratch for one layer call (reused across calls).
struct ThreadScratch {
    gu: Vec<f32>, // 2 x 256: gate and up rows of the unit
    hq: Q8K,      // quantized silu(gate)*up of the unit (one Q8_K block)
    out: Vec<f32>, // partial output [n_embd]
    used: bool,
}

pub struct MoeScratch {
    xq: Q8K,
    th: Vec<UnsafeCell<ThreadScratch>>,
}
// SAFETY: thread t only touches th[t]
unsafe impl Sync for MoeScratch {}

impl MoeScratch {
    pub fn new(n_embd: usize, _ff: usize, threads: usize) -> Self {
        MoeScratch {
            xq: Q8K::new(n_embd),
            th: (0..threads)
                .map(|_| UnsafeCell::new(ThreadScratch { gu: vec![0.0; 512], hq: Q8K::new(256), out: vec![0.0; n_embd], used: false }))
                .collect(),
        }
    }
}

/// out = sum_e w_e * down_e(silu(gate_e x) * up_e x) for the given (expert, weight) pairs (all in `p`).
///
/// The work is cut into units of (expert, 256-wide slice of its hidden layer): a unit computes its 256 gate and up
/// rows, then that slice's contribution to every output row (one Q8_K block of each down row). Q8_K blocks are 256
/// wide, so this is exactly the unsliced math. Threads take contiguous runs of units, stream them without a barrier
/// (each unit is one contiguous block of memory), and keep partial outputs that are summed at the end.
/// INKCPP_MOEPROF: (calls, sum of slowest-thread busy ns, sum of wall ns)
pub static PROF: [std::sync::atomic::AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
pub static PROF_T: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
use std::sync::atomic::AtomicU64;

pub fn moe(pool: &Pool, p: &Packed, sel: &[(usize, f32)], x: &[f32], out: &mut [f32], s: &mut MoeScratch) {
    let (n, ns, gr, dsb) = (p.n_embd, p.ns, p.gr, p.dsb);
    assert!(s.th.len() >= pool.n());
    if sel.is_empty() {
        out.iter_mut().for_each(|v| *v = 0.0);
        return;
    }
    if std::env::var_os("INKCPP_MOE_FINE").is_some() {
        return moe_fine(pool, p, sel, x, out, s);
    }
    s.xq.quantize(x);
    let (fgu, fdn) = (dot_fn(p.gu_ty), dot_fn(p.dn_ty));
    let nt = pool.n();
    let units = sel.len() * ns;
    let prof = std::env::var_os("INKCPP_MOEPROF").is_some();
    let busy_max = AtomicU64::new(0);
    let w0 = std::time::Instant::now();
    {
        let xq = &s.xq;
        let th = SyncPtr(s.th.as_ptr() as *mut UnsafeCell<ThreadScratch>);
        pool.run(&|t| {
            let tb = std::time::Instant::now();
            let _g = Defer(|| {
                if prof {
                    let b = tb.elapsed().as_nanos() as u64;
                    busy_max.fetch_max(b, Ordering::Relaxed);
                    PROF_T[t].fetch_add(b, Ordering::Relaxed);
                }
            });
            // SAFETY: thread t owns th[t]
            let ts = unsafe { &mut *(*th.get().add(t)).get() };
            let tt = if std::env::var_os("INKCPP_REV").is_some() { nt - 1 - t } else { t };
            let (u0, u1) = (units * tt / nt, units * (tt + 1) / nt);
            ts.used = u1 > u0;
            if !ts.used {
                return;
            }
            ts.out.iter_mut().for_each(|v| *v = 0.0);
            for u in u0..u1 {
                let (e, sl) = (u / ns, u % ns);
                let (ex, w) = sel[e];
                let si = p.slot[ex].expect("expert not packed on the CPU");
                let blk = &p.data[(si * ns + sl) * p.unit..(si * ns + sl + 1) * p.unit];
                for r in 0..512 {
                    ts.gu[r] = unsafe { fgu(&blk[r * gr..(r + 1) * gr], xq) };
                }
                let mut h = [0f32; 256];
                for r in 0..256 {
                    let g = ts.gu[r];
                    h[r] = g / (1.0 + (-g).exp()) * ts.gu[256 + r];
                }
                ts.hq.quantize(&h);
                let dn = &blk[512 * gr..];
                for r in 0..n {
                    ts.out[r] += w * unsafe { fdn(&dn[r * dsb..(r + 1) * dsb], &ts.hq) };
                }
            }
        });
    }
    if prof {
        PROF[0].fetch_add(1, Ordering::Relaxed);
        PROF[1].fetch_add(busy_max.load(Ordering::Relaxed), Ordering::Relaxed);
        PROF[2].fetch_add(w0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    out.iter_mut().for_each(|v| *v = 0.0);
    for c in &s.th[..nt] {
        let ts = unsafe { &*c.get() };
        if ts.used {
            for (o, p) in out.iter_mut().zip(&ts.out) {
                *o += p;
            }
        }
    }
}

struct Defer<F: FnMut()>(F);
impl<F: FnMut()> Drop for Defer<F> {
    fn drop(&mut self) {
        (self.0)()
    }
}

// ------------------------------------------------------------------------------------------------ batched (prefill)

/// IQ4_XS row . several Q8_K activations: each super-block is decoded once and reused for every activation.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_iq4xs_n(w: &[u8], acts: &[&Q8K], out: &mut [f32]) {
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
    let m4 = _mm256_set1_epi8(0x0F);
    let n = acts.len();
    let mut acc = [_mm256_setzero_ps(); 16];
    for (ib, b) in w.chunks_exact(136).enumerate() {
        let d = f16(b);
        let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
        let sl = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let qs = b.as_ptr().add(8);
        let mut lo = [_mm256_setzero_si256(); 4];
        let mut hi = [_mm256_setzero_si256(); 4];
        let mut sc = [_mm256_setzero_si256(); 4];
        for p in 0..4 {
            let q = _mm256_loadu_si256(qs.add(p * 32) as *const __m256i);
            lo[p] = _mm256_shuffle_epi8(table, _mm256_and_si256(q, m4));
            hi[p] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
            let s0 = (((sl >> (8 * p)) & 0x0F) | (((sh >> (4 * p)) & 3) << 4)) as i16 - 32;
            let s1 = (((sl >> (8 * p + 4)) & 0x0F) | (((sh >> (4 * p + 2)) & 3) << 4)) as i16 - 32;
            sc[p] = _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
        }
        for (t, a) in acts.iter().enumerate() {
            let ap = a.qp.as_ptr().add(ib * 256);
            let aa = a.qpa.as_ptr().add(ib * 256);
            let mut sumi = _mm256_setzero_si256();
            for p in 0..4 {
                let alo = _mm256_loadu_si256(ap.add(p * 64) as *const __m256i);
                let ahi = _mm256_loadu_si256(ap.add(p * 64 + 32) as *const __m256i);
                let blo = _mm256_loadu_si256(aa.add(p * 64) as *const __m256i);
                let bhi = _mm256_loadu_si256(aa.add(p * 64 + 32) as *const __m256i);
                let plo = _mm256_maddubs_epi16(blo, _mm256_sign_epi8(lo[p], alo));
                let phi = _mm256_maddubs_epi16(bhi, _mm256_sign_epi8(hi[p], ahi));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_madd_epi16(plo, sc[p]), _mm256_madd_epi16(phi, sc[p])));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a.d[ib]), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for t in 0..n {
        out[t] = hsum_ps(acc[t]);
    }
}

/// Q4_K / Q5_K row . several Q8_K activations (`hb`: 5-bit, with the high-bit plane).
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_qk_n(w: &[u8], acts: &[&Q8K], out: &mut [f32], q5: bool) {
    let m4 = _mm256_set1_epi8(0x0F);
    let m16 = _mm256_set1_epi8(0x10);
    let n = acts.len();
    let mut acc = [0f32; 16];
    let bs = if q5 { 176 } else { 144 };
    for (ib, b) in w.chunks_exact(bs).enumerate() {
        let (dd, dmin) = (f16(&b[0..2]), f16(&b[2..4]));
        let scb = &b[4..16];
        let qs = b.as_ptr().add(if q5 { 48 } else { 16 });
        let qh = if q5 { _mm256_loadu_si256(b.as_ptr().add(16) as *const __m256i) } else { _mm256_setzero_si256() };
        let mut lo = [_mm256_setzero_si256(); 4];
        let mut hi = [_mm256_setzero_si256(); 4];
        let mut s1 = [0i16; 4];
        let mut s2 = [0i16; 4];
        let mut mm = [0i32; 8];
        for j in 0..4 {
            let (a1, b1) = scale_min_k4(2 * j, scb);
            let (a2, b2) = scale_min_k4(2 * j + 1, scb);
            s1[j] = a1 as i16;
            s2[j] = a2 as i16;
            mm[2 * j] = b1;
            mm[2 * j + 1] = b2;
            let q = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
            lo[j] = _mm256_and_si256(q, m4);
            hi[j] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            if q5 {
                let c1 = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
                let c2 = _mm256_set1_epi8((2u8 << (2 * j)) as i8);
                lo[j] = _mm256_or_si256(lo[j], _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, c1), c1), m16));
                hi[j] = _mm256_or_si256(hi[j], _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, c2), c2), m16));
            }
        }
        for (t, a) in acts.iter().enumerate() {
            let ap = a.q.as_ptr().add(ib * 256);
            let bsum = &a.bsums[ib * 16..ib * 16 + 16];
            let mut sumi = _mm256_setzero_si256();
            let mut summ = 0i32;
            for j in 0..4 {
                let alo = _mm256_loadu_si256(ap.add(j * 64) as *const __m256i);
                let ahi = _mm256_loadu_si256(ap.add(j * 64 + 32) as *const __m256i);
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(lo[j], alo), _mm256_set1_epi16(s1[j])));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(hi[j], ahi), _mm256_set1_epi16(s2[j])));
                summ += mm[2 * j] * (bsum[4 * j] as i32 + bsum[4 * j + 1] as i32) + mm[2 * j + 1] * (bsum[4 * j + 2] as i32 + bsum[4 * j + 3] as i32);
            }
            acc[t] += a.d[ib] * (dd * hsum_ps(_mm256_cvtepi32_ps(sumi)) - dmin * summ as f32);
        }
    }
    out[..n].copy_from_slice(&acc[..n]);
}

pub type DotNFn = unsafe fn(&[u8], &[&Q8K], &mut [f32]);
unsafe fn dot_q4k_n(w: &[u8], a: &[&Q8K], o: &mut [f32]) {
    dot_qk_n(w, a, o, false)
}
unsafe fn dot_q5k_n(w: &[u8], a: &[&Q8K], o: &mut [f32]) {
    dot_qk_n(w, a, o, true)
}
pub fn dot_n_fn(ty: GType) -> DotNFn {
    match ty {
        GType::IQ4_XS => dot_iq4xs_n,
        GType::Q4_K => dot_q4k_n,
        GType::Q5_K => dot_q5k_n,
        t => panic!("no batched CPU expert kernel for {t:?}"),
    }
}

/// Batched MoE for prefill: `x` [T][n] activations, `pairs` (token, expert, weight); out [T][n] (overwritten).
/// Units are (expert, 256-slice); a unit streams its block once and applies every row to all of the expert's
/// tokens (16 at a time), so the weights are read once per batch however many tokens share them.
/// The routed experts of `pairs` (token, expert, weight) for t tokens: out [t][n] (zero for tokens without pairs).
pub fn moe_batch(pool: &Pool, p: &Packed, x: &[f32], t: usize, pairs: &[(usize, usize, f32)], out: &mut [f32]) {
    let n = p.n_embd;
    let mut tmp = vec![0f32; t * n];
    let used = moe_batch_rows(pool, p, x, t, pairs, &mut tmp);
    out[..t * n].iter_mut().for_each(|v| *v = 0.0);
    for (j, &tok) in used.iter().enumerate() {
        out[tok * n..(tok + 1) * n].copy_from_slice(&tmp[j * n..(j + 1) * n]);
    }
}

/// The routed experts of `pairs` (token, expert, weight) for the tokens that have any: returns those tokens
/// (ascending); out row j (n floats) gets token used[j]'s weighted sum. Only those tokens are quantized and summed.
pub fn moe_batch_rows(pool: &Pool, p: &Packed, x: &[f32], t: usize, pairs: &[(usize, usize, f32)], out: &mut [f32]) -> Vec<usize> {
    let (n, ns, gr, dsb) = (p.n_embd, p.ns, p.gr, p.dsb);
    // the tokens with pairs, compact
    let mut row = vec![usize::MAX; t];
    for &(tok, _, _) in pairs {
        row[tok] = 0;
    }
    let mut used = vec![];
    for tok in 0..t {
        if row[tok] != usize::MAX {
            row[tok] = used.len();
            used.push(tok);
        }
    }
    let nu = used.len();
    if nu == 0 {
        return used;
    }
    // quantize each of them once
    let mut xq: Vec<Q8K> = (0..nu).map(|_| Q8K::new(n)).collect();
    {
        let xp = SyncPtr(xq.as_mut_ptr());
        let nt = pool.n();
        let used = &used;
        pool.run(&|th| {
            for i in (th..nu).step_by(nt) {
                // SAFETY: each token quantized by one thread
                unsafe { (*xp.get().add(i)).quantize(&x[used[i] * n..(used[i] + 1) * n]) };
            }
        });
    }
    // (compact token, weight) per expert
    let mut per: Vec<Vec<(usize, f32)>> = vec![vec![]; p.slot.len()];
    for &(tok, e, w) in pairs {
        per[e].push((row[tok], w));
    }
    let experts: Vec<usize> = (0..per.len()).filter(|&e| !per[e].is_empty()).collect();
    let units: Vec<(usize, usize)> = experts.iter().flat_map(|&e| (0..ns).map(move |s| (e, s))).collect();
    // cost-balanced split: a unit costs about (rows) * (1 + tokens/8)
    let cost: Vec<f64> = units.iter().map(|&(e, _)| 1.0 + per[e].len() as f64 / 4.0).collect();
    let total: f64 = cost.iter().sum();
    let nt = pool.n();
    let mut bounds = vec![0usize; nt + 1];
    {
        let mut acc = 0.0;
        let mut th = 1;
        for (i, c) in cost.iter().enumerate() {
            acc += c;
            while th < nt && acc >= total * th as f64 / nt as f64 {
                bounds[th] = i + 1;
                th += 1;
            }
        }
        for b in bounds.iter_mut().skip(th) {
            *b = units.len();
        }
        bounds[nt] = units.len();
    }
    let (fgu, fdn) = (dot_n_fn(p.gu_ty), dot_n_fn(p.dn_ty));
    let parts: Vec<std::sync::Mutex<Vec<f32>>> = (0..nt).map(|_| std::sync::Mutex::new(vec![])).collect();
    pool.run(&|th| {
        let mut part = vec![];
        let mut touched = false;
        let mut g = vec![0f32; 16];
        let mut u = vec![0f32; 16];
        let mut hq: Vec<Q8K> = (0..16).map(|_| Q8K::new(256)).collect();
        let mut hbuf = vec![0f32; 16 * 256];
        let mut d = vec![0f32; 16];
        // the down rows of a chunk land here [token j][row] first, then go to the tokens' rows in one streaming pass
        let mut loc = vec![0f32; 16 * n];
        for ui in bounds[th]..bounds[th + 1] {
            let (e, sl) = units[ui];
            let si = p.slot[e].expect("expert packed");
            let blk = &p.data[(si * ns + sl) * p.unit..(si * ns + sl + 1) * p.unit];
            for chunk in per[e].chunks(16) {
                let acts: Vec<&Q8K> = chunk.iter().map(|&(tok, _)| &xq[tok]).collect();
                let m = acts.len();
                for r in 0..256 {
                    unsafe {
                        fgu(&blk[r * gr..(r + 1) * gr], &acts, &mut g);
                        fgu(&blk[(256 + r) * gr..(257 + r) * gr], &acts, &mut u);
                    }
                    for j in 0..m {
                        hbuf[j * 256 + r] = g[j] / (1.0 + (-g[j]).exp()) * u[j];
                    }
                }
                for j in 0..m {
                    hq[j].quantize(&hbuf[j * 256..(j + 1) * 256]);
                }
                let hacts: Vec<&Q8K> = hq[..m].iter().collect();
                let dn = &blk[512 * gr..];
                for r in 0..n {
                    unsafe { fdn(&dn[r * dsb..(r + 1) * dsb], &hacts, &mut d) };
                    for j in 0..m {
                        loc[j * n + r] = d[j];
                    }
                }
                if !touched {
                    part = vec![0f32; nu * n];
                    touched = true;
                }
                for (j, &(tok, w)) in chunk.iter().enumerate() {
                    for (o, &v) in part[tok * n..(tok + 1) * n].iter_mut().zip(&loc[j * n..(j + 1) * n]) {
                        *o += w * v;
                    }
                }
            }
        }
        if touched {
            *parts[th].lock().unwrap() = part;
        }
    });
    // sum the threads' partials, the rows split over the pool
    let pv: Vec<Vec<f32>> = parts.into_iter().map(|m| m.into_inner().unwrap()).filter(|v| !v.is_empty()).collect();
    let o = SyncPtr(out.as_mut_ptr());
    let tot = nu * n;
    pool.run(&|th| {
        let (a, b) = (tot * th / nt, tot * (th + 1) / nt);
        // SAFETY: disjoint ranges per thread
        let dst = unsafe { std::slice::from_raw_parts_mut(o.get().add(a), b - a) };
        dst.iter_mut().for_each(|v| *v = 0.0);
        for p in &pv {
            for (x, &y) in dst.iter_mut().zip(&p[a..b]) {
                *x += y;
            }
        }
    });
    used
}


/// Few experts (fewer units than two per thread): every thread takes a share of all the gate/up rows, then, after
/// one barrier, a share of all the down rows, so all cores stream memory however few experts there are.
fn moe_fine(pool: &Pool, p: &Packed, sel: &[(usize, f32)], x: &[f32], out: &mut [f32], s: &mut MoeScratch) {
    let (n, ns, gr, dsb) = (p.n_embd, p.ns, p.gr, p.dsb);
    s.xq.quantize(x);
    let (fgu, fdn) = (dot_fn(p.gu_ty), dot_fn(p.dn_ty));
    let nt = pool.n();
    let k = sel.len();
    // phase 1: k experts x 2 slices x 512 (gate|up) rows
    let rows1 = k * ns * 512;
    let mut gu = vec![0f32; rows1];
    {
        let g = SyncPtr(gu.as_mut_ptr());
        let xq = &s.xq;
        pool.run(&|t| {
            for r in rows1 * t / nt..rows1 * (t + 1) / nt {
                let (u, ri) = (r / 512, r % 512);
                let (e, sl) = (u / ns, u % ns);
                let si = p.slot[sel[e].0].expect("expert packed");
                let blk = &p.data[(si * ns + sl) * p.unit..(si * ns + sl + 1) * p.unit];
                // SAFETY: each row written by one thread
                unsafe { *g.get().add(r) = fgu(&blk[ri * gr..(ri + 1) * gr], xq) };
            }
        });
    }
    // h per (expert, slice), quantized as one Q8_K block each
    let mut hq: Vec<Q8K> = Vec::with_capacity(k * ns);
    for u in 0..k * ns {
        let mut h = [0f32; 256];
        for r in 0..256 {
            let gv = gu[u * 512 + r];
            h[r] = gv / (1.0 + (-gv).exp()) * gu[u * 512 + 256 + r];
        }
        let mut q = Q8K::new(256);
        q.quantize(&h);
        hq.push(q);
    }
    // phase 2: output rows split over the threads, each summing all units for its rows
    {
        let o = SyncPtr(out.as_mut_ptr());
        let hq = &hq;
        pool.run(&|t| {
            for r in n * t / nt..n * (t + 1) / nt {
                let mut acc = 0f32;
                for u in 0..k * ns {
                    let (e, sl) = (u / ns, u % ns);
                    let si = p.slot[sel[e].0].unwrap();
                    let blk = &p.data[(si * ns + sl) * p.unit..(si * ns + sl + 1) * p.unit];
                    let dn = &blk[512 * gr..];
                    acc += sel[e].1 * unsafe { fdn(&dn[r * dsb..(r + 1) * dsb], &hq[u]) };
                }
                unsafe { *o.get().add(r) = acc };
            }
        });
    }
}


// ------------------------------------------------------------------------------------------------ L3 prefetch

/// Router logits for `x` on the CPU: `w` [e][n] f32, out [e]; rows split over the pool.
pub fn router_logits(pool: &Pool, w: &[f32], x: &[f32], out: &mut [f32]) {
    let n = x.len();
    let e = out.len();
    let nt = pool.n();
    let o = SyncPtr(out.as_mut_ptr());
    pool.run(&|t| {
        for r in e * t / nt..e * (t + 1) / nt {
            let row = &w[r * n..(r + 1) * n];
            let v = unsafe { dot_f32(row, x) };
            // SAFETY: each row written by one thread
            unsafe { *o.get().add(r) = v };
        }
    });
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [_mm256_setzero_ps(); 4];
    let n = a.len() / 32 * 32;
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    while i < n {
        for j in 0..4 {
            acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8 * j)), _mm256_loadu_ps(pb.add(i + 8 * j)), acc[j]);
        }
        i += 32;
    }
    let mut s = hsum_ps(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
    for k in n..a.len() {
        s += a[k] * b[k];
    }
    s
}

pub static PF_WORKERS: AtomicUsize = AtomicUsize::new(7);

/// Pull the packed blocks of `experts` (most likely first) into the caches with workers 1.. while worker 0 runs
/// `wait` (it returns when the real routing is known); workers stop at the next 16 KB piece once it has. Returns the
/// bytes touched.
pub fn prefetch(pool: &Pool, p: &Packed, experts: &[usize], wait: &(dyn Fn() + Sync)) -> usize {
    let stop = std::sync::atomic::AtomicBool::new(false);
    let touched = AtomicUsize::new(0);
    let nt = pool.n();
    let per = p.ns * p.unit;
    const PIECE: usize = 16384;
    pool.run(&|t| {
        if t == 0 {
            wait();
            stop.store(true, Ordering::Release);
            return;
        }
        let mut acc = 0u64;
        let mut done = 0usize;
        let nw = PF_WORKERS.load(Ordering::Relaxed).min(nt - 1);
        if t > nw {
            return;
        }
        let nt = nw + 1;
        'outer: for &e in experts {
            let Some(si) = p.slot[e] else { continue };
            let blk = &p.data[si * per..(si + 1) * per];
            // this worker's share of the expert, in pieces
            let (b0, b1) = (per * (t - 1) / (nt - 1), per * t / (nt - 1));
            let mut o = b0;
            while o < b1 {
                if stop.load(Ordering::Relaxed) {
                    break 'outer;
                }
                let end = (o + PIECE).min(b1);
                let mut q = o & !63;
                while q < end {
                    acc ^= unsafe { std::ptr::read_volatile(blk.as_ptr().add(q) as *const u64) };
                    q += 64;
                }
                done += end - o;
                o = end;
            }
        }
        std::hint::black_box(acc);
        touched.fetch_add(done, Ordering::Relaxed);
    });
    touched.load(Ordering::Relaxed)
}
