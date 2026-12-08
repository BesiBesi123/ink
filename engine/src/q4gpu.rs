//! Qwen4 hybrid engine for this box: every dense weight, the caches and the recurrent states on the RTX 4060; the
//! routed experts in RAM on the CPU expert engine (cpuexp.rs), the hottest ones also on the GPU. One decode step is
//! one token through 40 layers; the GPU stops once per layer to hand the router's choice and the MoE input to the CPU,
//! and runs its own experts and the shared expert while the CPU works. Same math as qwen4.rs (the reference).

use crate::cpuexp::{self, ExpertMats, MoeScratch, Packed, Pool};
use crate::gguf::{GType, Gguf};
use crate::qwen4::Qwen4;
use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PinnedHostSlice, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::collections::HashMap;
use std::sync::Arc;

const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4.cubin"));
const KERNELS: &[&str] = &[
    "attn_part_v", "attn_reduce_v", "attn_tile_d", "attn_tile_v", "attn_reduce_t", "attn_reduce_tv", "mtp_cat", "topk1", "topk2", "stage_out", "m16x_iq4_xs", "m16x_q4_k", "m16x_q5_k", "mxgu_iq4_xs", "mxgu_q5_k", "mxdn_q4_k", "mxdn_q5_k",
    "g_r8", "g_f32", "g_bf16", "g_q4_k", "g_q5_k", "g_q6_k", "g_iq4_xs", "pair_sort", "xgu_iq4_xs", "xgu_q5_k",
    "xswiglu", "xdn_q4_k", "xdn_q5_k", "egu_iq4_xs", "egu_q5_k", "edn_q4_k", "edn_q5_k", "gdn_conv_seq", "gdn_step_seq", "gdn_out_seq", "attn_prep_seq",
    "tg128_r8", "tg128_bf16", "tg128_q4_k", "tg128_q5_k", "tg128_q6_k", "tg128_iq4_xs", "tg64_r8", "tg64_bf16", "tg64_q4_k",
    "tg64_q5_k", "tg64_q6_k", "tg64_iq4_xs", "tgu_iq4_xs", "tgu_q5_k", "tdn_q4_k", "tdn_q5_k", "gdn_prep", "gdn_scan1", "gdn_scan2", "gdn_scan4", "gdn_scan_s", "attn_tc", "exp_ptrs", "add_rows",
    "idx_store_seq", "idx_q_seq", "idx_score_seq", "idx_select_seq", "attn_seq", "ple_conv_seq",
    "m16_r8", "m16_f32", "m16_bf16", "m16_q4_k", "m16_q5_k", "m16_q6_k", "m16_iq4_xs",
    "m16b_r8", "m16b_f32", "m16b_bf16", "m16b_q4_k", "m16b_q5_k", "m16b_q6_k", "m16b_iq4_xs",
    "m16b_r8_2", "m16b_f32_2", "m16b_bf16_2", "m16b_q4_k_2", "m16b_q5_k_2", "m16b_q6_k_2", "m16b_iq4_xs_2",
    "mv_f32", "mv_bf16", "mv_q8_0", "mv_f16", "mv_q5_k", "mv_q6_k", "mv_iq4_xs", "mv_q4_k", "mvx_iq4_xs", "mvx_q4_k",
    "mvx_q5_k", "swiglu_pairs", "moe_sum", "rms_groups", "hc_norm", "hc_lo", "hc_pre", "hc_post", "hc_init", "copy_f32",
    "add_f32", "router", "shared_add", "swiglu", "gdn_conv", "gdn_step", "gdn_out", "attn_prep", "attn_part",
    "attn_reduce", "idx_store", "idx_q", "idx_score", "idx_select", "ple_gate", "ple_conv", "topk_logits",
];
/// How a prefill runs the routed experts the GPU does not cache (see Q4Gpu::plan_split).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PMode {
    Cpu,
    Split,
    Gpu,
}
/// split-plan model: CPU seconds per (layer, expert) touched (its weights from RAM), PCIe bytes per second, GPU
/// seconds per token outside the routed experts and with them, a GPU workspace's setup
const CPU_EXPERT_S: f64 = 80e-6;
const PCIE_BPS: f64 = 6.0e9;
const GPU_OTHER_S: f64 = 0.40e-3;
const GPU_ALL_S: f64 = 0.65e-3;
const WS_SETUP_S: f64 = 0.25;

/// Tensor-core prefill GEMMs (bf16 operands, f32 accumulation); INKCPP_NOTC=1 keeps the f32 kernels.
fn tc() -> bool {
    static TC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TC.get_or_init(|| std::env::var_os("INKCPP_NOTC").is_none())
}
const CH: usize = 128; // keys per attention chunk (cuda/qwen4.cu)
const CK: usize = 32; // keys per tile of the tiled decode/verify attention (cuda/qwen4.cu)
const TCH_MAX: usize = 128; // tile partials per head the workspace holds (QSA keeps 2048 + a block of tail)
const BOUNCE: usize = 64 << 20;
const MTP_CHUNK: usize = 256;
const SMALL_ROWS: usize = 512; // the standing workspace's token rows
/// most tokens one verify pass takes (the sampled one + up to VMAX - 1 drafts)
pub const VMAX: usize = 4;
const RING: usize = 64; // trunk residuals kept for the MTP
const RING_FEED: usize = 24; // at most this many missed pairs are fed when the MTP resumes
/// resident MTP experts (INKCPP_MTP_SLOTS), CPU drafts counted before they are chosen, drafts between rebuilds
const MTP_SLOTS: usize = 0;
const MTP_WARM: usize = 256;
const MTP_REFRESH: usize = 4096;
const MTP_SAMPLE: usize = 8;
const DRAFT_V: usize = 100_000; // draft head: token ids below this ...
const SPECIAL_FROM: usize = 248_000; // ... and from here (the special tokens)
const MTP_HIST: usize = 4096; // prompt pairs the MTP is fed (its QSA attention keeps 2048 tokens) // pairs per MTP batch (bounds the mcat workspace) // pinned bounce buffer for streaming experts in prefill

/// What the expert copy thread needs (raw pointers: the buffers outlive the thread scope).
struct Copier<'a> {
    ctx: Arc<CudaContext>,
    copy: Arc<CudaStream>,
    stages: [D; 2],
    bounce: [(usize, usize); 2],
    layers: Vec<&'a [u8]>,
    /// per layer, the byte ranges to stream (the experts the GPU cache does not hold)
    runs: Vec<Vec<(usize, usize)>>,
}
// SAFETY: the bounce buffers are only touched by the copy thread while it runs; CUDA handles are thread-safe
unsafe impl Send for Copier<'_> {}

impl Copier<'_> {
    /// For each (layer, event the stage must wait for): stream the layer's packed experts through the two pinned
    /// bounce buffers into VRAM stage layer % 2; send back an event recorded after its last chunk.
    fn run(self, jobs: std::sync::mpsc::Receiver<(usize, Option<cudarc::driver::CudaEvent>)>, done: std::sync::mpsc::Sender<cudarc::driver::CudaEvent>) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let mut slot_ev: [Option<cudarc::driver::CudaEvent>; 2] = [None, None];
        let mut c = 0usize;
        for (il, wait) in jobs {
            if let Some(ev) = wait {
                self.copy.wait(&ev)?;
            }
            let data = self.layers[il];
            let dst = self.stages[il % 2];
            let pieces: Vec<(usize, &[u8])> = self.runs[il]
                .iter()
                .flat_map(|&(o, len)| data[o..o + len].chunks(BOUNCE).enumerate().map(move |(i, ch)| (o + i * BOUNCE, ch)))
                .collect();
            for (off, chunk) in pieces {
                let sl = c % 2;
                c += 1;
                if let Some(ev) = slot_ev[sl].take() {
                    ev.synchronize()?;
                }
                // SAFETY: pinned buffer of BOUNCE bytes owned by the engine, only used here
                let buf = unsafe { std::slice::from_raw_parts_mut(self.bounce[sl].0 as *mut u8, chunk.len()) };
                // 4 threads fill the pinned buffer (one thread manages ~6 GB/s, PCIe takes ~13)
                let q = chunk.len().div_ceil(4).next_multiple_of(4096);
                std::thread::scope(|ts| {
                    for (d, src) in buf.chunks_mut(q).zip(chunk.chunks(q)) {
                        ts.spawn(move || d.copy_from_slice(src));
                    }
                });
                unsafe { cudarc::driver::result::memcpy_htod_async(dst + off as u64, &buf[..], self.copy.cu_stream()) }?;
                slot_ev[sl] = Some(self.copy.record_event(None)?);
            }
            if done.send(self.copy.record_event(None)?).is_err() {
                break;
            }
        }
        Ok(())
    }
}

fn pin_mapped(ctx: &Arc<CudaContext>, len: usize) -> Result<Pinned<f32>> {
    let mut p = unsafe { ctx.alloc_pinned_with_flags::<f32>(len, 0x02) }?; // CU_MEMHOSTALLOC_DEVICEMAP
    let ptr = p.as_mut_ptr()?;
    let mut dev = 0u64;
    let r = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut dev, ptr as *mut _, 0) };
    if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        bail!("cuMemHostGetDevicePointer: {r:?}");
    }
    Ok(Pinned { _p: p, ptr, len, dev })
}

fn pin_u8(ctx: &Arc<CudaContext>, len: usize) -> Result<Pinned<u8>> {
    let mut p = unsafe { ctx.alloc_pinned_with_flags::<u8>(len, 0) }?;
    let ptr = p.as_mut_ptr()?;
    Ok(Pinned { _p: p, ptr, len, dev: 0 })
}

#[derive(Clone, Copy)]
enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}
impl A {
    fn raw(self) -> u64 {
        match self {
            A::P(v) => v,
            A::I(v) => v as u32 as u64,
            A::L(v) => v as u64,
            A::F(v) => v.to_bits() as u64,
        }
    }
}
type D = u64;

/// A weight matrix in VRAM, in its GGUF format.
struct DW {
    buf: CudaSlice<u8>,
    ty: GType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    /// byte offset of the f16 scale table (repacked Q8_0)
    sofs: usize,
}

/// Repack a GGUF matrix for the GPU's 16-value lanes: Q8_0 -> int8 rows + f16 scale table, Q6_K padded to 224-byte
/// super-blocks, IQ4_XS to 144; everything else as stored. Returns (bytes, row_bytes, scale offset).
fn repack(ty: GType, d: &[u8], rows: usize, cols: usize) -> (Vec<u8>, usize, usize) {
    let rb = d.len() / rows;
    match ty {
        GType::Q8_0 => {
            let nb = cols / 32;
            let mut out = vec![0u8; rows * cols + rows * nb * 2];
            let (q, sc) = out.split_at_mut(rows * cols);
            for r in 0..rows {
                for b in 0..nb {
                    let blk = &d[r * rb + b * 34..r * rb + b * 34 + 34];
                    sc[(r * nb + b) * 2..(r * nb + b) * 2 + 2].copy_from_slice(&blk[..2]);
                    q[r * cols + b * 32..r * cols + b * 32 + 32].copy_from_slice(&blk[2..]);
                }
            }
            (out, cols, rows * cols)
        }
        GType::Q6_K | GType::IQ4_XS => {
            let (src, dst) = if ty == GType::Q6_K { (210, 224) } else { (136, 144) };
            let nb = cols / 256;
            let mut out = vec![0u8; rows * nb * dst];
            for r in 0..rows {
                for b in 0..nb {
                    out[(r * nb + b) * dst..(r * nb + b) * dst + src].copy_from_slice(&d[r * rb + b * src..r * rb + (b + 1) * src]);
                }
            }
            (out, nb * dst, 0)
        }
        _ => (d.to_vec(), rb, 0),
    }
}

struct GHc {
    norm: CudaSlice<f32>,
    down: DW,
    up: DW,
    lr: usize,
    inject: usize, // hc when the down matrix carries the inject rows, else 0
}

enum GMix {
    Gdn { qkvz: DW, ba: DW, conv: CudaSlice<f32>, dt: CudaSlice<f32>, a: CudaSlice<f32>, norm: CudaSlice<f32>, out: DW },
    Attn { q: DW, k: DW, v: DW, o: DW, qn: CudaSlice<f32>, kn: CudaSlice<f32>, iq: DW, ik: DW, iqn: CudaSlice<f32>, ikn: CudaSlice<f32> },
}

struct GPle {
    key: DW,
    value: DW,
    nk: CudaSlice<f32>,
    nq: CudaSlice<f32>,
    nc: CudaSlice<f32>,
    conv: CudaSlice<f32>,
}

struct GLayer {
    hc_attn: GHc,
    hc_ffn: GHc,
    mix: GMix,
    ple: Option<GPle>,
    router: DW,
    /// the router on the host too: the CPU guesses the next layer's experts to prefetch them into L3
    router_h: Vec<f32>,
    sh_gi: CudaSlice<f32>,
    sh_gate: DW,
    sh_up: DW,
    sh_down: DW,
    cpu: Packed,
    /// expert id -> GPU slot (-1 = CPU only), on the device and on the host
    /// its row of the engine's map table (Q4Gpu::maps_d)
    map_d: D,
    map_h: std::cell::RefCell<Vec<i32>>,
    cache: std::cell::RefCell<Option<ExpCache>>,
}

/// A layer's expert cache in VRAM: `c` slots, each one expert's two packed units (gate/up rows + down blocks), the
/// same bytes as the CPU engine holds. Decayed routing counts pick what stays; at most one swap per token.
struct ExpCache {
    buf: VmBuf,
    slot_e: Vec<i32>,
    score: Vec<f32>,
    /// uploads in flight: (slot, expert, done)
    pending: Vec<(usize, usize, cudarc::driver::CudaEvent)>,
    /// (slot, expert) a background refill is uploading (the slot stays empty until its upload is handed over)
    refill: Vec<(usize, usize)>,
    dirty: bool,
}

/// A background refill of the expert cache after a GPU prefill gave its VRAM back (see grow_cache_bg).
struct RefillJob {
    stop: Arc<std::sync::atomic::AtomicBool>,
    rx: std::sync::mpsc::Receiver<(usize, usize, usize, cudarc::driver::CudaEvent)>,
    h: Option<std::thread::JoinHandle<Result<()>>>,
}

/// The refill thread: each expert copied into a pinned bounce buffer, uploaded on the uploader's stream, and handed
/// over (layer, slot, expert, done) for cache_activate. jobs: (layer, slot, expert, host address, bytes, device dst).
fn refill_run(
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    bounce: [(usize, usize); 2],
    jobs: Vec<(usize, usize, usize, usize, usize, u64)>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    tx: std::sync::mpsc::Sender<(usize, usize, usize, cudarc::driver::CudaEvent)>,
) -> Result<()> {
    ctx.bind_to_thread()?;
    let mut bev: [Option<cudarc::driver::CudaEvent>; 2] = [None, None];
    let (mut b, mut off) = (0usize, 0usize);
    for (il, slot, e, src, len, dst) in jobs {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        if off + len > bounce[b].1 {
            b ^= 1;
            off = 0;
            if let Some(ev) = bev[b].take() {
                ev.synchronize()?;
            }
        }
        // SAFETY: the engine's pinned bounce buffer (no prefill runs while the refill does) and its packed experts
        let buf = unsafe { std::slice::from_raw_parts_mut((bounce[b].0 + off) as *mut u8, len) };
        buf.copy_from_slice(unsafe { std::slice::from_raw_parts(src as *const u8, len) });
        unsafe { cudarc::driver::result::memcpy_htod_async(dst, &buf[..], stream.cu_stream()) }?;
        let ev = stream.record_event(None)?;
        bev[b] = Some(stream.record_event(None)?);
        off += len;
        if tx.send((il, slot, e, ev)).is_err() {
            break;
        }
    }
    Ok(())
}

const UP_RING: usize = 48;
const CACHE_DECAY: f32 = 0.98;
const CACHE_HYST: f32 = 1.2;

/// Decode-time expert uploads: their own stream and a ring of pinned buffers.
struct Uploader {
    stream: Arc<CudaStream>,
    ring: Vec<Pinned<u8>>,
    next: std::cell::Cell<usize>,
    ev: std::cell::RefCell<Vec<Option<cudarc::driver::CudaEvent>>>,
}

/// Per-sequence device state.
struct LState {
    hist: Option<CudaSlice<f32>>,      // GDN conv history [3][ch]
    m: Option<CudaSlice<f32>>,         // GDN state [nvh][ds][ds]
    kc: Option<CudaSlice<u8>>,         // attention q8 [cap][nkv][hd] int8
    vc: Option<CudaSlice<u8>>,
    ks: Option<CudaSlice<u16>>,        // f16 scale per 32 values [cap][nkv][hd/32]
    vs: Option<CudaSlice<u16>>,
    kraw: Option<CudaSlice<u16>>,      // indexer raw keys [cap][d] f16
    pool: Option<CudaSlice<u16>>,      // pooled keys [cap/kp][d] f16
}

struct Shape {
    sparse: bool,
    nv_grid: usize,
    k: usize,
}

pub struct Seq {
    pub toks: Vec<u32>,
    mtp: Option<MtpSeq>,
    /// state after the first token of a verify batch (rollback of a rejected draft): GDN state, conv history, PLE
    snap_m: Vec<Option<CudaSlice<f32>>>,
    snap_h: Vec<Option<CudaSlice<f32>>>,
    ple_snap: CudaSlice<f32>,
    /// trunk residual (hc-wide) of the last position fed: the MTP's h for the next pair
    hlast: CudaSlice<f32>,
    /// the trunk residuals of the last RING positions (slot pos % RING) and the position each slot holds: the MTP
    /// catches up from here after positions decoded without it
    hring: CudaSlice<f32>,
    ring_pos: Vec<usize>,
    /// an accepted draft whose MTP pair (h from verify row 0, the draft) is still to be fed with the next one
    mtp_pending: Option<u32>,
    /// the MTP only needs recent history (its attention keeps 2048 tokens): prompt pairs before this are skipped
    mtp_from: usize,
    /// KV capacity allocated (tokens) and the engine epoch the graphs were built in
    kcap: usize,
    epoch: u64,
    graphs: HashMap<(bool, usize, usize), Vec<cudarc::driver::CudaGraph>>,
    vgraphs: HashMap<(usize, bool, usize, usize), Vec<cudarc::driver::CudaGraph>>,
    layers: Vec<LState>,
    ple_hist: CudaSlice<f32>,
    kpos: CudaSlice<i32>, // position of each cache entry
}

struct Pinned<T> {
    _p: PinnedHostSlice<T>,
    ptr: *mut T,
    len: usize,
    /// device address of the buffer when it is mapped (zero-copy), else 0
    dev: u64,
}
impl<T> Pinned<T> {
    fn s(&self) -> &mut [T] {
        // SAFETY: page-locked buffer owned by self, used from one thread
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// Fixed device scratch (decode, one token).
struct Bufs {
    res: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    li: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    cur: CudaSlice<f32>,
    out: CudaSlice<f32>,
    big: CudaSlice<f32>,  // 12288: qkvz / q_full
    ba: CudaSlice<f32>,
    c: CudaSlice<f32>,
    o: CudaSlice<f32>,
    kraw: CudaSlice<f32>,
    vraw: CudaSlice<f32>,
    q: CudaSlice<f32>,
    gatt: CudaSlice<f32>,
    pm: CudaSlice<f32>,
    pl: CudaSlice<f32>,
    pacc: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    rl: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    wts: CudaSlice<f32>,
    gu: CudaSlice<f32>,
    h: CudaSlice<f32>,
    yd: CudaSlice<f32>,
    cpu_res: CudaSlice<f32>,
    sg: CudaSlice<f32>,
    su: CudaSlice<f32>,
    sa: CudaSlice<f32>,
    sh: CudaSlice<f32>,
    iqv: CudaSlice<f32>,
    ikv: CudaSlice<f32>,
    score: CudaSlice<f32>,
    keep: CudaSlice<i32>,
    nkeep: CudaSlice<i32>,
    ints: CudaSlice<i32>, // [pos, slot, nv]
    emb: CudaSlice<f32>,
    pemb: CudaSlice<f32>,
    pkey: CudaSlice<f32>,
    pval: CudaSlice<f32>,
    pq: CudaSlice<f32>,
    pg: CudaSlice<f32>,
    pn: CudaSlice<f32>,
    tkv: CudaSlice<f32>,
    tki: CudaSlice<i32>,
    cand_v: CudaSlice<f32>,
    cand_i: CudaSlice<i32>,
}

/// The MTP draft block.
struct GMtp {
    layer: GLayer,
    eh: DW,
    enorm: CudaSlice<f32>,
    hnorm: CudaSlice<f32>,
    head: GHc,
}

/// Per-sequence MTP state: its attention caches and how many (h, token) pairs it has been fed.
struct MtpSeq {
    ls: LState,
    kpos: CudaSlice<i32>,
    kcap: usize,
    /// cache entries used
    n: usize,
    /// index j of the next pair (h_j, x_{j+1}) to feed
    next: usize,
}

pub struct Q4Gpu<'a> {
    pub r: Qwen4<'a>,
    mtp: Option<GMtp>,
    s: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    f: HashMap<&'static str, CudaFunction>,
    layers: Vec<GLayer>,
    head: GHc,
    output: DW,
    pub cap: usize,
    maps_d: CudaSlice<i32>,
    /// a new sequence's KV capacity: caches grow (doubling) as a conversation gets longer, so the VRAM a short
    /// context does not need holds experts instead
    kv_start: usize,
    /// bumped when device buffers that graphs capture move (expert cache resized): stale graphs get rebuilt
    epoch: std::cell::Cell<u64>,
    /// addresses of the current prefill workspace (sorted), to see when a rebuild moved it
    ws_sig: std::cell::RefCell<Vec<u64>>,
    b: Bufs,
    pool: Pool,
    scratch: std::cell::RefCell<MoeScratch>,
    stage: Pinned<f32>, // x [n] | ids [k] (as bits) | wts [k]
    /// the last MoE input rows (host copy) and whether to prefetch the next layer's likely CPU experts from them
    xprev: std::cell::RefCell<Vec<f32>>,
    pf_top: usize,
    back: Pinned<f32>,  // CPU expert result [n]
    host_tk: Pinned<f32>,
    pub prof: std::cell::RefCell<HashMap<&'static str, f64>>,
    pre: std::cell::RefCell<Option<Prefill>>,
    pub ub: usize,
    /// routing counts [layer][expert] (INKCPP_STATS)
    pub stats: std::cell::RefCell<Vec<u64>>,
    up: Option<Uploader>,
    /// during a GPU prefill's MTP catch-up: the VRAM stage holding the MTP layer's experts (its MoE runs there)
    mtp_stage: std::cell::Cell<Option<D>>,
    /// the MTP's most-picked experts, kept in VRAM: its drafts route among them only and run there (no CPU round
    /// trip per draft). Counts gathered on the CPU path first; rebuilt now and then as the topic moves.
    mtp_res: std::cell::RefCell<Option<MtpRes>>,
    mtp_freq: std::cell::RefCell<(Vec<u32>, usize)>,
    refill: std::cell::RefCell<Option<RefillJob>>,
    /// split prefill model: CPU seconds per (token, expert) pair, calibrated by each prefill
    cpu_pair_s: std::cell::Cell<f64>,
    /// per prefill mode (cpu, split, gpu): measured chunk seconds / planned, learned (the plan's expert-load guess
    /// comes from the cache's decode statistics, which prompts often do not follow); and the last raw plan
    pcorr: std::cell::Cell<[f64; 3]>,
    praw: std::cell::Cell<[f64; 3]>,
    /// one event per layer, recorded when its hand-off data is in host memory
    handoff: Vec<cudarc::driver::CudaEvent>,
    /// the second half of a split verify: its hand-off events and workspace
    handoff_b: Vec<cudarc::driver::CudaEvent>,
    pre_b: std::cell::RefCell<Option<Prefill>>,
}

/// Prefill workspace: activations for `ub` tokens, two VRAM stages for streamed expert layers, a copy stream.
struct Prefill {
    /// buffer addresses (into `own`; some share memory, see ws_layout)
    v: HashMap<&'static str, D>,
    own: Vec<CudaSlice<f32>>,
    i: HashMap<&'static str, CudaSlice<i32>>,
    /// two VRAM stages for the streamed expert layers (GPU prefill only)
    stage: Option<[CudaSlice<u8>; 2]>,
    /// token rows the workspace holds
    rows: usize,
    copy: Arc<CudaStream>,
    bounce: [Pinned<u8>; 2],
    /// mapped host buffers for the batched CPU experts: x [ub][n] | ids [ub*k] | wts [ub*k], and the result [ub][n]
    hx: Pinned<f32>,
    hy: Pinned<f32>,
    slot_of: CudaSlice<i32>,
    nbmax: usize,
    kmax: usize,
}

fn ptr<T>(s: &CudaStream, b: &CudaSlice<T>) -> D {
    let (p, _g) = b.device_ptr(s);
    p
}

impl<'a> Q4Gpu<'a> {
    pub fn new(g: &'a Gguf, cap: usize, threads: usize) -> Result<Self> {
        let r = Qwen4::new(g)?;
        let hp = r.hp.clone();
        let ctx = CudaContext::new(0).context("CUDA device 0")?;
        unsafe { ctx.disable_event_tracking() };
        let s = ctx.new_stream()?;
        let module = ctx.load_module(Ptx::from_binary(CUBIN.to_vec()))?;
        let mut f = HashMap::new();
        for k in KERNELS {
            f.insert(*k, module.load_function(k).with_context(|| format!("kernel {k}"))?);
        }
        let t = |name: &str| g.tensor(name).with_context(|| format!("missing tensor {name}"));
        let up = |name: &str| -> Result<DW> {
            let ti = t(name)?;
            let d = g.data(ti);
            let cols = ti.shape[0] as usize;
            let rows = ti.n_elements() as usize / cols;
            let (bytes, row_bytes, sofs) = repack(ti.ty, d, rows, cols);
            Ok(DW { buf: s.memcpy_stod(&bytes)?, ty: ti.ty, rows, cols, row_bytes, sofs })
        };
        let upf = |name: &str| -> Result<CudaSlice<f32>> {
            let ti = t(name)?;
            Ok(s.memcpy_stod(&crate::model::Mat::new(ti, g.data(ti)).to_vec())?)
        };
        let hc = |p: &str| -> Result<GHc> {
            let (down, inject) = match g.tensor(&format!("{p}_down_inject.weight")) {
                Some(_) => (up(&format!("{p}_down_inject.weight"))?, hp.hc),
                None => (up(&format!("{p}_down.weight"))?, 0),
            };
            let upw = up(&format!("{p}_up.weight"))?;
            Ok(GHc { norm: upf(&format!("{p}_norm.weight"))?, lr: upw.cols, down, up: upw, inject })
        };
        let pool = Pool::new(threads);
        // every layer's expert -> cache slot map (and the MTP layer's), one table so changes go up in one copy
        let maps_d = s.memcpy_stod(&vec![-1i32; (hp.n_layer + 1) * hp.n_exp])?;
        let t0 = std::time::Instant::now();
        let build = |il: usize| -> Result<GLayer> {
            let b = |s: &str| format!("blk.{il}.{s}");
            let mix = if g.tensor(&b("ssm_a")).is_some() {
                GMix::Gdn {
                    qkvz: up(&b("attn_qkv_gate.weight"))?,
                    ba: up(&b("ssm_beta_alpha.weight"))?,
                    conv: upf(&b("ssm_conv1d.weight"))?,
                    dt: upf(&b("ssm_dt.bias"))?,
                    a: upf(&b("ssm_a"))?,
                    norm: upf(&b("ssm_norm.weight"))?,
                    out: up(&b("ssm_out.weight"))?,
                }
            } else {
                GMix::Attn {
                    q: up(&b("attn_q.weight"))?,
                    k: up(&b("attn_k.weight"))?,
                    v: up(&b("attn_v.weight"))?,
                    o: up(&b("attn_output.weight"))?,
                    qn: upf(&b("attn_q_norm.weight"))?,
                    kn: upf(&b("attn_k_norm.weight"))?,
                    iq: up(&b("indexer.q_proj.weight"))?,
                    ik: up(&b("indexer.k_proj.weight"))?,
                    iqn: upf(&b("indexer.q_norm.weight"))?,
                    ikn: upf(&b("indexer.k_norm.weight"))?,
                }
            };
            let ple = if g.tensor(&b("ple_key.weight")).is_some() {
                Some(GPle {
                    key: up(&b("ple_key.weight"))?,
                    value: up(&b("ple_value.weight"))?,
                    nk: upf(&b("ple_norm_key.weight"))?,
                    nq: upf(&b("ple_norm_query.weight"))?,
                    nc: upf(&b("ple_norm_conv.weight"))?,
                    conv: upf(&b("ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            let (tg, tu, td) = (t(&b("ffn_gate_exps.weight"))?, t(&b("ffn_up_exps.weight"))?, t(&b("ffn_down_exps.weight"))?);
            let em = ExpertMats {
                gate: g.data(tg),
                up: g.data(tu),
                down: g.data(td),
                gu_ty: tg.ty,
                dn_ty: td.ty,
                n_embd: hp.n_embd,
                ff: tg.shape[1] as usize,
                n_exp: hp.n_exp,
            };
            let map_h = vec![-1i32; hp.n_exp];
            Ok(GLayer {
                hc_attn: hc(&b("hc_attn"))?,
                hc_ffn: hc(&b("hc_ffn"))?,
                mix,
                ple,
                router: up(&b("ffn_gate_inp.weight"))?,
                router_h: { let ti = t(&b("ffn_gate_inp.weight"))?; crate::model::Mat::new(ti, g.data(ti)).to_vec() },
                sh_gi: upf(&b("ffn_gate_inp_shexp.weight"))?,
                sh_gate: up(&b("ffn_gate_shexp.weight"))?,
                sh_up: up(&b("ffn_up_shexp.weight"))?,
                sh_down: up(&b("ffn_down_shexp.weight"))?,
                cpu: Packed::new(&em, None),
                map_d: maps_d.device_ptr(&s).0 + (il * hp.n_exp * 4) as u64,
                map_h: std::cell::RefCell::new(map_h),
                cache: Default::default(),
            })
        };
        let layers = (0..hp.n_layer).map(build).collect::<Result<Vec<_>>>()?;
        // the MTP block (draft head): one QSA layer, its own HC head, eh_proj; skip with INKCPP_NOMTP
        let mtp = if std::env::var_os("INKCPP_NOMTP").is_none() && g.tensor(&format!("blk.{}.nextn.eh_proj.weight", hp.n_layer)).is_some() {
            let nb = |x: &str| format!("blk.{}.nextn.{x}", hp.n_layer);
            Some(GMtp { layer: build(hp.n_layer)?, eh: up(&nb("eh_proj.weight"))?, enorm: upf(&nb("enorm.weight"))?, hnorm: upf(&nb("hnorm.weight"))?, head: hc(&nb("hc_head"))? })
        } else {
            None
        };
        eprintln!("loaded {} layers in {:.1} s", layers.len(), t0.elapsed().as_secs_f64());
        let (n, hcn) = (hp.n_embd, hp.hc * hp.n_embd);
        let z = |len: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(len.max(1))?) };
        let zi = |len: usize| -> Result<CudaSlice<i32>> { Ok(s.alloc_zeros::<i32>(len.max(1))?) };
        let nch = cap.div_ceil(CH);
        let b = Bufs {
            res: z(hcn)?,
            xn: z(hcn)?,
            li: z(512)?,
            gate: z(hcn)?,
            cur: z(n)?,
            out: z(n)?,
            big: z(16384)?,
            ba: z(64)?,
            c: z(8192)?,
            o: z(4096)?,
            kraw: z(512)?,
            vraw: z(512)?,
            q: z(4096)?,
            gatt: z(4096)?,
            pm: z(hp.n_head * nch.max(TCH_MAX))?,
            pl: z(hp.n_head * nch.max(TCH_MAX))?,
            pacc: z(hp.n_head * nch.max(TCH_MAX) * hp.hd)?,
            logits: z(hp.n_vocab)?,
            rl: z(hp.n_exp)?,
            ids: zi(hp.n_used)?,
            wts: z(hp.n_used)?,
            gu: z(hp.n_used * 1024)?,
            h: z(hp.n_used * 512)?,
            yd: z(hp.n_used * n)?,
            cpu_res: z(n)?,
            sg: z(512)?,
            su: z(512)?,
            sa: z(512)?,
            sh: z(n)?,
            iqv: z(hp.idx_heads * hp.idx_dim)?,
            ikv: z(hp.idx_dim)?,
            score: z(cap / hp.kpool + 1)?,
            keep: zi(cap + 8)?,
            nkeep: zi(1)?,
            ints: zi(4)?,
            emb: z(n)?,
            pemb: z(n)?,
            pkey: z(hcn)?,
            pval: z(n)?,
            pq: z(hcn)?,
            pg: z(hcn)?,
            pn: z(hcn)?,
            tkv: z(64)?,
            tki: zi(64)?,
            cand_v: z(128 * 64)?,
            cand_i: zi(128 * 64)?,
        };
        let pin_f = |len: usize| -> Result<Pinned<f32>> {
            let mut p = unsafe { ctx.alloc_pinned_with_flags::<f32>(len, 0) }?;
            let ptr = p.as_mut_ptr()?;
            Ok(Pinned { _p: p, ptr, len, dev: 0 })
        };
        // mapped (zero-copy) pinned buffers for the per-layer hand-off: kernels read and write them over PCIe
        // directly, so the hand-off never waits behind expert uploads on the copy engine
        let pin_map = |len: usize| -> Result<Pinned<f32>> {
            let mut p = unsafe { ctx.alloc_pinned_with_flags::<f32>(len, 0x02) }?; // CU_MEMHOSTALLOC_DEVICEMAP
            let ptr = p.as_mut_ptr()?;
            let mut dev = 0u64;
            let r = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut dev, ptr as *mut _, 0) };
            if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                bail!("cuMemHostGetDevicePointer: {r:?}");
            }
            Ok(Pinned { _p: p, ptr, len, dev })
        };
        let k = hp.n_used;
        let e = Q4Gpu {
            head: hc("output_hc")?,
            output: up("output.weight")?,
            mtp,
            stage: pin_map(n + 2 * k)?,
            xprev: {
                if let Some(w) = std::env::var("INKCPP_PF_THREADS").ok().and_then(|v| v.parse().ok()) {
                    cpuexp::PF_WORKERS.store(w, std::sync::atomic::Ordering::Relaxed);
                }
                Default::default()
            },
            pf_top: std::env::var("INKCPP_PF_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            back: pin_map(n)?,
            handoff: (0..hp.n_layer).map(|_| ctx.new_event(None)).collect::<std::result::Result<Vec<_>, _>>()?,
            handoff_b: (0..hp.n_layer).map(|_| ctx.new_event(None)).collect::<std::result::Result<Vec<_>, _>>()?,
            pre_b: std::cell::RefCell::new(None),
            host_tk: pin_f(1024)?,
            scratch: std::cell::RefCell::new(MoeScratch::new(n, 512, threads)),
            pool,
            layers,
            f,
            b,
            cap,
            maps_d,
            kv_start: std::env::var("INKCPP_KV_START").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16384).min(cap).next_multiple_of(1024).min(cap),
            epoch: std::cell::Cell::new(0),
            ws_sig: std::cell::RefCell::new(Vec::new()),
            s,
            ctx,
            r,
            prof: Default::default(),
            pre: std::cell::RefCell::new(None),
            stats: Default::default(),
            up: None,
            mtp_stage: std::cell::Cell::new(None),
            mtp_res: std::cell::RefCell::new(None),
            mtp_freq: Default::default(),
            refill: std::cell::RefCell::new(None),
            cpu_pair_s: std::cell::Cell::new(9e-6),
            // measured on INK runs (a long-lived server whose cache follows decoding): learned further per chunk
            pcorr: std::cell::Cell::new([1.8, 2.3, 1.0]),
            praw: std::cell::Cell::new([1.0; 3]),
            ub: std::env::var("INKCPP_UBATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(8192),
        };
        Ok(e)
    }

    /// Allocate the prefill workspace, then turn what VRAM is left (minus a margin and `reserve` bytes for the
    /// sequence caches) into per-layer expert caches, seeded with the most-routed experts of the statistics.
    pub fn load_hot(&mut self, g: &Gguf, reserve: usize) -> Result<()> {
        self.ensure_prefill()?;
        let hp = self.r.hp.clone();
        let nl = self.layers.len();
        let counts: Vec<u64> = match std::fs::read(g.files[0].with_file_name("inkcpp-route-stats.bin")) {
            Ok(raw) if raw.len() == nl * hp.n_exp * 8 => raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect(),
            _ => vec![0; nl * hp.n_exp],
        };
        let free = vram_free(&self.s)?;
        let margin = std::env::var("INKCPP_VRAM_MARGIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(400) << 20;
        let budget = free.saturating_sub(margin + reserve);
        let per = 2 * self.layers[0].cpu.unit;
        let c = (budget / per / nl).min(hp.n_exp);
        if c == 0 {
            eprintln!("no VRAM left for an expert cache");
            return Ok(());
        }
        let s = self.s.clone();
        for il in 0..nl {
            let l = &self.layers[il];
            let mut order: Vec<usize> = (0..hp.n_exp).collect();
            order.sort_by(|&a, &b| counts[il * hp.n_exp + b].cmp(&counts[il * hp.n_exp + a]));
            let mut host = vec![0u8; c * per];
            let mut map = vec![-1i32; hp.n_exp];
            let mut slot_e = vec![-1i32; c];
            for (slot, &e) in order.iter().take(c).enumerate() {
                let si = l.cpu.slot[e].unwrap();
                host[slot * per..(slot + 1) * per].copy_from_slice(&l.cpu.data[si * per..(si + 1) * per]);
                map[e] = slot as i32;
                slot_e[slot] = e as i32;
            }
            let tot = counts[il * hp.n_exp..(il + 1) * hp.n_exp].iter().sum::<u64>().max(1) as f32;
            let score = (0..hp.n_exp).map(|e| counts[il * hp.n_exp + e] as f32 / tot).collect();
            let mut buf = VmBuf::new(hp.n_exp * per)?;
            buf.grow_to(c * per)?;
            self.htod(buf.va, &host)?;
            *l.cache.borrow_mut() = Some(ExpCache { buf, slot_e, score, pending: vec![], refill: vec![], dirty: false });
            *self.layers[il].map_h.borrow_mut() = map;
        }
        self.push_maps(0..nl)?;
        let up = self.ctx.new_stream()?;
        let ring = (0..UP_RING).map(|_| pin_u8(&self.ctx, per)).collect::<Result<Vec<_>>>()?;
        self.up = Some(Uploader { stream: up, ring, next: std::cell::Cell::new(0), ev: std::cell::RefCell::new((0..UP_RING).map(|_| None).collect()) });
        eprintln!("expert cache: {c} slots per layer ({:.2} GB)", (c * per * nl) as f64 / 1e9);
        Ok(())
    }

    /// After the CPU ran layer il's experts for this token: update the routing scores and swap at most one CPU-routed
    /// expert into the cache if it now outscores the weakest cached one (the upload runs on its own stream).
    fn cache_update(&self, il: usize, ids: &[usize]) -> Result<()> {
        let l = &self.layers[il];
        let mut cb = l.cache.borrow_mut();
        let Some(c) = cb.as_mut() else { return Ok(()) };
        let up = self.up.as_ref().unwrap();
        for v in c.score.iter_mut() {
            *v *= CACHE_DECAY;
        }
        for &e in ids {
            c.score[e] += 1.0;
        }
        let mut map = l.map_h.borrow_mut();
        let busy: Vec<usize> = c.pending.iter().map(|p| p.0).chain(c.refill.iter().map(|r| r.0)).collect();
        let cand = ids.iter().copied().filter(|&e| map[e] < 0 && !c.pending.iter().any(|p| p.1 == e) && !c.refill.iter().any(|r| r.1 == e)).max_by(|&a, &b| c.score[a].partial_cmp(&c.score[b]).unwrap());
        let Some(e_new) = cand else { return Ok(()) };
        if std::env::var_os("INKCPP_NOSWAP").is_some() {
            return Ok(());
        }
        let victim = (0..c.slot_e.len())
            .filter(|s| !busy.contains(s))
            .min_by(|&a, &b| {
                let sa = if c.slot_e[a] < 0 { -1.0 } else { c.score[c.slot_e[a] as usize] };
                let sb = if c.slot_e[b] < 0 { -1.0 } else { c.score[c.slot_e[b] as usize] };
                sa.partial_cmp(&sb).unwrap()
            });
        let Some(v) = victim else { return Ok(()) };
        let old = c.slot_e[v];
        if old >= 0 && c.score[old as usize] >= c.score[e_new] * CACHE_HYST {
            return Ok(());
        }
        // evict now (this token's GPU experts of the layer have run; moe_sum still sees the old map until flushed)
        if old >= 0 {
            map[old as usize] = -1;
        }
        c.slot_e[v] = -1;
        c.dirty = true;
        // upload e_new's two units through a pinned ring slot
        let per = 2 * l.cpu.unit;
        let si = l.cpu.slot[e_new].unwrap();
        let src = &l.cpu.data[si * per..(si + 1) * per];
        let r = up.next.get();
        up.next.set((r + 1) % UP_RING);
        if let Some(ev) = up.ev.borrow_mut()[r].take() {
            ev.synchronize()?;
        }
        let buf = up.ring[r].s();
        buf.copy_from_slice(src);
        let dst = c.buf.va + (v * per) as u64;
        // the slot may still be read by this token's cached-expert kernels: upload after the work queued so far
        up.stream.wait(&self.s.record_event(None)?)?;
        unsafe { cudarc::driver::result::memcpy_htod_async(dst, &buf[..], up.stream.cu_stream()) }?;
        let ev = up.stream.record_event(None)?;
        up.ev.borrow_mut()[r] = Some(up.stream.record_event(None)?);
        c.pending.push((v, e_new, ev));
        Ok(())
    }

    /// A layer's changed map goes up with the next token's (cache_activate): evictions must reach the device before
    /// that token's kernels of the layer and the slot's upload; nothing reads the slot in between.
    fn cache_flush(&self, _il: usize) -> Result<()> {
        Ok(())
    }

    /// The host maps of `layers` up to the device table in one copy. A small pageable copy goes inline in the
    /// command stream; a DMA copy from pinned memory would queue behind the cache uploads on the copy engine.
    fn push_maps(&self, layers: std::ops::Range<usize>) -> Result<()> {
        if layers.is_empty() {
            return Ok(());
        }
        let ne = self.r.hp.n_exp;
        let mut v = Vec::with_capacity(layers.len() * ne);
        for il in layers.clone() {
            v.extend_from_slice(&self.layers[il].map_h.borrow());
        }
        self.htod(self.p(&self.maps_d) + (layers.start * ne * 4) as u64, &v)?;
        Ok(())
    }

    /// Uploads the refill thread has queued become pending ones (activated when done).
    fn refill_take(&self, r: &RefillJob) {
        while let Ok((il, slot, e, ev)) = r.rx.try_recv() {
            if let Some(c) = self.layers[il].cache.borrow_mut().as_mut() {
                c.refill.retain(|x| x.0 != slot);
                c.pending.push((slot, e, ev));
            }
        }
    }

    /// Stop a background refill (before the bounce buffers or the cache layout are used otherwise): what it queued
    /// stays pending, the slots it did not get to stay empty.
    fn stop_refill(&self) -> Result<()> {
        let Some(mut r) = self.refill.borrow_mut().take() else { return Ok(()) };
        r.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let res = r.h.take().map(|h| h.join());
        self.refill_take(&r);
        for l in &self.layers {
            if let Some(c) = l.cache.borrow_mut().as_mut() {
                c.refill.clear();
            }
        }
        match res {
            Some(Ok(r)) => r,
            Some(Err(_)) => bail!("refill thread panicked"),
            None => Ok(()),
        }
    }

    /// Grow every layer's cache by `add` slots, the new ones filled with the best-scoring CPU experts by a background
    /// thread (decode starts at once; the slots join as their uploads land).
    fn grow_cache_bg(&self, add: usize) -> Result<()> {
        self.stop_refill()?;
        let Some(up) = self.up.as_ref() else { return Ok(()) };
        let pre = self.pre.borrow();
        let Some(pb) = pre.as_ref() else { return self.resize_cache(add as isize) };
        let per = 2 * self.layers[0].cpu.unit;
        let ne = self.r.hp.n_exp;
        let mut jobs = vec![];
        let mut by_rank: Vec<Vec<(usize, usize, usize, usize, usize, u64)>> = vec![];
        let mut total = 0;
        for (il, l) in self.layers.iter().enumerate() {
            let mut cb = l.cache.borrow_mut();
            let Some(c) = cb.as_mut() else { continue };
            let cs = c.slot_e.len();
            let ns = (cs + add).min(ne);
            if ns <= cs {
                total += cs;
                continue;
            }
            c.buf.grow_to(ns * per)?;
            let map = l.map_h.borrow();
            let mut fill: Vec<usize> = (0..ne).filter(|&e| map[e] < 0 && !c.pending.iter().any(|p| p.1 == e)).collect();
            fill.sort_by(|&a, &b| c.score[b].partial_cmp(&c.score[a]).unwrap());
            for (i, &e) in fill.iter().take(ns - cs).enumerate() {
                let j = cs + i;
                c.slot_e.push(-1);
                c.refill.push((j, e));
                let si = l.cpu.slot[e].unwrap();
                if by_rank.len() <= i {
                    by_rank.push(vec![]);
                }
                by_rank[i].push((il, j, e, l.cpu.data[si * per..].as_ptr() as usize, per, c.buf.va + (j * per) as u64));
            }
            total += ns;
        }
        // the best expert of every layer first, then the second best...
        for r in by_rank {
            jobs.extend(r);
        }
        eprintln!("inkcpp: expert cache growing to {} slots per layer in the background", total / self.layers.len().max(1));
        if jobs.is_empty() {
            return Ok(());
        }
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let (ctx, stream, bounce) = (self.ctx.clone(), up.stream.clone(), [(pb.bounce[0].ptr as usize, BOUNCE), (pb.bounce[1].ptr as usize, BOUNCE)]);
        // the new slots' memory was mapped on the main stream's watch: upload after what is queued there
        up.stream.wait(&self.s.record_event(None)?)?;
        let st = stop.clone();
        let h = std::thread::spawn(move || refill_run(ctx, stream, bounce, jobs, st, tx));
        *self.refill.borrow_mut() = Some(RefillJob { stop, rx, h: Some(h) });
        Ok(())
    }

    /// At the start of a token: experts whose upload finished become GPU experts.
    fn cache_activate(&self) -> Result<()> {
        if let Some(r) = self.refill.borrow().as_ref() {
            self.refill_take(r);
        }
        let (mut lo, mut hi) = (usize::MAX, 0);
        for (il, l) in self.layers.iter().enumerate() {
            let mut cb = l.cache.borrow_mut();
            let Some(c) = cb.as_mut() else { continue };
            let mut i = 0;
            while i < c.pending.len() {
                let done = unsafe { cudarc::driver::sys::cuEventQuery(c.pending[i].2.cu_event()) } == cudarc::driver::sys::CUresult::CUDA_SUCCESS;
                if done {
                    let (slot, e, _) = c.pending.swap_remove(i);
                    c.slot_e[slot] = e as i32;
                    l.map_h.borrow_mut()[e] = slot as i32;
                    c.dirty = true;
                } else {
                    i += 1;
                }
            }
            if c.dirty {
                c.dirty = false;
                lo = lo.min(il);
                hi = il + 1;
            }
        }
        if lo < hi {
            self.push_maps(lo..hi)?;
        }
        Ok(())
    }

    /// VRAM one sequence's caches take (KV q8 + scales, indexer keys, recurrent states).
    pub fn seq_bytes(&self) -> usize {
        let hp = &self.r.hp;
        let ch = hp.d_state * hp.n_kh * 2 + hp.d_state * hp.n_vh;
        self.layers
            .iter()
            .map(|l| match l.mix {
                GMix::Gdn { .. } => ((hp.d_conv - 1) * ch + hp.n_vh * hp.d_state * hp.d_state) * 4,
                GMix::Attn { .. } => self.attn_bytes(self.kv_start),
            })
            .sum::<usize>()
            + self.kv_start * 4
            + 2 * (hp.ple_kern - 1) * hp.ple_ngram * hp.hc * hp.n_embd * 4
            // verify snapshots (one token's GDN state + conv history per recurrent layer)
            + self.layers.iter().filter(|l| matches!(l.mix, GMix::Gdn { .. })).count() * ((hp.d_conv - 1) * ch + hp.n_vh * hp.d_state * hp.d_state) * 4
            // the MTP layer's attention caches
            + if self.mtp.is_some() {
                let c = self.kv_start.min(MTP_HIST + 2048);
                self.attn_bytes(c) + c * 4
            } else {
                0
            }
    }

    fn attn_state(&self, cap: usize) -> Result<LState> {
        let hp = &self.r.hp;
        let s = &self.s;
        Ok(LState {
            hist: None,
            m: None,
            kc: Some(s.alloc_zeros(cap * hp.n_head_kv * hp.hd)?),
            vc: Some(s.alloc_zeros(cap * hp.n_head_kv * hp.hd)?),
            ks: Some(s.alloc_zeros(cap * hp.n_head_kv * hp.hd / 32)?),
            vs: Some(s.alloc_zeros(cap * hp.n_head_kv * hp.hd / 32)?),
            kraw: Some(s.alloc_zeros(cap * hp.idx_dim)?),
            pool: Some(s.alloc_zeros((cap / hp.kpool + 1) * hp.idx_dim)?),
        })
    }

    /// VRAM of one attention layer's caches for `cap` tokens.
    fn attn_bytes(&self, cap: usize) -> usize {
        let hp = &self.r.hp;
        let kv = cap * hp.n_head_kv * hp.hd;
        2 * kv + 2 * kv / 32 * 2 + cap * hp.idx_dim * 2 + (cap / hp.kpool + 1) * hp.idx_dim * 2
    }

    /// A device buffer re-allocated at `len` elements with its old contents in front.
    fn regrow<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(&self, b: &mut CudaSlice<T>, len: usize) -> Result<()> {
        let mut nb = self.s.alloc_zeros::<T>(len)?;
        let keep = b.len().min(len);
        if keep > 0 {
            unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(&nb), self.p(b), keep * std::mem::size_of::<T>(), self.s.cu_stream()) }?;
        }
        std::mem::swap(b, &mut nb);
        Ok(())
    }

    fn regrow_ls(&self, ls: &mut LState, cap: usize) -> Result<()> {
        let hp = &self.r.hp;
        let kvd = hp.n_head_kv * hp.hd;
        if let (Some(kc), Some(vc), Some(ks), Some(vs), Some(kr), Some(pl)) = (&mut ls.kc, &mut ls.vc, &mut ls.ks, &mut ls.vs, &mut ls.kraw, &mut ls.pool) {
            self.regrow(kc, cap * kvd)?;
            self.regrow(vc, cap * kvd)?;
            self.regrow(ks, cap * kvd / 32)?;
            self.regrow(vs, cap * kvd / 32)?;
            self.regrow(kr, cap * hp.idx_dim)?;
            self.regrow(pl, (cap / hp.kpool + 1) * hp.idx_dim)?;
        }
        Ok(())
    }

    /// Room for `need` tokens in the trunk's caches: grow them (doubling), making VRAM by shrinking the expert cache
    /// when it is short.
    fn ensure_kv(&self, sq: &mut Seq, need: usize) -> Result<()> {
        if need <= sq.kcap {
            return Ok(());
        }
        anyhow::ensure!(need <= self.cap, "context full ({} tokens)", self.cap);
        let new = need.max(sq.kcap * 2).next_multiple_of(1024).min(self.cap);
        let natt = sq.layers.iter().filter(|l| l.kc.is_some()).count();
        self.make_room(natt * self.attn_bytes(new) + new * 4)?;
        for ls in sq.layers.iter_mut() {
            self.regrow_ls(ls, new)?;
        }
        let mut kp = std::mem::replace(&mut sq.kpos, self.s.alloc_zeros(1)?);
        self.regrow(&mut kp, new)?;
        sq.kpos = kp;
        self.s.synchronize()?;
        eprintln!("inkcpp: context cache {} -> {} tokens", sq.kcap, new);
        sq.kcap = new;
        sq.graphs.clear();
        sq.vgraphs.clear();
        Ok(())
    }

    /// The MTP layer's caches, likewise.
    fn ensure_mtp_kv(&self, sq: &mut Seq, need: usize) -> Result<()> {
        let Some(m) = sq.mtp.as_ref() else { return Ok(()) };
        if need <= m.kcap {
            return Ok(());
        }
        anyhow::ensure!(need <= self.cap, "MTP cache full");
        let new = need.max(m.kcap * 2).next_multiple_of(1024).min(self.cap);
        self.make_room(self.attn_bytes(new) + new * 4)?;
        let m = sq.mtp.as_mut().unwrap();
        self.regrow_ls(&mut m.ls, new)?;
        let mut kp = std::mem::replace(&mut m.kpos, self.s.alloc_zeros(1)?);
        self.regrow(&mut kp, new)?;
        m.kpos = kp;
        m.kcap = new;
        self.s.synchronize()?;
        Ok(())
    }

    /// Make sure `bytes` more fit in VRAM (plus a margin), giving up expert-cache slots if needed.
    fn make_room(&self, bytes: usize) -> Result<()> {
        const MARGIN: usize = 400 << 20;
        let free = vram_free(&self.s)?;
        if free >= bytes + MARGIN {
            return Ok(());
        }
        let short = bytes + MARGIN - free;
        let nl = self.layers.len();
        let per = 2 * self.layers[0].cpu.unit;
        let drop = short.div_ceil(per * nl);
        self.resize_cache(-(drop as isize))
    }

    /// Grow (delta > 0, filled with the best-scoring CPU experts) or shrink (keeping the best) every layer's expert
    /// cache by |delta| slots, in place: kept experts in the tail move down into freed slots, then the tail's memory
    /// is released (or new memory mapped after it). Buffer addresses never change.
    fn resize_cache(&self, delta: isize) -> Result<()> {
        self.stop_refill()?;
        let Some(up) = self.up.as_ref() else { return Ok(()) };
        self.s.synchronize()?;
        up.stream.synchronize()?;
        self.cache_activate()?;
        self.s.synchronize()?;
        let per = 2 * self.layers[0].cpu.unit;
        let ne = self.r.hp.n_exp;
        let mut total = 0;
        for l in &self.layers {
            let mut cb = l.cache.borrow_mut();
            let Some(c) = cb.as_mut() else { continue };
            let cs = c.slot_e.len();
            let ns = (cs as isize + delta).clamp(0, ne as isize) as usize;
            let mut map = l.map_h.borrow_mut();
            if ns < cs {
                // keep the ns best-scoring experts; those sitting at slot >= ns move into the slots < ns not kept
                let sc = |s: usize| if c.slot_e[s] < 0 { -1.0 } else { c.score[c.slot_e[s] as usize] };
                let mut order: Vec<usize> = (0..cs).collect();
                order.sort_by(|&a, &b| sc(b).partial_cmp(&sc(a)).unwrap());
                let mut keep = vec![false; cs];
                for &s in order.iter().take(ns) {
                    keep[s] = c.slot_e[s] >= 0;
                }
                for s in 0..cs {
                    if !keep[s] && c.slot_e[s] >= 0 {
                        map[c.slot_e[s] as usize] = -1;
                        c.slot_e[s] = -1;
                    }
                }
                let holes: Vec<usize> = (0..ns).filter(|&s| c.slot_e[s] < 0).collect();
                let movers: Vec<usize> = (ns..cs).filter(|&s| keep[s]).collect();
                for (&m, &h) in movers.iter().zip(&holes) {
                    unsafe { cudarc::driver::result::memcpy_dtod_async(c.buf.va + (h * per) as u64, c.buf.va + (m * per) as u64, per, self.s.cu_stream()) }?;
                    let e = c.slot_e[m];
                    c.slot_e[h] = e;
                    c.slot_e[m] = -1;
                    map[e as usize] = h as i32;
                }
                c.slot_e.truncate(ns);
                self.s.synchronize()?;
                c.buf.shrink_to(ns * per);
            } else if ns > cs {
                c.buf.grow_to(ns * per)?;
                let mut fill: Vec<usize> = (0..ne).filter(|&e| map[e] < 0).collect();
                fill.sort_by(|&a, &b| c.score[b].partial_cmp(&c.score[a]).unwrap());
                for (i, &e) in fill.iter().take(ns - cs).enumerate() {
                    let j = cs + i;
                    let si = l.cpu.slot[e].unwrap();
                    self.htod(c.buf.va + (j * per) as u64, &l.cpu.data[si * per..(si + 1) * per])?;
                    c.slot_e.push(e as i32);
                    map[e] = j as i32;
                }
            }
            c.dirty = false;
            total += c.slot_e.len();
        }
        self.push_maps(0..self.layers.len())?;
        self.s.synchronize()?;
        eprintln!("inkcpp: expert cache now {} slots per layer ({:.2} GB)", total / self.layers.len().max(1), (total * per) as f64 / 1e9);
        Ok(())
    }

    /// Before graphs run: drop the ones built over buffers that have moved since.
    fn check_epoch(&self, sq: &mut Seq) {
        if sq.epoch != self.epoch.get() {
            sq.graphs.clear();
            sq.vgraphs.clear();
            sq.epoch = self.epoch.get();
        }
    }

    pub fn new_seq(&self) -> Result<Seq> {
        let hp = &self.r.hp;
        let s = &self.s;
        let ch = hp.d_state * hp.n_kh * 2 + hp.d_state * hp.n_vh;
        let mut layers = Vec::new();
        for l in &self.layers {
            layers.push(match l.mix {
                GMix::Gdn { .. } => LState {
                    hist: Some(s.alloc_zeros((hp.d_conv - 1) * ch)?),
                    m: Some(s.alloc_zeros(hp.n_vh * hp.d_state * hp.d_state)?),
                    kc: None,
                    vc: None,
                    ks: None,
                    vs: None,
                    kraw: None,
                    pool: None,
                },
                GMix::Attn { .. } => self.attn_state(self.kv_start)?,
            });
        }
        let mut snap_m = vec![];
        let mut snap_h = vec![];
        for l in &self.layers {
            let gdn = matches!(l.mix, GMix::Gdn { .. });
            snap_m.push(if gdn { Some(s.alloc_zeros((VMAX - 1) * hp.n_vh * hp.d_state * hp.d_state)?) } else { None });
            snap_h.push(if gdn { Some(s.alloc_zeros((VMAX - 1) * (hp.d_conv - 1) * ch)?) } else { None });
        }
        let mtp = match &self.mtp {
            Some(_) => Some(MtpSeq { ls: self.attn_state(self.kv_start.min(MTP_HIST + 2048))?, kpos: s.alloc_zeros(self.kv_start.min(MTP_HIST + 2048))?, kcap: self.kv_start.min(MTP_HIST + 2048), n: 0, next: 0 }),
            None => None,
        };
        Ok(Seq {
            toks: Vec::new(),
            mtp,
            snap_m,
            snap_h,
            ple_snap: s.alloc_zeros((VMAX - 1) * (hp.ple_kern - 1) * hp.ple_ngram * hp.hc * hp.n_embd)?,
            hlast: s.alloc_zeros(hp.hc * hp.n_embd)?,
            hring: s.alloc_zeros(if self.mtp.is_some() { RING * hp.hc * hp.n_embd } else { 1 })?,
            ring_pos: vec![usize::MAX; RING],
            mtp_pending: None,
            mtp_from: 0,
            kcap: self.kv_start,
            epoch: self.epoch.get(),
            graphs: HashMap::new(),
            vgraphs: HashMap::new(),
            layers,
            ple_hist: s.alloc_zeros((hp.ple_kern - 1) * hp.ple_ngram * hp.hc * hp.n_embd)?,
            kpos: s.alloc_zeros(self.kv_start)?,
        })
    }

    // ---- plumbing
    /// host slice -> device address (stream-ordered; pageable sources are staged by the driver before returning)
    fn htod<T: cudarc::driver::DeviceRepr>(&self, d: D, src: &[T]) -> Result<()> {
        unsafe { cudarc::driver::result::memcpy_htod_async(d, src, self.s.cu_stream()) }?;
        Ok(())
    }
    fn p<T>(&self, b: &CudaSlice<T>) -> D {
        ptr(&self.s, b)
    }
    fn launch(&self, name: &'static str, grid: (u32, u32), block: u32, args: &[A]) {
        let raw: Vec<u64> = args.iter().map(|a| a.raw()).collect();
        let mut b = self.s.launch_builder(&self.f[name]);
        for r in &raw {
            b.arg(r);
        }
        let cfg = LaunchConfig { grid_dim: (grid.0.max(1), grid.1.max(1), 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument lists match cuda/qwen4.cu
        unsafe { b.launch(cfg) }.unwrap_or_else(|e| panic!("launch {name}: {e:?}"));
    }
    /// y = W . x for T tokens (x stride = cols, y stride = rows)
    fn mv(&self, w: &DW, x: D, y: D, t: usize) {
        let name = match w.ty {
            GType::F32 => "m16_f32",
            GType::BF16 => "m16_bf16",
            GType::Q8_0 => "m16_r8",
            GType::Q5_K => "m16_q5_k",
            GType::Q6_K => "m16_q6_k",
            GType::IQ4_XS => "m16_iq4_xs",
            GType::Q4_K => "m16_q4_k",
            ty => panic!("no GPU matvec for {ty:?}"),
        };
        let lpr = (w.cols / 16).min(32);
        let rows_per_block = 4 * (32 / lpr);
        self.launch(
            name,
            (w.rows.div_ceil(rows_per_block) as u32, 1),
            128,
            &[A::P(self.p(&w.buf)), A::L(w.row_bytes as i64), A::L(w.sofs as i64), A::I(w.cols as i32), A::I(w.rows as i32), A::P(x), A::L(w.cols as i64), A::P(y), A::L(w.rows as i64), A::I(t as i32), A::I(lpr as i32)],
        );
    }

    /// Rows r0..r0+nr of `w` (not Q8_0, whose scales sit in a separate table) times x into y[0..nr).
    fn mv_rows(&self, w: &DW, r0: usize, nr: usize, x: D, y: D) {
        assert!(w.ty != GType::Q8_0 && r0 + nr <= w.rows);
        let name = match w.ty {
            GType::F32 => "m16_f32",
            GType::BF16 => "m16_bf16",
            GType::Q5_K => "m16_q5_k",
            GType::Q6_K => "m16_q6_k",
            GType::IQ4_XS => "m16_iq4_xs",
            GType::Q4_K => "m16_q4_k",
            ty => panic!("no GPU matvec for {ty:?}"),
        };
        let lpr = (w.cols / 16).min(32);
        let rows_per_block = 4 * (32 / lpr);
        self.launch(
            name,
            (nr.div_ceil(rows_per_block) as u32, 1),
            128,
            &[A::P(self.p(&w.buf) + (r0 * w.row_bytes) as u64), A::L(w.row_bytes as i64), A::L(w.sofs as i64), A::I(w.cols as i32), A::I(nr as i32), A::P(x), A::L(w.cols as i64), A::P(y), A::L(nr as i64), A::I(1), A::I(lpr as i32)],
        );
    }

    /// Hyper-connection mix of res -> b.cur; inject weights left in b.li after lr.
    fn hc_mix(&self, m: &GHc) {
        let hp = &self.r.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let b = &self.b;
        self.launch("hc_norm", (hc as u32, 1), 256, &[A::P(self.p(&b.res)), A::P(self.p(&m.norm)), A::P(self.p(&b.xn)), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
        self.mv(&m.down, self.p(&b.xn), self.p(&b.li), 1);
        self.launch("hc_lo", (1, 1), 256, &[A::P(self.p(&b.li)), A::I(m.lr as i32), A::I(m.inject as i32), A::I(hc as i32), A::I(1)]);
        self.mv(&m.up, self.p(&b.li), self.p(&b.gate), 1);
        self.launch("hc_pre", (n.div_ceil(256) as u32, 1), 256, &[A::P(self.p(&b.xn)), A::P(self.p(&b.gate)), A::P(self.p(&b.cur)), A::I(n as i32), A::I(hc as i32), A::I(1)]);
    }
    fn hc_post(&self, m: &GHc, out: D) {
        let hp = &self.r.hp;
        let b = &self.b;
        self.launch(
            "hc_post",
            (hp.n_embd.div_ceil(256) as u32, 1),
            256,
            &[A::P(self.p(&b.res)), A::P(out), A::P(self.p(&b.li)), A::I((m.lr + m.inject) as i32), A::I(m.lr as i32), A::I(hp.n_embd as i32), A::I(hp.hc as i32), A::I(1)],
        );
    }

    fn timed<R>(&self, key: &'static str, f: impl FnOnce() -> R) -> R {
        if std::env::var_os("INKCPP_PROF").is_none() {
            return f();
        }
        self.s.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        let r = f();
        self.s.synchronize().unwrap();
        *self.prof.borrow_mut().entry(key).or_default() += t0.elapsed().as_secs_f64();
        r
    }

    /// Feed one token; returns the logits' top `k` (value, id) when `k > 0`.
    ///
    /// The GPU work is cut at the 40 CPU-expert hand-offs into 41 segments; each is captured once per sequence and
    /// shape class as a CUDA graph and replayed (a launch costs ~30 us under WDDM, a graph of 30 kernels about the
    /// same as one). Shape classes: dense vs sparse attention, the indexer's grid bucket, and whether logits are needed.
    pub fn step(&self, sq: &mut Seq, tok: u32, k: usize) -> Result<Vec<(f32, u32)>> {
        let hp = self.r.hp.clone();
        let n = hp.n_embd;
        let pos = sq.toks.len();
        if pos >= self.cap {
            bail!("context full ({} tokens)", self.cap);
        }
        self.ensure_kv(sq, pos + 1)?;
        self.check_epoch(sq);
        sq.toks.push(tok);
        let b = &self.b;
        let s = &self.s;
        // host side: embedding row, PLE rows, positions (stream-ordered before the first segment)
        let mut e = vec![0f32; n];
        self.r.tok_embd.row(tok as usize, &mut e);
        self.htod(self.p(&b.emb), &e)?;
        if let Some(table) = &self.r.ple_table {
            let pe = self.gather_rows(table, &self.r.ple_rows(&sq.toks));
            self.htod(self.p(&b.pemb), &pe)?;
        }
        let nv = (pos + 1) / hp.kpool;
        self.htod(self.p(&b.ints), &[pos as i32, pos as i32, nv as i32, 0])?;
        self.htod(self.p(&sq.kpos) + (pos * 4) as u64, &[pos as i32])?;
        let ntop = hp.idx_top_k / hp.kpool;
        let shape = Shape { sparse: nv > ntop, nv_grid: if nv > ntop { nv.next_power_of_two() } else { 0 }, k };
        let graphs = std::env::var_os("INKCPP_NOGRAPH").is_none();
        let nl = self.layers.len();
        self.cache_activate()?;
        let key = (shape.sparse, shape.nv_grid, k);
        let have = graphs && sq.graphs.contains_key(&key);
        let mut fresh = Vec::new();
        // the cache bookkeeping of the previous layer runs while the GPU works on the next segment
        let mut deferred: Option<Vec<usize>> = None;
        for seg in 0..=nl {
            if have {
                sq.graphs[&key][seg].launch()?;
            } else {
                if graphs {
                    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                }
                self.segment(sq, seg, &shape);
                if graphs {
                    let g = s
                        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
                        .context("empty graph")?;
                    g.launch()?;
                    fresh.push(g);
                }
            }
            if seg > 0 {
                if let Some(ids) = deferred.take() {
                    let tu = std::time::Instant::now();
                    self.cache_update(seg - 1, &ids)?;
                    if self.profiling() {
                        *self.prof.borrow_mut().entry("cache update (hidden)").or_default() += tu.elapsed().as_secs_f64();
                    }
                }
                self.cache_flush(seg - 1)?;
            }
            if seg < nl {
                // wait for the router's hand-off (and the shared expert), run the CPU experts into the pinned buffer;
                // meanwhile the idle CPU pulls the experts it expects into L3
                let t0 = std::time::Instant::now();
                let guess = if self.pf_top > 0 && seg > 0 { self.prefetch_layer(seg) } else { vec![] };
                let tsy = std::time::Instant::now();
                self.handoff[seg].synchronize()?;
                let t1 = std::time::Instant::now();
                if self.profiling() {
                    *self.prof.borrow_mut().entry("handoff sync call").or_default() += (t1 - tsy).as_secs_f64();
                }
                if std::env::var_os("INKCPP_GTRACE").is_some() {
                    let mut h = vec![0f32; hp.hc * n];
                    unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut h[..], self.p(&b.res), s.cu_stream()) }?;
                    s.synchronize()?;
                    let rms = (h.iter().map(|x| x * x).sum::<f32>() / h.len() as f32).sqrt();
                    eprintln!("tok {pos} layer {seg:2} mid: res rms {rms:.6} first {:?}", &h[..3]);
                }
                self.cpu_experts(&self.layers[seg]);
                deferred = Some(self.routed());
                if self.pf_top > 0 {
                    let st = self.stage.s();
                    let mut xp = self.xprev.borrow_mut();
                    xp.clear();
                    xp.extend_from_slice(&st[..n]);
                    if self.profiling() {
                        let map = self.layers[seg].map_h.borrow();
                        let cpu_ids: Vec<usize> = deferred.as_ref().unwrap().iter().copied().filter(|&e| map[e] < 0).collect();
                        drop(map);
                        self.pf_stats(&guess, &cpu_ids);
                    }
                }
                if self.profiling() {
                    let mut p = self.prof.borrow_mut();
                    *p.entry("gpu (wait)").or_default() += (t1 - t0).as_secs_f64();
                    *p.entry("cpu experts").or_default() += t1.elapsed().as_secs_f64();
                }
            }
        }
        if !fresh.is_empty() {
            sq.graphs.insert(key, fresh);
        }
        if self.mtp.is_some() {
            let hl = self.p(&sq.hlast);
            self.ring_put(sq, pos, hl)?;
        }
        if k == 0 {
            return Ok(vec![]);
        }
        let t0 = std::time::Instant::now();
        s.synchronize()?;
        if self.profiling() {
            *self.prof.borrow_mut().entry("gpu (wait)").or_default() += t0.elapsed().as_secs_f64();
        }
        let h = self.host_tk.s();
        Ok((0..k).map(|i| (h[i], h[64 + i].to_bits())).collect())
    }

    fn layer_index(&self, l: &GLayer) -> usize {
        self.layers.iter().position(|x| std::ptr::eq(x, l)).unwrap()
    }

    /// top-k of `n` logits at `src` into `dv` / `di` (k <= 64)
    fn topk_at(&self, src: D, k: usize, dv: D, di: D) {
        let b = &self.b;
        let n = self.r.hp.n_vocab;
        self.launch("topk1", (128, 1), 256, &[A::P(src), A::I(n as i32), A::I(k as i32), A::P(self.p(&b.cand_v)), A::P(self.p(&b.cand_i))]);
        self.launch("topk2", (1, 1), 1024, &[A::P(self.p(&b.cand_v)), A::P(self.p(&b.cand_i)), A::I((128 * k) as i32), A::I(k as i32), A::P(dv), A::P(di)]);
    }

    /// top-k of n values at src into b.tkv / b.tki
    fn topk_n(&self, src: D, n: usize, k: usize) {
        let b = &self.b;
        self.launch("topk1", (128, 1), 256, &[A::P(src), A::I(n as i32), A::I(k as i32), A::P(self.p(&b.cand_v)), A::P(self.p(&b.cand_i))]);
        self.launch("topk2", (1, 1), 1024, &[A::P(self.p(&b.cand_v)), A::P(self.p(&b.cand_i)), A::I((128 * k) as i32), A::I(k as i32), A::P(self.p(&b.tkv)), A::P(self.p(&b.tki))]);
    }

    /// top-k logits into b.tkv / b.tki (k <= 64), two stages
    fn topk(&self, k: usize) {
        let b = &self.b;
        let n = self.r.hp.n_vocab;
        self.launch("topk1", (128, 1), 256, &[A::P(self.p(&b.logits)), A::I(n as i32), A::I(k as i32), A::P(self.p(&b.cand_v)), A::P(self.p(&b.cand_i))]);
        self.launch("topk2", (1, 1), 1024, &[A::P(self.p(&b.cand_v)), A::P(self.p(&b.cand_i)), A::I((128 * k) as i32), A::I(k as i32), A::P(self.p(&b.tkv)), A::P(self.p(&b.tki))]);
    }

    fn profiling(&self) -> bool {
        std::env::var_os("INKCPP_PROF").is_some()
    }

    /// The launches of segment `seg`: the end of layer seg-1's MoE, then layer seg up to its hand-off (or the head).
    fn segment(&self, sq: &Seq, seg: usize, shape: &Shape) {
        let hp = &self.r.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let b = &self.b;
        if seg == 0 {
            self.launch("hc_init", (n.div_ceil(256) as u32, 1), 256, &[A::P(self.p(&b.emb)), A::P(self.p(&b.res)), A::I(n as i32), A::I(hc as i32)]);
        } else {
            self.moe_back(&self.layers[seg - 1]);
        }
        if seg == self.layers.len() {
            // the trunk residual of this position: the MTP's h for the next pair
            unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(&sq.hlast), self.p(&b.res), hc * n * 4, self.s.cu_stream()).unwrap() };
        }
        if seg < self.layers.len() {
            self.layer_front(sq, seg, shape);
        } else if shape.k > 0 {
            self.hc_mix(&self.head);
            self.mv(&self.output, self.p(&b.cur), self.p(&b.logits), 1);
            self.topk(shape.k);
            let h = self.host_tk.s();
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(&mut h[..shape.k], self.p(&b.tkv), self.s.cu_stream()).unwrap();
                cudarc::driver::result::memcpy_dtoh_async(&mut h[64..64 + shape.k], self.p(&b.tki), self.s.cu_stream()).unwrap();
            }
        }
    }

    /// Layer il from its input to the MoE hand-off: PLE, the token mixer, the ffn mix, the router, the copies to the
    /// host, and the shared expert.
    fn layer_front(&self, sq: &Seq, il: usize, shape: &Shape) {
        let hp = &self.r.hp;
        let b = &self.b;
        let l = &self.layers[il];
        let ls = &sq.layers[il];
        let ints = self.p(&b.ints);
        let (posp, slotp, nvp) = (ints, ints + 4, ints + 8);
        if let Some(p) = &l.ple {
            self.ple(p, &sq.ple_hist);
        }
        self.hc_mix(&l.hc_attn);
        match &l.mix {
            GMix::Gdn { qkvz, ba, conv, dt, a, norm, out } => {
                let ch = hp.d_state * hp.n_kh * 2 + hp.d_state * hp.n_vh;
                self.mv(qkvz, self.p(&b.cur), self.p(&b.big), 1);
                self.mv(ba, self.p(&b.cur), self.p(&b.ba), 1);
                let hist = self.p(ls.hist.as_ref().unwrap());
                self.launch("gdn_conv", (ch.div_ceil(256) as u32, 1), 256, &[A::P(self.p(&b.big)), A::L(0), A::P(self.p(conv)), A::P(hist), A::P(self.p(&b.c)), A::I(ch as i32)]);
                self.launch(
                    "gdn_step",
                    (hp.n_vh as u32, 1),
                    256,
                    &[A::P(self.p(&b.c)), A::P(self.p(&b.ba)), A::P(self.p(dt)), A::P(self.p(a)), A::P(self.p(ls.m.as_ref().unwrap())), A::P(self.p(&b.o)), A::I(hp.n_kh as i32), A::I(hp.n_vh as i32), A::I(hp.d_state as i32), A::F(hp.eps)],
                );
                let z = self.p(&b.big) + (ch * 4) as u64;
                self.launch("gdn_out", (hp.n_vh as u32, 1), 128, &[A::P(self.p(&b.o)), A::P(z), A::P(self.p(norm)), A::I(hp.d_state as i32), A::F(hp.eps)]);
                self.mv(out, self.p(&b.o), self.p(&b.out), 1);
            }
            GMix::Attn { q, k, v, o, qn, kn, iq, ik, iqn, ikn } => {
                let (hd, nh, nkv) = (hp.hd, hp.n_head, hp.n_head_kv);
                let (kc, vc) = (self.p(ls.kc.as_ref().unwrap()), self.p(ls.vc.as_ref().unwrap()));
                let (ksc, vsc) = (self.p(ls.ks.as_ref().unwrap()), self.p(ls.vs.as_ref().unwrap()));
                self.mv(ik, self.p(&b.cur), self.p(&b.ikv), 1);
                let (kraw, pool) = (self.p(ls.kraw.as_ref().unwrap()), self.p(ls.pool.as_ref().unwrap()));
                self.launch("idx_store", (1, 1), hp.idx_dim as u32, &[A::P(self.p(&b.ikv)), A::P(kraw), A::P(pool), A::P(self.p(ikn)), A::P(slotp), A::P(self.p(&sq.kpos)), A::I(hp.idx_dim as i32), A::I(hp.kpool as i32), A::I(hp.rope_dims as i32), A::F(hp.rope_base), A::F(hp.eps)]);
                let ntop = hp.idx_top_k / hp.kpool;
                if shape.sparse {
                    self.mv(iq, self.p(&b.cur), self.p(&b.iqv), 1);
                    self.launch("idx_q", (hp.idx_heads as u32, 1), hp.idx_dim as u32, &[A::P(self.p(&b.iqv)), A::P(self.p(iqn)), A::P(posp), A::I(hp.idx_dim as i32), A::I(hp.rope_dims as i32), A::F(hp.rope_base), A::F(hp.eps)]);
                    self.launch("idx_score", (shape.nv_grid.div_ceil(4) as u32, 1), 128, &[A::P(self.p(&b.iqv)), A::P(pool), A::P(nvp), A::I(hp.idx_heads as i32), A::I(hp.idx_dim as i32), A::P(self.p(&b.score))]);
                }
                self.launch("idx_select", (1, 1), 1024, &[A::P(self.p(&b.score)), A::P(nvp), A::P(slotp), A::I(ntop as i32), A::I(hp.kpool as i32), A::P(self.p(&b.keep)), A::P(self.p(&b.nkeep))]);
                self.mv(q, self.p(&b.cur), self.p(&b.big), 1);
                self.mv(k, self.p(&b.cur), self.p(&b.kraw), 1);
                self.mv(v, self.p(&b.cur), self.p(&b.vraw), 1);
                self.launch(
                    "attn_prep",
                    ((nh + nkv) as u32, 1),
                    hd as u32,
                    &[A::P(self.p(&b.big)), A::P(self.p(&b.kraw)), A::P(self.p(&b.vraw)), A::P(self.p(qn)), A::P(self.p(kn)), A::P(self.p(&b.q)), A::P(self.p(&b.gatt)), A::P(kc), A::P(vc), A::P(ksc), A::P(vsc), A::P(posp), A::P(slotp), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I(hp.rope_dims as i32), A::F(hp.rope_base), A::F(hp.eps)],
                );
                // QSA never attends to more than the top blocks plus the tail, so the chunk grid is fixed
                let nch = (ntop * hp.kpool + hp.kpool).min(self.cap).div_ceil(CK);
                assert!(nch <= TCH_MAX && hd == 256 && nh / nkv == 8);
                self.launch(
                    "attn_tile_d",
                    (nkv as u32, nch as u32),
                    256,
                    &[A::P(self.p(&b.q)), A::P(kc), A::P(vc), A::P(ksc), A::P(vsc), A::P(self.p(&b.keep)), A::P(self.p(&b.nkeep)), A::I(nkv as i32), A::F(1.0 / (hd as f32).sqrt()), A::P(self.p(&b.pm)), A::P(self.p(&b.pl)), A::P(self.p(&b.pacc)), A::I(TCH_MAX as i32)],
                );
                self.launch("attn_reduce_t", (nh as u32, 1), hd as u32, &[A::P(self.p(&b.pm)), A::P(self.p(&b.pl)), A::P(self.p(&b.pacc)), A::P(self.p(&b.gatt)), A::P(self.p(&b.o)), A::I(hd as i32), A::I(TCH_MAX as i32), A::P(self.p(&b.nkeep))]);
                self.mv(o, self.p(&b.o), self.p(&b.out), 1);
            }
        }
        self.hc_post(&l.hc_attn, self.p(&b.out));
        self.hc_mix(&l.hc_ffn);
        self.moe_front(l);
    }

    fn ple(&self, p: &GPle, hist: &CudaSlice<f32>) {
        let hp = &self.r.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let b = &self.b;
        self.mv(&p.key, self.p(&b.pemb), self.p(&b.pkey), 1);
        self.mv(&p.value, self.p(&b.pemb), self.p(&b.pval), 1);
        self.launch("hc_norm", (hc as u32, 1), 256, &[A::P(self.p(&b.pkey)), A::P(self.p(&p.nk)), A::P(self.p(&b.pkey)), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
        self.launch("hc_norm", (hc as u32, 1), 256, &[A::P(self.p(&b.res)), A::P(self.p(&p.nq)), A::P(self.p(&b.pq)), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
        self.launch("ple_gate", (hc as u32, 1), 256, &[A::P(self.p(&b.pkey)), A::P(self.p(&b.pq)), A::P(self.p(&b.pval)), A::P(self.p(&b.pg)), A::I(n as i32), A::I(hc as i32)]);
        self.launch("hc_norm", (hc as u32, 1), 256, &[A::P(self.p(&b.pg)), A::P(self.p(&p.nc)), A::P(self.p(&b.pn)), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
        let c = hc * n;
        self.launch("ple_conv", (c.div_ceil(256) as u32, 1), 256, &[A::P(self.p(&b.res)), A::P(self.p(&b.pg)), A::P(self.p(&b.pn)), A::P(self.p(&p.conv)), A::P(self.p(hist)), A::I(c as i32), A::I(hp.ple_kern as i32), A::I(hp.ple_ngram as i32)]);
    }

    /// MoE, GPU part before the hand-off: router, copies of x | ids | wts to the host, the shared expert.
    fn moe_front(&self, l: &GLayer) {
        let hp = &self.r.hp;
        let (n, k) = (hp.n_embd, hp.n_used);
        let b = &self.b;
        let s = &self.s;
        self.mv(&l.router, self.p(&b.cur), self.p(&b.rl), 1);
        self.launch("router", (1, 1), hp.n_exp as u32, &[A::P(self.p(&b.rl)), A::I(hp.n_exp as i32), A::I(k as i32), A::P(self.p(&b.ids)), A::P(self.p(&b.wts))]);
        self.launch("stage_out", ((n + 2 * k).div_ceil(256) as u32, 1), 256, &[A::P(self.p(&b.cur)), A::P(self.p(&b.ids)), A::P(self.p(&b.wts)), A::P(self.stage.dev), A::I(n as i32), A::I(k as i32)]);
        // an external event-record node when captured into a graph, so the host can wait on it at replay
        let ev = self.handoff[self.layer_index(l)].cu_event();
        let mut r = unsafe { cudarc::driver::sys::cuEventRecordWithFlags(ev, s.cu_stream(), 1) }; // CU_EVENT_RECORD_EXTERNAL
        if r == cudarc::driver::sys::CUresult::CUDA_ERROR_ILLEGAL_STATE {
            // not capturing (INKCPP_NOGRAPH): a plain record
            r = unsafe { cudarc::driver::sys::cuEventRecord(ev, s.cu_stream()) };
        }
        assert_eq!(r, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuEventRecord");
        self.mv(&l.sh_gate, self.p(&b.cur), self.p(&b.sg), 1);
        self.mv(&l.sh_up, self.p(&b.cur), self.p(&b.su), 1);
        let ff = l.sh_gate.rows;
        self.launch("swiglu", (ff.div_ceil(256) as u32, 1), 256, &[A::P(self.p(&b.sg)), A::P(self.p(&b.su)), A::P(self.p(&b.sa)), A::I(ff as i32)]);
        self.mv(&l.sh_down, self.p(&b.sa), self.p(&b.sh), 1);
        if let Some(c) = l.cache.borrow().as_ref() {
            let pk = &l.cpu;
            let (gk, dk) = match pk.gu_ty {
                GType::IQ4_XS => ("mxgu_iq4_xs", "mxdn_q4_k"),
                _ => ("mxgu_q5_k", "mxdn_q5_k"),
            };
            let base = c.buf.va;
            self.launch(gk, (256, k as u32), 128, &[A::P(base), A::L(pk.unit as i64), A::L(pk.gr as i64), A::P(self.p(&b.ids)), A::P(l.map_d), A::I(k as i32), A::P(self.p(&b.cur)), A::L(n as i64), A::P(self.p(&b.gu))]);
            self.launch("swiglu_pairs", (2, k as u32), 256, &[A::P(self.p(&b.gu)), A::P(self.p(&b.h)), A::I(512), A::P(self.p(&b.ids)), A::P(l.map_d)]);
            self.launch(dk, ((n / 4) as u32, k as u32), 128, &[A::P(base), A::L(pk.unit as i64), A::L(pk.gr as i64), A::L(pk.dsb as i64), A::P(self.p(&b.ids)), A::P(l.map_d), A::P(self.p(&b.h)), A::P(self.p(&b.yd)), A::P(self.p(&b.wts)), A::I(n as i32)]);
        }
    }

    /// While the GPU works up to layer il's hand-off: guess il's experts from the previous layer's MoE input
    /// (`xprev`, rows of n) with il's router, and stream the likely CPU ones into the caches until the hand-off.
    fn prefetch_layer(&self, il: usize) -> Vec<usize> {
        let hp = &self.r.hp;
        let n = hp.n_embd;
        let l = &self.layers[il];
        let tp = std::time::Instant::now();
        let xs = self.xprev.borrow();
        let mut lg = vec![0f32; hp.n_exp];
        let mut best: Vec<(f32, usize)> = vec![];
        let map = l.map_h.borrow();
        for x in xs.chunks_exact(n) {
            cpuexp::router_logits(&self.pool, &l.router_h, x, &mut lg);
            let mut ix: Vec<usize> = (0..hp.n_exp).collect();
            ix.select_nth_unstable_by(self.pf_top, |&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
            for &e in &ix[..self.pf_top] {
                if map[e] < 0 {
                    // rank by the gap to the row's best logit
                    let gap = lg[e] - lg[ix[0]].max(lg[e]);
                    match best.iter_mut().find(|b| b.1 == e) {
                        Some(b) => b.0 = b.0.max(gap),
                        None => best.push((gap, e)),
                    }
                }
            }
        }
        drop(map);
        best.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let ex: Vec<usize> = best.iter().map(|b| b.1).collect();
        let ev = self.handoff[il].cu_event() as usize;
        let tq = std::time::Instant::now();
        let early = unsafe { cudarc::driver::sys::cuEventQuery(ev as cudarc::driver::sys::CUevent) } == cudarc::driver::sys::CUresult::CUDA_SUCCESS;
        if std::env::var_os("INKCPP_PF_NOFETCH").is_some() {
            return ex;
        }
        let seen = std::sync::Mutex::new(None);
        let touched = cpuexp::prefetch(&self.pool, &l.cpu, &ex, &|| unsafe {
            if std::env::var_os("INKCPP_PF_QUERY").is_some() {
                while cudarc::driver::sys::cuEventQuery(ev as cudarc::driver::sys::CUevent) == cudarc::driver::sys::CUresult::CUDA_ERROR_NOT_READY {
                    std::hint::spin_loop();
                }
            } else {
                cudarc::driver::sys::cuEventSynchronize(ev as cudarc::driver::sys::CUevent);
            }
            *seen.lock().unwrap() = Some(std::time::Instant::now());
        });
        if self.profiling() {
            let sn = seen.lock().unwrap().unwrap();
            let mut p = self.prof.borrow_mut();
            *p.entry("prefetch: exit lag").or_default() += sn.elapsed().as_secs_f64();
            *p.entry("prefetch: fetch until event").or_default() += (sn - tq).as_secs_f64();
        }
        if self.profiling() {
            let mut p = self.prof.borrow_mut();
            *p.entry("prefetch MB (count)").or_default() += touched as f64 / 1e9;
            *p.entry("prefetch: guess").or_default() += (tq - tp).as_secs_f64();
            *p.entry("prefetch: gpu done before fetch (count)").or_default() += early as u32 as f64 / 1e3;
        }
        ex
    }

    fn pf_stats(&self, guess: &[usize], cpu_ids: &[usize]) {
        if self.profiling() {
            let hit = cpu_ids.iter().filter(|e| guess.contains(e)).count();
            let mut p = self.prof.borrow_mut();
            *p.entry("prefetch hits (count)").or_default() += hit as f64 / 1e3;
        }
    }

    /// The CPU experts of the staged token into the pinned `back` buffer.
    fn cpu_experts(&self, l: &GLayer) {
        let hp = &self.r.hp;
        let (n, k) = (hp.n_embd, hp.n_used);
        let st = self.stage.s();
        if std::env::var_os("INKCPP_NOCPU").is_some() {
            return;
        }
        if let Ok(path) = std::env::var("INKCPP_TRACEIDS") {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
            let ids: Vec<String> = (0..k).map(|i| st[n + i].to_bits().to_string()).collect();
            writeln!(f, "{}", ids.join(" ")).unwrap();
        }
        let sel: Vec<(usize, f32)> = (0..k).map(|i| (st[n + i].to_bits() as usize, st[n + k + i])).filter(|&(e, _)| l.map_h.borrow()[e] < 0).collect();
        if self.profiling() {
            let mut p = self.prof.borrow_mut();
            *p.entry("pairs on cpu (count)").or_default() += sel.len() as f64 / 1e3;
            *p.entry("pairs total (count)").or_default() += k as f64 / 1e3;
        }
        cpuexp::moe(&self.pool, &l.cpu, &sel, &st[..n], self.back.s(), &mut self.scratch.borrow_mut());
    }

    fn routed(&self) -> Vec<usize> {
        let hp = &self.r.hp;
        let (n, k) = (hp.n_embd, hp.n_used);
        let st = self.stage.s();
        (0..k).map(|i| st[n + i].to_bits() as usize).collect()
    }

    /// MoE, GPU part after the hand-off: CPU result in, sum with the GPU experts and the gated shared expert, combine.
    fn moe_back(&self, l: &GLayer) {
        let hp = &self.r.hp;
        let (n, k) = (hp.n_embd, hp.n_used);
        let b = &self.b;
        self.launch("moe_sum", (n.div_ceil(256) as u32, 1), 256, &[A::P(self.p(&b.yd)), A::P(self.p(&b.ids)), A::P(l.map_d), A::I(k as i32), A::P(self.back.dev), A::P(self.p(&b.out)), A::I(n as i32), A::I(1)]);
        self.launch("shared_add", (1, 1), 256, &[A::P(self.p(&l.sh_gi)), A::P(self.p(&b.cur)), A::P(self.p(&b.sh)), A::P(self.p(&b.out)), A::I(n as i32)]);
        self.hc_post(&l.hc_ffn, self.p(&b.out));
    }
}

impl Q4Gpu<'_> {
    /// GB/s of the matvec kernel on the model's own matrices (one of each shape).
    pub fn bench_mv(&self) -> Result<()> {
        let l0 = &self.layers[0];
        let l3 = &self.layers[3];
        let mut cases: Vec<(&str, &DW)> = vec![("hc down_inject", &l0.hc_attn.down), ("hc up", &l0.hc_attn.up), ("router f32", &l0.router), ("sh gate", &l0.sh_gate), ("sh down", &l0.sh_down), ("output", &self.output)];
        if let GMix::Gdn { qkvz, out, ba, .. } = &l0.mix {
            cases.push(("gdn qkvz", qkvz));
            cases.push(("gdn out", out));
            cases.push(("gdn ba", ba));
        }
        if let GMix::Attn { q, o, k, .. } = &l3.mix {
            cases.push(("attn q", q));
            cases.push(("attn o", o));
            cases.push(("attn k", k));
        }
        let x = self.s.alloc_zeros::<f32>(4 * 16384)?;
        let y = self.s.alloc_zeros::<f32>(4 * 300000)?;
        let tl: Vec<usize> = std::env::var("INKCPP_MVT").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 2, 4]);
        for (pass, (nm, w)) in cases.iter().cycle().take(cases.len() * 2).enumerate() {
            let (nm, w) = (*nm, *w);
            let show = pass >= cases.len();
            let reps = if w.rows > 100_000 { 20 } else { 200 };
            let mut line = format!("{nm:16} {:?} {}x{}:", w.ty, w.rows, w.cols);
            for &t in &tl {
                self.s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                for _ in 0..reps {
                    if t == 1 { self.mv(w, self.p(&x), self.p(&y), 1) } else { self.gemm(w, self.p(&x), w.cols, self.p(&y), w.rows, t) }
                }
                let gr = self.s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?.context("graph")?;
                gr.launch()?;
                self.s.synchronize()?;
                let t0 = std::time::Instant::now();
                gr.launch()?;
                self.s.synchronize()?;
                let dt = t0.elapsed().as_secs_f64() / reps as f64;
                line += &format!("  t{t} {:7.1} us {:5.0} GB/s", dt * 1e6, w.buf.len() as f64 / dt / 1e9);
            }
            if show {
                println!("{line}");
            }
        }
        Ok(())
    }
}

impl Q4Gpu<'_> {
    /// Replay the cached decode graphs of `sq` back to back without hand-offs: pure GPU time per token.
    pub fn bench_graphs(&self, sq: &Seq) -> Result<()> {
        for (key, gs) in &sq.graphs {
            for _ in 0..3 {
                for g in gs {
                    g.launch()?;
                }
            }
            self.s.synchronize()?;
            let reps = 20;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for g in gs {
                    g.launch()?;
                }
            }
            self.s.synchronize()?;
            let dt = t0.elapsed().as_secs_f64() / reps as f64;
            let t1 = std::time::Instant::now();
            for _ in 0..reps {
                for g in gs {
                    g.launch()?;
                    self.s.synchronize()?;
                }
            }
            let dt2 = t1.elapsed().as_secs_f64() / reps as f64;
            println!("graphs {key:?}: {:.2} ms per token back to back, {:.2} ms with a sync after each segment", dt * 1e3, dt2 * 1e3);
        }
        Ok(())
    }
}

impl Q4Gpu<'_> {
    /// The standing workspace (decode-time users: verify, the MTP, small CPU-expert prefills): SMALL_ROWS rows, no
    /// expert stages. GPU prefills swap in a big one for their duration (prefill_ws / release_ws).
    fn ensure_prefill(&self) -> Result<()> {
        if self.pre.borrow().is_some() {
            return Ok(());
        }
        self.alloc_ws(SMALL_ROWS, self.cap / self.r.hp.kpool + 1, false)
    }

    /// Per-row f32 buffers of the workspace (row lengths) and fixed-size ones.
    /// Per-row buffers (name, floats, group) and fixed ones. Buffers of groups 1..3 (the PLE, the mixer, the MoE
    /// temporaries) are never live at once, so the groups share one region; group 0 has its own memory.
    fn ws_layout(&self) -> (Vec<(&'static str, usize, u8)>, Vec<(&'static str, usize)>) {
        let hp = &self.r.hp;
        let (n, hcn, k) = (hp.n_embd, hp.hc * hp.n_embd, hp.n_used);
        let rows = vec![
            ("res", hcn, 0), ("xn", hcn, 0), ("li", 512, 0), ("gate", hcn, 0), ("cur", n, 0), ("out", n, 0), ("emb", n, 0), ("pemb", 2048, 0), ("mh", hcn, 0),
            ("pkey", hcn, 1), ("pval", n, 1), ("pq", hcn, 1), ("pg", hcn, 1), ("pn", hcn, 1),
            ("big", 12288, 2), ("ba", 64, 2), ("c", 8192, 2), ("o", 4096, 2), ("kraw", 512, 2), ("vraw", 512, 2), ("q", 4096, 2), ("gatt", 4096, 2), ("iqv", 512, 2), ("ikv", 128, 2),
            ("rl", 256, 3), ("wts", k, 3), ("gu", k * 1024, 3), ("h", k * 512, 3), ("sg", 512, 3), ("su", 512, 3), ("sa", 512, 3), ("sh", n, 3),
        ];
        let fixed = vec![("mcat", MTP_CHUNK * hp.hc * 2 * n), ("logits2", 4 * hp.n_vocab), ("mg", RING * hcn), ("yd", 4 * k * n)];
        (rows, fixed)
    }
    /// floats per row: (group 0, the shared region)
    fn ws_row_floats(&self) -> (usize, usize) {
        let (r, _) = self.ws_layout();
        let own = r.iter().filter(|x| x.2 == 0).map(|x| x.1).sum();
        let shared = (1..=3u8).map(|g| r.iter().filter(|x| x.2 == g).map(|x| x.1).sum::<usize>()).max().unwrap();
        (own, shared)
    }

    /// VRAM a workspace of `rows` rows takes (score rows of nbmax, the int buffers, the stages when asked).
    fn ws_bytes(&self, rows: usize, nbmax: usize, stage: bool) -> usize {
        let hp = &self.r.hp;
        let (_, f) = self.ws_layout();
        let kmax = (hp.idx_top_k / hp.kpool) * hp.kpool + hp.kpool;
        let (own, shared) = self.ws_row_floats();
        let per_row = own + shared + nbmax + 2 * hp.n_used + kmax + 1 + 2;
        let lb = self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).map(|l| l.cpu.data.len()).max().unwrap();
        (rows * per_row + f.iter().map(|x| x.1).sum::<usize>()) * 4 + if stage { 2 * lb } else { 0 }
    }

    /// The workspace's device buffers for `rows` token rows (see ws_layout).
    #[allow(clippy::type_complexity)]
    fn ws_buffers(&self, rows: usize, nbmax: usize) -> Result<(HashMap<&'static str, D>, Vec<CudaSlice<f32>>, HashMap<&'static str, CudaSlice<i32>>)> {
        let hp = &self.r.hp;
        let s = &self.s;
        let k = hp.n_used;
        let kmax = (hp.idx_top_k / hp.kpool) * hp.kpool + hp.kpool;
        let (rl, fl) = self.ws_layout();
        let mut v = HashMap::new();
        let mut own = vec![];
        let (_, shared) = self.ws_row_floats();
        let region = s.alloc_zeros::<f32>(rows * shared)?;
        let mut goff = [0usize; 4];
        for (name, len, g) in rl {
            if g == 0 {
                let b = s.alloc_zeros::<f32>(rows * len)?;
                v.insert(name, self.p(&b));
                own.push(b);
            } else {
                v.insert(name, self.p(&region) + (rows * goff[g as usize] * 4) as u64);
                goff[g as usize] += len;
            }
        }
        own.push(region);
        for (name, len) in fl {
            let b = s.alloc_zeros::<f32>(len)?;
            v.insert(name, self.p(&b));
            own.push(b);
        }
        let b = s.alloc_zeros::<f32>(rows * nbmax)?;
        v.insert("score", self.p(&b));
        own.push(b);
        let mut i = HashMap::new();
        for (name, len) in [("ids", rows * k), ("offs", 260), ("order", rows * k), ("keep", rows * kmax), ("nkeep", rows), ("ps", 4), ("eptr", 2 * hp.n_exp), ("ssel", (self.layers.len() + 1) * hp.n_exp), ("urows", rows)] {
            i.insert(name, s.alloc_zeros::<i32>(len)?);
        }
        Ok((v, own, i))
    }

    /// The second half's workspace of a split verify (VMAX rows, allocated once: its graphs keep the addresses).
    fn ensure_vb(&self) -> Result<()> {
        if self.pre_b.borrow().is_some() {
            return Ok(());
        }
        let hp = &self.r.hp;
        let (n, k) = (hp.n_embd, hp.n_used);
        let (nbmax, kmax, copy) = {
            let pre = self.pre.borrow();
            let pb = pre.as_ref().unwrap();
            (pb.nbmax.max(self.cap / hp.kpool + 1), pb.kmax, pb.copy.clone())
        };
        let (v, own, i) = self.ws_buffers(VMAX, nbmax)?;
        let slot_of: Vec<i32> = (0..hp.n_exp as i32).collect();
        *self.pre_b.borrow_mut() = Some(Prefill {
            v,
            own,
            i,
            stage: None,
            rows: VMAX,
            copy,
            bounce: [pin_u8(&self.ctx, 64)?, pin_u8(&self.ctx, 64)?],
            hx: pin_mapped(&self.ctx, VMAX * (n + 2 * k))?,
            hy: pin_mapped(&self.ctx, VMAX * n)?,
            slot_of: self.s.memcpy_stod(&slot_of)?,
            nbmax,
            kmax,
        });
        Ok(())
    }

    /// (Re)build the workspace: `rows` token rows, score rows of `nbmax` blocks, expert stages when `stage`. The
    /// pinned host buffers and the copy stream outlive rebuilds (sized for self.ub rows).
    fn alloc_ws(&self, rows: usize, nbmax: usize, stage: bool) -> Result<()> {
        let hp = &self.r.hp;
        let s = &self.s;
        let (n, k) = (hp.n_embd, hp.n_used);
        let kmax = (hp.idx_top_k / hp.kpool) * hp.kpool + hp.kpool;
        let old = self.pre.borrow_mut().take();
        let (copy, bounce, hx, hy, slot_of) = match old {
            Some(p) => {
                let Prefill { v, own, i, stage, copy, bounce, hx, hy, slot_of, .. } = p;
                drop((v, own, i, stage));
                s.synchronize()?;
                (copy, bounce, hx, hy, slot_of)
            }
            None => {
                let slot_of: Vec<i32> = (0..hp.n_exp as i32).collect();
                (self.ctx.new_stream()?, [pin_u8(&self.ctx, BOUNCE)?, pin_u8(&self.ctx, BOUNCE)?], pin_mapped(&self.ctx, self.ub.max(SMALL_ROWS) * (n + 2 * k))?, pin_mapped(&self.ctx, self.ub.max(SMALL_ROWS) * n)?, s.memcpy_stod(&slot_of)?)
            }
        };
        let (v, own, i) = self.ws_buffers(rows, nbmax)?;
        let lb = self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).map(|l| l.cpu.data.len()).max().unwrap();
        let stage = if stage { Some([s.alloc_zeros::<u8>(lb)?, s.alloc_zeros::<u8>(lb)?]) } else { None };
        // captured graphs (the verify graphs of speculative decoding) hold this workspace's addresses: when a
        // rebuild moves any buffer, bump the epoch so check_epoch drops them (stale ones read and wrote freed
        // memory after a GPU prefill: CUDA_ERROR_ILLEGAL_ADDRESS or a silently corrupted trunk)
        let mut sig: Vec<u64> = v.values().copied().chain(i.values().map(|b| self.p(b))).collect();
        sig.extend([rows as u64, nbmax as u64]);
        sig.sort_unstable();
        if *self.ws_sig.borrow() != sig {
            self.epoch.set(self.epoch.get() + 1);
            *self.ws_sig.borrow_mut() = sig;
        }
        *self.pre.borrow_mut() = Some(Prefill { v, own, i, stage, rows, copy, bounce, hx, hy, slot_of, nbmax, kmax });
        if std::env::var_os("INKCPP_PREFILL_LOG").is_some() {
            let free = vram_free(&self.s)?;
            eprintln!("ws {rows} rows allocated: free {} MB after", free >> 20);
        }
        Ok(())
    }

    /// A GPU prefill of `t` tokens ending at position `end`: a workspace of up to self.ub rows with the expert stages,
    /// VRAM taken from the expert cache (prefill does not use it; release_ws gives it back).
    fn prefill_ws(&self, t: usize, end: usize) -> Result<()> {
        self.stop_refill()?;
        let nbmax = end / self.r.hp.kpool + 1;
        let mut rows = t.next_multiple_of(256).clamp(SMALL_ROWS, self.ub.max(SMALL_ROWS));
        // the standing workspace goes first so its VRAM counts
        if let Some(p) = self.pre.borrow_mut().as_mut() {
            p.v.clear();
            p.own.clear();
            p.i.clear();
            p.stage = None;
        }
        self.s.synchronize()?;
        loop {
            self.make_room(self.ws_bytes(rows, nbmax, true))?;
            if std::env::var_os("INKCPP_PREFILL_LOG").is_some() {
                let free = vram_free(&self.s)?;
                eprintln!("prefill ws: {rows} rows need {} MB, free {} MB", self.ws_bytes(rows, nbmax, true) >> 20, free >> 20);
            }
            match self.alloc_ws(rows, nbmax, true) {
                Ok(()) => {
                    // never run the card full: WDDM would page VRAM out
                    self.make_room(0)?;
                    return Ok(());
                }
                Err(e) if rows > SMALL_ROWS => {
                    eprintln!("inkcpp: prefill workspace of {rows} rows did not fit ({e}); trying {}", rows / 2);
                    rows /= 2;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// How a prefill (chunk) of t tokens runs its routed experts, the experts a split streams per layer, and the
    /// estimated seconds. The GPU-cached experts always run on the GPU. CPU: the rest batched on the CPU (RAM at
    /// ~40 GB/s, no workspace to set up). GPU: the rest streamed over PCIe (3.0 x8, ~6 GB/s: ~2.5 s for all of them,
    /// whatever the batch). Split: the experts with the most expected tokens streamed, the others on the CPU
    /// meanwhile, the streamed share chosen so that the PCIe time matches the CPU's plus the GPU's other work.
    fn plan_split(&self, t: usize) -> (PMode, Vec<Vec<bool>>, f64) {
        let hp = &self.r.hp;
        let (ne, k, nl) = (hp.n_exp, hp.n_used, self.layers.len());
        let cp = self.cpu_pair_s.get();
        let per = (2 * self.layers[0].cpu.unit) as f64 / PCIE_BPS;
        let mut cand = vec![];
        let mut c_all = 0.0;
        for (il, l) in self.layers.iter().enumerate() {
            let cache = l.cache.borrow();
            let map = l.map_h.borrow();
            let score: Vec<f64> = match cache.as_ref() {
                Some(c) => c.score.iter().map(|&x| x.max(0.0) as f64).collect(),
                None => vec![1.0; ne],
            };
            let tot: f64 = score.iter().sum::<f64>() + ne as f64 * 0.05;
            for e in 0..ne {
                if map[e] >= 0 {
                    continue;
                }
                let pairs = (t * k) as f64 * (score[e] + 0.05) / tot;
                let cost = cp * pairs + CPU_EXPERT_S * (1.0 - (-pairs).exp());
                c_all += cost;
                cand.push((il, e, cost));
            }
        }
        cand.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        let g = GPU_OTHER_S * t as f64;
        let mut sel = vec![vec![false; ne]; nl];
        let (mut p, mut c) = (0.0, c_all);
        for &(il, e, cost) in &cand {
            if p + per > g + c - cost {
                break;
            }
            sel[il][e] = true;
            p += per;
            c -= cost;
        }
        let split = p.max(g + c) + WS_SETUP_S;
        let cpu = g + c_all;
        let gpu = (cand.len() as f64 * per).max(GPU_ALL_S * t as f64) + WS_SETUP_S;
        self.praw.set([cpu, split, gpu]);
        let pc = self.pcorr.get();
        let (cpu, split, gpu) = (cpu * pc[0], split * pc[1], gpu * pc[2]);
        let forced = std::env::var("INKCPP_PREFILL").ok();
        let mode = match forced.as_deref() {
            Some("cpu") => PMode::Cpu,
            Some("gpu") => PMode::Gpu,
            Some("split") => PMode::Split,
            _ if cpu <= split && cpu <= gpu => PMode::Cpu,
            _ if split < gpu => PMode::Split,
            _ => PMode::Gpu,
        };
        if std::env::var_os("INKCPP_PREFILL_LOG").is_some() {
            let ns: usize = sel.iter().map(|l| l.iter().filter(|&&b| b).count()).sum();
            eprintln!("prefill plan for {t} tokens: cpu {cpu:.2} s, split {split:.2} s ({ns} of {} experts streamed), gpu {gpu:.2} s -> {mode:?}", cand.len());
        }
        (mode, sel, match mode { PMode::Cpu => cpu, PMode::Split => split, PMode::Gpu => gpu })
    }

    /// Back to the standing workspace after a GPU prefill; the freed VRAM goes to the expert cache again.
    fn release_ws(&self) -> Result<()> {
        // free the big one and hand its memory back to the card before the small one is carved out (else the pool
        // keeps half-used chunks the cache cannot have)
        if let Some(p) = self.pre.borrow_mut().as_mut() {
            p.v.clear();
            p.own.clear();
            p.i.clear();
            p.stage = None;
        }
        vram_free(&self.s)?;
        self.alloc_ws(SMALL_ROWS, self.cap / self.r.hp.kpool + 1, false)?;
        self.fill_cache_with(true)
    }

    /// Grow the expert cache into the free VRAM (keeping the margin).
    fn fill_cache(&self) -> Result<()> {
        self.fill_cache_with(false)
    }
    fn fill_cache_with(&self, bg: bool) -> Result<()> {
        self.stop_refill()?;
        let Some(n0) = self.layers[0].cache.borrow().as_ref().map(|c| c.slot_e.len()) else { return Ok(()) };
        self.s.synchronize()?;
        let free = vram_free(&self.s)?;
        let margin = std::env::var("INKCPP_VRAM_MARGIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(400) << 20;
        let per = 2 * self.layers[0].cpu.unit;
        let add = (free.saturating_sub(margin) / (per * self.layers.len())).min(self.r.hp.n_exp - n0);
        if add > 0 {
            if bg && std::env::var_os("INKCPP_SYNC_REFILL").is_none() {
                self.grow_cache_bg(add)?;
            } else {
                self.resize_cache(add as isize)?;
            }
        }
        Ok(())
    }

    fn gemm(&self, w: &DW, x: D, xs: usize, y: D, ys: usize, t: usize) {
        let rr: usize = std::env::var("INKCPP_M16RR").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let minrows: usize = std::env::var("INKCPP_M16MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        if (2..=4).contains(&t) && w.cols >= 512 && w.cols % 512 == 0 && w.rows >= minrows && std::env::var_os("INKCPP_NOM16B").is_none() {
            // 2-4 tokens (speculative verify, MTP): 4 rows per warp sharing the activations in registers
            let name = match w.ty {
                GType::F32 => "m16b_f32",
                GType::BF16 => "m16b_bf16",
                GType::Q8_0 => "m16b_r8",
                GType::Q5_K => "m16b_q5_k",
                GType::Q6_K => "m16b_q6_k",
                GType::IQ4_XS => "m16b_iq4_xs",
                GType::Q4_K => "m16b_q4_k",
                ty => panic!("no GPU matvec for {ty:?}"),
            };
            let name: &'static str = if rr == 2 { Box::leak(format!("{name}_2").into_boxed_str()) } else { name };
            self.launch(
                name,
                (w.rows.div_ceil(4 * rr) as u32, 1),
                128,
                &[A::P(self.p(&w.buf)), A::L(w.row_bytes as i64), A::L(w.sofs as i64), A::I(w.cols as i32), A::I(w.rows as i32), A::P(x), A::L(xs as i64), A::P(y), A::L(ys as i64), A::I(t as i32)],
            );
            return;
        }
        if t <= 8 {
            // small batches: the matvec kernel (weights read once for all t tokens)
            let name = match w.ty {
                GType::F32 => "m16_f32",
                GType::BF16 => "m16_bf16",
                GType::Q8_0 => "m16_r8",
                GType::Q5_K => "m16_q5_k",
                GType::Q6_K => "m16_q6_k",
                GType::IQ4_XS => "m16_iq4_xs",
                GType::Q4_K => "m16_q4_k",
                ty => panic!("no GPU matvec for {ty:?}"),
            };
            let lpr = (w.cols / 16).min(32);
            self.launch(
                name,
                (w.rows.div_ceil(4 * (32 / lpr)) as u32, 1),
                128,
                &[A::P(self.p(&w.buf)), A::L(w.row_bytes as i64), A::L(w.sofs as i64), A::I(w.cols as i32), A::I(w.rows as i32), A::P(x), A::L(xs as i64), A::P(y), A::L(ys as i64), A::I(t as i32), A::I(lpr as i32)],
            );
            return;
        }
        if w.ty != GType::F32 && tc() {
            // tensor cores: 128 rows x 128 (or 64) tokens per block
            let big = t > 64;
            let name = match (w.ty, big) {
                (GType::BF16, true) => "tg128_bf16",
                (GType::Q8_0, true) => "tg128_r8",
                (GType::Q5_K, true) => "tg128_q5_k",
                (GType::Q6_K, true) => "tg128_q6_k",
                (GType::IQ4_XS, true) => "tg128_iq4_xs",
                (GType::Q4_K, true) => "tg128_q4_k",
                (GType::BF16, false) => "tg64_bf16",
                (GType::Q8_0, false) => "tg64_r8",
                (GType::Q5_K, false) => "tg64_q5_k",
                (GType::Q6_K, false) => "tg64_q6_k",
                (GType::IQ4_XS, false) => "tg64_iq4_xs",
                (GType::Q4_K, false) => "tg64_q4_k",
                (ty, _) => panic!("no GPU gemm for {ty:?}"),
            };
            self.launch(
                name,
                (w.rows.div_ceil(128) as u32, t.div_ceil(if big { 128 } else { 64 }) as u32),
                256,
                &[A::P(self.p(&w.buf)), A::L(w.row_bytes as i64), A::L(w.sofs as i64), A::I(w.cols as i32), A::I(w.rows as i32), A::P(x), A::L(xs as i64), A::P(y), A::L(ys as i64), A::I(t as i32)],
            );
            if std::env::var_os("INKCPP_TCCHECK").is_some() {
                let old = match w.ty { GType::BF16 => "g_bf16", GType::Q8_0 => "g_r8", GType::Q5_K => "g_q5_k", GType::Q6_K => "g_q6_k", GType::IQ4_XS => "g_iq4_xs", _ => "g_q4_k" };
                let y2 = self.s.alloc_zeros::<f32>(t * ys).unwrap();
                self.launch(old, (w.rows.div_ceil(64) as u32, t.div_ceil(64) as u32), 256, &[A::P(self.p(&w.buf)), A::L(w.row_bytes as i64), A::L(w.sofs as i64), A::I(w.cols as i32), A::I(w.rows as i32), A::P(x), A::L(xs as i64), A::P(self.p(&y2)), A::L(ys as i64), A::I(t as i32)]);
                let mut a = vec![0f32; t * ys];
                let b = self.s.clone_dtoh(&y2).unwrap();
                unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut a[..], y, self.s.cu_stream()) }.unwrap();
                self.s.synchronize().unwrap();
                let (mut md, mut mx, mut se, mut sr) = (0f32, 0f32, 0f64, 0f64);
                for ti in 0..t {
                    for r in 0..w.rows {
                        let (p, q) = (a[ti * ys + r], b[ti * ys + r]);
                        md = md.max((p - q).abs());
                        mx = mx.max(q.abs());
                        se += ((p - q) as f64).powi(2);
                        sr += (q as f64).powi(2);
                    }
                }
                eprintln!("tccheck {:?} {}x{} t={t}: max|d| {md:.4} max|y| {mx:.3} rel rms {:.5}", w.ty, w.rows, w.cols, (se / sr.max(1e-30)).sqrt());
            }
            return;
        }
        let name = match w.ty {
            GType::F32 => "g_f32",
            GType::BF16 => "g_bf16",
            GType::Q8_0 => "g_r8",
            GType::Q5_K => "g_q5_k",
            GType::Q6_K => "g_q6_k",
            GType::IQ4_XS => "g_iq4_xs",
            GType::Q4_K => "g_q4_k",
            ty => panic!("no GPU gemm for {ty:?}"),
        };
        self.launch(
            name,
            (w.rows.div_ceil(64) as u32, t.div_ceil(64) as u32),
            256,
            &[A::P(self.p(&w.buf)), A::L(w.row_bytes as i64), A::L(w.sofs as i64), A::I(w.cols as i32), A::I(w.rows as i32), A::P(x), A::L(xs as i64), A::P(y), A::L(ys as i64), A::I(t as i32)],
        );
    }

    /// Feed `toks` in batches of up to `ub`; returns the last token's top `k` logits.
    pub fn prefill(&self, sq: &mut Seq, toks: &[u32], k: usize) -> Result<Vec<(f32, u32)>> {
        self.prefill_with(sq, toks, k, &mut |_| true)?.context("cancelled")
    }

    /// As `prefill`, calling `progress(tokens done)` after every batch; when it returns false the prefill stops
    /// (the sequence then holds the batches done so far) and None is returned.
    pub fn prefill_with(&self, sq: &mut Seq, toks: &[u32], k: usize, progress: &mut dyn FnMut(usize) -> bool) -> Result<Option<Vec<(f32, u32)>>> {
        if toks.is_empty() {
            bail!("nothing to prefill");
        }
        if toks.len() <= 2 {
            let mut r = vec![];
            for (i, &t) in toks.iter().enumerate() {
                // keep the MTP in step: the pair (h_{P-1}, t) before t goes in at position P
                if self.mtp.is_some() {
                    self.ensure_prefill()?;
                    self.mtp_flush(sq)?;
                    let pos = sq.toks.len();
                    if pos > 0 && sq.mtp.as_ref().is_some_and(|m| m.next != usize::MAX && m.next + 1 == pos) {
                        let hl = self.p(&sq.hlast);
                        self.mtp_feed(sq, hl, &[t], pos, false)?;
                    }
                }
                r = self.step(sq, t, if i + 1 == toks.len() { k.max(1) } else { 0 })?;
            }
            progress(toks.len());
            return Ok(Some(r));
        }
        self.ensure_prefill()?;
        sq.mtp_from = (sq.toks.len() + toks.len()).saturating_sub(MTP_HIST);
        let mode = self.plan_split(toks.len().min(self.ub.max(SMALL_ROWS))).0;
        let gpu = mode != PMode::Cpu;
        let plog = std::env::var_os("INKCPP_PREFILL_LOG").is_some();
        let tw = std::time::Instant::now();
        let mut done = 0;
        let p0 = sq.toks.len();
        let ntok = toks.len();
        let hist: Vec<u32> = sq.toks.iter().chain(toks).copied().collect();
        // equal chunks: every GPU chunk streams all the experts once, so a short last one costs nearly a full one
        let plan = |rows: usize| ntok.div_ceil(ntok.div_ceil(rows));
        let guess = if gpu { ntok.next_multiple_of(256).clamp(SMALL_ROWS, self.ub.max(SMALL_ROWS)) } else { self.pre.borrow().as_ref().unwrap().rows };
        let mut setup_err = None;
        let r = std::thread::scope(|sc| -> Result<bool> {
            // the chunks' host inputs (the PLE rows come from an 11 GB memory-mapped table: page faults) are made by
            // a thread, from before the workspace setup on and then a chunk ahead of the GPU
            let (qtx, qrx) = std::sync::mpsc::channel::<(usize, usize)>();
            let (itx, irx) = std::sync::mpsc::channel::<(usize, usize, ChunkInputs)>();
            let (r, hist) = (&self.r, &hist);
            sc.spawn(move || {
                for (a, b) in qrx {
                    if itx.send((a, b, chunk_inputs(r, hist, p0 + a, p0 + b))).is_err() {
                        break;
                    }
                }
            });
            let mut pending = std::collections::VecDeque::new();
            let first = (0, plan(guess).min(ntok));
            qtx.send(first).ok();
            pending.push_back(first);
            if gpu {
                let st = self.ensure_kv(sq, p0 + ntok).and_then(|_| self.prefill_ws(ntok, p0 + ntok));
                if let Err(e) = st {
                    setup_err = Some(e);
                    return Ok(false);
                }
                if plog {
                    eprintln!("prefill setup {:.2} s", tw.elapsed().as_secs_f64());
                }
            }
            let rows = plan(self.pre.borrow().as_ref().unwrap().rows);
            while done < ntok {
                let t = (ntok - done).min(rows);
                let want = (done, done + t);
                if !pending.contains(&want) {
                    qtx.send(want).ok();
                    pending.push_back(want);
                }
                if done + t < ntok {
                    let next = (done + t, done + t + (ntok - done - t).min(rows));
                    qtx.send(next).ok();
                    pending.push_back(next);
                }
                let inp = loop {
                    let (a, b, inp) = irx.recv().context("input thread stopped")?;
                    pending.retain(|&x| x != (a, b));
                    if (a, b) == want {
                        break inp;
                    }
                };
                self.prefill_chunk(sq, &toks[done..done + t], inp, mode)?;
                done += t;
                if !progress(done) && done < ntok {
                    self.s.synchronize()?;
                    return Ok(false);
                }
            }
            Ok(true)
        });
        if let Some(e) = setup_err {
            return Err(e);
        }
        if plog {
            eprintln!("prefill chunks done at {:.2} s", tw.elapsed().as_secs_f64());
        }
        if gpu {
            let tr = std::time::Instant::now();
            self.release_ws()?;
            if plog {
                eprintln!("prefill release {:.2} s", tr.elapsed().as_secs_f64());
            }
        }
        if !r? {
            return Ok(None);
        }
        // the head on the last token: hand its residual to the decode buffers and run the head there
        let hp = &self.r.hp;
        let hcn = hp.hc * hp.n_embd;
        let pre = self.pre.borrow();
        let pb = pre.as_ref().unwrap();
        let _ = pb;
        unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(&self.b.res), self.p(&sq.hlast), hcn * 4, self.s.cu_stream()) }?;
        if k == 0 {
            self.s.synchronize()?;
            return Ok(Some(vec![]));
        }
        let b = &self.b;
        self.hc_mix(&self.head);
        self.mv(&self.output, self.p(&b.cur), self.p(&b.logits), 1);
        self.topk(k);
        let h = self.host_tk.s();
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(&mut h[..k], self.p(&b.tkv), self.s.cu_stream())?;
            cudarc::driver::result::memcpy_dtoh_async(&mut h[64..64 + k], self.p(&b.tki), self.s.cu_stream())?;
        }
        self.s.synchronize()?;
        Ok(Some((0..k).map(|i| (h[i], h[64 + i].to_bits())).collect()))
    }

    fn prefill_chunk(&self, sq: &mut Seq, toks: &[u32], inp: ChunkInputs, mode: PMode) -> Result<()> {
        self.mtp_flush(sq)?;
        // host and device expert maps agree from here (the cached experts may run part of the MoE)
        self.cache_activate()?;
        let hp = self.r.hp.clone();
        let (n, hc, hcn, kx) = (hp.n_embd, hp.hc, hp.hc * hp.n_embd, hp.n_used);
        let t = toks.len();
        let pos0 = sq.toks.len();
        if pos0 + t > self.cap {
            bail!("context full ({} tokens)", self.cap);
        }
        self.ensure_kv(sq, pos0 + t)?;
        let pre = self.pre.borrow();
        let pb = pre.as_ref().unwrap();
        let s = &self.s;
        let v = |k: &str| pb.v[k];
        let iv = |k: &str| self.p(&pb.i[k]);
        let nl = self.layers.len();
        let mode = if pb.stage.is_none() { PMode::Cpu } else { mode };
        let stream = mode != PMode::Cpu;
        // a split prefill streams only the experts plan_split picks (per layer); the device gets the choice
        let (_, sel_now, _) = self.plan_split(t);
        let raw = self.praw.get();
        let splan = if mode == PMode::Split { Some(sel_now) } else { None };
        if let Some(p) = &splan {
            let flat: Vec<i32> = p.iter().flat_map(|l| l.iter().map(|&b| b as i32)).collect();
            self.htod(iv("ssel"), &flat)?;
        }
        let (mut cpu_time, mut cpu_pairs, mut cpu_experts) = (0f64, 0usize, 0usize);
        // a copy thread streams the layers' experts two stages ahead of the compute
        let (jtx, jrx) = std::sync::mpsc::channel();
        let (dtx, drx) = std::sync::mpsc::channel();
        std::thread::scope(|sc| -> Result<()> {
        let job = Copier {
            ctx: self.ctx.clone(),
            copy: pb.copy.clone(),
            // (no stages in a CPU-expert prefill: the copier is not started then)
            stages: pb.stage.as_ref().map(|st| [self.p(&st[0]), self.p(&st[1])]).unwrap_or([0, 0]),
            bounce: [(pb.bounce[0].ptr as usize, BOUNCE), (pb.bounce[1].ptr as usize, BOUNCE)],
            layers: self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).map(|l| &l.cpu.data[..]).collect(),
            runs: self
                .layers
                .iter()
                .chain(self.mtp.as_ref().map(|m| &m.layer))
                .enumerate()
                .map(|(il, l)| {
                    if il == nl {
                        // the MTP layer: all of it
                        return vec![(0, l.cpu.data.len())];
                    }
                    // runs of experts the cache does not hold (those run from the cache) and, in a split prefill,
                    // that the plan streams
                    let esz = 2 * l.cpu.unit;
                    let map = l.map_h.borrow();
                    let mut runs: Vec<(usize, usize)> = vec![];
                    for e in 0..hp.n_exp {
                        if map[e] >= 0 || splan.as_ref().is_some_and(|p| !p[il][e]) {
                            continue;
                        }
                        match runs.last_mut() {
                            Some(r) if r.0 + r.1 == e * esz => r.1 += esz,
                            _ => runs.push((e * esz, esz)),
                        }
                    }
                    runs
                })
                .collect(),
        };
        let streamed: usize = if stream { job.runs[..nl].iter().flatten().map(|r| r.1).sum() } else { 0 };
        // the MTP's catch-up after this chunk runs its MoE on the GPU from a stage (streamed after the last layer)
        let mtp_gpu = stream && nl >= 2 && self.mtp.is_some() && pos0 + t > sq.mtp_from && t > 1 && std::env::var_os("INKCPP_MTP_NOPROMPT").is_none() && std::env::var_os("INKCPP_MTP_CPU").is_none();
        let tchunk = std::time::Instant::now();
        let cp = if !stream {
            drop((job, jrx, dtx));
            None
        } else {
            let h = sc.spawn(move || job.run(jrx, dtx));
            // the stages may still be read by the last chunk's (or the MTP's) kernels
            jtx.send((0, Some(s.record_event(None)?))).ok();
            if nl > 1 {
                jtx.send((1, Some(s.record_event(None)?))).ok();
            }
            Some(h)
        };
        // host inputs (made ahead by prefill_with's input thread)
        self.htod(v("emb"), &inp.e)?;
        if !inp.pe.is_empty() {
            self.htod(v("pemb"), &inp.pe)?;
        }
        sq.toks.extend_from_slice(toks);
        if std::env::var_os("INKCPP_PREFILL_LOG").is_some() {
            eprintln!("prefill chunk of {t}: host inputs took {:.0} ms (ahead)", inp.ms);
        }
        let kp: Vec<i32> = (pos0..pos0 + t).map(|p| p as i32).collect();
        self.htod(self.p(&sq.kpos) + (pos0 * 4) as u64, &kp)?;
        self.htod(iv("ps"), &[pos0 as i32, pos0 as i32])?;
        let ps = iv("ps");
        let ntop = hp.idx_top_k / hp.kpool;
        let sparse = (pos0 + t) / hp.kpool > ntop;
        let g = |x: u32| x.max(1);
        self.launch("hc_init", (n.div_ceil(256) as u32, t as u32), 256, &[A::P(v("emb")), A::P(v("res")), A::I(n as i32), A::I(hc as i32)]);
        for il in 0..nl {
            let l = &self.layers[il];
            let ls = &sq.layers[il];
            if let Some(p) = &l.ple {
                self.gemm(&p.key, v("pemb"), 2048, v("pkey"), hcn, t);
                self.gemm(&p.value, v("pemb"), 2048, v("pval"), n, t);
                self.launch("hc_norm", ((hc * t) as u32, 1), 256, &[A::P(v("pkey")), A::P(self.p(&p.nk)), A::P(v("pkey")), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
                self.launch("hc_norm", ((hc * t) as u32, 1), 256, &[A::P(v("res")), A::P(self.p(&p.nq)), A::P(v("pq")), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
                self.launch("ple_gate", (hc as u32, t as u32), 256, &[A::P(v("pkey")), A::P(v("pq")), A::P(v("pval")), A::P(v("pg")), A::I(n as i32), A::I(hc as i32)]);
                self.launch("hc_norm", ((hc * t) as u32, 1), 256, &[A::P(v("pg")), A::P(self.p(&p.nc)), A::P(v("pn")), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
                self.launch("ple_conv_seq", (hcn.div_ceil(256) as u32, 1), 256, &[A::P(v("res")), A::P(v("pg")), A::P(v("pn")), A::P(self.p(&p.conv)), A::P(self.p(&sq.ple_hist)), A::I(hcn as i32), A::I(hp.ple_kern as i32), A::I(hp.ple_ngram as i32), A::I(t as i32), A::P(0), A::I(0)]);
            }
            self.hc_mix_t(pb, &l.hc_attn, t);
            match &l.mix {
                GMix::Gdn { qkvz, ba, conv, dt, a, norm, out } => {
                    let ch = hp.d_state * hp.n_kh * 2 + hp.d_state * hp.n_vh;
                    self.gemm(qkvz, v("cur"), n, v("big"), qkvz.rows, t);
                    self.gemm(ba, v("cur"), n, v("ba"), 64, t);
                    self.launch("gdn_conv_seq", (ch.div_ceil(256) as u32, 1), 256, &[A::P(v("big")), A::L(qkvz.rows as i64), A::P(self.p(conv)), A::P(self.p(ls.hist.as_ref().unwrap())), A::P(v("c")), A::I(ch as i32), A::I(t as i32), A::P(0), A::I(0)]);
                    if std::env::var_os("INKCPP_OLDSCAN").is_some() {
                        self.launch(
                            "gdn_step_seq",
                            (hp.n_vh as u32, 1),
                            256,
                            &[A::P(v("c")), A::I(ch as i32), A::P(v("ba")), A::L(64), A::P(self.p(dt)), A::P(self.p(a)), A::P(self.p(ls.m.as_ref().unwrap())), A::P(v("o")), A::I(hp.n_kh as i32), A::I(hp.n_vh as i32), A::I(hp.d_state as i32), A::F(hp.eps), A::I(t as i32), A::P(0), A::I(0)],
                        );
                    } else {
                        // q, k normalized and the gates made in place, then the state rows in parallel
                        let rr: usize = std::env::var("INKCPP_SCAN_R").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                        assert!(hp.d_state % (32 * rr.max(1)) == 0 && hp.d_state <= 1024);
                        self.launch("gdn_prep", ((2 * hp.n_kh) as u32, t as u32), hp.d_state as u32, &[A::P(v("c")), A::I(ch as i32), A::P(v("ba")), A::L(64), A::P(self.p(dt)), A::P(self.p(a)), A::I(hp.n_kh as i32), A::I(hp.n_vh as i32), A::I(hp.d_state as i32), A::F(hp.eps)]);
                        if rr == 0 {
                            assert!(hp.d_state == 128);
                            self.launch("gdn_scan_s", ((hp.n_vh * 2) as u32, 1), 256, &[A::P(v("c")), A::I(ch as i32), A::P(v("ba")), A::L(64), A::P(self.p(ls.m.as_ref().unwrap())), A::P(v("o")), A::I(hp.n_kh as i32), A::I(hp.n_vh as i32), A::I(t as i32)]);
                        } else {
                        self.launch(
                            match rr { 1 => "gdn_scan1", 4 => "gdn_scan4", _ => "gdn_scan2" },
                            ((hp.n_vh * hp.d_state / (32 * rr.max(1))) as u32, 1),
                            256,
                            &[A::P(v("c")), A::I(ch as i32), A::P(v("ba")), A::L(64), A::P(self.p(ls.m.as_ref().unwrap())), A::P(v("o")), A::I(hp.n_kh as i32), A::I(hp.n_vh as i32), A::I(hp.d_state as i32), A::I(t as i32), A::P(0)],
                        );
                        }
                    }
                    self.launch("gdn_out_seq", (hp.n_vh as u32, t as u32), 128, &[A::P(v("o")), A::P(v("big") + (ch * 4) as u64), A::L(qkvz.rows as i64), A::P(self.p(norm)), A::I(hp.d_state as i32), A::I(hp.n_vh as i32), A::F(hp.eps)]);
                    self.gemm(out, v("o"), out.cols, v("out"), n, t);
                }
                GMix::Attn { .. } => self.attn_t(pb, &l.mix, ls, self.p(&sq.kpos), ps, t, sparse, (pos0 + t) / hp.kpool),
            }
            self.hc_post_t(pb, &l.hc_attn, t);
            self.hc_mix_t(pb, &l.hc_ffn, t);
            // MoE: router, sort pairs by expert, streamed experts on the GPU, shared expert
            self.gemm(&l.router, v("cur"), n, v("rl"), hp.n_exp, t);
            self.launch("router", (t as u32, 1), hp.n_exp as u32, &[A::P(v("rl")), A::I(hp.n_exp as i32), A::I(kx as i32), A::P(iv("ids")), A::P(v("wts"))]);
            let np = t * kx;
            self.launch("pair_sort", (1, 1), 1024, &[A::P(iv("ids")), A::I(np as i32), A::I(hp.n_exp as i32), A::P(iv("offs")), A::P(iv("order"))]);
            // an expert gets at most t tokens: a fixed grid, empty tiles exit at once (no host round trip)
            let maxc = t;
            if std::env::var_os("INKCPP_STATS").is_some() {
                let mut ids = vec![0i32; np];
                unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut ids[..], iv("ids"), s.cu_stream()) }?;
                s.synchronize()?;
                let mut st = self.stats.borrow_mut();
                st.resize(nl * hp.n_exp, 0);
                for &e in &ids {
                    st[il * hp.n_exp + e as usize] += 1;
                }
            }
            // routed experts: the GPU runs the cached ones (from the cache) and the streamed ones (from the stage),
            // the CPU the rest (batched, meanwhile); see PMode
            {
                let pk = &l.cpu;
                let (gu_k, dn_k) = match (pk.gu_ty, pk.dn_ty) {
                    (GType::IQ4_XS, GType::Q4_K) => ("tgu_iq4_xs", "tdn_q4_k"),
                    (GType::Q5_K, GType::Q5_K) => ("tgu_q5_k", "tdn_q5_k"),
                    other => bail!("no prefill expert kernels for {other:?}"),
                };
                let base = if stream {
                    let copied = drx.recv().context("expert copy thread stopped")?;
                    s.wait(&copied)?;
                    self.p(&pb.stage.as_ref().unwrap()[il % 2])
                } else {
                    0
                };
                let cache = l.cache.borrow();
                let map = l.map_h.borrow();
                let (mp, cva) = match cache.as_ref() {
                    Some(c) if !c.slot_e.is_empty() && std::env::var_os("INKCPP_PREFILL_NOCACHE").is_none() => (l.map_d, c.buf.va),
                    _ => (0, 0),
                };
                let cpu_part = mode != PMode::Gpu;
                if cpu_part {
                    // x | ids | wts to the host through mapped memory
                    let (sx, sids, swts) = (pb.hx.dev, pb.hx.dev + (t * n * 4) as u64, pb.hx.dev + ((t * n + np) * 4) as u64);
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(sx, v("cur"), t * n * 4, s.cu_stream())?;
                        cudarc::driver::result::memcpy_dtod_async(sids, iv("ids"), np * 4, s.cu_stream())?;
                        cudarc::driver::result::memcpy_dtod_async(swts, v("wts"), np * 4, s.cu_stream())?;
                    }
                    s.synchronize()?;
                }
                let sel = if mode == PMode::Split { iv("ssel") + (il * hp.n_exp * 4) as u64 } else { 0 };
                let tiles = maxc.div_ceil(64) as u32;
                self.launch("exp_ptrs", (hp.n_exp.div_ceil(256) as u32, 1), 256, &[A::P(mp), A::I(hp.n_exp as i32), A::P(cva), A::P(base), A::L((2 * pk.unit) as i64), A::P(iv("eptr")), A::P(sel)]);
                self.launch3(gu_k, (8, tiles, hp.n_exp as u32), 256, &[A::P(iv("eptr")), A::L(pk.unit as i64), A::L(pk.gr as i64), A::P(iv("offs")), A::P(iv("order")), A::I(kx as i32), A::P(v("cur")), A::L(n as i64), A::P(v("gu"))]);
                self.launch("xswiglu", ((np * 512).div_ceil(256) as u32, 1), 256, &[A::P(v("gu")), A::P(v("h")), A::I(np as i32)]);
                unsafe { cudarc::driver::result::memset_d8_async(v("out"), 0, t * n * 4, s.cu_stream()) }?;
                self.launch3(dn_k, ((n / 128) as u32, tiles, hp.n_exp as u32), 256, &[A::P(iv("eptr")), A::L(pk.unit as i64), A::L(pk.gr as i64), A::L(pk.dsb as i64), A::P(iv("offs")), A::P(iv("order")), A::I(kx as i32), A::P(v("h")), A::P(v("wts")), A::P(v("out")), A::I(n as i32)]);
                if stream {
                    // the stage of this layer is free once its kernels ran: the copier may fill it two layers on
                    if il + 2 < nl {
                        jtx.send((il + 2, Some(s.record_event(None)?))).ok();
                    } else if il + 2 == nl && mtp_gpu {
                        jtx.send((nl, Some(s.record_event(None)?))).ok();
                    }
                }
                if cpu_part {
                    let hx = pb.hx.s();
                    let (x, rest) = hx.split_at(t * n);
                    let on_gpu = |e: usize| (mp != 0 && map[e] >= 0) || (stream && splan.as_ref().map_or(true, |p| p[il][e]));
                    let pairs: Vec<(usize, usize, f32)> = (0..np).map(|i| (i / kx, rest[i].to_bits() as usize, rest[np + i])).filter(|p| !on_gpu(p.1)).collect();
                    let tc0 = std::time::Instant::now();
                    let used = cpuexp::moe_batch_rows(&self.pool, &l.cpu, x, t, &pairs, pb.hy.s());
        self.mtp_count(&pairs);
                    let dtc = tc0.elapsed().as_secs_f64();
                    cpu_time += dtc;
                    cpu_pairs += pairs.len();
                    let ue = {
                        let mut u = vec![false; hp.n_exp];
                        pairs.iter().for_each(|p| u[p.1] = true);
                        u.iter().filter(|&&b| b).count()
                    };
                    cpu_experts += ue;
                    if std::env::var_os("INKCPP_CPU_LOG").is_some() {
                        eprintln!("layer {il}: CPU {} pairs, {ue} experts, {:.1} ms", pairs.len(), dtc * 1e3);
                    }
                    if !used.is_empty() {
                        let ur: Vec<i32> = used.iter().map(|&x| x as i32).collect();
                        self.htod(iv("urows"), &ur)?;
                        self.launch("add_rows", (n.div_ceil(256) as u32, used.len() as u32), 256, &[A::P(v("out")), A::P(pb.hy.dev), A::P(iv("urows")), A::I(n as i32)]);
                    }
                }
            }
            self.gemm(&l.sh_gate, v("cur"), n, v("sg"), 512, t);
            self.gemm(&l.sh_up, v("cur"), n, v("su"), 512, t);
            self.launch("swiglu", ((t * 512).div_ceil(256) as u32, 1), 256, &[A::P(v("sg")), A::P(v("su")), A::P(v("sa")), A::I((t * 512) as i32)]);
            self.gemm(&l.sh_down, v("sa"), 512, v("sh"), n, t);
            self.launch("shared_add", (t as u32, 1), 256, &[A::P(self.p(&l.sh_gi)), A::P(v("cur")), A::P(v("sh")), A::P(v("out")), A::I(n as i32)]);
            self.hc_post_t(pb, &l.hc_ffn, t);
        }
        // learn how far this mode's plan was off (chunk time against the raw plan without the workspace setup)
        if t >= 64 {
            s.synchronize()?;
            let mi = match mode { PMode::Cpu => 0, PMode::Split => 1, PMode::Gpu => 2 };
            let planned = if mi == 0 { raw[0] } else { (raw[mi] - WS_SETUP_S).max(0.05) };
            let ratio = (tchunk.elapsed().as_secs_f64() / planned).clamp(0.4, 5.0);
            let mut pc = self.pcorr.get();
            pc[mi] = 0.5 * pc[mi] + 0.5 * ratio;
            self.pcorr.set(pc);
            if std::env::var_os("INKCPP_PREFILL_LOG").is_some() {
                eprintln!("prefill plan correction now cpu {:.2} split {:.2} gpu {:.2}", pc[0], pc[1], pc[2]);
            }
        }
        if cpu_pairs > 0 {
            // calibrate the split plan's CPU cost (seconds per (token, expert) pair and per expert touched)
            let per = (cpu_time - CPU_EXPERT_S * cpu_experts as f64).max(cpu_time * 0.2) / cpu_pairs as f64;
            self.cpu_pair_s.set(0.7 * self.cpu_pair_s.get() + 0.3 * per);
        }
        if std::env::var_os("INKCPP_PREFILL_LOG").is_some() {
            s.synchronize()?;
            eprintln!(
                "prefill chunk {t} tokens at {pos0} ({mode:?}): {:.2} s, {:.2} GB streamed, CPU {cpu_pairs} pairs in {cpu_time:.2} s ({:.1} us/pair est)",
                tchunk.elapsed().as_secs_f64(),
                streamed as f64 / 1e9,
                self.cpu_pair_s.get() * 1e6
            );
        }
        if mtp_gpu {
            let ev = drx.recv().context("expert copy thread stopped")?;
            s.wait(&ev)?;
            self.mtp_stage.set(Some(self.p(&pb.stage.as_ref().unwrap()[nl % 2])));
        }
        drop(jtx);
        if let Some(cp) = cp {
            cp.join().map_err(|_| anyhow::anyhow!("copy thread panicked"))??;
        }
        Ok(())
        })?;
        // keep the trunk residuals (the MTP's h); the last one becomes hlast after the MTP took the pair before it
        unsafe { cudarc::driver::result::memcpy_dtod_async(v("mh"), v("res"), t * hcn * 4, s.cu_stream()) }?;
        let mh = v("mh");
        drop(pre);
        let tm = std::time::Instant::now();
        let r = self.mtp_catch_up(sq, mh, pos0, toks);
        self.mtp_stage.set(None);
        r?;
        if std::env::var_os("INKCPP_PREFILL_LOG").is_some() {
            self.s.synchronize()?;
            eprintln!("mtp catch-up {:.2} s", tm.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// Trunk positions pos0..pos0+t were just fed (their residuals at `h` [t][hc*n]): give the MTP the pairs
    /// (h_j, x_{j+1}) it can now see and make hlast the last residual. A lagging MTP restarts its history here.
    /// An accepted draft's MTP pair still pending from the last speculative round: feed it (its h is verify row 0).
    pub fn mtp_flush(&self, sq: &mut Seq) -> Result<()> {
        sq.mtp_pending = None;
        let l = sq.toks.len();
        if l >= 2 && sq.mtp.as_ref().is_some_and(|m| m.next != usize::MAX && m.next <= l - 2) {
            self.ensure_prefill()?;
            self.mtp_ring_feed(sq, l - 2, None, false)?;
        }
        Ok(())
    }

    fn mtp_catch_up(&self, sq: &mut Seq, h: D, pos0: usize, toks: &[u32]) -> Result<()> {
        let hcn = self.r.hp.hc * self.r.hp.n_embd;
        let t = toks.len();
        if pos0 + t <= sq.mtp_from {
            // too far back to matter to the MTP: skip (it restarts its history at mtp_from)
            if let Some(m) = sq.mtp.as_mut() {
                m.n = 0;
                m.next = usize::MAX;
            }
        } else if let Some(next) = sq.mtp.as_ref().map(|m| m.next).filter(|_| std::env::var_os("INKCPP_MTP_NOPROMPT").is_none()) {
            if pos0 > 0 && next != usize::MAX && next + 1 == pos0 {
                // the pair straddling the batch boundary: h_{pos0-1} is still in hlast
                let hl = self.p(&sq.hlast);
                self.mtp_feed(sq, hl, &toks[..1], pos0, false)?;
            } else if next != pos0 {
                let m = sq.mtp.as_mut().unwrap();
                m.n = 0;
                m.next = pos0;
            }
            if t > 1 {
                self.mtp_feed(sq, h, &toks[1..], pos0 + 1, false)?;
            }
        }
        unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(&sq.hlast), h + ((t - 1) * hcn * 4) as u64, hcn * 4, self.s.cu_stream()) }?;
        if self.mtp.is_some() {
            let hl = self.p(&sq.hlast);
            self.ring_put(sq, pos0 + t - 1, hl)?;
        }
        Ok(())
    }

    fn ring_put(&self, sq: &mut Seq, pos: usize, src: D) -> Result<()> {
        let hcn = self.r.hp.hc * self.r.hp.n_embd;
        let slot = pos % RING;
        // a kernel, not a copy-engine memcpy (that one can queue behind cache uploads)
        self.launch("copy_f32", (hcn.div_ceil(256) as u32, 1), 256, &[A::P(src), A::P(self.p(&sq.hring) + (slot * hcn * 4) as u64), A::L(hcn as i64)]);
        sq.ring_pos[slot] = pos;
        Ok(())
    }

    /// Feed the MTP its pairs (h_j, x_{j+1}) up to j = `upto` (x_{upto+1} = `extra` when it is not in the sequence
    /// yet) from the residual ring: the ones it missed (the last RING_FEED of them; older ones are skipped, the
    /// attention copes with the gap) plus the newest. With `draft`, returns the MTP's next-token guess.
    fn mtp_ring_feed(&self, sq: &mut Seq, upto: usize, extra: Option<u32>, draft: bool) -> Result<Option<u32>> {
        if self.mtp.is_none() || sq.ring_pos[upto % RING] != upto {
            return Ok(None);
        }
        let hcn = self.r.hp.hc * self.r.hp.n_embd;
        let next = sq.mtp.as_ref().unwrap().next;
        if next != usize::MAX && next > upto {
            return Ok(None);
        }
        let lo = if next == usize::MAX { upto } else { next.max((upto + 1).saturating_sub(RING_FEED)) };
        let mut j0 = upto;
        while j0 > lo && sq.ring_pos[(j0 - 1) % RING] == j0 - 1 {
            j0 -= 1;
        }
        let toks: Vec<u32> = (j0..=upto).map(|j| sq.toks.get(j + 1).copied().or(extra).unwrap()).collect();
        let mg = self.pre.borrow().as_ref().unwrap().v["mg"];
        for (i, j) in (j0..=upto).enumerate() {
            unsafe { cudarc::driver::result::memcpy_dtod_async(mg + (i * hcn * 4) as u64, self.p(&sq.hring) + ((j % RING) * hcn * 4) as u64, hcn * 4, self.s.cu_stream()) }?;
        }
        self.mtp_feed(sq, mg, &toks, j0 + 1, draft)
    }
}

impl Q4Gpu<'_> {
    fn launch3(&self, name: &'static str, grid: (u32, u32, u32), block: u32, args: &[A]) {
        let raw: Vec<u64> = args.iter().map(|a| a.raw()).collect();
        let mut b = self.s.launch_builder(&self.f[name]);
        for r in &raw {
            b.arg(r);
        }
        let cfg = LaunchConfig { grid_dim: (grid.0.max(1), grid.1.max(1), grid.2.max(1)), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument lists match cuda/qwen4.cu
        unsafe { b.launch(cfg) }.unwrap_or_else(|e| panic!("launch {name}: {e:?}"));
    }

    /// Hyper-connection mix for t tokens: res -> cur, inject weights in li (rows of lr + inject).
    fn hc_mix_t(&self, pb: &Prefill, m: &GHc, t: usize) {
        let hp = &self.r.hp;
        let (n, hc) = (hp.n_embd, hp.hc);
        let v = |k: &str| pb.v[k];
        let ls = m.lr + m.inject;
        self.launch("hc_norm", ((hc * t) as u32, 1), 256, &[A::P(v("res")), A::P(self.p(&m.norm)), A::P(v("xn")), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
        self.gemm(&m.down, v("xn"), hc * n, v("li"), ls, t);
        self.launch("hc_lo", (t as u32, 1), 256, &[A::P(v("li")), A::I(m.lr as i32), A::I(m.inject as i32), A::I(hc as i32), A::I(t as i32)]);
        self.gemm(&m.up, v("li"), ls, v("gate"), hc * n, t);
        self.launch("hc_pre", (n.div_ceil(256) as u32, t as u32), 256, &[A::P(v("xn")), A::P(v("gate")), A::P(v("cur")), A::I(n as i32), A::I(hc as i32), A::I(t as i32)]);
    }

    fn hc_post_t(&self, pb: &Prefill, m: &GHc, t: usize) {
        let hp = &self.r.hp;
        let v = |k: &str| pb.v[k];
        self.launch(
            "hc_post",
            (hp.n_embd.div_ceil(256) as u32, t as u32),
            256,
            &[A::P(v("res")), A::P(v("out")), A::P(v("li")), A::I((m.lr + m.inject) as i32), A::I(m.lr as i32), A::I(hp.n_embd as i32), A::I(hp.hc as i32), A::I(t as i32)],
        );
    }
}

impl Q4Gpu<'_> {
    /// Stream every layer's experts through the bounce buffers with no compute: GB/s of the copy path.
    pub fn bench_copy(&self) -> Result<()> {
        let nb = self.cap / self.r.hp.kpool + 1;
        self.alloc_ws(SMALL_ROWS, nb, true)?;
        let pre = self.pre.borrow();
        let pb = pre.as_ref().unwrap();
        let (jtx, jrx) = std::sync::mpsc::channel();
        let (dtx, drx) = std::sync::mpsc::channel();
        let job = Copier {
            ctx: self.ctx.clone(),
            copy: pb.copy.clone(),
            stages: [self.p(&pb.stage.as_ref().unwrap()[0]), self.p(&pb.stage.as_ref().unwrap()[1])],
            bounce: [(pb.bounce[0].ptr as usize, BOUNCE), (pb.bounce[1].ptr as usize, BOUNCE)],
            layers: self.layers.iter().map(|l| &l.cpu.data[..]).collect(),
            runs: self.layers.iter().map(|l| vec![(0, l.cpu.data.len())]).collect(),
        };
        let total: usize = self.layers.iter().map(|l| l.cpu.data.len()).sum();
        let t0 = std::time::Instant::now();
        std::thread::scope(|sc| -> Result<()> {
            let h = sc.spawn(move || job.run(jrx, dtx));
            for il in 0..self.layers.len() {
                jtx.send((il, None)).ok();
            }
            drop(jtx);
            for _ in 0..self.layers.len() {
                drx.recv()?.synchronize()?;
            }
            h.join().unwrap()?;
            Ok(())
        })?;
        let dt = t0.elapsed().as_secs_f64();
        println!("copied {:.1} GB in {:.2} s: {:.2} GB/s", total as f64 / 1e9, dt, total as f64 / dt / 1e9);
        // raw DMA from one pinned buffer, no host copy
        let t1 = std::time::Instant::now();
        let reps = 40;
        for i in 0..reps {
            unsafe { cudarc::driver::result::memcpy_htod_async(self.p(&pb.stage.as_ref().unwrap()[i % 2]), &pb.bounce[i % 2].s()[..], pb.copy.cu_stream()) }?;
        }
        pb.copy.synchronize()?;
        let dt1 = t1.elapsed().as_secs_f64();
        println!("raw pinned DMA: {:.2} GB/s", (reps * BOUNCE) as f64 / dt1 / 1e9);
        // host memcpy into pinned, 4 threads
        let src = &self.layers[0].cpu.data[..BOUNCE];
        let t2 = std::time::Instant::now();
        for i in 0..reps {
            let buf = pb.bounce[i % 2].s();
            let q = BOUNCE / 4;
            std::thread::scope(|ts| {
                for (d, s) in buf.chunks_mut(q).zip(src.chunks(q)) {
                    ts.spawn(move || d.copy_from_slice(s));
                }
            });
        }
        let dt2 = t2.elapsed().as_secs_f64();
        println!("host memcpy into pinned (4 threads): {:.2} GB/s", (reps * BOUNCE) as f64 / dt2 / 1e9);
        Ok(())
    }
}

#[repr(C)]
struct MemRange {
    va: *const u8,
    n: usize,
}
// SAFETY: an address range handed to the OS as a hint; never dereferenced through this
unsafe impl Sync for MemRange {}
unsafe impl Send for MemRange {}
#[link(name = "kernel32")]
extern "system" {
    fn PrefetchVirtualMemory(process: isize, n: usize, ranges: *const MemRange, flags: u32) -> i32;
    fn GetCurrentProcess() -> isize;
}

impl Q4Gpu<'_> {
    /// Rows of the (memory-mapped, mostly cold) PLE table, dequantised: the OS is asked for all of them at once so
    /// the SSD serves the page faults in parallel, then the pool threads decode them.
    fn gather_rows(&self, table: &crate::model::Mat, rows: &[usize]) -> Vec<f32> {
        let rb = table.data.len() / table.rows;
        let ranges: Vec<MemRange> = rows.iter().map(|&r| MemRange { va: table.data[r * rb..].as_ptr(), n: rb }).collect();
        // SAFETY: ranges inside the mapped table; a hint only
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), ranges.len(), ranges.as_ptr(), 0) };
        let c = table.cols;
        let mut out = vec![0f32; rows.len() * c];
        let nt = self.pool.n();
        let per = rows.len().div_ceil(nt);
        let optr = out.as_mut_ptr() as usize;
        self.pool.run(&|t| {
            for i in (t * per)..((t + 1) * per).min(rows.len()) {
                // SAFETY: each thread writes its own rows of `out`
                let o = unsafe { std::slice::from_raw_parts_mut((optr as *mut f32).add(i * c), c) };
                table.row(rows[i], o);
            }
        });
        out
    }
}

/// Rows of a (memory-mapped) table, dequantised by `nt` threads; for the PLE table (11 GB, mostly cold) the OS is
/// asked for all the rows at once so the SSD serves the page faults in parallel.
fn gather_rows_mt(table: &crate::model::Mat, rows: &[usize], nt: usize) -> Vec<f32> {
    let rb = table.data.len() / table.rows;
    let ranges: Vec<MemRange> = rows.iter().map(|&r| MemRange { va: table.data[r * rb..].as_ptr(), n: rb }).collect();
    let t0 = std::time::Instant::now();
    let tp = 0.0;
    let c = table.cols;
    let mut out = vec![0f32; rows.len() * c];
    let per = rows.len().div_ceil(nt).max(1);
    let _log = Defer(|| {
        if std::env::var_os("INKCPP_PREFILL_LOG").is_some() && rows.len() > 1000 {
            eprintln!("gather {} rows: prefetch call {:.0} ms, total {:.0} ms", rows.len(), tp * 1e3, t0.elapsed().as_secs_f64() * 1e3);
        }
    });
    std::thread::scope(|sc| {
        for ((ch, o), rg) in rows.chunks(per).zip(out.chunks_mut(per * c)).zip(ranges.chunks(per)) {
            sc.spawn(move || {
                // each thread asks for its rows at once: the reads run in parallel across the threads
                // SAFETY: ranges inside the mapped table; a hint only
                unsafe { PrefetchVirtualMemory(GetCurrentProcess(), rg.len(), rg.as_ptr(), 0) };
                for (i, &r) in ch.iter().enumerate() {
                    table.row(r, &mut o[i * c..(i + 1) * c]);
                }
            });
        }
    });
    out
}

/// A prefill chunk's host inputs: token embeddings [t][n] and PLE rows (empty without a PLE table) for the tokens
/// hist[from..to] (hist: the whole sequence so far, for the n-gram context).
struct ChunkInputs {
    e: Vec<f32>,
    pe: Vec<f32>,
    ms: f64,
}
fn chunk_inputs(r: &Qwen4, hist: &[u32], from: usize, to: usize) -> ChunkInputs {
    let t0 = std::time::Instant::now();
    let ids: Vec<usize> = hist[from..to].iter().map(|&x| x as usize).collect();
    let e = gather_rows_mt(&r.tok_embd, &ids, 8);
    let pe = match &r.ple_table {
        Some(table) => {
            let rows: Vec<usize> = (from..to).flat_map(|i| r.ple_rows(&hist[..=i])).collect();
            gather_rows_mt(table, &rows, std::env::var("INKCPP_PLE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
        }
        None => vec![],
    };
    ChunkInputs { e, pe, ms: t0.elapsed().as_secs_f64() * 1e3 }
}

/// The recurrent part of a sequence at one position (KV caches are position-indexed and need no copy).
pub struct Checkpoint {
    pub pos: usize,
    bufs: Vec<Vec<u8>>,
}

fn forget_mtp(sq: &mut Seq) {
    sq.mtp_pending = None;
    sq.ring_pos.iter_mut().for_each(|p| *p = usize::MAX);
    if let Some(m) = sq.mtp.as_mut() {
        m.n = 0;
        m.next = usize::MAX;
    }
}

impl Q4Gpu<'_> {
    fn state_bufs<'b>(&self, sq: &'b Seq) -> Vec<(u64, usize)> {
        let mut v = vec![];
        for ls in &sq.layers {
            for b in [&ls.hist, &ls.m].into_iter().flatten() {
                v.push((self.p(b), b.len() * 4));
            }
        }
        v.push((self.p(&sq.ple_hist), sq.ple_hist.len() * 4));
        v
    }

    /// Start the sequence over in place (no new VRAM): zero the recurrent states and forget the tokens.
    pub fn reset_seq(&self, sq: &mut Seq) -> Result<()> {
        if sq.kcap > self.kv_start {
            // a long conversation is over: its caches shrink back and the VRAM goes to experts again
            self.s.synchronize()?;
            for ls in sq.layers.iter_mut().filter(|l| l.kc.is_some()) {
                *ls = LState { hist: None, m: None, kc: None, vc: None, ks: None, vs: None, kraw: None, pool: None };
            }
            sq.kpos = self.s.alloc_zeros(1)?;
            if let Some(m) = sq.mtp.as_mut() {
                m.ls = LState { hist: None, m: None, kc: None, vc: None, ks: None, vs: None, kraw: None, pool: None };
                m.kpos = self.s.alloc_zeros(1)?;
            }
            self.s.synchronize()?;
            for (il, l) in self.layers.iter().enumerate() {
                if matches!(l.mix, GMix::Attn { .. }) {
                    sq.layers[il] = self.attn_state(self.kv_start)?;
                }
            }
            sq.kpos = self.s.alloc_zeros(self.kv_start)?;
            if let Some(m) = sq.mtp.as_mut() {
                let c = self.kv_start.min(MTP_HIST + 2048);
                m.ls = self.attn_state(c)?;
                m.kpos = self.s.alloc_zeros(c)?;
                m.kcap = c;
            }
            sq.kcap = self.kv_start;
            sq.graphs.clear();
            sq.vgraphs.clear();
            self.fill_cache()?;
        }
        for (d, n) in self.state_bufs(sq) {
            unsafe { cudarc::driver::result::memset_d8_async(d, 0, n, self.s.cu_stream()) }?;
        }
        self.s.synchronize()?;
        sq.toks.clear();
        forget_mtp(sq);
        Ok(())
    }

    /// Snapshot the recurrent states (GDN conv history and state, PLE conv history) at the sequence's end.
    pub fn checkpoint(&self, sq: &Seq) -> Result<Checkpoint> {
        self.s.synchronize()?;
        let mut bufs = vec![];
        for (d, n) in self.state_bufs(sq) {
            let mut h = vec![0u8; n];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut h[..], d) }?;
            bufs.push(h);
        }
        Ok(Checkpoint { pos: sq.toks.len(), bufs })
    }

    /// Roll the sequence back to a checkpoint (tokens after it are dropped; their cache entries get overwritten).
    pub fn restore(&self, sq: &mut Seq, ck: &Checkpoint) -> Result<()> {
        anyhow::ensure!(ck.pos <= sq.toks.len(), "checkpoint past the sequence end");
        self.s.synchronize()?;
        for ((d, n), h) in self.state_bufs(sq).into_iter().zip(&ck.bufs) {
            anyhow::ensure!(n == h.len(), "checkpoint layout mismatch");
            unsafe { cudarc::driver::result::memcpy_htod_sync(d, &h[..]) }?;
        }
        sq.toks.truncate(ck.pos);
        forget_mtp(sq);
        Ok(())
    }

    /// Save the whole sequence (tokens, caches up to its length, recurrent states) to a file.
    pub fn save_seq(&self, sq: &Seq, cks: &[&Checkpoint], path: &std::path::Path) -> Result<()> {
        use std::io::Write;
        let hp = &self.r.hp;
        self.s.synchronize()?;
        let n = sq.toks.len();
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(b"INKQ4SEQ1")?;
        f.write_all(&(n as u64).to_le_bytes())?;
        for t in &sq.toks {
            f.write_all(&t.to_le_bytes())?;
        }
        let mut dump = |d: u64, bytes: usize| -> Result<()> {
            let mut h = vec![0u8; bytes];
            if bytes > 0 {
                unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut h[..], d) }?;
            }
            f.write_all(&h)?;
            Ok(())
        };
        let kvd = hp.n_head_kv * hp.hd;
        for ls in &sq.layers {
            if let (Some(kc), Some(vc), Some(ks), Some(vs), Some(kr), Some(pl)) = (&ls.kc, &ls.vc, &ls.ks, &ls.vs, &ls.kraw, &ls.pool) {
                dump(self.p(kc), n * kvd)?;
                dump(self.p(vc), n * kvd)?;
                dump(self.p(ks), n * kvd / 32 * 2)?;
                dump(self.p(vs), n * kvd / 32 * 2)?;
                dump(self.p(kr), n * hp.idx_dim * 2)?;
                dump(self.p(pl), (n / hp.kpool) * hp.idx_dim * 2)?;
            }
        }
        dump(self.p(&sq.kpos), n * 4)?;
        for (d, b) in self.state_bufs(sq) {
            dump(d, b)?;
        }
        drop(dump);
        // earlier recurrent-state checkpoints, so a restored conversation can still roll back a little
        f.write_all(&(cks.len() as u64).to_le_bytes())?;
        for c in cks {
            f.write_all(&(c.pos as u64).to_le_bytes())?;
            for b in &c.bufs {
                f.write_all(b)?;
            }
        }
        Ok(())
    }

    pub fn load_seq(&self, sq: &mut Seq, path: &std::path::Path) -> Result<(usize, Vec<Checkpoint>)> {
        use std::io::Read;
        let hp = &self.r.hp;
        let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 9];
        f.read_exact(&mut magic)?;
        anyhow::ensure!(&magic == b"INKQ4SEQ1", "not an inkcpp Qwen4 slot file");
        let mut b8 = [0u8; 8];
        f.read_exact(&mut b8)?;
        let n = u64::from_le_bytes(b8) as usize;
        anyhow::ensure!(n <= self.cap, "saved sequence ({n}) is longer than the context ({})", self.cap);
        self.ensure_kv(sq, n)?;
        sq.toks.clear();
        let mut toks = vec![0u32; n];
        for t in toks.iter_mut() {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            *t = u32::from_le_bytes(b);
        }
        self.s.synchronize()?;
        let mut load = |d: u64, bytes: usize| -> Result<()> {
            let mut h = vec![0u8; bytes];
            f.read_exact(&mut h)?;
            if bytes > 0 {
                unsafe { cudarc::driver::result::memcpy_htod_sync(d, &h[..]) }?;
            }
            Ok(())
        };
        let kvd = hp.n_head_kv * hp.hd;
        for ls in &sq.layers {
            if let (Some(kc), Some(vc), Some(ks), Some(vs), Some(kr), Some(pl)) = (&ls.kc, &ls.vc, &ls.ks, &ls.vs, &ls.kraw, &ls.pool) {
                load(self.p(kc), n * kvd)?;
                load(self.p(vc), n * kvd)?;
                load(self.p(ks), n * kvd / 32 * 2)?;
                load(self.p(vs), n * kvd / 32 * 2)?;
                load(self.p(kr), n * hp.idx_dim * 2)?;
                load(self.p(pl), (n / hp.kpool) * hp.idx_dim * 2)?;
            }
        }
        load(self.p(&sq.kpos), n * 4)?;
        let sizes: Vec<usize> = self.state_bufs(sq).iter().map(|x| x.1).collect();
        for (d, b) in self.state_bufs(sq) {
            load(d, b)?;
        }
        drop(load);
        let mut cks = vec![];
        if f.read_exact(&mut b8).is_ok() {
            let nc = u64::from_le_bytes(b8) as usize;
            for _ in 0..nc.min(16) {
                f.read_exact(&mut b8)?;
                let pos = u64::from_le_bytes(b8) as usize;
                let mut bufs = vec![];
                for &sz in &sizes {
                    let mut h = vec![0u8; sz];
                    f.read_exact(&mut h)?;
                    bufs.push(h);
                }
                if pos <= n {
                    cks.push(Checkpoint { pos, bufs });
                }
            }
        }
        sq.toks = toks;
        forget_mtp(sq);
        Ok((n, cks))
    }
}

impl Q4Gpu<'_> {
    /// QSA attention of t tokens (positions/slots from `ps` on the device): pb cur -> pb out, caches in `ls`.
    #[allow(clippy::too_many_arguments)]
    fn attn_t(&self, pb: &Prefill, mix: &GMix, ls: &LState, kpos: D, ps: D, t: usize, sparse: bool, nvmax: usize) {
        let hp = &self.r.hp;
        let n = hp.n_embd;
        let v = |k: &str| pb.v[k];
        let iv = |k: &str| self.p(&pb.i[k]);
        let ntop = hp.idx_top_k / hp.kpool;
        let g = |x: u32| x.max(1);
        let _ = &g;
        let GMix::Attn { q, k, v: vw, o, qn, kn, iq, ik, iqn, ikn } = mix else { unreachable!() };
        let (hd, nh, nkv) = (hp.hd, hp.n_head, hp.n_head_kv);
        let (kc, vc) = (self.p(ls.kc.as_ref().unwrap()), self.p(ls.vc.as_ref().unwrap()));
        let (ksc, vsc) = (self.p(ls.ks.as_ref().unwrap()), self.p(ls.vs.as_ref().unwrap()));
        let (kraw, pool) = (self.p(ls.kraw.as_ref().unwrap()), self.p(ls.pool.as_ref().unwrap()));
        self.gemm(ik, v("cur"), n, v("ikv"), hp.idx_dim, t);
        self.launch("idx_store_seq", (1, 1), hp.idx_dim as u32, &[A::P(v("ikv")), A::P(kraw), A::P(pool), A::P(self.p(ikn)), A::P(kpos), A::P(ps), A::I(t as i32), A::I(hp.idx_dim as i32), A::I(hp.kpool as i32), A::I(hp.rope_dims as i32), A::F(hp.rope_base), A::F(hp.eps)]);
        if sparse {
            self.gemm(iq, v("cur"), n, v("iqv"), hp.idx_heads * hp.idx_dim, t);
            self.launch("idx_q_seq", (hp.idx_heads as u32, t as u32), hp.idx_dim as u32, &[A::P(v("iqv")), A::P(self.p(iqn)), A::P(ps), A::I(hp.idx_heads as i32), A::I(hp.idx_dim as i32), A::I(hp.rope_dims as i32), A::F(hp.rope_base), A::F(hp.eps)]);
            self.launch("idx_score_seq", (g(nvmax.div_ceil(4) as u32), t as u32), 128, &[A::P(v("iqv")), A::P(pool), A::P(ps), A::I(hp.kpool as i32), A::I(hp.idx_heads as i32), A::I(hp.idx_dim as i32), A::P(v("score")), A::I(pb.nbmax as i32)]);
        }
        self.launch("idx_select_seq", (t as u32, 1), 1024, &[A::P(v("score")), A::I(pb.nbmax as i32), A::P(ps), A::I(ntop as i32), A::I(hp.kpool as i32), A::P(iv("keep")), A::I(pb.kmax as i32), A::P(iv("nkeep"))]);
        self.gemm(q, v("cur"), n, v("big"), q.rows, t);
        self.gemm(k, v("cur"), n, v("kraw"), k.rows, t);
        self.gemm(vw, v("cur"), n, v("vraw"), vw.rows, t);
        self.launch(
            "attn_prep_seq",
            ((nh + nkv) as u32, t as u32),
            hd as u32,
            &[A::P(v("big")), A::P(v("kraw")), A::P(v("vraw")), A::P(self.p(qn)), A::P(self.p(kn)), A::P(v("q")), A::P(v("gatt")), A::P(kc), A::P(vc), A::P(ksc), A::P(vsc), A::P(ps), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I(hp.rope_dims as i32), A::F(hp.rope_base), A::F(hp.eps)],
        );
        if t <= 4 {
            // a few rows (verify, MTP): split-K per row so the keys spread over every SM
            // dense rows can hold up to kmax entries too (nv <= ntop), so the grid covers kmax
            let nch = pb.kmax.min(self.cap).div_ceil(CK).max((ntop * hp.kpool + hp.kpool).min(self.cap).div_ceil(CK));
            assert!(nch <= TCH_MAX && hd == 256 && nh / nkv == 8);
            let b = &self.b;
            for trow in 0..t {
                self.launch(
                    "attn_tile_v",
                    (nkv as u32, nch as u32),
                    256,
                    &[A::P(v("q")), A::P(kc), A::P(vc), A::P(ksc), A::P(vsc), A::P(iv("keep")), A::I(pb.kmax as i32), A::P(iv("nkeep")), A::P(ps), A::I(trow as i32), A::I(nh as i32), A::I(nkv as i32), A::F(1.0 / (hd as f32).sqrt()), A::P(self.p(&b.pm)), A::P(self.p(&b.pl)), A::P(self.p(&b.pacc)), A::I(TCH_MAX as i32)],
                );
                self.launch("attn_reduce_tv", (nh as u32, 1), hd as u32, &[A::P(self.p(&b.pm)), A::P(self.p(&b.pl)), A::P(self.p(&b.pacc)), A::P(v("gatt")), A::P(v("o")), A::I(hd as i32), A::I(nh as i32), A::I(TCH_MAX as i32), A::P(iv("nkeep")), A::P(ps), A::I(trow as i32)]);
            }
        } else {
            let tca = nh == 8 * nkv && hd == 256 && std::env::var_os("INKCPP_OLDATTN").is_none();
            self.launch(
                if tca { "attn_tc" } else { "attn_seq" },
                (t as u32, nkv as u32),
                256,
                &[A::P(v("q")), A::P(v("gatt")), A::P(kc), A::P(vc), A::P(ksc), A::P(vsc), A::P(iv("keep")), A::I(pb.kmax as i32), A::P(iv("nkeep")), A::P(ps), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::F(1.0 / (hd as f32).sqrt()), A::P(v("o"))],
            );
        }
        self.gemm(o, v("o"), o.cols, v("out"), n, t);
    }
}


impl Q4Gpu<'_> {
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Routed experts of t tokens (pb cur) on the CPU, plus the shared expert: -> pb out. Synchronous.
    fn moe_cpu_t(&self, pb: &Prefill, l: &GLayer, t: usize, kx: usize) -> Result<()> {
        let hp = &self.r.hp;
        let n = hp.n_embd;
        let s = &self.s;
        let v = |k: &str| pb.v[k];
        let iv = |k: &str| self.p(&pb.i[k]);
        let res_g = self.mtp_res.borrow();
        // one draft in MTP_SAMPLE still routes freely on the CPU: its picks keep the counts following the text
        let sample = self.mtp_freq.borrow().1 % MTP_SAMPLE == MTP_SAMPLE - 1;
        let res = res_g.as_ref().filter(|_| t == 1 && kx > 0 && self.mtp_stage.get().is_none() && !sample);
        if kx > 0 {
            self.gemm(&l.router, v("cur"), n, v("rl"), hp.n_exp, t);
            if let Some(r) = res {
                self.launch("add_f32", (hp.n_exp.div_ceil(256) as u32, 1), 256, &[A::P(v("rl")), A::P(self.p(&r.bias)), A::L(hp.n_exp as i64)]);
            }
            self.launch("router", (t as u32, 1), hp.n_exp as u32, &[A::P(v("rl")), A::I(hp.n_exp as i32), A::I(kx as i32), A::P(iv("ids")), A::P(v("wts"))]);
        }
        let np = t * kx;
        let pk = &l.cpu;
        let esz = pk.ns * pk.unit;
        if kx == 0 {
            unsafe { cudarc::driver::result::memset_d8_async(v("out"), 0, t * n * 4, s.cu_stream()) }?;
        } else if let Some(r) = res {
            // the draft's experts, all resident: run them in VRAM
            let (gu_k, dn_k) = match (pk.gu_ty, pk.dn_ty) {
                (GType::IQ4_XS, GType::Q4_K) => ("tgu_iq4_xs", "tdn_q4_k"),
                (GType::Q5_K, GType::Q5_K) => ("tgu_q5_k", "tdn_q5_k"),
                other => bail!("no prefill expert kernels for {other:?}"),
            };
            self.launch("pair_sort", (1, 1), 1024, &[A::P(iv("ids")), A::I(np as i32), A::I(hp.n_exp as i32), A::P(iv("offs")), A::P(iv("order"))]);
            self.launch("exp_ptrs", (hp.n_exp.div_ceil(256) as u32, 1), 256, &[A::P(self.p(&r.map)), A::I(hp.n_exp as i32), A::P(self.p(&r.buf)), A::P(0), A::L(esz as i64), A::P(iv("eptr")), A::P(0)]);
            self.launch3(gu_k, (8, 1, hp.n_exp as u32), 256, &[A::P(iv("eptr")), A::L(pk.unit as i64), A::L(pk.gr as i64), A::P(iv("offs")), A::P(iv("order")), A::I(kx as i32), A::P(v("cur")), A::L(n as i64), A::P(v("gu"))]);
            self.launch("xswiglu", ((np * 512).div_ceil(256) as u32, 1), 256, &[A::P(v("gu")), A::P(v("h")), A::I(np as i32)]);
            unsafe { cudarc::driver::result::memset_d8_async(v("out"), 0, t * n * 4, s.cu_stream()) }?;
            self.launch3(dn_k, ((n / 128) as u32, 1, hp.n_exp as u32), 256, &[A::P(iv("eptr")), A::L(pk.unit as i64), A::L(pk.gr as i64), A::L(pk.dsb as i64), A::P(iv("offs")), A::P(iv("order")), A::I(kx as i32), A::P(v("h")), A::P(v("wts")), A::P(v("out")), A::I(n as i32)]);
        } else if let Some(base) = self.mtp_stage.get() {
            // the layer's experts sit in a VRAM stage (GPU prefill): run them there
            let pk = &l.cpu;
            let (gu_k, dn_k) = match (pk.gu_ty, pk.dn_ty) {
                (GType::IQ4_XS, GType::Q4_K) => ("tgu_iq4_xs", "tdn_q4_k"),
                (GType::Q5_K, GType::Q5_K) => ("tgu_q5_k", "tdn_q5_k"),
                other => bail!("no prefill expert kernels for {other:?}"),
            };
            let tiles = t.div_ceil(64) as u32;
            self.launch("pair_sort", (1, 1), 1024, &[A::P(iv("ids")), A::I(np as i32), A::I(hp.n_exp as i32), A::P(iv("offs")), A::P(iv("order"))]);
            self.launch("exp_ptrs", (hp.n_exp.div_ceil(256) as u32, 1), 256, &[A::P(0), A::I(hp.n_exp as i32), A::P(0), A::P(base), A::L((2 * pk.unit) as i64), A::P(iv("eptr")), A::P(0)]);
            self.launch3(gu_k, (8, tiles, hp.n_exp as u32), 256, &[A::P(iv("eptr")), A::L(pk.unit as i64), A::L(pk.gr as i64), A::P(iv("offs")), A::P(iv("order")), A::I(kx as i32), A::P(v("cur")), A::L(n as i64), A::P(v("gu"))]);
            self.launch("xswiglu", ((np * 512).div_ceil(256) as u32, 1), 256, &[A::P(v("gu")), A::P(v("h")), A::I(np as i32)]);
            unsafe { cudarc::driver::result::memset_d8_async(v("out"), 0, t * n * 4, s.cu_stream()) }?;
            self.launch3(dn_k, ((n / 128) as u32, tiles, hp.n_exp as u32), 256, &[A::P(iv("eptr")), A::L(pk.unit as i64), A::L(pk.gr as i64), A::L(pk.dsb as i64), A::P(iv("offs")), A::P(iv("order")), A::I(kx as i32), A::P(v("h")), A::P(v("wts")), A::P(v("out")), A::I(n as i32)]);
        } else {
        let (sx, sids, swts) = (pb.hx.dev, pb.hx.dev + (t * n * 4) as u64, pb.hx.dev + ((t * n + np) * 4) as u64);
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(sx, v("cur"), t * n * 4, s.cu_stream())?;
            cudarc::driver::result::memcpy_dtod_async(sids, iv("ids"), np * 4, s.cu_stream())?;
            cudarc::driver::result::memcpy_dtod_async(swts, v("wts"), np * 4, s.cu_stream())?;
        }
        s.synchronize()?;
        let hx = pb.hx.s();
        let (x, rest) = hx.split_at(t * n);
        let pairs: Vec<(usize, usize, f32)> = (0..np).map(|i| (i / kx, rest[i].to_bits() as usize, rest[np + i])).collect();
        let used = cpuexp::moe_batch_rows(&self.pool, &l.cpu, x, t, &pairs, pb.hy.s());
        unsafe { cudarc::driver::result::memset_d8_async(v("out"), 0, t * n * 4, s.cu_stream()) }?;
        if !used.is_empty() {
            let ur: Vec<i32> = used.iter().map(|&x| x as i32).collect();
            self.htod(iv("urows"), &ur)?;
            self.launch("add_rows", (n.div_ceil(256) as u32, used.len() as u32), 256, &[A::P(v("out")), A::P(pb.hy.dev), A::P(iv("urows")), A::I(n as i32)]);
        }
        }
        self.gemm(&l.sh_gate, v("cur"), n, v("sg"), 512, t);
        self.gemm(&l.sh_up, v("cur"), n, v("su"), 512, t);
        self.launch("swiglu", ((t * 512).div_ceil(256) as u32, 1), 256, &[A::P(v("sg")), A::P(v("su")), A::P(v("sa")), A::I((t * 512) as i32)]);
        self.gemm(&l.sh_down, v("sa"), 512, v("sh"), n, t);
        self.launch("shared_add", (t as u32, 1), 256, &[A::P(self.p(&l.sh_gi)), A::P(v("cur")), A::P(v("sh")), A::P(v("out")), A::I(n as i32)]);
        if res.is_some() {
            self.mtp_count(&[]);
        }
        drop(res_g);
        self.mtp_res_refresh(l)?;
        Ok(())
    }

    /// Note a draft's expert picks (empty: a resident-only draft, which only advances the clock).
    fn mtp_count(&self, pairs: &[(usize, usize, f32)]) {
        let mut f = self.mtp_freq.borrow_mut();
        if f.0.is_empty() {
            f.0 = vec![0; self.r.hp.n_exp];
        }
        for p in pairs {
            f.0[p.1] += 1;
        }
        f.1 += 1;
    }

    /// Build (or rebuild) the resident MTP expert set: after MTP_WARM CPU drafts, then every MTP_REFRESH drafts
    /// from the counts of the CPU-path drafts in between (INKCPP_MTP_SLOTS, 0 = off).
    fn mtp_res_refresh(&self, l: &GLayer) -> Result<()> {
        let slots: usize = std::env::var("INKCPP_MTP_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(MTP_SLOTS);
        let warm: usize = std::env::var("INKCPP_MTP_WARM").ok().and_then(|v| v.parse().ok()).unwrap_or(MTP_WARM);
        let calls = self.mtp_freq.borrow().1;
        let have = self.mtp_res.borrow().is_some();
        if slots == 0 || (!have && calls < warm) || (have && calls < std::env::var("INKCPP_MTP_REFRESH").ok().and_then(|v| v.parse().ok()).unwrap_or(MTP_REFRESH)) {
            return Ok(());
        }
        let hp = &self.r.hp;
        let pk = &l.cpu;
        let esz = pk.ns * pk.unit;
        let mut f = self.mtp_freq.borrow_mut();
        let mut order: Vec<usize> = (0..hp.n_exp).filter(|&e| pk.slot[e].is_some()).collect();
        let held: Vec<usize> = self.mtp_res.borrow().as_ref().map(|r| r.held.clone()).unwrap_or_default();
        // ties (and an untouched count after a resident-only stretch) keep what is held
        order.sort_by_key(|&e| (std::cmp::Reverse(f.0[e]), !held.contains(&e), e));
        order.truncate(slots.min(order.len()));
        if !have || order.iter().any(|e| !held.contains(e)) {
            let mut res = self.mtp_res.borrow_mut();
            if res.is_none() {
                let s = &self.s;
                let a = (|| -> Result<MtpRes> {
                    Ok(MtpRes { buf: s.alloc_zeros::<u8>(slots * esz)?, map: s.alloc_zeros::<i32>(hp.n_exp)?, bias: s.alloc_zeros::<f32>(hp.n_exp)?, held: vec![] })
                })();
                match a {
                    Ok(r) => *res = Some(r),
                    Err(e) => {
                        // VRAM full (the expert cache took it): drafts stay on the CPU; try again a refresh later
                        eprintln!("inkcpp: MTP experts stay on the CPU ({e})");
                        f.1 = 0;
                        return Ok(());
                    }
                }
            }
            let r = res.as_mut().unwrap();
            let mut map = vec![-1i32; hp.n_exp];
            let mut bias = vec![-1e30f32; hp.n_exp];
            for (si, &e) in order.iter().enumerate() {
                map[e] = si as i32;
                bias[e] = 0.0;
                let o = pk.slot[e].unwrap() * esz;
                self.htod(self.p(&r.buf) + (si * esz) as u64, &pk.data[o..o + esz])?;
            }
            self.htod(self.p(&r.map), &map)?;
            self.htod(self.p(&r.bias), &bias)?;
            self.s.synchronize()?;
            r.held = order;
        }
        // decay: the next set follows recent drafts
        for x in f.0.iter_mut() {
            *x /= 2;
        }
        f.1 = 0;
        Ok(())
    }

    /// Feed the MTP block the pairs (h_i, x_{i+1}) for t consecutive positions starting at `pos1` (the position of
    /// x_{i+1} of the first pair): `h` [t][hc*n] on the device, `toks` the t tokens. With `draft`, returns the MTP's
    /// greedy next token after the last pair.
    pub fn mtp_feed(&self, sq: &mut Seq, h: D, toks: &[u32], pos1: usize, draft: bool) -> Result<Option<u32>> {
        let Some(m) = &self.mtp else { return Ok(None) };
        self.ensure_prefill()?;
        let hp = self.r.hp.clone();
        let (n, hc, hcn) = (hp.n_embd, hp.hc, hp.hc * hp.n_embd);
        let pre = self.pre.borrow();
        let pb = pre.as_ref().unwrap();
        let v = |k: &str| pb.v[k];
        let iv = |k: &str| self.p(&pb.i[k]);
        let need = sq.mtp.as_ref().unwrap().n + toks.len();
        self.ensure_mtp_kv(sq, need)?;
        let ms = sq.mtp.as_mut().unwrap();
        let mut out = None;
        let prof = self.profiling();
        let mark = |key: &'static str, t0: &mut std::time::Instant| {
            if prof {
                self.s.synchronize().unwrap();
                *self.prof.borrow_mut().entry(key).or_default() += t0.elapsed().as_secs_f64();
                *t0 = std::time::Instant::now();
            }
        };
        let mut tm = std::time::Instant::now();
        for (ci, chunk) in toks.chunks(MTP_CHUNK).enumerate() {
            let t = chunk.len();
            let h0 = h + (ci * MTP_CHUNK * hcn * 4) as u64;
            let p0 = pos1 + ci * MTP_CHUNK;
            if ms.n + t > ms.kcap {
                bail!("MTP cache full");
            }
            // embeddings -> enorm; h -> hnorm per stream; [e ; h_s] -> eh_proj per stream = the MTP residual
            let mut e = vec![0f32; t * n];
            for (i, &tok) in chunk.iter().enumerate() {
                self.r.tok_embd.row(tok as usize, &mut e[i * n..(i + 1) * n]);
            }
            self.htod(v("emb"), &e)?;
            self.launch("rms_groups", (t as u32, 1), 256, &[A::P(v("emb")), A::P(self.p(&m.enorm)), A::P(v("pval")), A::I(n as i32), A::I(0), A::F(hp.eps)]);
            self.launch("hc_norm", ((hc * t) as u32, 1), 256, &[A::P(h0), A::P(self.p(&m.hnorm)), A::P(v("pq")), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
            self.launch("mtp_cat", (n.div_ceil(256) as u32, (t * hc) as u32), 256, &[A::P(v("pval")), A::P(v("pq")), A::P(v("mcat")), A::I(n as i32), A::I(hc as i32)]);
            self.gemm(&m.eh, v("mcat"), 2 * n, v("res"), n, t * hc);
            // positions: MTP cache entries ms.n.., rotary positions p0..
            let kp: Vec<i32> = (p0..p0 + t).map(|p| p as i32).collect();
            self.htod(self.p(&ms.kpos) + (ms.n * 4) as u64, &kp)?;
            self.htod(iv("ps"), &[p0 as i32, ms.n as i32])?;
            let l = &m.layer;
            mark("mtp: embed+proj", &mut tm);
            self.hc_mix_t(pb, &l.hc_attn, t);
            let ntop = hp.idx_top_k / hp.kpool;
            let nvmax = (ms.n + t) / hp.kpool;
            self.attn_t(pb, &l.mix, &ms.ls, self.p(&ms.kpos), iv("ps"), t, nvmax > ntop, nvmax);
            mark("mtp: attention", &mut tm);
            ms.n += t;
            // pair j sits at rope position j + 1: the next pair index after this batch
            ms.next = p0 + t - 1;
            // the MTP is a single block: its KV entries come from the attention input, so everything after the
            // attention matters only to the draft head, i.e. only on the last pair of a drafting call
            if draft && (ci + 1) * MTP_CHUNK >= toks.len() {
                self.hc_post_t(pb, &l.hc_attn, t);
                if t > 1 {
                    unsafe { cudarc::driver::result::memcpy_dtod_async(v("res"), v("res") + ((t - 1) * hcn * 4) as u64, hcn * 4, self.s.cu_stream()) }?;
                }
                self.hc_mix_t(pb, &l.hc_ffn, 1);
                // the draft head needs no exact MoE (the trunk checks every draft): its top INKCPP_MTP_K experts
                let mk = std::env::var("INKCPP_MTP_K").ok().and_then(|v| v.parse().ok()).unwrap_or(4).min(hp.n_used);
                self.moe_cpu_t(pb, l, 1, mk)?;
                self.hc_post_t(pb, &l.hc_ffn, 1);
                mark("mtp: moe", &mut tm);
                // head on the last pair: its residual row into the decode buffers, MTP HC head, output, argmax
                let src = v("res");
                unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(&self.b.res), src, hcn * 4, self.s.cu_stream()) }?;
                self.hc_mix(&m.head);
                // the draft only needs an argmax over tokens that actually occur: the first DRAFT_V ids (99.9% of
                // real text) and the special tokens at the end of the vocabulary; 40% of the head's bytes
                let nv = hp.n_vocab;
                let dv = std::env::var("INKCPP_DRAFT_V").ok().and_then(|v| v.parse().ok()).unwrap_or(DRAFT_V);
                let (vd, sp0) = (dv.min(nv), SPECIAL_FROM.min(nv).max(dv.min(nv)));
                let lg = self.p(&self.b.logits);
                self.mv_rows(&self.output, 0, vd, self.p(&self.b.cur), lg);
                if nv > sp0 {
                    self.mv_rows(&self.output, sp0, nv - sp0, self.p(&self.b.cur), lg + (vd * 4) as u64);
                }
                self.topk_n(lg, vd + (nv - sp0), 1);
                let hk = self.host_tk.s();
                unsafe {
                    cudarc::driver::result::memcpy_dtoh_async(&mut hk[..1], self.p(&self.b.tkv), self.s.cu_stream())?;
                    cudarc::driver::result::memcpy_dtoh_async(&mut hk[64..65], self.p(&self.b.tki), self.s.cu_stream())?;
                }
                self.s.synchronize()?;
                let id = hk[64].to_bits() as usize;
                mark("mtp: head", &mut tm);
                out = Some(if id >= vd { (id - vd + sp0) as u32 } else { id as u32 });
            }
        }
        self.s.synchronize()?;
        Ok(out)
    }
}


/// VRAM-resident MTP experts (see `mtp_res`).
struct MtpRes {
    buf: CudaSlice<u8>,
    /// expert -> slot in buf, -1 when not resident
    map: CudaSlice<i32>,
    /// router logit bias: 0 for resident experts, -inf-ish for the rest
    bias: CudaSlice<f32>,
    /// the slots' experts
    held: Vec<usize>,
}

/// Where a verify half's last segment puts the head.
enum VHead<'p> {
    None,
    Own,
    /// into the main workspace after its first `usize` rows, then the head for all
    Merge(&'p Prefill, usize),
}

/// One half of a verify pass.
struct VGroup<'p> {
    pb: &'p Prefill,
    t: usize,
    /// snapshot slots: this half's token i is slot snap_off + i; the first nsnap of them are written
    snap_off: usize,
    nsnap: usize,
    ev: &'p [cudarc::driver::CudaEvent],
    head: VHead<'p>,
    key: (usize, bool, usize, usize),
}

/// One speculative round's outcome.
pub struct Spec {
    /// tokens fed and kept (the sampled one first, then the accepted draft)
    pub emitted: Vec<u32>,
    /// top-k logits after the last emitted token
    pub top: Vec<(f32, u32)>,
    /// a rejected draft's replacement, already sampled from the target: it must be the next token
    pub forced: Option<u32>,
    pub drafted: bool,
}

impl Q4Gpu<'_> {
    /// One speculative round. `first` (sampled from the previous logits) goes in with `nd` MTP drafts after it
    /// (the first from the trunk's last hidden, each next one chained on the MTP's own hidden); one trunk pass
    /// checks them all. Draft i is kept while the target, sampled at its position, picks it too, so the output
    /// distribution is exactly the model's.
    pub fn spec_round(&self, sq: &mut Seq, first: u32, sample: &mut dyn FnMut(&[(f32, u32)]) -> u32, k: usize, nd: usize) -> Result<Spec> {
        let hcn = self.r.hp.hc * self.r.hp.n_embd;
        let p = sq.toks.len() - 1; // last position fed; `first` goes to p + 1
        let nd = nd.clamp(1, VMAX - 1);
        if self.mtp.is_none() || p + nd + 3 >= self.cap {
            let top = self.step(sq, first, k)?;
            return Ok(Spec { emitted: vec![first], top, forced: None, drafted: false });
        }
        self.ensure_prefill()?;
        let t0 = std::time::Instant::now();
        // the MTP's pair (h_p, first) -> draft, with any pairs it missed (accepted drafts, plain steps) before it
        let d = match self.mtp_ring_feed(sq, p, Some(first), true)? {
            Some(d) => d,
            None => {
                let m = sq.mtp.as_mut().unwrap();
                m.n = 0;
                m.next = p;
                let hl = self.p(&sq.hlast);
                self.mtp_feed(sq, hl, &[first], p + 1, true)?.unwrap()
            }
        };
        let mut toks = vec![first, d];
        if nd > 1 {
            // chained drafts: (MTP hidden of the last pair, last draft) -> next. Their MTP cache entries are only
            // scratch: the real pairs (trunk hiddens) replace them next round.
            let (n0, next0) = {
                let m = sq.mtp.as_ref().unwrap();
                (m.n, m.next)
            };
            let mg = self.pre.borrow().as_ref().unwrap().v["mg"];
            for i in 1..nd {
                // the draft head left the MTP's last hidden in the decode residual
                unsafe { cudarc::driver::result::memcpy_dtod_async(mg, self.p(&self.b.res), hcn * 4, self.s.cu_stream()) }?;
                let prev = *toks.last().unwrap();
                match self.mtp_feed(sq, mg, &[prev], p + 1 + i, true)? {
                    Some(x) => toks.push(x),
                    None => break,
                }
            }
            let m = sq.mtp.as_mut().unwrap();
            m.n = n0;
            m.next = next0;
        }
        let t1 = std::time::Instant::now();
        let tops = self.verify(sq, &toks, k)?;
        let t2 = std::time::Instant::now();
        if self.profiling() {
            let mut pf = self.prof.borrow_mut();
            *pf.entry("spec: mtp draft").or_default() += (t1 - t0).as_secs_f64();
            *pf.entry("spec: verify").or_default() += (t2 - t1).as_secs_f64();
        }
        // keep drafts while the target agrees; the first disagreement is the forced next token
        let mut kept = 1;
        let mut forced = None;
        while kept < toks.len() {
            let z = sample(&tops[kept - 1]);
            if z != toks[kept] {
                forced = Some(z);
                break;
            }
            kept += 1;
        }
        let mh = {
            let pre = self.pre.borrow();
            pre.as_ref().unwrap().v["mh"]
        };
        for i in 0..kept {
            self.ring_put(sq, p + 1 + i, mh + (i * hcn * 4) as u64)?;
        }
        if kept < toks.len() {
            self.rollback_to(sq, kept, toks.len())?;
        }
        unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(&sq.hlast), mh + ((kept - 1) * hcn * 4) as u64, hcn * 4, self.s.cu_stream()) }?;
        Ok(Spec { emitted: toks[..kept].to_vec(), top: tops[kept - 1].clone(), forced, drafted: true })
    }

    /// Keep only the first `keep` tokens of the last verify: the recurrent states go back to their snapshots after
    /// token keep - 1 (KV entries past it are simply overwritten later).
    fn rollback_to(&self, sq: &mut Seq, keep: usize, t: usize) -> Result<()> {
        let s = &self.s;
        let j = keep - 1;
        for (il, ls) in sq.layers.iter().enumerate() {
            if let (Some(m), Some(sm)) = (&ls.m, &sq.snap_m[il]) {
                unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(m), self.p(sm) + (j * m.len() * 4) as u64, m.len() * 4, s.cu_stream()) }?;
            }
            if let (Some(h), Some(sh)) = (&ls.hist, &sq.snap_h[il]) {
                unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(h), self.p(sh) + (j * h.len() * 4) as u64, h.len() * 4, s.cu_stream()) }?;
            }
        }
        let pl = sq.ple_hist.len();
        unsafe { cudarc::driver::result::memcpy_dtod_async(self.p(&sq.ple_hist), self.p(&sq.ple_snap) + (j * pl * 4) as u64, pl * 4, s.cu_stream()) }?;
        let n = sq.toks.len();
        sq.toks.truncate(n - (t - keep));
        Ok(())
    }

    /// Feed `toks` (2..=VMAX) as one batch, decode-style: graph segments split at the CPU hand-offs, GPU-cached
    /// and CPU experts side by side, the states after each token but the last snapshotted. The tokens go in two
    /// halves pipelined through the layers: the GPU runs one half's layer while the CPU runs the other's experts
    /// (INKCPP_VSPLIT=1; off by default: a half's GPU front costs nearly a whole one's, the weights dominate). Top-k logits per position; the residuals stay in the workspace's "mh" rows.
    pub fn verify(&self, sq: &mut Seq, toks: &[u32], k: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        self.ensure_prefill()?;
        let hp = self.r.hp.clone();
        let (n, t) = (hp.n_embd, toks.len());
        anyhow::ensure!((2..=VMAX).contains(&t) && k <= 64, "verify takes 2-{VMAX} tokens");
        let split = std::env::var_os("INKCPP_VSPLIT").is_some();
        let ta = if split { t.div_ceil(2) } else { t };
        let tb = t - ta;
        if tb > 0 {
            self.ensure_vb()?;
        }
        let tv0 = std::time::Instant::now();
        let pos0 = sq.toks.len();
        self.ensure_kv(sq, pos0 + t)?;
        self.check_epoch(sq);
        let pre = self.pre.borrow();
        let pb = pre.as_ref().unwrap();
        let preb = self.pre_b.borrow();
        let s = &self.s;
        let mut e = vec![0f32; t * n];
        for (i, &tok) in toks.iter().enumerate() {
            self.r.tok_embd.row(tok as usize, &mut e[i * n..(i + 1) * n]);
        }
        self.htod(pb.v["emb"], &e[..ta * n])?;
        let mut rows = vec![];
        for &tok in toks {
            sq.toks.push(tok);
            if self.r.ple_table.is_some() {
                rows.extend(self.r.ple_rows(&sq.toks));
            }
        }
        let pe = self.r.ple_table.as_ref().map(|table| self.gather_rows(table, &rows));
        if let Some(pe) = &pe {
            self.htod(pb.v["pemb"], &pe[..pe.len() / t * ta])?;
        }
        self.htod(self.p(&pb.i["ps"]), &[pos0 as i32, pos0 as i32])?;
        if let Some(pbb) = preb.as_ref().filter(|_| tb > 0) {
            self.htod(pbb.v["emb"], &e[ta * n..])?;
            if let Some(pe) = &pe {
                self.htod(pbb.v["pemb"], &pe[pe.len() / t * ta..])?;
            }
            self.htod(self.p(&pbb.i["ps"]), &[(pos0 + ta) as i32, (pos0 + ta) as i32])?;
        }
        let kp: Vec<i32> = (pos0..pos0 + t).map(|p| p as i32).collect();
        self.htod(self.p(&sq.kpos) + (pos0 * 4) as u64, &kp)?;
        let ntop = hp.idx_top_k / hp.kpool;
        let nvmax = (pos0 + t) / hp.kpool;
        let sparse = nvmax > ntop;
        let nvb = if sparse { nvmax.next_power_of_two() } else { 0 };
        let graphs = std::env::var_os("INKCPP_NOGRAPH").is_none();
        let nl = self.layers.len();
        // the halves: A (rows 0..ta of the main workspace) and B (its own workspace; its last segment brings its
        // rows into the main one and runs the head for all t)
        let ga = VGroup { pb, t: ta, snap_off: 0, nsnap: if tb > 0 { ta } else { ta - 1 }, ev: &self.handoff, head: if tb > 0 { VHead::None } else { VHead::Own }, key: (t, sparse, nvb, k) };
        let gb = preb.as_ref().filter(|_| tb > 0).map(|pbb| VGroup { pb: pbb, t: tb, snap_off: ta, nsnap: tb - 1, ev: &self.handoff_b, head: VHead::Merge(pb, ta), key: (t + 16, sparse, nvb, k) });
        let tv1 = std::time::Instant::now();
        self.cache_activate()?;
        if self.profiling() {
            let mut pf = self.prof.borrow_mut();
            *pf.entry("verify: host prep").or_default() += (tv1 - tv0).as_secs_f64();
            *pf.entry("verify: cache activate").or_default() += tv1.elapsed().as_secs_f64();
        }
        let mut fresh: [Vec<cudarc::driver::CudaGraph>; 2] = [vec![], vec![]];
        let have = [graphs && sq.vgraphs.contains_key(&ga.key), graphs && gb.as_ref().is_some_and(|g| sq.vgraphs.contains_key(&g.key))];
        let launch = |sq: &Seq, g: &VGroup, gi: usize, seg: usize, fresh: &mut [Vec<cudarc::driver::CudaGraph>; 2]| -> Result<()> {
            if have[gi] {
                sq.vgraphs[&g.key][seg].launch()?;
            } else {
                if graphs {
                    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                }
                self.verify_seg(sq, g, seg, nvb.max(nvmax), sparse, k);
                if graphs {
                    let gr = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?.context("empty graph")?;
                    gr.launch()?;
                    fresh[gi].push(gr);
                }
            }
            // WDDM batches submissions: push this segment to the GPU now, before the CPU turns to the other half
            if std::env::var_os("INKCPP_NOFLUSH").is_none() {
                unsafe { cudarc::driver::sys::cuStreamQuery(s.cu_stream()) };
            }
            Ok(())
        };
        // one half's CPU experts of layer il (after its hand-off): the expert ids it routed
        let cpu = |g: &VGroup, il: usize, guess: &[usize]| -> Result<Vec<usize>> {
            let tw = std::time::Instant::now();
            g.ev[il].synchronize()?;
            let tc = std::time::Instant::now();
            let l = &self.layers[il];
            let kx = hp.n_used;
            let np = g.t * kx;
            let hx = g.pb.hx.s();
            let (x, rest) = hx.split_at(g.t * n);
            let map = l.map_h.borrow();
            let ids: Vec<usize> = (0..np).map(|i| rest[i].to_bits() as usize).collect();
            let pairs: Vec<(usize, usize, f32)> = (0..np).filter(|&i| map[ids[i]] < 0).map(|i| (i / kx, ids[i], rest[np + i])).collect();
            drop(map);
            cpuexp::moe_batch(&self.pool, &l.cpu, x, g.t, &pairs, g.pb.hy.s());
            if self.pf_top > 0 && g.snap_off == 0 {
                let mut xp = self.xprev.borrow_mut();
                xp.clear();
                xp.extend_from_slice(x);
                if self.profiling() {
                    let mut cpu_ids: Vec<usize> = pairs.iter().map(|p| p.1).collect();
                    cpu_ids.dedup();
                    self.pf_stats(guess, &cpu_ids);
                }
            }
            if self.profiling() {
                let mut pf = self.prof.borrow_mut();
                *pf.entry("verify: gpu wait").or_default() += (tc - tw).as_secs_f64();
                *pf.entry("verify: cpu experts").or_default() += tc.elapsed().as_secs_f64();
                *pf.entry(if g.snap_off == 0 { "verify: A gpu wait" } else { "verify: B gpu wait" }).or_default() += (tc - tw).as_secs_f64();
                *pf.entry(if g.snap_off == 0 { "verify: A cpu" } else { "verify: B cpu" }).or_default() += tc.elapsed().as_secs_f64();
                *pf.entry("verify: cpu pairs (count)").or_default() += pairs.len() as f64 / 1e3;
            }
            Ok(ids)
        };
        launch(sq, &ga, 0, 0, &mut fresh)?;
        if let Some(g) = &gb {
            launch(sq, g, 1, 0, &mut fresh)?;
        }
        for il in 0..nl {
            let guess = if self.pf_top > 0 && il > 0 { self.prefetch_layer(il) } else { vec![] };
            let mut ids = cpu(&ga, il, &guess)?;
            launch(sq, &ga, 0, il + 1, &mut fresh)?;
            if let Some(g) = &gb {
                ids.extend(cpu(g, il, &[])?);
                launch(sq, g, 1, il + 1, &mut fresh)?;
            }
            // every half's layer-il cached-expert kernels are queued: the cache may move now
            self.cache_update(il, &ids)?;
            self.cache_flush(il)?;
        }
        let [fa, fb] = fresh;
        if !fa.is_empty() {
            sq.vgraphs.insert(ga.key, fa);
        }
        if let (Some(g), false) = (&gb, fb.is_empty()) {
            sq.vgraphs.insert(g.key, fb);
        }
        let tf = std::time::Instant::now();
        s.synchronize()?;
        if self.profiling() {
            *self.prof.borrow_mut().entry("verify: head wait").or_default() += tf.elapsed().as_secs_f64();
        }
        let h = self.host_tk.s();
        Ok((0..t).map(|r| (0..k).map(|i| (h[r * 128 + i], h[r * 128 + 64 + i].to_bits())).collect()).collect())
    }

    /// One segment of one half of a verify: seg 0 = embeddings + layer 0's front; seg il + 1 = layer il's MoE sum
    /// + layer il + 1's front; seg nl = the last MoE sum (+ the head).
    fn verify_seg(&self, sq: &Seq, g: &VGroup, seg: usize, nv_grid: usize, sparse: bool, k: usize) {
        let hp = &self.r.hp;
        let (n, hc, hcn, kx) = (hp.n_embd, hp.hc, hp.hc * hp.n_embd, hp.n_used);
        let (pb, t) = (g.pb, g.t);
        let v = |k: &str| pb.v[k];
        let iv = |k: &str| self.p(&pb.i[k]);
        let s = &self.s;
        let nl = self.layers.len();
        if seg == 0 {
            self.launch("hc_init", (n.div_ceil(256) as u32, t as u32), 256, &[A::P(v("emb")), A::P(v("res")), A::I(n as i32), A::I(hc as i32)]);
        } else {
            let l = &self.layers[seg - 1];
            self.launch("moe_sum", (n.div_ceil(256) as u32, t as u32), 256, &[A::P(v("yd")), A::P(iv("ids")), A::P(l.map_d), A::I(kx as i32), A::P(pb.hy.dev), A::P(v("out")), A::I(n as i32), A::I(t as i32)]);
            self.launch("shared_add", (t as u32, 1), 256, &[A::P(self.p(&l.sh_gi)), A::P(v("cur")), A::P(v("sh")), A::P(v("out")), A::I(n as i32)]);
            self.hc_post_t(pb, &l.hc_ffn, t);
        }
        if seg == nl {
            // heads for every position; residual rows kept for the MTP
            let (hb, tt) = match g.head {
                VHead::None => return,
                VHead::Own => (pb, t),
                VHead::Merge(main, ta) => {
                    unsafe { cudarc::driver::result::memcpy_dtod_async(main.v["res"] + (ta * hcn * 4) as u64, v("res"), t * hcn * 4, s.cu_stream()).unwrap() };
                    (main, ta + t)
                }
            };
            let hv = |k: &str| hb.v[k];
            unsafe { cudarc::driver::result::memcpy_dtod_async(hv("mh"), hv("res"), tt * hcn * 4, s.cu_stream()).unwrap() };
            self.hc_mix_t(hb, &self.head, tt);
            self.gemm(&self.output, hv("cur"), n, hv("logits2"), hp.n_vocab, tt);
            for r in 0..tt {
                self.topk_at(hv("logits2") + (r * hp.n_vocab * 4) as u64, k, self.p(&self.b.tkv), self.p(&self.b.tki));
                let hk = self.host_tk.s();
                unsafe {
                    cudarc::driver::result::memcpy_dtoh_async(&mut hk[r * 128..r * 128 + k], self.p(&self.b.tkv), s.cu_stream()).unwrap();
                    cudarc::driver::result::memcpy_dtoh_async(&mut hk[r * 128 + 64..r * 128 + 64 + k], self.p(&self.b.tki), s.cu_stream()).unwrap();
                }
            }
            return;
        }
        let il = seg;
        let l = &self.layers[il];
        let ls = &sq.layers[il];
        if let Some(p) = &l.ple {
            self.gemm(&p.key, v("pemb"), 2048, v("pkey"), hcn, t);
            self.gemm(&p.value, v("pemb"), 2048, v("pval"), n, t);
            self.launch("hc_norm", ((hc * t) as u32, 1), 256, &[A::P(v("pkey")), A::P(self.p(&p.nk)), A::P(v("pkey")), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
            self.launch("hc_norm", ((hc * t) as u32, 1), 256, &[A::P(v("res")), A::P(self.p(&p.nq)), A::P(v("pq")), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
            self.launch("ple_gate", (hc as u32, t as u32), 256, &[A::P(v("pkey")), A::P(v("pq")), A::P(v("pval")), A::P(v("pg")), A::I(n as i32), A::I(hc as i32)]);
            self.launch("hc_norm", ((hc * t) as u32, 1), 256, &[A::P(v("pg")), A::P(self.p(&p.nc)), A::P(v("pn")), A::I(n as i32), A::I(hc as i32), A::F(hp.eps)]);
            self.launch("ple_conv_seq", (hcn.div_ceil(256) as u32, 1), 256, &[A::P(v("res")), A::P(v("pg")), A::P(v("pn")), A::P(self.p(&p.conv)), A::P(self.p(&sq.ple_hist)), A::I(hcn as i32), A::I(hp.ple_kern as i32), A::I(hp.ple_ngram as i32), A::I(t as i32), A::P(self.p(&sq.ple_snap) + (g.snap_off * sq.ple_hist.len() * 4) as u64), A::I(g.nsnap as i32)]);
        }
        self.hc_mix_t(pb, &l.hc_attn, t);
        match &l.mix {
            GMix::Gdn { qkvz, ba, conv, dt, a, norm, out } => {
                let ch = hp.d_state * hp.n_kh * 2 + hp.d_state * hp.n_vh;
                self.gemm(qkvz, v("cur"), n, v("big"), qkvz.rows, t);
                self.gemm(ba, v("cur"), n, v("ba"), 64, t);
                self.launch("gdn_conv_seq", (ch.div_ceil(256) as u32, 1), 256, &[A::P(v("big")), A::L(qkvz.rows as i64), A::P(self.p(conv)), A::P(self.p(ls.hist.as_ref().unwrap())), A::P(v("c")), A::I(ch as i32), A::I(t as i32), A::P(self.p(sq.snap_h[il].as_ref().unwrap()) + (g.snap_off * ls.hist.as_ref().unwrap().len() * 4) as u64), A::I(g.nsnap as i32)]);
                self.launch(
                    "gdn_step_seq",
                    (hp.n_vh as u32, 1),
                    256,
                    &[A::P(v("c")), A::I(ch as i32), A::P(v("ba")), A::L(64), A::P(self.p(dt)), A::P(self.p(a)), A::P(self.p(ls.m.as_ref().unwrap())), A::P(v("o")), A::I(hp.n_kh as i32), A::I(hp.n_vh as i32), A::I(hp.d_state as i32), A::F(hp.eps), A::I(t as i32), A::P(self.p(sq.snap_m[il].as_ref().unwrap()) + (g.snap_off * ls.m.as_ref().unwrap().len() * 4) as u64), A::I(g.nsnap as i32)],
                );
                self.launch("gdn_out_seq", (hp.n_vh as u32, t as u32), 128, &[A::P(v("o")), A::P(v("big") + (ch * 4) as u64), A::L(qkvz.rows as i64), A::P(self.p(norm)), A::I(hp.d_state as i32), A::I(hp.n_vh as i32), A::F(hp.eps)]);
                self.gemm(out, v("o"), out.cols, v("out"), n, t);
            }
            GMix::Attn { .. } => self.attn_t(pb, &l.mix, ls, self.p(&sq.kpos), iv("ps"), t, sparse, nv_grid),
        }
        self.hc_post_t(pb, &l.hc_attn, t);
        self.hc_mix_t(pb, &l.hc_ffn, t);
        // MoE front: router, hand-off through mapped memory, cached experts on the GPU, shared expert
        self.gemm(&l.router, v("cur"), n, v("rl"), hp.n_exp, t);
        self.launch("router", (t as u32, 1), hp.n_exp as u32, &[A::P(v("rl")), A::I(hp.n_exp as i32), A::I(kx as i32), A::P(iv("ids")), A::P(v("wts"))]);
        let np = t * kx;
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(pb.hx.dev, v("cur"), t * n * 4, s.cu_stream()).unwrap();
            cudarc::driver::result::memcpy_dtod_async(pb.hx.dev + (t * n * 4) as u64, iv("ids"), np * 4, s.cu_stream()).unwrap();
            cudarc::driver::result::memcpy_dtod_async(pb.hx.dev + ((t * n + np) * 4) as u64, v("wts"), np * 4, s.cu_stream()).unwrap();
        }
        let ev = g.ev[il].cu_event();
        let mut r = unsafe { cudarc::driver::sys::cuEventRecordWithFlags(ev, s.cu_stream(), 1) };
        if r == cudarc::driver::sys::CUresult::CUDA_ERROR_ILLEGAL_STATE {
            r = unsafe { cudarc::driver::sys::cuEventRecord(ev, s.cu_stream()) };
        }
        assert_eq!(r, cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuEventRecord");
        if let Some(c) = l.cache.borrow().as_ref() {
            let pk = &l.cpu;
            let (gk, dk) = match pk.gu_ty {
                GType::IQ4_XS => ("mxgu_iq4_xs", "mxdn_q4_k"),
                _ => ("mxgu_q5_k", "mxdn_q5_k"),
            };
            let base = c.buf.va;
            self.launch(gk, (256, np as u32), 128, &[A::P(base), A::L(pk.unit as i64), A::L(pk.gr as i64), A::P(iv("ids")), A::P(l.map_d), A::I(kx as i32), A::P(v("cur")), A::L(n as i64), A::P(v("gu"))]);
            self.launch("swiglu_pairs", (2, np as u32), 256, &[A::P(v("gu")), A::P(v("h")), A::I(512), A::P(iv("ids")), A::P(l.map_d)]);
            self.launch(dk, ((n / 4) as u32, np as u32), 128, &[A::P(base), A::L(pk.unit as i64), A::L(pk.gr as i64), A::L(pk.dsb as i64), A::P(iv("ids")), A::P(l.map_d), A::P(v("h")), A::P(v("yd")), A::P(v("wts")), A::I(n as i32)]);
        }
        self.gemm(&l.sh_gate, v("cur"), n, v("sg"), 512, t);
        self.gemm(&l.sh_up, v("cur"), n, v("su"), 512, t);
        self.launch("swiglu", ((t * 512).div_ceil(256) as u32, 1), 256, &[A::P(v("sg")), A::P(v("su")), A::P(v("sa")), A::I((t * 512) as i32)]);
        self.gemm(&l.sh_down, v("sa"), 512, v("sh"), n, t);
    }
}

/// Chooses, token by token, how deep to speculate: 0 = a plain step, d = a round with d drafts. Each depth's seconds
/// and tokens per decision are tracked; the best tokens-per-second depth is used, switching only for a clear (5%)
/// gain. Every 48 decisions the other depths are probed twice each. Only decisions following one of the same kind
/// (plain or round) are measured: a round right after plain steps pays the draft head's catch-up.
pub struct SpecPolicy {
    secs: [Ema; VMAX],
    tpr: [Ema; VMAX],
    k: u64,
    probe: Vec<usize>,
    prev: Option<usize>,
    mode: usize,
    /// deepest depth allowed (INKCPP_DRAFT)
    pub max: usize,
}

impl Default for SpecPolicy {
    fn default() -> Self {
        let max = std::env::var("INKCPP_DRAFT").ok().and_then(|v| v.parse().ok()).unwrap_or(VMAX - 1).min(VMAX - 1);
        SpecPolicy { secs: Default::default(), tpr: Default::default(), k: 0, probe: vec![], prev: None, mode: 0, max }
    }
}

#[derive(Default)]
struct Ema {
    v: f64,
    n: u32,
}

impl Ema {
    fn add(&mut self, x: f64) {
        self.n += 1;
        match self.n {
            1 => self.v = x,
            _ if x > 3.0 * self.v => {} // an outlier (building a CUDA graph, a cache resize)
            _ => self.v += 0.2 * (x - self.v),
        }
    }
}

impl SpecPolicy {
    fn rate(&self, d: usize) -> f64 {
        if d == 0 { 1.0 / self.secs[0].v } else { self.tpr[d].v / self.secs[d].v }
    }
    /// the depth for the next decision
    pub fn depth(&mut self) -> usize {
        self.k += 1;
        // warm-up: every depth measured 3 times, shallow first
        if let Some(d) = (0..=self.max).find(|&d| self.secs[d].n < 3) {
            return d;
        }
        if let Some(d) = self.probe.pop() {
            return d;
        }
        let best = (0..=self.max).max_by(|&a, &b| self.rate(a).total_cmp(&self.rate(b))).unwrap();
        if self.rate(best) > 1.05 * self.rate(self.mode) {
            self.mode = best;
        }
        if self.k % 48 == 0 {
            for d in (0..=self.max).filter(|&d| d != self.mode) {
                self.probe.extend([d, d]);
            }
        }
        self.mode
    }
    /// a plain step took `secs`
    pub fn record_step(&mut self, secs: f64) {
        self.record(0, secs, 1);
    }
    /// a round of depth `d` took `secs` and emitted `emitted` tokens
    pub fn record(&mut self, d: usize, secs: f64, emitted: usize) {
        if self.prev.map(|p| (p == 0) == (d == 0)) == Some(true) {
            self.secs[d].add(secs);
            self.tpr[d].add(emitted as f64);
        }
        self.prev = Some(d);
    }
    /// per depth: (seconds per decision, tokens per decision)
    pub fn estimates(&self) -> Vec<(f64, f64)> {
        (0..=self.max).map(|d| (self.secs[d].v, if d == 0 { 1.0 } else { self.tpr[d].v })).collect()
    }
}

struct Defer<F: FnMut()>(F);
impl<F: FnMut()> Drop for Defer<F> {
    fn drop(&mut self) {
        (self.0)()
    }
}

/// Free VRAM for real: freed buffers sit in the stream-ordered allocator's pool until trimmed, and planning with a
/// stale figure oversubscribes the card (WDDM then pages VRAM to system memory, several times slower).
fn vram_free(s: &CudaStream) -> Result<usize> {
    s.synchronize()?;
    unsafe {
        let mut dev = 0;
        cudarc::driver::sys::cuCtxGetDevice(&mut dev);
        let mut pool = std::ptr::null_mut();
        if cudarc::driver::sys::cuDeviceGetMemPool(&mut pool, dev) == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            cudarc::driver::sys::cuMemPoolTrimTo(pool, 0);
        }
    }
    Ok(cudarc::driver::result::mem_get_info()?.0)
}

/// A device buffer at a fixed virtual address whose physical backing grows and shrinks at the tail (CUDA virtual
/// memory management): the expert cache resizes without moving, so captured graphs stay valid, and released memory
/// goes straight back to the card (no allocator pool keeping it).
struct VmBuf {
    va: u64,
    reserved: usize,
    gran: usize,
    dev: i32,
    /// (offset, size, handle) of the mapped pieces, in address order
    maps: Vec<(usize, usize, cudarc::driver::sys::CUmemGenericAllocationHandle)>,
}

impl VmBuf {
    fn prop(dev: i32) -> cudarc::driver::sys::CUmemAllocationProp {
        use cudarc::driver::sys::*;
        let mut p: CUmemAllocationProp = unsafe { std::mem::zeroed() };
        p.type_ = CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type_ = CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id = dev;
        p
    }

    fn new(reserve: usize) -> Result<Self> {
        use cudarc::driver::sys::*;
        unsafe {
            let mut dev = 0;
            cuCtxGetDevice(&mut dev).result()?;
            let prop = Self::prop(dev);
            let mut gran = 0usize;
            cuMemGetAllocationGranularity(&mut gran, &prop, CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED).result()?;
            let reserved = reserve.max(1).next_multiple_of(gran);
            let mut va = 0u64;
            cuMemAddressReserve(&mut va, reserved, gran, 0, 0).result()?;
            Ok(VmBuf { va, reserved, gran, dev, maps: vec![] })
        }
    }

    fn mapped(&self) -> usize {
        self.maps.last().map(|m| m.0 + m.1).unwrap_or(0)
    }

    /// Back at least `bytes` from the start.
    fn grow_to(&mut self, bytes: usize) -> Result<()> {
        use cudarc::driver::sys::*;
        let end = self.mapped();
        if bytes <= end {
            return Ok(());
        }
        // in pieces, so a later shrink can give back all but the last piece's slack
        let piece = self.gran.max(4 << 20).next_multiple_of(self.gran);
        let mut end = end;
        while end < bytes {
            let sz = piece.min(self.reserved - end);
            anyhow::ensure!(sz > 0, "VmBuf: past the reservation");
            unsafe {
                let prop = Self::prop(self.dev);
                let mut h = 0;
                cuMemCreate(&mut h, sz, &prop, 0).result()?;
                if let Err(e) = cuMemMap(self.va + end as u64, sz, 0, h, 0).result() {
                    cuMemRelease(h);
                    return Err(e.into());
                }
                let mut acc: CUmemAccessDesc = std::mem::zeroed();
                acc.location = prop.location;
                acc.flags = CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                cuMemSetAccess(self.va + end as u64, sz, &acc, 1).result()?;
                self.maps.push((end, sz, h));
            }
            end += sz;
        }
        Ok(())
    }

    /// Release the pieces lying wholly past `bytes` (the caller synchronized: nothing uses them any more).
    fn shrink_to(&mut self, bytes: usize) {
        while let Some(&(off, sz, h)) = self.maps.last() {
            if off < bytes {
                break;
            }
            unsafe {
                cudarc::driver::sys::cuMemUnmap(self.va + off as u64, sz);
                cudarc::driver::sys::cuMemRelease(h);
            }
            self.maps.pop();
        }
    }
}

impl Drop for VmBuf {
    fn drop(&mut self) {
        self.shrink_to(0);
        unsafe { cudarc::driver::sys::cuMemAddressFree(self.va, self.reserved) };
    }
}

impl Drop for Q4Gpu<'_> {
    fn drop(&mut self) {
        // the refill thread reads the packed experts and the pinned buffers this engine owns
        let _ = self.stop_refill();
    }
}

/// Kernel micro-benchmark without a model: `inkcpp tcbench <kernel> <rows> <cols> <tokens> <row bytes>` times a dense
/// prefill GEMM (weights filled with a constant byte pattern; the time does not depend on the values).
pub fn tc_bench(kernel: &str, rows: usize, cols: usize, t: usize, rb: usize) -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let s = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_binary(CUBIN.to_vec()))?;
    let f = module.load_function(kernel)?;
    let mut w = s.alloc_zeros::<u8>(rows * rb + rows * cols / 16)?;
    s.memset_zeros(&mut w)?;
    let x = s.alloc_zeros::<f32>(t * cols)?;
    let y = s.alloc_zeros::<f32>(t * rows)?;
    let nt = if kernel.starts_with("tg64") { 64 } else if kernel.starts_with("tg128") { 128 } else { 64 };
    let (rt, grid) = if kernel.starts_with("tg") { (128, (rows.div_ceil(128) as u32, t.div_ceil(nt) as u32, 1)) } else { (64, (rows.div_ceil(64) as u32, t.div_ceil(64) as u32, 1)) };
    let _ = rt;
    let (wp, xp, yp) = (ptr(&s, &w), ptr(&s, &x), ptr(&s, &y));
    let args = [A::P(wp), A::L(rb as i64), A::L((rows * rb) as i64), A::I(cols as i32), A::I(rows as i32), A::P(xp), A::L(cols as i64), A::P(yp), A::L(rows as i64), A::I(t as i32)];
    let raw: Vec<u64> = args.iter().map(|a| a.raw()).collect();
    let run = || -> Result<()> {
        let mut b = s.launch_builder(&f);
        for r in &raw {
            b.arg(r);
        }
        unsafe { b.launch(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    };
    run()?;
    s.synchronize()?;
    let reps = 20;
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        run()?;
    }
    s.synchronize()?;
    let dt = t0.elapsed().as_secs_f64() / reps as f64;
    println!("{kernel} {rows}x{cols} x {t} tokens: {:.3} ms, {:.1} TFLOPS", dt * 1e3, 2.0 * (rows * cols * t) as f64 / dt / 1e12);
    Ok(())
}
