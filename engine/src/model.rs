//! CPU reference forward pass for Inkling 2 Mini (`inkling2_loop`). Plain f32, whole sequence at once, written
//! op-for-op after llama.cpp's src/models/inkling2.cpp + inkling2-loop.cpp so that every intermediate can be checked
//! against `llama-eval-callback` (same tensor names in the dump). Slow on purpose: it is the yardstick that the fast
//! kernels (M3) are measured against.

use crate::gguf::{GType, Gguf, TensorInfo};
use anyhow::{Context, Result};
use rayon::prelude::*;

const KV_FP4: [f32; 16] = [0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.];
const CTRL: [&str; 4] = ["q", "k", "v", "ffn"];

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    sign * match e {
        0 => m * 2f32.powi(-24),
        31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// UE4M3 scale, times 0.5 to match the doubled E2M1 table (as ggml's ggml_ue4m3_to_fp32)
fn ue4m3(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let e = ((x >> 3) & 0xf) as i32;
    let m = (x & 7) as f32;
    let raw = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    raw * 0.5
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..16 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Per weight type: matmul time and bytes streamed (INKCPP_PROF=1 prints them after each generate).
pub mod prof {
    use crate::gguf::GType;
    use std::sync::Mutex;
    use std::time::Duration;
    static P: Mutex<Vec<(String, Duration, usize, usize)>> = Mutex::new(Vec::new());
    pub fn add(ty: GType, bytes: usize, d: Duration) {
        let mut p = P.lock().unwrap();
        let k = ty.name();
        match p.iter_mut().find(|e| e.0 == k) {
            Some(e) => {
                e.1 += d;
                e.2 += bytes;
                e.3 += 1
            }
            None => p.push((k, d, bytes, 1)),
        }
    }
    pub fn take() -> String {
        let mut p = P.lock().unwrap();
        let s = p
            .iter()
            .map(|(k, d, b, n)| format!("{k}: {:.2} s, {:.2} GB, {:.1} GB/s, {n} calls", d.as_secs_f64(), *b as f64 / 1e9, *b as f64 / 1e9 / d.as_secs_f64().max(1e-9)))
            .collect::<Vec<_>>()
            .join("
");
        p.clear();
        s
    }
}

/// A weight matrix: `rows` rows of `cols` values, stored in the GGUF's own format.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub ty: GType,
    pub data: &'a [u8],
    pub cols: usize,
    pub rows: usize,
}

impl<'a> Mat<'a> {
    pub fn new(t: &TensorInfo, data: &'a [u8]) -> Self {
        let cols = t.shape[0] as usize;
        Mat { ty: t.ty, data, cols, rows: (t.n_elements() as usize) / cols }
    }

    fn row_bytes(&self) -> usize {
        let (be, bb) = self.ty.block().expect("supported type");
        self.cols / be as usize * bb as usize
    }

    /// `n` consecutive matrices of `rows / n` rows (experts): the i-th one.
    pub fn part(&self, i: usize, n: usize) -> Mat<'a> {
        let rows = self.rows / n;
        let b = rows * self.row_bytes();
        Mat { data: &self.data[i * b..(i + 1) * b], rows, ..*self }
    }

    /// The first `rows` rows.
    pub fn head(&self, rows: usize) -> Mat<'a> {
        Mat { data: &self.data[..rows * self.row_bytes()], rows, ..*self }
    }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        let d = &self.data[r * rb..(r + 1) * rb];
        match self.ty {
            GType::F32 => {
                for (o, c) in out.iter_mut().zip(d.chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            GType::F16 => {
                for (o, c) in out.iter_mut().zip(d.chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            GType::BF16 => {
                for (o, c) in out.iter_mut().zip(d.chunks_exact(2)) {
                    *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                }
            }
            GType::Q8_0 => {
                for (o, b) in out.chunks_exact_mut(32).zip(d.chunks_exact(34)) {
                    let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for k in 0..32 {
                        o[k] = s * (b[2 + k] as i8) as f32;
                    }
                }
            }
            GType::NVFP4 => {
                for (o, b) in out.chunks_exact_mut(64).zip(d.chunks_exact(36)) {
                    for s in 0..4 {
                        let sc = ue4m3(b[s]);
                        for j in 0..8 {
                            let q = b[4 + s * 8 + j];
                            o[s * 16 + j] = KV_FP4[(q & 15) as usize] * sc;
                            o[s * 16 + j + 8] = KV_FP4[(q >> 4) as usize] * sc;
                        }
                    }
                }
            }
            GType::Other(t) => panic!("unsupported tensor type {t}"),
            t => crate::quants::dequant_row(t, d, out),
        }
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for (r, o) in v.chunks_exact_mut(self.cols).enumerate() {
            self.row(r, o);
        }
        v
    }

    /// y[t][r] = row_r . x[t] for `t` inputs of `cols` values; each row is decoded once for all inputs.
    pub fn mul(&self, x: &[f32], t: usize) -> Vec<f32> {
        let t0 = std::time::Instant::now();
        let y = self.mul_inner(x, t);
        prof::add(self.ty, self.data.len(), t0.elapsed());
        y
    }

    fn mul_inner(&self, x: &[f32], t: usize) -> Vec<f32> {
        assert_eq!(x.len(), t * self.cols, "input does not match the matrix width");
        if matches!(self.ty, GType::Q8_0 | GType::NVFP4) && std::env::var_os("INKCPP_SLOW").is_none() {
            return self.mul_q8(x, t);
        }
        let emulated;
        let x = if emulate_ggml() {
            emulated = round_like_ggml(self.ty, x);
            &emulated[..]
        } else {
            x
        };
        const CH: usize = 16;
        let mut yt = vec![0f32; self.rows * t]; // [row][t]
        yt.par_chunks_mut(CH * t).enumerate().for_each(|(ci, chunk)| {
            let mut buf = vec![0f32; self.cols];
            for (k, yr) in chunk.chunks_mut(t).enumerate() {
                self.row(ci * CH + k, &mut buf);
                for (ti, y) in yr.iter_mut().enumerate() {
                    *y = dot(&buf, &x[ti * self.cols..(ti + 1) * self.cols]);
                }
            }
        });
        let mut y = vec![0f32; self.rows * t];
        for r in 0..self.rows {
            for ti in 0..t {
                y[ti * self.rows + r] = yt[r * t + ti];
            }
        }
        y
    }
}

/// INKCPP_EMULATE=1: round activations the way llama.cpp's CPU backend does before a quantized matmul
/// (Q8_0 blocks with an f16 scale for Q8_0/NVFP4 weights, bf16 for BF16 weights), to compare bit-closer.
fn emulate_ggml() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var_os("INKCPP_EMULATE").is_some())
}

fn round_like_ggml(ty: GType, x: &[f32]) -> Vec<f32> {
    match ty {
        GType::Q8_0 | GType::NVFP4 => {
            let mut y = x.to_vec();
            for b in y.chunks_exact_mut(32) {
                let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let d16 = half::f16::from_f32(d).to_f32();
                b.iter_mut().for_each(|v| *v = (*v * id).round() * d16);
            }
            y
        }
        GType::BF16 => x.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect(),
        _ => x.to_vec(),
    }
}

impl Mat<'_> {
    /// Quantized path: activations to Q8_0 once, then AVX2 integer dots against every row (one pass over the weights).
    fn mul_q8(&self, x: &[f32], t: usize) -> Vec<f32> {
        use crate::kernels::*;
        let acts: Vec<Q8> = x.chunks_exact(self.cols).map(quantize_q8).collect();
        let rb = self.row_bytes();
        let f = if self.ty == GType::Q8_0 { dot_q8_0 } else { dot_nvfp4 };
        const CH: usize = 32;
        let mut yt = vec![0f32; self.rows * t]; // [row][t]
        yt.par_chunks_mut(CH * t).enumerate().for_each(|(ci, chunk)| {
            for (k, yr) in chunk.chunks_mut(t).enumerate() {
                let r = ci * CH + k;
                let w = &self.data[r * rb..(r + 1) * rb];
                for (y, a) in yr.iter_mut().zip(&acts) {
                    // SAFETY: built with target-cpu=znver3 (AVX2 + FMA); rows hold whole blocks
                    *y = unsafe { f(w, a) };
                }
            }
        });
        if t == 1 {
            return yt;
        }
        let mut y = vec![0f32; self.rows * t];
        for r in 0..self.rows {
            for ti in 0..t {
                y[ti * self.rows + r] = yt[r * t + ti];
            }
        }
        y
    }
}

/// Several matmuls in one parallel pass over all their rows (e.g. the 8 experts of a layer): one pool wake-up and
/// one continuous weight stream instead of many small ones. Each job: (matrix, input [t][cols], t).
pub fn mul_batch(jobs: &[(Mat, &[f32], usize)]) -> Vec<Vec<f32>> {
    use crate::kernels::*;
    if jobs.iter().any(|(m, _, _)| !matches!(m.ty, GType::Q8_0 | GType::NVFP4)) || std::env::var_os("INKCPP_SLOW").is_some() {
        return jobs.iter().map(|(m, x, t)| m.mul(x, *t)).collect();
    }
    let t0 = std::time::Instant::now();
    let acts: Vec<Vec<Q8>> = jobs.iter().map(|(m, x, _)| x.chunks_exact(m.cols).map(quantize_q8).collect()).collect();
    const CH: usize = 32;
    let tasks: Vec<(usize, usize)> = jobs.iter().enumerate().flat_map(|(j, (m, _, _))| (0..m.rows).step_by(CH).map(move |r| (j, r))).collect();
    let parts: Vec<Vec<f32>> = tasks
        .par_iter()
        .map(|&(j, r0)| {
            let (m, _, t) = &jobs[j];
            let rb = m.row_bytes();
            let f = if m.ty == GType::Q8_0 { dot_q8_0 } else { dot_nvfp4 };
            let r1 = (r0 + CH).min(m.rows);
            let mut out = vec![0f32; (r1 - r0) * t];
            for r in r0..r1 {
                let w = &m.data[r * rb..(r + 1) * rb];
                for (ti, a) in acts[j].iter().enumerate() {
                    // SAFETY: AVX2/FMA target; whole blocks per row
                    out[ti * (r1 - r0) + (r - r0)] = unsafe { f(w, a) };
                }
            }
            out
        })
        .collect();
    let mut res: Vec<Vec<f32>> = jobs.iter().map(|(m, _, t)| vec![0f32; m.rows * t]).collect();
    for (&(j, r0), part) in tasks.iter().zip(&parts) {
        let (m, _, t) = &jobs[j];
        let n = part.len() / t;
        for ti in 0..*t {
            res[j][ti * m.rows + r0..ti * m.rows + r0 + n].copy_from_slice(&part[ti * n..(ti + 1) * n]);
        }
    }
    let bytes: usize = jobs.iter().map(|(m, _, _)| m.data.len()).sum();
    prof::add(jobs[0].0.ty, bytes, t0.elapsed());
    res
}

/// RMS norm of each `n`-value row, times `w` if given.
pub fn rms_norm(x: &[f32], n: usize, w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(n) {
        let s = 1.0 / ((row.iter().map(|v| v * v).sum::<f32>() / n as f32) + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v *= s * w.map_or(1.0, |w| w[i]);
        }
    }
    y
}

/// Each `n`-value row times the per-channel `scale` (repeating), then scaled down to an L2 norm of at most `thr`.
fn clip(x: &mut [f32], n: usize, scale: Option<&[f32]>, thr: f32) {
    let per = scale.map_or(0, |s| s.len());
    for (i, row) in x.chunks_exact_mut(n).enumerate() {
        if let Some(s) = scale {
            let off = (i * n) % per;
            for (k, v) in row.iter_mut().enumerate() {
                *v *= s[off + k];
            }
        }
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        let f = thr / norm.max(thr);
        row.iter_mut().for_each(|v| *v *= f);
    }
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Causal short convolution (`w`: n_conv taps per channel, oldest first) with a residual; `dynamic` adds
/// input-dependent taps per head, `[t][heads * n_conv]` with lag 0 = the current token.
/// `hist` holds the previous n_conv - 1 inputs of this sequence (zeros at the start) and is advanced.
fn convolve(x: &[f32], c: usize, w: &[f32], dynamic: Option<&[f32]>, n_conv: usize, hist: &mut Vec<f32>) -> Vec<f32> {
    let t = x.len() / c;
    let h = n_conv - 1;
    if hist.len() != h * c {
        *hist = vec![0f32; h * c];
    }
    let mut full = std::mem::take(hist);
    full.extend_from_slice(x);
    let at = |s: isize, ch: usize| full[(s + h as isize) as usize * c + ch];
    let mut y = vec![0f32; t * c];
    let heads = dynamic.map_or(1, |d| d.len() / t / n_conv);
    let norm = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    for ti in 0..t {
        for ch in 0..c {
            let mut o = 0f32;
            for k in 0..n_conv {
                o += w[ch * n_conv + k] * at(ti as isize + k as isize - (n_conv as isize - 1), ch);
            }
            if let Some(d) = dynamic {
                let h = ch / (c / heads);
                for lag in 0..n_conv {
                    o += at(ti as isize - lag as isize, ch) * d[ti * heads * n_conv + h * n_conv + lag];
                }
            }
            y[ti * c + ch] = (x[ti * c + ch] + o) * norm;
        }
    }
    *hist = full[t * c..].to_vec();
    y
}

/// Per cache slot (layer visit): its K/V rows so far and the convolution histories (K, V, attention out, FFN out).
#[derive(Default, Clone)]
pub struct Slot {
    k: Vec<f32>,
    v: Vec<f32>,
    conv: [Vec<f32>; 4],
}

/// One sequence's state across calls: prompt in one call, then one token per call.
#[derive(Default, Clone)]
pub struct State {
    pub n_past: usize,
    slots: Vec<Slot>,
}

pub struct Hp {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub n_phys: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub n_pass: usize,
    pub block: usize,
    pub swa: Vec<bool>,
    pub n_swa: usize,
    pub rel_len: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub eps: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub n_exp: usize,
    pub n_used: usize,
    pub n_ff: usize,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub w_scale: f32,
    pub softcap: f32,
    pub n_conv: usize,
    pub n_vocab: usize,
}

pub struct Model<'a> {
    pub(crate) g: &'a Gguf,
    pub hp: Hp,
    pub dump: bool,
}

impl<'a> Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        anyhow::ensure!(g.arch() == "inkling2_loop", "architecture {} is not inkling2_loop", g.arch());
        let u = |k: &str| g.hp(k).with_context(|| format!("missing {k}")).map(|v| v as usize);
        let f = |k: &str| g.hp_f32(k).with_context(|| format!("missing {k}"));
        let first = |k: &str| -> Result<usize> {
            let v = g.get(&format!("inkling2_loop.{k}")).with_context(|| format!("missing {k}"))?;
            Ok(v.as_arr().and_then(|a| a.first()).unwrap_or(v).as_u64().context("not an integer")? as usize)
        };
        let swa = g
            .get("inkling2_loop.attention.sliding_window_pattern")
            .and_then(|v| v.as_arr())
            .context("missing swa pattern")?
            .iter()
            .map(|v| matches!(v, crate::gguf::Value::Bool(true)))
            .collect();
        let hp = Hp {
            n_embd: u("embedding_length")?,
            n_head: first("attention.head_count")?,
            n_kv: first("attention.head_count_kv")?,
            hd: u("attention.key_length")?,
            n_phys: u("block_count")?,
            loop_start: u("loop.start")?,
            loop_end: u("loop.end")?,
            n_pass: u("loop.count")?,
            block: u("attn_res.block_size")?,
            swa,
            n_swa: u("attention.sliding_window")?,
            rel_len: u("attention.relative_length")?,
            rel_extent: u("attention.relative_extent")?,
            qk_clip: f("attention.qk_clip")?,
            rel_clip: f("attention.relative_clip")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            log_floor: f("attention.log_scale_floor")?,
            log_alpha: f("attention.log_scale_alpha")?,
            n_exp: u("expert_count")?,
            n_used: u("expert_used_count")?,
            n_ff: u("expert_feed_forward_length")?,
            situ_beta: f("activation.situ_beta")?,
            situ_lb: f("activation.situ_linear_beta")?,
            w_scale: g.hp_f32("expert_weights_scale").unwrap_or(1.0),
            softcap: g.hp_f32("final_logit_softcapping").unwrap_or(0.0),
            n_conv: u("shortconv.l_cache")?,
            n_vocab: u("vocab_size_unpadded")?,
        };
        Ok(Model { g, hp, dump: std::env::var_os("INKCPP_DUMP").is_some() })
    }

    pub(crate) fn try_m(&self, name: &str) -> Option<Mat<'a>> {
        self.g.tensor(name).map(|t| Mat::new(t, self.g.data(t)))
    }

    pub(crate) fn m(&self, name: &str) -> Mat<'a> {
        self.try_m(name).unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    pub(crate) fn v(&self, name: &str) -> Vec<f32> {
        self.m(name).to_vec()
    }

    fn dump(&self, name: &str, x: &[f32]) {
        if self.dump {
            let s: f64 = x.iter().map(|&v| v as f64).sum();
            eprintln!("DUMP {name} sum={s:.6} first=[{:.4}, {:.4}, {:.4}]", x[0], x[1], x[2]);
            if let Some(dir) = std::env::var_os("INKCPP_DUMP_DIR") {
                let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{name}.bin")), bytes);
            }
        }
    }

    /// Attention over depth: softmax(norm(state) . query / sqrt(n)) over the earlier blocks and `cur`, one output
    /// per query row; every output is a mix of the *normalized* states.
    fn mix(&self, blocks: &[Vec<f32>], cur: &[f32], query: Mat) -> Vec<Vec<f32>> {
        let n = self.hp.n_embd;
        let t = cur.len() / n;
        let qs = query.to_vec();
        let states: Vec<Vec<f32>> =
            blocks.iter().map(|b| rms_norm(b, n, None, 1e-6)).chain(std::iter::once(rms_norm(cur, n, None, 1e-6))).collect();
        let sc = 1.0 / (n as f32).sqrt();
        let mut out = vec![vec![0f32; t * n]; query.rows];
        for (qi, o) in out.iter_mut().enumerate() {
            let q = &qs[qi * n..(qi + 1) * n];
            for ti in 0..t {
                let r = ti * n..(ti + 1) * n;
                let s: Vec<f32> = states.iter().map(|st| dot(&st[r.clone()], q) * sc).collect();
                let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for (st, w) in states.iter().zip(&e) {
                    let w = w / z;
                    for (ov, sv) in o[r.clone()].iter_mut().zip(&st[r.clone()]) {
                        *ov += w * sv;
                    }
                }
            }
        }
        out
    }

    /// Loop controller: (1 - forget) * cur + gain * message, both gated on [norm(cur); norm(message)].
    fn control(&self, cur: &[f32], msg: &[f32], ip: usize, ctrl: usize) -> Vec<f32> {
        let n = self.hp.n_embd;
        let t = cur.len() / n;
        let (a, b) = (rms_norm(cur, n, None, 1e-6), rms_norm(msg, n, None, 1e-6));
        let mut gi = Vec::with_capacity(2 * n * t);
        for ti in 0..t {
            gi.extend_from_slice(&a[ti * n..(ti + 1) * n]);
            gi.extend_from_slice(&b[ti * n..(ti + 1) * n]);
        }
        let c = CTRL[ctrl];
        let down = self.m(&format!("blk.{ip}.loop_{c}_ctrl_down.weight")).mul(&gi, t);
        let gain = self.m(&format!("blk.{ip}.loop_{c}_ctrl_gain.weight")).mul(&down, t);
        let forget = self.m(&format!("blk.{ip}.loop_{c}_ctrl_forget.weight")).mul(&down, t);
        (0..t * n).map(|i| cur[i] - forget[i].tanh() * cur[i] + gain[i].tanh() * msg[i]).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&self, st: &mut Slot, n_past: usize, il: usize, ip: usize, cur: &[f32], blocks: &mut Vec<Vec<f32>>,
             msgs: Option<&[Vec<f32>]>, tau: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let (n, hd, nh, nkv) = (hp.n_embd, hp.hd, hp.n_head, hp.n_kv);
        let t = cur.len() / n;
        let swa = hp.swa[ip];
        let p = |s: &str| format!("blk.{ip}.{s}.weight");

        let inp_sa = cur.to_vec();
        let mut inputs = [cur.to_vec(), cur.to_vec(), cur.to_vec()];
        if let Some(q) = self.try_m(&p("attn_res_query")) {
            let mixed = self.mix(blocks, cur, q);
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = mixed[if swa { 0 } else { j }].clone();
            }
        }
        if let Some(msgs) = msgs {
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = self.control(inp, &msgs[j], ip, j);
            }
        }
        if swa {
            let w = self.v(&p("attn_norm"));
            if msgs.is_some() {
                for inp in inputs.iter_mut() {
                    *inp = rms_norm(inp, n, Some(&w), hp.eps);
                }
            } else {
                let a = rms_norm(&inputs[0], n, Some(&w), hp.eps);
                inputs = [a.clone(), a.clone(), a];
            }
        } else {
            for (inp, nm) in inputs.iter_mut().zip(["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"]) {
                *inp = rms_norm(inp, n, Some(&self.v(&p(nm))), hp.eps);
            }
        }

        // self-attention
        let kgqa = hd * nkv;
        let mut proj = mul_batch(&[
            (self.m(&p("attn_q")), &inputs[0], t),
            (self.m(&p("attn_gate")), &inputs[0], t),
            (self.m(&p("attn_rel")), &inputs[0], t),
            (self.m(&p("attn_k")), &inputs[1], t),
            (self.m(&p("attn_v")), &inputs[2], t),
        ])
        .into_iter();
        let (mut q, gate, mut r, k_raw, v_raw) =
            (proj.next().unwrap(), proj.next().unwrap(), proj.next().unwrap(), proj.next().unwrap(), proj.next().unwrap());
        let kd = (!swa).then(|| self.m(&p("attn_k_conv_proj")).mul(&inputs[1], t));
        let mut k = convolve(&k_raw, kgqa, &self.v(&p("attn_k_conv")), kd.as_deref(), hp.n_conv, &mut st.conv[0]);
        let vd = (!swa).then(|| self.m(&p("attn_v_conv_proj")).mul(&inputs[2], t));
        let v = convolve(&v_raw, kgqa, &self.v(&p("attn_v_conv")), vd.as_deref(), hp.n_conv, &mut st.conv[1]);
        clip(&mut q, hd, Some(&self.v(&p("attn_q_clip"))), hp.qk_clip);
        clip(&mut k, hd, None, hp.qk_clip);
        let v = rms_norm(&v, hd, None, hp.eps);
        clip(&mut r, hp.rel_len, Some(&self.v(&p("attn_rel_clip"))), hp.rel_clip);
        if !swa {
            for ti in 0..t {
                q[ti * nh * hd..(ti + 1) * nh * hd].iter_mut().for_each(|x| *x *= tau[ti]);
                r[ti * nh * hp.rel_len..(ti + 1) * nh * hp.rel_len].iter_mut().for_each(|x| *x *= tau[ti]);
            }
        }
        self.dump(&format!("Qcur-{il}"), &q);
        self.dump(&format!("Kcur-{il}"), &k);
        self.dump(&format!("Vcur-{il}"), &v);
        self.dump(&format!("Rcur-{il}"), &r);
        st.k.extend_from_slice(&k);
        st.v.extend_from_slice(&v);
        let (k, v) = (&st.k, &st.v);
        let sinks = self.m(&format!("blk.{ip}.attn_sink_proj.weight")).mul(&inputs[0], t);
        let bias = self.v(&p("attn_rel_bias")); // [extent][rel_len]
        let extent = bias.len() / hp.rel_len;
        let window = if swa { hp.n_swa } else { usize::MAX };
        let scale = 1.0 / (hd as f32).sqrt();
        let rl = hp.rel_len;
        let mut att = vec![0f32; t * nh * hd];
        att.par_chunks_mut(nh * hd).enumerate().for_each(|(ti, out)| {
            let pi = n_past + ti; // absolute position of this query
            let lo = if window == usize::MAX { 0 } else { (pi + 1).saturating_sub(window) };
            for h in 0..nh {
                let g = h / (nh / nkv);
                let qh = &q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                let rh = &r[(ti * nh + h) * rl..(ti * nh + h + 1) * rl];
                let sink = sinks[ti * nh + h];
                let s: Vec<f32> = (lo..=pi)
                    .map(|j| {
                        let d = pi - j;
                        let b = if d < extent { dot(&bias[d * rl..(d + 1) * rl], rh) } else { 0.0 };
                        dot(qh, &k[(j * nkv + g) * hd..(j * nkv + g + 1) * hd]) * scale + b - sink
                    })
                    .collect();
                let m = s.iter().cloned().fold(0.0f32, f32::max); // the zero sink logit takes part
                let z = (-m).exp() + s.iter().map(|x| (x - m).exp()).sum::<f32>();
                let o = &mut out[h * hd..(h + 1) * hd];
                for (j, sj) in (lo..=pi).zip(&s) {
                    let w = (sj - m).exp() / z;
                    let vj = &v[(j * nkv + g) * hd..(j * nkv + g + 1) * hd];
                    for (ov, vv) in o.iter_mut().zip(vj) {
                        *ov += w * vv;
                    }
                }
            }
        });
        self.dump(&format!("kqv_out-{il}"), &att);
        att.iter_mut().zip(&gate).for_each(|(a, g)| *a *= sigmoid(*g));
        let o = self.m(&p("attn_output")).mul(&att, t);
        let attn_out = convolve(&o, n, &self.v(&p("attn_post_conv")), None, hp.n_conv, &mut st.conv[2]);
        self.dump(&format!("attn_out-{il}"), &attn_out);

        // block residuals: the first layer of each block starts a new stream, the old one joins the mixed blocks
        let cur = if ip % hp.block == 0 {
            blocks.push(inp_sa);
            attn_out
        } else {
            add(&inp_sa, &attn_out)
        };
        self.dump(&format!("ffn_inp-{il}"), &cur);

        let mut x = self.mix(blocks, &cur, self.m(&p("ffn_res_query"))).remove(0);
        if let Some(msgs) = msgs {
            x = self.control(&x, &msgs[3], ip, 3);
        }
        let x = rms_norm(&x, n, Some(&self.v(&p("ffn_norm"))), hp.eps);
        let moe = self.moe(il, ip, &x);
        let ffn_out = convolve(&moe, n, &self.v(&p("ffn_post_conv")), None, hp.n_conv, &mut st.conv[3]);
        self.dump(&format!("ffn_out-{il}"), &ffn_out);
        let out = add(&cur, &ffn_out);
        self.dump(&format!("l_out-{il}"), &out);
        out
    }

    fn moe(&self, il: usize, ip: usize, x: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let (n, ne, ff) = (hp.n_embd, hp.n_exp, hp.n_ff);
        let t = x.len() / n;
        let logits = self.m(&format!("blk.{ip}.ffn_gate_inp.weight")).mul(x, t);
        self.dump(&format!("ffn_moe_logits-{il}"), &logits);
        let bias = self.try_m(&format!("blk.{ip}.exp_probs_b.bias")).map(|m| m.to_vec());
        // per expert: the tokens routed to it and their weights
        let mut routed: Vec<Vec<(usize, f32)>> = vec![vec![]; ne];
        for ti in 0..t {
            let probs: Vec<f32> = logits[ti * ne..(ti + 1) * ne].iter().map(|&l| sigmoid(l)).collect();
            let sel: Vec<f32> = probs.iter().enumerate().map(|(e, p)| p + bias.as_ref().map_or(0.0, |b| b[e])).collect();
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap());
            let top = &idx[..hp.n_used];
            let sum: f32 = top.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
            for &e in top {
                routed[e].push((ti, probs[e] / sum * hp.w_scale));
            }
        }
        self.experts_routed(ip, x, &routed)
    }

    /// The experts of layer `ip` for routes chosen elsewhere (the GPU router): ids/wts are [t][k].
    /// `weights`: the layer's (gate_up, down) expert matrices from somewhere else than the map (pinned copies).
    pub(crate) fn experts(&self, ip: usize, x: &[f32], ids: &[i32], wts: &[f32], k: usize, weights: Option<(Mat, Mat)>) -> Vec<f32> {
        let mut routed: Vec<Vec<(usize, f32)>> = vec![vec![]; self.hp.n_exp];
        for (i, (&e, &w)) in ids.iter().zip(wts).enumerate() {
            routed[e as usize].push((i / k, w));
        }
        self.experts_routed_with(ip, x, &routed, weights)
    }

    fn experts_routed(&self, ip: usize, x: &[f32], routed: &[Vec<(usize, f32)>]) -> Vec<f32> {
        self.experts_routed_with(ip, x, routed, None)
    }

    fn experts_routed_with(&self, ip: usize, x: &[f32], routed: &[Vec<(usize, f32)>], weights: Option<(Mat, Mat)>) -> Vec<f32> {
        let hp = &self.hp;
        let (n, ne, ff) = (hp.n_embd, hp.n_exp, hp.n_ff);
        let t = x.len() / n;
        let (gu, dn) = weights.unwrap_or_else(|| {
            (self.m(&format!("blk.{ip}.ffn_gate_up_exps.weight")), self.m(&format!("blk.{ip}.ffn_down_exps.weight")))
        });
        let gu_s = self.try_m(&format!("blk.{ip}.ffn_gate_up_exps.scale")).map(|m| m.to_vec());
        let dn_s = self.try_m(&format!("blk.{ip}.ffn_down_exps.scale")).map(|m| m.to_vec());
        let mut out = vec![0f32; t * n];
        let active: Vec<(usize, &Vec<(usize, f32)>)> = routed.iter().enumerate().filter(|(_, v)| !v.is_empty()).collect();
        let xs: Vec<Vec<f32>> =
            active.iter().map(|(_, toks)| toks.iter().flat_map(|&(ti, _)| x[ti * n..(ti + 1) * n].iter().copied()).collect()).collect();
        let hs = mul_batch(&active.iter().zip(&xs).map(|((e, toks), xs)| (gu.part(*e, ne), &xs[..], toks.len())).collect::<Vec<_>>());
        let mut acts = Vec::with_capacity(active.len());
        for ((e, toks), h) in active.iter().zip(&hs) {
            let (e, m) = (*e, toks.len());
            let sg = gu_s.as_ref().map_or(1.0, |s| s[e]);
            let mut act = vec![0f32; m * ff];
            for i in 0..m {
                for j in 0..ff {
                    let g = h[i * 2 * ff + j] * sg;
                    let u = h[i * 2 * ff + ff + j] * sg;
                    let a = hp.situ_beta * (g / hp.situ_beta).tanh() * sigmoid(g);
                    let u = if hp.situ_lb > 0.0 { hp.situ_lb * (u / hp.situ_lb).tanh() } else { u };
                    act[i * ff + j] = a * u;
                }
            }
            acts.push(act);
        }
        let ys = mul_batch(&active.iter().zip(&acts).map(|((e, toks), a)| (dn.part(*e, ne), &a[..], toks.len())).collect::<Vec<_>>());
        for ((e, toks), y) in active.iter().zip(&ys) {
            let sd = dn_s.as_ref().map_or(1.0, |s| s[*e]);
            for (i, &(ti, w)) in toks.iter().enumerate() {
                for c in 0..n {
                    out[ti * n + c] += w * sd * y[i * n + c];
                }
            }
        }
        out
    }

    /// Logits (unpadded vocabulary) for the last token of `toks`.
    /// Logits for the last token of a fresh sequence.
    pub fn forward(&self, toks: &[u32]) -> Vec<f32> {
        self.eval(&mut State::default(), toks)
    }

    /// Run `toks` after what `st` has seen; logits (unpadded vocabulary) for the last one.
    pub fn eval(&self, st: &mut State, toks: &[u32]) -> Vec<f32> {
        let hp = &self.hp;
        let n = hp.n_embd;
        let t = toks.len();
        let emb = self.m("token_embd.weight");
        let mut x = vec![0f32; t * n];
        for (i, &id) in toks.iter().enumerate() {
            emb.row(id as usize, &mut x[i * n..(i + 1) * n]);
        }
        let mut cur = rms_norm(&x, n, Some(&self.v("token_embd_norm.weight")), hp.eps);
        // log-scaled positions for the full-attention layers
        let np = st.n_past;
        let tau: Vec<f32> =
            (np..np + t).map(|p| 1.0 + hp.log_alpha * (((p + 1) as f32) / hp.log_floor).max(1.0).ln()).collect();
        let n_slots = hp.n_phys + (hp.n_pass - 1) * (hp.loop_end - hp.loop_start);
        st.slots.resize(n_slots, Slot::default());

        let mut blocks: Vec<Vec<f32>> = vec![];
        for il in 0..hp.loop_start {
            cur = self.layer(&mut st.slots[il], np, il, il, &cur, &mut blocks, None, &tau);
        }
        // every pass starts from the prelude output; passes after the first get messages from the previous one
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        let core = hp.loop_end - hp.loop_start;
        for pass in 0..hp.n_pass {
            let mut bank: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;
            if pass > 0 {
                bank = Some((blocks[prelude_blocks.len() + 1..].to_vec(), cur));
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for ip in hp.loop_start..hp.loop_end {
                let il = if pass == 0 { ip } else { hp.n_phys + (pass - 1) * core + (ip - hp.loop_start) };
                let msgs = bank.as_ref().map(|(b, o)| self.mix(b, o, self.m(&format!("blk.{ip}.loop_msg_query.weight"))));
                cur = self.layer(&mut st.slots[il], np, il, ip, &cur, &mut blocks, msgs.as_deref(), &tau);
            }
        }
        for ip in hp.loop_end..hp.n_phys {
            cur = self.layer(&mut st.slots[ip], np, ip, ip, &cur, &mut blocks, None, &tau);
        }

        let mixed = self.mix(&blocks, &cur, self.m("output_res_query.weight")).remove(0);
        let normed = rms_norm(&mixed, n, Some(&self.v("output_norm.weight")), hp.eps);
        let last = &normed[(t - 1) * n..];
        self.dump("result_norm", last);
        st.n_past += t;
        let mut logits = self.m("output.weight").head(hp.n_vocab).mul(last, 1);
        if hp.softcap > 0.0 {
            logits.iter_mut().for_each(|l| *l = hp.softcap * (*l / hp.softcap).tanh());
        }
        self.dump("result_output", &logits);
        logits
    }
}
