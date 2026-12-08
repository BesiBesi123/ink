//! Q2: CPU reference forward for Qwen4-35B-A3B (`qwen4exp`). Plain f32, one token at a time with carried state, so
//! it is easy to check and is the yardstick the fast engine (Q3/Q4) must reproduce. Written from the model's maths
//! (llama.cpp src/models/qwen4exp.cpp is the answer key, not a runtime dependency):
//!
//! * hyper-connections: the residual is `hc` parallel streams; each block reads a gated mean of the normed streams
//!   and writes its output back into every stream with its own `2·sigmoid(inject)` weight;
//! * layer 1 adds the PLE n-gram hash embedding (16 gathered rows -> gated value + dilated causal conv);
//! * 30 Gated DeltaNet layers (conv4 -> L2-normed q/k -> delta rule, sigmoid-gated RMSNorm output);
//! * 10 Qwen Sparse Attention layers: gated GQA with partial M-RoPE; while the context fits the indexer budget
//!   (top_k = 2048 tokens) the selection keeps every visible token, i.e. it is dense causal attention;
//! * MoE: softmax router, top 8 of 256 renormalised, plus a sigmoid-gated shared expert.

use crate::gguf::{Gguf, Value};
use crate::model::{dot, Mat};
use anyhow::{bail, Context, Result};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// RMS-normalise each `n`-wide group of `x` in place and multiply by `w` (one gamma per element of `x`, or per group
/// element when `w.len() == n`).
fn rms_groups(x: &mut [f32], n: usize, w: &[f32], eps: f32) {
    for (gi, g) in x.chunks_exact_mut(n).enumerate() {
        let ms = g.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let s = 1.0 / (ms + eps).sqrt();
        let wg = if w.len() == n {
            w
        } else {
            &w[gi * n..(gi + 1) * n]
        };
        for (v, w) in g.iter_mut().zip(wg) {
            *v *= s * w;
        }
    }
}

/// INKCPP_EMULATE=1: round activations the way the answer key does before a quantized matmul -- 8-bit blocks of 32
/// (CUDA q8_1, CPU Q8_0) for the dense weights on the GPU, 256-wide Q8_K for the k-quant/IQ4 experts on the CPU --
/// to tell precision noise from real bugs.
/// INKCPP_EMULATE=cpu: as llama.cpp's CPU backend everywhere (Q8_K for k-quants/IQ4_XS, Q8_0, bf16/f16 activations).
fn emulate() -> u8 {
    static E: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *E.get_or_init(|| match std::env::var("INKCPP_EMULATE").as_deref() {
        Ok("cpu") => 2,
        Ok("hyb") => 3,
        Ok(_) => 1,
        Err(_) => 0,
    })
}
/// Activations rounded the way ggml's Q8_K quantization does (for checks).
pub fn round_q8k(x: &[f32]) -> Vec<f32> {
    round_q8(x, 256, false)
}
fn round_q8(x: &[f32], blk: usize, f16_scale: bool) -> Vec<f32> {
    let mut y = x.to_vec();
    for b in y.chunks_mut(blk) {
        if blk == 256 {
            // quantize_row_q8_K_ref: the signed max sets iscale = -127/max
            let (mut amax, mut max) = (0f32, 0f32);
            for &v in b.iter() {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            if amax == 0.0 {
                b.iter_mut().for_each(|v| *v = 0.0);
                continue;
            }
            let iscale = -127.0 / max;
            let d = 1.0 / iscale;
            b.iter_mut()
                .for_each(|v| *v = ((iscale * *v).round().min(127.0)) * d);
        } else {
            let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let mut d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            if f16_scale {
                d = half::f16::from_f32(d).to_f32();
            }
            b.iter_mut().for_each(|v| *v = (*v * id).round() * d);
        }
    }
    y
}
/// plain f32 m . x (no Q8 shortcut for Q8_0 weights)
fn slow_mul(m: &Mat, x: &[f32]) -> Vec<f32> {
    (0..m.rows)
        .map(|r| {
            let mut row = vec![0f32; m.cols];
            m.row(r, &mut row);
            dot(&row, x)
        })
        .collect()
}

/// y = m . x with the answer key's activation rounding when emulating (`expert`: a CPU expert matrix).
fn mm(m: &Mat, x: &[f32], expert: bool) -> Vec<f32> {
    use crate::gguf::GType::*;
    let e = emulate();
    if e == 0 {
        return m.mul(x, 1);
    }
    if e == 3 {
        // the hybrid engine: experts see Q8_K activations (CPU engine), everything else plain f32 (GPU)
        return if expert { m.mul(&round_q8(x, 256, false), 1) } else { slow_mul(m, x) };
    }
    let xr = if e == 2 {
        match m.ty {
            F32 => x.to_vec(),
            F16 => x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect(),
            BF16 => x
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_f32())
                .collect(),
            Q4_K | Q5_K | Q6_K | IQ4_XS => round_q8(x, 256, false),
            _ => round_q8(x, 32, true),
        }
    } else {
        match (m.ty, expert) {
            (F32 | F16 | BF16, _) => x.to_vec(),
            (Q4_K | Q5_K | Q6_K | IQ4_XS, true) => round_q8(x, 256, false),
            _ => round_q8(x, 32, true),
        }
    };
    m.mul(&xr, 1)
}

/// INKCPP_DUMP=<file>: write named intermediates (llama.cpp eval-callback names) as `name tok v0 v1 v2 .. vn-3 vn-2 vn-1`
/// per row of `row` values, for tools/q4layers.py to compare.
static DUMP: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
    std::sync::OnceLock::new();
fn dumping() -> bool {
    DUMP.get_or_init(|| {
        std::env::var_os("INKCPP_DUMP")
            .map(|p| std::sync::Mutex::new(std::fs::File::create(p).unwrap()))
    })
    .is_some()
}
fn dump(name: &str, tok: usize, x: &[f32], row: usize) {
    use std::io::Write;
    if !dumping() {
        return;
    }
    if let Some(f) = DUMP.get().unwrap() {
        let mut f = f.lock().unwrap();
        for r in x.chunks(row) {
            let n = r.len();
            writeln!(
                f,
                "{name} {tok} {} {} {} {} {} {}",
                r[0],
                r[1],
                r[2],
                r[n - 3],
                r[n - 2],
                r[n - 1]
            )
            .unwrap();
        }
    }
}

fn f32s(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    Ok(mat(g, name)?.to_vec())
}
fn mat<'a>(g: &'a Gguf, name: &str) -> Result<Mat<'a>> {
    let t = g
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    Ok(Mat::new(t, g.data(t)))
}

#[derive(Debug, Clone)]
pub struct Hp {
    pub n_embd: usize,
    pub hc: usize,
    pub n_layer: usize,
    pub eps: f32,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub d_state: usize,
    pub n_kh: usize,
    pub n_vh: usize,
    pub d_conv: usize,
    pub n_exp: usize,
    pub n_used: usize,
    pub idx_top_k: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub kpool: usize,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_kern: usize,
    pub ple_dim: usize,
    pub ple_eos: u32,
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub n_vocab: usize,
}

/// One hyper-connection mixer: grouped norm gammas, the low-rank gate (down -> silu -> up) and the inject rows.
struct Hc<'a> {
    norm: Vec<f32>,
    down: Mat<'a>, // [hc*n_embd] -> lr (+ hc inject rows when merged)
    up: Mat<'a>,   // lr -> hc*n_embd
    lr: usize,
}

enum Mixer<'a> {
    Gdn {
        qkvz: Mat<'a>,
        ba: Mat<'a>,
        conv: Vec<f32>, // [channels][d_conv]
        dt: Vec<f32>,
        a: Vec<f32>,
        norm: Vec<f32>,
        out: Mat<'a>,
    },
    Attn {
        q: Mat<'a>,
        k: Mat<'a>,
        v: Mat<'a>,
        o: Mat<'a>,
        qn: Vec<f32>,
        kn: Vec<f32>,
        // QSA indexer: 4 x 128 query heads, one 128-wide key
        iq: Mat<'a>,
        ik: Mat<'a>,
        iqn: Vec<f32>,
        ikn: Vec<f32>,
    },
}

struct Ple<'a> {
    key: Mat<'a>,
    value: Mat<'a>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>, // [hc*n_embd][kern]
}

struct Moe<'a> {
    router: Mat<'a>,
    gate: Mat<'a>,
    up: Mat<'a>,
    down: Mat<'a>,
    sh_gate_inp: Vec<f32>,
    sh_gate: Mat<'a>,
    sh_up: Mat<'a>,
    sh_down: Mat<'a>,
}

struct Layer<'a> {
    hc_attn: Hc<'a>,
    hc_ffn: Hc<'a>,
    mixer: Mixer<'a>,
    ple: Option<Ple<'a>>,
    moe: Moe<'a>,
}

pub struct Qwen4<'a> {
    pub hp: Hp,
    pub(crate) tok_embd: Mat<'a>,
    output: Mat<'a>,
    head: Hc<'a>,
    pub(crate) ple_table: Option<Mat<'a>>,
    layers: Vec<Layer<'a>>,
    mtp: Option<Mtp<'a>>,
}

/// The MTP block (one QSA layer after the trunk): drafts token p+2 from the trunk residual at p and token p+1.
struct Mtp<'a> {
    layer: Layer<'a>,
    eh_proj: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    head: Hc<'a>,
}

/// Per-sequence state: the tokens so far, and per layer the recurrent rows or the KV cache.
#[derive(Clone)]
pub struct State {
    pub toks: Vec<u32>,
    conv: Vec<Vec<f32>>, // GDN: [d_conv-1][channels], oldest first
    ssm: Vec<Vec<f32>>,  // GDN: [n_vh][d_state (j)][d_state (i)] = S[i][j]
    k: Vec<Vec<f32>>,    // attention: [pos][n_head_kv*hd]
    v: Vec<Vec<f32>>,
    idx_raw: Vec<Vec<f32>>,  // QSA: [pos][idx_dim] raw indexer keys
    idx_pool: Vec<Vec<f32>>, // QSA: [block][idx_dim] pooled keys (mean of kpool raw keys, normed, roped)
    kpos: Vec<Vec<usize>>, // attention: the position of each cache entry (the MTP cache starts at 1)
    /// the trunk's hc-wide residual after the last layer, for the token just fed (the MTP input)
    pub h: Vec<f32>,
    ple_hist: Vec<f32>, // [(kern-1)*ngram][hc*n_embd], oldest first
}

/// INKCPP_LOOP="a-b:K": loop layers a..=b K times (damped). None when unset.
pub fn loop_cfg() -> Option<(usize, usize, usize)> {
    let v = std::env::var("INKCPP_LOOP").ok()?;
    let (r, k) = v.split_once(':')?;
    let (a, b) = r.split_once('-')?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?, k.trim().parse().ok()?))
}

pub struct LayerSnap {
    conv: Vec<f32>,
    ssm: Vec<f32>,
    lens: [usize; 5],
    ple_hist: Vec<f32>,
}

impl State {
    fn snap_layer(&self, il: usize) -> LayerSnap {
        LayerSnap {
            conv: self.conv[il].clone(),
            ssm: self.ssm[il].clone(),
            lens: [self.k[il].len(), self.v[il].len(), self.idx_raw[il].len(), self.idx_pool[il].len(), self.kpos[il].len()],
            ple_hist: self.ple_hist.clone(),
        }
    }
    fn restore_layer(&mut self, il: usize, s: LayerSnap) {
        self.conv[il] = s.conv;
        self.ssm[il] = s.ssm;
        self.k[il].truncate(s.lens[0]);
        self.v[il].truncate(s.lens[1]);
        self.idx_raw[il].truncate(s.lens[2]);
        self.idx_pool[il].truncate(s.lens[3]);
        self.kpos[il].truncate(s.lens[4]);
        self.ple_hist = s.ple_hist;
    }
}

impl<'a> Qwen4<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        if g.arch() != "qwen4exp" {
            bail!("architecture {} is not qwen4exp", g.arch());
        }
        let u = |k: &str| {
            g.hp(k)
                .with_context(|| format!("missing {k}"))
                .map(|v| v as usize)
        };
        let arr = |k: &str| -> Result<Vec<u64>> {
            g.get(&format!("qwen4exp.{k}"))
                .and_then(Value::as_arr)
                .with_context(|| format!("missing {k}"))?
                .iter()
                .map(|v| v.as_u64().context("not an integer"))
                .collect()
        };
        let n_all = u("block_count")?;
        let n_layer = n_all - u("nextn_predict_layers").unwrap_or(0);
        let ple_layers = arr("ple.layers")?;
        let hp = Hp {
            n_embd: u("embedding_length")?,
            hc: u("hyper_connection.count")?,
            n_layer,
            eps: g
                .hp_f32("attention.layer_norm_rms_epsilon")
                .context("eps")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            hd: u("attention.key_length")?,
            rope_dims: u("rope.dimension_count")?,
            rope_base: g.hp_f32("rope.freq_base").context("rope base")?,
            d_state: u("ssm.state_size")?,
            n_kh: u("ssm.group_count")?,
            n_vh: u("ssm.time_step_rank")?,
            d_conv: u("ssm.conv_kernel")?,
            n_exp: u("expert_count")?,
            n_used: u("expert_used_count")?,
            // INKCPP_QSA_TOPK lowers the budget so short prompts exercise the sparse path (pair it with the answer
            // key's --override-kv qwen4exp.attention.indexer.top_k=int:N)
            idx_top_k: match std::env::var("INKCPP_QSA_TOPK") {
                Ok(v) => v.parse()?,
                Err(_) => u("attention.indexer.top_k")?,
            },
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            kpool: arr("attention.compress_ratios")?
                .into_iter()
                .find(|&r| r > 0)
                .context("no QSA compress ratio")? as usize,
            ple_ngram: u("ple.ngram_size")?,
            ple_per_gram: u("ple.heads_per_ngram")?,
            ple_kern: u("ple.conv_kernel")?,
            ple_dim: u("embedding_length_per_layer_input")?,
            ple_eos: u("ple.eos_token_id")? as u32,
            ple_mult: arr("ple.layer_multipliers")?,
            ple_off: arr("ple.head_offsets")?,
            ple_vocab: arr("ple.head_vocab_sizes")?,
            n_vocab: g.tensor("token_embd.weight").context("token_embd")?.shape[1] as usize,
        };
        let recurrent: Vec<bool> = match g
            .get("qwen4exp.attention.recurrent_layers")
            .and_then(Value::as_arr)
        {
            Some(a) => a
                .iter()
                .map(|v| matches!(v, Value::Bool(true)) || v.as_u64() == Some(1))
                .collect(),
            None => (0..n_all)
                .map(|i| i < n_layer && (i + 1) % 4 != 0)
                .collect(),
        };
        let hc = |p: &str| -> Result<Hc<'a>> {
            let down = mat(g, &format!("{p}_down_inject.weight"))
                .or_else(|_| mat(g, &format!("{p}_down.weight")))?;
            let up = mat(g, &format!("{p}_up.weight"))?;
            Ok(Hc {
                norm: f32s(g, &format!("{p}_norm.weight"))?,
                lr: up.cols,
                down,
                up,
            })
        };
        let block = |il: usize| -> Result<Layer<'a>> {
            let b = |s: &str| format!("blk.{il}.{s}");
            let mixer = if recurrent[il] {
                Mixer::Gdn {
                    qkvz: mat(g, &b("attn_qkv_gate.weight"))?,
                    ba: mat(g, &b("ssm_beta_alpha.weight"))?,
                    conv: f32s(g, &b("ssm_conv1d.weight"))?,
                    dt: f32s(g, &b("ssm_dt.bias"))?,
                    a: f32s(g, &b("ssm_a"))?,
                    norm: f32s(g, &b("ssm_norm.weight"))?,
                    out: mat(g, &b("ssm_out.weight"))?,
                }
            } else {
                Mixer::Attn {
                    q: mat(g, &b("attn_q.weight"))?,
                    k: mat(g, &b("attn_k.weight"))?,
                    v: mat(g, &b("attn_v.weight"))?,
                    o: mat(g, &b("attn_output.weight"))?,
                    qn: f32s(g, &b("attn_q_norm.weight"))?,
                    kn: f32s(g, &b("attn_k_norm.weight"))?,
                    iq: mat(g, &b("indexer.q_proj.weight"))?,
                    ik: mat(g, &b("indexer.k_proj.weight"))?,
                    iqn: f32s(g, &b("indexer.q_norm.weight"))?,
                    ikn: f32s(g, &b("indexer.k_norm.weight"))?,
                }
            };
            let ple = if ple_layers.contains(&(il as u64)) {
                Some(Ple {
                    key: mat(g, &b("ple_key.weight"))?,
                    value: mat(g, &b("ple_value.weight"))?,
                    norm_key: f32s(g, &b("ple_norm_key.weight"))?,
                    norm_query: f32s(g, &b("ple_norm_query.weight"))?,
                    norm_conv: f32s(g, &b("ple_norm_conv.weight"))?,
                    conv: f32s(g, &b("ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            let moe = Moe {
                router: mat(g, &b("ffn_gate_inp.weight"))?,
                gate: mat(g, &b("ffn_gate_exps.weight"))?,
                up: mat(g, &b("ffn_up_exps.weight"))?,
                down: mat(g, &b("ffn_down_exps.weight"))?,
                sh_gate_inp: f32s(g, &b("ffn_gate_inp_shexp.weight"))?,
                sh_gate: mat(g, &b("ffn_gate_shexp.weight"))?,
                sh_up: mat(g, &b("ffn_up_shexp.weight"))?,
                sh_down: mat(g, &b("ffn_down_shexp.weight"))?,
            };
            Ok(Layer {
                hc_attn: hc(&b("hc_attn"))?,
                hc_ffn: hc(&b("hc_ffn"))?,
                mixer,
                ple,
                moe,
            })
        };
        let layers = (0..n_layer).map(block).collect::<Result<Vec<_>>>()?;
        let mtp = if n_all > n_layer
            && g.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight"))
                .is_some()
        {
            let b = |s: &str| format!("blk.{n_layer}.nextn.{s}");
            Some(Mtp {
                layer: block(n_layer)?,
                eh_proj: mat(g, &b("eh_proj.weight"))?,
                enorm: f32s(g, &b("enorm.weight"))?,
                hnorm: f32s(g, &b("hnorm.weight"))?,
                head: hc(&b("hc_head"))?,
            })
        } else {
            None
        };
        Ok(Self {
            tok_embd: mat(g, "token_embd.weight")?,
            output: mat(g, "output.weight").or_else(|_| mat(g, "token_embd.weight"))?,
            head: hc("output_hc")?,
            ple_table: mat(g, "per_layer_token_embd.weight").ok(),
            layers,
            mtp,
            hp,
        })
    }

    pub fn new_state(&self) -> State {
        let h = &self.hp;
        let ch = h.d_state * h.n_kh * 2 + h.d_state * h.n_vh;
        let n = self.layers.len() + 1; // + the MTP block
        State {
            toks: Vec::new(),
            conv: (0..n).map(|_| vec![0.0; (h.d_conv - 1) * ch]).collect(),
            ssm: (0..n)
                .map(|_| vec![0.0; h.n_vh * h.d_state * h.d_state])
                .collect(),
            k: vec![Vec::new(); n],
            v: vec![Vec::new(); n],
            idx_raw: vec![Vec::new(); n],
            idx_pool: vec![Vec::new(); n],
            kpos: vec![Vec::new(); n],
            h: Vec::new(),
            ple_hist: vec![0.0; (h.ple_kern - 1) * h.ple_ngram * h.hc * h.n_embd],
        }
    }

    /// Hyper-connection mix of the `hc` streams `x` -> (block input [n_embd], inject weights [hc] if any).
    fn hc_mix(&self, m: &Hc, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (n, hc) = (self.hp.n_embd, self.hp.hc);
        let mut xn = x.to_vec();
        rms_groups(&mut xn, n, &m.norm, self.hp.eps);
        let li = mm(&m.down, &xn, false);
        let inv = 1.0 / hc as f32;
        let lo: Vec<f32> = li[..m.lr].iter().map(|&v| silu(v * inv)).collect();
        let inject: Vec<f32> = li[m.lr..].iter().map(|&v| v * inv).collect();
        let gate = mm(&m.up, &lo, false);
        let mut mixed = vec![0f32; n];
        for s in 0..hc {
            for i in 0..n {
                mixed[i] += xn[s * n + i] * sigmoid(gate[s * n + i]);
            }
        }
        mixed.iter_mut().for_each(|v| *v *= inv);
        (mixed, inject)
    }

    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32]) {
        let n = self.hp.n_embd;
        for (s, r) in res.chunks_exact_mut(n).enumerate() {
            let w = 2.0 * sigmoid(inject[s]);
            for (r, o) in r.iter_mut().zip(out) {
                *r += o * w;
            }
        }
    }

    /// PLE table rows for the token at the end of `toks` (EOS or a missing predecessor resets the window).
    pub(crate) fn ple_rows(&self, toks: &[u32]) -> Vec<usize> {
        let h = &self.hp;
        let t = toks.len() - 1;
        let mut ctx = vec![toks[t] as u64; h.ple_ngram];
        let mut cut = false;
        for s in 1..h.ple_ngram {
            let p = if cut || t < s {
                None
            } else {
                Some(toks[t - s])
            };
            cut = cut || p.is_none() || p == Some(h.ple_eos);
            ctx[s] = if cut {
                h.ple_eos as u64
            } else {
                p.unwrap() as u64
            };
        }
        let mut rows = vec![0usize; (h.ple_ngram - 1) * h.ple_per_gram];
        for n in 2..=h.ple_ngram {
            let mut mixed = ctx[0].wrapping_mul(h.ple_mult[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(h.ple_mult[j]);
            }
            for gh in 0..h.ple_per_gram {
                let hi = (n - 2) * h.ple_per_gram + gh;
                rows[hi] = (mixed % h.ple_vocab[hi] + h.ple_off[hi]) as usize;
            }
        }
        rows
    }

    fn ple(&self, p: &Ple, st: &mut State, res: &mut [f32]) {
        let h = &self.hp;
        let (n, hc, w) = (h.n_embd, h.hc, h.hc * h.n_embd);
        let table = self.ple_table.as_ref().expect("PLE table");
        let mut emb = vec![0f32; table.cols * (h.ple_ngram - 1) * h.ple_per_gram];
        for (r, o) in self
            .ple_rows(&st.toks)
            .into_iter()
            .zip(emb.chunks_exact_mut(table.cols))
        {
            table.row(r, o);
        }
        let mut key = mm(&p.key, &emb, false);
        let value = mm(&p.value, &emb, false);
        rms_groups(&mut key, n, &p.norm_key, h.eps);
        let mut query = res.to_vec();
        rms_groups(&mut query, n, &p.norm_query, h.eps);
        let mut gated = vec![0f32; w];
        for s in 0..hc {
            let sc = dot(&key[s * n..(s + 1) * n], &query[s * n..(s + 1) * n]) / (n as f32).sqrt();
            let mag = sc.abs().max(1e-6).sqrt();
            let gt = sigmoid(sc.signum() * if sc == 0.0 { 0.0 } else { mag });
            for i in 0..n {
                gated[s * n + i] = value[i] * gt;
            }
        }
        let mut normed = gated.clone();
        rms_groups(&mut normed, n, &p.norm_conv, h.eps);
        // depthwise causal conv, dilation = ngram: out[c] = sum_k w[c][k] * x[c][t - (K-1-k)*dil]
        let (kern, dil) = (h.ple_kern, h.ple_ngram);
        let hist = (kern - 1) * dil;
        for c in 0..w {
            let mut acc = 0f32;
            for k in 0..kern {
                let back = (kern - 1 - k) * dil;
                let x = if back == 0 {
                    normed[c]
                } else {
                    st.ple_hist[(hist - back) * w + c]
                };
                acc += p.conv[c * kern + k] * x;
            }
            res[c] += gated[c] + silu(acc);
        }
        st.ple_hist.drain(..w);
        st.ple_hist.extend_from_slice(&normed);
    }

    fn gdn(&self, il: usize, st: &mut State, x: &[f32]) -> Vec<f32> {
        let Mixer::Gdn {
            qkvz,
            ba,
            conv,
            dt,
            a,
            norm,
            out,
        } = &self.layers[il].mixer
        else {
            unreachable!()
        };
        let h = &self.hp;
        let ds = h.d_state;
        let kd = ds * h.n_kh;
        let ch = 2 * kd + ds * h.n_vh;
        let p = mm(qkvz, x, false);
        let (qkv, z) = p.split_at(ch);
        let bav = mm(ba, x, false);
        let beta: Vec<f32> = bav[..h.n_vh].iter().map(|&v| sigmoid(v)).collect();
        let gl: Vec<f32> = (0..h.n_vh)
            .map(|i| softplus(bav[h.n_vh + i] + dt[i]) * a[i])
            .collect();
        let decay: Vec<f32> = gl.iter().map(|g| g.exp()).collect();
        let tk = st.toks.len() - 1;
        if dumping() {
            dump(&format!("gate-{il}"), tk, &gl, gl.len());
        }
        if dumping() {
            dump(&format!("beta_sigmoid-{il}"), tk, &beta, beta.len());
        }
        if dumping() {
            dump(&format!("linear_attn_qkv_mixed-{il}"), tk, qkv, qkv.len());
        }
        if dumping() {
            dump(&format!("z-{il}"), tk, z, z.len());
        }
        // conv over [history (d_conv-1), this token], then silu
        let kc = h.d_conv;
        let hs = &mut st.conv[il];
        let mut c = vec![0f32; ch];
        for j in 0..ch {
            let mut acc = conv[j * kc + kc - 1] * qkv[j];
            for k in 0..kc - 1 {
                acc += conv[j * kc + k] * hs[k * ch + j];
            }
            c[j] = silu(acc);
        }
        hs.drain(..ch);
        hs.extend_from_slice(qkv);
        if dumping() {
            dump(&format!("conv_output_silu-{il}"), tk, &c, c.len());
        }
        // L2-normalise q and k per head: x / sqrt(sum x^2 + eps)
        for head in c[..2 * kd].chunks_exact_mut(ds) {
            let s = 1.0 / (head.iter().map(|v| v * v).sum::<f32>() + h.eps).sqrt();
            head.iter_mut().for_each(|v| *v *= s);
        }
        let (q, rest) = c.split_at(kd);
        let (k, v) = rest.split_at(kd);
        let scale = 1.0 / (ds as f32).sqrt();
        let mut o = vec![0f32; ds * h.n_vh];
        let ssm = &mut st.ssm[il];
        for hv in 0..h.n_vh {
            let hk = hv % h.n_kh; // q/k heads tile across the value heads
            let (qh, kh, vh) = (
                &q[hk * ds..(hk + 1) * ds],
                &k[hk * ds..(hk + 1) * ds],
                &v[hv * ds..(hv + 1) * ds],
            );
            let m = &mut ssm[hv * ds * ds..(hv + 1) * ds * ds];
            m.iter_mut().for_each(|s| *s *= decay[hv]);
            for j in 0..ds {
                let row = &mut m[j * ds..(j + 1) * ds];
                let d = (vh[j] - dot(row, kh)) * beta[hv];
                for (s, kk) in row.iter_mut().zip(kh) {
                    *s += d * kk;
                }
                o[hv * ds + j] = dot(row, qh) * scale;
            }
        }
        if dumping() {
            dump(&format!("gdn_core-{il}"), tk, &o, o.len());
        }
        // gated RMSNorm per value head: norm(o) * sigmoid(z)
        rms_groups(&mut o, ds, norm, h.eps);
        for (o, z) in o.iter_mut().zip(z) {
            *o *= sigmoid(*z);
        }
        mm(out, &o, false)
    }

    fn rope(&self, x: &mut [f32], pos: usize) {
        let (nd, half) = (self.hp.rope_dims, self.hp.rope_dims / 2);
        for i in 0..half {
            let theta = pos as f32 * self.hp.rope_base.powf(-2.0 * i as f32 / nd as f32);
            let (s, c) = theta.sin_cos();
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * c - b * s;
            x[i + half] = a * s + b * c;
        }
    }

    /// Attention of the layer `l` whose cache is `st.*[il]`, for a token at `pos`.
    fn attn(&self, l: &Layer, il: usize, st: &mut State, x: &[f32], pos: usize) -> Vec<f32> {
        let Mixer::Attn {
            q,
            k,
            v,
            o,
            qn,
            kn,
            iq,
            ik,
            iqn,
            ikn,
        } = &l.mixer
        else {
            unreachable!()
        };
        let h = &self.hp;
        let (hd, nh, nkv) = (h.hd, h.n_head, h.n_head_kv);
        let keep = self.qsa_select(st, il, x, pos, (iq, ik, iqn, ikn));
        let qf = mm(q, x, false);
        let mut qs = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for hh in 0..nh {
            qs[hh * hd..(hh + 1) * hd].copy_from_slice(&qf[hh * 2 * hd..hh * 2 * hd + hd]);
            gate[hh * hd..(hh + 1) * hd].copy_from_slice(&qf[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
        }
        rms_groups(&mut qs, hd, qn, h.eps);
        let mut kk = mm(k, x, false);
        rms_groups(&mut kk, hd, kn, h.eps);
        let vv = mm(v, x, false);
        for hq in qs.chunks_exact_mut(hd) {
            self.rope(hq, pos);
        }
        for hk in kk.chunks_exact_mut(hd) {
            self.rope(hk, pos);
        }
        if emulate() == 2 {
            // the answer key's CPU flash attention: f16 KV cache and an f16 query
            let r = |x: &mut [f32]| {
                x.iter_mut()
                    .for_each(|v| *v = half::f16::from_f32(*v).to_f32())
            };
            r(&mut qs);
            r(&mut kk);
        }
        let vv = if emulate() == 2 {
            vv.iter()
                .map(|&v| half::f16::from_f32(v).to_f32())
                .collect()
        } else {
            vv
        };
        st.k[il].extend_from_slice(&kk);
        st.v[il].extend_from_slice(&vv);
        let (ks, vs) = (&st.k[il], &st.v[il]);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; nh * hd];
        for hh in 0..nh {
            let g = hh / (nh / nkv);
            let qh = &qs[hh * hd..(hh + 1) * hd];
            let mut sc: Vec<f32> = keep
                .iter()
                .map(|&t| dot(qh, &ks[(t * nkv + g) * hd..(t * nkv + g + 1) * hd]) * scale)
                .collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            sc.iter_mut().for_each(|s| {
                *s = (*s - mx).exp();
                sum += *s;
            });
            let oh = &mut out[hh * hd..(hh + 1) * hd];
            for (&t, sc) in keep.iter().zip(&sc) {
                let w = sc / sum;
                for (o, vv) in oh
                    .iter_mut()
                    .zip(&vs[(t * nkv + g) * hd..(t * nkv + g + 1) * hd])
                {
                    *o += w * vv;
                }
            }
        }
        for (o, g) in out.iter_mut().zip(&gate) {
            *o *= sigmoid(*g);
        }
        mm(o, &out, false)
    }

    /// Qwen Sparse Attention selection for the token at `pos`: the cells it attends to, ascending. Blocks of `kpool`
    /// tokens are scored by one pooled key (sum over heads of relu(q.k) / sqrt(dim)); the top `top_k / kpool` complete
    /// blocks ending at or before `pos` are kept, plus the incomplete tail of the token's own block.
    fn qsa_select(
        &self,
        st: &mut State,
        il: usize,
        x: &[f32],
        pos: usize,
        w: (&Mat, &Mat, &Vec<f32>, &Vec<f32>),
    ) -> Vec<usize> {
        let h = &self.hp;
        let (iq, ik, iqn, ikn) = w;
        let (d, kp) = (h.idx_dim, h.kpool);
        // blocks group the cache in order (rank), positions only rotate
        st.idx_raw[il].extend_from_slice(&mm(ik, x, false));
        st.kpos[il].push(pos);
        let rank = st.kpos[il].len() - 1;
        if (rank + 1) % kp == 0 {
            // this token completes a block: mean of the raw keys, RMSNorm, rotate to the block's first position
            let b0 = rank + 1 - kp;
            let mut pk = vec![0f32; d];
            for t in b0..=rank {
                for (p, r) in pk.iter_mut().zip(&st.idx_raw[il][t * d..(t + 1) * d]) {
                    *p += r;
                }
            }
            pk.iter_mut().for_each(|v| *v /= kp as f32);
            rms_groups(&mut pk, d, ikn, h.eps);
            self.rope(&mut pk, st.kpos[il][b0]);
            st.idx_pool[il].extend_from_slice(&pk);
        }
        let nv = (rank + 1) / kp; // visible complete blocks
        let n_top = h.idx_top_k / kp;
        let mut blocks: Vec<usize> = (0..nv).collect();
        if nv > n_top {
            let mut qv = mm(iq, x, false);
            rms_groups(&mut qv, d, iqn, h.eps);
            for qh in qv.chunks_exact_mut(d) {
                self.rope(qh, pos);
            }
            let wgt = 1.0 / (d as f32).sqrt();
            let pool = &st.idx_pool[il];
            let score: Vec<f32> = (0..nv)
                .map(|b| {
                    qv.chunks_exact(d)
                        .map(|qh| dot(qh, &pool[b * d..(b + 1) * d]).max(0.0) * wgt)
                        .sum()
                })
                .collect();
            blocks.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
            if dumping() {
                dump(
                    &format!("indexer_score-{il}"),
                    pos,
                    &score,
                    score.len().max(6),
                );
                let top: Vec<f32> = blocks[..n_top].iter().map(|&b| b as f32).collect();
                dump(&format!("indexer_top_k-{il}"), pos, &top, top.len().max(6));
            }
            blocks.truncate(n_top);
            blocks.sort_unstable();
        }
        let mut keep: Vec<usize> = blocks.iter().flat_map(|&b| b * kp..(b + 1) * kp).collect();
        keep.extend(nv * kp..=rank); // the tail (empty when this token completed its block)
        keep
    }

    fn moe(&self, m: &Moe, x: &[f32]) -> Vec<f32> {
        let h = &self.hp;
        let logits = m.router.mul(x, 1);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
        let ps: f32 = p.iter().sum();
        let mut idx: Vec<usize> = (0..h.n_exp).collect();
        idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
        let top = &idx[..h.n_used];
        let wsum: f32 = top.iter().map(|&e| p[e] / ps).sum();
        let mut y = vec![0f32; h.n_embd];
        for &e in top {
            let w = p[e] / ps / wsum.max(6.103515625e-5);
            let g = mm(&m.gate.part(e, h.n_exp), x, true);
            let u = mm(&m.up.part(e, h.n_exp), x, true);
            let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            let d = mm(&m.down.part(e, h.n_exp), &a, true);
            for (y, d) in y.iter_mut().zip(&d) {
                *y += w * d;
            }
        }
        let g = mm(&m.sh_gate, x, false);
        let u = mm(&m.sh_up, x, false);
        let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let d = mm(&m.sh_down, &a, false);
        let sg = sigmoid(dot(&m.sh_gate_inp, x));
        for (y, d) in y.iter_mut().zip(&d) {
            *y += sg * d;
        }
        y
    }

    /// One MTP step at position `pos`: trunk (or previous draft) residual `h` of position pos-1 and the token at
    /// `pos` -> (logits for pos+1 when asked, the residual the next draft step reads as its `h`).
    pub fn mtp_step(
        &self,
        st: &mut State,
        h: &[f32],
        tok: u32,
        pos: usize,
        logits: bool,
    ) -> (Option<Vec<f32>>, Vec<f32>) {
        let hp = &self.hp;
        let m = self.mtp.as_ref().expect("model has no MTP block");
        let n = hp.n_embd;
        let mut e = vec![0f32; n];
        self.tok_embd.row(tok as usize, &mut e);
        rms_groups(&mut e, n, &m.enorm, hp.eps);
        let mut hn = h.to_vec();
        rms_groups(&mut hn, n, &m.hnorm, hp.eps);
        // per stream: eh_proj . [enorm(e) ; hnorm(h)_s]
        let mut res = Vec::with_capacity(hp.hc * n);
        for s in 0..hp.hc {
            let mut cat = e.clone();
            cat.extend_from_slice(&hn[s * n..(s + 1) * n]);
            res.extend(mm(&m.eh_proj, &cat, false));
        }
        let l = &m.layer;
        let il = self.layers.len();
        let (cur, inj) = self.hc_mix(&l.hc_attn, &res);
        let out = self.attn(l, il, st, &cur, pos);
        self.hc_combine(&mut res, &out, &inj);
        let (cur, inj) = self.hc_mix(&l.hc_ffn, &res);
        let out = self.moe(&l.moe, &cur);
        self.hc_combine(&mut res, &out, &inj);
        let lg = logits.then(|| {
            let (cur, _) = self.hc_mix(&m.head, &res);
            mm(&self.output, &cur, false)
        });
        (lg, res)
    }

    /// Feed one token; returns the logits when `logits` is set.
    fn layer(&self, il: usize, l: &Layer, st: &mut State, res: &mut Vec<f32>) {
        let h = &self.hp;
            let tk = st.toks.len() - 1;
            if let Some(p) = &l.ple {
                self.ple(p, st, res);
                if dumping() {
                    dump(&format!("ple_out-{il}"), tk, res, h.n_embd);
                }
            }
            let (cur, inj) = self.hc_mix(&l.hc_attn, res);
            if dumping() {
                dump(&format!("hc_mixed_attn-{il}"), tk, &cur, h.n_embd);
            }
            let out = match l.mixer {
                Mixer::Gdn { .. } => self.gdn(il, st, &cur),
                Mixer::Attn { .. } => self.attn(l, il, st, &cur, tk),
            };
            if dumping() {
                dump(&format!("mixer_out-{il}"), tk, &out, h.n_embd);
            }
            self.hc_combine(res, &out, &inj);
            if std::env::var_os("INKCPP_TRACE").is_some() {
                let rms = (res.iter().map(|v| v * v).sum::<f32>() / res.len() as f32).sqrt();
                eprintln!("tok {} layer {il:2} mid: res rms {rms:.6} first {:?}", st.toks.len() - 1, &res[..3]);
            }
            let (cur, inj) = self.hc_mix(&l.hc_ffn, res);
            if dumping() {
                dump(&format!("hc_mixed_ffn-{il}"), tk, &cur, h.n_embd);
            }
            let out = self.moe(&l.moe, &cur);
            if dumping() {
                dump(&format!("ffn_out-{il}"), tk, &out, h.n_embd);
            }
            self.hc_combine(res, &out, &inj);
            if dumping() {
                dump(&format!("l_last-{il}"), tk, res, h.n_embd);
            }
            if std::env::var_os("INKCPP_TRACE").is_some() {
                let rms = (res.iter().map(|v| v * v).sum::<f32>() / res.len() as f32).sqrt();
                eprintln!(
                    "tok {} layer {il:2}: res rms {rms:.4} first {:?}",
                    st.toks.len() - 1,
                    &res[..4]
                );
            }
            }

    pub fn step(&self, st: &mut State, tok: u32, logits: bool) -> Option<Vec<f32>> {
        let h = &self.hp;
        st.toks.push(tok);
        let mut e = vec![0f32; h.n_embd];
        self.tok_embd.row(tok as usize, &mut e);
        let mut res: Vec<f32> = (0..h.hc).flat_map(|_| e.iter().copied()).collect();
        let lp = loop_cfg();
        for (il, l) in self.layers.iter().enumerate() {
            match lp {
                Some((a, b, k)) if il >= a && il <= b && k > 1 => {
                    // ultracode: damped layer-mode looping (training-free looped transformers, arXiv 2605.23872):
                    // x <- x + (L(x) - x)/K, K times; the extra passes' state writes are rolled back, the last commits
                    for pass in 0..k {
                        let snap = (pass + 1 < k).then(|| st.snap_layer(il));
                        let mut y = res.clone();
                        self.layer(il, l, st, &mut y);
                        if let Some(sn) = snap {
                            st.restore_layer(il, sn);
                        }
                        let w = 1.0 / k as f32;
                        for (r, y) in res.iter_mut().zip(&y) {
                            *r += w * (y - *r);
                        }
                    }
                }
                _ => self.layer(il, l, st, &mut res),
            }
        }
        st.h = res.clone();
        if !logits {
            return None;
        }
        let (cur, _) = self.hc_mix(&self.head, &res);
        dump("result_norm", st.toks.len() - 1, &cur, h.n_embd);
        Some(mm(&self.output, &cur, false))
    }
}
