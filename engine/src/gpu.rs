//! Hybrid GPU + CPU engine. The GPU holds every dense weight (attention, router, loop controllers, output head),
//! the KV cache and the experts of as many layers as fit in VRAM; the CPU runs the experts of the other layers from
//! RAM with the AVX2 kernels. Same math as model.rs (the reference), op for op.
//!
//! Decode is replayed from CUDA graphs: every GPU stretch between two CPU-expert visits is captured once per sequence
//! and then launched as one unit. That works because all addresses are stable: activations come from two bump
//! arenas that reset deterministically, the token position is read from device memory, and the CPU hand-off goes
//! through fixed staging buffers.

use crate::gguf::GType;
use crate::model::{Mat, Model};
use anyhow::{Context, Result};
use cudarc::driver::{sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PinnedHostSlice, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.cubin"));
/// default tokens per GPU batch (prefill); INKCPP_UBATCH overrides. Bigger = fewer PCIe passes over the
/// RAM experts, but a bigger activation workspace that costs resident expert layers.
pub const UBATCH: usize = 512;

/// One kernel argument, padded to 64 bytes (cuLaunchKernel reads each parameter's own size from its pointer).
#[derive(Clone, Copy)]
pub enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
    S([u64; 8]),
}

impl A {
    fn raw(self) -> [u64; 8] {
        let mut r = [0u64; 8];
        match self {
            A::P(v) => r[0] = v,
            A::I(v) => r[0] = v as u32 as u64,
            A::L(v) => r[0] = v as u64,
            A::F(v) => r[0] = v.to_bits() as u64,
            A::S(v) => r = v,
        }
        r
    }
}

/// A device address.
type D = u64;

/// Bump allocator over one device buffer.
struct Arena {
    _buf: CudaSlice<u8>,
    base: u64,
    cap: usize,
    off: Cell<usize>,
    peak: Cell<usize>,
}

impl Arena {
    fn take(&self, bytes: usize) -> D {
        let o = self.off.get();
        let end = o + bytes.div_ceil(256) * 256;
        assert!(end <= self.cap, "arena of {} MB exhausted", self.cap >> 20);
        self.off.set(end);
        self.peak.set(self.peak.get().max(end));
        self.base + o as u64
    }
    fn reset(&self) {
        self.off.set(0);
    }
}

/// A weight matrix in VRAM, in its GGUF format.
struct DW {
    buf: CudaSlice<u8>,
    ty: GType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

/// A weight matrix anywhere in device memory (resident or the staging buffer).
#[derive(Clone, Copy)]
struct WRef {
    ptr: D,
    ty: GType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    bytes: usize,
}

/// A RAM-resident layer's experts, page-locked: the CPU reads them for decode, PCIe streams them for prefill.
struct HostExperts {
    gu: (PinnedHostSlice<u8>, GType, usize, usize),
    dn: (PinnedHostSlice<u8>, GType, usize, usize),
}

impl HostExperts {
    fn mat(p: &(PinnedHostSlice<u8>, GType, usize, usize)) -> Mat<'_> {
        // SAFETY: page-locked buffer filled at load time, read-only afterwards
        let data = unsafe { std::slice::from_raw_parts(p.0.as_ptr().unwrap(), p.0.len()) };
        Mat { ty: p.1, data, cols: p.2, rows: p.3 }
    }
}

struct LoopW {
    msg_query: DW,
    down: Vec<DW>,
    gain: Vec<DW>,
    forget: Vec<DW>,
}

struct GLayer {
    swa: bool,
    norms: Vec<CudaSlice<f32>>, // swa: [attn_norm]; full: [q, k, v input norms]
    q: DW,
    gate: DW,
    rel: DW,
    k: DW,
    v: DW,
    o: DW,
    sink: DW,
    kproj: Option<DW>,
    vproj: Option<DW>,
    q_clip: CudaSlice<f32>,
    rel_clip: CudaSlice<f32>,
    rel_bias: CudaSlice<f32>,
    extent: usize,
    k_conv: CudaSlice<f32>,
    v_conv: CudaSlice<f32>,
    post_conv: CudaSlice<f32>,
    ffn_post_conv: CudaSlice<f32>,
    attn_res_query: Option<DW>,
    ffn_res_query: DW,
    ffn_norm: CudaSlice<f32>,
    gate_inp: DW,
    probs_b: Option<CudaSlice<f32>>,
    experts: Option<(DW, DW)>,
    gu_s: Option<CudaSlice<f32>>,
    dn_s: Option<CudaSlice<f32>>,
    host: Option<HostExperts>,
    lp: Option<LoopW>,
}

struct GSlot {
    kc: CudaSlice<u16>,
    vc: CudaSlice<u16>,
    cap: usize,
    conv: [CudaSlice<f32>; 4],
}

/// Replayable decode program: graphs with CPU expert visits in between.
enum Step {
    Graph(CudaGraph),
    Cpu(usize),
}

pub struct GState {
    pub n_past: usize,
    slots: Vec<GSlot>,
    program: Vec<Step>,
}

struct Pinned {
    _p: PinnedHostSlice<f32>,
    ptr: *mut f32,
    len: usize,
}

impl Pinned {
    fn slice(&self, n: usize) -> &mut [f32] {
        assert!(n <= self.len);
        // SAFETY: page-locked host buffer owned by self; single-threaded use
        unsafe { std::slice::from_raw_parts_mut(self.ptr, n) }
    }
}

pub struct Gpu<'a> {
    pub cpu: &'a Model<'a>,
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    f: HashMap<&'static str, CudaFunction>,
    layers: Vec<GLayer>,
    tok_norm: CudaSlice<f32>,
    out_norm: CudaSlice<f32>,
    out_res_query: DW,
    output: DW,
    pub n_ctx: usize,
    pub gpu_expert_layers: Vec<usize>,
    pub prof: RefCell<HashMap<&'static str, f64>>,
    scratch: Arena,
    persist: Arena,
    /// fixed device buffers: inputs and the CPU hand-off
    emb_d: CudaSlice<f32>,
    tau_d: CudaSlice<f32>,
    pos_d: CudaSlice<i32>,
    stage_d: CudaSlice<f32>,  // [T][n] MoE input | [T][k] ids (i32) | [T][k] weights
    moe_in_d: CudaSlice<f32>, // [T][n] CPU expert result
    logits_d: CudaSlice<f32>,
    stage_h: Pinned,
    moe_h: Pinned,
    logits_h: Pinned,
    /// capture state while recording a decode program
    ub: usize,
    capturing: Cell<bool>,
    recorded: RefCell<Vec<Step>>,
    stage_w: Option<CudaSlice<u8>>,
}

const KERNELS: [&str; 25] = [
    "attn_tile", "moe_group", "mvg_q8_0", "mvg_nvfp4",
    "quant_q8", "mvq_q8_0", "mvq_nvfp4", "mv_f32", "mv_bf16", "mv_q8_0", "mv_nvfp4", "rms_norm", "add", "mul_sigmoid", "softcap",
    "clip_rows", "conv", "kv_store", "attention", "mix", "concat_norm2", "control_combine", "topk", "situ", "moe_combine",
];

fn free_vram() -> usize {
    cudarc::driver::result::mem_get_info().map(|(f, _)| f).unwrap_or(0)
}

impl<'a> Gpu<'a> {
    pub fn new(cpu: &'a Model<'a>, n_ctx: usize) -> Result<Self> {
        let ctx = CudaContext::new(0).context("CUDA device 0")?;
        unsafe { ctx.disable_event_tracking() };
        let s = ctx.new_stream()?;
        let module = ctx.load_module(Ptx::from_binary(CUBIN.to_vec()))?;
        let mut f = HashMap::new();
        for k in KERNELS {
            f.insert(k, module.load_function(k)?);
        }
        let hp = &cpu.hp;
        let n = hp.n_embd;
        let k = hp.n_used;
        let up_raw = |m: Mat| -> Result<DW> {
            Ok(DW { buf: s.memcpy_stod(m.data)?, ty: m.ty, rows: m.rows, cols: m.cols, row_bytes: m.data.len() / m.rows })
        };
        let up = |name: &str| -> Result<DW> { up_raw(cpu.m(name)) };
        let upf = |name: &str| -> Result<CudaSlice<f32>> { Ok(s.memcpy_stod(&cpu.v(name))?) };
        let upf32 = |name: &str| -> Result<DW> {
            let m = cpu.m(name);
            let bytes: Vec<u8> = m.to_vec().iter().flat_map(|x| x.to_le_bytes()).collect();
            Ok(DW { buf: s.memcpy_stod(&bytes)?, ty: GType::F32, rows: m.rows, cols: m.cols, row_bytes: m.cols * 4 })
        };
        let mut layers = Vec::with_capacity(hp.n_phys);
        for ip in 0..hp.n_phys {
            let p = |x: &str| format!("blk.{ip}.{x}.weight");
            let swa = hp.swa[ip];
            let norms = if swa {
                vec![upf(&p("attn_norm"))?]
            } else {
                vec![upf(&p("attn_q_inp_norm"))?, upf(&p("attn_k_inp_norm"))?, upf(&p("attn_v_inp_norm"))?]
            };
            let lp = if (hp.loop_start..hp.loop_end).contains(&ip) {
                let c = |kind: &str, w: &str| upf32(&format!("blk.{ip}.loop_{kind}_ctrl_{w}.weight"));
                let kinds = ["q", "k", "v", "ffn"];
                Some(LoopW {
                    msg_query: upf32(&p("loop_msg_query"))?,
                    down: kinds.iter().map(|k| c(k, "down")).collect::<Result<_>>()?,
                    gain: kinds.iter().map(|k| c(k, "gain")).collect::<Result<_>>()?,
                    forget: kinds.iter().map(|k| c(k, "forget")).collect::<Result<_>>()?,
                })
            } else {
                None
            };
            let rel_bias = cpu.v(&p("attn_rel_bias"));
            layers.push(GLayer {
                swa,
                norms,
                q: up(&p("attn_q"))?,
                gate: up(&p("attn_gate"))?,
                rel: up(&p("attn_rel"))?,
                k: up(&p("attn_k"))?,
                v: up(&p("attn_v"))?,
                o: up(&p("attn_output"))?,
                sink: up(&p("attn_sink_proj"))?,
                kproj: if swa { None } else { Some(up(&p("attn_k_conv_proj"))?) },
                vproj: if swa { None } else { Some(up(&p("attn_v_conv_proj"))?) },
                q_clip: upf(&p("attn_q_clip"))?,
                rel_clip: upf(&p("attn_rel_clip"))?,
                extent: rel_bias.len() / hp.rel_len,
                rel_bias: s.memcpy_stod(&rel_bias)?,
                k_conv: upf(&p("attn_k_conv"))?,
                v_conv: upf(&p("attn_v_conv"))?,
                post_conv: upf(&p("attn_post_conv"))?,
                ffn_post_conv: upf(&p("ffn_post_conv"))?,
                attn_res_query: if ip > 0 { Some(upf32(&p("attn_res_query"))?) } else { None },
                ffn_res_query: upf32(&p("ffn_res_query"))?,
                ffn_norm: upf(&p("ffn_norm"))?,
                gate_inp: upf32(&p("ffn_gate_inp"))?,
                probs_b: cpu.try_m(&format!("blk.{ip}.exp_probs_b.bias")).map(|m| s.memcpy_stod(&m.to_vec())).transpose()?,
                experts: None,
                gu_s: cpu.try_m(&format!("blk.{ip}.ffn_gate_up_exps.scale")).map(|m| s.memcpy_stod(&m.to_vec())).transpose()?,
                dn_s: cpu.try_m(&format!("blk.{ip}.ffn_down_exps.scale")).map(|m| s.memcpy_stod(&m.to_vec())).transpose()?,
                host: None,
                lp,
            });
        }
        let output = up_raw(cpu.m("output.weight").head(hp.n_vocab))?;
        let arena = |mb: usize| -> Result<Arena> {
            let buf: CudaSlice<u8> = s.alloc_zeros(mb << 20)?;
            let base = {
                let (b, _g) = buf.device_ptr(&s);
                b
            };
            Ok(Arena { base, cap: mb << 20, off: Cell::new(0), peak: Cell::new(0), _buf: buf })
        };
        let pinned = |len: usize| -> Result<Pinned> {
            let mut p = unsafe { ctx.alloc_pinned_with_flags::<f32>(len, 0) }?; // cached: the CPU reads it
            let ptr = p.as_mut_ptr()?;
            Ok(Pinned { _p: p, ptr, len })
        };
        // activation workspace for one ubatch: ~70 [T][n] temporaries per layer visit, ~60 kept per eval
        let ub: usize = std::env::var("INKCPP_UBATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(UBATCH);
        let per = ub * n * 4;
        let mut g = Gpu {
            cpu,
            tok_norm: upf("token_embd_norm.weight")?,
            out_norm: upf("output_norm.weight")?,
            out_res_query: upf32("output_res_query.weight")?,
            output,
            f,
            layers,
            n_ctx,
            gpu_expert_layers: vec![],
            prof: Default::default(),
            scratch: arena((per * 84) >> 20)?,
            persist: arena((per * 64) >> 20)?,
            emb_d: s.alloc_zeros(ub * n)?,
            tau_d: s.alloc_zeros(ub)?,
            pos_d: s.alloc_zeros(1)?,
            stage_d: s.alloc_zeros(ub * (n + 2 * k))?,
            moe_in_d: s.alloc_zeros(ub * n)?,
            logits_d: s.alloc_zeros(hp.n_vocab)?,
            stage_h: pinned(ub * (n + 2 * k))?,
            moe_h: pinned(ub * n)?,
            logits_h: pinned(hp.n_vocab)?,
            ub,
            capturing: Cell::new(false),
            recorded: RefCell::new(vec![]),
            stage_w: None,
            ctx: ctx.clone(),
            s: s.clone(),
        };
        s.synchronize()?;
        // experts into what VRAM is left after the KV cache and a reserve: the looped core first (3 visits per token
        // each), then the rest. INKCPP_GPU_LAYERS="6,7,8" overrides.
        let kv_bytes = g.kv_bytes();
        // prefill streams a RAM layer's experts through a VRAM staging buffer (one matrix at a time)
        let stage_bytes = (0..hp.n_phys).map(|ip| cpu.m(&format!("blk.{ip}.ffn_gate_up_exps.weight")).data.len()).max().unwrap();
        let stream = std::env::var_os("INKCPP_NO_STREAM").is_none();
        let reserve = (400usize << 20) + if stream { stage_bytes } else { 0 };
        let order: Vec<usize> = match std::env::var("INKCPP_GPU_LAYERS") {
            Ok(v) => v.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse().unwrap()).collect(),
            Err(_) => (hp.loop_start..hp.loop_end).chain(0..hp.loop_start).chain(hp.loop_end..hp.n_phys).collect(),
        };
        for ip in order {
            let gu = cpu.m(&format!("blk.{ip}.ffn_gate_up_exps.weight"));
            let dn = cpu.m(&format!("blk.{ip}.ffn_down_exps.weight"));
            if free_vram() < gu.data.len() + dn.data.len() + kv_bytes + reserve {
                continue;
            }
            g.layers[ip].experts = Some((up_raw(gu)?, up_raw(dn)?));
            g.gpu_expert_layers.push(ip);
            s.synchronize()?;
        }
        g.gpu_expert_layers.sort();
        if stream {
            g.stage_w = Some(s.alloc_zeros(stage_bytes)?);
        }
        // the rest: page-locked copies read from the file (not the map: no second copy in our working set, no
        // first-touch page faults during decode)
        for ip in 0..hp.n_phys {
            if g.layers[ip].experts.is_some() {
                continue;
            }
            let load = |name: String| -> Result<(PinnedHostSlice<u8>, GType, usize, usize)> {
                let t = cpu.g.tensor(&name).context("expert tensor")?;
                let mut p = unsafe { ctx.alloc_pinned_with_flags::<u8>(t.n_bytes as usize, 0) }?;
                let dst = unsafe { std::slice::from_raw_parts_mut(p.as_mut_ptr()?, t.n_bytes as usize) };
                cpu.g.read_into(t, dst)?;
                let m = cpu.m(&name);
                Ok((p, m.ty, m.cols, m.rows))
            };
            g.layers[ip].host = Some(HostExperts {
                gu: load(format!("blk.{ip}.ffn_gate_up_exps.weight"))?,
                dn: load(format!("blk.{ip}.ffn_down_exps.weight"))?,
            });
        }
        Ok(g)
    }

    fn n_slots(&self) -> usize {
        let hp = &self.cpu.hp;
        hp.n_phys + (hp.n_pass - 1) * (hp.loop_end - hp.loop_start)
    }

    fn slot_phys(&self, il: usize) -> usize {
        let hp = &self.cpu.hp;
        if il < hp.n_phys { il } else { hp.loop_start + (il - hp.n_phys) % (hp.loop_end - hp.loop_start) }
    }

    fn slot_cap(&self, il: usize) -> usize {
        let hp = &self.cpu.hp;
        if hp.swa[self.slot_phys(il)] { (hp.n_swa + self.ub).min(self.n_ctx) } else { self.n_ctx }
    }

    fn kv_bytes(&self) -> usize {
        let kvd = self.cpu.hp.hd * self.cpu.hp.n_kv;
        (0..self.n_slots()).map(|il| self.slot_cap(il) * kvd * 2 * 2).sum()
    }

    pub fn new_state(&self) -> Result<GState> {
        let hp = &self.cpu.hp;
        let kvd = hp.hd * hp.n_kv;
        let mut slots = vec![];
        for il in 0..self.n_slots() {
            let cap = self.slot_cap(il);
            slots.push(GSlot {
                kc: self.s.alloc_zeros(cap * kvd)?,
                vc: self.s.alloc_zeros(cap * kvd)?,
                cap,
                conv: [
                    self.s.alloc_zeros(3 * kvd)?,
                    self.s.alloc_zeros(3 * kvd)?,
                    self.s.alloc_zeros(3 * hp.n_embd)?,
                    self.s.alloc_zeros(3 * hp.n_embd)?,
                ],
            });
        }
        Ok(GState { n_past: 0, slots, program: vec![] })
    }

    // ---- plumbing
    fn p<T>(&self, b: &CudaSlice<T>) -> D {
        let (p, _g) = b.device_ptr(&self.s);
        p
    }

    fn launch(&self, name: &'static str, grid: (u32, u32), block: (u32, u32), shmem: u32, args: &[A]) {
        let raw: Vec<[u64; 8]> = args.iter().map(|a| a.raw()).collect();
        let mut b = self.s.launch_builder(&self.f[name]);
        for r in &raw {
            b.arg(r);
        }
        let cfg = LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block.0, block.1, 1), shared_mem_bytes: shmem };
        // SAFETY: argument lists match the kernels in cuda/kernels.cu
        unsafe { b.launch(cfg) }.unwrap_or_else(|e| panic!("launch {name}: {e:?}"));
    }

    fn alloc(&self, n: usize) -> D {
        self.scratch.take(n.max(1) * 4)
    }

    fn keep(&self, src: D, n: usize) -> D {
        let d = self.persist.take(n * 4);
        unsafe { cudarc::driver::result::memcpy_dtod_async(d, src, n * 4, self.s.cu_stream()) }.unwrap();
        d
    }

    /// y[(t*k + s)][rows] = W[e] . x(t, s)
    #[allow(clippy::too_many_arguments)]
    fn wr(&self, w: &DW) -> WRef {
        WRef { ptr: self.p(&w.buf), ty: w.ty, rows: w.rows, cols: w.cols, row_bytes: w.row_bytes, bytes: w.buf.len() }
    }

    fn mv_raw(&self, w: WRef, x: D, xs_t: usize, xs_s: usize, t: usize, ids: Option<D>, k: usize, scales: Option<D>, ebytes: usize, rows: usize, y: Option<D>) -> D {
        let y = y.unwrap_or_else(|| self.alloc(t * k * rows));
        let mut args = vec![A::P(w.ptr), A::L(w.row_bytes as i64), A::L(ebytes as i64), A::P(ids.unwrap_or(0)), A::I(k as i32)];
        let name = match w.ty {
            GType::Q8_0 | GType::NVFP4 => {
                // quantize the activation rows once: all (t, s) inputs live in [t][...] with the given strides
                let len = if xs_s > 0 { t * xs_t } else { t * xs_t.max(w.cols) };
                let nb = len / 32;
                let xq = self.scratch.take(len);
                let xd = self.alloc(nb);
                self.launch("quant_q8", (nb.div_ceil(8) as u32, 1), (32, 8), 0, &[A::P(x), A::P(xq), A::P(xd), A::L(nb as i64)]);
                if let (Some(idp), true) = (ids, t > 1) {
                    let ne = self.cpu.hp.n_exp;
                    let offs = self.scratch.take((ne + 1) * 4);
                    let order = self.scratch.take(t * k * 4);
                    self.launch("moe_group", (1, 1), (1024, 1), 0, &[A::P(idp), A::I((t * k) as i32), A::I(ne as i32), A::P(offs), A::P(order)]);
                    let name = if w.ty == GType::Q8_0 { "mvg_q8_0" } else { "mvg_nvfp4" };
                    self.launch(
                        name,
                        (rows.div_ceil(4) as u32, ne as u32),
                        (32, 4),
                        0,
                        &[
                            A::P(w.ptr), A::L(w.row_bytes as i64), A::L(ebytes as i64), A::P(offs), A::P(order), A::I(k as i32), A::P(xq), A::P(xd),
                            A::L(xs_t as i64), A::L(xs_s as i64), A::P(y), A::I(rows as i32), A::I(w.cols as i32), A::P(scales.unwrap_or(0)),
                        ],
                    );
                    return y;
                }
                args.extend([A::P(xq), A::P(xd)]);
                if w.ty == GType::Q8_0 { "mvq_q8_0" } else { "mvq_nvfp4" }
            }
            GType::F32 => {
                args.push(A::P(x));
                "mv_f32"
            }
            GType::BF16 => {
                args.push(A::P(x));
                "mv_bf16"
            }
            t => panic!("no GPU kernel for {t:?}"),
        };
        args.extend([A::L(xs_t as i64), A::L(xs_s as i64), A::P(y), A::I(rows as i32), A::I(w.cols as i32), A::P(scales.unwrap_or(0))]);
        self.launch(name, (rows.div_ceil(4) as u32, (t * k) as u32), (32, 4), 0, &args);
        y
    }

    fn mv(&self, w: &DW, x: D, t: usize) -> D {
        self.mv_raw(self.wr(w), x, w.cols, 0, t, None, 1, None, 0, w.rows, None)
    }

    fn rms_to(&self, x: D, w: Option<&CudaSlice<f32>>, n: usize, rows: usize, eps: f32, y: D) -> D {
        self.launch("rms_norm", (rows as u32, 1), (256, 1), 0, &[A::P(x), A::P(w.map_or(0, |w| self.p(w))), A::P(y), A::I(n as i32), A::F(eps)]);
        y
    }

    fn rms(&self, x: D, w: Option<&CudaSlice<f32>>, n: usize, rows: usize, eps: f32) -> D {
        self.rms_to(x, w, n, rows, eps, self.alloc(n * rows))
    }

    fn ew(&self, name: &'static str, n: usize, args: &[A]) {
        self.launch(name, (n.div_ceil(256) as u32, 1), (256, 1), 0, args);
    }

    fn add(&self, a: D, b: D, n: usize) -> D {
        let y = self.alloc(n);
        self.ew("add", n, &[A::P(a), A::P(b), A::P(y), A::I(n as i32)]);
        y
    }

    /// [Q][T][n] mixes of the normalized states
    fn mix(&self, states: &[D], query: &DW, t: usize) -> D {
        let n = self.cpu.hp.n_embd;
        assert!(states.len() <= 8);
        let mut ptrs = [0u64; 8];
        ptrs[..states.len()].copy_from_slice(states);
        let out = self.alloc(query.rows * t * n);
        self.launch(
            "mix",
            ((t * query.rows) as u32, 1),
            (256, 1),
            0,
            &[A::S(ptrs), A::I(states.len() as i32), A::P(self.p(&query.buf)), A::I(query.rows as i32), A::P(out), A::I(n as i32), A::I(t as i32)],
        );
        out
    }

    fn control(&self, cur: D, msg: D, lp: &LoopW, c: usize, t: usize) -> D {
        let n = self.cpu.hp.n_embd;
        let gi = self.alloc(2 * n * t);
        self.launch("concat_norm2", (t as u32, 1), (256, 1), 0, &[A::P(cur), A::P(msg), A::P(gi), A::I(n as i32)]);
        let down = self.mv(&lp.down[c], gi, t);
        let gain = self.mv(&lp.gain[c], down, t);
        let forget = self.mv(&lp.forget[c], down, t);
        let out = self.alloc(n * t);
        self.ew("control_combine", n * t, &[A::P(cur), A::P(msg), A::P(gain), A::P(forget), A::P(out), A::I((n * t) as i32)]);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, x: D, w: &CudaSlice<f32>, dyn_: Option<D>, heads: usize, hist: &CudaSlice<f32>, c: usize, t: usize) -> D {
        let y = self.alloc(c * t);
        self.ew("conv", c, &[A::P(x), A::P(self.p(w)), A::P(dyn_.unwrap_or(0)), A::I(heads as i32), A::P(self.p(hist)), A::P(y), A::I(c as i32), A::I(t as i32)]);
        y
    }

    #[allow(clippy::too_many_arguments)]
    fn clip(&self, x: D, scale: Option<&CudaSlice<f32>>, scale_len: usize, n: usize, rows: usize, thr: f32, tau: Option<D>, rpt: usize) {
        self.launch(
            "clip_rows",
            (rows.div_ceil(4) as u32, 1),
            (32, 4),
            0,
            &[A::P(x), A::P(scale.map_or(0, |s| self.p(s))), A::I(scale_len as i32), A::I(n as i32), A::I(rows as i32), A::F(thr), A::P(tau.unwrap_or(0)), A::I(rpt as i32)],
        );
    }

    fn timed<R>(&self, key: &'static str, f: impl FnOnce() -> R) -> R {
        if std::env::var_os("INKCPP_PROF").is_none() || self.capturing.get() {
            return f();
        }
        self.s.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        let r = f();
        self.s.synchronize().unwrap();
        *self.prof.borrow_mut().entry(key).or_default() += t0.elapsed().as_secs_f64();
        r
    }

    // ---- graph capture around the CPU hand-offs
    fn begin_segment(&self) {
        if self.capturing.get() {
            self.s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        }
    }

    fn end_segment(&self) {
        if self.capturing.get() {
            let g = self
                .s
                .end_capture(sys::CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
                .unwrap()
                .expect("captured graph");
            g.launch().unwrap();
            self.recorded.borrow_mut().push(Step::Graph(g));
        }
    }

    /// The CPU experts of layer ip for the routed tokens in the staging buffer; result into moe_in_d.
    fn cpu_experts(&self, ip: usize, t: usize) -> Result<()> {
        let hp = &self.cpu.hp;
        let (n, k) = (hp.n_embd, hp.n_used);
        let stage = self.stage_h.slice(t * (n + 2 * k));
        let t0 = std::time::Instant::now();
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut stage[..t * n], self.p(&self.stage_d), self.s.cu_stream()) }?;
        let off = (self.ub * n * 4) as u64;
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut stage[t * n..t * n + 2 * t * k], self.p(&self.stage_d) + off, self.s.cu_stream()) }?;
        self.s.synchronize()?;
        let t1 = std::time::Instant::now();
        let (x, rest) = stage.split_at(t * n);
        let ids: Vec<i32> = rest[..t * k].iter().map(|v| v.to_bits() as i32).collect();
        let wts = &rest[t * k..2 * t * k];
        let w = self.layers[ip].host.as_ref().map(|h| (HostExperts::mat(&h.gu), HostExperts::mat(&h.dn)));
        let y = self.cpu.experts(ip, x, &ids, wts, k, w);
        let t2 = std::time::Instant::now();
        let moe = self.moe_h.slice(t * n);
        moe.copy_from_slice(&y);
        unsafe { cudarc::driver::result::memcpy_htod_async(self.p(&self.moe_in_d), &moe[..], self.s.cu_stream()) }?;
        if std::env::var_os("INKCPP_PROF").is_some() {
            let mut p = self.prof.borrow_mut();
            *p.entry("gpu_until_cpu").or_default() += (t1 - t0).as_secs_f64();
            *p.entry("experts_cpu").or_default() += (t2 - t1).as_secs_f64();
        }
        Ok(())
    }

    // ---- the model
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, st: &mut GState, il: usize, ip: usize, cur: D, blocks: &mut Vec<D>, bank: Option<(&[D], D)>, tau: D, t: usize) -> Result<D> {
        let hp = &self.cpu.hp;
        let (n, hd, nh, nkv, k) = (hp.n_embd, hp.hd, hp.n_head, hp.n_kv, hp.n_used);
        let kvd = hd * nkv;
        let l = &self.layers[ip];
        self.scratch.reset();
        // cross-pass messages: [q, k, v, ffn] mixes of the previous pass's bank
        let msgs = bank.map(|(b, o)| {
            let states: Vec<D> = b.iter().copied().chain([o]).collect();
            self.mix(&states, &l.lp.as_ref().unwrap().msg_query, t)
        });
        let msg = |j: usize| msgs.unwrap() + (j * t * n * 4) as u64;

        let attn = self.timed("attention", || {
            let mut inputs = [cur; 3];
            if let Some(q) = &l.attn_res_query {
                let states: Vec<D> = blocks.iter().copied().chain([cur]).collect();
                let mixed = self.mix(&states, q, t);
                for (j, inp) in inputs.iter_mut().enumerate() {
                    *inp = mixed + ((if l.swa { 0 } else { j }) * t * n * 4) as u64;
                }
            }
            if msgs.is_some() {
                let lp = l.lp.as_ref().unwrap();
                for (j, inp) in inputs.iter_mut().enumerate() {
                    *inp = self.control(*inp, msg(j), lp, j, t);
                }
            }
            if l.swa && msgs.is_none() {
                inputs = [self.rms(inputs[0], Some(&l.norms[0]), n, t, hp.eps); 3];
            } else {
                for (j, inp) in inputs.iter_mut().enumerate() {
                    *inp = self.rms(*inp, Some(&l.norms[if l.swa { 0 } else { j }]), n, t, hp.eps);
                }
            }
            let q = self.mv(&l.q, inputs[0], t);
            let gate = self.mv(&l.gate, inputs[0], t);
            let r = self.mv(&l.rel, inputs[0], t);
            let sinks = self.mv(&l.sink, inputs[0], t);
            let k_raw = self.mv(&l.k, inputs[1], t);
            let v_raw = self.mv(&l.v, inputs[2], t);
            let kd = l.kproj.as_ref().map(|w| self.mv(w, inputs[1], t));
            let vd = l.vproj.as_ref().map(|w| self.mv(w, inputs[2], t));
            let slot = &st.slots[il];
            let kk = self.conv(k_raw, &l.k_conv, kd, nkv, &slot.conv[0], kvd, t);
            let vv = self.conv(v_raw, &l.v_conv, vd, nkv, &slot.conv[1], kvd, t);
            let tau_opt = (!l.swa).then_some(tau);
            self.clip(q, Some(&l.q_clip), nh * hd, hd, t * nh, hp.qk_clip, tau_opt, nh);
            self.clip(kk, None, 0, hd, t * nkv, hp.qk_clip, None, 1);
            let vv = self.rms(vv, None, hd, t * nkv, hp.eps);
            self.clip(r, Some(&l.rel_clip), nh * hp.rel_len, hp.rel_len, t * nh, hp.rel_clip, tau_opt, nh);
            let pos = self.p(&self.pos_d);
            self.ew("kv_store", t * kvd, &[A::P(kk), A::P(vv), A::P(self.p(&slot.kc)), A::P(self.p(&slot.vc)), A::I(kvd as i32), A::I(t as i32), A::P(pos), A::I(slot.cap as i32)]);
            let att = self.alloc(t * nh * hd);
            let tiled = t > 1 && std::env::var_os("INKCPP_NO_TILE").is_none();
            let (kname, grid, block, shm) = if tiled { ("attn_tile", ((t.div_ceil(32)) as u32, nh as u32), (256, 1), 0) } else { ("attention", ((t * nh) as u32, 1), (128, 1), (l.extent * 4) as u32) };
            self.launch(
                kname,
                grid,
                block,
                shm,
                &[
                    A::P(q),
                    A::P(self.p(&slot.kc)),
                    A::P(self.p(&slot.vc)),
                    A::I(slot.cap as i32),
                    A::P(r),
                    A::P(sinks),
                    A::P(self.p(&l.rel_bias)),
                    A::I(l.extent as i32),
                    A::I(hp.rel_len as i32),
                    A::P(att),
                    A::P(pos),
                    A::I(nh as i32),
                    A::I(nkv as i32),
                    A::I(if l.swa { hp.n_swa as i32 } else { 0 }),
                    A::F(1.0 / (hd as f32).sqrt()),
                    A::I(t as i32),
                ],
            );
            self.ew("mul_sigmoid", t * nh * hd, &[A::P(att), A::P(gate), A::I((t * nh * hd) as i32)]);
            let o = self.mv(&l.o, att, t);
            self.conv(o, &l.post_conv, None, 1, &slot.conv[2], n, t)
        });

        let cur = if ip % hp.block == 0 {
            blocks.push(cur);
            self.keep(attn, t * n)
        } else {
            self.add(cur, attn, t * n)
        };

        // MoE input and routing, straight into the staging buffer
        let stage = self.p(&self.stage_d);
        let ids = stage + (self.ub * n * 4) as u64;
        let wts = ids + (t * k * 4) as u64;
        let x = self.timed("router", || {
            let states: Vec<D> = blocks.iter().copied().chain([cur]).collect();
            let mut x = self.mix(&states, &l.ffn_res_query, t);
            if msgs.is_some() {
                x = self.control(x, msg(3), l.lp.as_ref().unwrap(), 3, t);
            }
            let x = self.rms_to(x, Some(&l.ffn_norm), n, t, hp.eps, stage);
            let logits = self.mv(&l.gate_inp, x, t);
            self.launch(
                "topk",
                (t as u32, 1),
                (128, 1),
                0,
                &[A::P(logits), A::P(l.probs_b.as_ref().map_or(0, |b| self.p(b))), A::P(ids), A::P(wts), A::I(hp.n_exp as i32), A::I(k as i32), A::F(hp.w_scale)],
            );
            x
        });

        // experts on the GPU: resident, or (prefill) streamed from page-locked RAM through the staging buffer
        let gpu_experts = |gu: &dyn Fn() -> WRef, dn: &dyn Fn() -> WRef| {
            let gs = l.gu_s.as_ref().map(|s| self.p(s));
            let ds = l.dn_s.as_ref().map(|s| self.p(s));
            let gw = gu();
            let h = self.mv_raw(gw, x, n, 0, t, Some(ids), k, gs, gw.bytes / hp.n_exp, gw.rows / hp.n_exp, None);
            let act = self.alloc(t * k * hp.n_ff);
            self.ew("situ", t * k * hp.n_ff, &[A::P(h), A::P(act), A::I(hp.n_ff as i32), A::I((t * k) as i32), A::F(hp.situ_beta), A::F(hp.situ_lb)]);
            let dw = dn();
            let y = self.mv_raw(dw, act, k * hp.n_ff, hp.n_ff, t, Some(ids), k, ds, dw.bytes / hp.n_exp, dw.rows / hp.n_exp, None);
            let out = self.alloc(t * n);
            self.ew("moe_combine", t * n, &[A::P(y), A::P(wts), A::P(out), A::I(n as i32), A::I(k as i32), A::I(t as i32)]);
            out
        };
        let stream_min: usize = std::env::var("INKCPP_STREAM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let moe = if let Some((gu, dn)) = &l.experts {
            self.timed("experts_gpu", || gpu_experts(&|| self.wr(gu), &|| self.wr(dn)))
        } else if t >= stream_min && self.stage_w.is_some() {
            let h = l.host.as_ref().unwrap();
            let stage = self.p(self.stage_w.as_ref().unwrap());
            let up = |p: &(PinnedHostSlice<u8>, GType, usize, usize)| -> WRef {
                let src = unsafe { std::slice::from_raw_parts(p.0.as_ptr().unwrap(), p.0.len()) };
                unsafe { cudarc::driver::result::memcpy_htod_async(stage, src, self.s.cu_stream()) }.unwrap();
                WRef { ptr: stage, ty: p.1, rows: p.3, cols: p.2, row_bytes: p.0.len() / p.3, bytes: p.0.len() }
            };
            self.timed("experts_streamed", || gpu_experts(&|| up(&h.gu), &|| up(&h.dn)))
        } else {
            self.end_segment();
            if self.capturing.get() {
                self.recorded.borrow_mut().push(Step::Cpu(ip));
            }
            self.cpu_experts(ip, t)?;
            self.begin_segment();
            self.p(&self.moe_in_d)
        };
        Ok(self.timed("post", || {
            let ffn_out = self.conv(moe, &l.ffn_post_conv, None, 1, &st.slots[il].conv[3], n, t);
            let out = self.persist.take(t * n * 4);
            self.ew("add", t * n, &[A::P(cur), A::P(ffn_out), A::P(out), A::I((t * n) as i32)]);
            out
        }))
    }

    /// Run `toks` after what `st` has seen (in ubatches); logits of the last token.
    pub fn eval(&self, st: &mut GState, toks: &[u32]) -> Result<Vec<f32>> {
        let mut logits = vec![];
        for chunk in toks.chunks(self.ub) {
            logits = self.eval_ubatch(st, chunk)?;
        }
        Ok(logits)
    }

    fn upload_inputs(&self, st: &GState, toks: &[u32]) -> Result<()> {
        let hp = &self.cpu.hp;
        let n = hp.n_embd;
        let t = toks.len();
        let emb = self.cpu.m("token_embd.weight");
        let mut x = vec![0f32; t * n];
        for (i, &id) in toks.iter().enumerate() {
            emb.row(id as usize, &mut x[i * n..(i + 1) * n]);
        }
        let np = st.n_past;
        let tau: Vec<f32> = (np..np + t).map(|p| 1.0 + hp.log_alpha * (((p + 1) as f32) / hp.log_floor).max(1.0).ln()).collect();
        let cs = self.s.cu_stream();
        unsafe {
            cudarc::driver::result::memcpy_htod_async(self.p(&self.emb_d), &x[..], cs)?;
            cudarc::driver::result::memcpy_htod_async(self.p(&self.tau_d), &tau[..], cs)?;
            cudarc::driver::result::memcpy_htod_async(self.p(&self.pos_d), &[np as i32][..], cs)?;
        }
        self.s.synchronize()?; // the host vectors go out of scope
        Ok(())
    }

    fn eval_ubatch(&self, st: &mut GState, toks: &[u32]) -> Result<Vec<f32>> {
        let hp = &self.cpu.hp;
        let t = toks.len();
        anyhow::ensure!(st.n_past + t <= self.n_ctx, "context full ({} tokens)", self.n_ctx);
        self.upload_inputs(st, toks)?;

        // decode: replay the recorded program
        let graphs = std::env::var_os("INKCPP_NO_GRAPHS").is_none();
        if t == 1 && graphs && !st.program.is_empty() {
            for step in &st.program {
                match step {
                    Step::Graph(g) => g.launch()?,
                    Step::Cpu(ip) => self.cpu_experts(*ip, 1)?,
                }
            }
            return self.read_logits(st, t);
        }
        if t == 1 && graphs {
            self.capturing.set(true);
            self.recorded.borrow_mut().clear();
        }
        self.begin_segment();
        let r = self.forward(st, t);
        self.end_segment();
        if self.capturing.replace(false) {
            st.program = std::mem::take(&mut *self.recorded.borrow_mut());
        }
        r?;
        let _ = hp;
        self.read_logits(st, t)
    }

    fn read_logits(&self, st: &mut GState, t: usize) -> Result<Vec<f32>> {
        let nv = self.cpu.hp.n_vocab;
        let h = self.logits_h.slice(nv);
        let t0 = std::time::Instant::now();
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut h[..], self.p(&self.logits_d), self.s.cu_stream()) }?;
        self.s.synchronize()?;
        if std::env::var_os("INKCPP_PROF").is_some() {
            *self.prof.borrow_mut().entry("gpu_until_cpu").or_default() += t0.elapsed().as_secs_f64();
        }
        st.n_past += t;
        Ok(h.to_vec())
    }

    /// Everything on the device for one ubatch (inputs already uploaded); logits into logits_d.
    fn forward(&self, st: &mut GState, t: usize) -> Result<()> {
        let hp = &self.cpu.hp;
        let n = hp.n_embd;
        self.persist.reset();
        self.scratch.reset();
        let tau = self.p(&self.tau_d);
        let mut cur = self.rms_to(self.p(&self.emb_d), Some(&self.tok_norm), n, t, hp.eps, self.persist.take(t * n * 4));
        let mut blocks: Vec<D> = vec![];
        for il in 0..hp.loop_start {
            cur = self.layer(st, il, il, cur, &mut blocks, None, tau, t)?;
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let core = hp.loop_end - hp.loop_start;
        for pass in 0..hp.n_pass {
            let mut bank: Option<(Vec<D>, D)> = None;
            if pass > 0 {
                bank = Some((blocks[prelude_blocks.len() + 1..].to_vec(), cur));
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            for ip in hp.loop_start..hp.loop_end {
                let il = if pass == 0 { ip } else { hp.n_phys + (pass - 1) * core + (ip - hp.loop_start) };
                cur = self.layer(st, il, ip, cur, &mut blocks, bank.as_ref().map(|(b, o)| (&b[..], *o)), tau, t)?;
            }
        }
        for ip in hp.loop_end..hp.n_phys {
            cur = self.layer(st, ip, ip, cur, &mut blocks, None, tau, t)?;
        }
        self.timed("output", || {
            self.scratch.reset();
            let states: Vec<D> = blocks.iter().chain([&cur]).copied().collect();
            let mixed = self.mix(&states, &self.out_res_query, t);
            let normed = self.rms(mixed, Some(&self.out_norm), n, t, hp.eps);
            let last = normed + ((t - 1) * n * 4) as u64;
            let logits = self.p(&self.logits_d);
            self.mv_raw(self.wr(&self.output), last, n, 0, 1, None, 1, None, 0, self.output.rows, Some(logits));
            if hp.softcap > 0.0 {
                self.ew("softcap", hp.n_vocab, &[A::P(logits), A::F(hp.softcap), A::I(hp.n_vocab as i32)]);
            }
        });
        Ok(())
    }

    pub fn arena_peaks(&self) -> (usize, usize) {
        (self.scratch.peak.get() >> 20, self.persist.peak.get() >> 20)
    }

    pub fn ctx(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
}
