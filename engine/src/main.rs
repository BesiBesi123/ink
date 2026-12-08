//! inkcpp — an inference engine for Inkling 2 Mini, written for one RTX 4060 + Ryzen 5700X3D box.
mod gguf;
mod gpu;
mod kernels;
mod cpuexp;
mod model;
mod quants;
mod server;
mod q4gpu;
mod qwen4;
mod tokenizer;

use anyhow::{bail, Context, Result};
use std::path::PathBuf;

const DEFAULT_MODEL: &str = r"model.gguf"; // dev commands only: pass a model path to the q4* commands

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // installed as llama-server.exe (INK launches it with llama-server's command line) or `inkcpp serve ...`
    let exe = std::env::current_exe().ok().and_then(|p| p.file_stem().map(|s| s.to_string_lossy().to_lowercase())).unwrap_or_default();
    if exe.starts_with("llama-server") || args.first().is_some_and(|a| a.starts_with('-')) {
        return server::serve(&args);
    }
    if args.first().map(String::as_str) == Some("serve") {
        return server::serve(&args[1..]);
    }
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    let model = PathBuf::from(args.get(1).map(String::as_str).unwrap_or(DEFAULT_MODEL));
    match cmd {
        "info" => {
            let t0 = std::time::Instant::now();
            let g = gguf::Gguf::open(&model)?;
            print!("{}", g.describe());
            let filter = args.get(2).map(String::as_str).unwrap_or("blk.6.");
            for t in g.tensors.iter().filter(|t| t.name.contains(filter) || t.name.starts_with("token") || t.name.starts_with("output")) {
                println!("{} {} {:?} {:.1} MB", t.name, t.ty.name(), t.shape, t.n_bytes as f64 / 1e6);
            }
            eprintln!("parsed in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        "dequant" => {
            // inkcpp dequant <model> <tensor> [row=0] [n=512] -> one value per line (reference dequantisers)
            let g = gguf::Gguf::open(&model)?;
            let name = args.get(2).context("tensor name")?;
            let t = g.tensor(name).with_context(|| format!("no tensor {name}"))?;
            let row: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0);
            let (be, bb) = t.ty.block().context("unknown type")?;
            let cols = t.shape[0] as usize;
            let rb = cols / be as usize * bb as usize;
            let d = &g.data(t)[row * rb..(row + 1) * rb];
            let mut out = vec![0f32; cols];
            quants::dequant_row(t.ty, d, &mut out);
            let n: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(512).min(cols);
            for v in &out[..n] {
                println!("{v:e}");
            }
        }
        "tokenize" => {
            // inkcpp tokenize <text-file> [model]  -> JSON ids on stdout (control tokens parsed)
            let file = args.get(1).map(String::as_str).unwrap_or("-");
            let model = PathBuf::from(args.get(2).map(String::as_str).unwrap_or(DEFAULT_MODEL));
            let text = if file == "-" { std::io::read_to_string(std::io::stdin())? } else { std::fs::read_to_string(file)? };
            let g = gguf::Gguf::open(&model)?;
            let t0 = std::time::Instant::now();
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let t1 = std::time::Instant::now();
            let ids = tk.encode(&text, true);
            let t2 = std::time::Instant::now();
            assert_eq!(tk.decode(&ids), text, "decode(encode(text)) must round-trip");
            println!("{}", serde_ids(&ids));
            eprintln!("vocab load {:.0} ms · {} tokens in {:.1} ms ({:.1} MB/s)", (t1 - t0).as_secs_f64() * 1e3, ids.len(),
                      (t2 - t1).as_secs_f64() * 1e3, text.len() as f64 / 1e6 / (t2 - t1).as_secs_f64().max(1e-9));
        }
        "forward" => {
            // inkcpp forward "<text>" [model]  -> top next tokens from the CPU reference forward pass
            let text = args.get(1).context("usage: inkcpp forward <text> [model]")?;
            let model = PathBuf::from(args.get(2).map(String::as_str).unwrap_or(DEFAULT_MODEL));
            let g = gguf::Gguf::open(&model)?;
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let m = model::Model::new(&g)?;
            let ids = tk.encode(text, true);
            eprintln!("{} tokens: {:?}", ids.len(), ids);
            let t0 = std::time::Instant::now();
            let logits = m.forward(&ids);
            let dt = t0.elapsed().as_secs_f64();
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
            let mx = logits[idx[0]];
            let z: f32 = logits.iter().map(|l| (l - mx).exp()).sum();
            for &i in &idx[..10] {
                println!("{:>7} {:>8.4} p={:.4} {:?}", i, logits[i], (logits[i] - mx).exp() / z, tk.decode(&[i as u32]));
            }
            eprintln!("forward {:.1} s ({:.1} tok/s)", dt, ids.len() as f64 / dt);
        }
        "generate" => {
            // inkcpp generate "<text>" [n]  -> greedy continuation (reference path: recomputes the whole sequence per token)
            let text = args.get(1).context("usage: inkcpp generate <text> [n]")?;
            let n: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(16);
            let g = gguf::Gguf::open(&PathBuf::from(DEFAULT_MODEL))?;
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let m = model::Model::new(&g)?;
            let mut ids = tk.encode(text, true);
            let mut out = vec![];
            let mut st = model::State::default();
            let t0 = std::time::Instant::now();
            let mut logits = m.eval(&mut st, &ids);
            let t_prompt = t0.elapsed().as_secs_f64();
            let _ = model::prof::take();
            let t1 = std::time::Instant::now();
            for i in 0..n {
                if i > 0 {
                    logits = m.eval(&mut st, &ids[ids.len() - 1..]);
                }
                let best = (0..logits.len()).max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap() as u32;
                if best == tk.eos {
                    break;
                }
                ids.push(best);
                out.push(best);
                eprint!("{}", tk.decode(&[best]));
            }
            eprintln!();
            eprintln!("prompt {} tok in {:.1} s ({:.1} tok/s) · {} generated in {:.1} s ({:.2} tok/s)", ids.len() - out.len(), t_prompt,
                      (ids.len() - out.len()) as f64 / t_prompt, out.len(), t1.elapsed().as_secs_f64(), out.len() as f64 / t1.elapsed().as_secs_f64());
            println!("{}", serde_ids(&out));
            if std::env::var_os("INKCPP_PROF").is_some() {
                eprintln!("decode matmuls:
{}", model::prof::take());
            }
        }
        "gpu-generate" => {
            // inkcpp gpu-generate "<text>" [n] [ctx]  -> greedy continuation on the hybrid GPU+CPU engine
            let text = args.get(1).context("usage: inkcpp gpu-generate <text|@file> [n] [ctx]")?;
            let text = &match text.strip_prefix('@') { Some(f) => std::fs::read_to_string(f)?, None => text.clone() };
            let n: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(32);
            let ctx: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(8192);
            let g = gguf::Gguf::open(&PathBuf::from(DEFAULT_MODEL))?;
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let m = model::Model::new(&g)?;
            let t0 = std::time::Instant::now();
            let gm = gpu::Gpu::new(&m, ctx)?;
            eprintln!("loaded in {:.1} s · experts in VRAM for layers {:?}", t0.elapsed().as_secs_f64(), gm.gpu_expert_layers);
            let mut st = gm.new_state()?;
            let mut ids = tk.encode(text, true);
            let n_prompt = ids.len();
            let t0 = std::time::Instant::now();
            let mut logits = gm.eval(&mut st, &ids)?;
            let t_prompt = t0.elapsed().as_secs_f64();
            if std::env::var_os("INKCPP_PROF").is_some() {
                let mut p: Vec<_> = gm.prof.borrow().iter().map(|(k, v)| (*k, *v)).collect();
                p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                eprintln!("prompt profile:");
                for (k, v) in p {
                    eprintln!("  {k:<16} {:.2} s", v);
                }
            }
            gm.prof.borrow_mut().clear();
            let t1 = std::time::Instant::now();
            let mut out = vec![];
            for i in 0..n {
                if i > 0 {
                    logits = gm.eval(&mut st, &ids[ids.len() - 1..])?;
                }
                let best = (0..logits.len()).max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap() as u32;
                if best == tk.eos {
                    break;
                }
                ids.push(best);
                out.push(best);
                eprint!("{}", tk.decode(&[best]));
            }
            let dt = t1.elapsed().as_secs_f64();
            eprintln!();
            eprintln!("prompt {n_prompt} tok in {t_prompt:.2} s ({:.1} tok/s) · {} generated in {dt:.2} s ({:.2} tok/s)", n_prompt as f64 / t_prompt, out.len(), out.len() as f64 / dt);
            if std::env::var_os("INKCPP_PROF").is_some() {
                let mut p: Vec<_> = gm.prof.borrow().iter().map(|(k, v)| (*k, *v)).collect();
                p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                for (k, v) in p {
                    eprintln!("  {k:<14} {:.1} ms/token", v * 1e3 / out.len().max(1) as f64);
                }
            }
            let (sp, pp) = gm.arena_peaks();
            eprintln!("arena peaks: scratch {sp} MB, persist {pp} MB");
            println!("{}", serde_ids(&out));
        }
        "bench-experts" => {
            // one CPU expert visit (8 random experts of a layer, decode), repeated: time and effective GB/s
            let g = gguf::Gguf::open(&PathBuf::from(DEFAULT_MODEL))?;
            let m = model::Model::new(&g)?;
            let n = m.hp.n_embd;
            let x: Vec<f32> = (0..n).map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0).collect();
            let mut seed = 12345u64;
            for ip in [13usize, 21] {
                let per = (g.tensor(&format!("blk.{ip}.ffn_gate_up_exps.weight")).unwrap().n_bytes + g.tensor(&format!("blk.{ip}.ffn_down_exps.weight")).unwrap().n_bytes) as f64 / m.hp.n_exp as f64;
                let iters = 200;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let mut ids = vec![];
                    if std::env::var_os("SAME").is_some() { ids = vec![1, 5, 9, 20, 33, 60, 90, 127]; }
                    while ids.len() < 8 {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let e = ((seed >> 33) % m.hp.n_exp as u64) as i32;
                        if !ids.contains(&e) { ids.push(e); }
                    }
                    let _ = m.experts(ip, &x, &ids, &[1.0; 8], 8, None);
                }
                let dt = t0.elapsed().as_secs_f64() / iters as f64;
                println!("layer {ip}: {:.3} ms per visit, {:.1} MB, {:.1} GB/s", dt * 1e3, per * 8.0 / 1e6, per * 8.0 / 1e9 / dt);
            }
        }
        "bench-kernels" => {
            // stream one layer's experts (NVFP4) and attention weights (Q8_0) through the dot kernels, warm and cold
            use rayon::prelude::*;
            let g = gguf::Gguf::open(&PathBuf::from(DEFAULT_MODEL))?;
            for (name, f) in [("blk.10.ffn_gate_up_exps.weight", kernels::dot_nvfp4 as unsafe fn(&[u8], &kernels::Q8) -> f32),
                              ("blk.10.ffn_down_exps.weight", kernels::dot_nvfp4),
                              ("blk.10.attn_q.weight", kernels::dot_q8_0)] {
                let t = g.tensor(name).unwrap();
                let data = g.data(t);
                let cols = t.shape[0] as usize;
                let rows = (t.n_elements() as usize) / cols;
                let rb = data.len() / rows;
                let x: Vec<f32> = (0..cols).map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0).collect();
                let a = kernels::quantize_q8(&x);
                for pass in 0..3 {
                    for threads in [1usize, 8, 16] {
                        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
                        let t0 = std::time::Instant::now();
                        let s: f32 = pool.install(|| (0..rows).into_par_iter().with_min_len(64).map(|r| unsafe { f(&data[r * rb..(r + 1) * rb], &a) }).sum());
                        let dt = t0.elapsed().as_secs_f64();
                        println!("{name:<32} pass {pass} threads {threads:>2}: {:.1} MB in {:.1} ms = {:.1} GB/s (sum {s:.1})", data.len() as f64 / 1e6, dt * 1e3, data.len() as f64 / 1e9 / dt);
                    }
                }
            }
        }
        "membw" => {
            // inkcpp membw [threads] : read bandwidth of a 2 GB heap buffer vs the model's mmapped expert bytes
            let nt: usize = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let pool = cpuexp::Pool::new(nt);
            let gb: usize = std::env::var("INKCPP_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
            let buf: Vec<u8> = (0..gb << 30).map(|i| i as u8).collect();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let tot = std::sync::atomic::AtomicU64::new(0);
                pool.run(&|t| {
                    let c = &buf[buf.len() * t / nt..buf.len() * (t + 1) / nt];
                    let mut acc = 0u64;
                    for ch in c.chunks_exact(64) {
                        acc = acc.wrapping_add(u64::from_le_bytes(ch[..8].try_into().unwrap()));
                    }
                    tot.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                });
                let dt = t0.elapsed().as_secs_f64();
                println!("{nt} threads heap: {:.1} GB/s ({})", buf.len() as f64 / dt / 1e9, tot.into_inner() % 7);
            }
            // rounds of `chunk` bytes per thread at scattered places, a barrier after each (one MoE layer's shape)
            for chunk in [256usize << 10, 1 << 20, 1700 << 10, 4 << 20, 16 << 20] {
                let rounds = (4usize << 30) / (chunk * nt);
                let t0 = std::time::Instant::now();
                let tot = std::sync::atomic::AtomicU64::new(0);
                for r in 0..rounds {
                    pool.run(&|t| {
                        let base = ((r * 7919 + t * 104729) * chunk) % (buf.len() - chunk);
                        let base = base & !63;
                        let mut acc = 0u64;
                        for ch in buf[base..base + chunk].chunks_exact(64) {
                            acc = acc.wrapping_add(ch[0] as u64);
                        }
                        tot.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                    });
                }
                let dt = t0.elapsed().as_secs_f64();
                println!("  {} KB per thread per round: {:.1} GB/s", chunk >> 10, (rounds * chunk * nt) as f64 / dt / 1e9);
            }
        }
        "q4moe-bench" => {
            // inkcpp q4moe-bench <model> [threads=8]: CPU expert engine vs the reference, then one token's worth of
            // routed experts (40 layers x 8, scattered so nothing is cached) timed
            let g = gguf::Gguf::open(&model)?;
            let nt: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let pool = cpuexp::Pool::new(nt);
            let (n, ff, ne, k) = (2048usize, 512usize, 256usize, 8usize);
            let layer = |il: usize| -> Result<cpuexp::ExpertMats> {
                let t = |s: &str| g.tensor(&format!("blk.{il}.{s}")).with_context(|| s.to_string());
                let (tg, tu, td) = (t("ffn_gate_exps.weight")?, t("ffn_up_exps.weight")?, t("ffn_down_exps.weight")?);
                Ok(cpuexp::ExpertMats { gate: g.data(tg), up: g.data(tu), down: g.data(td), gu_ty: tg.ty, dn_ty: td.ty, n_embd: n, ff, n_exp: ne })
            };
            let mut s = cpuexp::MoeScratch::new(n, ff, nt);
            let x: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.5).collect();
            let sel: Vec<(usize, f32)> = (0..k).map(|i| (i * 31 + 5, 0.3 / (i + 1) as f32)).collect();
            for il in [0usize, 40] {
                let m = layer(il)?;
                let mut out = vec![0f32; n];
                let pk = cpuexp::Packed::new(&m, Some(&sel.iter().map(|s| s.0).collect::<Vec<_>>()));
                cpuexp::moe(&pool, &pk, &sel, &x, &mut out, &mut s);
                // reference: f32 dequant rows, activations rounded as Q8_K
                fn gm(b: &[u8], ty: gguf::GType, cols: usize, rows: usize) -> model::Mat<'_> {
                    model::Mat { ty, data: b, cols, rows }
                }
                let mut want = vec![0f32; n];
                for &(e, w) in &sel {
                    let gq = qwen4::round_q8k(&x);
                    let gt = gm(m.gate, m.gu_ty, n, ne * ff).part(e, ne).mul(&gq, 1);
                    let ut = gm(m.up, m.gu_ty, n, ne * ff).part(e, ne).mul(&gq, 1);
                    let h: Vec<f32> = gt.iter().zip(&ut).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                    let d = gm(m.down, m.dn_ty, ff, ne * n).part(e, ne).mul(&qwen4::round_q8k(&h), 1);
                    for (o, d) in want.iter_mut().zip(&d) {
                        *o += w * d;
                    }
                }
                let err = out.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let sc = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                println!("layer {il}: max |diff| {err:.3e} (max |y| {sc:.3e})");
            }
            let t0 = std::time::Instant::now();
            let mats: Vec<cpuexp::Packed> = (0..40).map(|il| Ok(cpuexp::Packed::new(&layer(il)?, None))).collect::<Result<_>>()?;
            println!("packed 40 layers in {:.1} s", t0.elapsed().as_secs_f64());
            let mut out = vec![0f32; n];
            for rep in 0..3 {
                let t0 = std::time::Instant::now();
                let ntok = 20;
                for tok in 0..ntok {
                    let hot = std::env::var_os("INKCPP_HOT").is_some();
                    for (il, m) in mats.iter().enumerate() {
                        let (il, m) = if hot { (0, &mats[0]) } else { (il, m) };
                        let mut sel: Vec<(usize, f32)> = Vec::new();
                        let mut hsh = (il as u64 + 1) * 0x9E3779B97F4A7C15 ^ if hot { 0 } else { (tok as u64 + 1) * 0xD1B54A32D192ED03 ^ rep as u64 };
                        while sel.len() < k {
                            hsh ^= hsh >> 31;
                            hsh = hsh.wrapping_mul(0xBF58476D1CE4E5B9);
                            let e = (hsh >> 40) as usize % ne;
                            if !sel.iter().any(|s| s.0 == e) {
                                sel.push((e, 0.125));
                            }
                        }
                        cpuexp::moe(&pool, m, &sel, &x, &mut out, &mut s);
                    }
                }
                let dt = t0.elapsed().as_secs_f64() / ntok as f64;
                let bytes = 40.0 * k as f64 * (2.0 * ff as f64 * 1088.0 + n as f64 * 288.0);
                println!("{nt} threads: {:.2} ms per token of CPU experts ({:.1} GB/s)", dt * 1e3, bytes / dt / 1e9);
                let p: Vec<u64> = cpuexp::PROF.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
                if p[0] > 0 {
                    let pt: Vec<String> = cpuexp::PROF_T[..nt].iter().map(|a| format!("{:.0}", a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / p[0] as f64 / 1e3)).collect();
                    println!("  per-thread busy us: {}", pt.join(" "));
                    println!("  per layer: slowest thread busy {:.1} us, pool.run wall {:.1} us", p[1] as f64 / p[0] as f64 / 1e3, p[2] as f64 / p[0] as f64 / 1e3);
                }
            }
        }
        "tcbench" => {
            // inkcpp tcbench <kernel> <rows> <cols> <tokens> <row bytes>
            let a = |i: usize| args[i].parse::<usize>().unwrap();
            q4gpu::tc_bench(&args[1], a(2), a(3), a(4), a(5))?;
        }
        "q4mvbench" => {
            let g = gguf::Gguf::open(&model)?;
            let e = q4gpu::Q4Gpu::new(&g, 4096, 8)?;
            e.bench_mv()?;
            e.bench_copy()?;
        }
        "q4gpucheck" => {
            // inkcpp q4gpucheck <model> <@file|text>: teacher-forced, GPU engine top-5 logits vs the f32 CPU reference
            let g = gguf::Gguf::open(&model)?;
            let arg = args.get(2).context("prompt")?;
            let text = match arg.strip_prefix('@') { Some(f) => std::fs::read_to_string(f)?, None => arg.clone() };
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let ids = tk.encode(&text, true);
            let e = q4gpu::Q4Gpu::new(&g, 4096, 8)?;
            let mut sq = e.new_seq()?;
            let gpu: Vec<Vec<(f32, u32)>> = ids.iter().map(|&t| e.step(&mut sq, t, 5)).collect::<Result<_>>()?;
            drop(sq);
            let r = qwen4::Qwen4::new(&g)?;
            let mut st = r.new_state();
            let (mut agree, mut worst) = (0, 0f32);
            for (i, &t) in ids.iter().enumerate() {
                let l = r.step(&mut st, t, true).unwrap();
                let best = l.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
                let gb = gpu[i][0].1;
                agree += (gb == best) as usize;
                // logit difference on the GPU's top 5
                let d = gpu[i].iter().map(|&(v, id)| (v - l[id as usize]).abs()).fold(0f32, f32::max);
                worst = worst.max(d);
                println!("{i:3} ref {best:6} ({:.3}) gpu {gb:6} ({:.3}) max |dlogit| top5 {d:.4}{}", l[best as usize], gpu[i][0].0, if gb == best { "" } else { "  <-- differs" });
            }
            println!("top-1 agreement {agree}/{}; worst |dlogit| {worst:.4}", ids.len());
        }
        "q4stats" => {
            // inkcpp q4stats <model> <out.bin> <files...>: routing counts over the files (prefill), u64 [layer][expert]
            std::env::set_var("INKCPP_STATS", "1");
            let g = gguf::Gguf::open(&model)?;
            let out = args.get(2).context("out")?;
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let e = q4gpu::Q4Gpu::new(&g, 16384, 8)?;
            for f in &args[3..] {
                let text = std::fs::read_to_string(f)?;
                let ids = tk.encode(&text, true);
                let ids = &ids[..ids.len().min(16000)];
                let mut sq = e.new_seq()?;
                e.prefill(&mut sq, ids, 0)?;
                eprintln!("{f}: {} tokens", ids.len());
            }
            let st = e.stats.borrow();
            let bytes: Vec<u8> = st.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(out, bytes)?;
            // coverage: share of routed pairs served by the top-N experts of each layer
            let ne = 256;
            for nl_top in [16usize, 32, 48, 64, 96, 128] {
                let (mut hit, mut tot) = (0u64, 0u64);
                for l in st.chunks(ne) {
                    let mut c = l.to_vec();
                    c.sort_unstable_by(|a, b| b.cmp(a));
                    hit += c[..nl_top].iter().sum::<u64>();
                    tot += c.iter().sum::<u64>();
                }
                println!("top {nl_top:3}/256 per layer: {:.1}% of routed pairs", hit as f64 * 100.0 / tot as f64);
            }
        }
        "q4run" => {
            // inkcpp q4run <model> <prompt | @file> [n=32] [ctx=8192]: hybrid GPU+CPU engine, greedy
            let g = gguf::Gguf::open(&model)?;
            let arg = args.get(2).context("prompt")?;
            let text = match arg.strip_prefix('@') { Some(f) => std::fs::read_to_string(f)?, None => arg.clone() };
            let n: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(32);
            let cap: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(8192);
            let threads: usize = std::env::var("INKCPP_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let mut e = q4gpu::Q4Gpu::new(&g, cap, threads)?;
            if std::env::var_os("INKCPP_NOHOT").is_none() {
                e.load_hot(&g, e.seq_bytes())?;
            }
            let ids = tk.encode(&text, true);
            let mut sq = e.new_seq()?;
            let t0 = std::time::Instant::now();
            let mut top = vec![];
            if std::env::var_os("INKCPP_STEPWISE").is_some() {
                for (i, &t) in ids.iter().enumerate() {
                    top = e.step(&mut sq, t, if i + 1 == ids.len() { 5 } else { 0 })?;
                }
            } else {
                top = e.prefill(&mut sq, &ids, 5)?;
            }
            let pre = t0.elapsed().as_secs_f64();
            if let Ok((free, total)) = cudarc::driver::result::mem_get_info() {
                eprintln!("VRAM free {:.0} MB of {:.0} MB", free as f64 / 1048576.0, total as f64 / 1048576.0);
            }
            for (v, id) in &top {
                println!("top {id} {:?} logit={v:.4}", tk.decode(&[*id]));
            }
            e.prof.borrow_mut().clear();
            let mut out = vec![];
            let t1 = std::time::Instant::now();
            let (mut rounds, mut accepted) = (0usize, 0usize);
            if std::env::var_os("INKCPP_SPEC").is_some() && e.has_mtp() {
                // greedy speculative decoding: MTP draft + two-token verify (INKCPP_SPEC=auto: per-token choice)
                let auto = std::env::var("INKCPP_SPEC").as_deref() == Ok("auto");
                let mut pol = q4gpu::SpecPolicy::default();
                let mut forced: Option<u32> = None;
                let mut plain = 0;
                while out.len() < n {
                    let first = forced.take().unwrap_or(top[0].1);
                    let ts = std::time::Instant::now();
                    let depth = if auto { pol.depth() } else { pol.max.max(1) };
                    if depth > 0 {
                        let r = e.spec_round(&mut sq, first, &mut |t| t[0].1, 5, depth)?;
                        pol.record(depth, ts.elapsed().as_secs_f64(), r.emitted.len());
                        rounds += 1;
                        accepted += r.emitted.len() - 1;
                        out.extend(&r.emitted);
                        top = r.top;
                        forced = r.forced;
                    } else {
                        out.push(first);
                        top = e.step(&mut sq, first, 5)?;
                        pol.record_step(ts.elapsed().as_secs_f64());
                        plain += 1;
                    }
                }
                out.truncate(n);
                if auto {
                    let est: Vec<String> = pol.estimates().iter().enumerate().map(|(d, (s, t))| format!("depth {d}: {:.1} ms for {t:.2} tok ({:.1} tok/s)", s * 1e3, t / s)).collect();
                    eprintln!("auto: {plain} plain steps; {}", est.join("; "));
                }
            } else {
                for i in 0..n {
                    let best = top[0].1;
                    out.push(best);
                    if i + 1 < n {
                        top = e.step(&mut sq, best, 1)?;
                    }
                }
            }
            let dt = t1.elapsed().as_secs_f64();
            if rounds > 0 {
                eprintln!("speculative: {rounds} rounds, {accepted} drafts accepted ({:.0}%), {:.2} tokens/round", accepted as f64 * 100.0 / rounds as f64, out.len() as f64 / rounds as f64);
            }
            if std::env::var_os("INKCPP_GBENCH").is_some() {
                e.bench_graphs(&sq)?;
            }
            println!("ids {:?}", out);
            println!("text {:?}", tk.decode(&out));
            eprintln!("{} prompt tokens in {:.2} s ({:.1} tok/s) · decode {:.2} tok/s", ids.len(), pre, ids.len() as f64 / pre, (n - 1) as f64 / dt);
            let mut p: Vec<_> = e.prof.borrow().iter().map(|(k, v)| (*k, *v)).collect();
            p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            for (k, v) in p {
                eprintln!("  {k}: {:.2} ms/token", v * 1e3 / (n - 1) as f64);
            }
        }
        "q4vcheck" => {
            // inkcpp q4vcheck <model> <@file|text> [n=64] [t=4]: verify-pass logits vs plain steps on the same greedy tokens
            let g = gguf::Gguf::open(&model)?;
            let arg = args.get(2).context("prompt")?;
            let text = match arg.strip_prefix('@') { Some(f) => std::fs::read_to_string(f)?, None => arg.clone() };
            let n: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(64);
            let t: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(4);
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let mut e = q4gpu::Q4Gpu::new(&g, 32768, 8)?;
            e.load_hot(&g, e.seq_bytes())?;
            let ids = tk.encode(&text, true);
            let mut sq = e.new_seq()?;
            let mut top = e.prefill(&mut sq, &ids, 5)?;
            let (mut toks, mut steps) = (vec![], vec![]);
            for _ in 0..n {
                let best = top[0].1;
                toks.push(best);
                top = e.step(&mut sq, best, 5)?;
                steps.push(top.clone());
            }
            let mut sq2 = e.new_seq()?;
            e.prefill(&mut sq2, &ids, 5)?;
            let (mut mism, mut close, mut maxd) = (0, 0, 0f32);
            let mut i = 0;
            while i + t <= n {
                let tv = if std::env::var_os("INKCPP_VCHECK_STEP").is_some() {
                    let mut v = vec![];
                    for &x in &toks[i..i + t] {
                        v.push(e.step(&mut sq2, x, 5)?);
                    }
                    v
                } else {
                    e.verify(&mut sq2, &toks[i..i + t], 5)?
                };
                for j in 0..t {
                    let (a, b) = (&tv[j], &steps[i + j]);
                    let d = (a[0].0 - b.iter().find(|x| x.1 == a[0].1).map_or(f32::NAN, |x| x.0)).abs();
                    maxd = if d.is_nan() { f32::INFINITY } else { maxd.max(d) };
                    if a[0].1 != b[0].1 {
                        mism += 1;
                        if (b[0].0 - b[1].0).abs() < 0.05 { close += 1; }
                        eprintln!("pos {}: verify top {:?} step top {:?}", i + j, &a[..2], &b[..2]);
                    }
                }
                i += t;
            }
            eprintln!("{} positions: {mism} top-1 mismatches ({close} near-ties), max top-1 logit diff {maxd:.4}", i);
        }
        "q4score" => {
            // inkcpp q4score <model> <@file|text>: teacher-forced; per position, JSON [top-5 ids], [their probs]
            let g = gguf::Gguf::open(&model)?;
            let arg = args.get(2).context("prompt")?;
            let text = match arg.strip_prefix('@') { Some(f) => std::fs::read_to_string(f)?, None => arg.clone() };
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let m = qwen4::Qwen4::new(&g)?;
            let ids = tk.encode(&text, true);
            println!("{}", serde_ids(&ids));
            let mut st = m.new_state();
            for &t in &ids {
                let l = m.step(&mut st, t, true).unwrap();
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = l.iter().map(|v| (v - mx).exp()).sum();
                let mut ix: Vec<usize> = (0..l.len()).collect();
                ix.select_nth_unstable_by(5, |&a, &b| l[b].partial_cmp(&l[a]).unwrap());
                let mut top = ix[..5].to_vec();
                top.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap());
                let ps: Vec<String> = top.iter().map(|&k| format!("{:.6}", (l[k] - mx).exp() / z)).collect();
                println!("{:?} [{}]", top, ps.join(","));
            }
        }
        "q4eval" => {
            // inkcpp q4eval <model> <file.json>: {"prefix": str, "items": [{"q": str, "choices": [str], "answer": i}],
            // "nll": [str]}. Prints per item the correct choice's log-prob and margin, and the NLL of each text.
            // INKCPP_LOOP applies (ultracode experiments).
            let g = gguf::Gguf::open(&model)?;
            let f = args.get(2).context("eval file")?;
            let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f)?)?;
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let m = qwen4::Qwen4::new(&g)?;
            let mut base = m.new_state();
            let pre = tk.encode(j["prefix"].as_str().unwrap_or(""), true);
            for &t in &pre {
                m.step(&mut base, t, false);
            }
            let lsm = |l: &[f32]| {
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = l.iter().map(|v| (v - mx).exp()).sum();
                (mx, z.ln())
            };
            let (mut ok, mut n, mut lp_sum) = (0, 0, 0f64);
            for (i, it) in j["items"].as_array().cloned().unwrap_or_default().iter().enumerate() {
                let mut st = base.clone();
                let ids = tk.encode(it["q"].as_str().unwrap(), true);
                let mut l = Vec::new();
                for (k, &t) in ids.iter().enumerate() {
                    if let Some(x) = m.step(&mut st, t, k + 1 == ids.len()) {
                        l = x;
                    }
                }
                let (mx, lz) = lsm(&l);
                let ch: Vec<f32> = it["choices"].as_array().unwrap().iter()
                    .map(|c| { let id = tk.encode(c.as_str().unwrap(), false)[0] as usize; l[id] - mx - lz }).collect();
                let a = it["answer"].as_u64().unwrap() as usize;
                let best_other = ch.iter().enumerate().filter(|(k, _)| *k != a).map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max);
                let right = ch[a] > best_other;
                ok += right as usize;
                n += 1;
                lp_sum += ch[a] as f64;
                println!("item {i}: {} logp {:.3} margin {:.3}", if right { "ok " } else { "BAD" }, ch[a], ch[a] - best_other);
            }
            for (i, t) in j["nll"].as_array().cloned().unwrap_or_default().iter().enumerate() {
                let ids = tk.encode(t.as_str().unwrap(), true);
                let mut st = m.new_state();
                let mut nll = 0f64;
                for w in ids.windows(2) {
                    let l = m.step(&mut st, w[0], true).unwrap();
                    let (mx, lz) = lsm(&l);
                    nll -= (l[w[1] as usize] - mx - lz) as f64;
                }
                println!("nll {i}: {:.4} per token over {} tokens", nll / (ids.len() - 1) as f64, ids.len() - 1);
            }
            println!("RESULT {ok}/{n} correct, mean logp {:.4}", lp_sum / n.max(1) as f64);
        }
        "q4gen" => {
            // inkcpp q4gen <model> <prompt text | @file> [n=8]: Qwen4 CPU reference, greedy; prints the first step's top 5
            let g = gguf::Gguf::open(&model)?;
            let arg = args.get(2).context("prompt")?;
            let text = match arg.strip_prefix('@') { Some(f) => std::fs::read_to_string(f)?, None => arg.clone() };
            let n: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let tk = tokenizer::Tokenizer::from_gguf(&g)?;
            let m = qwen4::Qwen4::new(&g)?;
            let ids = tk.encode(&text, true);
            eprintln!("{} prompt tokens: {:?}", ids.len(), ids);
            let mut st = m.new_state();
            let t0 = std::time::Instant::now();
            let mut logits = None;
            // MTP (INKCPP_MTP=1): feed it the pairs (h_p, x_{p+1}) as the answer key's draft context does, then at
            // every greedy step draft one token ahead and count how often the trunk agrees
            let use_mtp = std::env::var_os("INKCPP_MTP").is_some();
            let mut prev_h: Option<Vec<f32>> = None;
            for (i, &t) in ids.iter().enumerate() {
                if let (true, Some(h)) = (use_mtp, prev_h.take()) {
                    m.mtp_step(&mut st, &h, t, i, false);
                }
                logits = m.step(&mut st, t, i + 1 == ids.len());
                prev_h = Some(st.h.clone());
            }
            let (mut drafted, mut accepted): (Option<u32>, usize) = (None, 0);
            eprintln!("prefill {:.2} s ({:.2} tok/s)", t0.elapsed().as_secs_f64(), ids.len() as f64 / t0.elapsed().as_secs_f64());
            let mut out = Vec::new();
            let t1 = std::time::Instant::now();
            for i in 0..n {
                let l = logits.take().unwrap();
                if i == 0 {
                    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let z: f32 = l.iter().map(|v| (v - mx).exp()).sum();
                    let mut ix: Vec<usize> = (0..l.len()).collect();
                    ix.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap());
                    for &k in &ix[..5] {
                        println!("top {k} {:?} p={:.5} logit={:.4}", tk.decode(&[k as u32]), (l[k] - mx).exp() / z, l[k]);
                    }
                }
                let best = l.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
                out.push(best);
                if drafted == Some(best) {
                    accepted += 1;
                }
                if use_mtp {
                    // the token just chosen sits at position p+1; the MTP drafts p+2 from (h_p, best)
                    let pos = st.toks.len();
                    let h = st.h.clone();
                    let (dl, _) = m.mtp_step(&mut st, &h, best, pos, true);
                    let dl = dl.unwrap();
                    drafted = Some(dl.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32);
                }
                if i + 1 < n {
                    logits = m.step(&mut st, best, true);
                }
            }
            println!("ids {:?}", out);
            if use_mtp {
                println!("mtp drafts accepted {accepted}/{}", n - 1);
            }
            println!("text {:?}", tk.decode(&out));
            eprintln!("decode {:.2} tok/s", (n.max(2) - 1) as f64 / t1.elapsed().as_secs_f64());
        }
        "help" | "-h" | "--help" => {
            println!("inkcpp info [model.gguf] [tensor-filter]   show metadata and tensors");
            println!("inkcpp tokenize <file|-> [model.gguf]      token ids as JSON");
        }
        other => bail!("unknown command {other:?} (try: inkcpp help)"),
    }
    Ok(())
}

fn serde_ids(ids: &[u32]) -> String {
    let mut s = String::with_capacity(ids.len() * 7 + 2);
    s.push('[');
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s += &id.to_string();
    }
    s.push(']');
    s
}
