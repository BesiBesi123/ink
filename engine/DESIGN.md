# Inkcpp — our own inference engine, in Rust

One model, one machine, done properly: **Inkling 2 Mini (Prime)** on an **RTX 4060 8 GB + Ryzen 7 5700X3D (96 MB L3)
+ 32 GB DDR4-3200**. llama.cpp runs 100+ architectures on every backend; Inkcpp runs one architecture on one box, and
spends everything that generality costs on this model's hot paths.

Host code (loader, scheduler, caches, server, sampler, tokenizer, CPU kernels) is Rust. GPU kernels are CUDA C
compiled by `nvcc` from `build.rs` and launched from Rust (`cudarc`), the way candle and mistral.rs do it.

## The model (from the GGUF, `tools/gguf_dump.py`)
| | |
|---|---|
| layers | 24 physical; looped core 6-17 runs **3 passes** -> 48 layer visits per token |
| width | n_embd 2304, 24 heads / 8 KV heads x 128, no RoPE |
| attention | SWA 1024 (5 of 6 layers) + full attention every 6th; relative-position bias (16 x 1024) with per-query sinks, qk/rel clipping, log-scaled positions on full layers, sigmoid output gate |
| convolutions | causal short conv (4 taps) on K, V, attention out and FFN out; input-dependent taps on full layers |
| residuals | block attention residuals: learned queries mix earlier block outputs (block 6) |
| loop | controllers (rank 64) gate a message from the previous pass into Q/K/V/FFN inputs |
| MoE | 128 experts, 8 active, sigmoid router + bias, SiTU activation (beta 4 / linear 25), weights scale 8 |
| weights | experts NVFP4 (20 layers) / Q8_0 (4 layers), attention Q8_0, small projections BF16/F32; vocab 200k |

## Where the time goes (measured on llama.cpp, 2026-12-03)
- Per token: 8 experts x 48 visits ~= **1.72 GB** of expert weights; with layers 6-9 on the GPU, **~1.29 GB/token comes
  from DDR4**. At ~42 GB/s real bandwidth that caps decode near **~30 tok/s**. llama.cpp (patched) does **15**.
- Prefill (Claude Code's 15k-token system prompt): patched **197 tok/s**, official **93**.

## Targets (each milestone must beat the previous number on `bench`, or it does not merge)
| | llama.cpp patched | Inkcpp target |
|---|---|---|
| decode | 15 tok/s | **25+** |
| prefill | 197 tok/s | **300+** |
| new Claude Code conversation (15k prompt, cached prefix) | 80 s | **< 5 s** |

## How Inkcpp gets there (ideas llama.cpp cannot use because it is generic)
1. **Bandwidth-bound CPU expert kernel.** NVFP4 x Q8 activations, AVX2, one pass over each expert's bytes, all 8 experts
   of a layer streamed in parallel across 16 threads; measure GB/s against the DDR4 ceiling.
2. **Hot-expert VRAM cache.** Route statistics decide which *experts* (not whole layers) live in VRAM; the looped core
   reuses its experts across 3 passes, so a hot core expert saves 3 reads per token.
3. **CPU/GPU overlap.** GPU runs attention/conv/router of the next visit while the CPU finishes expert matmuls.
4. **Agent-aware prompt cache.** Checkpoints at message boundaries (SWA layers need them), saved to disk per prefix
   hash: a new Claude Code / INK Code conversation restores its 15k-token prefix instead of recomputing it.
5. **Loop self-speculation** (research): draft with fewer core passes, verify k tokens in one batched pass.

## Correctness first
Every op is checked against llama.cpp: dump per-layer activations with the patched build (`GGML_SCHED` eval callback)
for fixed prompts, compare with Inkcpp's (max relative error per tensor), then compare final logits / greedy tokens.

## Milestones
- M0 GGUF loader (mmap, metadata, tensor table) + `inkcpp info` - verified against `tools/gguf_dump.py`.
- M1 Tokenizer (GPT-2 BPE, `inkling2` pre-tokenizer) - token-exact vs llama.cpp `/tokenize` on a corpus.
- M2 CPU reference forward (slow, f32) - logits match llama.cpp within tolerance. **Done 2026-12-03:** greedy 20-token
  continuations identical to llama-server on 3 prompts (text, code, chat template with control tokens). Per-tensor
  check (`tools/elemcmp.py` vs `llama-eval-callback`): with `INKCPP_EMULATE=1` (ggml's q8_0/bf16 activation rounding)
  layers 0-6 agree to ~0.1%; deeper, Inkcpp stays inside llama.cpp's own spread (llama f16-FA vs llama f32 differ by
  up to 9% at layer 7, Inkcpp vs llama <= 7.8%). Final logits 1.1% vs llama-vs-llama 0.86%.
- M3 CUDA kernels for attention/conv/dense; CPU NVFP4 expert kernel; hybrid placement - correct, then fast.
- M4 Server: OpenAI + Anthropic `/v1/messages` (streaming, tools), prompt cache + checkpoints. Drop-in for
  `claude --inkling2` and INK Code.
- M5 Speed work (ideas 1-5), each benchmarked.

---

# Part 2 — Qwen4-35B-A3B (UD-IQ4_XS), the model ink runs now (2026-12-06)

Same machine, new model. Measured on llama.cpp b12977 as ink starts it (`-ngl 99 --n-cpu-moe 99 --load-mode none`,
MTP draft 2, q8 KV, 131k ctx): **30-32 tok/s decode**, MTP accepts ~57 %. Facts from the measurements:
- thread count does not matter (-t 6 .. 16 all 31 tok/s) while all 16 hardware threads show 100 % CPU: spin-waiting;
- page-file traffic during decode is ~0 (the 8 GB llama-server has paged out is the cold n-gram table);
- a 24 % smaller expert format (GSQ-RCO IQ3_XXS) was *slower* (26.7): per-weight decode cost on the CPU matters;
- per decode step (1 token + 2 MTP drafts) the experts read are ~1.2 GB; 8 GB VRAM is ~7 GB full without any experts.

## The model (GGUF `qwen4exp`)
| | |
|---|---|
| layers | 41 (40 + 1 extra QSA layer at the end) + 1 MTP block |
| width | n_embd 2048, **4 hyper-connection streams** (hc 4, low rank 256): residual is [2048 x 4], mixed before the token mixer and before the MoE of every layer; no output_norm (the final HC mixer carries it) |
| token mixer | **Gated DeltaNet** on 30 layers (16 k-heads, 32 v-heads, state 128, conv 4, inner 4096); **Qwen Sparse Attention** on layers 3,7,..,39,40: 16 q / 2 kv heads x 256, M-RoPE (sections 11/11/10, base 1e7, 64 dims), indexer (4 heads x 128) picks top-2048 of keys pooled in blocks of 4 |
| MoE | 256 experts, 8 active, expert FFN 512, shared expert 512 |
| PLE | n-gram hash embeddings (3-gram, 8 heads per n-gram -> 16 heads x 128) gathered from a 160M x 128 table (11.5 GB, IQ4_NL, mmapped), short conv 4, into layer 1 |
| weights | experts IQ4_XS (23) / Q4_K / Q5_K mix, dense Q8_0 / Q6_K / BF16, vocab 248k (`qwen4` pre-tokenizer) |

## Plan: from the ground up, for this box, Qwen4 and INK Code
No llama.cpp in the runtime. llama.cpp is used only as an answer key: same prompt in, compare activations and greedy
tokens, so we know Inkcpp computes Qwen4 correctly. The design follows this machine, not ggml.

Design decisions (this box only):
- **Placement.** VRAM (8 GB): every dense weight (HC mixers, DeltaNet, QSA, shared experts, router, head; ~2.5 GB),
  the KV/state caches, and as many *hot experts* as fit (chosen from routing statistics, not by layer). DDR4: the
  other experts, repacked at load. The n-gram table stays mmapped (one 128-wide row per head per token).
- **One step = 1 token + 2 MTP drafts.** Every expert touched in a step is read once for all 3 tokens.
- **CPU experts:** our own AVX2 kernels for exactly the formats in this file (IQ4_XS, Q4_K, Q5_K), rows repacked
  for Zen 3, gate|up|SiLU|down fused per expert; 8 threads pinned to the single CCD, parked between layers; work
  ordered to reuse the 96 MB L3.
- **GPU/CPU overlap.** The router for layer L+1 can't run before layer L's MoE is done, but the shared expert, the HC
  mix and the next token's work can: CUDA graphs per layer segment, the CPU result copied back over pinned memory.
- **Agent-shaped cache.** Prompt checkpoints at message boundaries (DeltaNet/QSA state per checkpoint), saved per
  prefix hash, so a new INK Code / Claude Code conversation restores its system prompt instead of recomputing it.

Milestones (each one tested; speed milestones must beat the previous number on `bench_req.json` or they don't merge):
- **Q1 load + tokenize.** GGUF splits (2 files), every tensor type in this model, `inkcpp info`; the `qwen4`
  pre-tokenizer + BPE, token-exact against the reference on a corpus.
- **Q2 CPU reference forward.** Embedding, PLE n-gram hashing + conv, hyper-connections, Gated DeltaNet, QSA with the
  indexer, MoE, MTP head, in plain f32 Rust. Per-layer activations and greedy tokens match the answer key.
- **Q3 hybrid engine.** CUDA kernels for the dense path, the CPU expert engine, the placement above. Correct, then fast.
- **Q4 speed.** Hot-expert VRAM cache, MTP batch reads, overlap, L3 ordering, each benchmarked.
- **Q5 server.** OpenAI + Anthropic `/v1/messages` (streaming, tools) with the agent-shaped cache: drop-in for INK Code.

Honest scale: Q1 is days, Q2 the biggest (the four new layer types), Q3-Q4 the speed. Progress is reported with numbers.
