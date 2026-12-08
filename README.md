# ink

A local coding agent for your terminal that runs entirely on your own PC. **ink is built for 8 GB RTX 40-series
cards** (RTX 4060, 4060 Ti 8 GB and similar, with 32 GB of system RAM): it was developed and tuned on an RTX 4060
8 GB, and every part of it - the model choice, the memory layout, its own inference engine - is shaped around
fitting a 35B model into 8 GB of VRAM.
No cloud, no API keys, no Claude/OpenAI: one open model, wrapped in a harness that does the hard parts a small model
can't do alone.

| Qwen4 35B-A3B UD-IQ4_XS (RTX 4060 8 GB, Ryzen 7 5700X3D, 32 GB DDR4) | Reads | Writes | Context |
|---|---|---|---|
| **inkcpp** - ink's own engine (`engine/`) | ~1,370 tok/s | ~50 tok/s | 131k |
| patched llama.cpp (the installer's default) | ~530 tok/s | ~25-33 tok/s | 131k |

Reads = prompt processing (measured on a 30k-token prompt), writes = generation (ink's real prompts, ink's sampling).
One model, one mode: `/fast`, `/smart`, `/qwen` and `/model` all land on it (kept for old muscle memory). Ink has
vision (mmproj), thinking, tool use.

What's in this repo:

| Folder | What |
|---|---|
| `.` | ink itself: the agent harness (Python) and the terminal UI (`tui/`, Node) |
| `engine/` | **inkcpp**, a Rust + CUDA inference engine for Qwen4 35B-A3B on 8 GB RTX 40-series cards (see below) |
| `ink-rs/` | a Rust port of the ink harness (work in progress) |
| `llama/` | the patched llama.cpp build the installer downloads |

## Install (Windows + NVIDIA)

```powershell
git clone https://github.com/BesiBesi123/ink
cd ink
powershell -ExecutionPolicy Bypass -File install.ps1
```

The installer checks your GPU, RAM, Python 3.11+ and Node 20+ (offers to install them with winget), then downloads:

| What | Where | Size |
|---|---|---|
| ink's llama.cpp build (upstream + patches, CUDA 12.4) | `~/.ink/bin/llama` | ~0.6 GB |
| Qwen4 35B-A3B UD-IQ4_XS (2 shards + mmproj) | `~/.ink/models` | ~30 GB |
| terminal UI packages | `tui/node_modules` | small |

and puts an `ink` command on your PATH. Downloads resume if interrupted - just run the installer again.
Then, in any project folder:

```
ink
```

The first start tunes the memory layout for your card (which expert layers go on the GPU, context size) and
remembers it in `~/.ink/fit.json`.

## What the harness does

ink is built around one idea: **things that are easy for a big model are hard for a small one, so the harness does
them** - structure, checking, memory, and getting unstuck.

- **Work loop for every task** - orient (repo map on the first prompt), plan (goal, key points, small testable
  steps), build one step, run it, mark it done. Marking a step done runs the project's checks; a failing step goes
  back to "doing". Plan mode switches to building by itself once a self-critique says the plan is solid.
- **Checks after every edit** - syntax for JS/TS/HTML/JSON/Python/Solidity, `tsc --noEmit` for TypeScript, LSP-lite
  diagnostics (wrong imports/exports, renamed functions, missing events), project tests/lint auto-detected.
- **Loop breakers** - same test failing 3x: a guided diagnosis (code vs expected value vs assumptions); 5x: a fresh
  local debugger agent with a clean context investigates and hands back the root cause; 6 edits to one file without a
  passing check: stop and diagnose; 30 min on one plan step: re-plan; cut-off replies are never half-executed.
- **Independent review** - after a turn with edits, a reviewer agent reads only the diff.
- **Context that stays fast** - only the latest thinking is sent back, compaction at 120k tokens keeps the KV cache,
  sessions and caches are saved to disk (resuming a big session takes seconds).
- **Standards** - playbooks (engineering standard, new-project blueprint, modern stack, UI, backend/realtime, testing,
  delivery, games, web3/Solidity, real-money games, TypeScript) are matched to each request and their top rules are put
  in front of the model.
- **Safety** - pushes, deploys, publishing and writes outside your user folder always ask; `git push` runs a secret
  scan first. Hooks in the Claude Code format (`~/.ink/settings.json`).
- **Terminal UI** - Node + Ink: tool cards, diffs, collapsible thinking, `/` commands, `@file`, `!shell`, `#memory`,
  `&subagent`, type while it works to queue or steer, `/stop`.

Live trace of every session in `~/.ink/trace/` (`python ink_watch.py` prints a digest).

## inkcpp: the engine for 8 GB RTX 40-series cards (`engine/`)

A from-scratch Rust + CUDA engine that runs only Qwen4 35B-A3B, built because a general engine leaves speed on the
table when the model is 4x bigger than the card. It serves a llama-server compatible HTTP API, so ink drives it as
its model server. What it does for an 8 GB RTX 40-series card:

- **Experts in RAM, the hot ones in VRAM** - the routed experts live in system RAM; a VRAM cache keeps the
  most-used ones per layer and follows the text as it is written. CPU and GPU run each token's experts side by side.
- **GPU prompt processing** - long prompts stream every layer's experts through VRAM in big batches (~1,370 tok/s
  on a 30k-token prompt), with the CPU taking the experts that don't fit.
- **Speculative decoding with Qwen's MTP layer** - the model's own multi-token-prediction head drafts 1-3 tokens
  ahead (chained, depth chosen per step by measured speed); one batched pass checks them, and the output
  distribution stays exactly the model's.
- **Small, fast kernels** - int8 KV cache, Qwen sparse attention (only the top 2048 past tokens per step), CUDA
  graphs per layer segment, register-tiled matvecs for 1-4 tokens.

### Building and installing the engine

What you need:

- an NVIDIA **RTX 40-series card with 8 GB** of VRAM (the kernels are compiled for `sm_89`, the RTX 40 series) and
  **32 GB of system RAM**
- an NVIDIA driver with CUDA 12.8 support (driver 570 or newer)
- Windows 10/11

Steps (PowerShell):

1. **Install ink first** (see [Install](#install-windows--nvidia) above). It downloads the Qwen4 model the engine runs.

2. **Install the build tools** (once):

   ```powershell
   winget install Rustlang.Rustup
   winget install Nvidia.CUDA
   winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive"
   ```

   That is Rust (stable, MSVC toolchain), the CUDA Toolkit (12.8 or newer) and the Visual Studio 2022 C++ Build
   Tools. Open a new PowerShell afterwards so the new `PATH` and `CUDA_PATH` are picked up.

3. **Build the engine** (the first build compiles the CUDA kernels with `nvcc` and takes a few minutes):

   ```powershell
   cd ink\engine
   cargo build --release
   ```

   The result is `engine\target\release\inkcpp.exe`.

4. **Make ink use it**:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\install-ink.ps1
   ```

   This copies the engine to `~/.ink/bin/inkcpp/` and points ink's `qwen_exe` setting in `~/.ink/config.json` at it.
   It stops a running ink model server so the new engine is used; ink starts it again on demand.

5. **Start ink** as usual (`ink`). To go back to llama.cpp: `powershell -File tools\install-ink.ps1 -Revert`.

If the build cannot find `nvcc`, set `CUDA_PATH` to your CUDA Toolkit folder (e.g.
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8`). If it cannot find the C++ compiler, run the build from
"Developer PowerShell for VS 2022". After pulling a new version, repeat steps 3 and 4.

Switches (environment variables): `INKCPP_NOSPEC=1` turns speculative decoding off, `INKCPP_DRAFT=n` caps the draft
depth (default 3). Design notes: `engine/DESIGN.md`.

## ink-rs (`ink-rs/`)

A Rust port of the harness (agent loop, tools, checks, LSP-lite, code mode, Telegram, playtest). Work in progress:
the Python version above is the one ink runs. `cargo build --release` in `ink-rs/`.

## llama.cpp

Release builds come from `.github/workflows/build-llama.yml`: upstream llama.cpp at `llama/LLAMA_COMMIT` plus the
patches in `llama/patches` (see `llama/README.md` - the main one fixes prompt processing for looped-layer MoE
models on 8 GB cards, llama.cpp issue #32910).

## Tests

```
python -m pytest tests/ -q     # 122 tests: safety gating, core logic, hooks, checkpoints
```

## Configuration

`~/.ink/config.json` - any key, e.g. `{"default_model": "fast", "fast_compact_tokens": 120000, "escalate": "local"}`.
Model and llama paths: `fast_model`, `smart_model`, `fast_exe`, `smart_exe`, `models_dir`, `llama_dir`.

## License

MIT (see LICENSE), including `engine/` and `ink-rs/`. Models and llama.cpp keep their own licenses.
