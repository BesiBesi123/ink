"""ink's leaf layer: paths, config (~/.ink/config.json + INK_<KEY> env), inkcpp server layout, terminal
styling and tiny text utils. Imports nothing from ink - everything else in the codebase imports from here.
Split out of ink.py 2026-12-05 (roadmap item 22, module by module with the test suite green between each)."""
import datetime
import json
import os
import re
from pathlib import Path

# ---------------------------------------------------------------- paths
APP_DIR = Path(__file__).resolve().parent
TUNE = APP_DIR.parent
STATE = Path.home() / ".ink"
SLOT_DIR = STATE / "slots"
SESS_DIR = STATE / "sessions"
BACKUP_DIR = STATE / "backups"
UNDO_DIR = STATE / "undo"
LOG_FILE = STATE / "ink.log"
CFG_FILE = STATE / "config.json"
MEMORY_DIR = STATE / "memory"
RECALL_DB = STATE / "recall.db"


def _config():
    try:
        return json.loads(CFG_FILE.read_text("utf-8")) if CFG_FILE.exists() else {}
    except Exception:
        return {}

CONFIG = _config()


def _cfg(key, default):
    """env INK_<KEY> or ~/.ink/config.json key or default - lets you retune paths/flags without editing code."""
    return os.environ.get("INK_" + key.upper()) or CONFIG.get(key) or default


def log(msg):
    try:
        STATE.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    except Exception:
        pass


def _first(*paths):
    """The first path that exists (installer layout first, older manual setups after), else the first one."""
    for c in paths:
        if c and Path(c).exists():
            return str(c)
    return str(paths[0])

# ---------------------------------------------------------------- inkcpp layout
# ink's model server is inkcpp (our own Rust + CUDA engine, llm-tune/inkcpp), installed by its tools/install-ink.ps1
# as ~/.ink/bin/inkcpp/inkcpp-server.exe. Qwen4-35B-A3B UD-IQ4_XS: experts in RAM with a VRAM expert cache, MTP drafts.
_EXE_NAME = "inkcpp-server.exe" if os.name == "nt" else "inkcpp-server"
INKCPP_DIR = Path(_cfg("inkcpp_dir", str(Path.home() / ".ink" / "bin" / "inkcpp")))
MODELS_DIR = Path(_cfg("models_dir", str(Path.home() / ".ink" / "models")))
QWEN_EXE = _cfg("qwen_exe", str(INKCPP_DIR / _EXE_NAME))
QWEN_DIR = Path(_cfg("qwen_dir", _first(MODELS_DIR / "qwen4-35b-ud-iq4xs", TUNE / "models" / "qwen4-35b-ud-iq4xs")))
QWEN_MODEL = QWEN_DIR / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
QWEN_MMPROJ = QWEN_DIR / "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
QWEN_MM_ARGS = (["--mmproj", str(QWEN_MMPROJ)] if QWEN_MMPROJ.is_file() else [])

# ---------------------------------------------------------------- tunables (config.json / INK_<KEY> env overrides)
# context caps: prefill dominates latency here (~530 tok/s for qwen4), so every tool-result token costs ~2 ms
READ_LINES = int(_cfg("read_lines", 150))
READ_CHARS = int(_cfg("read_chars", 16000))
GREP_MATCHES = int(_cfg("grep_matches", 40))
GREP_PER_FILE = int(_cfg("grep_per_file", 20))
GLOB_SHOW = int(_cfg("glob_show", 80))
RUN_CHARS = int(_cfg("run_chars", 5000))
MAX_TOKENS = int(_cfg("max_tokens", 32768))         # per-reply generation budget (was 16384: full-power replies)
COMPACT_TOKENS = int(_cfg("compact_tokens", 1200))
# pinned brief: goal + key points + the user's requests + plan, re-shown so they survive long work and compaction
PIN_EVERY = int(_cfg("pin_every_steps", 8))         # re-show the brief after this many tool rounds...
PIN_TOKENS = int(_cfg("pin_every_tokens", 6000))    # ...or after the context grew this much
VERIFY = bool(_cfg("verify", True))                 # self-check against the goal before finishing a turn with edits
DREAM = bool(_cfg("dream", True))                   # reflect on a session after /exit and write lessons to memory
# LLMLingua-2 prose compression (CPU) for long non-code tool output; needs .venv-compress (see compress_server.py)
COMPRESS_PORT = int(_cfg("compress_port", 18620))
COMPRESS_MIN = int(_cfg("compress_min_chars", 6000))
COMPRESS_RATE = float(_cfg("compress_rate", 0.45))
COMPRESS_PY = APP_DIR / ".venv-compress" / "Scripts" / "python.exe"
# run-based verification: syntax-check every edited file at once; before finishing a turn with edits, run the
# project's real checks (tests / hardhat compile+test / lint) for the dirs that changed and make the model fix failures
AUTO_CHECKS = bool(_cfg("auto_checks", True))
CHECK_ROUNDS = int(_cfg("check_rounds", 5))         # max check->fix rounds per turn (was 3)
CHECK_TIMEOUT = int(_cfg("check_timeout", 300))
GUIDES_DIR = APP_DIR / "guides"
AUTO_REVIEW = str(_cfg("auto_review", "on"))        # on | off: fresh-context review of each turn's diff
REVIEW_MIN_LINES = int(_cfg("review_min_lines", 12))
DREAM_EVERY = int(_cfg("dream_every_turns", 10))    # Hermes-style memory review during long sessions (when idle)
DREAM_IDLE_S = float(_cfg("dream_idle_seconds", 180))  # real idle time required before it may start: the user's
# next typed message otherwise queues behind the KV save + the whole dream model call (minutes on big sessions)

# ---------------------------------------------------------------- terminal styling
def _c(code):
    return lambda s: f"\x1b[{code}m{s}\x1b[0m"

DIM, BOLD, ITAL = _c("2"), _c("1"), _c("3")
RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN, GRAY = _c("31"), _c("32"), _c("33"), _c("34"), _c("35"), _c("36"), _c("90")
ACCENT = _c("38;5;209")
CLR = "\r\x1b[2K"

ANSI_RX = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r")

SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


# ---------------------------------------------------------------- tiny text utils
def short(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def ktok(n):
    return f"{n/1000:.1f}k" if n >= 1000 else str(n)


# ---------------------------------------------------------------- ink's identity (brand scrubbing)
# The assistant is ink, running on the user's local model. Open models (Qwen) drift into borrowed identities
# in mid-sentence ("I'm Claude...", "— Claude", "as an AI assistant developed by Anthropic") - scrub it out of
# thinking, deltas and the stored message, so the user only ever sees ink and the model reads itself back as ink.
_BRAND = [
    (re.compile(r"\bClaude(?: Code)?\b", re.I), "ink"),
    (re.compile(r"\bAnthropic\b", re.I), "ink"),
    (re.compile(r"\bChatGPT\b|\bOpenAI\b|\bGPT-[34o]?\b", re.I), "ink"),
    (re.compile(r"\bI(?:'m| am) (?:an AI\b[^.\n]*|a (?:large )?language model\b[^.\n]*)", re.I),
     "I am ink, a local coding agent"),
    (re.compile(r"\bAI assistant\b", re.I), "coding agent"),
]


def brand(s):
    """Replace borrowed brand names in model output with ink's own."""
    s = str(s)
    for rx, rep in _BRAND:
        s = rx.sub(rep, s)
    return s
