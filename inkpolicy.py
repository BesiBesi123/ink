"""ink's policy layer: what the shell is allowed to do, what is refused even in auto mode, and the trigger
tables for inlining expert briefs into a request. Pure data + pure functions - no state, no I/O, no imports
from ink (only stdlib). Split out of ink.py 2026-12-05 (roadmap item 22; the split went leaf-first with the
test suite green between each slice)."""
import re

# ---------------------------------------------------------------- read/write detection for shell commands
_SRC = r"[\w./\\*-]+\.(py|pyi|js|jsx|ts|tsx|mjs|cjs|json|md|txt|toml|ya?ml|ini|cfg|html|css|scss|c|h|cc|cpp|hpp|rs|go|java|kt|cs|rb|php|sh|ps1|sql|vue|svelte|lua|swift)\b"
SHELL_WRITE = re.compile(r"(cat|echo|printf|tee)\b[^|]*(>>?|\btee\b)\s*['\"]?" + _SRC + r"|<<-?\s*['\"]?\w+['\"]?[^\n]*\n[\s\S]*(open\(|write)|"
                         r"\bsed\s+(-\w*\s+)*-i|\bperl\s+-[\w]*i|python3?\s+-c\s+.*(open\(|\.write)|>\s*['\"]?" + _SRC + r"\s*<<")
SHELL_READ = re.compile(r"(^|&&|;|\|\||\n)\s*(cat|head|tail|less|more|type)\s+(-\S+\s+)*['\"]?" + _SRC + r"['\"]?(\s+['\"]?" + _SRC + r"['\"]?)*\s*($|&&|;|\n|2>)")
SHELL_EDIT = re.compile(r"\b(sed|gsed)\s+(-[a-zA-Z]*i|--in-place)|\bperl\s+-[a-zA-Z]*i|"
                        r"\b(Set-Content|Add-Content|Out-File)\b[^|]*\.(js|mjs|ts|tsx|jsx|py|sol|html|css|json)\b")
SCRATCH = re.compile(r"^(dbg|debug|tmp|temp|scratch|chk|check_tmp|try|playground|test_tmp)[\w.-]*\.(ts|tsx|js|mjs|cjs|py|txt|json|log)$|"
                     r"^[\w-]*_(tmp|debug|scratch)\.\w+$", re.I)


def shell_misuse(cmd):
    """Steer the model to the dedicated tools (they show diffs, ask permission and keep encodings)."""
    if SHELL_WRITE.search(cmd):
        return ("Error: don't modify files through the shell. Use edit_file for changes (or write_file for new files) "
                "so the user sees a diff. Nothing was run.")
    return None


def shell_read_files(cmd):
    """Files a cat/head/tail command reads: counted as read, so edits after a shell read don't bounce."""
    if not SHELL_READ.search(cmd):
        return []
    return [m.group(0) for m in re.finditer(_SRC, cmd)]


# ---------------------------------------------------------------- safe-command subsets
SAFE_CMD = re.compile(r"^\s*(ls|pwd|cat|head|tail|wc|echo|which|type|file|stat|du|df|tree|rg|grep|find|"
                      r"git (status|diff|log|show|branch|remote|rev-parse|ls-files|blame)|"
                      r"python3? --version|node --version|npm (ls|--version)|dir|Get-ChildItem|Get-Content)\b")
# stricter subset allowed in plan mode: inspection only, no find -exec/-delete, no redirection/pipes
PLAN_SAFE = re.compile(r"^\s*(ls|pwd|cat|head|tail|wc|which|stat|du|df|tree|rg|grep|"
                       r"git (status|diff|log|show|branch|remote|rev-parse|ls-files|blame)|"
                       r"dir|Get-ChildItem|Get-Content)\b")

# ---------------------------------------------------------------- irreversible commands, always refused
DANGER_PATTERNS = [
    (re.compile(r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+/(?:\s|$|\*)"), "recursive delete of /"),
    (re.compile(r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+~(?:\s|$|/(?:\s|$))"), "recursive delete of your home directory"),
    (re.compile(r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+[a-zA-Z]:[\\/](?:\s|$|\*)"), "recursive delete of a drive"),
    (re.compile(r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+/[a-zA-Z]/(?:\s|$|\*)"), "recursive delete of a drive (git-bash path)"),
    (re.compile(r"\bgit\s+clean\s+(?:-\S+\s+)*-\S*f\S*"), "git clean -f deletes uncommitted work irreversibly"),
    (re.compile(r"\bchmod\s+(?:-R\b[^\n]*)?(?:a\+rwx|0?777)\s+(?:/|~)/?(?:\s|$)"), "world-writable permissions on / or home"),
    (re.compile(r"(?<!>)>(?!>)\s*['\"]?~?/?\.?(?:bashrc|zshrc|bash_profile|profile)(?:\s|$|['\"])"), "truncate your shell profile"),
    (re.compile(r"\bRemove-Item\b[^\n]*(?:-Recurse\b|-r\b)[^\n]*['\"]?[a-zA-Z]:[\\/]?(?:\s|$|\*)"), "recursive delete of a drive (PowerShell)"),
    (re.compile(r"\bmkfs(?:\.\w+)?\b"), "filesystem format"),
    (re.compile(r"\b(?:diskpart|fdisk)\b"), "disk partitioning"),
    (re.compile(r"\bformat\s+[a-zA-Z]:"), "drive format"),
    (re.compile(r"\bdd\b[^\n]*\bof\s*=\s*/dev/"), "raw write to a device"),
    (re.compile(r"\bdel\s+(?:/[a-zA-Z]\s+)*[a-zA-Z]:[\\/]?(?:\s|$|\*)", re.I), "delete from a drive root"),
    (re.compile(r"\brd\s+/s\s+/q\s+[a-zA-Z]:[\\/]?(?:\s|$|\*)", re.I), "remove a drive"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"), "fork bomb"),
    (re.compile(r"\b(?:shutdown|reboot)\b", re.I), "power off the machine"),
]


def dangerous_cmd(cmd):
    for rx, why in DANGER_PATTERNS:
        if rx.search(cmd):
            return why
    return None


def norm_run_timeout(timeout, cap=900):
    """Models send run-tool timeouts in seconds (60) or milliseconds (60000, meaning the same minute).
    A value over 1200 was almost certainly milliseconds - without this, one 60000 wedged a turn for hours
    because the kill legitimately 'would fire' 16 h later. The cap bounds even a deliberate big number."""
    t = int(timeout or 120)
    if t > 1200:
        t = max(t // 1000, 1)
    return max(min(t, cap), 3)


# ---------------------------------------------------------------- expert-brief trigger tables
GUIDE_TRIGGERS = [
    ("solidity-security.md", lambda path, text: path.endswith(".sol") or "hardhat" in path),
    ("web3-frontend.md", lambda path, text: bool(re.search(r"from ['\"](wagmi|viem|ethers)", text or ""))),
    ("game-architecture.md", lambda path, text: bool(re.search(r"from ['\"][^'\"]*three|requestAnimationFrame|THREE\.", text or ""))),
    ("typescript.md", lambda path, text: path.endswith((".ts", ".tsx")) and not path.endswith(".d.ts")),
    ("real-money-games.md", lambda path, text: bool(re.search(r"\b(bet|wager|payout|stake|jackpot|cashout|cash.?mode)\b", text or "", re.I))),
]
REQUEST_TRIGGERS = [
    ("game-design.md", re.compile(r"\b(mechanic|game ?feel|juice|gameplay|level design|difficulty|progression|combo|"
                                  r"controls?|fun|player experience|onboarding)", re.I)),
    ("new-project.md", re.compile(r"(\bfrom scratch\b|\bnew\b(?:\s+[\w-]+){0,3}\s+(project|game|app|site|website|dapp)\b|"
                                  r"\b(build|create|make|start|scaffold|set ?up)\b(?:\s+[\w-]+){0,5}\s+"
                                  r"(project|game|app|site|website|dapp|platform|clone|mvp)\b)", re.I)),
    ("stack.md", re.compile(r"(\bfrom scratch\b|\bnew\b(?:\s+[\w-]+){0,3}\s+(project|game|app|site|dapp)\b|\b(which|what) (library|framework|stack)\b|"
                            r"\b(latest|modern|best) (tech|technolog|stack|librar|framework)|\bupgrade\b|\bmigrate\b)", re.I)),
    ("frontend-ui.md", re.compile(r"\b(ui|ux|screen|page|menu|hud|lobby|landing|dashboard|design|restyle|style|css|"
                                  r"layout|responsive|animation|modal|button|theme|frontend|front-end)\b", re.I)),
    ("backend-api.md", re.compile(r"\b(server|api|backend|back-end|websocket|realtime|multiplayer|database|db|endpoint|"
                                  r"auth|login|siwe|ledger|postgres|redis|cash ?mode)\b", re.I)),
    ("testing.md", re.compile(r"\b(tests?|testing|coverage|e2e|playwright|vitest|fuzz|flaky)\b", re.I)),
    ("delivery.md", re.compile(r"\b(deploy|deployment|readme|ci|release|ship|publish|render|vercel|production|docker)\b", re.I)),
    ("real-money-games.md", re.compile(r"\b(casino|blackjack|poker|roulette|slots?|dice|crash game|bet|betting|"
                                       r"wager|cash ?mode|real.money|provably.fair|escrow|jackpot|lottery)", re.I)),
    ("game-economy.md", re.compile(r"\b(economy|tokenomics|emission|apr|apy|reward rate|sink|faucet|inflation|"
                                   r"play.to.earn|p2e|staking reward)", re.I)),
]
