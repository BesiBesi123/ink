"""Compare inkcpp's INKCPP_DUMP lines with llama-eval-callback's dump (sum per named tensor, in order)."""
import re, sys
ref = {}
name = None
for line in open(sys.argv[1], encoding="utf8", errors="replace"):
    m = re.match(r"common_debug_cb_eval:\s+(\S+) = ", line)
    if m: name = m.group(1); continue
    m = re.match(r"\s+sum = (\S+)", line)
    if m and name: ref.setdefault(name, []).append(float(m.group(1))); name = None
worst = 0; first_bad = None; n = 0
for line in open(sys.argv[2], encoding="utf8", errors="replace"):
    m = re.match(r"DUMP (\S+) sum=(\S+) first=(.*)", line)
    if not m: continue
    nm, s = m.group(1), float(m.group(2))
    if nm not in ref: print(f"{nm:<22} ours {s:14.4f}   (no reference)"); continue
    r = min(ref[nm], key=lambda v: abs(v - s))
    err = abs(s - r) / max(abs(r), 1.0)
    n += 1
    flag = "" if err < 2e-2 else "   <-- DIFF"
    if flag and first_bad is None: first_bad = nm
    if flag or "l_out" in nm or nm.startswith("result"): print(f"{nm:<22} ours {s:14.4f} ref {r:14.4f} rel {err:.2e}{flag}")
print(f"{n} tensors compared; first divergence: {first_bad}")
