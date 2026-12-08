"""Element-level check: the values llama-eval-callback prints (first/last 3 per dim) vs inkcpp's full dumps."""
import re, sys, struct, os, itertools
ref_file, dump_dir = sys.argv[1], sys.argv[2]
only = sys.argv[3] if len(sys.argv) > 3 else None
blocks = {}; cur = None
for line in open(ref_file, encoding="utf8", errors="replace"):
    m = re.match(r"common_debug_cb_eval:\s+(\S+) = \((\w+)\).*= \{(\d+), (\d+), (\d+), (\d+)\}\s*$", line)
    if m:
        cur = (m.group(1), [int(m.group(i)) for i in range(3, 7)], []); continue
    if cur is None: continue
    if line.strip().startswith("sum ="):
        blocks.setdefault(cur[0], cur); cur = None; continue
    cur[2].extend(float(v) for v in re.findall(r"-?\d+\.\d+|-?nan|-?inf", line))
def idx(ne): return list(range(ne)) if ne <= 6 else [0, 1, 2, ne - 3, ne - 2, ne - 1]
rows = []
for f in sorted(os.listdir(dump_dir)):
    name = f[:-4]
    if name not in blocks or (only and not re.search(only, name)): continue
    _, ne, vals = blocks[name]
    data = open(os.path.join(dump_dir, f), "rb").read(); ours = struct.unpack(f"<{len(data)//4}f", data)
    pos = [i0 + ne[0]*(i1 + ne[1]*(i2 + ne[2]*i3)) for i3 in idx(ne[3]) for i2 in idx(ne[2]) for i1 in idx(ne[1]) for i0 in idx(ne[0])]
    if len(pos) != len(vals) or max(pos) >= len(ours): rows.append((name, None, None)); continue
    scale = max(abs(v) for v in vals) or 1
    err = max(abs(ours[p] - v) for p, v in zip(pos, vals)) / scale
    rows.append((name, err, scale))
def key(r):
    m = re.search(r"-(\d+)$", r[0]); return (int(m.group(1)) if m else 999, r[0])
for name, err, scale in sorted(rows, key=key):
    print(f"{name:<22} " + ("layout?" if err is None else f"max err {err:.2e} of |max| {scale:.3g}" + ("   <--" if err > 1e-2 else "")))
