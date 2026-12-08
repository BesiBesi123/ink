"""Layer-by-layer check of the Qwen4 CPU reference against llama-eval-callback's dump (the answer key).
usage: q4layers.py <eval-callback output> <INKCPP_DUMP file>
Compares, per layer and token, the first/last 3 values of: the attention-mix input, the mixer output, the ffn-mix
input, the MoE output and the residual streams after the layer. Prints the worst relative error per tensor."""
import re, sys
from collections import defaultdict

def parse_ecb(path):
    """name -> list of occurrences; each = {token index: [rows of 6 floats]}. The dump elides middle tokens
    ("...," lines) once there are more than 6: the first 3 and the last 3 are kept."""
    out = defaultdict(list)
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    i = 0
    hdr = re.compile(r"common_debug_cb_eval:\s+(.+?) = \(f32\).*= \{(\d+), (\d+), (\d+), (\d+)\}")
    num = re.compile(r"-?\d+\.\d+(?:e[-+]?\d+)?|nan|inf")
    while i < len(lines):
        m = hdr.match(lines[i])
        i += 1
        if not m:
            continue
        name, ne = m.group(1), [int(m.group(k)) for k in range(2, 6)]
        items = []  # ('R', nums) | ('E',) | ('B',)
        while i < len(lines) and not lines[i].startswith("common_debug_cb_eval"):
            ln = lines[i].strip()
            if ln.startswith("[") and "..." in ln:
                items.append(("R", [float(x) for x in num.findall(ln.replace("...", " "))]))
            elif ln.startswith("...,"):
                items.append(("E",))
            elif ln.startswith("]"):
                items.append(("B",))
            i += 1
        if ne[0] < 7 or not any(t[0] == "R" for t in items):
            continue
        three_d = ne[2] > 1 or (name.startswith("l_last") and ne[1] > 1)
        n = ne[2] if three_d else ne[1]
        units, cur, elided_at = [], [], None
        for it in items:
            if it[0] == "R":
                if three_d:
                    cur.append(it[1])
                else:
                    units.append([it[1]])
            elif it[0] == "E" and not (three_d and cur):  # inside a block it elides rows, not tokens
                elided_at = len(units)
            elif it[0] == "B" and three_d and cur:
                units.append(cur)
                cur = []
        if elided_at is None:
            idx = list(range(n - len(units), n)) if len(units) < n else list(range(len(units)))
        else:
            after = len(units) - elided_at
            idx = list(range(elided_at)) + list(range(n - after, n))
        out[name].append(dict(zip(idx, units)))
    return out

def parse_mine(path):
    d = defaultdict(lambda: defaultdict(list))
    for ln in open(path):
        p = ln.split()
        d[p[0]][int(p[1])].append([float(x) for x in p[2:]])
    return d

ecb, mine = parse_ecb(sys.argv[1]), parse_mine(sys.argv[2])
n_tok = max(t for v in mine.values() for t in v) + 1
nl = max(int(k.split("-")[1]) for k in mine if k.startswith("l_last")) + 1

def ref(name, occ=0):
    v = ecb.get(name)
    return v[occ] if v and len(v) > occ else None

def cmp(label, r, m):
    """r: ref {tok: rows} (cropped layers keep the last token), m: mine {tok: rows}. Worst error vs row scale."""
    if r is None:
        return f"{label}: (no ref)"
    worst = 0.0
    off = n_tok - 1 - max(r) if len(r) == 1 else 0
    for ti, rt in r.items():
        for rr, mr in zip(rt, m[ti + off]):
            scale = max(1e-2, max(abs(x) for x in rr))
            worst = max(worst, max(abs(a - b) for a, b in zip(rr, mr)) / scale)
    return f"{label} {worst:7.4f}"

for il in range(nl):
    mixer = "linear_attn_out" if ref(f"linear_attn_out-{il}") else "attn_output"
    cols = [
        cmp("attn_in", ref(f"hc_mixed-{il}", 0), mine[f"hc_mixed_attn-{il}"]),
        cmp("mixer", ref(f"{mixer}-{il}"), mine[f"mixer_out-{il}"]),
        cmp("ffn_in", ref(f"hc_mixed-{il}", 1), mine[f"hc_mixed_ffn-{il}"]),
        cmp("ffn", ref(f"ffn_out-{il}", len(ecb.get(f'ffn_out-{il}', [])) - 1), mine[f"ffn_out-{il}"]),
        cmp("res", ref(f"l_last-{il}"), mine[f"l_last-{il}"]),
    ]
    print(f"layer {il:2d} {'GDN ' if mixer.startswith('linear') else 'QSA '} " + " | ".join(cols))
print(cmp("result_norm", ref("result_norm"), mine["result_norm"]))
