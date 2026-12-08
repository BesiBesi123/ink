"""Check Inkcpp's reference dequantisers against gguf-py (llama.cpp's Python reader, a separate implementation).
For one tensor of every quantised type in the model (both split files), dequantise rows 0 and a middle row with
both and report the largest absolute difference.
usage: <python with numpy> tools/dequant_check.py <first split file> [inkcpp.exe]"""
import subprocess, sys, os, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'build', 'llama.cpp', 'gguf-py'))
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

first = sys.argv[1]
exe = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', 'target', 'release', 'inkcpp.exe')
m = re.match(r'(.*)-00001-of-(\d+)\.gguf$', first)
files = [f'{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf' for i in range(1, int(m.group(2)) + 1)] if m else [first]

picked = {}
for f in files:
    for t in GGUFReader(f).tensors:
        name = t.tensor_type.name
        if name in ('F32', 'F16', 'BF16') or name in picked:
            continue
        picked[name] = t
ok = True
for name, t in sorted(picked.items()):
    cols = int(t.shape[0])
    rows = int(np.prod(t.shape[1:])) if len(t.shape) > 1 else 1
    raw = np.asarray(t.data).reshape(rows, -1)  # bytes per row
    for row in sorted({0, rows // 2}):
        ref = dequantize(raw[row:row + 1], t.tensor_type).reshape(-1)[:cols]
        out = subprocess.run([exe, 'dequant', first, t.name, str(row), str(cols)], capture_output=True, text=True)
        if out.returncode:
            print(f'{name:7s} {t.name}: inkcpp failed: {out.stderr.strip()[:200]}')
            ok = False
            continue
        got = np.array([float(x) for x in out.stdout.split()], dtype=np.float32)
        diff = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float('inf')
        scale = float(np.max(np.abs(ref))) or 1.0
        good = diff <= 1e-6 * scale + 1e-12
        ok &= good
        print(f'{name:7s} {t.name:42s} row {row:>9}: {cols} values, max |diff| {diff:.3g} (max |x| {scale:.3g}) {"OK" if good else "MISMATCH"}')
print('ALL OK' if ok else 'FAILURES')
sys.exit(0 if ok else 1)
