"""Token-exact check: inkcpp tokenize vs llama-server /tokenize (same model) over tests/corpus/*.
usage: tokcheck.py [port] [model gguf (first split file)]"""
import json, subprocess, sys, urllib.request, pathlib
port = int(sys.argv[1]) if len(sys.argv) > 1 else 18610
exe = pathlib.Path(__file__).parent.parent / "target" / "release" / "inkcpp.exe"
model = sys.argv[2] if len(sys.argv) > 2 else None
ok = True
for f in sorted((pathlib.Path(__file__).parent.parent / "tests" / "corpus").iterdir()):
    text = f.read_bytes().decode("utf-8")  # exact bytes (read_text would rewrite CRLF line ends)
    req =urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", json.dumps({"content": text, "add_special": False, "parse_special": True}).encode(), {"Content-Type": "application/json"})
    ref = json.load(urllib.request.urlopen(req, timeout=120))["tokens"]
    r = subprocess.run([str(exe), "tokenize", str(f)] + ([model] if model else []), capture_output=True, text=True)
    if r.returncode:
        print(f"{f.name}: inkcpp failed: {r.stderr.strip()[-300:]}"); ok = False; continue
    mine = json.loads(r.stdout)
    if mine == ref:
        print(f"{f.name}: OK ({len(ref)} tokens) · {r.stderr.strip()}")
    else:
        ok = False
        i = next((k for k in range(min(len(mine), len(ref))) if mine[k] != ref[k]), min(len(mine), len(ref)))
        print(f"{f.name}: MISMATCH at token {i}: ours {mine[i:i+8]} ref {ref[i:i+8]} (lengths {len(mine)} vs {len(ref)})")
sys.exit(0 if ok else 1)
