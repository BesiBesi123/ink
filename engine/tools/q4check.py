"""Teacher-forced check of the Qwen4 CPU reference against llama-server (the answer key) on the same model.
For every prefix of the prompt: does the top-1 token agree, and how far apart are the top-1 probabilities?
usage: q4check.py <model first split> <prompt file> [port=18670]"""
import json, math, subprocess, sys, urllib.request, pathlib

model, prompt = sys.argv[1], sys.argv[2]
port = int(sys.argv[3]) if len(sys.argv) > 3 else 18670
exe = pathlib.Path(__file__).parent.parent / "target" / "release" / "inkcpp.exe"
r = subprocess.run([str(exe), "q4score", model, "@" + prompt], capture_output=True, text=True, check=True)
lines = r.stdout.strip().splitlines()
ids = json.loads(lines[0])
mine = []
for ln in lines[1:]:
    a, b = ln.split("] [")
    mine.append((json.loads(a + "]"), json.loads("[" + b)))

agree, dps, kls = 0, [], []
for i in range(len(ids)):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
        json.dumps({"prompt": ids[:i + 1], "n_predict": 1, "temperature": 0, "n_probs": 5, "cache_prompt": True}).encode(),
        {"Content-Type": "application/json"})
    ref = json.load(urllib.request.urlopen(req, timeout=120))["completion_probabilities"][0]["top_logprobs"]
    rid = [t["id"] for t in ref]
    rp = [math.exp(t["logprob"]) for t in ref]
    mid, mp = mine[i]
    ok = mid[0] == rid[0]
    agree += ok
    # probability my engine gives the reference's top token (if in my top 5)
    p_mine_of_ref = mp[mid.index(rid[0])] if rid[0] in mid else 0.0
    dps.append(abs(p_mine_of_ref - rp[0]))
    flag = "" if ok else "  <-- differs"
    print(f"{i:3d} ref {rid[0]:6d} p={rp[0]:.4f} | mine {mid[0]:6d} p={mp[0]:.4f} (ref tok {p_mine_of_ref:.4f}){flag}")
print(f"top-1 agreement {agree}/{len(ids)}; mean |dp(ref top-1)| {sum(dps)/len(dps):.4f}, max {max(dps):.4f}")
