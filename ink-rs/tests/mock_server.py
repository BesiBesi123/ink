"""Fake OpenAI-compatible model server for ink-rs tests: replays scripted replies (SSE), records requests.
usage: mock_server.py PORT SCRIPT.json LOG.jsonl  - SCRIPT: list of replies, each {"think", "text", "calls": [[name, args]]}"""
import json, sys, http.server, threading
PORT, SCRIPT, LOG = int(sys.argv[1]), json.load(open(sys.argv[2], encoding="utf8")), sys.argv[3]
lock, idx = threading.Lock(), [0]

class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.startswith("/slots/"):
            open(LOG, "a", encoding="utf8").write(json.dumps({"slot": self.path, "file": body.get("filename")}) + "\n")
            b = json.dumps({"id_slot": 0, "n_saved": 1, "n_restored": 1}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            return
        with lock:
            i = idx[0]; idx[0] += 1
            open(LOG, "a", encoding="utf8").write(json.dumps({"i": i, "effort": body.get("chat_template_kwargs", {}).get("reasoning_effort"),
                "n_msgs": len(body["messages"]), "tools": len(body.get("tools") or []), "last": body["messages"][-1], "ink_loop": body.get("ink_loop")}) + "\n")
        r = SCRIPT[i] if i < len(SCRIPT) else {"text": "NO_ISSUES"}
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        def ev(o):
            d = ("data: " + json.dumps(o) + "\n\n").encode()
            self.wfile.write(b"%x\r\n" % len(d) + d + b"\r\n"); self.wfile.flush()
        ev({"prompt_progress": {"processed": 10, "total": 10, "cache": 0}})
        if r.get("think"): ev({"choices": [{"delta": {"reasoning_content": r["think"]}}]})
        for w in (r.get("text") or "").split(" "):
            if w: ev({"choices": [{"delta": {"content": w + " "}}]})
        for k, (name, args) in enumerate(r.get("calls") or []):
            ev({"choices": [{"delta": {"tool_calls": [{"index": k, "id": f"c{i}_{k}", "function": {"name": name, "arguments": json.dumps(args)}}]}}]})
        ev({"choices": [{"delta": {}, "finish_reason": "tool_calls" if r.get("calls") else "stop"}],
            "usage": {"prompt_tokens": 3000 + 100 * i, "completion_tokens": 50}, "timings": {"cache_n": 900, "predicted_per_second": 50.0, "prompt_per_second": 1300.0}})
        d = b"data: [DONE]\n\n"; self.wfile.write(b"%x\r\n" % len(d) + d + b"\r\n0\r\n\r\n"); self.wfile.flush()

http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
