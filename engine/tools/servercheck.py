"""Talk to an OpenAI-style server the way INK does (streaming, tools, return_progress, usage) and print what comes back.
usage: servercheck.py [port] [prompt]"""
import http.client, json, sys, time

port = int(sys.argv[1]) if len(sys.argv) > 1 else 18671
prompt = sys.argv[2] if len(sys.argv) > 2 else "List the files in the current directory, then tell me which one is the largest."
tools = [
    {"type": "function", "function": {"name": "shell", "description": "Run a shell command and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "the command"},
                                                      "timeout": {"type": "integer", "description": "seconds"}},
                    "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]
messages = [{"role": "system", "content": "You are a coding agent. Use the tools when you need to look at the machine."},
            {"role": "user", "content": prompt}]


def run(messages, label):
    body = {"model": "local", "messages": messages, "stream": True, "stream_options": {"include_usage": True},
            "return_progress": True, "max_tokens": 600, "parallel_tool_calls": True,
            "chat_template_kwargs": {"reasoning_effort": "high"}, "tools": tools}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = c.getresponse()
    assert r.status == 200, (r.status, r.read()[:300])
    reasoning, content, calls, prog, fin, tm, usage = [], [], {}, 0, None, None, None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        d = line[5:].strip()
        if d == "[DONE]":
            break
        j = json.loads(d)
        if "prompt_progress" in j:
            prog += 1
        if j.get("timings"):
            tm = j["timings"]
        if j.get("usage"):
            usage = j["usage"]
        for ch in j.get("choices") or []:
            dl = ch.get("delta") or {}
            if dl.get("reasoning_content"):
                reasoning.append(dl["reasoning_content"])
            if dl.get("content"):
                content.append(dl["content"])
            for tc in dl.get("tool_calls") or []:
                s = calls.setdefault(tc["index"], {"id": tc.get("id"), "name": "", "args": ""})
                s["name"] += (tc.get("function") or {}).get("name") or ""
                s["args"] += (tc.get("function") or {}).get("arguments") or ""
            if ch.get("finish_reason"):
                fin = ch["finish_reason"]
    print(f"== {label}: {time.time() - t0:.1f}s, finish={fin}, progress events={prog}, usage={usage}")
    print(f"   timings: {json.dumps(tm)}")
    print("   reasoning:", "".join(reasoning)[:400].replace("\n", " | "))
    print("   content:", "".join(content)[:400].replace("\n", " | "))
    for i, s in sorted(calls.items()):
        print(f"   tool_call {i}: {s['name']}({s['args']}) id={s['id']}")
        json.loads(s["args"])
    return "".join(reasoning), "".join(content), calls


reasoning, content, calls = run(messages, "turn 1")
if calls:
    asst = {"role": "assistant", "content": content, "reasoning_content": reasoning,
            "tool_calls": [{"id": s["id"], "type": "function", "function": {"name": s["name"], "arguments": s["args"]}} for _, s in sorted(calls.items())]}
    tool_msgs = [{"role": "tool", "tool_call_id": s["id"], "content": "README.md  12 KB\nmain.py  48 KB\nnotes.txt  3 KB"} for _, s in sorted(calls.items())]
    run(messages + [asst] + tool_msgs, "turn 2 (tool results; should reuse the cache)")
