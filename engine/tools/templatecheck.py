"""Compare the server's native Qwen4 chat template (/apply-template) with the GGUF's Jinja template rendered by jinja2
the way Hugging Face does (trim_blocks, lstrip_blocks, tojson = json.dumps(ensure_ascii=False), {% generation %}).
usage: <python with jinja2> templatecheck.py <template.jinja> [port]"""
import json, sys, urllib.request
import jinja2, jinja2.sandbox, jinja2.ext
from jinja2.ext import Extension
from jinja2 import nodes

tpl_path = sys.argv[1]
port = int(sys.argv[2]) if len(sys.argv) > 2 else 18671


class Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


def raise_exception(m):
    raise jinja2.exceptions.TemplateError(m)


env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["raise_exception"] = raise_exception
tpl = env.from_string(open(tpl_path, encoding="utf-8").read())

tools = [{"type": "function", "function": {"name": "shell", "description": "Run a command — returns stdout.",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer", "default": 30}}, "required": ["command"]}}},
         {"type": "function", "function": {"name": "edit", "description": "Replace text in a file.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}, "count": {"type": "number"}}}}}]
call_a = {"id": "call_a", "type": "function", "function": {"name": "shell", "arguments": json.dumps({"command": "ls -la", "timeout": 10})}}
call_b = {"id": "call_b", "type": "function", "function": {"name": "edit", "arguments": json.dumps({"path": "src/ü.rs", "old": "fn a() {}\n", "new": "fn a() -> i32 { 1 }", "count": 1.5})}}
cases = {
    "plain": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi there — ünïcode ✓"}],
    "tools+history": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]},
        {"role": "assistant", "content": "Let me look.", "reasoning_content": "  thinking...\n", "tool_calls": [call_a, call_b]},
        {"role": "tool", "tool_call_id": "call_b", "content": "edited"},
        {"role": "tool", "tool_call_id": "call_a", "content": "a.txt\nb.txt"},
        {"role": "assistant", "content": "Done.\n", "reasoning_content": "ok"},
        {"role": "user", "content": "thanks"},
    ],
    "unresolved tool ids": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [call_a]},
        {"role": "tool", "tool_call_id": "zzz", "content": "second"},
        {"role": "tool", "tool_call_id": "call_a", "content": "first"},
    ],
    "developer role": [{"role": "developer", "content": "dev"}, {"role": "user", "content": "u"}],
}


def jinja_render(msgs, tools, effort):
    m2 = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}} for c in m["tool_calls"]]
        m2.append(m)
    return tpl.render(messages=m2, tools=tools, add_generation_prompt=True, reasoning_effort=effort)


def server_render(msgs, tools, effort):
    body = {"messages": msgs, "tools": tools, "chat_template_kwargs": {"reasoning_effort": effort}}
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/apply-template", json.dumps(body).encode(), {"Content-Type": "application/json"}))
    return json.load(r)["prompt"]


bad = 0
for name, msgs in cases.items():
    for t in (None, tools):
        for effort in ("high", "low", "off", "xhigh"):
            want = jinja_render(msgs, t, effort)
            got = server_render(msgs, t, effort)
            if want != got:
                bad += 1
                i = next((k for k in range(min(len(want), len(got))) if want[k] != got[k]), min(len(want), len(got)))
                print(f"MISMATCH {name} tools={t is not None} effort={effort} at {i}:\n  jinja : {want[max(0, i - 60):i + 80]!r}\n  server: {got[max(0, i - 60):i + 80]!r}")
print("ALL MATCH" if not bad else f"{bad} mismatches")
