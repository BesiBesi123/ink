//! `inkcpp serve`: an OpenAI-style chat server for INK Code on the Qwen4 hybrid engine, a drop-in for the
//! llama-server INK used to run (same command line, same endpoints and streaming fields INK reads):
//!
//! * GET  /health, /slots, /v1/models
//! * POST /v1/chat/completions (stream or not; reasoning_content, content and tool_calls deltas, usage, timings,
//!   prompt_progress), /slots/0?action=save|restore, /tokenize, /completion (tests)
//!
//! The Qwen4 chat template is rendered natively (src/models' template logic: tool definitions, XML tool calls,
//! thinking blocks, tool-result ordering) and the model's output is parsed back into reasoning, text and tool calls.
//! One sequence is kept between requests: a new prompt reuses the longest cached prefix, rolling the recurrent
//! state back to a checkpoint taken at an earlier prompt end when the prompt diverges inside the cache.

use crate::gguf::Gguf;
use crate::q4gpu::{Checkpoint, Q4Gpu, Seq};
use crate::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

const EOS: [u32; 2] = [248046, 248044]; // <|im_end|>, <|endoftext|>

pub struct Opts {
    pub model: PathBuf,
    pub port: u16,
    pub host: String,
    pub ctx: usize,
    pub slot_dir: Option<PathBuf>,
    pub alias: String,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub threads: usize,
}

impl Opts {
    /// llama-server's command line (the flags INK passes); unknown flags are ignored, with their value if any.
    pub fn parse(args: &[String]) -> Result<Self> {
        let mut o = Opts {
            model: PathBuf::new(),
            port: 8080,
            host: "127.0.0.1".into(),
            ctx: 131072,
            slot_dir: None,
            alias: "local".into(),
            temp: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            threads: 8,
        };
        let flags_without_value = ["--jinja", "--no-webui", "--cont-batching", "--metrics", "--no-mmap", "--mlock", "-fa"];
        let mut i = 0;
        while i < args.len() {
            let a = args[i].as_str();
            let v = args.get(i + 1).cloned().unwrap_or_default();
            let mut take = true;
            match a {
                "-m" | "--model" => o.model = PathBuf::from(&v),
                "--port" => o.port = v.parse()?,
                "--host" => o.host = v.clone(),
                "-c" | "--ctx-size" => o.ctx = v.parse()?,
                "--slot-save-path" => o.slot_dir = Some(PathBuf::from(&v)),
                "--alias" => o.alias = v.clone(),
                "--temp" => o.temp = v.parse()?,
                "--top-k" => o.top_k = v.parse()?,
                "--top-p" => o.top_p = v.parse()?,
                "--min-p" => o.min_p = v.parse()?,
                "-t" | "--threads" => o.threads = v.parse::<usize>()?.clamp(1, 16),
                _ if flags_without_value.contains(&a) => take = false,
                _ if a.starts_with('-') => take = !v.starts_with('-') || v.parse::<f64>().is_ok(),
                _ => take = false,
            }
            // "-fa on" style: -fa takes a value in newer llama-server builds
            if a == "-fa" && (v == "on" || v == "off" || v == "auto") {
                take = true;
            }
            i += if take { 2 } else { 1 };
        }
        if o.model.as_os_str().is_empty() {
            bail!("-m <model.gguf> is required");
        }
        Ok(o)
    }
}

// ------------------------------------------------------------------------------------------------ chat template

/// json.dumps(x, ensure_ascii=False) as Python formats it (", " and ": " separators, key order kept).
pub fn py_json(v: &Value) -> String {
    let mut s = String::new();
    write_py_json(v, &mut s);
    s
}
fn write_py_json(v: &Value, s: &mut String) {
    match v {
        Value::Object(m) => {
            s.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&serde_json::to_string(k).unwrap());
                s.push_str(": ");
                write_py_json(x, s);
            }
            s.push('}');
        }
        Value::Array(a) => {
            s.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                write_py_json(x, s);
            }
            s.push(']');
        }
        Value::Number(n) => {
            // Python prints floats with a dot (1.0); serde keeps the source form, which is what we were given
            s.push_str(&n.to_string());
        }
        _ => s.push_str(&serde_json::to_string(v).unwrap()),
    }
}

fn render_content(c: Option<&Value>) -> String {
    match c {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(m) => match m.get("type").and_then(Value::as_str) {
                        Some("text") => out.push_str(m.get("text").and_then(Value::as_str).unwrap_or("")),
                        // no vision tower in this engine: say so in place of the image
                        Some("image") | Some("image_url") => out.push_str("[image omitted: this model server has no vision input]"),
                        _ => {}
                    },
                    _ => {}
                }
            }
            out
        }
        Some(v) => py_json(v),
    }
}

fn render_reasoning(r: &Value) -> String {
    match r {
        Value::String(s) => s.clone(),
        Value::Array(a) => a
            .iter()
            .map(|x| match x {
                Value::String(s) => s.clone(),
                Value::Object(m) if m.get("type").map_or(true, |t| t.is_null() || t == "text") => m.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
                other => py_json(other),
            })
            .collect(),
        Value::Null => String::new(),
        other => py_json(other),
    }
}

/// The Qwen4 chat template (tokenizer.chat_template of the GGUF), rendered natively.
pub fn render_chat(messages: &[Value], tools: Option<&Vec<Value>>, effort: &str, add_generation_prompt: bool) -> Result<String> {
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            let m = t.as_object().context("tool spec must be an object")?;
            let v = if m.get("type").and_then(Value::as_str) == Some("function") && m.contains_key("function") {
                t.clone()
            } else if let Some(f) = m.get("function") {
                json!({"type": "function", "function": f})
            } else {
                json!({"type": "function", "function": t})
            };
            out.push_str(&py_json(&v));
            out.push('\n');
        }
        out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    out.push_str("<|im_end|>\n");
    // text-only tool-result runs are put in the order of the assistant's tool_call ids when every id resolves
    let mut ordered: Vec<Value> = vec![];
    let mut call_ids: Vec<String> = vec![];
    let mut pending: Vec<(Option<usize>, Value)> = vec![];
    let mut unresolved = false;
    let flush = |pending: &mut Vec<(Option<usize>, Value)>, unresolved: bool, ordered: &mut Vec<Value>| {
        if !unresolved {
            pending.sort_by_key(|p| p.0.unwrap_or(usize::MAX));
        }
        ordered.extend(pending.drain(..).map(|p| p.1));
    };
    for m in messages {
        if m.get("role").and_then(Value::as_str) != Some("tool") {
            flush(&mut pending, unresolved, &mut ordered);
            unresolved = false;
            if m.get("role").and_then(Value::as_str) == Some("assistant") {
                call_ids = m
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(|c| c.get("id").filter(|i| !i.is_null()).map(|i| i.as_str().map(str::to_string).unwrap_or_else(|| i.to_string()))).collect())
                    .unwrap_or_default();
            }
            ordered.push(m.clone());
        } else {
            match m.get("content") {
                Some(Value::Array(parts)) => {
                    if parts.iter().any(|p| !p.is_string() && p.get("type").and_then(Value::as_str) != Some("text")) {
                        unresolved = true;
                    }
                }
                Some(Value::String(_)) | Some(Value::Null) | None => {}
                Some(_) => unresolved = true,
            }
            let cid = m.get("tool_call_id").filter(|v| !v.is_null()).map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()));
            let pos = cid.as_ref().and_then(|c| call_ids.iter().position(|x| x == c));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, m.clone()));
        }
    }
    flush(&mut pending, unresolved, &mut ordered);
    for m in &ordered {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("developer") => "system",
            Some(r) => r,
            None => bail!("message without a role"),
        };
        match role {
            "system" | "user" => {
                out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", render_content(m.get("content"))));
            }
            "assistant" => {
                let reasoning = if let Some(r) = m.get("reasoning_content") {
                    render_reasoning(r).trim().to_string()
                } else if let Some(r) = m.get("reasoning") {
                    render_reasoning(r).trim().to_string()
                } else {
                    String::new()
                };
                let content = render_content(m.get("content")).trim().to_string();
                out.push_str("<|im_start|>assistant\n");
                out.push_str(&format!("<think>{reasoning}</think>{content}"));
                if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                    for c in calls {
                        let (name, args) = match c.get("function") {
                            Some(f) if f.is_object() => (f.get("name").and_then(Value::as_str).unwrap_or(""), f.get("arguments")),
                            _ => (c.get("name").and_then(Value::as_str).unwrap_or(""), c.get("arguments")),
                        };
                        out.push_str(&format!("<tool_call>\n<function={name}>\n"));
                        // OpenAI clients send arguments as a JSON string; the template reads a dict
                        let parsed = match args {
                            Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str::<Value>(s).ok(),
                            Some(v) => Some(v.clone()),
                            None => None,
                        };
                        if let Some(Value::Object(a)) = parsed {
                            for (k, v) in &a {
                                out.push_str(&format!("<parameter={k}>\n"));
                                match v {
                                    Value::String(s) => out.push_str(s),
                                    other => out.push_str(&py_json(other)),
                                }
                                out.push_str("\n</parameter>\n");
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => out.push_str(&format!("<|im_start|>tool\n{}\n<|im_end|>\n", render_content(m.get("content")))),
            r => bail!("unexpected message role {r}"),
        }
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ output parser

#[derive(Debug)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, id: String, name: String, arguments: String },
}

/// Splits the generated text into reasoning (until </think>), content, and <tool_call> blocks.
pub struct OutParser {
    buf: String,
    in_think: bool,
    n_calls: usize,
    tools: Vec<Value>,
    pub any_call: bool,
}

impl OutParser {
    pub fn new(in_think: bool, tools: Vec<Value>) -> Self {
        OutParser { buf: String::new(), in_think, n_calls: 0, tools, any_call: false }
    }

    /// Feed newly generated text; returns the deltas that are certain (text that could still be the start of a
    /// tag is held back).
    pub fn push(&mut self, s: &str, out: &mut Vec<Delta>) {
        self.buf.push_str(s);
        loop {
            if self.in_think {
                if let Some(i) = self.buf.find("</think>") {
                    let r = self.buf[..i].to_string();
                    if !r.is_empty() {
                        out.push(Delta::Reasoning(r));
                    }
                    self.buf.drain(..i + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                let keep = partial_suffix(&self.buf, "</think>");
                let n = self.buf.len() - keep;
                if n > 0 {
                    out.push(Delta::Reasoning(self.buf[..n].to_string()));
                    self.buf.drain(..n);
                }
                return;
            }
            if let Some(i) = self.buf.find("<tool_call>") {
                if i > 0 {
                    out.push(Delta::Content(self.buf[..i].to_string()));
                    self.buf.drain(..i);
                    continue;
                }
                if let Some(j) = self.buf.find("</tool_call>") {
                    let block = self.buf["<tool_call>".len()..j].to_string();
                    self.buf.drain(..j + "</tool_call>".len());
                    if let Some(d) = self.parse_call(&block) {
                        out.push(d);
                    }
                    continue;
                }
                return; // inside a tool call: wait for its end
            }
            let keep = partial_suffix(&self.buf, "<tool_call>");
            let n = self.buf.len() - keep;
            if n > 0 {
                out.push(Delta::Content(self.buf[..n].to_string()));
                self.buf.drain(..n);
            }
            return;
        }
    }

    /// End of generation: whatever is held back goes out as it is (an unclosed tool call is parsed if possible).
    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        let rest = std::mem::take(&mut self.buf);
        if rest.is_empty() {
            return;
        }
        if self.in_think {
            out.push(Delta::Reasoning(rest));
        } else if let Some(b) = rest.strip_prefix("<tool_call>") {
            match self.parse_call(b) {
                Some(d) => out.push(d),
                None => out.push(Delta::Content(rest)),
            }
        } else {
            out.push(Delta::Content(rest));
        }
    }

    fn param_type(&self, func: &str, param: &str) -> Option<String> {
        for t in &self.tools {
            let f = t.get("function").unwrap_or(t);
            if f.get("name").and_then(Value::as_str) == Some(func) {
                let ty = f.get("parameters")?.get("properties")?.get(param)?.get("type")?;
                return Some(match ty {
                    Value::String(s) => s.clone(),
                    Value::Array(a) => a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("|"),
                    _ => String::new(),
                });
            }
        }
        None
    }

    /// "<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>"
    fn parse_call(&mut self, block: &str) -> Option<Delta> {
        let b = block.trim_start();
        let rest = b.strip_prefix("<function=")?;
        let e = rest.find('>')?;
        let name = rest[..e].trim().to_string();
        let mut body = &rest[e + 1..];
        let mut args = Map::new();
        while let Some(p) = body.find("<parameter=") {
            let after = &body[p + "<parameter=".len()..];
            let Some(ge) = after.find('>') else { break };
            let pname = after[..ge].trim().to_string();
            let vstart = &after[ge + 1..];
            let (raw, next) = match vstart.find("</parameter>") {
                Some(end) => (&vstart[..end], &vstart[end + "</parameter>".len()..]),
                None => match vstart.find("<parameter=") {
                    Some(end) => (&vstart[..end], &vstart[end..]),
                    None => (vstart.trim_end_matches("</function>"), ""),
                },
            };
            let mut v = raw;
            if let Some(x) = v.strip_prefix('\n') {
                v = x;
            }
            if let Some(x) = v.strip_suffix('\n') {
                v = x;
            }
            let ty = self.param_type(&name, &pname).unwrap_or_default();
            let val = if ty == "string" || ty.is_empty() && serde_json::from_str::<Value>(v).map(|x| x.is_string()).unwrap_or(true) {
                Value::String(v.to_string())
            } else {
                serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()))
            };
            args.insert(pname, val);
            body = next;
        }
        let index = self.n_calls;
        self.n_calls += 1;
        self.any_call = true;
        Some(Delta::ToolCall { index, id: format!("call_{:08x}{index}", rand_u64() as u32), name, arguments: serde_json::to_string(&Value::Object(args)).unwrap() })
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag` (that text may still become the tag).
fn partial_suffix(s: &str, tag: &str) -> usize {
    for k in (1..tag.len()).rev() {
        if s.len() >= k && s.is_char_boundary(s.len() - k) && tag.starts_with(&s[s.len() - k..]) {
            return k;
        }
    }
    0
}

fn rand_u64() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64);
    h.finish()
}

// ------------------------------------------------------------------------------------------------ sampling

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    state: u64,
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, min_p: f32, seed: Option<u64>) -> Self {
        Sampler { temp, top_k, top_p, min_p, state: seed.unwrap_or_else(rand_u64) | 1 }
    }
    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        ((self.state.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
    /// `top`: (logit, id) sorted by logit, descending.
    pub fn sample(&mut self, top: &[(f32, u32)]) -> u32 {
        if self.temp <= 0.0 || top.len() == 1 {
            return top[0].1;
        }
        let k = if self.top_k == 0 { top.len() } else { self.top_k.min(top.len()) };
        let mx = top[0].0;
        let mut p: Vec<f32> = top[..k].iter().map(|&(l, _)| ((l - mx) / self.temp).exp()).collect();
        let z: f32 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= z);
        // min-p, then top-p
        let pmax = p[0];
        let mut n = p.iter().take_while(|&&v| v >= self.min_p * pmax).count().max(1);
        let mut c = 0.0;
        for (i, v) in p.iter().enumerate().take(n) {
            c += v;
            if c >= self.top_p {
                n = i + 1;
                break;
            }
        }
        let z: f32 = p[..n].iter().sum();
        let mut r = self.next_f32() * z;
        for i in 0..n {
            r -= p[i];
            if r <= 0.0 {
                return top[i].1;
            }
        }
        top[n - 1].1
    }
}

// ------------------------------------------------------------------------------------------------ engine thread

pub enum Job {
    Chat { body: Value, events: Sender<Ev>, cancel: Arc<AtomicBool> },
    Completion { body: Value, events: Sender<Ev>, cancel: Arc<AtomicBool> },
    SaveSlot { path: PathBuf, reply: Sender<Result<usize, String>> },
    RestoreSlot { path: PathBuf, reply: Sender<Result<usize, String>> },
    Tokenize { text: String, special: bool, reply: Sender<Vec<u32>> },
}

pub enum Ev {
    Progress { total: usize, cache: usize, processed: usize, ms: f64 },
    Delta(Delta),
    Text(String),
    Done { finish: &'static str, prompt: usize, cached: usize, gen: usize, prompt_ms: f64, gen_ms: f64 },
    Error(String),
}

struct Engine<'a> {
    e: Q4Gpu<'a>,
    tk: Tokenizer,
    sq: Seq,
    cks: Vec<Checkpoint>,
    o: Arc<Opts>,
    /// plain step or speculative round, by measured payoff (INKCPP_SPEC_ALWAYS=1: always speculate)
    pol: crate::q4gpu::SpecPolicy,
}

impl Engine<'_> {
    /// Make the sequence a prefix of `toks` as cheaply as possible; returns how many tokens are cached.
    fn reuse(&mut self, toks: &[u32]) -> Result<usize> {
        let lcp = self.sq.toks.iter().zip(toks).take_while(|(a, b)| a == b).count();
        if lcp == self.sq.toks.len() {
            return Ok(lcp);
        }
        // the prompt leaves the cache at lcp: roll back to the latest checkpoint at or before it
        self.cks.retain(|c| c.pos <= self.sq.toks.len());
        let best = self.cks.iter().enumerate().filter(|(_, c)| c.pos <= lcp && c.pos > 0).max_by_key(|(_, c)| c.pos).map(|(i, _)| i);
        match best {
            Some(i) => {
                let pos = self.cks[i].pos;
                self.e.restore(&mut self.sq, &self.cks[i])?;
                self.cks.retain(|c| c.pos <= pos);
                Ok(pos)
            }
            None => {
                self.e.reset_seq(&mut self.sq)?;
                self.cks.clear();
                Ok(0)
            }
        }
    }

    fn checkpoint(&mut self) -> Result<()> {
        if self.cks.last().map(|c| c.pos) == Some(self.sq.toks.len()) {
            return Ok(());
        }
        let ck = self.e.checkpoint(&self.sq)?;
        self.cks.push(ck);
        if self.cks.len() > 6 {
            self.cks.remove(0);
        }
        Ok(())
    }

    /// Prefill `toks` (reusing the cache), then sample up to `max` tokens, calling `emit` with each new token.
    #[allow(clippy::too_many_arguments)]
    fn generate(&mut self, toks: &[u32], max: usize, smp: &mut Sampler, events: &Sender<Ev>, cancel: &AtomicBool, progress: bool, mut emit: impl FnMut(&mut Self, u32) -> bool) -> Result<(&'static str, usize, usize, f64, f64)> {
        if toks.len() + 1 > self.e.cap {
            bail!("the request ({} tokens) exceeds the context size ({})", toks.len(), self.e.cap);
        }
        let t0 = std::time::Instant::now();
        let mut cached = self.reuse(toks)?;
        if cached == toks.len() {
            // the whole prompt is cached: re-run its last token for fresh logits
            let ck = self.cks.iter().filter(|c| c.pos < cached).max_by_key(|c| c.pos).map(|c| c.pos);
            match ck {
                Some(p) => {
                    let i = self.cks.iter().position(|c| c.pos == p).unwrap();
                    self.e.restore(&mut self.sq, &self.cks[i])?;
                    cached = p;
                }
                None => {
                    self.e.reset_seq(&mut self.sq)?;
                    self.cks.clear();
                    cached = 0;
                }
            }
        }
        let total = toks.len();
        // the end of the system prompt (tools included) is shared by every request of a session: keep a checkpoint
        // there too, so a request that diverges right after it (a new conversation, a warm-up "hi") reuses it
        let sys_end = toks.iter().position(|&t| t == EOS[0]).map(|i| i + 2).filter(|&e| e < toks.len());
        if let Some(e) = sys_end.filter(|&e| e > cached) {
            let mut cb0 = |_: usize| !cancel.load(Ordering::Relaxed);
            if self.e.prefill_with(&mut self.sq, &toks[cached..e], 0, &mut cb0)?.is_none() {
                return Ok(("cancelled", cached, 0, t0.elapsed().as_secs_f64() * 1e3, 0.0));
            }
            self.checkpoint()?;
        }
        // INK drops the thinking of older assistant replies (it keeps only the latest), so the next request leaves
        // the cache right after the latest reply's <think>: keep a checkpoint there, or every turn re-reads from the
        // system prompt. The generation prompt ends in its own <think>; the one before it is the latest reply's.
        let think = self.tk.encode("<think>", true);
        if think.len() == 1 {
            let opens: Vec<usize> = toks.iter().enumerate().filter(|&(_, &t)| t == think[0]).map(|(i, _)| i + 1).collect();
            if opens.len() >= 2 {
                let m = opens[opens.len() - 2];
                if m > self.sq.toks.len() && m < toks.len() {
                    let from = self.sq.toks.len();
                    let mut cb1 = |_: usize| !cancel.load(Ordering::Relaxed);
                    if self.e.prefill_with(&mut self.sq, &toks[from..m], 0, &mut cb1)?.is_none() {
                        return Ok(("cancelled", cached, 0, t0.elapsed().as_secs_f64() * 1e3, 0.0));
                    }
                    self.checkpoint()?;
                }
            }
        }
        let pre_done = self.sq.toks.len();
        let rest = &toks[pre_done..];
        let mut last_progress = std::time::Instant::now();
        if progress {
            events.send(Ev::Progress { total, cache: cached, processed: cached, ms: 0.0 }).ok();
        }
        let mut cb = |done: usize| {
            if progress && last_progress.elapsed().as_millis() > 250 {
                last_progress = std::time::Instant::now();
                events.send(Ev::Progress { total, cache: cached, processed: pre_done + done, ms: t0.elapsed().as_secs_f64() * 1e3 }).ok();
            }
            !cancel.load(Ordering::Relaxed)
        };
        let k = 40.max(smp.top_k);
        let mut top = match self.e.prefill_with(&mut self.sq, rest, k, &mut cb)? {
            Some(t) => t,
            None => return Ok(("cancelled", cached, 0, t0.elapsed().as_secs_f64() * 1e3, 0.0)),
        };
        if std::env::var_os("INKCPP_TOPLOG").is_some() {
            let mut t5 = top.clone();
            t5.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            eprintln!("toplog prompt {} cached {}: {:?}", toks.len(), cached, &t5[..t5.len().min(5)]);
        }
        // the prompt end is where the next request most likely diverges or continues
        self.checkpoint()?;
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = std::time::Instant::now();
        let mut n = 0;
        // speculative decoding with the MTP draft head (INKCPP_NOSPEC=1 turns it off); the adaptive policy uses
        // it only while it beats plain steps. (Q6d had it off: stale verify graphs after a workspace rebuild.)
        let spec = self.e.has_mtp() && std::env::var_os("INKCPP_NOSPEC").is_none();
        let mut forced: Option<u32> = None;
        let finish = 'gen: loop {
            if cancel.load(Ordering::Relaxed) {
                break "cancelled";
            }
            let tok = match forced.take() {
                Some(z) => z,
                None => smp.sample(&top),
            };
            if EOS.contains(&tok) {
                break "stop";
            }
            if self.sq.toks.len() + 4 >= self.e.cap {
                n += 1;
                emit(self, tok);
                break "length";
            }
            // INKCPP_SPEC_ALWAYS: always the deepest rounds (tests)
            let always = std::env::var_os("INKCPP_SPEC_ALWAYS").is_some();
            let depth = if !spec || n + 2 > max { 0 } else if always { self.pol.max } else { self.pol.depth() };
            if depth > 0 {
                let ts = std::time::Instant::now();
                let r = self.e.spec_round(&mut self.sq, tok, &mut |t| smp.sample(t), k, depth)?;
                self.pol.record(depth, ts.elapsed().as_secs_f64(), r.emitted.len());
                for &e in &r.emitted {
                    if EOS.contains(&e) {
                        break 'gen "stop";
                    }
                    n += 1;
                    if !emit(self, e) {
                        break 'gen "stop";
                    }
                    if n >= max {
                        break 'gen "length";
                    }
                }
                top = r.top;
                forced = r.forced;
            } else {
                n += 1;
                if !emit(self, tok) {
                    break "stop";
                }
                if n >= max {
                    break "length";
                }
                let ts = std::time::Instant::now();
                top = self.e.step(&mut self.sq, tok, k)?;
                self.pol.record_step(ts.elapsed().as_secs_f64());
            }
        };
        Ok((finish, cached, n, prompt_ms, t1.elapsed().as_secs_f64() * 1e3))
    }

    fn chat(&mut self, body: &Value, events: &Sender<Ev>, cancel: &AtomicBool) -> Result<()> {
        let messages = body.get("messages").and_then(Value::as_array).context("messages")?;
        let tools = body.get("tools").and_then(Value::as_array).cloned();
        let kw = body.get("chat_template_kwargs");
        let effort = kw.and_then(|k| k.get("reasoning_effort")).and_then(Value::as_str).or_else(|| body.get("reasoning_effort").and_then(Value::as_str));
        let enable_thinking = kw.and_then(|k| k.get("enable_thinking")).and_then(Value::as_bool);
        let effort = match (enable_thinking, effort) {
            (Some(false), _) => "off",
            (_, Some(e)) if ["xhigh", "high", "low", "off"].contains(&e) => e,
            (_, Some(e)) => bail!("unsupported reasoning_effort {e} (xhigh, high, low, off)"),
            _ => "high",
        }
        .to_string();
        let prompt = render_chat(messages, tools.as_ref(), &effort, true)?;
        let toks = self.tk.encode(&prompt, true);
        if let Ok(dir) = std::env::var("INKCPP_DUMP_REQ") {
            let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();
            std::fs::write(format!("{dir}/req-{n}.json"), serde_json::to_vec_pretty(body).unwrap()).ok();
            std::fs::write(format!("{dir}/req-{n}.prompt.txt"), &prompt).ok();
            let lcp = self.sq.toks.iter().zip(&toks).take_while(|(a, b)| a == b).count();
            std::fs::write(format!("{dir}/req-{n}.cache.txt"), format!("prompt {} seq {} lcp {} checkpoints {:?}
", toks.len(), self.sq.toks.len(), lcp, self.cks.iter().map(|c| c.pos).collect::<Vec<_>>())).ok();
        }
        let max = body.get("max_tokens").or(body.get("max_completion_tokens")).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(usize::MAX);
        let mut smp = self.sampler(body);
        let progress = body.get("return_progress").and_then(Value::as_bool).unwrap_or(false);
        let mut parser = OutParser::new(effort != "off", tools.unwrap_or_default());
        let mut bytes: Vec<u8> = vec![];
        let tk = &self.tk as *const Tokenizer;
        let r = self.generate(&toks, max, &mut smp, events, cancel, progress, |_, tok| {
            // SAFETY: the tokenizer is not touched by generate's mutable use of the engine
            bytes.extend(unsafe { &*tk }.token_bytes(tok));
            let n = valid_utf8_prefix(&bytes);
            if n > 0 {
                let s = String::from_utf8_lossy(&bytes.drain(..n).collect::<Vec<u8>>()).into_owned();
                let mut d = vec![];
                parser.push(&s, &mut d);
                for x in d {
                    if events.send(Ev::Delta(x)).is_err() {
                        return false;
                    }
                }
            }
            true
        })?;
        let mut d = vec![];
        if !bytes.is_empty() {
            parser.push(&String::from_utf8_lossy(&bytes), &mut d);
        }
        parser.finish(&mut d);
        for x in d {
            events.send(Ev::Delta(x)).ok();
        }
        let finish = if parser.any_call && r.0 == "stop" { "tool_calls" } else { r.0 };
        eprintln!(
            "chat: prompt {} (cached {}) in {:.2} s = {:.0} tok/s; {} generated at {:.1} tok/s; {finish}",
            toks.len(),
            r.1,
            r.3 / 1e3,
            (toks.len() - r.1) as f64 / (r.3 / 1e3).max(1e-9),
            r.2,
            r.2 as f64 / (r.4 / 1e3).max(1e-9)
        );
        events.send(Ev::Done { finish, prompt: toks.len(), cached: r.1, gen: r.2, prompt_ms: r.3, gen_ms: r.4 }).ok();
        Ok(())
    }

    fn completion(&mut self, body: &Value, events: &Sender<Ev>, cancel: &AtomicBool) -> Result<()> {
        let toks: Vec<u32> = match body.get("prompt") {
            Some(Value::String(s)) => self.tk.encode(s, true),
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).map(|v| v as u32).collect(),
            _ => bail!("prompt"),
        };
        let max = body.get("n_predict").or(body.get("max_tokens")).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(128);
        let mut smp = self.sampler(body);
        let mut bytes = vec![];
        let tk = &self.tk as *const Tokenizer;
        let r = self.generate(&toks, max, &mut smp, events, cancel, false, |_, tok| {
            bytes.extend(unsafe { &*tk }.token_bytes(tok));
            let n = valid_utf8_prefix(&bytes);
            if n > 0 {
                let s = String::from_utf8_lossy(&bytes.drain(..n).collect::<Vec<u8>>()).into_owned();
                return events.send(Ev::Text(s)).is_ok();
            }
            true
        })?;
        events.send(Ev::Done { finish: r.0, prompt: toks.len(), cached: r.1, gen: r.2, prompt_ms: r.3, gen_ms: r.4 }).ok();
        Ok(())
    }

    fn sampler(&self, body: &Value) -> Sampler {
        let f = |k: &str, d: f32| body.get(k).and_then(Value::as_f64).map(|v| v as f32).unwrap_or(d);
        let top_k = body.get("top_k").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(self.o.top_k).min(40);
        Sampler::new(f("temperature", self.o.temp), top_k, f("top_p", self.o.top_p), f("min_p", self.o.min_p), body.get("seed").and_then(Value::as_u64))
    }
}

fn valid_utf8_prefix(b: &[u8]) -> usize {
    match std::str::from_utf8(b) {
        Ok(_) => b.len(),
        Err(e) => {
            if e.error_len().is_some() {
                b.len() // invalid (not just incomplete): pass through lossily
            } else {
                e.valid_up_to()
            }
        }
    }
}

fn engine_thread(o: Arc<Opts>, jobs: Receiver<Job>, ready: Arc<AtomicBool>) -> Result<()> {
    let g: &'static Gguf = Box::leak(Box::new(Gguf::open(&o.model)?));
    let tk = Tokenizer::from_gguf(g)?;
    let mut e = Q4Gpu::new(g, o.ctx, o.threads)?;
    e.load_hot(g, e.seq_bytes())?;
    let sq = e.new_seq()?;
    // warm the decode graphs with one token so the first request does not pay the capture
    let mut en = Engine { e, tk, sq, cks: vec![], o: o.clone(), pol: Default::default() };
    ready.store(true, Ordering::SeqCst);
    eprintln!("inkcpp: serving {} on {}:{} ({} ctx)", o.alias, o.host, o.port, o.ctx);
    for job in jobs {
        match job {
            Job::Chat { body, events, cancel } => {
                if let Err(err) = en.chat(&body, &events, &cancel) {
                    eprintln!("chat error: {err:#}");
                    events.send(Ev::Error(format!("{err:#}"))).ok();
                }
            }
            Job::Completion { body, events, cancel } => {
                if let Err(err) = en.completion(&body, &events, &cancel) {
                    events.send(Ev::Error(format!("{err:#}"))).ok();
                }
            }
            Job::SaveSlot { path, reply } => {
                // the last few checkpoints travel with the slot (~63 MB each)
                let keep: Vec<&Checkpoint> = en.cks.iter().filter(|c| c.pos < en.sq.toks.len()).rev().take(3).collect();
                reply.send(en.e.save_seq(&en.sq, &keep, &path).map(|_| en.sq.toks.len()).map_err(|e| format!("{e:#}"))).ok();
            }
            Job::RestoreSlot { path, reply } => {
                let r = (|| -> Result<usize> {
                    // load into the existing sequence buffers (a second set would not fit next to the first)
                    let (n, mut cks) = match en.e.load_seq(&mut en.sq, &path) {
                        Ok(r) => r,
                        Err(e) => {
                            en.e.reset_seq(&mut en.sq)?;
                            en.cks.clear();
                            return Err(e);
                        }
                    };
                    cks.sort_by_key(|c| c.pos);
                    en.cks = cks;
                    en.checkpoint()?;
                    Ok(n)
                })();
                reply.send(r.map_err(|e| format!("{e:#}"))).ok();
            }
            Job::Tokenize { text, special, reply } => {
                reply.send(en.tk.encode(&text, special)).ok();
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ HTTP

struct Req {
    method: String,
    path: String,
    query: String,
    body: Vec<u8>,
}

fn read_req(s: &mut BufReader<TcpStream>) -> Result<Option<Req>> {
    let mut line = String::new();
    if s.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut it = line.split_whitespace();
    let method = it.next().unwrap_or("").to_string();
    let target = it.next().unwrap_or("/").to_string();
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target, String::new()),
    };
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        s.read_line(&mut h)?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; len];
    s.read_exact(&mut body)?;
    Ok(Some(Req { method, path, query, body }))
}

fn respond(w: &mut TcpStream, code: u16, body: &Value) -> std::io::Result<()> {
    let b = serde_json::to_vec(body).unwrap();
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    };
    write!(w, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len())?;
    w.write_all(&b)?;
    w.flush()
}

struct Shared {
    jobs: Mutex<Sender<Job>>,
    ready: Arc<AtomicBool>,
    busy: AtomicBool,
    o: Arc<Opts>,
}

fn now_s() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
}

fn handle(sh: Arc<Shared>, stream: TcpStream) -> Result<()> {
    let mut w = stream.try_clone()?;
    let mut r = BufReader::new(stream);
    let Some(req) = read_req(&mut r)? else { return Ok(()) };
    let ready = sh.ready.load(Ordering::SeqCst);
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            if ready {
                respond(&mut w, 200, &json!({"status": "ok"}))?
            } else {
                respond(&mut w, 503, &json!({"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}))?
            }
        }
        ("GET", "/slots") => respond(&mut w, 200, &json!([{"id": 0, "n_ctx": sh.o.ctx, "is_processing": sh.busy.load(Ordering::SeqCst)}]))?,
        ("GET", "/v1/models") | ("GET", "/models") => respond(&mut w, 200, &json!({"object": "list", "data": [{"id": sh.o.alias, "object": "model", "owned_by": "inkcpp"}]}))?,
        _ if !ready => respond(&mut w, 503, &json!({"error": {"code": 503, "message": "Loading model"}}))?,
        ("POST", p) if p.starts_with("/slots/") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap_or(json!({}));
            let action = req.query.split('&').find_map(|kv| kv.strip_prefix("action=")).unwrap_or("");
            let fname = body.get("filename").and_then(Value::as_str).unwrap_or("");
            let Some(dir) = sh.o.slot_dir.clone() else {
                return Ok(respond(&mut w, 400, &json!({"error": {"code": 400, "message": "no --slot-save-path"}}))?);
            };
            if fname.is_empty() || fname.contains("..") || fname.contains('/') || fname.contains('\\') {
                return Ok(respond(&mut w, 400, &json!({"error": {"code": 400, "message": "bad filename"}}))?);
            }
            let path = dir.join(fname);
            let (tx, rx) = channel();
            let job = match action {
                "save" => Job::SaveSlot { path, reply: tx },
                "restore" => Job::RestoreSlot { path, reply: tx },
                _ => return Ok(respond(&mut w, 400, &json!({"error": {"code": 400, "message": "action must be save or restore"}}))?),
            };
            sh.jobs.lock().unwrap().send(job)?;
            match rx.recv()? {
                Ok(n) => respond(&mut w, 200, &json!({"id_slot": 0, "filename": fname, "n_saved": n, "n_restored": n}))?,
                Err(e) => respond(&mut w, 400, &json!({"error": {"code": 400, "message": e}}))?,
            }
        }
        ("POST", "/apply-template") => {
            let body: Value = serde_json::from_slice(&req.body)?;
            let msgs = body.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
            let tools = body.get("tools").and_then(Value::as_array).cloned();
            let effort = body.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")).and_then(Value::as_str).unwrap_or("high").to_string();
            match render_chat(&msgs, tools.as_ref(), &effort, true) {
                Ok(p) => respond(&mut w, 200, &json!({"prompt": p}))?,
                Err(e) => respond(&mut w, 400, &json!({"error": {"code": 400, "message": format!("{e:#}")}}))?,
            }
        }
        ("POST", "/tokenize") => {
            let body: Value = serde_json::from_slice(&req.body)?;
            let (tx, rx) = channel();
            sh.jobs.lock().unwrap().send(Job::Tokenize { text: body.get("content").and_then(Value::as_str).unwrap_or("").to_string(), special: body.get("parse_special").and_then(Value::as_bool).unwrap_or(true), reply: tx })?;
            respond(&mut w, 200, &json!({"tokens": rx.recv()?}))?
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") | ("POST", "/completion") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(b) => b,
                Err(e) => return Ok(respond(&mut w, 400, &json!({"error": {"code": 400, "message": format!("bad json: {e}")}}))?),
            };
            let chat = req.path != "/completion";
            let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
            let (tx, rx) = channel();
            let cancel = Arc::new(AtomicBool::new(false));
            sh.busy.store(true, Ordering::SeqCst);
            let job = if chat { Job::Chat { body: body.clone(), events: tx, cancel: cancel.clone() } } else { Job::Completion { body: body.clone(), events: tx, cancel: cancel.clone() } };
            sh.jobs.lock().unwrap().send(job)?;
            let res = if chat { serve_chat(&mut w, &rx, &body, stream, &sh) } else { serve_completion(&mut w, &rx, &sh) };
            if res.is_err() {
                cancel.store(true, Ordering::Relaxed); // the client went away
            }
            // drain so the engine never blocks on a dead connection
            for _ in rx {}
            sh.busy.store(false, Ordering::SeqCst);
        }
        _ => respond(&mut w, 404, &json!({"error": {"code": 404, "message": "not found"}}))?,
    }
    Ok(())
}

fn timings(prompt: usize, cached: usize, gen: usize, prompt_ms: f64, gen_ms: f64) -> Value {
    let pn = prompt - cached;
    json!({"cache_n": cached, "prompt_n": pn, "prompt_ms": prompt_ms, "prompt_per_second": if prompt_ms > 0.0 { pn as f64 * 1e3 / prompt_ms } else { 0.0 },
           "predicted_n": gen, "predicted_ms": gen_ms, "predicted_per_second": if gen_ms > 0.0 { gen as f64 * 1e3 / gen_ms } else { 0.0 }})
}

fn serve_chat(w: &mut TcpStream, rx: &Receiver<Ev>, body: &Value, stream: bool, sh: &Shared) -> std::io::Result<()> {
    let id = format!("chatcmpl-{:x}", rand_u64());
    let created = now_s();
    let model = sh.o.alias.clone();
    let chunk = |delta: Value, finish: Option<&str>| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    let tool_json = |index: usize, id: &str, name: &str, args: &str| json!({"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": args}});
    if stream {
        write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        let mut send = |v: Value| -> std::io::Result<()> {
            write!(w, "data: {}\n\n", serde_json::to_string(&v).unwrap())?;
            w.flush()
        };
        send(chunk(json!({"role": "assistant", "content": null}), None))?;
        for ev in rx.iter() {
            match ev {
                Ev::Progress { total, cache, processed, ms } => {
                    if body.get("return_progress").and_then(Value::as_bool).unwrap_or(false) {
                        let mut c = chunk(json!({}), None);
                        c["choices"] = json!([]);
                        c["prompt_progress"] = json!({"total": total, "cache": cache, "processed": processed, "time_ms": ms});
                        send(c)?;
                    }
                }
                Ev::Delta(Delta::Reasoning(s)) => send(chunk(json!({"reasoning_content": s}), None))?,
                Ev::Delta(Delta::Content(s)) => send(chunk(json!({"content": s}), None))?,
                Ev::Delta(Delta::ToolCall { index, id: cid, name, arguments }) => send(chunk(json!({"tool_calls": [tool_json(index, &cid, &name, &arguments)]}), None))?,
                Ev::Text(_) => {}
                Ev::Done { finish, prompt, cached, gen, prompt_ms, gen_ms } => {
                    let f = if finish == "cancelled" { "stop" } else { finish };
                    let mut c = chunk(json!({}), Some(f));
                    c["timings"] = timings(prompt, cached, gen, prompt_ms, gen_ms);
                    if body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false) {
                        c["usage"] = json!({"prompt_tokens": prompt, "completion_tokens": gen, "total_tokens": prompt + gen});
                    }
                    send(c)?;
                }
                Ev::Error(e) => send(json!({"error": {"code": 500, "message": e}}))?,
            }
        }
        write!(w, "data: [DONE]\n\n")?;
        w.flush()
    } else {
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), vec![]);
        let mut fin = json!({});
        for ev in rx.iter() {
            match ev {
                Ev::Delta(Delta::Reasoning(s)) => reasoning.push_str(&s),
                Ev::Delta(Delta::Content(s)) => content.push_str(&s),
                Ev::Delta(Delta::ToolCall { index, id, name, arguments }) => calls.push(tool_json(index, &id, &name, &arguments)),
                Ev::Done { finish, prompt, cached, gen, prompt_ms, gen_ms } => {
                    fin = json!({"finish": if finish == "cancelled" { "stop" } else { finish }, "usage": {"prompt_tokens": prompt, "completion_tokens": gen, "total_tokens": prompt + gen}, "timings": timings(prompt, cached, gen, prompt_ms, gen_ms)});
                }
                Ev::Error(e) => return respond(w, 500, &json!({"error": {"code": 500, "message": e}})),
                _ => {}
            }
        }
        let mut msg = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            msg["tool_calls"] = json!(calls);
        }
        respond(w, 200, &json!({"id": id, "object": "chat.completion", "created": created, "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": fin["finish"]}], "usage": fin["usage"], "timings": fin["timings"]}))
    }
}

fn serve_completion(w: &mut TcpStream, rx: &Receiver<Ev>, _sh: &Shared) -> std::io::Result<()> {
    let mut text = String::new();
    let mut fin = json!({});
    for ev in rx.iter() {
        match ev {
            Ev::Text(s) => text.push_str(&s),
            Ev::Done { prompt, cached, gen, prompt_ms, gen_ms, .. } => fin = timings(prompt, cached, gen, prompt_ms, gen_ms),
            Ev::Error(e) => return respond(w, 500, &json!({"error": {"code": 500, "message": e}})),
            _ => {}
        }
    }
    respond(w, 200, &json!({"content": text, "timings": fin}))
}

pub fn serve(args: &[String]) -> Result<()> {
    let o = Arc::new(Opts::parse(args)?);
    let listener = TcpListener::bind((o.host.as_str(), o.port)).with_context(|| format!("bind {}:{}", o.host, o.port))?;
    let (tx, rx) = channel();
    let ready = Arc::new(AtomicBool::new(false));
    let sh = Arc::new(Shared { jobs: Mutex::new(tx), ready: ready.clone(), busy: AtomicBool::new(false), o: o.clone() });
    let oe = o.clone();
    std::thread::Builder::new().name("engine".into()).stack_size(64 << 20).spawn(move || {
        if let Err(e) = engine_thread(oe, rx, ready) {
            eprintln!("inkcpp: engine failed: {e:#}");
            std::process::exit(1);
        }
    })?;
    eprintln!("inkcpp: listening on {}:{} (loading the model)", o.host, o.port);
    for conn in listener.incoming() {
        let Ok(conn) = conn else { continue };
        let sh = sh.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle(sh, conn) {
                eprintln!("connection: {e:#}");
            }
        });
    }
    Ok(())
}
