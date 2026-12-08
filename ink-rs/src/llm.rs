//! The model client: OpenAI-style chat completions streamed (SSE) from the local inkcpp / llama-server.
//! A small HTTP/1.1 client over a raw socket, so an interrupt can shut the socket down at once - the server sees
//! the connection drop and stops generating (no thread left blocked on a read).
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub prompt: u64,
    pub cached: u64,
    pub gen: u64,
    pub tps: f64,
    pub pps: f64,
    pub secs: f64,
    pub finish: String,
}

pub enum Delta<'a> {
    Progress(u64, u64),
    Thinking(&'a str),
    Text(&'a str),
    ToolArgs(&'a str, usize),
}

pub struct Http {
    pub port: u16,
}

impl Http {
    fn connect(&self, timeout: Duration) -> Result<TcpStream> {
        let s = TcpStream::connect_timeout(&format!("127.0.0.1:{}", self.port).parse()?, Duration::from_secs(5))?;
        s.set_read_timeout(Some(timeout))?;
        s.set_nodelay(true)?;
        Ok(s)
    }

    fn send(&self, s: &mut TcpStream, method: &str, path: &str, body: &[u8]) -> Result<()> {
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            body.len()
        );
        s.write_all(head.as_bytes())?;
        s.write_all(body)?;
        Ok(())
    }

    /// Plain request: (status, body).
    pub fn request(&self, method: &str, path: &str, body: Option<&Value>, timeout: Duration) -> Result<(u16, String)> {
        let mut s = self.connect(timeout)?;
        let b = body.map(|v| v.to_string()).unwrap_or_default();
        self.send(&mut s, method, path, b.as_bytes())?;
        let mut r = BufReader::new(s);
        let (status, chunked, len) = read_head(&mut r)?;
        let mut out = Vec::new();
        if chunked {
            let mut c = Chunked::new(r);
            c.read_to_end(&mut out)?;
        } else if let Some(n) = len {
            out.resize(n, 0);
            r.read_exact(&mut out)?;
        } else {
            r.read_to_end(&mut out)?;
        }
        Ok((status, String::from_utf8_lossy(&out).into_owned()))
    }

    pub fn health(&self) -> bool {
        self.request("GET", "/health", None, Duration::from_secs(3))
            .map(|(st, b)| st == 200 && b.contains("ok"))
            .unwrap_or(false)
    }

    /// One streamed chat completion. `on` gets every delta; `stop` cancels (socket shut down, Err("interrupted")).
    pub fn chat(&self, body: &Value, stop: &AtomicBool, mut on: impl FnMut(Delta)) -> Result<(Value, Stats)> {
        let mut s = self.connect(Duration::from_secs(3600))?;
        let killer = s.try_clone()?;
        self.send(&mut s, "POST", "/v1/chat/completions", body.to_string().as_bytes())?;
        let (tx, rx) = mpsc::channel::<Result<String>>();
        std::thread::spawn(move || {
            let mut r = BufReader::new(s);
            let res = (|| -> Result<()> {
                let (status, chunked, _) = read_head(&mut r)?;
                if status != 200 {
                    let mut b = String::new();
                    let _ = if chunked { Chunked::new(r).read_to_string(&mut b) } else { r.read_to_string(&mut b) };
                    bail!("HTTP {status}: {}", b.chars().take(500).collect::<String>());
                }
                let mut lines: Box<dyn BufRead> = if chunked { Box::new(BufReader::new(Chunked::new(r))) } else { Box::new(r) };
                let mut line = String::new();
                loop {
                    line.clear();
                    if lines.read_line(&mut line)? == 0 {
                        return Ok(());
                    }
                    let l = line.trim();
                    if let Some(d) = l.strip_prefix("data:") {
                        let d = d.trim();
                        if d == "[DONE]" {
                            return Ok(());
                        }
                        if tx.send(Ok(d.to_string())).is_err() {
                            return Ok(());
                        }
                    } else if l.starts_with("error:") || l.starts_with("{\"error") {
                        bail!("{l}");
                    }
                }
            })();
            if let Err(e) = res {
                let _ = tx.send(Err(e));
            }
        });

        let t0 = Instant::now();
        let mut st = Stats::default();
        let (mut content, mut reasoning) = (String::new(), String::new());
        let mut calls: Vec<(String, String, String)> = Vec::new(); // id, name, args
        loop {
            if stop.load(Ordering::Relaxed) {
                let _ = killer.shutdown(Shutdown::Both);
                bail!("interrupted");
            }
            let item = match rx.recv_timeout(Duration::from_millis(80)) {
                Ok(x) => x,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let j: Value = match item {
                Ok(d) => serde_json::from_str(&d).unwrap_or(Value::Null),
                Err(e) => return Err(e),
            };
            if let Some(pp) = j.get("prompt_progress") {
                let g = |k: &str| pp.get(k).and_then(Value::as_u64).unwrap_or(0);
                on(Delta::Progress(g("processed").saturating_sub(g("cache")), g("total").saturating_sub(g("cache"))));
            }
            if let Some(u) = j.get("usage").filter(|u| u.is_object()) {
                st.prompt = u["prompt_tokens"].as_u64().unwrap_or(0);
                st.gen = u["completion_tokens"].as_u64().unwrap_or(0);
            }
            if let Some(tm) = j.get("timings").filter(|u| u.is_object()) {
                st.cached = tm["cache_n"].as_u64().unwrap_or(0);
                st.tps = tm["predicted_per_second"].as_f64().unwrap_or(0.0);
                st.pps = tm["prompt_per_second"].as_f64().unwrap_or(0.0);
            }
            for ch in j.get("choices").and_then(Value::as_array).into_iter().flatten() {
                let d = &ch["delta"];
                if let Some(r) = d["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
                    reasoning.push_str(r);
                    on(Delta::Thinking(r));
                }
                if let Some(c) = d["content"].as_str().filter(|s| !s.is_empty()) {
                    if content.trim().is_empty() {
                        content.clear();
                        let c = c.trim_start();
                        if !c.is_empty() {
                            content.push_str(c);
                            on(Delta::Text(c));
                        }
                    } else {
                        content.push_str(c);
                        on(Delta::Text(c));
                    }
                }
                for tc in d["tool_calls"].as_array().into_iter().flatten() {
                    let i = tc["index"].as_u64().unwrap_or(0) as usize;
                    while calls.len() <= i {
                        calls.push(Default::default());
                    }
                    let c = &mut calls[i];
                    if let Some(id) = tc["id"].as_str().filter(|s| !s.is_empty()) {
                        c.0 = id.into();
                    }
                    c.1.push_str(tc["function"]["name"].as_str().unwrap_or(""));
                    c.2.push_str(tc["function"]["arguments"].as_str().unwrap_or(""));
                    on(Delta::ToolArgs(&c.1, c.2.len()));
                }
                if let Some(f) = ch["finish_reason"].as_str() {
                    st.finish = f.into();
                }
            }
        }
        st.secs = t0.elapsed().as_secs_f64();
        let mut msg = json!({"role": "assistant", "content": content.trim()});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            let now = chrono::Local::now().timestamp_millis();
            msg["tool_calls"] = calls
                .iter()
                .enumerate()
                .map(|(k, (id, name, args))| {
                    json!({"id": if id.is_empty() { format!("call_{k}_{now}") } else { id.clone() }, "type": "function",
                           "function": {"name": name, "arguments": if args.is_empty() { "{}" } else { args }}})
                })
                .collect();
        }
        Ok((msg, st))
    }
}

fn read_head(r: &mut impl BufRead) -> Result<(u16, bool, Option<usize>)> {
    let mut line = String::new();
    r.read_line(&mut line)?;
    let status: u16 = line.split_whitespace().nth(1).context("bad HTTP status line")?.parse()?;
    let (mut chunked, mut len) = (false, None);
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        let l = line.to_ascii_lowercase();
        if l.starts_with("transfer-encoding:") && l.contains("chunked") {
            chunked = true;
        }
        if let Some(v) = l.strip_prefix("content-length:") {
            len = v.trim().parse().ok();
        }
    }
    Ok((status, chunked, len))
}

/// Transfer-Encoding: chunked decoder.
struct Chunked<R: BufRead> {
    r: R,
    left: usize,
    done: bool,
}
impl<R: BufRead> Chunked<R> {
    fn new(r: R) -> Self {
        Chunked { r, left: 0, done: false }
    }
}
impl<R: BufRead> Read for Chunked<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.done {
            return Ok(0);
        }
        if self.left == 0 {
            let mut l = String::new();
            self.r.read_line(&mut l)?;
            if l.trim().is_empty() {
                l.clear();
                self.r.read_line(&mut l)?;
            }
            let n = usize::from_str_radix(l.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            if n == 0 {
                self.done = true;
                return Ok(0);
            }
            self.left = n;
        }
        let k = buf.len().min(self.left);
        let got = self.r.read(&mut buf[..k])?;
        if got == 0 {
            self.done = true;
        }
        self.left -= got;
        Ok(got)
    }
}
