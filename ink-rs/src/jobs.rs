//! Background jobs: long-running programs (dev servers, watchers, game backends) that keep running across tool
//! calls, belong to the ink session and die with it. Every job runs in a Win32 job object (KILL_ON_JOB_CLOSE), so
//! its whole process tree - even children that detach - dies with ink, also on a crash. Ports come from
//! `netstat -ano` matched against the job object's process list.
use anyhow::{bail, Result};
use regex::Regex;
use serde_json::Value;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const READ_CHARS: usize = 4000;
const BUF_LINES: usize = 5000;
const SHOW_LINE: usize = 400;
const MAX_RUNNING: usize = 12;

#[cfg(windows)]
mod win {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::*;
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE};

    pub struct JobObj(pub HANDLE);
    unsafe impl Send for JobObj {}
    unsafe impl Sync for JobObj {}
    impl Drop for JobObj {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }

    pub fn new_job(pid: u32) -> Option<JobObj> {
        unsafe {
            let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if h.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(h, JobObjectExtendedLimitInformation, &info as *const _ as *const _, std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32);
            let p = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
            if !p.is_null() {
                AssignProcessToJobObject(h, p);
                CloseHandle(p);
            }
            Some(JobObj(h))
        }
    }

    pub fn pids(j: &JobObj) -> Vec<u32> {
        unsafe {
            let mut buf = vec![0usize; 2 + 1024];
            let mut ret = 0u32;
            let ok = QueryInformationJobObject(j.0, JobObjectBasicProcessIdList, buf.as_mut_ptr() as *mut _, (buf.len() * std::mem::size_of::<usize>()) as u32, &mut ret);
            if ok == 0 {
                return vec![];
            }
            // JOBOBJECT_BASIC_PROCESS_ID_LIST: u32 assigned, u32 in list, then ULONG_PTR ids
            let hdr = buf.as_ptr() as *const u32;
            let n = *hdr.add(1) as usize;
            (0..n.min(1024)).map(|i| buf[1 + i] as u32).collect()
        }
    }

    pub fn kill(j: &JobObj) {
        unsafe { TerminateJobObject(j.0, 1) };
    }
}

struct Job {
    id: usize,
    name: String,
    command: String,
    cwd: PathBuf,
    log: PathBuf,
    child: Child,
    #[cfg(windows)]
    obj: Option<win::JobObj>,
    lines: Arc<Mutex<(VecDeque<String>, usize)>>, // (ring, total lines ever)
    read_upto: usize,
    started: Instant,
    exit: Option<i32>,
    ports: Vec<u16>,
}

pub struct Jobs {
    jobs: Vec<Job>,
    next: usize,
    dir: PathBuf,
}

fn strip_ansi(s: &str) -> String {
    let rx = Regex::new(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]").unwrap();
    rx.replace_all(s, "").into_owned()
}

fn auto_name(cmd: &str) -> String {
    const LAUNCH: [&str; 20] = ["npx", "pnpm", "yarn", "bun", "bunx", "npm", "uv", "poetry", "exec", "env", "time", "nohup", "deno", "run", "dlx", "-m", "py", "python", "python3", "node"];
    let words: Vec<&str> = cmd.split(|c: char| c.is_whitespace() || c == ';' || c == '&').filter(|w| !w.is_empty() && !w.contains('=')).collect();
    let w = words.iter().find(|w| !LAUNCH.contains(&w.to_lowercase().as_str()) && !w.starts_with('-')).copied().unwrap_or("job");
    let base = w.rsplit(['/', '\\']).next().unwrap_or(w);
    let base = base.split('.').next().unwrap_or(base);
    let n: String = base.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').take(24).collect();
    if n.is_empty() { "job".into() } else { n.to_lowercase() }
}

fn one_shot(cmd: &str) -> bool {
    let rx = Regex::new(r"(?ix)(?:^|[\s;&|(])(?:(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|build|lint|ci|install|i|tsc)\b|npx\s+(?:tsc|jest|mocha|eslint|prettier|playwright\s+test)\b|(?:pytest|tsc|jest|mocha|eslint)(?:\.cmd|\.exe)?\b|(?:python3?|py)\s+-m\s+(?:pytest|unittest|pip)\b|pip3?\s+install\b|(?:hardhat|forge)\s+(?:test|compile|build)\b|cargo\s+(?:test|build|check|clippy)\b|go\s+(?:test|build|vet)\b)").unwrap();
    let watch = Regex::new(r"(?i)--watch\b|(?:^|\s)-w(?:\s|$)|\bwatch\b|--serve\b|\bserve\b").unwrap();
    rx.is_match(cmd) && !watch.is_match(cmd)
}

/// pid -> listening TCP ports
fn listening() -> Vec<(u32, u16)> {
    let mut c = Command::new("netstat");
    c.args(["-ano", "-p", "TCP"]);
    crate::tools::hide_window(&mut c);
    let out = c.output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let mut v = vec![];
    for l in out.lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() >= 5 && f[3] == "LISTENING" {
            if let (Some(port), Ok(pid)) = (f[1].rsplit(':').next().and_then(|p| p.parse().ok()), f[4].parse()) {
                v.push((pid, port));
            }
        }
    }
    let mut c6 = Command::new("netstat");
    c6.args(["-ano", "-p", "TCPv6"]);
    crate::tools::hide_window(&mut c6);
    let out = c6.output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    for l in out.lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() >= 5 && f[3] == "LISTENING" {
            if let (Some(port), Ok(pid)) = (f[1].rsplit(':').next().and_then(|p| p.parse().ok()), f[4].parse()) {
                v.push((pid, port));
            }
        }
    }
    v
}

fn inuse(text: &str) -> bool {
    Regex::new(r"(?i)EADDRINUSE|address already in use|WinError 10048|only one usage of each socket address|port \d+ is (?:already )?in use|failed to bind|could not bind").unwrap().is_match(text)
}

impl Job {
    fn alive(&mut self) -> bool {
        if self.exit.is_some() {
            return false;
        }
        match self.child.try_wait() {
            Ok(Some(st)) => {
                self.exit = Some(st.code().unwrap_or(-1));
                false
            }
            Ok(None) => true,
            Err(_) => false,
        }
    }

    fn pids(&self) -> Vec<u32> {
        #[cfg(windows)]
        if let Some(o) = &self.obj {
            let p = win::pids(o);
            if !p.is_empty() {
                return p;
            }
        }
        vec![self.child.id()]
    }

    fn update_ports(&mut self) {
        let pids = self.pids();
        let mut p: Vec<u16> = listening().into_iter().filter(|(pid, _)| pids.contains(pid)).map(|x| x.1).collect();
        p.sort();
        p.dedup();
        self.ports = p;
    }

    /// lines with index >= from (as far as the ring still has them)
    fn since(&self, from: usize) -> (Vec<String>, usize) {
        let g = self.lines.lock().unwrap();
        let first = g.1 - g.0.len();
        let skip = from.saturating_sub(first);
        (g.0.iter().skip(skip).cloned().collect(), g.1)
    }

    fn status(&mut self) -> String {
        let up = self.started.elapsed().as_secs();
        let st = if self.alive() { format!("running {}", dur(up)) } else { format!("exited (code {})", self.exit.unwrap_or(-1)) };
        let ports = if self.ports.is_empty() { String::new() } else { format!(" · port {}", self.ports.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(", ")) };
        format!("[job {} \"{}\": {st}{ports}] {}", self.id, self.name, crate::config::short(&self.command, 80))
    }

    fn stop(&mut self) {
        #[cfg(windows)]
        if let Some(o) = &self.obj {
            win::kill(o);
        }
        crate::tools::kill_tree(self.child.id());
        let _ = self.child.kill();
        let _ = self.child.wait();
        if self.exit.is_none() {
            self.exit = Some(-1);
        }
        self.ports.clear();
    }
}

fn dur(s: u64) -> String {
    if s < 60 { format!("{s}s") } else if s < 3600 { format!("{}m{:02}s", s / 60, s % 60) } else { format!("{}h{:02}m", s / 3600, s / 60 % 60) }
}

fn fmt(lines: &[String], max_lines: usize) -> String {
    let mut out: Vec<String> = Vec::new();
    // collapse runs of identical lines
    let mut i = 0;
    while i < lines.len() {
        let mut j = i + 1;
        while j < lines.len() && lines[j] == lines[i] {
            j += 1;
        }
        let l = crate::config::short(&lines[i], SHOW_LINE);
        out.push(if j - i > 1 { format!("{l}  [x{}]", j - i) } else { l });
        i = j;
    }
    let mut cut = 0;
    if out.len() > max_lines {
        cut = out.len() - max_lines;
        out.drain(..cut);
    }
    let mut t = out.join("\n");
    if t.len() > READ_CHARS {
        let mut s = t.len() - READ_CHARS;
        while !t.is_char_boundary(s) {
            s += 1;
        }
        t = t[s..].to_string();
        cut += 1;
    }
    if cut > 0 { format!("[... earlier lines omitted ...]\n{t}") } else { t }
}

impl Jobs {
    pub fn new() -> Self {
        let dir = crate::config::state().join("jobs");
        let _ = std::fs::create_dir_all(&dir);
        Jobs { jobs: vec![], next: 1, dir }
    }

    pub fn running(&mut self) -> usize {
        let mut n = 0;
        for j in self.jobs.iter_mut() {
            n += usize::from(j.alive());
        }
        n
    }

    fn find(&mut self, key: Option<&str>) -> Result<usize> {
        if self.jobs.is_empty() {
            bail!("no background jobs. Start one with action \"start\".");
        }
        let Some(k) = key.filter(|k| !k.trim().is_empty()) else {
            // the newest one
            return Ok(self.jobs.len() - 1);
        };
        let k = k.trim().trim_start_matches('#');
        if let Some(i) = self.jobs.iter().rposition(|j| j.name.eq_ignore_ascii_case(k) || j.id.to_string() == k) {
            return Ok(i);
        }
        bail!("no job named {k:?}. Jobs: {}", self.jobs.iter().map(|j| format!("{} ({})", j.name, j.id)).collect::<Vec<_>>().join(", "))
    }

    pub fn start(&mut self, cwd: &std::path::Path, command: &str, name: Option<&str>, ready: Option<&str>, timeout: f64) -> Result<(String, String)> {
        let command = command.trim();
        if command.is_empty() {
            bail!("start needs `command`.");
        }
        if one_shot(command) {
            bail!("`{command}` finishes on its own: use the run tool for builds/tests/installs. Jobs are for servers and watchers.");
        }
        if let Some(why) = crate::agent::dangerous_cmd(command) {
            bail!("refused: {why}");
        }
        if self.running() >= MAX_RUNNING {
            bail!("{MAX_RUNNING} jobs are already running: stop one first.");
        }
        let mut name = name.map(|n| n.trim().to_string()).filter(|n| !n.is_empty()).unwrap_or_else(|| auto_name(command));
        if self.jobs.iter_mut().any(|j| j.name == name && j.alive()) {
            let i = self.jobs.iter().position(|j| j.name == name).unwrap();
            let st = self.jobs[i].status();
            bail!("a job named {name:?} is already running: {st}. Use restart, or stop it first.");
        }
        if self.jobs.iter().any(|j| j.name == name) {
            name = format!("{name}-{}", self.next);
        }
        let id = self.next;
        self.next += 1;
        let log = self.dir.join(format!("{}-{id}-{name}.log", chrono::Local::now().format("%Y%m%d-%H%M%S")));
        let before: Vec<u16> = listening().into_iter().map(|x| x.1).collect();
        let mut c = Command::new(crate::config::git_bash().unwrap_or_else(|| "bash".into()));
        c.arg("-c").arg(command).current_dir(cwd).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .env("FORCE_COLOR", "0").env("NO_COLOR", "1").env("BROWSER", "none").env("CI", "1");
        crate::tools::hide_window(&mut c);
        let mut child = c.spawn()?;
        #[cfg(windows)]
        let obj = win::new_job(child.id());
        let lines: Arc<Mutex<(VecDeque<String>, usize)>> = Arc::new(Mutex::new((VecDeque::new(), 0)));
        let logf = Arc::new(Mutex::new(std::fs::File::create(&log).ok()));
        for src in [Box::new(child.stdout.take().unwrap()) as Box<dyn Read + Send>, Box::new(child.stderr.take().unwrap())] {
            let (lines, logf) = (lines.clone(), logf.clone());
            std::thread::spawn(move || {
                let mut src = src;
                let mut buf = [0u8; 8192];
                let mut part = String::new();
                loop {
                    let n = match src.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    if let Some(f) = logf.lock().unwrap().as_mut() {
                        let _ = f.write_all(&buf[..n]);
                    }
                    part.push_str(&String::from_utf8_lossy(&buf[..n]));
                    while let Some(i) = part.find(['\n', '\r']) {
                        let l: String = part[..i].to_string();
                        part.drain(..=i);
                        let l = strip_ansi(&l);
                        if l.trim().is_empty() {
                            continue;
                        }
                        let mut g = lines.lock().unwrap();
                        g.0.push_back(l.chars().take(4000).collect());
                        g.1 += 1;
                        if g.0.len() > BUF_LINES {
                            g.0.pop_front();
                        }
                    }
                }
                if !part.trim().is_empty() {
                    let mut g = lines.lock().unwrap();
                    g.0.push_back(strip_ansi(&part));
                    g.1 += 1;
                }
            });
        }
        self.jobs.push(Job { id, name: name.clone(), command: command.into(), cwd: cwd.into(), log, child,
            #[cfg(windows)] obj, lines, read_upto: 0, started: Instant::now(), exit: None, ports: vec![] });
        let i = self.jobs.len() - 1;
        let ready = ready.map(str::trim).filter(|r| !r.is_empty());
        let (ok, why) = self.await_ready(i, ready, timeout.clamp(1.0, 600.0), &before);
        let j = &mut self.jobs[i];
        let (out, total) = j.since(0);
        j.read_upto = total;
        let text = fmt(&out, 40);
        let mut head = j.status();
        if !why.is_empty() {
            head += &format!("\n{why}");
        }
        let summary = if !j.alive() { format!("exited (code {})", j.exit.unwrap_or(-1)) } else if ok { if j.ports.is_empty() { "running".into() } else { format!("running on :{}", j.ports[0]) } } else { "running (not ready yet)".into() };
        Ok((format!("{head}\nlog: {}\n{}", j.log.display(), if text.is_empty() { "(no output yet)".into() } else { text }), summary))
    }

    /// wait for ready (regex or "port"), an exit, or the timeout -> (ready, note)
    fn await_ready(&mut self, i: usize, ready: Option<&str>, timeout: f64, before: &[u16]) -> (bool, String) {
        let t0 = Instant::now();
        let rx = ready.filter(|r| *r != "port").map(|r| Regex::new(&format!("(?i){r}")).ok()).unwrap_or(None);
        let want_port = ready == Some("port");
        // no ready condition: give it a moment to fail fast (bad command, missing module, port in use)
        let limit = if ready.is_none() { timeout.min(4.0) } else { timeout };
        let mut last_port_check = Instant::now() - Duration::from_secs(5);
        loop {
            let j = &mut self.jobs[i];
            let (out, _) = j.since(0);
            let all = out.join("\n");
            if inuse(&all) {
                j.update_ports();
                return (false, "The port is already in use: another process (maybe an earlier job) holds it. Stop that one or pick another port.".into());
            }
            if !j.alive() {
                return (false, String::new());
            }
            if let Some(r) = &rx {
                if out.iter().any(|l| r.is_match(l)) {
                    j.update_ports();
                    return (true, String::new());
                }
            }
            if (want_port || ready.is_none()) && last_port_check.elapsed() > Duration::from_millis(700) {
                last_port_check = Instant::now();
                j.update_ports();
                if want_port && j.ports.iter().any(|p| !before.contains(p) || true) && !j.ports.is_empty() {
                    return (true, String::new());
                }
            }
            if t0.elapsed().as_secs_f64() > limit {
                j.update_ports();
                return (ready.is_none(), if ready.is_some() { format!("Not ready after {limit:.0}s (still running) - read its output, or wait longer.") } else { String::new() });
            }
            std::thread::sleep(Duration::from_millis(150));
        }
    }

    pub fn read(&mut self, name: Option<&str>, pattern: Option<&str>, all: bool, lines: usize) -> Result<(String, String)> {
        let i = self.find(name)?;
        let j = &mut self.jobs[i];
        j.update_ports();
        let from = if all { 0 } else { j.read_upto };
        let (mut out, total) = j.since(from);
        j.read_upto = total;
        let n = out.len();
        if let Some(p) = pattern.filter(|p| !p.is_empty()) {
            let r = Regex::new(&format!("(?i){p}"))?;
            out.retain(|l| r.is_match(l));
        }
        let body = if out.is_empty() { if all { "(no output)".into() } else { "(no new output since the last read)".into() } } else { fmt(&out, lines.clamp(5, 300)) };
        Ok((format!("{}\n{body}", j.status()), format!("{n} new lines")))
    }

    pub fn wait(&mut self, name: Option<&str>, pattern: Option<&str>, timeout: f64) -> Result<(String, String)> {
        let i = self.find(name)?;
        let rx = match pattern.filter(|p| !p.is_empty()) {
            Some(p) => Some(Regex::new(&format!("(?i){p}"))?),
            None => None,
        };
        let t0 = Instant::now();
        let from = self.jobs[i].read_upto;
        let (hit, why) = loop {
            let j = &mut self.jobs[i];
            let (out, _) = j.since(from);
            if let Some(r) = &rx {
                if let Some(l) = out.iter().find(|l| r.is_match(l)) {
                    break (true, format!("matched: {}", crate::config::short(l, 200)));
                }
            }
            if !j.alive() {
                break (rx.is_none(), format!("exited (code {})", j.exit.unwrap_or(-1)));
            }
            if t0.elapsed().as_secs_f64() > timeout.clamp(1.0, 600.0) {
                break (false, format!("timed out after {:.0}s (still running)", timeout));
            }
            std::thread::sleep(Duration::from_millis(150));
        };
        let j = &mut self.jobs[i];
        let (out, total) = j.since(from);
        j.read_upto = total;
        j.update_ports();
        Ok((format!("{}\n{why}\n{}", j.status(), fmt(&out, 40)), if hit { "matched".into() } else { why }))
    }

    pub fn stop(&mut self, name: Option<&str>) -> Result<(String, String)> {
        let i = self.find(name)?;
        let j = &mut self.jobs[i];
        let was = j.alive();
        j.stop();
        let (out, _) = j.since(j.read_upto);
        Ok((format!("{} {}\n{}", if was { "Stopped" } else { "Already exited:" }, j.status(), fmt(&out, 15)), "stopped".into()))
    }

    pub fn stop_all(&mut self) -> usize {
        let mut n = 0;
        for j in self.jobs.iter_mut() {
            if j.alive() {
                j.stop();
                n += 1;
            }
        }
        n
    }

    pub fn restart(&mut self, name: Option<&str>, ready: Option<&str>, timeout: f64) -> Result<(String, String)> {
        let i = self.find(name)?;
        let (cmd, nm, cwd) = {
            let j = &mut self.jobs[i];
            j.stop();
            (j.command.clone(), j.name.clone(), j.cwd.clone())
        };
        self.jobs.remove(i);
        std::thread::sleep(Duration::from_millis(400));
        self.start(&cwd, &cmd, Some(&nm), ready, timeout)
    }

    pub fn list(&mut self) -> (String, String) {
        if self.jobs.is_empty() {
            return ("No background jobs.".into(), "none".into());
        }
        let n = self.running();
        let rows: Vec<String> = self.jobs.iter_mut().map(|j| j.status()).collect();
        (rows.join("\n"), format!("{n} running"))
    }

    /// one line per running job, for the status / context
    pub fn brief(&mut self) -> String {
        let rows: Vec<String> = self.jobs.iter_mut().filter_map(|j| j.alive().then(|| format!("{} ({}){}", j.name, j.id, if j.ports.is_empty() { String::new() } else { format!(" :{}", j.ports[0]) }))).collect();
        rows.join(", ")
    }

    pub fn tool(&mut self, cwd: &std::path::Path, a: &Value) -> (String, String) {
        let g = |k: &str| a[k].as_str().map(str::to_string).or_else(|| a[k].as_u64().map(|n| n.to_string()));
        let action = g("action").map(|s| s.trim().to_lowercase()).unwrap_or_else(|| if g("command").is_some() { "start".into() } else { "list".into() });
        let action = match action.as_str() { "run" | "launch" | "spawn" => "start", "logs" | "log" | "output" | "tail" => "read", "kill" | "end" => "stop", "status" | "ls" | "ps" => "list", x => x }.to_string();
        let name = g("name").or_else(|| g("id"));
        let timeout = a["timeout"].as_f64().or_else(|| g("timeout").and_then(|t| t.parse().ok())).unwrap_or(60.0);
        let r = match action.as_str() {
            "start" => self.start(cwd, &g("command").unwrap_or_default(), name.as_deref(), g("ready").as_deref(), timeout),
            "read" => self.read(name.as_deref(), g("pattern").as_deref(), a["all"].as_bool().unwrap_or(false), a["lines"].as_u64().unwrap_or(60) as usize),
            "wait" => self.wait(name.as_deref(), g("pattern").or_else(|| g("ready")).as_deref(), timeout),
            "stop" if name.as_deref().map(|n| n.eq_ignore_ascii_case("all")).unwrap_or(false) => {
                let n = self.stop_all();
                Ok((format!("Stopped {n} jobs."), "stopped all".into()))
            }
            "stop" => self.stop(name.as_deref()),
            "restart" => self.restart(name.as_deref(), g("ready").as_deref(), timeout),
            "list" => Ok(self.list()),
            other => Err(anyhow::anyhow!("unknown action {other:?}; use start, read, wait, stop, restart or list.")),
        };
        r.unwrap_or_else(|e| (format!("Error: {e}"), "error".into()))
    }
}

impl Drop for Jobs {
    fn drop(&mut self) {
        self.stop_all();
    }
}

pub fn schema() -> Value {
    serde_json::json!({"type": "function", "function": {"name": "job", "description": "Run long-lived programs in the background (dev servers, watchers, game backends, `npx hardhat node`) while you keep working; they survive across tool calls and are stopped when ink exits. Use `run` for builds/tests. Actions: start (command; ready = regex or \"port\" to wait until it listens), read (new output since last read; pattern filters lines), wait (until pattern appears or the job exits), stop (kills the whole process tree), restart, list. Examples: {\"action\":\"start\",\"command\":\"npm run dev\",\"name\":\"web\",\"ready\":\"port\"} {\"action\":\"wait\",\"name\":\"web\",\"pattern\":\"compiled|error\",\"timeout\":30}",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["start", "read", "wait", "stop", "restart", "list"]},
            "command": {"type": "string", "description": "start: shell command (Git Bash) run in the working directory"},
            "name": {"type": "string", "description": "job name or id; on start an optional label (default: from the command)"},
            "pattern": {"type": "string", "description": "wait: regex to wait for; read: only show lines matching it"},
            "ready": {"type": "string", "description": "start: regex that means ready, or \"port\" = wait until it listens on a TCP port"},
            "timeout": {"type": "number", "description": "seconds to wait for ready/pattern, default 60"}},
        "required": ["action"]}}})
}
