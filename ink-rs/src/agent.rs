//! The engine: conversation, model calls, tools, permissions, plan, harness checks, review agents, ultracode,
//! sessions. Runs on its own thread; talks to the UI only through `Ev` (out) and `Op` + `Shared` (in).
use crate::config::{self, cfg_b, cfg_i, effort_wire, limits, log, short, Profile, EFFORTS};
use crate::events::{Answer, Ev, Level, Mode, Op, Shared, Step};
use crate::llm::{Delta, Http, Stats};
use crate::tools::{self, normalize, Tools};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

const ULTRA_ANGLES: [(&str, &str); 4] = [
    ("correctness", "logic bugs, wrong conditions, off-by-one, broken callers (grep them), state not updated, error paths, \
async/await and concurrency mistakes"),
    ("tests", "behaviour the change adds or alters that no test covers, tests that assert the wrong thing or cannot fail, \
weakened or skipped tests, missing edge-case tests"),
    ("security", "injection, path traversal, secrets in code, missing input validation, unsafe deserialization, authz gaps, \
for Solidity: reentrancy, access control, unchecked transfers, rounding"),
    ("spec", "requirements and key points of the goal that the change does not implement, or implements differently than \
asked; TODOs, stubs and placeholders"),
];

pub struct Agent {
    sh: Arc<Shared>,
    tx: Sender<Ev>,
    http: Http,
    prof: Profile,
    pub tools: Tools,
    pub cwd: PathBuf,
    messages: Vec<Value>,
    plan: Vec<Value>,
    goal: String,
    key_points: Vec<String>,
    requests: Vec<String>,
    changed: Vec<String>,
    session_file: PathBuf,
    ctx_used: u64,
    allowed: HashSet<String>,
    turn_orig: BTreeMap<PathBuf, Option<String>>,
    session_orig: BTreeMap<PathBuf, Option<String>>,
    step_orig: BTreeMap<PathBuf, Option<String>>,
    turn_changes: usize,
    ask_id: u64,
    plan_critiqued: bool,
    tool_defs: Vec<Value>,
    hooks: crate::hooks::Hooks,
    jobs: crate::jobs::Jobs,
}

fn tool_ok(r: &str) -> bool {
    !(r.starts_with("Error") || r.trim_end().ends_with(']') && r.contains("\n[exit code"))
}

impl Agent {
    pub fn new(sh: Arc<Shared>, tx: Sender<Ev>, cwd: PathBuf) -> Self {
        let prof = config::profile();
        let http = Http { port: prof.port };
        let stem = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
        let mut a = Agent {
            sh,
            tx,
            http,
            prof,
            tools: Tools::new(cwd.clone()),
            cwd: cwd.clone(),
            messages: Vec::new(),
            plan: Vec::new(),
            goal: String::new(),
            key_points: Vec::new(),
            requests: Vec::new(),
            changed: Vec::new(),
            session_file: config::sess_dir().join(format!("{stem}.json")),
            ctx_used: 0,
            allowed: HashSet::new(),
            turn_orig: BTreeMap::new(),
            session_orig: BTreeMap::new(),
            step_orig: BTreeMap::new(),
            turn_changes: 0,
            ask_id: 0,
            plan_critiqued: false,
            hooks: crate::hooks::Hooks::new(&cwd),
            jobs: crate::jobs::Jobs::new(),
            tool_defs: {
                let mut d = tools::schemas();
                d.push(agent_schema(&load_agents(&cwd)));
                d.push(crate::jobs::schema());
                if crate::codemode::available() && cfg_b("code_mode", true) {
                    d.push(crate::codemode::schema());
                }
                if crate::playtest::available() {
                    d.push(crate::playtest::schema());
                }
                d
            },
        };
        a.reset();
        a
    }

    fn emit(&self, e: Ev) {
        let _ = self.tx.send(e);
    }
    fn notice(&self, level: Level, t: impl Into<String>) {
        self.emit(Ev::Notice { level, text: t.into() });
    }

    fn reset(&mut self) {
        self.messages = vec![json!({"role": "system", "content": self.system_prompt()})];
        self.plan.clear();
        self.goal.clear();
        self.key_points.clear();
        self.requests.clear();
        self.changed.clear();
        self.session_orig.clear();
        self.tools.forget();
    }

    // ------------------------------------------------------------------ system prompt
    fn system_prompt(&self) -> String {
        let shell = if cfg!(windows) && config::git_bash().is_some() { "Git Bash (POSIX paths like /c/Users/... also work)" } else if cfg!(windows) { "PowerShell" } else { "bash" };
        let mut s = format!(
            "You are Ink, an expert software engineer working as a coding agent in the user's terminal. You complete coding tasks by reading code, editing files and running commands with your tools.\n\n\
Environment: {} | working directory: {} | `run` uses {shell} | date: {}\n\n",
            std::env::consts::OS, self.cwd.display(), chrono::Local::now().format("%Y-%m-%d"));
        s += include_str!("prompt.md");
        if crate::codemode::available() && cfg_b("code_mode", true) {
            s += crate::codemode::PROMPT;
            // saved code-mode skills (inkcode/skills/<name>/SKILL.md)
            let mut sk: Vec<_> = std::fs::read_dir(config::app_dir().join("skills")).into_iter().flatten().flatten().map(|e| e.path().join("SKILL.md")).filter(|p| p.is_file()).collect();
            sk.sort();
            let lines: Vec<String> = sk.iter().take(25).map(|md| {
                let t = std::fs::read_to_string(md).unwrap_or_default();
                let desc = t.lines().skip(1).find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
                let name = md.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                format!("- {name}: {} (see skills/{name}/SKILL.md)", short(&desc, 140))
            }).collect();
            if !lines.is_empty() {
                s += &format!("

Saved skills - when one fits the task, use it in `code` instead of writing new code:
{}", lines.join("
"));
            }
        }
        // skills: the one-line description is always loaded; the model reads the file when the task matches
        let mut std_sk = Vec::new();
        for root in [config::state().join("skills"), config::home().join(".claude").join("skills"), self.cwd.join(".ink").join("skills")] {
            let mut ds: Vec<_> = std::fs::read_dir(&root).into_iter().flatten().flatten().map(|e| e.path().join("SKILL.md")).filter(|p| p.is_file()).collect();
            ds.sort();
            for md in ds.into_iter().take(20) {
                let head: String = std::fs::read_to_string(&md).unwrap_or_default().chars().take(1500).collect();
                let get = |k: &str| head.lines().find_map(|l| l.strip_prefix(&format!("{k}:")).map(|v| v.trim().to_string()));
                let name = get("name").unwrap_or_else(|| md.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned());
                std_sk.push(format!("- {name}: {} ({})", short(&get("description").unwrap_or_default(), 140), md.display()));
            }
        }
        if !std_sk.is_empty() {
            s += &format!("\n\nSkills - step-by-step procedures; when the task matches one, read_file its SKILL.md first and follow it:\n{}", std_sk[..std_sk.len().min(25)].join("\n"));
        }
        let gd = config::guides_dir();
        let mut guides = Vec::new();
        let mut gs: Vec<_> = std::fs::read_dir(&gd).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "md").unwrap_or(false)).collect();
        gs.sort();
        for md in gs {
            let name = md.file_name().unwrap().to_string_lossy().into_owned();
            if name.eq_ignore_ascii_case("INDEX.md") {
                continue;
            }
            let first = std::fs::read_to_string(&md).unwrap_or_default().lines().map(|l| l.trim().trim_start_matches(['#', '>', ' ']).to_string()).find(|l| !l.is_empty()).unwrap_or_default();
            guides.push(format!("- {name}: {}", short(&first, 150)));
        }
        if !guides.is_empty() {
            s += &format!("\n\nExpert guides in {} - checklists and patterns written by a senior expert. When the task touches one of these areas, read_file the guide BEFORE designing or writing the code, follow it, and run its Checklist before you finish:\n{}", gd.display(), guides.join("\n"));
        }
        let md = config::memory_dir();
        s += &format!("\n\nMemory ({0}) - what you know from earlier sessions:\n- When you learn something worth keeping (the user's preferences or corrections, project facts, where things are, what worked or failed), save it: one fact per file `{0}/<short-name>.md`, plus a one-line `- [title](file.md) - hook` entry in MEMORY.md. Update an existing file instead of duplicating; delete facts that became wrong.\n- Don't save what the code or git history already shows, or one-off details of the current task.", md.display());
        if let Ok(idx) = std::fs::read_to_string(md.join("MEMORY.md")) {
            s += &format!("\n\nMEMORY.md (read the linked file when an entry is relevant):\n{}", idx.chars().take(4000).collect::<String>());
        }
        for name in ["INK.md", "CLAUDE.md", "AGENTS.md"] {
            if let Ok(t) = std::fs::read_to_string(self.cwd.join(name)) {
                s += &format!("\n\nProject instructions ({name}):\n{}", t.chars().take(6000).collect::<String>());
                break;
            }
        }
        s
    }

    // ------------------------------------------------------------------ server
    pub fn ensure_server(&mut self) -> bool {
        if self.http.health() {
            return true;
        }
        let p = &self.prof;
        if !p.exe.is_file() {
            self.notice(Level::Error, format!("model server not found: {} (set qwen_exe in ~/.ink/config.json)", p.exe.display()));
            return false;
        }
        if !p.model.is_file() {
            self.notice(Level::Error, format!("model not found: {}", p.model.display()));
            return false;
        }
        if std::env::var_os("INK_NO_START").is_some() {
            self.notice(Level::Error, format!("no model server on port {} (and --no-start is set)", self.prof.port));
            return false;
        }
        let up = std::net::TcpStream::connect_timeout(&format!("127.0.0.1:{}", p.port).parse().unwrap(), Duration::from_millis(300)).is_ok();
        if !up {
            let _ = std::fs::create_dir_all(config::state().join("slots"));
            let logf = std::fs::File::create(config::state().join("server-qwen.log"));
            let mut c = std::process::Command::new(&p.exe);
            c.arg("-m").arg(&p.model).args(["--port", &p.port.to_string(), "-c", &p.ctx.to_string()])
                .args(["--host", "127.0.0.1", "--jinja", "-np", "1", "--no-webui", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-ngl", "99"])
                .arg("--slot-save-path").arg(config::state().join("slots"))
                .args(["--alias", "qwen4-local", "-t", "8", "-tb", "16", "-b", "2048", "-ub", "1024", "--n-cpu-moe", "99",
                       "--temp", "1.0", "--top-k", "20", "--top-p", "0.95", "--min-p", "0"])
                .stdin(std::process::Stdio::null());
            if let Ok(f) = logf {
                if let Ok(f2) = f.try_clone() {
                    c.stdout(f).stderr(f2);
                }
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                c.creation_flags(0x0000_0008 | 0x0000_0200 | 0x0800_0000); // detached, new group, no window
            }
            if let Err(e) = c.spawn() {
                self.notice(Level::Error, format!("could not start the model server: {e}"));
                return false;
            }
        }
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(400) {
            if self.http.health() {
                self.emit(Ev::Status(String::new()));
                return true;
            }
            if self.sh.stopped() {
                break;
            }
            self.emit(Ev::Status(format!("loading {} ({}k ctx)… {}s", self.prof.title, self.prof.ctx / 1024, t0.elapsed().as_secs())));
            std::thread::sleep(Duration::from_millis(500));
        }
        self.emit(Ev::Status(String::new()));
        self.notice(Level::Error, format!("model server did not start - see {}", config::state().join("server-qwen.log").display()));
        false
    }

    // ------------------------------------------------------------------ model calls
    fn effort_now(&self) -> String {
        if self.sh.ultra() { "max".into() } else { self.sh.effort() }
    }

    fn body(&self, messages: &[Value], tools: Option<&[Value]>, max_tokens: usize) -> Value {
        let keep = limits().keep_reasoning;
        let mut msgs: Vec<Value> = messages.to_vec();
        if keep >= 0 {
            // past thinking is ~40% of a long session's context: keep it on the last `keep` assistant messages only
            let idx: Vec<usize> = msgs.iter().enumerate().filter(|(_, m)| m["role"] == "assistant" && m.get("reasoning_content").is_some()).map(|(i, _)| i).collect();
            let n = idx.len().saturating_sub(keep as usize);
            for &i in &idx[..n] {
                msgs[i].as_object_mut().unwrap().remove("reasoning_content");
            }
        }
        let mut b = json!({"model": "local", "messages": msgs, "stream": true, "stream_options": {"include_usage": true},
                           "return_progress": true, "max_tokens": max_tokens, "parallel_tool_calls": true,
                           "chat_template_kwargs": {"reasoning_effort": effort_wire(&self.effort_now())}});
        if let Some(t) = tools {
            b["tools"] = json!(t);
        }
        if self.sh.ultra() && cfg_b("ultra_layer_loop", false) {
            b["ink_loop"] = json!(true); // engine-level ultracode (inkcpp): damped looping of the middle layers
        }
        b
    }

    /// One model call, streamed to the UI when `live`.
    fn complete(&mut self, messages: &[Value], tools: Option<&[Value]>, live: bool) -> Result<(Value, Stats)> {
        let body = self.body(messages, tools, limits().max_tokens);
        let tx = self.tx.clone();
        let (mut mode, mut t_think, mut think_chars) = (0u8, Instant::now(), 0usize); // 1 think, 2 text, 3 tool
        let res = self.http.chat(&body, &self.sh.stop, |d| {
            if !live {
                return;
            }
            match d {
                Delta::Progress(a, b) => { let _ = tx.send(Ev::Progress(a, b)); }
                Delta::Thinking(t) => {
                    if mode != 1 {
                        t_think = Instant::now();
                        mode = 1;
                    }
                    think_chars += t.len();
                    let _ = tx.send(Ev::Thinking(t.to_string()));
                }
                Delta::Text(t) => {
                    if mode == 1 {
                        let _ = tx.send(Ev::ThinkingEnd { secs: t_think.elapsed().as_secs_f64(), tokens: think_chars / 4 });
                    }
                    mode = 2;
                    let _ = tx.send(Ev::Text(t.to_string()));
                }
                Delta::ToolArgs(name, n) => {
                    if mode == 1 {
                        let _ = tx.send(Ev::ThinkingEnd { secs: t_think.elapsed().as_secs_f64(), tokens: think_chars / 4 });
                    }
                    if mode == 2 {
                        let _ = tx.send(Ev::TextEnd);
                    }
                    mode = 3;
                    let _ = tx.send(Ev::ToolArgs { name: name.to_string(), chars: n });
                }
            }
        });
        if live {
            if mode == 1 {
                self.emit(Ev::ThinkingEnd { secs: t_think.elapsed().as_secs_f64(), tokens: think_chars / 4 });
            }
            if mode == 2 {
                self.emit(Ev::TextEnd);
            }
        }
        let (msg, st) = res?;
        if live {
            self.ctx_used = st.prompt + st.gen;
            self.emit(Ev::Stats { tps: st.tps, pps: st.pps, ctx_used: self.ctx_used, ctx: self.prof.ctx,
                                  cache_hit: if st.prompt > 0 { st.cached as f64 / st.prompt as f64 } else { 0.0 } });
        }
        Ok((msg, st))
    }

    // ------------------------------------------------------------------ the turn
    pub fn turn(&mut self, text: &str) {
        self.sh.stop.store(false, Ordering::Relaxed);
        self.sh.busy.store(true, Ordering::Relaxed);
        self.emit(Ev::TurnStart(text.to_string()));
        let t0 = Instant::now();
        let (steps, interrupted) = self.turn_inner(text);
        self.save();
        crate::recall::index_session(&self.session_file, &self.cwd.to_string_lossy(), &self.messages);
        self.persist_kv();
        self.sh.busy.store(false, Ordering::Relaxed);
        self.emit(Ev::TurnEnd { secs: t0.elapsed().as_secs_f64(), steps, interrupted });
    }

    fn turn_inner(&mut self, text: &str) -> (usize, bool) {
        crate::dream::stop();
        if !self.ensure_server() {
            return (0, true);
        }
        let (blocked, extra) = self.hooks.prompt(text);
        if let Some(why) = blocked {
            self.notice(Level::Warn, format!("  a UserPromptSubmit hook blocked this prompt: {}", short(&why, 300)));
            return (0, false);
        }
        let mut umsg = text.to_string();
        if !extra.is_empty() {
            umsg += &format!("

[hook context]
{extra}");
        }
        if self.requests.is_empty() {
            let ss = self.hooks.simple("SessionStart", json!({}));
            if !ss.is_empty() {
                umsg += &format!("

[session start hook]
{ss}");
            }
        }
        if self.requests.is_empty() && cfg_b("orient", true) && is_project(&self.cwd) {
            let (m, _) = crate::repomap::repo_map(&self.cwd, "", "", cfg_i("orient_tokens", 1200) as usize * 4);
            if !m.starts_with("No files") && !m.starts_with("Not found") {
                umsg += &format!("

[orientation - map of this project, most-imported files first; read_file/map for more]
{m}");
            }
        }
        umsg += &self.request_briefs(text);
        let jb = self.jobs.brief();
        if !jb.is_empty() {
            umsg += &format!("

[background jobs running: {jb} - job read/stop to manage them]");
        }
        self.messages.push(json!({"role": "user", "content": umsg}));
        self.requests.push(text.to_string());
        self.turn_orig.clear();
        self.turn_changes = 0;
        self.plan_critiqued = false;
        let mut steps = 0usize;
        let (mut nudged, mut verified, mut critiques, mut reviewed, mut retried) = (false, false, 0, false, false);
        let (mut check_rounds, mut checked_at, mut check_report) = (0usize, usize::MAX, String::new());
        let mut stop_hooks = 0usize;
        let plan_mode = || self.sh.mode() == Mode::Plan;
        let _ = plan_mode;
        loop {
            steps += 1;
            let defs = self.tool_defs.clone();
            let msgs = self.messages.clone();
            let (msg, st) = match self.complete(&msgs, Some(&defs), true) {
                Ok(x) => x,
                Err(e) if self.sh.stopped() || e.to_string() == "interrupted" => {
                    self.notice(Level::Warn, "⏹ interrupted - tell ink what to do instead");
                    self.messages.push(json!({"role": "user", "content": "[The user interrupted your previous response.]"}));
                    return (steps, true);
                }
                Err(e) => {
                    let es = e.to_string();
                    let dead = es.contains("refused") || es.contains("reset") || es.contains("aborted") || es.contains("10054") || es.contains("10061");
                    if dead && !retried {
                        retried = true;
                        self.notice(Level::Warn, format!("⚠ model server connection lost - restarting and retrying… ({})", short(&es, 120)));
                        if self.ensure_server() {
                            steps -= 1;
                            continue;
                        }
                    }
                    self.notice(Level::Error, format!("error: {es}"));
                    log(&format!("turn error: {es}"));
                    if es.contains("exceed") && es.contains("context") {
                        self.notice(Level::Info, "context is full - run /compact or /clear");
                    }
                    if self.messages.last().map(|m| m["role"] == "user").unwrap_or(false) {
                        self.messages.pop();
                    }
                    return (steps, true);
                }
            };
            self.messages.push(msg.clone());
            let calls = msg["tool_calls"].as_array().cloned().unwrap_or_default();
            let said = msg["content"].as_str().unwrap_or("").trim().to_string();
            let asking = said.ends_with('?');
            if st.finish == "length" {
                self.notice(Level::Warn, "[reply cut off at the token limit - asking for smaller pieces]");
                let partial = calls.last().and_then(|c| c["function"]["name"].as_str()).map(String::from);
                self.messages.last_mut().unwrap().as_object_mut().unwrap().remove("tool_calls");
                self.harness(&format!("[harness] Your last reply was cut off at the {}-token limit{}. Work in smaller pieces: think briefly, then act. Write a big file in parts - create it with the first ~150 lines, then add the rest with edit_file - and run it before writing more.",
                    limits().max_tokens, partial.map(|p| format!(" while writing a {p} call, so it was not executed")).unwrap_or_default()));
                continue;
            }
            if calls.is_empty() {
                let mode = self.sh.mode();
                let ultra = self.sh.ultra();
                // plan mode: critique the plan (max 2 rounds) before presenting it
                if mode == Mode::Plan && !self.plan.is_empty() && !asking && critiques < 2 && !said.to_uppercase().contains("PLAN SOLID") {
                    critiques += 1;
                    self.notice(Level::Info, "  checking the plan before building…");
                    self.harness(&format!("{}\n\n{}", PLAN_CHECK, self.brief_text(true)));
                    continue;
                }
                let open: Vec<String> = self.plan.iter().filter(|s| matches!(s["status"].as_str(), Some("todo") | Some("doing"))).map(|s| s["step"].as_str().unwrap_or("").to_string()).collect();
                if !open.is_empty() && !nudged && mode != Mode::Plan && !asking && steps < limits().max_steps {
                    nudged = true;
                    self.harness(&format!("[harness] Your plan still has open steps: {}. Continue working on them, or update the plan (mark dropped with a reason) if they are no longer needed.", open.join("; ")));
                    continue;
                }
                // run-based verification: the project's real checks for what this turn changed; failures go back
                // to the model (max check_rounds), re-run only after it edited something since the last run
                if cfg_b("auto_checks", true) && !self.turn_orig.is_empty() && mode != Mode::Plan && !asking
                    && check_rounds < limits().check_rounds && checked_at != self.turn_changes {
                    check_rounds += 1;
                    checked_at = self.turn_changes;
                    let changed: Vec<PathBuf> = self.turn_orig.keys().cloned().collect();
                    self.notice(Level::Info, "● Auto-check");
                    let (rep, ok, n) = crate::checks::run_checks(&self.cwd, None, Some(&changed), &self.sh.stop, cfg_i("check_timeout", 300) as u64);
                    if self.sh.stopped() {
                        self.notice(Level::Warn, "⏹ interrupted");
                        return (steps, true);
                    }
                    if n > 0 {
                        self.notice(if ok { Level::Info } else { Level::Warn }, format!("  ⎿ {}", if ok { format!("{n} check{} passed", if n == 1 { "" } else { "s" }) } else { short(rep.lines().find(|l| l.contains("FAIL")).unwrap_or("checks failed"), 140) }));
                    }
                    if n > 0 && !ok {
                        let last = check_rounds >= limits().check_rounds;
                        self.harness(&format!("[harness] Automatic checks after your changes FAILED:\n{rep}\n\nFind the root cause and fix it. Don't weaken, skip or delete tests. If a failure is clearly unrelated to your changes (it was already failing before), say so instead of changing unrelated code.{}", if last { " This is the last automatic check round." } else { "" }));
                        continue;
                    }
                    check_report = if n > 0 { rep } else { String::new() };
                }
                let big = self.turn_changes >= 2 || self.plan.len() >= 3;
                if cfg_b("verify", true) && big && self.turn_changes > 0 && !verified && mode != Mode::Plan && !asking {
                    verified = true;
                    self.notice(Level::Info, "  checking the work against the goal…");
                    self.harness(&format!("[harness] Before you finish, check your work against the goal{}:\n{}{}\nDefinition of done: every requirement implemented (no TODO, stub or placeholder), typecheck/lint/tests pass and the thing actually ran, all UI states handled, inputs validated and the server authoritative, README and .env.example current where the project has them.\nFor each requirement: is it done, and how do you know (what you ran and saw)? If anything is missing, broken or unverified, fix or verify it now. When everything checks out, reply with one short line saying what you verified; don't repeat your summary.",
                        if self.key_points.is_empty() { "" } else { " and every key point" }, self.brief_text(false),
                        if check_report.is_empty() { String::new() } else { format!("\nAutomatic checks passed:\n{check_report}") }));
                    continue;
                }
                let steer: Vec<String> = std::mem::take(&mut *self.sh.steer.lock().unwrap());
                if !steer.is_empty() {
                    self.messages.push(json!({"role": "user", "content": format!("[the user, while you were working] {}", steer.join(" / "))}));
                    continue;
                }
                if self.turn_changes > 0 && mode != Mode::Plan && !asking && !reviewed {
                    reviewed = true;
                    let diff = self.diff_of(&self.turn_orig.clone());
                    let findings = if ultra { self.ultra_review(&diff) } else { self.auto_review(&diff) };
                    if let Some(f) = findings {
                        self.harness(&format!("[harness] {} read your diff and reports{}:\n{f}\n\nFix the real problems (verify each claim against the code first - the reviewer can be wrong), run the checks, then finish with one short line.",
                            if ultra { "Ultracode review (several independent reviewers, findings cross-checked)" } else { "An independent reviewer" },
                            if ultra { " these verified findings" } else { "" }));
                        continue;
                    }
                }
                if stop_hooks < 3 {
                    if let Some(fb) = self.hooks.stop(&said) {
                        stop_hooks += 1;
                        self.notice(Level::Info, "  a Stop hook asked to continue");
                        self.harness(&format!("[harness] A Stop hook did not accept finishing yet:
{fb}"));
                        continue;
                    }
                }
                break;
            }
            // tool calls
            let mut results: Vec<Value> = Vec::new();
            let mut stop_turn = false;
            for tc in &calls {
                if stop_turn || self.sh.stopped() {
                    results.push(json!({"role": "tool", "tool_call_id": tc["id"], "content": "Skipped."}));
                    continue;
                }
                let (r, stop) = self.run_tool(tc);
                stop_turn |= stop;
                results.push(json!({"role": "tool", "tool_call_id": tc["id"], "content": r}));
            }
            let steer: Vec<String> = std::mem::take(&mut *self.sh.steer.lock().unwrap());
            if !steer.is_empty() {
                // appended to the last tool result: history stays append-only, so the KV cache stays valid
                if let Some(last) = results.last_mut() {
                    let c = last["content"].as_str().unwrap_or("").to_string();
                    last["content"] = json!(format!("{c}\n\n[the user, while you work] {}", steer.join(" / ")));
                }
            }
            if steps % 40 == 0 && !self.plan.is_empty() {
                if let Some(last) = results.last_mut() {
                    let c = last["content"].as_str().unwrap_or("").to_string();
                    last["content"] = json!(format!("{c}\n\n[harness] Reminder of the goal and key points:\n{}", self.brief_text(true)));
                }
            }
            self.messages.extend(results);
            self.save();
            if self.sh.stopped() {
                self.notice(Level::Warn, "⏹ interrupted - tell ink what to do instead");
                self.messages.push(json!({"role": "user", "content": "[The user interrupted your previous response.]"}));
                return (steps, true);
            }
            if stop_turn {
                break;
            }
            if steps >= limits().max_steps {
                self.notice(Level::Warn, format!("stopped after {} steps - say 'continue' to keep going", limits().max_steps));
                break;
            }
            if self.ctx_used as usize > self.compact_limit() {
                self.notice(Level::Warn, "context is getting large - compacting to keep ink fast…");
                self.compact("");
            }
        }
        if self.sh.mode() == Mode::Plan && !self.plan.is_empty() {
            self.notice(Level::Info, "  plan mode · review the plan above · /build to execute it");
        }
        (steps, false)
    }

    fn harness(&mut self, text: &str) {
        self.messages.push(json!({"role": "user", "content": text}));
    }

    // ------------------------------------------------------------------ KV cache slots (inkcpp / llama-server)
    fn kv_name(&self) -> String {
        format!("{}.bin", self.session_file.file_stem().unwrap_or_default().to_string_lossy())
    }

    fn slot(&self, action: &str, file: &str) -> bool {
        matches!(self.http.request("POST", &format!("/slots/0?action={action}"), Some(&json!({"filename": file})), Duration::from_secs(600)), Ok((200, _)))
    }

    /// Before helper agents use the model: save the main conversation's KV so it can come back without a re-read.
    fn park_main(&mut self) -> bool {
        self.ctx_used > 2000 && self.slot("save", &format!("{}.main", self.kv_name()))
    }
    fn unpark_main(&mut self, parked: bool) {
        if parked {
            let f = format!("{}.main", self.kv_name());
            if !self.slot("restore", &f) {
                log("main KV restore failed - the next call re-reads the conversation");
            }
            let _ = std::fs::remove_file(config::state().join("slots").join(f));
        }
    }

    /// Turn end: keep this session's KV on disk (a restarted ink resumes without re-reading); prune old ones.
    fn persist_kv(&self) {
        if self.ctx_used < 4000 || !cfg_b("persist_kv", true) {
            return;
        }
        let (http, name) = (Http { port: self.http.port }, self.kv_name());
        std::thread::spawn(move || {
            let _ = http.request("POST", "/slots/0?action=save", Some(&json!({"filename": name})), Duration::from_secs(600));
            let dir = config::state().join("slots");
            let mut fs: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(&dir).into_iter().flatten().flatten()
                .filter_map(|e| { let m = e.metadata().ok()?; Some((m.modified().ok()?, m.len(), e.path())) }).collect();
            fs.sort_by(|a, b| b.0.cmp(&a.0));
            let (budget, max_age) = ((cfg_i("kv_budget_gb", 12) as u64) << 30, Duration::from_secs(cfg_i("kv_max_days", 3) as u64 * 86400));
            let mut used = 0;
            for (t, n, p) in fs {
                used += n;
                if used > budget || t.elapsed().map(|e| e > max_age).unwrap_or(false) {
                    let _ = std::fs::remove_file(p);
                }
            }
        });
    }

    /// Resume: put the saved KV of this session back (if it is there), so the first turn doesn't re-read it all.
    pub fn restore_kv(&mut self) {
        let f = self.kv_name();
        if config::state().join("slots").join(&f).is_file() && self.http.health() {
            self.emit(Ev::Status("restoring the session's cache…".into()));
            if self.slot("restore", &f) {
                self.notice(Level::Info, "session cache restored - no re-read needed");
            }
            self.emit(Ev::Status(String::new()));
        }
    }

    fn compact_limit(&self) -> usize {
        cfg_i("qwen_compact_tokens", (self.prof.ctx.saturating_sub(8000)).min(120000).max(32000) as i64) as usize
    }

    fn brief_text(&self, plan: bool) -> String {
        let mut s = String::new();
        if !self.goal.is_empty() {
            s += &format!("Goal: {}\n", self.goal);
        } else if let Some(r) = self.requests.last() {
            s += &format!("Goal (the user's request): {}\n", short(r, 600));
        }
        if !self.key_points.is_empty() {
            s += &format!("Key points:\n{}\n", self.key_points.iter().map(|k| format!("- {k}")).collect::<Vec<_>>().join("\n"));
        }
        if plan && !self.plan.is_empty() {
            s += &format!("Plan:\n{}", self.plan_text());
        }
        s
    }

    fn plan_text(&self) -> String {
        self.plan.iter().map(|s| {
            let mark = match s["status"].as_str() { Some("done") => "[x]", Some("doing") => "[>]", Some("dropped") => "[-]", _ => "[ ]" };
            format!("{mark} {}", s["step"].as_str().unwrap_or(""))
        }).collect::<Vec<_>>().join("\n")
    }

    /// Guides whose trigger words appear in the request are inlined (short).
    fn request_briefs(&self, text: &str) -> String {
        let t = text.to_lowercase();
        let mut out = Vec::new();
        for (words, guide) in [
            (&["solidity", "smart contract", "erc20", "erc-20", "nft", "web3"][..], "solidity-security.md"),
            (&["game", "phaser", "three.js", "canvas game"][..], "game-architecture.md"),
            (&["react", "frontend", "ui ", "landing page", "website"][..], "frontend-ui.md"),
            (&["api", "backend", "server", "endpoint"][..], "backend-api.md"),
        ] {
            if words.iter().any(|w| t.contains(w)) && out.len() < cfg_i("max_briefs", 3) as usize {
                if let Ok(g) = std::fs::read_to_string(config::guides_dir().join(guide)) {
                    out.push(format!("[playbook {guide} - follow it]\n{}", g.chars().take(2600).collect::<String>()));
                }
            }
        }
        if out.is_empty() { String::new() } else { format!("\n\n{}", out.join("\n\n")) }
    }

    // ------------------------------------------------------------------ tools
    fn describe(&self, name: &str, a: &Value) -> String {
        let g = |k: &str| a[k].as_str().unwrap_or("").to_string();
        let rel = |p: &str| { let pp = self.tools.path(p); self.tools.rel(&pp) };
        match name {
            "read_file" => format!("Read({})", rel(&g("path"))),
            "edit_file" => format!("Update({})", rel(&g("path"))),
            "write_file" => format!("Write({})", rel(&g("path"))),
            "run" => format!("Bash({})", short(&g("command"), 100)),
            "grep" => format!("Search({}{})", short(&g("pattern"), 60), if g("path").is_empty() { String::new() } else { format!(" in {}", g("path")) }),
            "glob" => format!("Glob({})", g("pattern")),
            "map" => format!("Map({}{})", if g("path").is_empty() { ".".to_string() } else { rel(&g("path")) }, if g("query").is_empty() { String::new() } else { format!(" · {}", short(&g("query"), 50)) }),
            "code" => format!("Code({})", short(g("code").trim().lines().next().unwrap_or(""), 90)),
            "playtest" => format!("Playtest({})", short(&g("page"), 70)),
            "job" => {
                let act = if g("action").is_empty() { "start".to_string() } else { g("action") };
                if g("command").is_empty() { format!("Job({act}{})", if g("name").is_empty() { String::new() } else { format!(" {}", g("name")) }) } else { format!("Job({act}: {})", short(&g("command"), 70)) }
            }
            "recall" => format!("Recall({})", short(&g("query"), 80)),
            "web" => if g("url").is_empty() { format!("Web({})", short(&g("query"), 80)) } else { format!("Fetch({})", short(&g("url"), 80)) },
            "agent" => format!("Agent({}: {})", g("kind"), short(&g("task"), 70)),
            "check" => format!("Check({})", if g("only").is_empty() { "project".to_string() } else { g("only") }),
            "plan" => "Plan".into(),
            _ => name.into(),
        }
    }

    fn run_tool(&mut self, tc: &Value) -> (String, bool) {
        let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
        let raw = tc["function"]["arguments"].as_str().unwrap_or("{}");
        let id = tc["id"].as_str().unwrap_or("t").to_string();
        let args = match serde_json::from_str::<Value>(if raw.trim().is_empty() { "{}" } else { raw }) {
            Ok(v) if v.is_object() => normalize(v),
            Ok(_) | Err(_) => {
                self.emit(Ev::ToolStart { id: id.clone(), label: format!("{name} (bad arguments)") });
                self.emit(Ev::ToolEnd { id, ok: false, summary: "bad arguments".into(), preview: vec![] });
                return ("Error: tool arguments are not valid JSON. Send a JSON object.".into(), false);
            }
        };
        let label = self.describe(&name, &args);
        self.emit(Ev::ToolStart { id: id.clone(), label });
        if let Some(why) = self.hooks.pre_tool(&name, &args) {
            self.emit(Ev::ToolEnd { id, ok: false, summary: "blocked by a hook".into(), preview: vec![short(&why, 160)] });
            return (format!("Error: a PreToolUse hook refused this call: {why}"), false);
        }
        let (mut res, summary, preview, stop) = match self.exec_tool(&name, &args) {
            Ok(x) => x,
            Err(e) => (format!("Error: {e}"), short(&e.to_string(), 120), vec![], false),
        };
        let extra = self.hooks.post_tool(&name, &args, &res);
        if !extra.is_empty() {
            res += &format!("

[hook]
{extra}");
        }
        self.emit(Ev::ToolEnd { id, ok: tool_ok(&res), summary, preview });
        (res, stop)
    }

    /// -> (result for the model, one-line summary, preview lines, stop the turn)
    fn exec_tool(&mut self, name: &str, a: &Value) -> Result<(String, String, Vec<String>, bool)> {
        let s = |k: &str| a[k].as_str().unwrap_or("").to_string();
        let n = |k: &str| a[k].as_u64().or_else(|| a[k].as_str().and_then(|v| v.parse().ok())).unwrap_or(0) as usize;
        if matches!(name, "read_file" | "edit_file" | "write_file") && s("path").trim().is_empty() {
            bail!("{name} needs the `file` argument (the file path). Nothing was changed.");
        }
        let mode = self.sh.mode();
        if mode == Mode::Plan && !tools::READ_ONLY.contains(&name) {
            let cmd = s("command");
            let ro = name == "run" && plan_safe(&cmd);
            if !ro {
                return Ok(("Error: plan mode is on - edit_file, write_file and mutating commands are disabled. Research with read_file/grep/glob and read-only commands (git status/diff/log), record steps with the plan tool, then present the plan for approval.".into(), "plan mode: changes disabled".into(), vec![], false));
            }
        }
        match name {
            "read_file" => {
                let (t, summ) = self.tools.read_file(&s("path"), n("offset"), n("limit"))?;
                Ok((t, summ, vec![], false))
            }
            "grep" => {
                let (t, summ) = self.tools.grep(&s("pattern"), &s("path"), a["glob"].as_str(), a["ignore_case"].as_bool().unwrap_or(false))?;
                Ok((t, summ, vec![], false))
            }
            "glob" => {
                let (t, summ) = self.tools.glob(&s("pattern"), &s("path"))?;
                Ok((t, summ, vec![], false))
            }
            "code" => {
                let code = s("code");
                if code.trim().is_empty() {
                    bail!("code needs `code` (a Python script)");
                }
                if let Err(r) = self.permit("run", &format!("python (code mode):
{}", short(&code, 600)), "") {
                    return Ok(r);
                }
                let cwd = self.tools.cwd.clone();
                let to = if n("timeout") == 0 { 120 } else { n("timeout") as u64 };
                let (t, summ) = crate::codemode::run(&code, &cwd, to, &self.sh.stop);
                let preview: Vec<String> = t.lines().filter(|l| !l.trim().is_empty()).take(4).map(|l| short(l, 160)).collect();
                Ok((t, summ, preview, false))
            }
            "playtest" => {
                let cwd = self.tools.cwd.clone();
                let (t, summ) = crate::playtest::run(a, &cwd, cfg_i("playtest_timeout", 180) as u64, &self.sh.stop);
                Ok((t, summ, vec![], false))
            }
            "job" => {
                let act = s("action").to_lowercase();
                if matches!(act.as_str(), "start" | "restart" | "run" | "launch" | "") && !s("command").is_empty() {
                    if let Some(rx) = self.hooks.deny.iter().find(|r| r.is_match(&s("command"))) {
                        return Ok((format!("Refused: the user's settings deny commands matching /{}/.", rx.as_str()), "denied by settings".into(), vec![], false));
                    }
                    if let Err(r) = self.permit("run", &s("command"), "") {
                        return Ok(r);
                    }
                }
                let cwd = self.tools.cwd.clone();
                let (t, summ) = self.jobs.tool(&cwd, a);
                Ok((t, summ, vec![], false))
            }
            "recall" => {
                let ex = self.session_file.file_name().unwrap_or_default().to_string_lossy().into_owned();
                let r = crate::recall::search(&s("query"), 5, &ex);
                let n = r.matches("
[session ").count() + r.matches("
[memory note ").count() + usize::from(r.starts_with('['));
                Ok((r, format!("{n} match(es)"), vec![], false))
            }
            "web" => {
                if cfg_b("web_off", false) {
                    return Ok(("Error: the web tool is switched off in ~/.ink/config.json (web_off).".into(), "off".into(), vec![], false));
                }
                let (t, summ) = crate::web::tool(&s("query"), &s("url"))?;
                Ok((t, summ, vec![], false))
            }
            "agent" => {
                let (r, summ) = self.run_agent_tool(&s("kind"), &s("task"));
                Ok((r, summ, vec![], false))
            }
            "map" => {
                let (t, summ) = crate::repomap::repo_map(&self.cwd, &s("path"), &s("query"), 7000);
                Ok((t, summ, vec![], false))
            }
            "plan" => {
                let r = self.set_plan(a);
                let done = self.plan.iter().filter(|s| s["status"] == "done").count();
                Ok((r, format!("{} steps · {done} done", self.plan.len()), vec![], false))
            }
            "run" => {
                let cmd = s("command");
                if cmd.trim().is_empty() {
                    bail!("run needs `command`");
                }
                if let Some(rx) = self.hooks.deny.iter().find(|r| r.is_match(&cmd)) {
                    return Ok((format!("Refused: the user's settings deny commands matching /{}/.", rx.as_str()), "denied by settings".into(), vec![], false));
                }
                if let Some(why) = dangerous(&cmd) {
                    return Ok((format!("Refused: {why}. This is blocked even in auto mode - find another way, or the user can run it themselves."), "refused".into(), vec![], false));
                }
                if let Err(r) = self.permit("run", &cmd, "") {
                    return Ok(r);
                }
                let to = if n("timeout") == 0 { 120 } else { n("timeout") as u64 };
                let (out, summ) = self.tools.run(&cmd, to, &self.sh.stop);
                let preview: Vec<String> = out.lines().filter(|l| !l.trim().is_empty()).rev().take(4).collect::<Vec<_>>().into_iter().rev().map(|l| short(l, 160)).collect();
                if self.cwd != self.tools.cwd {
                    self.cwd = self.tools.cwd.clone();
                }
                Ok((out, summ, preview, false))
            }
            "edit_file" | "write_file" => self.exec_write(name, a),
            "check" => {
                let (rep, ok, n) = crate::checks::run_checks(&self.cwd, a["only"].as_str(), None, &self.sh.stop, cfg_i("check_timeout", 300) as u64);
                let summ = if n == 0 { "no checks found".to_string() } else if ok { format!("{n} check{} passed", if n == 1 { "" } else { "s" }) } else { "checks FAILED".to_string() };
                Ok((rep, summ, vec![], false))
            }
            _ => Ok((format!("Error: unknown tool {name}. Available: {}", self.tool_defs.iter().map(|t| t["function"]["name"].as_str().unwrap_or("")).collect::<Vec<_>>().join(", ")), "unknown tool".into(), vec![], false)),
        }
    }

    fn exec_write(&mut self, name: &str, a: &Value) -> Result<(String, String, Vec<String>, bool)> {
        let s = |k: &str| a[k].as_str().unwrap_or("").to_string();
        let path = s("path");
        let (p, old, new) = if name == "write_file" {
            self.tools.write_preview(&path, &s("text"))?
        } else if !s("lines").trim().is_empty() && s("find").is_empty() {
            self.tools.line_edit(&path, &s("lines"), &s("replace"))?
        } else {
            self.tools.edit_preview(&path, &s("find"), &s("replace"), a["replace_all"].as_bool().unwrap_or(false))?
        };
        let (d, added, removed) = tools::diff(old.as_deref().unwrap_or(""), &new);
        let rel = self.tools.rel(&p);
        if !self.inside(&p) || self.sh.mode() == Mode::Safe {
            if let Err(r) = self.permit("write", &rel, &d) {
                return Ok(r);
            }
        }
        for m in [&mut self.turn_orig, &mut self.session_orig, &mut self.step_orig] {
            m.entry(p.clone()).or_insert_with(|| old.clone());
        }
        self.tools.apply_write(&p, &new)?;
        self.turn_changes += 1;
        if !self.changed.contains(&rel) {
            self.changed.push(rel.clone());
        }
        self.emit(Ev::Diff { path: rel.clone(), diff: d, added, removed, created: old.is_none() });
        let summ = if old.is_none() { format!("Wrote {} lines to {rel}", new.lines().count()) } else { format!("Updated {rel} with {added} addition{} and {removed} removal{}", if added == 1 { "" } else { "s" }, if removed == 1 { "" } else { "s" }) };
        let mut res = if old.is_none() { format!("Created {rel} ({} lines).", new.lines().count()) } else { format!("Edited {rel}: +{added} -{removed} lines.") };
        if let Some(err) = crate::checks::quick_check(&p) {
            res += &format!("\n\nSyntax check FAILED - fix it now:\n{err}");
        } else if cfg_b("lsp", true) {
            let probs = crate::lsp::diagnose(&p, Some(&self.cwd), None);
            if !probs.is_empty() {
                res += &format!("\n\nDIAGNOSTICS (likely bugs this edit introduced or exposed - check each):\n{}", probs.join("\n"));
                self.notice(Level::Warn, format!("  ⚠ {}{}", short(&probs[0], 110), if probs.len() > 1 { format!(" (+{})", probs.len() - 1) } else { String::new() }));
            }
        }
        Ok((res, summ, vec![], false))
    }

    fn inside(&self, p: &Path) -> bool {
        let root = crate::tools::normalize_path(&self.cwd);
        if p.starts_with(&root) {
            return true;
        }
        // anywhere in the home folder except dot-folders and AppData (the Python ink's write_anywhere_in_home)
        let home = config::home();
        if cfg_b("write_anywhere_in_home", true) {
            if let Ok(r) = p.strip_prefix(&home) {
                let first = r.components().next().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).unwrap_or_default();
                return !first.starts_with('.') && first != "appdata" && first != "ntuser.dat";
            }
        }
        false
    }

    /// Ok = allowed; Err = the tool result to return (rejected).
    fn permit(&mut self, kind: &str, detail: &str, diff: &str) -> std::result::Result<(), (String, String, Vec<String>, bool)> {
        let mode = self.sh.mode();
        let outward = kind == "run" && outward_cmd(detail);
        let outside = kind == "write" && !self.inside(&self.tools.path(detail));
        let forced_ask = kind == "run" && self.hooks.ask.iter().any(|r| r.is_match(detail));
        if !outward && !outside && !forced_ask {
            if mode == Mode::Auto || self.allowed.contains(kind) {
                return Ok(());
            }
            if kind == "run" && (safe_cmd(detail) || self.allowed.contains(&format!("cmd:{}", detail.trim()))) {
                return Ok(());
            }
        }
        let title = if outward { "Run this command? (it reaches outside this PC)".to_string() } else if outside { "Write outside the project folder?".to_string() } else if kind == "run" { "Run this command?".to_string() } else { "Make this change?".to_string() };
        let always = if kind == "run" { "always allow this exact command" } else { "always allow edits this session" };
        let (atx, arx): (Sender<Answer>, Receiver<Answer>) = mpsc::channel();
        *self.sh.answers.lock().unwrap() = Some(atx);
        self.ask_id += 1;
        let id = self.ask_id;
        self.emit(Ev::Ask { id, title, detail: detail.to_string(), always: always.into(), diff: diff.to_string() });
        let ans = loop {
            match arx.recv_timeout(Duration::from_millis(150)) {
                Ok(a) if a.id == id || a.id == 0 => break a,
                Ok(_) => continue,
                Err(mpsc::RecvTimeoutError::Timeout) if self.sh.stopped() => break Answer { id, choice: "no".into(), text: String::new() },
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => break Answer { id, choice: "no".into(), text: String::new() },
            }
        };
        *self.sh.answers.lock().unwrap() = None;
        match ans.choice.as_str() {
            "yes" => Ok(()),
            "always" => {
                self.allowed.insert(if kind == "run" { format!("cmd:{}", detail.trim()) } else { kind.to_string() });
                Ok(())
            }
            _ => {
                let r = if ans.text.trim().is_empty() {
                    ("The user rejected this action. Stop and wait for the user's instructions.".to_string(), "rejected".to_string(), vec![], true)
                } else {
                    (format!("The user rejected this action and said: {}", ans.text), "rejected".to_string(), vec![], false)
                };
                Err(r)
            }
        }
    }

    fn set_plan(&mut self, a: &Value) -> String {
        let steps: Vec<Value> = a["steps"].as_array().cloned().unwrap_or_default().into_iter().filter_map(|s| {
            if let Some(t) = s.as_str() { return Some(json!({"step": t, "status": "todo"})); }
            let st = s["status"].as_str().unwrap_or("todo");
            let st = if ["todo", "doing", "done", "dropped"].contains(&st) { st } else { "todo" };
            s["step"].as_str().map(|t| json!({"step": t, "status": st, "subs": s["subs"].as_array().cloned().unwrap_or_default()}))
        }).collect();
        if steps.is_empty() {
            return "Error: steps must be a non-empty list of {step, status}.".into();
        }
        let was_done: HashSet<String> = self.plan.iter().filter(|s| s["status"] == "done").map(|s| s["step"].as_str().unwrap_or("").to_string()).collect();
        let newly_done: Vec<String> = steps.iter().filter(|s| s["status"] == "done" && !was_done.contains(s["step"].as_str().unwrap_or(""))).map(|s| s["step"].as_str().unwrap_or("").to_string()).collect();
        self.plan = steps;
        let mut step_note = String::new();
        if !newly_done.is_empty() && cfg_b("step_checks", true) && !self.session_orig.is_empty() {
            let changed: Vec<PathBuf> = self.session_orig.keys().cloned().collect();
            let (rep, ok, n) = crate::checks::run_checks(&self.cwd, None, Some(&changed), &self.sh.stop, cfg_i("check_timeout", 300) as u64);
            if n > 0 && !ok {
                for s in self.plan.iter_mut() {
                    if newly_done.iter().any(|d| s["step"].as_str() == Some(d.as_str())) {
                        s["status"] = json!("doing");
                    }
                }
                self.notice(Level::Warn, "  ⎿ step checks failed - the step goes back to doing");
                step_note = format!("\n\n[harness] You marked a step done, but the project checks FAIL, so it is back to doing:\n{rep}\nFix the cause, then mark it done again.");
            } else if n > 0 {
                step_note = format!("\n\nChecks after this step: {}", rep.lines().filter(|l| l.starts_with("- PASS")).count());
                step_note = format!("{step_note} passed.");
            }
        }
        if let Some(g) = a["goal"].as_str().filter(|g| !g.trim().is_empty()) {
            self.goal = g.trim().to_string();
        }
        if let Some(k) = a["key_points"].as_array() {
            let k: Vec<String> = k.iter().filter_map(|v| v.as_str().map(String::from)).filter(|v| !v.trim().is_empty()).collect();
            if !k.is_empty() {
                self.key_points = k;
            }
        }
        self.emit_plan();
        let mut r = format!("Plan updated.\n{}{step_note}", self.plan_text());
        // ultracode: the plan is critiqued once before building, and every finished step is reviewed by a fresh agent
        if self.sh.ultra() {
            if !self.plan_critiqued && self.plan.len() >= 3 && self.sh.mode() != Mode::Plan {
                self.plan_critiqued = true;
                r += &format!("\n\n[ultracode] Before building, critique this plan:\n{PLAN_CHECK}\nIf it needs changes, send the revised plan; otherwise start the first step.");
            }
            if !newly_done.is_empty() && !self.step_orig.is_empty() {
                let diff = self.diff_of(&self.step_orig.clone());
                self.step_orig.clear();
                if let Some(f) = self.auto_review_as(&diff, &format!("Step just finished: {}", newly_done.join("; ")), "Step review") {
                    r += &format!("\n\n[ultracode] An independent reviewer checked the step you just finished and reports:\n{f}\nVerify each claim against the code; fix the real problems before the next step (set the step back to doing while you fix).");
                } else {
                    r += "\n\n[ultracode] Step review: no issues found.";
                }
            }
        }
        r
    }

    fn emit_plan(&self) {
        let steps = self.plan.iter().map(|s| Step {
            step: s["step"].as_str().unwrap_or("").into(),
            status: s["status"].as_str().unwrap_or("todo").into(),
            subs: s["subs"].as_array().map(|v| v.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default(),
        }).collect();
        self.emit(Ev::Plan { goal: self.goal.clone(), steps });
    }

    // ------------------------------------------------------------------ diffs, review agents, ultracode
    fn diff_of(&self, orig: &BTreeMap<PathBuf, Option<String>>) -> String {
        let mut out = String::new();
        for (p, old) in orig {
            let now = std::fs::read_to_string(p).ok();
            if now.as_deref() == old.as_deref() {
                continue;
            }
            let rel = self.tools.rel(p);
            let (d, _, _) = tools::diff(old.as_deref().unwrap_or(""), now.as_deref().unwrap_or(""));
            out += &format!("--- a/{rel}\n+++ b/{rel}\n{d}");
            if out.len() > 40000 {
                break;
            }
        }
        out
    }

    fn changed_lines(diff: &str) -> usize {
        diff.lines().filter(|l| (l.starts_with('+') || l.starts_with('-')) && !l.starts_with("+++") && !l.starts_with("---")).count()
    }

    /// A child conversation with a fresh context and its own tool set that does one job and returns a short
    /// report. Local only: it runs on the same model server (the main conversation's KV is parked meanwhile).
    fn subagent(&mut self, system: &str, task: &str, label: &str) -> Option<String> {
        self.subagent_with(system, task, label, &["read_file", "grep", "glob", "map"])
    }

    fn subagent_with(&mut self, system: &str, task: &str, label: &str, allowed: &[&str]) -> Option<String> {
        let defs: Vec<Value> = self.tool_defs.iter().filter(|t| allowed.contains(&t["function"]["name"].as_str().unwrap_or(""))).cloned().collect();
        let mut msgs = vec![json!({"role": "system", "content": format!("{system}\n\nWorking directory: {}", self.cwd.display())}), json!({"role": "user", "content": task})];
        let mut sub_tools = Tools::new(self.cwd.clone());
        let t0 = Instant::now();
        self.emit(Ev::Status(format!("{label}…")));
        for step in 0..cfg_i("subagent_steps", 30) {
            if self.sh.stopped() {
                self.emit(Ev::Status(String::new()));
                return None;
            }
            let (msg, _) = match self.complete(&msgs, Some(&defs), false) {
                Ok(x) => x,
                Err(e) => {
                    log(&format!("subagent {label} failed: {e}"));
                    self.emit(Ev::Status(String::new()));
                    return None;
                }
            };
            msgs.push(msg.clone());
            let calls = msg["tool_calls"].as_array().cloned().unwrap_or_default();
            if calls.is_empty() {
                self.emit(Ev::Status(String::new()));
                let rep = msg["content"].as_str().unwrap_or("").trim().to_string();
                return (!rep.is_empty()).then_some(rep);
            }
            for tc in calls {
                let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                let a = normalize(serde_json::from_str(tc["function"]["arguments"].as_str().unwrap_or("{}")).unwrap_or(json!({})));
                let r = if allowed.contains(&name.as_str()) { self.sub_tool(&mut sub_tools, &name, &a) } else { Err(anyhow::anyhow!("tool {name} is not available to this agent")) };
                msgs.push(json!({"role": "tool", "tool_call_id": tc["id"], "content": r.unwrap_or_else(|e| format!("Error: {e}"))}));
            }
            self.emit(Ev::Status(format!("{label}… step {} · {:.0}s", step + 1, t0.elapsed().as_secs_f64())));
        }
        msgs.push(json!({"role": "user", "content": "Out of steps: give your report now."}));
        let r = self.complete(&msgs, None, false).ok().map(|(m, _)| m["content"].as_str().unwrap_or("").trim().to_string());
        self.emit(Ev::Status(String::new()));
        r.filter(|s| !s.is_empty())
    }

    /// One tool call of a subagent. Writes go through the same safety rules and are tracked like the main agent's.
    fn sub_tool(&mut self, t: &mut Tools, name: &str, a: &Value) -> Result<String> {
        let g = |k: &str| a[k].as_str().unwrap_or("").to_string();
        let n = |k: &str| a[k].as_u64().unwrap_or(0) as usize;
        Ok(match name {
            "read_file" => t.read_file(&g("path"), n("offset"), n("limit"))?.0,
            "grep" => t.grep(&g("pattern"), &g("path"), a["glob"].as_str(), a["ignore_case"].as_bool().unwrap_or(false))?.0,
            "glob" => t.glob(&g("pattern"), &g("path"))?.0,
            "map" => crate::repomap::repo_map(&self.cwd, &g("path"), &g("query"), 7000).0,
            "run" => {
                let cmd = g("command");
                if let Some(why) = dangerous(&cmd) {
                    bail!("refused: {why}");
                }
                if self.sh.mode() != Mode::Auto && !safe_cmd(&cmd) {
                    bail!("this agent may only run read-only commands outside auto mode");
                }
                t.run(&cmd, if n("timeout") == 0 { 120 } else { n("timeout") as u64 }, &self.sh.stop).0
            }
            "write_file" | "edit_file" => {
                if self.sh.mode() != Mode::Auto {
                    bail!("agents may change files only in auto mode");
                }
                let (p, old, new) = if name == "write_file" { t.write_preview(&g("path"), &g("text"))? } else { t.edit_preview(&g("path"), &g("find"), &g("replace"), a["replace_all"].as_bool().unwrap_or(false))? };
                if !self.inside(&p) {
                    bail!("agents may only change files inside the project");
                }
                for m in [&mut self.turn_orig, &mut self.session_orig, &mut self.step_orig] {
                    m.entry(p.clone()).or_insert_with(|| old.clone());
                }
                t.apply_write(&p, &new)?;
                self.turn_changes += 1;
                let rel = t.rel(&p);
                if !self.changed.contains(&rel) {
                    self.changed.push(rel.clone());
                }
                format!("{} {rel}.", if old.is_none() { "Created" } else { "Edited" })
            }
            other => bail!("unknown tool {other}"),
        })
    }

    /// The agent tool: built-in kinds plus ~/.ink/agents/*.md and <project>/.ink/agents/*.md.
    fn run_agent_tool(&mut self, kind: &str, task: &str) -> (String, String) {
        let agents = load_agents(&self.cwd);
        let Some((_, prompt, tools)) = agents.iter().find(|(k, _, _)| k == kind).cloned() else {
            return (format!("Error: unknown agent kind {kind}. Kinds: {}", agents.iter().map(|a| a.0.clone()).collect::<Vec<_>>().join(", ")), "unknown kind".into());
        };
        if self.sh.mode() == Mode::Plan && tools.iter().any(|t| t == "write_file" || t == "edit_file") {
            return ("Error: plan mode: this agent can change files; use explore or review".into(), "plan mode".into());
        }
        let parked = self.park_main();
        let tl: Vec<&str> = tools.iter().map(String::as_str).collect();
        let rep = self.subagent_with(&prompt, task, &format!("Agent {kind}"), &tl);
        self.unpark_main(parked);
        match rep {
            Some(r) => { let first = short(r.lines().find(|l| !l.trim().is_empty()).unwrap_or(""), 110); (r, first) }
            None => ("Subagent failed: it gave no report (interrupted or the model call failed).".into(), "no report".into()),
        }
    }

    fn review_task(&self, diff: &str, extra: &str, focus: &str) -> String {
        let mut facts = String::new();
        for args in [&["log", "--oneline", "-2"][..], &["status", "--short"][..]] {
            if let Ok(o) = std::process::Command::new("git").args(args).current_dir(&self.cwd).output() {
                facts += &format!("git {}:\n{}\n", args.join(" "), String::from_utf8_lossy(&o.stdout).trim());
            }
        }
        let guide: String = std::fs::read_to_string(config::guides_dir().join("engineering-standard.md")).unwrap_or_default().chars().take(2200).collect();
        format!("Review this change.\n{}{extra}\n{focus}\n\nVerified host facts (trust these; do not claim they are otherwise):\n{}\n\nThe quality bar (report violations that matter, not style nits):\n{guide}\n\nDiff:\n{}",
                self.brief_text(false), if facts.is_empty() { "(none)".into() } else { facts }, &diff[..diff.len().min(30000)])
    }

    fn auto_review(&mut self, diff: &str) -> Option<String> {
        if config::cfg_str("auto_review").as_deref() == Some("off") {
            return None;
        }
        self.auto_review_as(diff, "", "Review")
    }

    fn auto_review_as(&mut self, diff: &str, extra: &str, label: &str) -> Option<String> {
        let lines = Self::changed_lines(diff);
        if lines < limits().review_min_lines {
            return None;
        }
        self.notice(Level::Info, format!("● {label} ({lines} changed lines)"));
        let task = self.review_task(diff, extra, "");
        let parked = self.park_main();
        let rep = self.subagent(REVIEW_PROMPT, &task, label);
        self.unpark_main(parked);
        let rep = rep?;
        if rep[..rep.len().min(300)].contains("NO_ISSUES") {
            self.notice(Level::Info, format!("  ⎿ {}: no issues found", label.to_lowercase()));
            return None;
        }
        self.notice(Level::Info, format!("  ⎿ {}: {}", label.to_lowercase(), short(rep.lines().find(|l| !l.trim().is_empty()).unwrap_or(""), 120)));
        Some(rep)
    }

    /// Ultracode final review: one reviewer per angle (correctness, tests, security, spec), then a fresh verifier
    /// checks every finding against the code and keeps only the confirmed ones.
    fn ultra_review(&mut self, diff: &str) -> Option<String> {
        let parked = self.park_main();
        let r = self.ultra_review_inner(diff);
        self.unpark_main(parked);
        r
    }

    fn ultra_review_inner(&mut self, diff: &str) -> Option<String> {
        let lines = Self::changed_lines(diff);
        if lines == 0 {
            return None;
        }
        self.notice(Level::Info, format!("● Ultracode review ({lines} changed lines · {} reviewers + verifier, one after another on the GPU)", ULTRA_ANGLES.len()));
        let mut all = Vec::new();
        for (angle, what) in ULTRA_ANGLES {
            if self.sh.stopped() {
                return None;
            }
            let task = self.review_task(diff, "", &format!("Your angle: {angle} - look ONLY for {what}."));
            match self.subagent(REVIEW_PROMPT, &task, &format!("Ultracode {angle} review")) {
                Some(r) if !r[..r.len().min(300)].contains("NO_ISSUES") => {
                    self.notice(Level::Info, format!("  ⎿ {angle}: {}", short(r.lines().find(|l| !l.trim().is_empty()).unwrap_or(""), 110)));
                    all.push(format!("[{angle}]\n{r}"));
                }
                Some(_) => self.notice(Level::Info, format!("  ⎿ {angle}: no issues")),
                None => self.notice(Level::Warn, format!("  ⎿ {angle}: the reviewer gave no report")),
            }
        }
        if all.is_empty() {
            self.notice(Level::Info, "  ⎿ ultracode review: no issues found");
            return None;
        }
        let task = format!("Several reviewers reported these findings about the diff below. Check EVERY finding against the actual code with your tools. \
Keep only findings that are real and matter; drop duplicates, speculation and style. Reply NO_ISSUES if none survive, otherwise the surviving findings \
numbered as `path:line - problem - why it is wrong - fix` (most severe first, max 8).\n\nFindings:\n{}\n\nDiff:\n{}", all.join("\n\n"), &diff[..diff.len().min(24000)]);
        let v = self.subagent(VERIFY_PROMPT, &task, "Ultracode verifier")?;
        if v[..v.len().min(300)].contains("NO_ISSUES") {
            self.notice(Level::Info, "  ⎿ verifier: none of the findings held up");
            return None;
        }
        let n = v.lines().filter(|l| l.trim_start().chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false)).count();
        self.notice(Level::Info, format!("  ⎿ verifier: {n} confirmed finding{}", if n == 1 { "" } else { "s" }));
        Some(v)
    }

    // ------------------------------------------------------------------ compaction
    fn compact(&mut self, focus: &str) {
        if self.messages.len() < 4 {
            return;
        }
        let mut msgs = self.messages.clone();
        msgs.push(json!({"role": "user", "content": format!("[harness] Summarize this conversation so work can continue in a fresh context: the user's requests and decisions (verbatim where it matters), the goal and key points, what was done (files changed and why), what was verified, the current state, open problems and the next steps. Be specific: paths, function names, commands, errors.{}", if focus.is_empty() { String::new() } else { format!(" Focus: {focus}") })}));
        self.hooks.simple("PreCompact", json!({"messages": self.messages.len()}));
        self.emit(Ev::Status("compacting the conversation…".into()));
        match self.complete(&msgs, None, false) {
            Ok((m, _)) => {
                let sum = m["content"].as_str().unwrap_or("").to_string();
                let sys = self.messages[0].clone();
                self.messages = vec![sys, json!({"role": "user", "content": format!("[Conversation summary - earlier messages were compacted]\n{sum}")}),
                                     json!({"role": "assistant", "content": "Understood - continuing from the summary. I'll re-read files before editing them."})];
                self.tools.forget();
                self.notice(Level::Info, format!("compacted: the conversation is now a {}-word summary", sum.split_whitespace().count()));
            }
            Err(e) => self.notice(Level::Error, format!("compact failed: {e}")),
        }
        self.emit(Ev::Status(String::new()));
        self.save();
    }

    // ------------------------------------------------------------------ sessions
    pub fn save(&self) {
        let _ = std::fs::create_dir_all(config::sess_dir());
        let mode = self.sh.mode();
        let d = json!({"cwd": self.cwd.to_string_lossy(), "profile": "qwen", "effort": self.sh.effort(), "plan": self.plan,
                       "goal": self.goal, "key_points": self.key_points, "requests": self.requests, "changed": self.changed,
                       "mode": if mode == Mode::Plan { "plan" } else { "build" }, "ultracode": self.sh.ultra(),
                       "ctx_used": self.ctx_used, "messages": self.messages});
        if let Err(e) = std::fs::write(&self.session_file, d.to_string()) {
            log(&format!("session save failed: {e}"));
        }
    }

    pub fn sessions(&self, n: usize) -> Vec<(PathBuf, Value)> {
        let mut fs: Vec<PathBuf> = std::fs::read_dir(config::sess_dir()).into_iter().flatten().flatten().map(|e| e.path())
            .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false)).collect();
        fs.sort();
        fs.reverse();
        fs.into_iter().take(n * 3).filter_map(|f| {
            let d: Value = serde_json::from_str(&std::fs::read_to_string(&f).ok()?).ok()?;
            d["messages"].is_array().then_some((f, d))
        }).take(n).collect()
    }

    /// Resume the newest session of this folder (or the given stem).
    pub fn resume(&mut self, which: Option<&str>) -> bool {
        let cwd = self.cwd.to_string_lossy().to_lowercase();
        let pick = self.sessions(60).into_iter().find(|(f, d)| match which {
            Some(stem) => f.file_stem().map(|s| s.to_string_lossy() == stem).unwrap_or(false),
            None => d["cwd"].as_str().map(|c| c.to_lowercase() == cwd).unwrap_or(false),
        });
        let Some((f, d)) = pick else { return false };
        self.messages = d["messages"].as_array().cloned().unwrap_or_default();
        if self.messages.is_empty() || self.messages[0]["role"] != "system" {
            self.messages.insert(0, json!({"role": "system", "content": self.system_prompt()}));
        }
        self.plan = d["plan"].as_array().cloned().unwrap_or_default();
        self.goal = d["goal"].as_str().unwrap_or("").into();
        self.key_points = d["key_points"].as_array().map(|v| v.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        self.requests = d["requests"].as_array().map(|v| v.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        self.changed = d["changed"].as_array().map(|v| v.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        self.ctx_used = d["ctx_used"].as_u64().unwrap_or(0);
        if let Some(e) = d["effort"].as_str().filter(|e| EFFORTS.contains(e)) {
            *self.sh.effort.lock().unwrap() = e.into();
        }
        self.sh.ultra.store(d["ultracode"].as_bool().unwrap_or(false), Ordering::Relaxed);
        if d["mode"] == "plan" {
            *self.sh.mode.lock().unwrap() = Mode::Plan;
        }
        if let Some(c) = d["cwd"].as_str().map(PathBuf::from).filter(|c| c.is_dir()) {
            self.cwd = c.clone();
            self.tools.cwd = c;
        }
        self.session_file = f;
        true
    }

    pub fn hello(&self) -> Ev {
        let resumed = self.messages.iter().filter(|m| m["role"] == "user" && !m["content"].as_str().unwrap_or("[").starts_with('[')).count();
        Ev::Hello { model: self.prof.title.clone(), cwd: self.cwd.display().to_string(),
                    session: self.session_file.file_stem().unwrap_or_default().to_string_lossy().into_owned(), resumed, ctx: self.prof.ctx }
    }

    /// Replay a resumed conversation's visible parts into the scrollback.
    pub fn replay(&self) {
        let start = self.messages.len().saturating_sub(40);
        for m in &self.messages[start..] {
            match m["role"].as_str() {
                Some("user") => {
                    let c = m["content"].as_str().unwrap_or("");
                    if !c.starts_with('[') {
                        self.emit(Ev::TurnStart(c.split("\n\n[playbook").next().unwrap_or(c).to_string()));
                    }
                }
                Some("assistant") => {
                    let c = m["content"].as_str().unwrap_or("");
                    if !c.is_empty() {
                        self.emit(Ev::Text(c.to_string()));
                        self.emit(Ev::TextEnd);
                    }
                }
                _ => {}
            }
        }
        if !self.plan.is_empty() {
            self.emit_plan();
        }
    }

    // ------------------------------------------------------------------ commands
    pub fn command(&mut self, name: &str, arg: &str) {
        let arg = arg.trim();
        match name {
            "help" => self.emit(Ev::Output(HELP.trim().to_string())),
            "effort" => {
                // normally applied by the UI on the shared state at once; this path is for typed /effort X
                if EFFORTS.contains(&arg) {
                    *self.sh.effort.lock().unwrap() = arg.into();
                    self.notice(Level::Info, format!("effort {arg}"));
                } else {
                    self.notice(Level::Info, format!("effort is {} · levels: {}", self.sh.effort(), EFFORTS.join(" ")));
                }
            }
            "ultracode" | "ultra" => match arg {
                "review" => self.ultrareview(),
                "off" => {
                    self.sh.ultra.store(false, Ordering::Relaxed);
                    self.notice(Level::Info, "ultracode off");
                }
                _ => {
                    let on = arg == "on" || !self.sh.ultra();
                    self.sh.ultra.store(on, Ordering::Relaxed);
                    self.notice(Level::Info, if on { "ultracode ON · max effort · plan critique · a review agent after every step · 4 reviewers + a verifier at the end" } else { "ultracode off" });
                }
            },
            "ultrareview" => self.ultrareview(),
            "review" => {
                let diff = self.diff_of(&self.session_orig.clone());
                match self.auto_review_as(&diff, "", "Review") {
                    Some(f) => self.emit(Ev::Output(f)),
                    None => self.notice(Level::Info, "review: nothing to report"),
                }
            }
            "plan" => {
                let m = if arg == "off" { Mode::Auto } else { Mode::Plan };
                *self.sh.mode.lock().unwrap() = m;
                self.notice(Level::Info, format!("mode: {}", m.name()));
            }
            "build" => {
                *self.sh.mode.lock().unwrap() = Mode::Auto;
                self.turn("[harness] The plan is approved. Build it now, step by step: small pieces, run each one, mark steps done as they pass, update the plan as you learn.");
            }
            "clear" => {
                self.save();
                let stem = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
                self.session_file = config::sess_dir().join(format!("{stem}.json"));
                self.reset();
                self.emit(Ev::Plan { goal: String::new(), steps: vec![] });
                self.notice(Level::Info, "new conversation");
            }
            "compact" => self.compact(arg),
            "sleep" | "dream" => {
                self.save();
                self.emit(Ev::Status("dreaming: reviewing this session for lessons worth remembering…".into()));
                let r = crate::dream::dream(&self.session_file, self.http.port);
                self.emit(Ev::Status(String::new()));
                match r {
                    Ok(w) if w.is_empty() => self.notice(Level::Info, "  nothing new worth remembering"),
                    Ok(w) => self.notice(Level::Info, format!("  remembered: {}", w.join(", "))),
                    Err(e) => self.notice(Level::Warn, format!("  dream failed: {e}")),
                }
            }
            "context" => self.notice(Level::Info, format!("context: {} / {} tokens · {} messages · compacts at {}", self.ctx_used, self.prof.ctx, self.messages.len(), self.compact_limit())),
            "resume" => {
                if arg.is_empty() {
                    let items = self.sessions(15).into_iter().map(|(f, d)| (
                        f.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
                        d["cwd"].as_str().unwrap_or("").to_string(),
                        short(d["requests"].as_array().and_then(|r| r.first()).and_then(|r| r.as_str()).unwrap_or(""), 70))).collect();
                    self.emit(Ev::Sessions(items));
                } else if self.resume(Some(arg)) {
                    self.emit(self.hello());
                    self.replay();
                } else {
                    self.notice(Level::Error, format!("no session {arg}"));
                }
            }
            "undo" => self.undo_turn(),
            "diff" => {
                let d = self.diff_of(&self.session_orig.clone());
                self.emit(Ev::Output(if d.is_empty() { "no changes this session".into() } else { d }));
            }
            _ => self.notice(Level::Warn, format!("unknown command /{name} - /help lists them")),
        }
        self.save();
    }

    /// On-demand deep review of this session's changes; offers to fix.
    fn ultrareview(&mut self) {
        let mut diff = self.diff_of(&self.session_orig.clone());
        if diff.is_empty() {
            if let Ok(o) = std::process::Command::new("git").args(["diff", "HEAD"]).current_dir(&self.cwd).output() {
                diff = String::from_utf8_lossy(&o.stdout).into_owned();
            }
        }
        if diff.trim().is_empty() {
            self.notice(Level::Info, "ultrareview: no changes to review (this session made none and git shows none)");
            return;
        }
        if !self.ensure_server() {
            return;
        }
        self.sh.busy.store(true, Ordering::Relaxed);
        let found = self.ultra_review(&diff);
        self.sh.busy.store(false, Ordering::Relaxed);
        let Some(f) = found else { return };
        self.emit(Ev::Output(format!("Ultrareview - verified findings:\n{f}")));
        if self.permit_fix() {
            self.turn(&format!("[ultrareview] Independent reviewers checked the current changes and a verifier confirmed these findings:\n{f}\n\nFix them (verify each against the code first), run the checks, then report in one short line per finding."));
        }
    }

    fn permit_fix(&mut self) -> bool {
        let (atx, arx) = mpsc::channel();
        *self.sh.answers.lock().unwrap() = Some(atx);
        self.ask_id += 1;
        let id = self.ask_id;
        self.emit(Ev::Ask { id, title: "Fix these findings now?".into(), detail: String::new(), always: String::new(), diff: String::new() });
        let a: Answer = arx.recv().unwrap_or(Answer { id, choice: "no".into(), text: String::new() });
        *self.sh.answers.lock().unwrap() = None;
        a.choice != "no"
    }

    fn undo_turn(&mut self) {
        if self.turn_orig.is_empty() {
            self.notice(Level::Info, "nothing to undo in the last turn");
            return;
        }
        let mut n = 0;
        for (p, old) in std::mem::take(&mut self.turn_orig) {
            match old {
                Some(t) => { let _ = std::fs::write(&p, t); }
                None => { let _ = std::fs::remove_file(&p); }
            }
            n += 1;
        }
        self.tools.forget();
        self.messages.push(json!({"role": "user", "content": "[The user undid the file changes of your last turn. Files may differ from what you saw: re-read before editing.]"}));
        self.messages.push(json!({"role": "assistant", "content": "Understood - I'll re-read files before changing them."}));
        self.notice(Level::Info, format!("undone: {n} file(s) restored"));
    }

    /// The engine loop: one op at a time (prompts queue in the UI; interrupt/effort/mode/steer act through Shared).
    pub fn run(mut self, rx: Receiver<Op>) {
        self.emit(self.hello());
        if self.messages.len() > 1 {
            self.replay();
        }
        // load the model while the user types the first prompt
        let ok = self.ensure_server();
        if ok {
            self.emit(Ev::Status(String::new()));
            if self.messages.len() > 1 {
                self.restore_kv();
            }
        }
        while let Ok(op) = rx.recv() {
            match op {
                Op::Prompt(t) => self.turn(&t),
                Op::Command(n, a) => {
                    self.sh.stop.store(false, Ordering::Relaxed);
                    self.command(&n, &a);
                    self.emit(Ev::TurnEnd { secs: 0.0, steps: 0, interrupted: false });
                }
                Op::Quit => break,
            }
        }
        self.save();
        // the dream: a detached memory review of this session (skipped for tiny sessions inside dream())
        if cfg_b("dream", true) && self.requests.len() >= 1 && self.http.health() {
            crate::dream::spawn(&self.session_file, self.http.port);
        }
        self.emit(Ev::Bye);
    }
}

const PLAN_CHECK: &str = "[harness] Before building, check the plan is solid:\n1. Every key point / requirement of the user is covered by a step.\n2. No open unknowns: you have read the code each step will touch; the stack and approach are decided.\n3. Every step is small, testable on its own, and says how it will be verified.\n4. Order: foundations first; each step leaves the project working.\nIf something is missing, fix it with the plan tool. If a decision is genuinely the user's (an ambiguous requirement, money, deploying, deleting data), ask them - end your reply with the question. Otherwise reply exactly: PLAN SOLID";

const REVIEW_PROMPT: &str = "You are a strict senior code reviewer. You get a goal and a diff. Look for REAL defects only: logic bugs, wrong conditions, off-by-one, missed edge cases the goal implies, callers broken by a changed signature/name (grep for them), state not updated, async/await mistakes, security problems (for Solidity: reentrancy, access control, unchecked transfers, rounding, randomness). Use the tools to verify each suspicion in the code before reporting it. Do not report style, naming, missing comments or speculative issues. Reply with NO_ISSUES if the change is correct, otherwise numbered findings: `path:line - problem - why it is wrong - suggested fix` (max 6, most severe first).";

const EXPLORE_PROMPT: &str = "You are a code explorer working for another agent. Investigate the codebase with map, grep, glob and read_file to answer the task. Be efficient: map/grep first, then read only the line ranges you need. Do not guess - every claim must come from code you read. Finish with a compact report: the answer, then the evidence as `path:line - what is there` bullets (max 15), then open questions. No preamble.";

const DEBUG_PROMPT: &str = "You are a debugger with fresh eyes. Another agent is stuck on one failing check and keeps trying fixes. You get the goal, the failure output and its diff. Find the ROOT CAUSE: read the failing test and the code it exercises, then decide which is wrong - the code, the test's expected value, or the test's assumptions (e.g. a simplified strategy vs a textbook number, rounding, randomness, order). Prove it with one small experiment using run (a one-off script or a single test), but do not edit any files. Report in at most 12 lines: Cause (one sentence), Evidence (what you ran and saw), Fix (exact file:line and code, or the corrected expected value with the reason).";

const TEST_PROMPT: &str = "You are a test engineer. Write focused tests for the task (follow the project's existing test style and runner: look at existing tests first), run them with `run`, fix the TESTS (never the code under test) until they correctly express the intended behaviour. Only create or edit test files. Report: files written, the command to run them, and which behaviours pass or fail (a failing test that reveals a real bug is a valuable result - describe the bug).";

const VERIFY_PROMPT: &str = "You are the final verifier of a code review. Reviewers can be wrong: for every finding, open the code it names and decide whether it is real. Be skeptical and precise; keep only confirmed, material defects.";

pub const HELP: &str = "
commands:
  /effort [level]     effort picker (none minimal low medium high max) - applies at once, even mid-turn (ctrl+e)
  /ultracode [on|off|review]  ultracode: max effort, plan critique, a reviewer after every step, 4 reviewers + verifier at the end
  /ultrareview        deep review of the current changes (4 angles + verifier), then offers to fix
  /review             one quick review of this session's changes
  /plan [off]         plan mode (read-only research + a plan) · /build executes it
  /build              approve the plan and build it
  /diff               this session's changes
  /undo               restore the files the last turn changed
  /compact [focus]    summarize the conversation to free context
  /context            context usage
  /sleep              review this session now and save lessons to memory (also runs after /quit)
  /clear              new conversation
  /resume [id]        list sessions / resume one
  /help               this help
  /quit               exit
keys: esc interrupts · shift+tab cycles auto → safe → plan · ctrl+enter (or alt+enter) steers the running turn · ↑ history";

/// (kind, system prompt, tools) - built-ins first, then ~/.ink/agents/*.md and <project>/.ink/agents/*.md
/// (front matter: name, description, tools: comma list).
pub fn load_agents(cwd: &Path) -> Vec<(String, String, Vec<String>)> {
    let ro = || vec!["read_file".to_string(), "grep".into(), "glob".into(), "map".into()];
    let mut v: Vec<(String, String, Vec<String>)> = vec![
        ("explore".into(), EXPLORE_PROMPT.into(), ro()),
        ("review".into(), REVIEW_PROMPT.into(), ro()),
        ("debug".into(), DEBUG_PROMPT.into(), [ro(), vec!["run".into()]].concat()),
        ("test".into(), TEST_PROMPT.into(), [ro(), vec!["run".into(), "write_file".into(), "edit_file".into()]].concat()),
    ];
    for d in [config::state().join("agents"), cwd.join(".ink").join("agents")] {
        let mut fs: Vec<PathBuf> = std::fs::read_dir(&d).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "md").unwrap_or(false)).collect();
        fs.sort();
        for f in fs {
            let t = std::fs::read_to_string(&f).unwrap_or_default();
            let (meta, body) = match t.strip_prefix("---").and_then(|r| r.split_once("\n---")) {
                Some((m, b)) => (m.to_string(), b.trim().to_string()),
                None => (String::new(), t.clone()),
            };
            let get = |k: &str| meta.lines().find_map(|l| l.split_once(':').filter(|(a, _)| a.trim().eq_ignore_ascii_case(k)).map(|(_, b)| b.trim().to_string()));
            let name: String = get("name").unwrap_or_else(|| f.file_stem().unwrap().to_string_lossy().into_owned()).to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' }).collect();
            let tools: Vec<String> = get("tools").map(|t| t.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()).unwrap_or_else(ro);
            v.retain(|a| a.0 != name);
            v.push((name, body, tools));
        }
    }
    v
}

fn agent_schema(agents: &[(String, String, Vec<String>)]) -> Value {
    let kinds: Vec<String> = agents.iter().map(|a| a.0.clone()).collect();
    let desc = format!("Delegate a self-contained job to a subagent with a fresh context; you get back only its short report, so your own context stays small. kinds: explore = read-only investigation (where something lives, how a flow works), returns file:line findings; review = independent review of a diff; debug = fresh-eyes root cause of one failing check (can run commands, no edits); test = write and run tests for given code (edits test files only){}. task: everything it needs (goal, files, what to report) - it cannot see this conversation. Use explore before reading many files yourself; use debug when stuck after two real attempts.",
        agents.iter().skip(4).map(|a| format!("; {}", a.0)).collect::<String>());
    json!({"type": "function", "function": {"name": "agent", "description": desc, "parameters": {"type": "object", "properties": {
        "kind": {"type": "string", "enum": kinds}, "task": {"type": "string"}}, "required": ["kind", "task"]}}})
}

pub fn dangerous_cmd(cmd: &str) -> Option<String> {
    dangerous(cmd).map(|w| w.to_string())
}

fn is_project(d: &Path) -> bool {
    ["package.json", ".git", "pyproject.toml", "foundry.toml", "Cargo.toml", "go.mod", "tsconfig.json", "hardhat.config.js", "hardhat.config.ts", "requirements.txt", "project.godot"]
        .iter().any(|m| d.join(m).exists())
}

fn safe_cmd(cmd: &str) -> bool {
    static RX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let rx = RX.get_or_init(|| regex::Regex::new(r"^\s*(ls|pwd|cat|head|tail|wc|echo|which|type|file|stat|du|df|tree|rg|grep|find|git (status|diff|log|show|branch|remote|rev-parse|ls-files|blame)|python3? --version|node --version|npm (ls|--version)|dir|Get-ChildItem|Get-Content)\b").unwrap());
    rx.is_match(cmd) && !regex::Regex::new(r"[>&|;]|\brm\b|\bdel\b|-delete\b|-exec\b").unwrap().is_match(cmd)
}

fn plan_safe(cmd: &str) -> bool {
    let rx = regex::Regex::new(r"^\s*(ls|pwd|cat|head|tail|wc|which|stat|du|df|tree|rg|grep|git (status|diff|log|show|branch|remote|rev-parse|ls-files|blame)|dir|Get-ChildItem|Get-Content)\b").unwrap();
    rx.is_match(cmd) && !regex::Regex::new(r"[>|&;]|\brm\b|\bdel\b|-delete|-exec\b").unwrap().is_match(cmd) && dangerous(cmd).is_none()
}

/// Irreversible destruction: refused even in auto mode.
fn dangerous(cmd: &str) -> Option<&'static str> {
    let pats: [(&str, &str); 8] = [
        (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+/(\s|$|\*)", "recursive delete of /"),
        (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+~(\s|$|/(\s|$))", "recursive delete of your home directory"),
        (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+[a-zA-Z]:[\\/](\s|$|\*)", "recursive delete of a drive"),
        (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+/[a-zA-Z]/(\s|$|\*)", "recursive delete of a drive (git-bash path)"),
        (r"\bgit\s+clean\s+(-\S+\s+)*-\S*f\S*", "git clean -f deletes uncommitted work irreversibly"),
        (r"\bRemove-Item\b[^\n]*(-Recurse\b|-r\b)[^\n]*['\x22]?[a-zA-Z]:[\\/]?(\s|$|\*)", "recursive delete of a drive (PowerShell)"),
        (r"\bformat\s+[a-zA-Z]:", "formatting a drive"),
        (r"\b(mkfs|dd\s+if=.*of=/dev/)", "overwriting a disk"),
    ];
    pats.iter().find(|(p, _)| regex::Regex::new(p).map(|r| r.is_match(cmd)).unwrap_or(false)).map(|(_, w)| *w)
}

/// Commands that reach outside this PC (publish, push, deploy, send): always asked.
fn outward_cmd(cmd: &str) -> bool {
    regex::Regex::new(r"\bgit\s+(-C\s+\S+\s+)*push\b|\bnpm\s+publish\b|\bcargo\s+publish\b|\bvercel\b|\bnetlify\s+deploy\b|\bfirebase\s+deploy\b|\bgh\s+(pr|issue|release)\s+(create|merge|comment)\b|\bcurl\b[^\n]*-X\s*(POST|PUT|DELETE)")
        .unwrap()
        .is_match(cmd)
}
