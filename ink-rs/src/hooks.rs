//! Settings + hooks (Claude Code style), same files and format as the Python ink:
//! ~/.ink/settings.json then <project>/.ink/settings.json (project wins; hook lists, ask and deny add up).
//! { "hooks": { "PreToolUse": [{"matcher": "edit_file|write_file", "command": "..."}], "PostToolUse": [...],
//!   "UserPromptSubmit": [...], "Stop": [...], "SessionStart": [...], "PreCompact": [...] },
//!   "ask": ["regex of commands that always need your OK"], "deny": ["regex of commands never run"] }
//! A hook gets the event as JSON on stdin and env INK_EVENT / INK_TOOL / INK_FILE / INK_PROJECT. Exit code 2 =
//! block (PreToolUse: refused; Stop: the turn continues with stderr as feedback; UserPromptSubmit: prompt refused).
//! stdout of PostToolUse / UserPromptSubmit / SessionStart hooks goes into the model's context. Other exit codes
//! are ignored (a broken hook never breaks ink). Timeout 60 s (per hook: "timeout").
use regex::Regex;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const EVENTS: [&str; 6] = ["PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop", "SessionStart", "PreCompact"];

pub struct Hooks {
    cwd: PathBuf,
    hooks: Value,
    pub ask: Vec<Regex>,
    pub deny: Vec<Regex>,
}

fn load(p: &Path) -> Value {
    std::fs::read_to_string(p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({}))
}

impl Hooks {
    pub fn new(cwd: &Path) -> Self {
        let (base, proj) = (load(&crate::config::state().join("settings.json")), load(&cwd.join(".ink").join("settings.json")));
        let mut hooks = serde_json::Map::new();
        for e in EVENTS {
            let mut v: Vec<Value> = base["hooks"][e].as_array().cloned().unwrap_or_default();
            v.extend(proj["hooks"][e].as_array().cloned().unwrap_or_default());
            hooks.insert(e.into(), Value::Array(v));
        }
        let rx = |k: &str| -> Vec<Regex> {
            base[k].as_array().into_iter().chain(proj[k].as_array()).flatten().filter_map(|x| x.as_str()).filter_map(|s| Regex::new(s).ok()).collect()
        };
        Hooks { cwd: cwd.to_path_buf(), hooks: Value::Object(hooks), ask: rx("ask"), deny: rx("deny") }
    }

    fn has(&self, e: &str) -> bool {
        self.hooks[e].as_array().map(|a| !a.is_empty()).unwrap_or(false)
    }

    /// -> (block reason, collected stdout)
    fn run(&self, event: &str, payload: Value, tool: &str, file: &str) -> (Option<String>, String) {
        let mut outs = Vec::new();
        for h in self.hooks[event].as_array().into_iter().flatten() {
            if let (Some(m), false) = (h["matcher"].as_str().filter(|m| !m.is_empty()), tool.is_empty()) {
                if !Regex::new(&format!("^(?:{m})$")).map(|r| r.is_match(tool)).unwrap_or(false) {
                    continue;
                }
            }
            let Some(cmd) = h["command"].as_str().filter(|c| !c.is_empty()) else { continue };
            let mut c = Command::new(crate::config::git_bash().unwrap_or_else(|| "bash".into()));
            c.arg("-c").arg(cmd).current_dir(&self.cwd)
                .env("INK_EVENT", event).env("INK_TOOL", tool).env("INK_FILE", file).env("INK_PROJECT", &self.cwd)
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
            crate::tools::hide_window(&mut c);
            let mut ch = match c.spawn() {
                Ok(ch) => ch,
                Err(e) => {
                    crate::config::log(&format!("hook {event} {cmd:?} failed: {e}"));
                    continue;
                }
            };
            let input = payload.to_string();
            if let Some(mut si) = ch.stdin.take() {
                std::thread::spawn(move || {
                    let _ = si.write_all(input.as_bytes());
                });
            }
            let (so, se) = (ch.stdout.take().unwrap(), ch.stderr.take().unwrap());
            let ro = std::thread::spawn(move || std::io::read_to_string(so).unwrap_or_default());
            let re = std::thread::spawn(move || std::io::read_to_string(se).unwrap_or_default());
            let limit = Duration::from_secs(h["timeout"].as_u64().unwrap_or(60));
            let t0 = Instant::now();
            let code = loop {
                match ch.try_wait() {
                    Ok(Some(st)) => break st.code(),
                    Ok(None) if t0.elapsed() > limit => {
                        crate::tools::kill_tree(ch.id());
                        let _ = ch.kill();
                        crate::config::log(&format!("hook {event} {cmd:?} timed out"));
                        break None;
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                    Err(_) => break None,
                }
            };
            let (out, err) = (ro.join().unwrap_or_default(), re.join().unwrap_or_default());
            if code == Some(2) {
                let r = if !err.trim().is_empty() { err } else if !out.trim().is_empty() { out } else { "blocked".into() };
                return (Some(r.trim().chars().take(2000).collect()), outs.join("\n"));
            }
            if !out.trim().is_empty() {
                outs.push(out.trim().chars().take(4000).collect::<String>());
            }
        }
        (None, outs.join("\n"))
    }

    pub fn pre_tool(&self, tool: &str, args: &Value) -> Option<String> {
        if !self.has("PreToolUse") {
            return None;
        }
        self.run("PreToolUse", json!({"event": "PreToolUse", "tool": tool, "args": args, "cwd": self.cwd}), tool, args["path"].as_str().unwrap_or("")).0
    }

    pub fn post_tool(&self, tool: &str, args: &Value, result: &str) -> String {
        if !self.has("PostToolUse") {
            return String::new();
        }
        let r: String = result.chars().take(8000).collect();
        self.run("PostToolUse", json!({"event": "PostToolUse", "tool": tool, "args": args, "result": r, "cwd": self.cwd}), tool, args["path"].as_str().unwrap_or("")).1
    }

    /// -> (blocked reason, extra context)
    pub fn prompt(&self, text: &str) -> (Option<String>, String) {
        if !self.has("UserPromptSubmit") {
            return (None, String::new());
        }
        self.run("UserPromptSubmit", json!({"event": "UserPromptSubmit", "prompt": text, "cwd": self.cwd}), "", "")
    }

    /// feedback if a Stop hook wants the turn to go on
    pub fn stop(&self, last: &str) -> Option<String> {
        if !self.has("Stop") {
            return None;
        }
        let l: String = last.chars().take(8000).collect();
        self.run("Stop", json!({"event": "Stop", "last_message": l, "cwd": self.cwd}), "", "").0
    }

    pub fn simple(&self, event: &str, extra: Value) -> String {
        if !self.has(event) {
            return String::new();
        }
        let mut p = extra;
        if !p.is_object() {
            p = json!({});
        }
        p["event"] = json!(event);
        p["cwd"] = json!(self.cwd);
        self.run(event, p, "", "").1
    }
}
