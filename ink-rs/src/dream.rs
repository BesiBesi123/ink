//! Sleep/dream: after a session the model rereads a condensed transcript and proposes durable lessons as JSON;
//! this code writes them (one fact per file in ~/.ink/memory plus a line in MEMORY.md, append-only), so a bad
//! reply can't touch anything else. Runs detached after /quit (`ink dream <session.json>`) or with /sleep.
//! A dream holds the model's single slot: any new user turn kills it first (stop()).
use crate::config::{self, log};
use crate::llm::Http;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::AtomicBool;

const MAX_TRANSCRIPT: usize = 40000;
const MAX_NOTES: usize = 5;

const PROMPT: &str = "You are Ink's memory. Below is a condensed transcript of a finished coding session, then the current memory notes.

Decide what is worth remembering for FUTURE sessions. Good notes: the user's preferences and corrections (how they want things done), project facts that are not obvious from the code (where things live, how to build/run/deploy, constraints), and lessons (an approach that failed and why, a gotcha, a fix that worked). Bad notes: details of this one task, things the code or git history already shows, guesses.

Rules:
- At most {n} notes. Fewer is better. If nothing is worth keeping, return an empty list.
- Skip anything the current memory already says.
- To add to an existing file, use its exact file name: your content is APPENDED to that file, so write only the new facts (never repeat or rewrite what is there). If the session proved an existing fact wrong, add a line starting with \"Correction:\".
- For a new topic, use a new file name. Each note: short, specific, one topic. Lessons say what to do next time.

Reply with ONLY a JSON object, no other text:
{\"notes\": [{\"file\": \"kebab-name.md\", \"title\": \"Short title\", \"hook\": \"one-line summary for the index\", \"content\": \"the note in markdown\"}]}

=== SESSION ({cwd}) ===
{transcript}

=== CURRENT MEMORY ===
{memory}";

fn existing(dir: &Path) -> String {
    let idx = std::fs::read_to_string(dir.join("MEMORY.md")).unwrap_or_else(|_| "(empty)".into());
    let mut parts = vec![format!("MEMORY.md:\n{idx}")];
    let mut fs: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "md").unwrap_or(false) && p.file_name().map(|n| n != "MEMORY.md").unwrap_or(false)).collect();
    fs.sort();
    let mut total = 0;
    for f in fs {
        let t = std::fs::read_to_string(&f).unwrap_or_default();
        total += t.len();
        if total > 8000 {
            break;
        }
        parts.push(format!("--- {}\n{t}", f.file_name().unwrap().to_string_lossy()));
    }
    parts.join("\n\n")
}

fn transcript(messages: &[Value]) -> (String, usize) {
    let ex = crate::recall::exchanges(messages);
    let text = ex.join("\n\n");
    if text.len() <= MAX_TRANSCRIPT {
        return (text, ex.len());
    }
    let head = ex.first().cloned().unwrap_or_default();
    let keep = MAX_TRANSCRIPT.saturating_sub(head.len());
    let mut cut = text.len() - keep;
    while !text.is_char_boundary(cut) {
        cut += 1;
    }
    (format!("{head}\n\n[... middle of the session omitted ...]\n\n{}", &text[cut..]), ex.len())
}

fn parse(reply: &str) -> Vec<Value> {
    let (Some(a), Some(b)) = (reply.find('{'), reply.rfind('}')) else { return vec![] };
    if b <= a {
        return vec![];
    }
    let v: Value = serde_json::from_str(&reply[a..=b]).unwrap_or(json!({}));
    v["notes"].as_array().cloned().unwrap_or_default().into_iter().filter(|n| n["content"].as_str().map(|c| !c.trim().is_empty()).unwrap_or(false)).take(MAX_NOTES).collect()
}

fn write(dir: &Path, notes: &[Value]) -> Vec<String> {
    let _ = std::fs::create_dir_all(dir);
    let idx = dir.join("MEMORY.md");
    let mut lines: Vec<String> = std::fs::read_to_string(&idx).map(|t| t.lines().map(String::from).collect()).unwrap_or_else(|_| vec!["# Ink memory".into()]);
    let mut written = vec![];
    for n in notes {
        let raw = n["file"].as_str().unwrap_or("").to_lowercase();
        let raw = raw.strip_suffix(".md").unwrap_or(&raw);
        let mut name: String = raw.chars().map(|c| if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' { c } else { '-' }).collect();
        while name.contains("--") {
            name = name.replace("--", "-");
        }
        let name: String = name.trim_matches('-').chars().take(60).collect();
        if name.is_empty() || name == "memory" {
            continue;
        }
        let f = dir.join(format!("{name}.md"));
        let title = n["title"].as_str().filter(|t| !t.trim().is_empty()).unwrap_or(&name).trim().to_string();
        let body = n["content"].as_str().unwrap_or("").trim().to_string();
        if f.exists() {
            // never rewrite a note: append, so a bad dream can't erase what was known
            let old = std::fs::read_to_string(&f).unwrap_or_default();
            if old.contains(&body) {
                continue;
            }
            let _ = std::fs::write(&f, format!("{}\n\nAdded {}:\n{body}\n", old.trim_end(), chrono::Local::now().format("%Y-%m-%d")));
        } else {
            let _ = std::fs::write(&f, format!("# {title}\n{body}\n"));
        }
        let fname = format!("{name}.md");
        if !lines.iter().any(|l| l.contains(&format!("]({fname})"))) {
            lines.push(format!("- [{title}]({fname}) - {}", n["hook"].as_str().unwrap_or("").trim()));
        }
        written.push(fname);
    }
    let _ = std::fs::write(&idx, format!("{}\n", lines.join("\n").trim_end()));
    written
}

/// Reflect on one session; -> memory files written.
pub fn dream(session: &Path, port: u16) -> anyhow::Result<Vec<String>> {
    let data: Value = serde_json::from_str(&std::fs::read_to_string(session)?)?;
    let messages = data["messages"].as_array().cloned().unwrap_or_default();
    crate::recall::index_session(session, data["cwd"].as_str().unwrap_or(""), &messages);
    let nm = messages.len();
    if data["dreamed_at_msgs"].as_u64() == Some(nm as u64) {
        return Ok(vec![]);
    }
    let (tr, nex) = transcript(&messages);
    let ncalls: usize = messages.iter().map(|m| m["tool_calls"].as_array().map(|a| a.len()).unwrap_or(0)).sum();
    if nex < 2 && ncalls < 6 {
        return Ok(vec![]);
    }
    let dir = config::memory_dir();
    let prompt = PROMPT.replace("{n}", &MAX_NOTES.to_string()).replace("{cwd}", data["cwd"].as_str().unwrap_or("")).replace("{memory}", &existing(&dir)).replace("{transcript}", &tr);
    let body = json!({"model": "local", "max_tokens": 4000, "temperature": 0.6, "stream": true, "messages": [{"role": "user", "content": prompt}],
                      "chat_template_kwargs": {"reasoning_effort": "low"}});
    let stop = AtomicBool::new(false);
    let (msg, _) = Http { port }.chat(&body, &stop, |_| {})?;
    let notes = parse(msg["content"].as_str().unwrap_or(""));
    let written = if notes.is_empty() { vec![] } else { write(&dir, &notes) };
    // re-read: the session may have been saved meanwhile
    let mut d: Value = serde_json::from_str(&std::fs::read_to_string(session)?)?;
    d["dreamed_at_msgs"] = json!(nm);
    d["dreamed"] = json!(chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string());
    std::fs::write(session, d.to_string())?;
    log(&format!("dream {}: {:?}", session.display(), written));
    Ok(written)
}

fn pid_file() -> std::path::PathBuf {
    config::state().join("dream-rs.pid")
}

/// off for headless (-p) runs
pub static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Start a detached `ink dream <session>` that outlives this process.
pub fn spawn(session: &Path, port: u16) {
    if OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let Ok(exe) = std::env::current_exe() else { return };
    let mut c = std::process::Command::new(exe);
    c.arg("dream").arg(session).env("INK_PORT", port.to_string())
        .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0000_0008 | 0x0000_0200 | 0x0800_0000); // DETACHED_PROCESS | NEW_PROCESS_GROUP | NO_WINDOW
    }
    if let Ok(ch) = c.spawn() {
        let _ = std::fs::write(pid_file(), ch.id().to_string());
    }
}

/// A running dream holds the model slot: kill it before the user's own work (closing its connection makes the
/// server cancel the request).
pub fn stop() {
    let Ok(pid) = std::fs::read_to_string(pid_file()).map(|t| t.trim().parse::<u32>().unwrap_or(0)) else { return };
    let _ = std::fs::remove_file(pid_file());
    if pid == 0 || pid == std::process::id() {
        return;
    }
    let out = std::process::Command::new("tasklist").args(["/FI", &format!("PID eq {pid}"), "/NH"]).output();
    if out.map(|o| String::from_utf8_lossy(&o.stdout).to_lowercase().contains("ink.exe")).unwrap_or(false) {
        crate::tools::kill_tree(pid);
        log(&format!("stopped background dream {pid}"));
    }
}

pub fn run_detached(session: &Path, port: u16) {
    let _ = std::fs::write(pid_file(), std::process::id().to_string());
    if let Err(e) = dream(session, port) {
        log(&format!("dream failed: {e}"));
    }
    if std::fs::read_to_string(pid_file()).map(|t| t.trim() == std::process::id().to_string()).unwrap_or(false) {
        let _ = std::fs::remove_file(pid_file());
    }
}
