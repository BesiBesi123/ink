//! Code mode: the model writes Python that calls INK's MCP tools as functions (inkcode/codemode + servers/).
//! The script runs in the existing Python sandbox host (run_code: MCP proxy with personal-data masking, output
//! capped); this side starts it, enforces stop/timeout on the whole process tree and returns its output.
use serde_json::{json, Value};
use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const BRIDGE: &str = r#"
import json, sys
sys.path.insert(0, sys.argv[1])
from codemode.sandbox import run_code
code = open(sys.argv[2], encoding="utf-8").read()
res, summ = run_code(code, sys.argv[3], int(sys.argv[4]))
sys.stdout.write("\n@@INK_CODE@@" + json.dumps({"res": res, "summ": summ}))
"#;

pub fn available() -> bool {
    crate::config::app_dir().join("codemode").join("sandbox.py").is_file()
}

pub fn schema() -> Value {
    json!({"type": "function", "function": {"name": "code", "description": "Run Python (full access: files, subprocess, network) with MCP tools as functions. Only what you print() comes back, with emails/phones/names masked as [EMAIL_1] etc. Preloaded: search_tools(q), save_skill(name, code, description, usage), list_skills().",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["code"]}}})
}

pub const PROMPT: &str = "\n\nCode mode (the `code` tool) - for MCP tools, big data and anything repetitive:\n- MCP tools are Python functions, one file each under servers/<server>/<tool>.py. Don't guess them: print(search_tools(\"keywords\")) first, then import only what you need (the result gives the import line).\n- Saved skills come first in search_tools results. Reuse one before writing new code; after new code works, save_skill(...) it.\n- Filter, aggregate, loop, retry and poll in code; print only the rows or fields you need, never whole tables, logs or documents.\n- Personal data comes back as [EMAIL_1], [PHONE_1], [NAME_1]. Pass those placeholders as-is to tools; the real values are filled in outside your view.";

/// -> (output for the model, summary)
pub fn run(code: &str, project: &std::path::Path, timeout: u64, stop: &AtomicBool) -> (String, String) {
    let app = crate::config::app_dir();
    let f = std::env::temp_dir().join(format!("ink-code-{}-{}.py", std::process::id(), Instant::now().elapsed().as_nanos() ^ std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()));
    if let Err(e) = std::fs::write(&f, code) {
        return (format!("Error: {e}"), "error".into());
    }
    let mut c = Command::new("python");
    c.args(["-B", "-X", "utf8", "-c", BRIDGE]).arg(&app).arg(&f).arg(project).arg(timeout.to_string())
        .current_dir(project).env("PYTHONIOENCODING", "utf-8").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    crate::tools::hide_window(&mut c);
    let mut ch = match c.spawn() {
        Ok(ch) => ch,
        Err(e) => {
            let _ = std::fs::remove_file(&f);
            return (format!("Error: python could not start: {e}"), "error".into());
        }
    };
    let (mut so, mut se) = (ch.stdout.take().unwrap(), ch.stderr.take().unwrap());
    let ro = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = so.read_to_string(&mut s);
        s
    });
    let re = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = se.read_to_string(&mut s);
        s
    });
    let t0 = Instant::now();
    let mut killed = None;
    loop {
        if let Ok(Some(_)) = ch.try_wait() {
            break;
        }
        if stop.load(Ordering::Relaxed) {
            killed = Some("interrupted by user");
        } else if t0.elapsed().as_secs() > timeout + 15 {
            killed = Some("timed out");
        }
        if killed.is_some() {
            crate::tools::kill_tree(ch.id());
            let _ = ch.kill();
            let _ = ch.wait();
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let (out, err) = (ro.join().unwrap_or_default(), re.join().unwrap_or_default());
    let _ = std::fs::remove_file(&f);
    if let Some(k) = killed {
        return (format!("[{k}]"), k.into());
    }
    match out.rsplit_once("@@INK_CODE@@").and_then(|(_, j)| serde_json::from_str::<Value>(j).ok()) {
        Some(v) => (v["res"].as_str().unwrap_or("").to_string(), v["summ"].as_str().unwrap_or("").to_string()),
        None => (format!("Error: the code-mode host failed:\n{}", crate::config::short(&format!("{out}\n{err}"), 3000)), "error".into()),
    }
}
