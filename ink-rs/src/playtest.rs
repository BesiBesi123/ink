//! playtest: opens a browser game/page in headless Chrome (inkcode/playtest.mjs, run with node), plays it with
//! scripted input and returns a compact text report.
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub fn schema() -> Value {
    json!({"type": "function", "function": {"name": "playtest", "description": "Open a browser game/page in headless Chrome, play it with scripted input, and get a text report: PASS/FAIL, load time, fps, canvas/WebGL info, screen stats, uncaught exceptions with file:line, console errors/warnings, failed requests, and one result line per step. page = .html file (served over http so ES modules work) or http URL. Steps: {\"wait\":ms} {\"key\":\"ArrowRight\",\"ms\":800} (hold; key can be a list for combos; names: arrows, a-z, 0-9, Space, Enter, Escape, Shift, Tab) {\"type\":\"text\"} {\"click\":[x,y] or \"css selector\"} {\"drag\":[x1,y1,x2,y2]} {\"eval\":\"js\"} {\"expect\":\"js\",\"label\":\"...\"} (assert truthy) {\"wait_for\":\"js\",\"timeout\":ms} {\"screenshot\":\"shot.png\"}. Example steps: [{\"wait\":500},{\"eval\":\"window.game.player\"},{\"key\":\"ArrowRight\",\"ms\":800},{\"expect\":\"window.game.player.x > 100\",\"label\":\"player moves right\"}]",
        "parameters": {"type": "object", "properties": {
            "page": {"type": "string", "description": "html file path (relative to cwd) or http(s) URL"},
            "root": {"type": "string", "description": "optional folder to serve (default: the html file's folder)"},
            "seconds": {"type": "number", "description": "minimum run time after load, default 3"},
            "size": {"type": "string", "description": "viewport WxH, default 1280x720"},
            "steps": {"type": "array", "items": {"type": "object"}, "description": "input/check steps, run in order"}},
        "required": ["page"]}}})
}

fn script() -> PathBuf {
    crate::config::app_dir().join("playtest.mjs")
}

pub fn available() -> bool {
    script().is_file()
}

fn kill_tagged_chrome(tag: &str) {
    let ps = format!("Get-CimInstance Win32_Process -Filter \"Name='chrome.exe' or Name='msedge.exe'\" | Where-Object {{ $_.CommandLine -like '*playtest-{tag}-*' }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}");
    let mut c = Command::new("powershell");
    c.args(["-NoProfile", "-Command", &ps]).stdout(Stdio::null()).stderr(Stdio::null());
    crate::tools::hide_window(&mut c);
    let _ = c.status();
    for e in std::fs::read_dir(std::env::temp_dir()).into_iter().flatten().flatten() {
        if e.file_name().to_string_lossy().starts_with(&format!("playtest-{tag}-")) {
            for _ in 0..5 {
                let _ = std::fs::remove_dir_all(e.path());
                if !e.path().exists() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
}

/// -> (report, summary). Never fails: errors come back as report text.
pub fn run(a: &Value, cwd: &Path, timeout: u64, stop: &AtomicBool) -> (String, String) {
    let t0 = Instant::now();
    let page = ["page", "url", "file", "path"].iter().find_map(|k| a[*k].as_str().filter(|s| !s.is_empty())).map(String::from);
    let Some(page) = page else { return ("playtest error: give page (an .html file path or http URL)".into(), "playtest: bad arguments".into()) };
    let mut steps = a["steps"].clone();
    if let Some(s) = steps.as_str() {
        match serde_json::from_str::<Value>(s) {
            Ok(v) => steps = v,
            Err(_) => return ("playtest error: steps must be a JSON array of step objects".into(), "playtest: bad arguments".into()),
        }
    }
    if steps.is_object() {
        steps = json!([steps]);
    }
    if steps.is_null() {
        steps = json!([]);
    }
    if !steps.is_array() {
        return ("playtest error: steps must be a list".into(), "playtest: bad arguments".into());
    }
    if !available() {
        return (format!("playtest error: {} not found", script().display()), "playtest: missing".into());
    }
    let abs = |p: &str| -> String {
        let pb = PathBuf::from(p);
        let full = if pb.is_absolute() { pb } else { cwd.join(pb) };
        crate::tools::normalize_path(&std::fs::canonicalize(&full).unwrap_or(full)).to_string_lossy().into_owned()
    };
    let lower = page.to_lowercase();
    let page = if ["http:", "https:", "data:", "about:", "file:"].iter().any(|p| lower.starts_with(p)) { page } else { abs(&page) };
    let tag: String = format!("{:x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() ^ std::process::id() as u128).chars().rev().take(10).collect();
    let mut cfg = json!({"page": page, "steps": steps, "cwd": cwd, "profile_tag": tag, "timeout": timeout.saturating_sub(15).max(20)});
    for k in ["seconds", "size", "width", "height", "gpu", "ascii"] {
        if !a[k].is_null() && a[k] != json!("") {
            cfg[k] = a[k].clone();
        }
    }
    if let Some(r) = a["root"].as_str().or(a["serve_root"].as_str()).filter(|s| !s.is_empty()) {
        cfg["root"] = json!(abs(r));
    }
    let cfg_path = std::env::temp_dir().join(format!("playtest-cfg-{tag}.json"));
    if let Err(e) = std::fs::write(&cfg_path, cfg.to_string()) {
        return (format!("playtest error: {e}"), "playtest: error".into());
    }
    let mut c = Command::new("node");
    c.arg(script()).arg(&cfg_path).current_dir(cwd).env("PLAYTEST_WATCH_STDIN", "1")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    crate::tools::hide_window(&mut c);
    let mut ch = match c.spawn() {
        Ok(ch) => ch,
        Err(e) => {
            let _ = std::fs::remove_file(&cfg_path);
            return (format!("playtest error: node could not start: {e}"), "playtest: node missing".into());
        }
    };
    let (mut so, mut se) = (ch.stdout.take().unwrap(), ch.stderr.take().unwrap());
    let ro = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = so.read_to_end(&mut b);
        b
    });
    let re = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = se.read_to_end(&mut b);
        b
    });
    let mut stdin = ch.stdin.take();
    let mut reason: Option<String> = None;
    let code = loop {
        if let Ok(Some(st)) = ch.try_wait() {
            break st.code();
        }
        if stop.load(Ordering::Relaxed) {
            reason = Some("stopped".into());
        } else if t0.elapsed().as_secs() > timeout {
            reason = Some(format!("timed out after {timeout}s"));
        }
        if reason.is_some() {
            // playtest.mjs sees EOF on stdin, closes Chrome and its profile, exits
            drop(stdin.take());
            let t1 = Instant::now();
            while t1.elapsed() < Duration::from_secs(15) && matches!(ch.try_wait(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(200));
            }
            if matches!(ch.try_wait(), Ok(None)) {
                crate::tools::kill_tree(ch.id());
                let _ = ch.kill();
            }
            break None;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    let mut raw = ro.join().unwrap_or_default();
    raw.extend(re.join().unwrap_or_default());
    let _ = std::fs::remove_file(&cfg_path);
    let leftovers = std::fs::read_dir(std::env::temp_dir()).into_iter().flatten().flatten().any(|e| e.file_name().to_string_lossy().starts_with(&format!("playtest-{tag}-")));
    if reason.is_some() || leftovers {
        kill_tagged_chrome(&tag);
    }
    let text = String::from_utf8_lossy(&raw).replace("\r\n", "\n").trim().to_string();
    if let Some(r) = reason {
        return (format!("playtest {r} (Chrome was closed)\n{text}").trim().to_string(), format!("playtest {r}"));
    }
    let text = if text.is_empty() { format!("playtest error: no output (node exit {})", code.unwrap_or(-1)) } else { text };
    let mut ls = text.lines();
    let first = ls.next().unwrap_or("").to_string();
    let summary = if first.starts_with("PASS") || first.starts_with("FAIL") {
        format!("playtest {} in {:.0}s: {}", &first[..4], t0.elapsed().as_secs_f64(), ls.next().unwrap_or(""))
    } else {
        format!("playtest: {}", crate::config::short(&first, 120))
    };
    (text, summary)
}
