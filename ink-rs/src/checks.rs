//! Run-based verification: a fast syntax check after every edit, and the project's real checks (tests, compile,
//! typecheck, lint) - detected, or set in <project>/.ink/checks.json - with failures summarized for the model.
use regex::Regex;
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

fn rx(p: &'static str) -> Regex {
    Regex::new(p).unwrap()
}

/// Run argv with optional stdin; (exit code, stdout+stderr). A slow checker never blocks an edit: timeout = pass.
fn run(argv: &[&str], cwd: Option<&Path>, stdin: Option<&str>, timeout: u64) -> (i32, String) {
    let mut c = Command::new(argv[0]);
    c.args(&argv[1..]).stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() });
    if let Some(d) = cwd {
        c.current_dir(d);
    }
    crate::tools::hide_window(&mut c);
    let Ok(mut ch) = c.spawn() else { return (0, String::new()) };
    if let (Some(s), Some(mut si)) = (stdin, ch.stdin.take()) {
        let s = s.to_string();
        std::thread::spawn(move || { let _ = si.write_all(s.as_bytes()); });
    }
    let t0 = Instant::now();
    loop {
        match ch.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if t0.elapsed() > Duration::from_secs(timeout) => {
                crate::tools::kill_tree(ch.id());
                return (0, String::new());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(_) => return (0, String::new()),
        }
    }
    match ch.wait_with_output() {
        Ok(o) => (o.status.code().unwrap_or(1), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)).trim().to_string()),
        Err(_) => (0, String::new()),
    }
}

/// Syntax-check JS via stdin (`node --check file.js` silently passes broken ES modules).
fn node_check(code: &str, module: bool, label: &str, line_offset: usize) -> Option<String> {
    let (rc, out) = run(&["node", if module { "--input-type=module" } else { "--input-type=commonjs" }, "--check"], None, Some(code), 20);
    if rc == 0 {
        return None;
    }
    let line = Regex::new(r"\[stdin\]:(\d+)").unwrap().captures(&out).and_then(|c| c[1].parse::<usize>().ok()).map(|l| (l + line_offset).to_string()).unwrap_or("?".into());
    let lines: Vec<&str> = out.lines().collect();
    let msg = lines.iter().find(|l| l.contains("Error") && l.contains(':')).copied().or(lines.last().copied()).unwrap_or("syntax error");
    let caret = lines.iter().enumerate().find(|(i, l)| l.trim().starts_with('^') && *i > 0).map(|(i, l)| format!("{}\n{}\n", lines[i - 1].trim_end(), l.trim_end())).unwrap_or_default();
    Some(format!("{label}:{line}: {}\n{caret}", msg.trim()).trim_end().to_string())
}

/// None when the file looks fine (or can't be checked cheaply), else a short error report.
pub fn quick_check(p: &Path) -> Option<String> {
    let meta = std::fs::metadata(p).ok()?;
    if !meta.is_file() || meta.len() > 2_000_000 {
        return None;
    }
    let ext = p.extension()?.to_string_lossy().to_lowercase();
    let text = String::from_utf8_lossy(&std::fs::read(p).ok()?).into_owned();
    let name = p.file_name()?.to_string_lossy().into_owned();
    static ESM: OnceLock<Regex> = OnceLock::new();
    let esm = ESM.get_or_init(|| rx(r"(?m)^\s*(import\s|import\(|export\s)"));
    match ext.as_str() {
        "js" | "mjs" | "cjs" => node_check(&text, ext == "mjs" || (ext == "js" && esm.is_match(&text)), &name, 0),
        "html" | "htm" => {
            let tag = rx(r"(?is)<script\b([^>]*)>(.*?)</script>");
            let ty = rx(r#"type=['"](?:module|text/javascript)"#);
            let errs: Vec<String> = tag.captures_iter(&text).filter_map(|m| {
                let (attrs, code) = (m.get(1)?.as_str(), m.get(2)?);
                if attrs.contains("src=") || code.as_str().trim().is_empty() || (attrs.contains("type=") && !ty.is_match(attrs)) {
                    return None;
                }
                node_check(code.as_str(), attrs.contains("module"), &name, text[..code.start()].matches('\n').count())
            }).collect();
            (!errs.is_empty()).then(|| errs.join("\n"))
        }
        "json" => serde_json::from_str::<Value>(&text).err().map(|e| format!("{name}:{}: invalid JSON: {e}", e.line())),
        "py" => {
            let (rc, out) = run(&["python", "-c", "import sys,ast; ast.parse(open(sys.argv[1],encoding='utf-8',errors='replace').read(), sys.argv[1])", &p.to_string_lossy()], None, None, 20);
            (rc != 0 && !out.is_empty()).then(|| tail(&out, 1200))
        }
        "jsx" | "tsx" | "ts" => {
            let root = find_up(p.parent()?, "package.json")?;
            let lint = root.join("node_modules").join(".bin").join(if cfg!(windows) { "oxlint.cmd" } else { "oxlint" });
            if lint.exists() {
                let (rc, out) = run(&[&lint.to_string_lossy(), "--quiet", &p.to_string_lossy()], Some(&root), None, 20);
                return (rc != 0 && !out.is_empty()).then(|| tail(&out, 1500));
            }
            None
        }
        "sol" => sol_sanity(&text, &name),
        _ => None,
    }
}

/// No solc here: catch the cheap structural mistakes (unbalanced braces) that break the whole compile.
fn sol_sanity(text: &str, name: &str) -> Option<String> {
    let clean = Regex::new(r#"(?s)//[^\n]*|/\*.*?\*/|"(\\.|[^"\\])*"|'(\\.|[^'\\])*'"#).unwrap().replace_all(text, "");
    let mut depth: i64 = 0;
    for (i, ch) in clean.char_indices() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth < 0 {
                return Some(format!("{name}:{}: unbalanced '}}' (closes more blocks than were opened)", clean[..i].matches('\n').count() + 1));
            }
        }
    }
    if depth > 0 {
        return Some(format!("{name}: {depth} unclosed '{{' block(s) at end of file"));
    }
    if !Regex::new(r"(?m)^\s*pragma\s+solidity").unwrap().is_match(text) {
        return Some(format!("{name}: missing `pragma solidity` line"));
    }
    None
}

fn find_up(d: &Path, marker: &str) -> Option<PathBuf> {
    d.ancestors().find(|q| q.join(marker).exists()).map(Path::to_path_buf)
}

fn tail(s: &str, n: usize) -> String {
    if s.len() <= n { s.to_string() } else { format!("…\n{}", &s[s.len() - n..]) }
}

// ---------------------------------------------------------------- project checks
#[derive(Clone, Debug)]
pub struct Check {
    pub name: String,
    pub cmd: String,
    pub cwd: PathBuf,
}

pub fn project_checks(root: &Path) -> Vec<Check> {
    let cfgf = root.join(".ink").join("checks.json");
    if let Ok(t) = std::fs::read_to_string(&cfgf) {
        if let Ok(v) = serde_json::from_str::<Value>(&t) {
            return v["checks"].as_array().into_iter().flatten().filter_map(|it| {
                let (name, run, cwd) = match it {
                    Value::String(s) => (s.clone(), s.clone(), ".".to_string()),
                    o => (o["name"].as_str().or(o["run"].as_str())?.to_string(), o["run"].as_str()?.to_string(), o["cwd"].as_str().unwrap_or(".").to_string()),
                };
                Some(Check { name, cmd: run, cwd: crate::tools::normalize_path(&root.join(cwd)) })
            }).collect();
        }
    }
    let mut dirs = vec![root.to_path_buf()];
    let mut subs: Vec<PathBuf> = std::fs::read_dir(root).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.is_dir() && { let n = p.file_name().unwrap().to_string_lossy(); !n.starts_with('.') && n != "node_modules" }).collect();
    subs.sort();
    dirs.extend(subs.into_iter().take(30));
    let mut out: Vec<Check> = Vec::new();
    for d in dirs {
        for c in detect(&d, root) {
            if !out.iter().any(|o| o.cmd == c.cmd && o.cwd == c.cwd) {
                out.push(c);
            }
        }
    }
    out.truncate(6);
    out
}

fn detect(d: &Path, root: &Path) -> Vec<Check> {
    let rel = if d == root { ".".to_string() } else { d.file_name().unwrap().to_string_lossy().into_owned() };
    let mk = |n: &str, c: &str| Check { name: format!("{rel}: {n}"), cmd: c.into(), cwd: d.to_path_buf() };
    let mut res = Vec::new();
    let hh = ["hardhat.config.js", "hardhat.config.ts", "hardhat.config.cjs"].iter().any(|f| d.join(f).exists());
    if hh {
        res.push(mk("contracts compile", "npx hardhat compile --quiet"));
        if std::fs::read_dir(d.join("test")).map(|mut r| r.next().is_some()).unwrap_or(false) {
            res.push(mk("contract tests", "npx hardhat test"));
        }
    }
    if d.join("foundry.toml").exists() {
        res.push(mk("forge test", "forge test"));
    }
    if d.join("Cargo.toml").exists() {
        res.push(mk("cargo test", "cargo test --quiet"));
    }
    if let Ok(t) = std::fs::read_to_string(d.join("package.json")) {
        let pj: Value = serde_json::from_str(&t).unwrap_or(Value::Null);
        let sc = &pj["scripts"];
        if let Some(t) = sc["test"].as_str() {
            if !t.to_lowercase().contains("no test specified") && !hh {
                res.push(mk("tests", "npm test --silent"));
            }
        }
        if let Some(k) = ["typecheck", "type-check", "tsc"].iter().find(|k| sc[**k].is_string()) {
            res.push(mk(k, &format!("npm run {k} --silent")));
        } else if d.join("tsconfig.json").is_file() && d.join("node_modules").join("typescript").is_dir() {
            res.push(mk("typecheck", "npx tsc --noEmit"));
        }
        if sc["lint"].is_string() {
            res.push(mk("lint", "npm run lint --silent"));
        }
    }
    if (d.join("pyproject.toml").exists() || d.join("pytest.ini").exists())
        && (d.join("tests").is_dir() || std::fs::read_dir(d).into_iter().flatten().flatten().any(|e| e.file_name().to_string_lossy().starts_with("test")))
    {
        res.push(mk("pytest", "python -m pytest -q -x"));
    }
    res
}

fn clip(l: &str, n: usize) -> String {
    if l.chars().count() <= n { l.to_string() } else { l.chars().take(n).collect::<String>() + "…" }
}

/// What a model needs from a failing run: the failing tests and their errors, not the noise.
pub fn summarize_failure(out: &str, limit: usize) -> String {
    let lines: Vec<&str> = out.lines().collect();
    let notok = rx(r"^\s*not ok \d+");
    if lines.iter().any(|l| notok.is_match(l)) {
        let stop = rx(r"^\s*(ok|not ok) \d+|^\s*# Subtest|^\s*1\.\.\d+|^\s*# tests");
        let counts: Vec<String> = lines.iter().map(|l| l.trim()).filter(|l| rx(r"^#\s*(tests|pass|fail)\s+\d+").is_match(l)).map(String::from).collect();
        let mut blocks = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            if notok.is_match(lines[i]) && !lines[i].contains("# SKIP") {
                let mut blk = vec![clip(lines[i].trim(), 220)];
                let mut j = i + 1;
                while j < lines.len() && blk.len() < 14 && !stop.is_match(lines[j]) {
                    let s = lines[j].trim_end();
                    if !s.trim().is_empty() && s.trim() != "---" && s.trim() != "..." && !s.contains("duration_ms") && !s.contains("type: 'test'") && !s.contains("failureType") {
                        blk.push(clip(s, 220));
                    }
                    j += 1;
                }
                blocks.push(blk.join("\n"));
                i = j;
            } else {
                i += 1;
            }
        }
        let mut text = blocks.iter().take(6).cloned().collect::<Vec<_>>().join("\n\n");
        if blocks.len() > 6 {
            text += &format!("\n… {} more failing tests", blocks.len() - 6);
        }
        if !counts.is_empty() {
            text += &format!("\n{}", counts[counts.len().saturating_sub(3)..].join(" · "));
        }
        return cut(&text, limit);
    }
    let failing = rx(r"^\s*\d+ failing");
    let at = rx(r"^\s+at ");
    let at_keep = rx(r"(test|contracts)[\\/]");
    if let Some(k) = lines.iter().position(|l| failing.is_match(l)) {
        let text = lines[k..].iter().filter(|x| !x.trim().is_empty() && !(at.is_match(x) && !at_keep.is_match(x))).map(|x| clip(x, 220)).collect::<Vec<_>>().join("\n");
        return cut(&text, limit);
    }
    let fail = Regex::new(r"(?i)(✖|✗|×|FAIL|not ok|Error|failed|failing|AssertionError|expected|Exception|Traceback|panicked)").unwrap();
    let lines: Vec<String> = lines.iter().map(|l| clip(l, 220)).collect();
    let mut keep = std::collections::BTreeSet::new();
    for (i, l) in lines.iter().enumerate() {
        if fail.is_match(l) {
            keep.extend(i.saturating_sub(2)..(i + 4).min(lines.len()));
        }
    }
    let body = keep.iter().map(|&i| lines[i].clone()).collect::<Vec<_>>().join("\n");
    let tl = lines[lines.len().saturating_sub(15)..].join("\n");
    let text = if !body.is_empty() && !body.contains(&tl) { format!("{body}\n…\n{tl}") } else if body.is_empty() { tl } else { body };
    if text.len() <= limit { text } else { format!("{}\n…\n{}", head_chars(&text, limit / 2), tail_chars(&text, limit / 2)) }
}

fn cut(t: &str, limit: usize) -> String {
    if t.len() <= limit { t.to_string() } else { format!("{}\n…", head_chars(t, limit)) }
}
fn head_chars(t: &str, n: usize) -> String {
    t.chars().take(n).collect()
}
fn tail_chars(t: &str, n: usize) -> String {
    let v: Vec<char> = t.chars().collect();
    v[v.len().saturating_sub(n)..].iter().collect()
}

/// Only the checks covering the changed files: each file belongs to the deepest check dir containing it.
pub fn relevant(checks: Vec<Check>, changed: &[PathBuf]) -> Vec<Check> {
    let mut dirs: Vec<PathBuf> = checks.iter().map(|c| c.cwd.clone()).collect();
    dirs.sort_by_key(|d| std::cmp::Reverse(d.as_os_str().len()));
    dirs.dedup();
    let mut hit = std::collections::HashSet::new();
    for f in changed {
        if let Some(d) = dirs.iter().find(|d| f.starts_with(d)) {
            hit.insert(d.clone());
        }
    }
    checks.into_iter().filter(|c| hit.contains(&c.cwd)).collect()
}

/// -> (report, all ok, number run)
pub fn run_checks(root: &Path, only: Option<&str>, changed: Option<&[PathBuf]>, stop: &AtomicBool, timeout: u64) -> (String, bool, usize) {
    let mut checks = project_checks(root);
    if let Some(o) = only.filter(|o| !o.is_empty()) {
        let o = o.to_lowercase();
        let f: Vec<Check> = checks.iter().filter(|c| c.name.to_lowercase().contains(&o) || c.cmd.to_lowercase().contains(&o)).cloned().collect();
        if !f.is_empty() {
            checks = f;
        }
    } else if let Some(ch) = changed {
        checks = relevant(checks, ch);
        if checks.is_empty() {
            return ("No project checks cover the changed files.".into(), true, 0);
        }
    }
    if checks.is_empty() {
        return ("No project checks found (no test script, cargo/hardhat/foundry config or .ink/checks.json). Verify by running the code directly, or create .ink/checks.json with the commands to run.".into(), true, 0);
    }
    let ansi = rx(r"\x1b\[[0-9;?]*[A-Za-z]");
    let passed = rx(r"(?:# pass|passing)\s*\(?(\d+)|(\d+)\s+passing|(\d+) passed");
    let (mut parts, mut ok_all) = (Vec::new(), true);
    let n = checks.len();
    for c in checks {
        if stop.load(Ordering::Relaxed) {
            parts.push(format!("- {}: skipped (interrupted)", c.name));
            continue;
        }
        let t0 = Instant::now();
        let mut cmd = match crate::config::git_bash() {
            Some(b) => { let mut x = Command::new(b); x.arg("-c").arg(&c.cmd); x }
            None => { let mut x = Command::new("powershell"); x.args(["-NoProfile", "-Command", &c.cmd]); x }
        };
        cmd.current_dir(&c.cwd).env("NO_COLOR", "1").env("FORCE_COLOR", "0").env("CI", "1").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        crate::tools::hide_window(&mut cmd);
        let (rc, out) = match cmd.spawn() {
            Err(e) => (127, format!("check command not runnable: {e}")),
            Ok(mut ch) => {
                let (mut so, mut se) = (ch.stdout.take().unwrap(), ch.stderr.take().unwrap());
                let a = std::thread::spawn(move || { let mut v = Vec::new(); let _ = std::io::Read::read_to_end(&mut so, &mut v); v });
                let b = std::thread::spawn(move || { let mut v = Vec::new(); let _ = std::io::Read::read_to_end(&mut se, &mut v); v });
                let rc = loop {
                    if let Ok(Some(s)) = ch.try_wait() {
                        break s.code().unwrap_or(1);
                    }
                    if t0.elapsed() > Duration::from_secs(timeout) || stop.load(Ordering::Relaxed) {
                        crate::tools::kill_tree(ch.id());
                        let _ = ch.kill();
                        break 124;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                };
                let mut o = a.join().unwrap_or_default();
                o.extend(b.join().unwrap_or_default());
                let mut t = ansi.replace_all(&String::from_utf8_lossy(&o), "").into_owned();
                if rc == 124 {
                    t += &format!("\ntimed out after {timeout}s (or interrupted)");
                }
                (rc, t)
            }
        };
        let secs = t0.elapsed().as_secs_f64();
        if rc == 0 {
            let np = passed.captures(&out).and_then(|m| m.iter().skip(1).flatten().next().map(|x| x.as_str().to_string()));
            parts.push(format!("- PASS {} ({}, {secs:.0}s{})", c.name, c.cmd, np.map(|n| format!(", {n} passed")).unwrap_or_default()));
        } else {
            ok_all = false;
            parts.push(format!("- FAIL {} ({}, exit {rc}, {secs:.0}s):\n{}", c.name, c.cmd, summarize_failure(&out, 2500)));
        }
    }
    (parts.join("\n"), ok_all, n)
}
