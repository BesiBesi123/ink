//! The model's tools: read_file, grep, glob, edit_file, write_file, run. Same semantics as the Python ink
//! (dedup of unchanged re-reads, read-before-edit, fuzzy trailing-whitespace match, line edits refused on a stale
//! read, a persistent shell cwd, output caps).
use crate::config::{git_bash, limits};
use anyhow::{anyhow, bail, Result};
use regex::Regex;
use serde_json::{json, Value};
use sha1::{Digest, Sha1};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime};

pub const SKIP_DIRS: [&str; 10] = [".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next", ".cache", "target"];

fn tool(name: &str, desc: &str, props: Value, req: &[&str]) -> Value {
    json!({"type": "function", "function": {"name": name, "description": desc,
           "parameters": {"type": "object", "properties": props, "required": req}}})
}

pub fn schemas() -> Vec<Value> {
    let (s, i, b) = (json!({"type": "string"}), json!({"type": "integer"}), json!({"type": "boolean"}));
    let shell = if cfg!(windows) && git_bash().is_some() {
        "Run a bash command (Git Bash on Windows; cwd persists between calls). "
    } else if cfg!(windows) {
        "Run a PowerShell command. "
    } else {
        "Run a bash command (cwd persists between calls). "
    };
    vec![
        tool("read_file", "Read a text file (numbered lines). Use offset/limit for big files.",
             json!({"file": s, "offset": i, "limit": i}), &["file"]),
        tool("edit_file", "In file, replace the exact text `find` with `replace`. `find` must match exactly once \
(include surrounding lines to make it unique) unless replace_all is true. OR give lines (e.g. \"40-52\", the numbers \
read_file showed) instead of find to replace exactly those lines - refused if the file changed since you read it. \
Read the file first.",
             json!({"file": s, "find": s, "lines": s, "replace": s, "replace_all": b}), &["file", "replace"]),
        tool("write_file", "Create a file, or overwrite it completely, with text.", json!({"file": s, "text": s}), &["file", "text"]),
        tool("run", &format!("{shell}Output is truncated. Default timeout 120s."), json!({"command": s, "timeout": i}), &["command"]),
        tool("grep", "Search file contents with a regex (ripgrep). Returns path:line:text.",
             json!({"pattern": s, "path": s, "glob": s, "ignore_case": b}), &["pattern"]),
        tool("glob", "Find files by glob pattern, e.g. **/*.py. Newest first.", json!({"pattern": s, "path": s}), &["pattern"]),
        tool("map", "Map the code: files ranked by importance with their functions/classes/contracts and line numbers. path = a dir (default .) or ONE file for its full outline. query = words to find related files and symbols, e.g. 'reward stake'. Use it first in unfamiliar code, then read_file only the line ranges you need.", json!({"path": s, "query": s}), &[]),
        tool("recall", "Search your memory of past sessions and saved notes (keyword search). Use it when the user refers to earlier work, or you need a detail that was lost when the conversation was compacted.", json!({"query": s}), &["query"]),
        tool("web", "Search the web (query) or read a page (url). Returns titles/urls/snippets, or the page as text. Use it for docs, error messages, library APIs and versions you are unsure about.", json!({"query": s, "url": s}), &[]),
        tool("check", "Run the project's checks (tests, compile, typecheck, lint - detected, or .ink/checks.json) and get \
failures only. only = run just the checks whose name/command contains this word, e.g. 'contract'.", json!({"only": s}), &[]),
        tool("plan", "Write or revise your task checklist; send the whole list each time. Use it for any task with 3+ \
steps, BEFORE starting work. goal: what the user wants and what counts as done. key_points: the user's requirements, \
constraints and decisions you must not forget (short, one per item). These are pinned: you will be reminded of them as \
you work. Revise as you go: mark steps done, add steps you discover, rewrite or drop steps when findings change the \
approach. The step you are working on gets subs - 2-6 concrete sub-steps - and you update them live as you go. Exactly \
one step should be 'doing'. The last step should verify the result.",
             json!({"goal": s, "key_points": {"type": "array", "items": s},
                    "steps": {"type": "array", "items": {"type": "object", "properties": {
                        "step": s, "status": {"type": "string", "enum": ["todo", "doing", "done", "dropped"]},
                        "subs": {"type": "array", "items": s}}, "required": ["step", "status"]}}}),
             &["steps"]),
    ]
}

pub const READ_ONLY: [&str; 8] = ["read_file", "grep", "glob", "plan", "map", "web", "agent", "recall"];

/// Argument aliases models use (file_path, path, filename ... -> path).
pub fn normalize(mut a: Value) -> Value {
    if let Some(o) = a.as_object_mut() {
        for k in ["file", "file_path", "filepath", "filename", "path"] {
            if let Some(v) = o.remove(k) {
                o.entry("path").or_insert(v);
            }
        }
        for (from, to) in [("old_string", "find"), ("new_string", "replace"), ("content", "text"), ("cmd", "command")] {
            if let Some(v) = o.remove(from) {
                o.entry(to).or_insert(v);
            }
        }
    }
    a
}

pub struct Tools {
    pub cwd: PathBuf,
    pub read_paths: HashSet<PathBuf>,
    read_hash: HashMap<PathBuf, String>,
    shift: HashMap<PathBuf, (usize, i64)>,
    pending_shift: Option<(PathBuf, usize, i64)>,
    seen: HashMap<(PathBuf, usize, usize), (String, u8)>,
}

fn sha(b: &[u8]) -> String {
    let mut h = Sha1::new();
    h.update(b);
    format!("{:x}", h.finalize())
}

pub fn trunc_middle(s: &str, limit: usize) -> String {
    if s.len() <= limit {
        return s.to_string();
    }
    let head: String = s.chars().take(limit * 2 / 5).collect();
    let tail: String = { let v: Vec<char> = s.chars().collect(); v[v.len().saturating_sub(limit * 3 / 5)..].iter().collect() };
    format!("{head}\n… [{} chars cut] …\n{tail}", s.len() - limit)
}

impl Tools {
    pub fn new(cwd: PathBuf) -> Self {
        Tools { cwd, read_paths: HashSet::new(), read_hash: HashMap::new(), shift: HashMap::new(), pending_shift: None, seen: HashMap::new() }
    }

    /// The context lost the file contents (compaction / rewind): re-reads must return full text again.
    pub fn forget(&mut self) {
        self.read_paths.clear();
        self.seen.clear();
        self.read_hash.clear();
        self.shift.clear();
    }

    pub fn path(&self, p: &str) -> PathBuf {
        let mut p = p.trim().trim_matches('"').to_string();
        if let Some(rest) = p.strip_prefix("~/") {
            p = crate::config::home().join(rest).to_string_lossy().into_owned();
        }
        if cfg!(windows) {
            let b = p.as_bytes();
            if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b'/' {
                p = format!("{}:{}", b[1] as char, &p[2..]);
            }
        }
        let q = PathBuf::from(&p);
        let full = if q.is_absolute() { q } else { self.cwd.join(q) };
        normalize_path(&full)
    }

    pub fn rel(&self, p: &Path) -> String {
        p.strip_prefix(&self.cwd).map(|r| r.to_string_lossy().replace('\\', "/")).unwrap_or_else(|_| p.to_string_lossy().into_owned())
    }

    pub fn read_file(&mut self, path: &str, offset: usize, limit: usize) -> Result<(String, String)> {
        let lim = limits();
        let p = self.path(path);
        if p.is_dir() {
            let mut items: Vec<_> = std::fs::read_dir(&p)?.flatten().collect();
            items.sort_by_key(|e| (!e.path().is_dir(), e.file_name().to_string_lossy().to_lowercase()));
            let n = items.len().min(200);
            let body = items[..n].iter().map(|e| e.file_name().to_string_lossy().into_owned() + if e.path().is_dir() { "/" } else { "" }).collect::<Vec<_>>().join("\n");
            return Ok((body, format!("{n} entries")));
        }
        if !p.exists() {
            bail!("File not found: {}", p.display());
        }
        let raw = std::fs::read(&p)?;
        if raw[..raw.len().min(8000)].contains(&0) {
            bail!("{} is a binary file", p.display());
        }
        let text = String::from_utf8_lossy(&raw);
        let lines: Vec<&str> = text.lines().collect();
        let offset = offset.max(1);
        let limit = if limit == 0 { lim.read_lines } else { limit };
        let chunk: Vec<&str> = lines.iter().skip(offset - 1).take(limit).copied().collect();
        let mut body = Vec::new();
        let mut size = 0;
        for (k, l) in chunk.iter().enumerate() {
            let i = offset + k;
            let l = if l.chars().count() > 400 { l.chars().take(400).collect::<String>() + "…" } else { l.to_string() };
            size += l.len() + 8;
            if size > lim.read_chars {
                body.push(format!("… stopped at line {i} (output cap); continue with offset={i}"));
                break;
            }
            body.push(format!("{i:>5}\t{l}"));
        }
        self.read_paths.insert(p.clone());
        self.read_hash.insert(p.clone(), sha(&raw));
        self.shift.remove(&p);
        let end = offset + chunk.len().max(1) - 1;
        if end < lines.len() && !body.last().map(|b| b.starts_with('…')).unwrap_or(false) {
            body.push(format!("… {} more lines (file has {}); continue with offset={}", lines.len() - end, lines.len(), end + 1));
        }
        if lines.is_empty() {
            body = vec!["(empty file)".into()];
        }
        let text = body.join("\n");
        let key = (p.clone(), offset, limit);
        let h = sha(text.as_bytes());
        if let Some((ph, n)) = self.seen.get(&key) {
            if *ph == h && *n == 0 && text.len() > 600 {
                self.seen.insert(key, (h, 1));
                return Ok((format!("[unchanged since you last read {} lines {offset}-{end}: that content is already above in this \
conversation, so it was not sent again. If you can't find it, call read_file again and you will get the full text.]", self.rel(&p)),
                    "unchanged (dedup)".into()));
            }
        }
        self.seen.insert(key, (h, 0));
        let summ = if chunk.len() < lines.len() { format!("Read {} lines (of {})", chunk.len(), lines.len()) } else { format!("Read {} lines", chunk.len()) };
        Ok((text, summ))
    }

    pub fn grep(&self, pattern: &str, path: &str, glob: Option<&str>, ignore_case: bool) -> Result<(String, String)> {
        let lim = limits();
        let p = self.path(if path.is_empty() { "." } else { path });
        let mut lines: Vec<String> = Vec::new();
        let mut cmd = Command::new("rg");
        cmd.args(["--line-number", "--no-heading", "--color", "never", "--max-columns", "200", "--max-columns-preview", "--max-count"])
            .arg(lim.grep_per_file.to_string());
        if ignore_case {
            cmd.arg("-i");
        }
        if let Some(g) = glob.filter(|g| !g.is_empty()) {
            cmd.args(["--glob", g]);
        }
        cmd.arg("-e").arg(pattern).arg(&p).current_dir(&self.cwd);
        hide_window(&mut cmd);
        match cmd.output() {
            Ok(o) => {
                if o.status.code() == Some(2) && !o.stderr.is_empty() {
                    bail!("{}", String::from_utf8_lossy(&o.stderr).chars().take(500).collect::<String>());
                }
                lines = String::from_utf8_lossy(&o.stdout).lines().map(String::from).collect();
            }
            Err(_) => {
                // no ripgrep: a plain walk
                let rx = regex::RegexBuilder::new(pattern).case_insensitive(ignore_case).build()?;
                let gl = glob.and_then(|g| glob::Pattern::new(g).ok());
                for f in walk(&p, 20000) {
                    if let Some(g) = &gl {
                        if !g.matches(&f.file_name().unwrap_or_default().to_string_lossy()) {
                            continue;
                        }
                    }
                    if let Ok(t) = std::fs::read_to_string(&f) {
                        for (n, l) in t.lines().enumerate() {
                            if rx.is_match(l) {
                                lines.push(format!("{}:{}:{}", f.display(), n + 1, l.chars().take(300).collect::<String>()));
                            }
                        }
                    }
                    if lines.len() > 400 {
                        break;
                    }
                }
            }
        }
        let cwd = format!("{}{}", self.cwd.display(), std::path::MAIN_SEPARATOR);
        let mut lines: Vec<String> = lines.into_iter().map(|l| l.strip_prefix(&cwd).map(String::from).unwrap_or(l)).collect();
        let n = lines.len();
        if n > lim.grep_matches {
            lines.truncate(lim.grep_matches);
            lines.push(format!("… {} more matches; narrow the pattern or path", n - lim.grep_matches));
        }
        Ok((if lines.is_empty() { "No matches.".into() } else { lines.join("\n") }, format!("{n} matches")))
    }

    pub fn glob(&self, pattern: &str, path: &str) -> Result<(String, String)> {
        let p = self.path(if path.is_empty() { "." } else { path });
        let pat = p.join(pattern.replace('\\', "/")).to_string_lossy().replace('\\', "/");
        let mut hits: Vec<(SystemTime, PathBuf)> = Vec::new();
        for f in glob::glob(&pat)?.flatten() {
            if f.strip_prefix(&p).map(|r| r.components().any(|c| SKIP_DIRS.contains(&c.as_os_str().to_string_lossy().as_ref()))).unwrap_or(false) {
                continue;
            }
            let t = f.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
            hits.push((t, f));
            if hits.len() > 2000 {
                break;
            }
        }
        hits.sort_by(|a, b| b.0.cmp(&a.0));
        let n = hits.len();
        let show = limits().glob_show;
        let mut res: Vec<String> = hits.iter().take(show).map(|(_, f)| self.rel(f) + if f.is_dir() { "/" } else { "" }).collect();
        if n > show {
            res.push(format!("… {} more", n - show));
        }
        Ok((if res.is_empty() { "No files found.".into() } else { res.join("\n") }, format!("{n} files")))
    }

    fn check_read(&self, p: &Path) -> Result<()> {
        if p.exists() && !self.read_paths.contains(p) {
            bail!("Read {} with read_file before modifying it.", p.file_name().unwrap_or_default().to_string_lossy());
        }
        Ok(())
    }

    /// Replace lines a-b (1-based, inclusive): refused when the file changed since the model read it.
    pub fn line_edit(&mut self, path: &str, lines: &str, new: &str) -> Result<(PathBuf, Option<String>, String)> {
        let p = self.path(path);
        if !p.exists() {
            bail!("File not found: {}", p.display());
        }
        self.check_read(&p)?;
        static RX: OnceLock<Regex> = OnceLock::new();
        let rx = RX.get_or_init(|| Regex::new(r"^\s*(\d+)\s*(?:[-:]\s*(\d+))?\s*$").unwrap());
        let m = rx.captures(lines).ok_or_else(|| anyhow!("lines must look like \"40-52\" (or \"40\" for one line)"))?;
        let a: usize = m[1].parse()?;
        let b: usize = m.get(2).map(|x| x.as_str()).unwrap_or(&m[1]).parse()?;
        let raw = std::fs::read(&p)?;
        if let Some(h) = self.read_hash.get(&p) {
            if *h != sha(&raw) {
                bail!("{} changed since you read it (by a command, a hook or the user). read_file it again and use the new line numbers.",
                      p.file_name().unwrap_or_default().to_string_lossy());
            }
        }
        if let Some((after, d)) = self.shift.get(&p) {
            if a > *after {
                bail!("Your earlier edit moved the lines below {after} by {d:+}: lines {a}-{b} from your read are now {}-{}. Re-read, or use lines={}-{}.",
                      a as i64 + d, b as i64 + d, a as i64 + d, b as i64 + d);
            }
        }
        let text = String::from_utf8_lossy(&raw).into_owned();
        let nl = if text.contains("\r\n") { "\r\n" } else { "\n" };
        let rows: Vec<&str> = text.split(nl).collect();
        if a < 1 || b < a || b > rows.len() {
            bail!("lines {a}-{b} out of range (file has {} lines)", rows.len());
        }
        let norm = new.replace("\r\n", "\n");
        let mut new_rows: Vec<&str> = if new.is_empty() { vec![] } else { norm.split('\n').collect() };
        if new_rows.last() == Some(&"") && norm.ends_with('\n') {
            new_rows.pop();
        }
        let mut out: Vec<&str> = rows[..a - 1].to_vec();
        out.extend(&new_rows);
        out.extend(&rows[b..]);
        self.pending_shift = Some((p.clone(), b, new_rows.len() as i64 - (b - a + 1) as i64));
        Ok((p, Some(text.clone()), out.join(nl)))
    }

    pub fn edit_preview(&self, path: &str, find: &str, replace: &str, all: bool) -> Result<(PathBuf, Option<String>, String)> {
        let p = self.path(path);
        if !p.exists() {
            if find.is_empty() {
                return Ok((p, None, replace.to_string()));
            }
            bail!("File not found: {}", p.display());
        }
        self.check_read(&p)?;
        let text = String::from_utf8_lossy(&std::fs::read(&p)?).into_owned();
        let crlf = text.contains("\r\n");
        let fix = |s: &str| if crlf { s.replace("\r\n", "\n").replace('\n', "\r\n") } else { s.to_string() };
        let (mut old, new) = (fix(find), fix(replace));
        if old == new {
            bail!("find and replace are identical.");
        }
        let mut n = if old.is_empty() { 0 } else { text.matches(&old).count() };
        if n == 0 {
            match fuzzy(&text, &old) {
                Some(f) => {
                    old = f;
                    n = 1;
                }
                None => bail!("`find` text not found in the file. Re-read the file and copy the exact text (including indentation).{}", hint(&text, &old)),
            }
        }
        if n > 1 && !all {
            bail!("`find` text occurs {n} times; add more surrounding context or set replace_all.");
        }
        let out = if all { text.replace(&old, &new) } else { text.replacen(&old, &new, 1) };
        Ok((p, Some(text), out))
    }

    pub fn write_preview(&self, path: &str, content: &str) -> Result<(PathBuf, Option<String>, String)> {
        let p = self.path(path);
        self.check_read(&p)?;
        let old = if p.exists() { Some(String::from_utf8_lossy(&std::fs::read(&p)?).into_owned()) } else { None };
        let mut c = content.to_string();
        if old.as_deref().map(|o| o.contains("\r\n")).unwrap_or(false) && !c.contains("\r\n") {
            c = c.replace('\n', "\r\n");
        }
        Ok((p, old, c))
    }

    pub fn apply_write(&mut self, p: &Path, text: &str) -> Result<()> {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(p, text.as_bytes())?;
        self.read_paths.insert(p.to_path_buf());
        self.read_hash.insert(p.to_path_buf(), sha(text.as_bytes()));
        if let Some((k, after, d)) = self.pending_shift.take() {
            if k == p && d != 0 {
                let e = self.shift.entry(k).or_insert((after, 0));
                e.0 = e.0.min(after);
                e.1 += d;
            }
        }
        Ok(())
    }

    /// A shell command; the shell's final cwd becomes the tools' cwd. Killed (whole tree) on timeout or interrupt.
    pub fn run(&mut self, command: &str, timeout: u64, stop: &AtomicBool) -> (String, String) {
        let t = if timeout > 1200 { (timeout / 1000).max(1) } else { timeout };
        let timeout = t.clamp(3, crate::config::cfg_i("run_max_seconds", 1800) as u64);
        let marker = "__INK_CWD__";
        let mut cmd = match git_bash() {
            Some(bash) => {
                let script = format!("trap 'printf \"\\n{marker}%s\\n\" \"$(pwd -W 2>/dev/null || pwd)\"' EXIT\n{command}\n");
                let mut c = Command::new(bash);
                c.arg("-c").arg(script);
                c
            }
            None => {
                let script = format!("{command}\n$__ec=$LASTEXITCODE\nWrite-Output \"`n{marker}$((Get-Location).Path)\"\nexit $__ec");
                let mut c = Command::new("powershell");
                c.args(["-NoProfile", "-NonInteractive", "-Command", &script]);
                c
            }
        };
        cmd.current_dir(&self.cwd)
            .env("PYTHONIOENCODING", "utf-8").env("PYTHONUNBUFFERED", "1").env("GIT_PAGER", "cat").env("PAGER", "cat")
            .env("NO_COLOR", "1").env("TERM", "dumb")
            .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        hide_window(&mut cmd);
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => return (format!("Error: could not start the shell: {e}"), "error".into()),
        };
        let mut so = child.stdout.take().unwrap();
        let mut se = child.stderr.take().unwrap();
        let ho = std::thread::spawn(move || { let mut v = Vec::new(); let _ = so.read_to_end(&mut v); v });
        let he = std::thread::spawn(move || { let mut v = Vec::new(); let _ = se.read_to_end(&mut v); v });
        let t0 = Instant::now();
        let mut killed = None;
        let code = loop {
            if let Ok(Some(st)) = child.try_wait() {
                break st.code();
            }
            if t0.elapsed() > Duration::from_secs(timeout) {
                killed = Some(format!("timed out after {timeout}s"));
            } else if stop.load(Ordering::Relaxed) {
                killed = Some("interrupted by user".to_string());
            }
            if killed.is_some() {
                kill_tree(child.id());
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let mut out = ho.join().unwrap_or_default();
        out.extend(he.join().unwrap_or_default());
        let mut text = String::from_utf8_lossy(&out).replace("\r\n", "\n");
        if let Some(i) = text.rfind(marker) {
            let nc = text[i + marker.len()..].trim().to_string();
            if !nc.is_empty() && Path::new(&nc).is_dir() {
                self.cwd = normalize_path(Path::new(&nc));
                text.truncate(i);
            }
        }
        static ANSI: OnceLock<Regex> = OnceLock::new();
        let text = ANSI.get_or_init(|| Regex::new(r"\x1b\[[0-9;?]*[A-Za-z]").unwrap()).replace_all(&text, "").trim_end().to_string();
        let mut res = trunc_middle(&text, limits().run_chars);
        if res.is_empty() {
            res = "(no output)".into();
        }
        let summ = match (&killed, code) {
            (Some(k), _) => { res += &format!("\n[{k}]"); k.clone() }
            (None, Some(c)) if c != 0 => { res += &format!("\n[exit code {c}]"); format!("exit {c}") }
            _ => "ok".into(),
        };
        (res, summ)
    }
}

pub fn hide_window(_c: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        _c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
}

pub fn kill_tree(pid: u32) {
    if cfg!(windows) {
        let mut c = Command::new("taskkill");
        c.args(["/PID", &pid.to_string(), "/T", "/F"]).stdout(Stdio::null()).stderr(Stdio::null());
        hide_window(&mut c);
        let _ = c.status();
    } else {
        let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
    }
}

pub fn normalize_path(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            std::path::Component::ParentDir => { out.pop(); }
            std::path::Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

pub fn walk(root: &Path, cap: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if root.is_file() {
        return vec![root.to_path_buf()];
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                if !SKIP_DIRS.contains(&name.as_str()) {
                    stack.push(p);
                }
            } else {
                out.push(p);
                if out.len() >= cap {
                    return out;
                }
            }
        }
    }
    out
}

/// Match ignoring trailing whitespace per line (models drop it); the exact original span, if unique.
fn fuzzy(text: &str, old: &str) -> Option<String> {
    let want: Vec<&str> = old.trim_matches(|c| c == '\r' || c == '\n').lines().map(str::trim_end).collect();
    if want.is_empty() {
        return None;
    }
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let found: Vec<usize> = (0..(lines.len() + 1).saturating_sub(want.len()))
        .filter(|&i| (0..want.len()).all(|j| lines[i + j].trim_end() == want[j]))
        .collect();
    if found.len() != 1 {
        return None;
    }
    let span: String = lines[found[0]..found[0] + want.len()].concat();
    Some(if old.ends_with('\n') { span } else { span.trim_end_matches(['\r', '\n']).to_string() })
}

fn hint(text: &str, old: &str) -> String {
    let first = match old.lines().map(str::trim).find(|l| !l.is_empty()) {
        Some(f) => f,
        None => return String::new(),
    };
    let lines: Vec<&str> = text.lines().collect();
    let best = lines.iter().enumerate()
        .map(|(i, l)| (similar::TextDiff::from_chars(l.trim(), first).ratio(), i))
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    match best {
        Some((r, i)) if r >= 0.6 => {
            let snip: Vec<String> = (i.saturating_sub(2)..(i + 3).min(lines.len())).map(|k| format!("{:>5}\t{}", k + 1, lines[k])).collect();
            format!("\nClosest match:\n{}", snip.join("\n"))
        }
        _ => String::new(),
    }
}

/// Unified diff body (no file headers) and (added, removed) counts.
pub fn diff(old: &str, new: &str) -> (String, usize, usize) {
    let d = similar::TextDiff::from_lines(old, new);
    let (mut a, mut r) = (0, 0);
    for c in d.iter_all_changes() {
        match c.tag() {
            similar::ChangeTag::Insert => a += 1,
            similar::ChangeTag::Delete => r += 1,
            _ => {}
        }
    }
    let body = d.unified_diff().context_radius(3).to_string();
    (body, a, r)
}
