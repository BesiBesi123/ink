//! Searchable memory: past sessions and memory notes in a SQLite FTS5 index (BM25). Same db and layout as the
//! Python ink (~/.ink/recall.db), so both see the same history. Sessions are split into exchanges (a request plus
//! what the agent did and said); a session is re-indexed when it is saved, memory notes on every search.
use rusqlite::{params, Connection};
use serde_json::Value;
use std::path::Path;

const CHUNK: usize = 1500;

fn db() -> rusqlite::Result<Connection> {
    let c = Connection::open(crate::config::state().join("recall.db"))?;
    c.busy_timeout(std::time::Duration::from_secs(10))?;
    let _ = c.pragma_update(None, "journal_mode", "WAL");
    c.execute_batch("CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(text, source UNINDEXED, cwd UNINDEXED, ts UNINDEXED, kind UNINDEXED, tokenize='porter unicode61')")?;
    Ok(c)
}

fn short(s: &str, n: usize) -> String {
    crate::config::short(s, n)
}

fn text_of(c: &Value) -> String {
    match c {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(" "),
        _ => String::new(),
    }
}

pub fn exchanges(messages: &[Value]) -> Vec<String> {
    let mut out: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for m in messages {
        let content = text_of(&m["content"]);
        match m["role"].as_str() {
            Some("user") if !content.starts_with("[harness]") => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                cur.push(format!("USER: {}", short(&content, 700)));
            }
            Some("assistant") => {
                if !content.is_empty() {
                    cur.push(format!("INK: {}", short(&content, 600)));
                }
                for tc in m["tool_calls"].as_array().into_iter().flatten() {
                    cur.push(format!("did {}({})", tc["function"]["name"].as_str().unwrap_or(""), short(tc["function"]["arguments"].as_str().unwrap_or(""), 160)));
                }
            }
            Some("tool") if content.starts_with("Error") => cur.push(format!("error: {}", short(&content, 200))),
            _ => {}
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out.into_iter().map(|x| x.join("\n").chars().take(CHUNK).collect()).collect()
}

pub fn index_session(file: &Path, cwd: &str, messages: &[Value]) {
    let src = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let ts: String = src.chars().take(15).collect();
    let r = (|| -> rusqlite::Result<()> {
        let mut c = db()?;
        let tx = c.transaction()?;
        tx.execute("DELETE FROM chunks WHERE source = ?1", params![src])?;
        for t in exchanges(messages) {
            tx.execute("INSERT INTO chunks (text, source, cwd, ts, kind) VALUES (?1, ?2, ?3, ?4, 'session')", params![t, src, cwd, ts])?;
        }
        tx.commit()
    })();
    if let Err(e) = r {
        crate::config::log(&format!("recall: could not index {src}: {e}"));
    }
}

fn index_memory(c: &mut Connection) -> rusqlite::Result<()> {
    let tx = c.transaction()?;
    tx.execute("DELETE FROM chunks WHERE kind = 'memory'", [])?;
    let mut fs: Vec<_> = std::fs::read_dir(crate::config::memory_dir()).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "md").unwrap_or(false) && p.file_name().map(|n| n != "MEMORY.md").unwrap_or(false)).collect();
    fs.sort();
    for f in fs {
        let t: String = std::fs::read_to_string(&f).unwrap_or_default().chars().take(CHUNK * 2).collect();
        tx.execute("INSERT INTO chunks (text, source, cwd, ts, kind) VALUES (?1, ?2, '', '', 'memory')", params![t, f.file_name().unwrap().to_string_lossy()])?;
    }
    tx.commit()
}

pub fn search(query: &str, limit: usize, exclude: &str) -> String {
    let words: Vec<String> = regex::Regex::new(r"\w+").unwrap().find_iter(&query.to_lowercase()).map(|m| m.as_str().to_string()).filter(|w| w.chars().count() > 1).take(12).collect();
    if words.is_empty() {
        return "Error: give recall some keywords.".into();
    }
    let q = words.iter().map(|w| format!("\"{w}\"")).collect::<Vec<_>>().join(" OR ");
    let r = (|| -> rusqlite::Result<Vec<(String, String, String, String, String)>> {
        let mut c = db()?;
        index_memory(&mut c)?;
        let mut st = c.prepare("SELECT text, source, cwd, ts, kind FROM chunks WHERE chunks MATCH ?1 AND source != ?2 ORDER BY bm25(chunks) LIMIT ?3")?;
        let rows = st.query_map(params![q, exclude, limit as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?;
        rows.collect()
    })();
    match r {
        Err(e) => format!("Error: recall failed: {e}"),
        Ok(rows) if rows.is_empty() => format!("No past sessions or memory notes match: {query}"),
        Ok(rows) => rows.into_iter().map(|(text, source, cwd, ts, kind)| {
            let head = if kind == "memory" {
                format!("[memory note {source}]")
            } else if ts.len() >= 13 {
                format!("[session {}-{}-{} {}:{} in {cwd}]", &ts[..4], &ts[4..6], &ts[6..8], &ts[9..11], &ts[11..13])
            } else {
                format!("[session {ts} in {cwd}]")
            };
            format!("{head}\n{text}")
        }).collect::<Vec<_>>().join("\n\n"),
    }
}
