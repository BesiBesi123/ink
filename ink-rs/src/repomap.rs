//! Repo map: a compact table of contents of a codebase - files ranked by how many other files import them,
//! with their symbols and line numbers; with a query, only matching files/symbols; for one file, its full outline.
//! Regex based, fast enough for navigation (a few hundred files in well under a second).
use regex::Regex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const SKIP: [&str; 21] = [".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next", ".cache", "target",
    "artifacts", "cache", "coverage", "typechain-types", "out", "logs", ".ink", "vendor", "third_party", ".svelte-kit", ".turbo"];
const EXTS: [&str; 14] = ["js", "mjs", "cjs", "jsx", "ts", "tsx", "sol", "py", "gd", "cs", "lua", "go", "rs", "html"];
const KEYWORDS: [&str; 16] = ["if", "for", "while", "switch", "catch", "return", "function", "constructor", "super", "else", "do", "try", "new", "typeof", "await", "with"];

#[derive(Clone, Copy, PartialEq)]
enum Lang {
    Js,
    Sol,
    Py,
    Gd,
    Cs,
    Lua,
    Go,
    Rs,
}

struct Rules {
    js: Vec<(Regex, &'static str)>,
    sol: Vec<(Regex, &'static str)>,
    py: Vec<(Regex, &'static str)>,
    gd: Vec<(Regex, &'static str)>,
    cs: Vec<(Regex, &'static str)>,
    lua: Vec<(Regex, &'static str)>,
    go: Vec<(Regex, &'static str)>,
    rs: Vec<(Regex, &'static str)>,
    imports: Vec<Regex>,
}

fn rules() -> &'static Rules {
    static R: OnceLock<Rules> = OnceLock::new();
    R.get_or_init(|| {
        let r = |p: &str| Regex::new(p).unwrap();
        Rules {
            js: vec![
                (r(r"^\s*export\s+default\s+(?:async\s+)?(?:function\*?|class)\s*([A-Za-z_$][\w$]*)?"), "default"),
                (r(r"^\s*(?:export\s+)?(?:async\s+)?function\*?\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)?"), "fn"),
                (r(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)(\s+extends\s+[\w$.]+)?"), "class"),
                (r(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\(([^)]*)\)|[A-Za-z_$][\w$]*)\s*=>"), "fn"),
                (r(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Z][A-Z0-9_]{2,})\s*="), "const"),
                (r(r"^\s*export\s+(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*="), "const"),
                (r(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][\w$]*)"), "type"),
                (r(r"^\s{2,4}(?:static\s+)?(?:async\s+)?(?:get\s+|set\s+)?([A-Za-z_$#][\w$]*)\s*\(([^)]*)\)\s*\{"), "method"),
            ],
            sol: vec![
                (r(r"^\s*(?:abstract\s+)?(contract|interface|library)\s+(\w+)([^{]*)"), "contract"),
                (r(r"^\s*function\s+(\w+)\s*\(([^)]*)\)([^{;]*)"), "fn"),
                (r(r"^\s*(constructor|receive|fallback)\s*\(([^)]*)\)([^{;]*)"), "fn"),
                (r(r"^\s*modifier\s+(\w+)"), "modifier"),
                (r(r"^\s*event\s+(\w+)\s*\(([^)]*)\)"), "event"),
                (r(r"^\s*error\s+(\w+)\s*\(([^)]*)\)"), "error"),
                (r(r"^\s*(?:struct|enum)\s+(\w+)"), "type"),
                (r(r"^\s*mapping\s*\(.*\)\s*(?:public|private|internal)?\s*(\w+)\s*;"), "state"),
                (r(r"^\s{4}(?:uint\d*|int\d*|address|bool|bytes\d*|string|I?[A-Z]\w*)(?:\[\])?\s+(?:public|private|internal|immutable|constant|\s)+(\w+)\s*[;=]"), "state"),
            ],
            py: vec![(r(r"^(\s*)class\s+(\w+)"), "class"), (r(r"^(\s*)(?:async\s+)?def\s+(\w+)\s*\(([^)]*)\)?"), "fn")],
            gd: vec![(r(r"^\s*(?:static\s+)?func\s+(\w+)\s*\(([^)]*)\)"), "fn"), (r(r"^\s*class_name\s+(\w+)"), "class"), (r(r"^\s*signal\s+(\w+)"), "event")],
            cs: vec![
                (r(r"^\s*(?:public|private|protected|internal)?\s*(?:static\s+|abstract\s+|sealed\s+|partial\s+)*(class|struct|interface|enum)\s+(\w+)"), "class"),
                (r(r"^\s*(?:public|private|protected|internal)\s+(?:static\s+|override\s+|virtual\s+|async\s+)*[\w<>\[\],]+\s+(\w+)\s*\(([^)]*)\)"), "fn"),
            ],
            lua: vec![(r(r"^\s*(?:local\s+)?function\s+([\w.:]+)\s*\(([^)]*)\)"), "fn")],
            go: vec![(r(r"^func\s+(?:\([^)]*\)\s*)?(\w+)\s*\(([^)]*)\)"), "fn"), (r(r"^type\s+(\w+)\s+(struct|interface)"), "type")],
            rs: vec![
                (r(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)"), "fn"),
                (r(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+(\w+)"), "type"),
            ],
            imports: vec![
                r(r#"(?:import|export)\s[^'"]*?from\s+['"]([^'"]+)['"]"#),
                r(r#"import\s*\(\s*['"]([^'"]+)['"]\s*\)"#),
                r(r#"require\s*\(\s*['"]([^'"]+)['"]\s*\)"#),
                r(r#"(?m)^\s*import\s+(?:\{[^}]*\}\s+from\s+)?['"]([^'"]+)['"]"#),
                r(r#"<script[^>]+src=['"]([^'"]+)['"]"#),
                r(r"(?m)^\s*(?:from\s+\.+([\w.]*)\s+import|mod\s+(\w+)\s*;)"),
            ],
        }
    })
}

fn lang(p: &Path) -> Option<Lang> {
    Some(match p.extension()?.to_string_lossy().to_lowercase().as_str() {
        "js" | "mjs" | "cjs" | "jsx" | "ts" | "tsx" | "html" => Lang::Js,
        "sol" => Lang::Sol,
        "py" => Lang::Py,
        "gd" => Lang::Gd,
        "cs" => Lang::Cs,
        "lua" => Lang::Lua,
        "go" => Lang::Go,
        "rs" => Lang::Rs,
        _ => return None,
    })
}

fn sig(a: Option<&str>, n: usize) -> String {
    let a = a.unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
    if a.chars().count() <= n { a } else { a.chars().take(n - 1).collect::<String>() + "…" }
}

/// (line, label, indent) for one file.
pub fn outline(p: &Path, text: &str) -> Vec<(usize, String, usize)> {
    let Some(lg) = lang(p) else { return vec![] };
    let r = rules();
    let rs = match lg { Lang::Js => &r.js, Lang::Sol => &r.sol, Lang::Py => &r.py, Lang::Gd => &r.gd, Lang::Cs => &r.cs, Lang::Lua => &r.lua, Lang::Go => &r.go, Lang::Rs => &r.rs };
    let html = p.extension().map(|e| e.eq_ignore_ascii_case("html")).unwrap_or(false);
    let mut in_script = !html;
    let mut syms = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let i = i + 1;
        if html {
            let l = line.to_lowercase();
            if l.contains("<script") && !l.contains("src=") {
                in_script = true;
            }
            if l.contains("</script>") {
                in_script = false;
            }
            if !in_script {
                continue;
            }
        }
        if line.len() > 300 {
            continue;
        }
        for (rx, kind) in rs {
            let Some(m) = rx.captures(line) else { continue };
            let g = |k: usize| m.get(k).map(|x| x.as_str());
            match lg {
                Lang::Py => {
                    let indent = g(1).unwrap_or("").len();
                    let name = g(2).unwrap_or("");
                    let label = if *kind == "class" { format!("class {name}") } else { format!("def {name}({})", sig(g(3), 60)) };
                    syms.push((i, label, indent));
                }
                Lang::Sol => {
                    if *kind == "contract" {
                        let rest = g(3).unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
                        syms.push((i, format!("{} {}{}", g(1).unwrap_or(""), g(2).unwrap_or(""), if rest.is_empty() { String::new() } else { format!(" {rest}") }), 0));
                    } else if *kind == "fn" {
                        let vis: Vec<&str> = g(3).unwrap_or("").split_whitespace().filter(|w| ["external", "public", "internal", "private", "view", "pure", "payable"].contains(w) || w.starts_with("only") || w.starts_with("nonReentrant") || w.starts_with("returns")).collect();
                        syms.push((i, format!("{}({}) {}", g(1).unwrap_or(""), sig(g(2), 70), vis.join(" ")).trim_end().to_string(), 4));
                    } else {
                        let a = g(2).filter(|a| !a.is_empty()).map(|a| format!("({})", sig(Some(a), 50))).unwrap_or_default();
                        syms.push((i, format!("{kind} {}{a}", g(1).unwrap_or("")), 4));
                    }
                }
                _ => {
                    let name = if *kind == "class" && lg == Lang::Cs { g(2) } else { g(1) };
                    let name = match name {
                        Some(n) if !KEYWORDS.contains(&n) => n.to_string(),
                        _ if *kind == "default" => "(anonymous)".to_string(),
                        _ => break,
                    };
                    if *kind == "method" && line.len() - line.trim_start().len() > 4 {
                        break;
                    }
                    let mut label = match *kind { "class" => "class ", "type" => "type ", "default" => "export default ", _ => "" }.to_string() + &name;
                    if *kind == "fn" || *kind == "method" {
                        label += &format!("({})", sig(g(2), 60));
                    }
                    if *kind == "class" && lg == Lang::Js {
                        if let Some(e) = g(2) {
                            label += &format!(" {}", e.split_whitespace().collect::<Vec<_>>().join(" "));
                        }
                    }
                    syms.push((i, label, if *kind == "method" { 4 } else { 0 }));
                }
            }
            break;
        }
    }
    syms
}

fn files(base: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![base.to_path_buf()];
    while let Some(d) = stack.pop() {
        let mut es: Vec<_> = std::fs::read_dir(&d).into_iter().flatten().flatten().collect();
        es.sort_by_key(|e| e.file_name());
        for e in es {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                if !SKIP.contains(&name.as_str()) && !name.starts_with('.') {
                    stack.push(p);
                }
            } else if p.extension().map(|x| EXTS.contains(&x.to_string_lossy().to_lowercase().as_str())).unwrap_or(false)
                && !name.ends_with(".min.js") && !name.ends_with(".bundle.js")
                && e.metadata().map(|m| m.len() <= 600_000).unwrap_or(false)
            {
                out.push(p);
                if out.len() >= 1500 {
                    return out;
                }
            }
        }
    }
    out
}

fn rel(f: &Path, root: &Path) -> String {
    f.strip_prefix(root).map(|r| r.to_string_lossy().replace('\\', "/")).unwrap_or_else(|_| f.to_string_lossy().into_owned())
}

/// -> (text, summary)
pub fn repo_map(root: &Path, path: &str, query: &str, budget: usize) -> (String, String) {
    let base = if path.is_empty() { root.to_path_buf() } else { crate::tools::normalize_path(&root.join(path)) };
    let words: Vec<String> = Regex::new(r"\w{3,}").unwrap().find_iter(&query.to_lowercase()).map(|m| m.as_str().to_string()).collect();
    if base.is_file() {
        let text = std::fs::read_to_string(&base).unwrap_or_default();
        let syms = outline(&base, &text);
        let r = rel(&base, root);
        if syms.is_empty() {
            return (format!("{r} ({} lines): no symbols found", text.lines().count()), "0 symbols".into());
        }
        let mut lines = vec![format!("{r} ({} lines)", text.lines().count())];
        lines.extend(syms.iter().map(|(l, lab, ind)| format!("{l:>6}  {}{lab}", " ".repeat(*ind))).filter(|l| words.is_empty() || words.iter().any(|w| l.to_lowercase().contains(w))));
        let t = lines.join("\n");
        let cap = budget * 2;
        let t = if t.len() <= cap { t } else { format!("{}\n… [cut at {cap} chars: pass a query to filter]", &t[..t.char_indices().take_while(|(i, _)| *i < cap).last().map(|x| x.0).unwrap_or(0)]) };
        return (t, format!("{} symbols", syms.len()));
    }
    if !base.is_dir() {
        return (format!("Not found: {path}"), "not found".into());
    }
    let fs = files(&base);
    let mut texts: Vec<(PathBuf, String)> = fs.into_iter().filter_map(|f| std::fs::read(&f).ok().map(|b| (f, String::from_utf8_lossy(&b).into_owned()))).collect();
    let mut by_stem: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, (f, _)) in texts.iter().enumerate() {
        by_stem.entry(f.file_stem().unwrap_or_default().to_string_lossy().into_owned()).or_default().push(i);
    }
    let mut indeg = vec![0usize; texts.len()];
    for (i, (_, t)) in texts.iter().enumerate() {
        let mut hits = std::collections::HashSet::new();
        for rx in &rules().imports {
            for m in rx.captures_iter(t) {
                let spec = m.get(1).or(m.get(2)).map(|x| x.as_str()).unwrap_or("");
                let stem = Path::new(spec.split('?').next().unwrap_or("")).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                let stem = stem.rsplit('.').next().unwrap_or(&stem).to_string();
                for &c in by_stem.get(&stem).into_iter().flatten() {
                    if c != i {
                        hits.insert(c);
                    }
                }
            }
        }
        for h in hits {
            indeg[h] += 1;
        }
    }
    let outlines: Vec<Vec<(usize, String, usize)>> = texts.iter().map(|(f, t)| outline(f, t)).collect();
    let score = |i: usize| -> f64 {
        let r = rel(&texts[i].0, root).to_lowercase();
        let mut s = indeg[i] as f64 * 3.0 + (outlines[i].len().min(20) as f64) / 10.0;
        if ["test", "spec", "probe", "mock", "example", "demo", "_old", "backup", "fixture"].iter().any(|x| r.contains(x)) {
            s = s * 0.15 - 5.0;
        }
        if !words.is_empty() {
            let nh = words.iter().filter(|w| r.contains(w.as_str())).count() as f64;
            let sh = outlines[i].iter().filter(|(_, lab, _)| words.iter().any(|w| lab.to_lowercase().contains(w.as_str()))).count() as f64;
            s = nh * 20.0 + sh * 6.0 + s / 5.0;
        }
        s
    };
    let mut ranked: Vec<usize> = (0..texts.len()).collect();
    let scores: Vec<f64> = ranked.iter().map(|&i| score(i)).collect();
    ranked.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    if !words.is_empty() {
        ranked.retain(|&i| scores[i] >= 6.0);
    }
    let (mut out, mut used, mut shown) = (Vec::new(), 0usize, 0usize);
    for &i in &ranked {
        let r = rel(&texts[i].0, root);
        let mut syms: Vec<&(usize, String, usize)> = outlines[i].iter().collect();
        if !words.is_empty() {
            let m: Vec<_> = syms.iter().filter(|s| words.iter().any(|w| s.1.to_lowercase().contains(w.as_str()))).copied().collect();
            syms = if m.is_empty() { syms.into_iter().take(3).collect() } else { m };
        }
        let nl = texts[i].1.matches('\n').count() + 1;
        let head = format!("{r} ({nl} lines{})", if indeg[i] > 0 { format!(", imported by {}", indeg[i]) } else { String::new() });
        let per = if words.is_empty() { 14 } else { 25 };
        let mut body: Vec<String> = syms.iter().take(per).map(|(l, lab, ind)| format!("{l:>6}  {}{lab}", " ".repeat(*ind))).collect();
        if syms.len() > per {
            body.push(format!("        … {} more (map the file for its full outline)", syms.len() - per));
        }
        let block = std::iter::once(head).chain(body).collect::<Vec<_>>().join("\n");
        if used + block.len() > budget && shown > 0 {
            break;
        }
        used += block.len() + 1;
        out.push(block);
        shown += 1;
    }
    let rest = ranked.len() - shown;
    if rest > 0 {
        let others = ranked[shown..].iter().take(40).map(|&i| rel(&texts[i].0, root)).collect::<Vec<_>>().join(", ");
        out.push(format!("… {rest} more files: {others}{}", if rest > 40 { " …" } else { "" }));
    }
    texts.clear();
    if out.is_empty() {
        return (format!("No files or symbols match '{query}'. Try other words, or grep."), "0 matches".into());
    }
    (out.join("\n"), format!("{shown} of {} files{}", indeg.len(), if words.is_empty() { String::new() } else { format!(" matching '{query}'") }))
}
