//! LSP-lite: fast semantic diagnostics a syntax check misses, run after every edit (port of inkcode/lsp_lite.py).
//! diagnose(path, root, text) -> ["src/a.js:12: 'spawnEnemy' is not exported by ./enemies.js (exports: ...)"].
//! JS/TS (+ inline <script type=module>): unresolved relative imports, names a module doesn't export (following
//! `export *`), calls to functions declared nowhere, undeclared <Component>s, duplicate top-level declarations,
//! names other files import from this one that it no longer exports. Solidity: unresolved imports, undeclared
//! events/errors/modifiers, wrong argument counts, internal calls to functions that don't exist.
//! Precision over recall: every check bails out as soon as anything it depends on can't be parsed with confidence.
//! Works on byte offsets; masking keeps lengths (each masked byte becomes a space, newlines stay).
use fancy_regex::Regex as FRegex;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime};

const MAX_PROBLEMS: usize = 8;
const MAX_BYTES: u64 = 1_500_000;
const CALL_CHECK_MAX_LINES: usize = 3000;
const INDEX_MAX_FILES: usize = 400;
const SKIP_DIRS: [&str; 27] = [".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next", ".cache", "target", "artifacts", "cache", "coverage", "typechain-types", "out", "logs", ".ink", "vendor", "third_party", "bower_components", "jspm_packages", ".svelte-kit", ".nuxt", ".output", ".turbo", ".parcel-cache", "tmp-nothing"];
const JS_EXTS: [&str; 8] = [".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts"];
const RESOLVE_EXTS: [&str; 10] = [".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts", ".d.ts", ".json"];
const ID: &str = r"[A-Za-z_$][\w$]*";

const JS_GLOBALS: &str = "undefined NaN Infinity globalThis window self document navigator location history screen console performance localStorage sessionStorage indexedDB crypto caches visualViewport frames parent top opener customElements alert confirm prompt open close print stop focus blur scroll scrollTo scrollBy moveTo moveBy resizeTo resizeBy getComputedStyle getSelection matchMedia requestAnimationFrame cancelAnimationFrame requestIdleCallback cancelIdleCallback setTimeout setInterval clearTimeout clearInterval setImmediate clearImmediate queueMicrotask structuredClone fetch atob btoa reportError createImageBitmap postMessage importScripts dispatchEvent addEventListener removeEventListener find showOpenFilePicker showSaveFilePicker showDirectoryPicker parseInt parseFloat isNaN isFinite encodeURI encodeURIComponent decodeURI decodeURIComponent escape unescape eval Number String Boolean Symbol BigInt Object Array Date RegExp Error TypeError RangeError SyntaxError ReferenceError EvalError URIError AggregateError Function Promise Proxy Reflect Map Set WeakMap WeakSet WeakRef JSON Math Intl ArrayBuffer SharedArrayBuffer DataView Atomics Int8Array Uint8Array Uint8ClampedArray Int16Array Uint16Array Int32Array Uint32Array Float32Array Float64Array BigInt64Array BigUint64Array FinalizationRegistry Iterator require module exports __dirname __filename process Buffer global gc describe it test suite before after beforeEach afterEach beforeAll afterAll expect jest vi context specify xit xdescribe fit fdescribe assert chai sinon cy Cypress gtag dataLayer ga fbq jQuery $ define importmap";
const JS_KEYWORDS: &str = "if for while switch catch return function constructor super else do try new typeof await with delete void in of instanceof yield async import export default case throw class extends static get set let const var this debugger finally break continue enum implements interface package private protected public declare keyof infer asserts is satisfies as type namespace module abstract readonly unique never unknown any true false null";
const SOL_BUILTINS: &str = "require assert revert keccak256 sha256 sha3 ripemd160 ecrecover addmod mulmod blockhash blobhash gasleft selfdestruct suicide type payable address bool string bytes byte log0 log1 log2 log3 log4 this super now";
const SOL_KEYWORDS: &str = "function modifier event error emit revert new returns return mapping is contract interface library constructor fallback receive if for while do catch try else struct enum using assembly unchecked memory storage calldata public private internal external view pure payable virtual override constant immutable anonymous indexed abstract delete pragma import from as";
const SOL_HEADER_WORDS: [&str; 13] = ["public", "private", "internal", "external", "view", "pure", "payable", "virtual", "override", "returns", "constant", "nonpayable", "anonymous"];

fn set(s: &'static str) -> &'static HashSet<&'static str> {
    static M: OnceLock<Mutex<HashMap<usize, &'static HashSet<&'static str>>>> = OnceLock::new();
    let m = M.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = m.lock().unwrap();
    g.entry(s.as_ptr() as usize).or_insert_with(|| Box::leak(Box::new(s.split_whitespace().collect()))) as &_
}
fn js_globals() -> &'static HashSet<&'static str> {
    set(JS_GLOBALS)
}
fn js_keywords() -> &'static HashSet<&'static str> {
    set(JS_KEYWORDS)
}

/// cached compiled regexes by pattern
fn re(p: &str) -> Arc<Regex> {
    static M: OnceLock<Mutex<HashMap<String, Arc<Regex>>>> = OnceLock::new();
    let m = M.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = m.lock().unwrap();
    if let Some(r) = g.get(p) {
        return r.clone();
    }
    let r = Arc::new(Regex::new(p).unwrap_or_else(|e| panic!("bad regex {p}: {e}")));
    g.insert(p.to_string(), r.clone());
    r
}
fn fre(p: &str) -> Arc<FRegex> {
    static M: OnceLock<Mutex<HashMap<String, Arc<FRegex>>>> = OnceLock::new();
    let m = M.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = m.lock().unwrap();
    if let Some(r) = g.get(p) {
        return r.clone();
    }
    let r = Arc::new(FRegex::new(p).unwrap_or_else(|e| panic!("bad regex {p}: {e}")));
    g.insert(p.to_string(), r.clone());
    r
}
/// all fancy-regex matches as captures (errors from backtracking limits end the iteration)
fn fcaps<'t>(r: &FRegex, t: &'t str) -> Vec<fancy_regex::Captures<'t>> {
    r.captures_iter(t).filter_map(|c| c.ok()).collect()
}
fn fesc(s: &str) -> String {
    fancy_regex::escape(s).into_owned()
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80
}
fn is_idb(b: u8) -> bool {
    is_word(b) || b == b'_' || b == b'$'
}

fn prev_sig(t: &[u8], j: usize) -> isize {
    let mut k = j as isize - 1;
    while k >= 0 && matches!(t[k as usize], b' ' | b'\t' | b'\r' | b'\n') {
        k -= 1;
    }
    k
}
fn prev_word(t: &[u8], k: isize) -> String {
    let e = (k + 1) as usize;
    let mut k = k;
    while k >= 0 && is_idb(t[k as usize]) {
        k -= 1;
    }
    String::from_utf8_lossy(&t[(k + 1) as usize..e]).into_owned()
}

fn regex_ok(t: &[u8], j: usize) -> bool {
    let k = prev_sig(t, j);
    if k < 0 {
        return true;
    }
    let c = t[k as usize];
    if b"(,=:[!&|?{};+-*%<>~^".contains(&c) {
        return true;
    }
    if is_idb(c) {
        return ["return", "typeof", "case", "do", "else", "in", "of", "new", "delete", "void", "throw", "yield", "await", "instanceof"].contains(&prev_word(t, k).as_str());
    }
    false
}

enum JsxStart {
    No,
    Frag,
    Tag(usize, usize), // name start, end
}

fn jsx_start(text: &str, j: usize) -> JsxStart {
    let t = text.as_bytes();
    let nxt = t.get(j + 1).copied().unwrap_or(0);
    if !(nxt.is_ascii_alphabetic() || nxt == b'>') {
        return JsxStart::No;
    }
    let k = prev_sig(t, j);
    if k >= 0 {
        let c = t[k as usize];
        if is_idb(c) {
            if !["return", "yield", "default", "case", "else", "do", "await"].contains(&prev_word(t, k).as_str()) {
                return JsxStart::No;
            }
        } else if !b"(,=:[!&|?{};>}".contains(&c) || (c == b'>' && (k == 0 || t[k as usize - 1] != b'=')) {
            return JsxStart::No;
        }
    }
    if let Some(m) = re(r"^[A-Za-z][\w$.:-]*").find(&text[j + 1..]) {
        let (s, e) = (j + 1, j + 1 + m.end());
        let after = text[e..(e + 30).min(text.len())].trim_start();
        if after.starts_with(',') || after.starts_with("extends ") {
            return JsxStart::No; // TS generic <T,>(x) => ...
        }
        return JsxStart::Tag(s, e);
    }
    JsxStart::Frag
}

#[derive(Clone)]
enum Md {
    Code(usize),
    Tmpl,
    Tag,
    Kids,
}

/// Blank comments, string/template contents, regex literals and JSX text (newlines kept, length kept).
/// -> (masked, jsx element names [(name, pos)])
pub fn mask_js(text: &str, jsx: bool) -> (String, Vec<(String, usize)>) {
    let n = text.len();
    let t = text.as_bytes();
    let mut out: Vec<u8> = t.to_vec();
    let mut tags = vec![];
    let blank = |out: &mut Vec<u8>, a: usize, b: usize| {
        for x in out.iter_mut().take(b.min(n)).skip(a) {
            if *x != b'\n' {
                *x = b' ';
            }
        }
    };
    let mut i = 0;
    if text.starts_with("#!") {
        let e = text.find('\n').unwrap_or(n);
        blank(&mut out, 0, e);
        i = e;
    }
    let rx = if jsx { re(r#"//|/\*|['"`/{}<]"#) } else { re(r#"//|/\*|['"`/{}]"#) };
    let tmpl = re(r"(?s)\\.|`|\$\{");
    let sq = re(r"(?s)^'(?:\\.|[^'\\\n])*'");
    let dq = re(r#"(?s)^"(?:\\.|[^"\\\n])*""#);
    let rgx = re(r"^/(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\[\n])+/[A-Za-z]*");
    let jsxtag = re(r#"["'{>]|/>"#);
    let kids = re(r"[<{]");
    let name_rx = re(r"^[A-Za-z][\w$.:-]*");
    let mut stack: Vec<Md> = vec![Md::Code(0)];
    while i < n {
        let top = stack.last().cloned().unwrap();
        match top {
            Md::Code(depth) => {
                let Some(m) = rx.find_at(text, i) else { break };
                let (j, tok) = (m.start(), m.as_str());
                match tok {
                    "//" => {
                        let e = text[j..].find('\n').map(|x| x + j).unwrap_or(n);
                        blank(&mut out, j, e);
                        i = e;
                    }
                    "/*" => {
                        let e = text[j + 2..].find("*/").map(|x| x + j + 4).unwrap_or(n);
                        blank(&mut out, j, e);
                        i = e;
                    }
                    "'" | "\"" => {
                        let r = if tok == "'" { &sq } else { &dq };
                        match r.find(&text[j..]) {
                            Some(sm) => {
                                let e = j + sm.end();
                                blank(&mut out, j + 1, e - 1);
                                i = e;
                            }
                            None => {
                                let e = text[j..].find('\n').map(|x| x + j).unwrap_or(n);
                                blank(&mut out, j + 1, e);
                                i = e;
                            }
                        }
                    }
                    "`" => {
                        stack.push(Md::Tmpl);
                        i = j + 1;
                    }
                    "/" => {
                        if regex_ok(t, j) {
                            if let Some(rm) = rgx.find(&text[j..]) {
                                blank(&mut out, j + 1, j + rm.end() - 1);
                                i = j + rm.end();
                                continue;
                            }
                        }
                        i = j + 1;
                    }
                    "{" => {
                        *stack.last_mut().unwrap() = Md::Code(depth + 1);
                        i = j + 1;
                    }
                    "}" => {
                        if depth == 0 && stack.len() > 1 {
                            stack.pop();
                        } else {
                            *stack.last_mut().unwrap() = Md::Code(depth.saturating_sub(1));
                        }
                        i = j + 1;
                    }
                    _ => {
                        // '<'
                        match jsx_start(text, j) {
                            JsxStart::No => i = j + 1,
                            JsxStart::Frag => {
                                stack.push(Md::Kids);
                                i = j + 2;
                            }
                            JsxStart::Tag(s, e) => {
                                let nm = &text[s..e];
                                if nm.as_bytes()[0].is_ascii_uppercase() && !nm.contains('.') {
                                    tags.push((nm.to_string(), s));
                                }
                                stack.push(Md::Tag);
                                i = e;
                            }
                        }
                    }
                }
            }
            Md::Tmpl => {
                let mut k = i;
                loop {
                    let Some(m) = tmpl.find_at(text, k) else {
                        blank(&mut out, i, n);
                        i = n;
                        break;
                    };
                    if m.as_str() == "`" {
                        blank(&mut out, i, m.start());
                        stack.pop();
                        i = m.end();
                        break;
                    }
                    if m.as_str() == "${" {
                        blank(&mut out, i, m.start());
                        stack.push(Md::Code(0));
                        i = m.end();
                        break;
                    }
                    k = m.end();
                }
            }
            Md::Tag => {
                let Some(m) = jsxtag.find_at(text, i) else { break };
                let (tok, j) = (m.as_str(), m.start());
                match tok {
                    "'" | "\"" => {
                        let e = text[j + 1..].find(tok).map(|x| x + j + 1).unwrap_or(n);
                        blank(&mut out, j + 1, e);
                        i = e + 1;
                    }
                    "{" => {
                        stack.push(Md::Code(0));
                        i = j + 1;
                    }
                    "/>" => {
                        stack.pop();
                        i = j + 2;
                    }
                    _ => {
                        *stack.last_mut().unwrap() = Md::Kids;
                        i = j + 1;
                    }
                }
            }
            Md::Kids => {
                let Some(m) = kids.find_at(text, i) else {
                    blank(&mut out, i, n);
                    break;
                };
                let j = m.start();
                blank(&mut out, i, j);
                if m.as_str() == "{" {
                    stack.push(Md::Code(0));
                    i = j + 1;
                } else if text[j..].starts_with("</") {
                    let e = text[j..].find('>').map(|x| x + j).unwrap_or(n);
                    if let Some(c) = re(r"^\s*([A-Za-z][\w$]*)").captures(&text[j + 2..e.max(j + 2)]) {
                        let g = c.get(1).unwrap();
                        if g.as_str().as_bytes()[0].is_ascii_uppercase() {
                            tags.push((g.as_str().to_string(), j + 2 + g.start()));
                        }
                    }
                    stack.pop();
                    i = e + 1;
                } else if let Some(nm) = name_rx.find(&text[j + 1..]) {
                    let s = nm.as_str();
                    if s.as_bytes()[0].is_ascii_uppercase() && !s.contains('.') {
                        tags.push((s.to_string(), j + 1));
                    }
                    stack.push(Md::Tag);
                    i = j + 1 + nm.end();
                } else if text[j..].starts_with("<>") {
                    stack.push(Md::Kids);
                    i = j + 2;
                } else {
                    i = j + 1;
                }
            }
        }
        if stack.is_empty() {
            stack.push(Md::Code(0));
        }
    }
    (String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()), tags)
}

pub fn mask_sol(text: &str) -> String {
    let r = re(r#"(?s)//[^\n]*|/\*.*?(?:\*/|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?"#);
    let mut out = text.as_bytes().to_vec();
    for m in r.find_iter(text) {
        let s = m.as_str().as_bytes();
        let (a, b) = (m.start(), m.end());
        if s[0] == b'"' || s[0] == b'\'' {
            if s.len() > 1 {
                for x in out.iter_mut().take(b - 1).skip(a + 1) {
                    if *x != b'\n' {
                        *x = b' ';
                    }
                }
            } else {
                out[a] = b' ';
            }
        } else {
            for x in out.iter_mut().take(b).skip(a) {
                if *x != b'\n' {
                    *x = b' ';
                }
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

#[derive(Clone)]
struct Lines(Vec<usize>);
impl Lines {
    fn new(t: &str) -> Self {
        Lines(t.bytes().enumerate().filter(|x| x.1 == b'\n').map(|x| x.0).collect())
    }
    fn line(&self, pos: usize) -> usize {
        self.0.partition_point(|&x| x < pos) + 1
    }
}

fn match_close(code: &[u8], i: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (k, &c) in code.iter().enumerate().skip(i).take(200000) {
        if b"([{".contains(&c) {
            depth += 1;
        } else if b")]}".contains(&c) {
            depth -= 1;
            if depth == 0 {
                return Some(k);
            }
        }
    }
    None
}

fn depth_index(code: &str) -> (Vec<usize>, Vec<i32>) {
    let (mut pos, mut dep, mut d) = (vec![], vec![], 0);
    for (k, c) in code.bytes().enumerate() {
        if b"{([".contains(&c) {
            d += 1;
        } else if b"})]".contains(&c) {
            d -= 1;
        } else {
            continue;
        }
        pos.push(k);
        dep.push(d);
    }
    (pos, dep)
}
fn depth_at(idx: &(Vec<usize>, Vec<i32>), p: usize) -> i32 {
    let k = idx.0.partition_point(|&x| x < p);
    if k == 0 { 0 } else { idx.1[k - 1] }
}

fn split_top(s: &str) -> Vec<String> {
    let (mut parts, mut depth, mut cur) = (vec![], 0i32, String::new());
    for c in s.chars() {
        if "([{".contains(c) {
            depth += 1;
        } else if ")]}".contains(c) {
            depth -= 1;
        }
        if c == ',' && depth == 0 {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    parts.push(cur);
    parts
}

// ---------------------------------------------------------------- caches

type Stamp = (SystemTime, u64);

fn stamp(p: &Path) -> Option<Stamp> {
    let m = std::fs::metadata(p).ok()?;
    m.is_file().then(|| (m.modified().unwrap_or(SystemTime::UNIX_EPOCH), m.len()))
}

fn ncase(p: &Path) -> String {
    p.to_string_lossy().replace('/', "\\").to_lowercase()
}

/// normpath: lexical . / .. resolution
fn normpath(p: &Path) -> PathBuf {
    let mut out: Vec<std::path::Component> = vec![];
    for c in p.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if matches!(out.last(), Some(std::path::Component::Normal(_))) {
                    out.pop();
                } else {
                    out.push(c);
                }
            }
            _ => out.push(c),
        }
    }
    out.iter().collect()
}

fn read(p: &Path) -> Option<String> {
    std::fs::read(p).ok().map(|b| String::from_utf8_lossy(&b).into_owned())
}

fn isfile(p: &Path) -> bool {
    static C: OnceLock<Mutex<HashMap<PathBuf, (bool, Instant)>>> = OnceLock::new();
    let c = C.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some((r, t)) = c.lock().unwrap().get(p) {
        // a "missing" answer is kept only briefly: ink may have just created the file
        if t.elapsed().as_secs_f64() < if *r { 2.0 } else { 0.5 } {
            return *r;
        }
    }
    let r = p.is_file();
    let mut g = c.lock().unwrap();
    if g.len() > 20000 {
        g.clear();
    }
    g.insert(p.to_path_buf(), (r, Instant::now()));
    r
}

// ---------------------------------------------------------------- JS parsing

#[derive(Clone, Debug)]
struct Imp {
    spec: String,
    line: usize,
    kind: &'static str,
    names: Vec<(String, String, usize)>,
    default: Option<String>,
    type_only: bool,
    parsed: bool,
}

#[derive(Clone)]
struct JsInfo {
    masked: String,
    tags: Vec<(String, usize)>,
    imports: Vec<Imp>,
    exports: HashSet<String>,
    has_default: bool,
    stars: Vec<String>,
    unknown: bool,
    fuzzy: bool,
    spans: String,
    has_esm: bool,
    is_cjs: bool,
    lines: Lines,
}

fn is_jsx_file(p: &Path, text: &str) -> bool {
    let ext = ext_of(p);
    if ext == ".jsx" || ext == ".tsx" {
        return true;
    }
    if [".js", ".mjs", ".cjs"].contains(&ext.as_str()) {
        return re(r#"from\s+['"]react['"]|(?:return|=>)\s*\(?\s*<[A-Za-z>]"#).is_match(text);
    }
    false
}

fn ext_of(p: &Path) -> String {
    p.extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase())).unwrap_or_default()
}

fn string_at(text: &str, masked: &str, q: usize) -> Option<(String, usize)> {
    let qc = masked.as_bytes()[q];
    let e = masked.as_bytes()[q + 1..].iter().position(|&b| b == qc)? + q + 1;
    Some((text.get(q + 1..e)?.to_string(), e))
}

/// 'a, b as c, type d' -> [(imported, local)]; None if something odd
fn parse_specifiers(body: &str) -> Option<Vec<(String, String)>> {
    let mut res = vec![];
    let one = re(&format!(r"^({ID})(?:\s+as\s+({ID}))?$"));
    let strname = re(&format!(r#"^['"].*['"](\s+as\s+{ID})?$"#));
    for part in body.split(',') {
        let mut part = part.split_whitespace().collect::<Vec<_>>().join(" ");
        if part.is_empty() {
            continue;
        }
        if let Some(p) = part.strip_prefix("type ") {
            part = p.to_string();
        }
        match one.captures(&part) {
            Some(c) => res.push((c[1].to_string(), c.get(2).map(|g| g.as_str()).unwrap_or(&c[1]).to_string())),
            None => {
                if strname.is_match(&part) || part.trim().is_empty() {
                    continue;
                }
                return None;
            }
        }
    }
    Some(res)
}

fn parse_js(p: &Path, text: &str) -> JsInfo {
    let (masked, tags) = mask_js(text, is_jsx_file(p, text));
    analyze_js(text, masked, tags)
}

fn analyze_js(text: &str, masked: String, tags: Vec<(String, usize)>) -> JsInfo {
    let l = Lines::new(&masked);
    let mut imports = vec![];
    let rx_import = fre(r#"import(?<![\w$.]import)\s+(?:(type)\s+(?=[\w${*]))?([^;'"`]*?)\s*\bfrom\s*(['"])"#);
    let rx_clause = re(&format!(r"(?s)^(?:({ID})\s*(?:,\s*|$))?(?:\{{([^}}]*)\}}|\*\s*as\s+({ID}))?$"));
    for m in fcaps(&rx_import, &masked) {
        let clause = m.get(2).unwrap().as_str().trim();
        let Some((spec, _)) = string_at(text, &masked, m.get(3).unwrap().start()) else { continue };
        let cm = rx_clause.captures(clause);
        let (mut ok, mut names) = (true, vec![]);
        if cm.is_none() || clause.is_empty() {
            ok = false;
        } else if let Some(g) = cm.as_ref().unwrap().get(2) {
            match parse_specifiers(g.as_str()) {
                Some(n) => names = n,
                None => ok = false,
            }
        }
        let start = m.get(0).unwrap().start();
        let ln = l.line(start);
        let mut named = vec![];
        if ok && cm.as_ref().unwrap().get(2).is_some() {
            let g2 = m.get(2).unwrap();
            let base = g2.start() + g2.as_str().find('{').unwrap_or(0);
            let end = m.get(0).unwrap().end();
            for (imp, loc) in &names {
                let r = fre(&format!(r"(?<![\w$]){}(?![\w$])", fesc(imp)));
                let pos = r.find(&masked[base..end]).ok().flatten().map(|mm| l.line(base + mm.start())).unwrap_or(ln);
                named.push((imp.clone(), loc.clone(), pos));
            }
        }
        let default = if ok { cm.as_ref().and_then(|c| c.get(1)).map(|g| g.as_str().to_string()) } else { None };
        imports.push(Imp { spec, line: ln, kind: "import", names: named, default, type_only: m.get(1).is_some(), parsed: ok });
    }
    for m in fcaps(&fre(r#"import(?<![\w$.]import)\s*(['"])"#), &masked) {
        if let Some((spec, _)) = string_at(text, &masked, m.get(1).unwrap().start()) {
            imports.push(Imp { spec, line: l.line(m.get(0).unwrap().start()), kind: "side", names: vec![], default: None, type_only: false, parsed: true });
        }
    }
    let mut exp_from: Vec<(String, Option<Vec<(String, String, usize)>>, bool, Option<String>)> = vec![];
    for m in fcaps(&fre(&format!(r#"export(?<![\w$.]export)\s+(?:(type)\s+)?(\*(?:\s*as\s+({ID}))?|\{{[^}}]*\}})\s*from\s*(['"])"#)), &masked) {
        let Some((spec, _)) = string_at(text, &masked, m.get(4).unwrap().start()) else { continue };
        let what = m.get(2).unwrap().as_str();
        let ln = l.line(m.get(0).unwrap().start());
        let star_as = m.get(3).map(|g| g.as_str().to_string());
        let (mut names, mut star) = (Some(vec![]), false);
        if what.starts_with('{') {
            names = parse_specifiers(&what[1..what.len() - 1]).map(|sp| sp.into_iter().map(|(a, b)| (a, b, ln)).collect());
        } else {
            star = star_as.is_none();
        }
        exp_from.push((spec.clone(), names.clone(), star, star_as.clone()));
        imports.push(Imp { spec, line: ln, kind: "export-from", names: names.clone().unwrap_or_default(), default: None, type_only: m.get(1).is_some(), parsed: names.is_some() });
    }
    for (rx, kind) in [(r#"import(?<![\w$.]import)\s*\(\s*(['"])"#, "dynamic"), (r#"require(?<![\w$.]require)\s*\(\s*(['"])"#, "require")] {
        for m in fcaps(&fre(rx), &masked) {
            let Some((spec, e)) = string_at(text, &masked, m.get(1).unwrap().start()) else { continue };
            let after = &masked[(e + 1).min(masked.len())..(e + 20).min(masked.len())];
            if !re(r"^\s*[),]").is_match(after) {
                continue;
            }
            imports.push(Imp { spec, line: l.line(m.get(0).unwrap().start()), kind, names: vec![], default: None, type_only: false, parsed: true });
        }
    }
    // exports
    let (mut names, mut fuzzy, mut has_default) = (HashSet::new(), false, false);
    let mut spans: Vec<String> = vec![];
    if fre(r"export(?<![\w$.]export)\s+default\b").is_match(&masked).unwrap_or(false) {
        has_default = true;
    }
    for p in [
        format!(r"export(?<![\w$.]export)\s+(?:declare\s+)?(?:async\s+)?function\s*\*?\s*({ID})"),
        format!(r"export(?<![\w$.]export)\s+(?:declare\s+)?(?:abstract\s+)?class\s+({ID})"),
        format!(r"export(?<![\w$.]export)\s+(?:declare\s+)?(?:const\s+)?(?:enum|interface|type|namespace|module)\s+({ID})"),
    ] {
        for m in fcaps(&fre(&p), &masked) {
            names.insert(m[1].to_string());
            spans.push(m[0].to_string());
        }
    }
    for m in fcaps(&fre(&format!(r"export(?<![\w$.]export)\s+import\s+({ID})\s*=")), &masked) {
        names.insert(m[1].to_string());
    }
    for m in fcaps(&fre(r"export(?<![\w$.]export)\s+(?:declare\s+)?(?:const|let|var|using)\s+"), &masked) {
        let (got, ok, span) = declarators(&masked, m.get(0).unwrap().end());
        let mut gs: Vec<&String> = got.iter().collect();
        gs.sort();
        spans.push(if ok { gs.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ") } else { span });
        names.extend(got);
        fuzzy |= !ok;
    }
    for m in fcaps(&fre(r"export(?<![\w$.]export)\s+(?:type\s+)?\{([^}]*)\}(?!\s*from\b)"), &masked) {
        match parse_specifiers(&m[1]) {
            None => {
                spans.push(m[0].to_string());
                fuzzy = true;
            }
            Some(sp) => {
                spans.push(sp.iter().map(|x| x.1.as_str()).collect::<Vec<_>>().join(" "));
                for (_, b) in sp {
                    if b == "default" {
                        has_default = true;
                    } else {
                        names.insert(b);
                    }
                }
            }
        }
    }
    let mut stars = vec![];
    for (spec, nm, star, star_as) in exp_from {
        if let Some(a) = star_as {
            names.insert(a);
        } else if star {
            stars.push(spec);
        } else if let Some(nm) = nm {
            for (_, b, _) in nm {
                if b == "default" {
                    has_default = true;
                } else {
                    names.insert(b);
                }
            }
        } else {
            fuzzy = true;
        }
    }
    let has_esm = fre(r#"export(?<![\w$.]export)[\s{]|import(?<![\w$.]import)\s*[\w${*'"]"#).is_match(&masked).unwrap_or(false);
    let is_cjs = fre(r"exports(?<![\w$]exports)(?:\.[\w$]+\s*=|\[)|module\.exports|export(?<![\w$.]export)\s*=").is_match(&masked).unwrap_or(false);
    JsInfo { masked, tags, imports, exports: names, has_default, stars, unknown: !has_esm || is_cjs, fuzzy, spans: spans.join("\n"), has_esm, is_cjs, lines: l }
}

/// `a = ..., {b, c: d} = ..., e` after export const -> (names, confident, span text)
fn declarators(code: &str, mut i: usize) -> (HashSet<String>, bool, String) {
    let b = code.as_bytes();
    let n = b.len();
    let (mut names, mut ok) = (HashSet::new(), true);
    let start = i;
    let sub = |a: usize, e: usize| code.get(a..e.min(n)).unwrap_or("").to_string();
    let id = re(&format!("^{ID}"));
    for _ in 0..50 {
        while i < n && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let c = b[i];
        if c == b'{' || c == b'[' {
            let Some(e) = match_close(b, i) else { return (names, false, sub(start, start + 400)) };
            match pattern_names(&code[i + 1..e], c) {
                Some(g) => names.extend(g),
                None => ok = false,
            }
            i = e + 1;
        } else {
            let Some(m) = id.find(&code[i..]) else { return (names, false, sub(start, i + 200)) };
            names.insert(m.as_str().to_string());
            i += m.end();
        }
        let mut depth = 0i32;
        while i < n {
            let c = b[i];
            if b"([{".contains(&c) {
                depth += 1;
            } else if b")]}".contains(&c) {
                depth -= 1;
                if depth < 0 {
                    return (names, ok, sub(start, i));
                }
            } else if depth == 0 && c == b';' {
                return (names, ok, sub(start, i));
            } else if depth == 0 && c == b',' {
                break;
            } else if depth == 0 && c == b'\n' {
                let prev = code[start..i].trim_end().bytes().last();
                let nxt = code[i + 1..(i + 200).min(n)].trim_start().bytes().next();
                if let (Some(p), Some(x)) = (prev, nxt) {
                    if !b"=,+-*/%&|^<>?:([{!~.".contains(&p) && !b".,?:+-*/%&|^=<>([`".contains(&x) {
                        return (names, ok, sub(start, i));
                    }
                }
            }
            i += 1;
        }
        if i >= n {
            break;
        }
        i += 1;
    }
    (names, ok, sub(start, i))
}

fn pattern_names(body: &str, kind: u8) -> Option<HashSet<String>> {
    let mut out = HashSet::new();
    let id = re(&format!("^{ID}$"));
    for part in split_top(body) {
        let mut part = part.trim().to_string();
        if part.is_empty() {
            continue;
        }
        if let Some(p) = part.strip_prefix("...") {
            part = p.trim().to_string();
        }
        if let Some((l, _)) = part.split_once('=') {
            if !l.contains('{') && !l.contains('[') {
                part = l.trim().to_string();
            }
        }
        if kind == b'{' {
            if let Some((_, r)) = part.split_once(':') {
                part = r.trim().to_string();
                if let Some((l, _)) = part.split_once('=') {
                    part = l.trim().to_string();
                }
            }
        }
        if part.starts_with('{') || part.starts_with('[') {
            let e = match_close(part.as_bytes(), 0)?;
            out.extend(pattern_names(&part[1..e], part.as_bytes()[0])?);
            continue;
        }
        if id.is_match(&part) {
            out.insert(part);
        } else {
            return None;
        }
    }
    Some(out)
}

fn js_info(p: &Path) -> Option<Arc<JsInfo>> {
    static C: OnceLock<Mutex<HashMap<String, (Stamp, Option<Arc<JsInfo>>)>>> = OnceLock::new();
    let c = C.get_or_init(|| Mutex::new(HashMap::new()));
    let st = stamp(p)?;
    let key = ncase(p);
    if let Some((s, v)) = c.lock().unwrap().get(&key) {
        if *s == st {
            return v.clone();
        }
    }
    let v = if st.1 > MAX_BYTES { None } else { read(p).map(|t| Arc::new(parse_js(p, &t))) };
    let mut g = c.lock().unwrap();
    if g.len() > 5000 {
        g.clear();
    }
    g.insert(key, (st, v.clone()));
    v
}

// ---------------------------------------------------------------- resolution

fn strip_query(spec: &str) -> &str {
    spec.split(['?', '#']).next().unwrap_or("")
}

fn resolve(from: &Path, spec: &str) -> Option<PathBuf> {
    let s = strip_query(spec);
    if s.is_empty() {
        return Some(from.to_path_buf());
    }
    let base = normpath(&from.join(s));
    if isfile(&base) {
        return Some(base);
    }
    let bs = base.to_string_lossy().to_string();
    for e in RESOLVE_EXTS {
        let p = PathBuf::from(format!("{bs}{e}"));
        if isfile(&p) {
            return Some(p);
        }
    }
    let ext = ext_of(&base);
    if [".js", ".jsx", ".mjs", ".cjs"].contains(&ext.as_str()) {
        let root = &bs[..bs.len() - ext.len()];
        for e2 in [".ts", ".tsx", ".mts", ".cts", ".d.ts"] {
            let p = PathBuf::from(format!("{root}{e2}"));
            if isfile(&p) {
                return Some(p);
            }
        }
    }
    if base.is_dir() {
        for e in RESOLVE_EXTS {
            let p = base.join(format!("index{e}"));
            if isfile(&p) {
                return Some(p);
            }
        }
        if isfile(&base.join("package.json")) {
            return Some(base);
        }
    }
    None
}

fn fnmatch(name: &str, pat: &str) -> bool {
    let (n, p): (Vec<char>, Vec<char>) = (name.to_lowercase().chars().collect(), pat.to_lowercase().chars().collect());
    fn go(n: &[char], p: &[char]) -> bool {
        match p.first() {
            None => n.is_empty(),
            Some('*') => (0..=n.len()).any(|i| go(&n[i..], &p[1..])),
            Some('?') => !n.is_empty() && go(&n[1..], &p[1..]),
            Some('[') => {
                let Some(end) = p.iter().skip(1).position(|&c| c == ']').map(|x| x + 1) else { return !n.is_empty() && n[0] == '[' && go(&n[1..], &p[1..]) };
                if n.is_empty() {
                    return false;
                }
                let set = &p[1..end];
                let (neg, set) = if set.first() == Some(&'!') { (true, &set[1..]) } else { (false, set) };
                let mut hit = false;
                let mut i = 0;
                while i < set.len() {
                    if i + 2 < set.len() && set[i + 1] == '-' {
                        hit |= set[i] <= n[0] && n[0] <= set[i + 2];
                        i += 3;
                    } else {
                        hit |= set[i] == n[0];
                        i += 1;
                    }
                }
                hit != neg && go(&n[1..], &p[end + 1..])
            }
            Some(&c) => !n.is_empty() && n[0] == c && go(&n[1..], &p[1..]),
        }
    }
    go(&n, &p)
}

fn gitignore_rules(d: &Path) -> Vec<String> {
    read(&d.join(".gitignore")).map(|t| t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!')).map(String::from).collect()).unwrap_or_default()
}

/// a missing file a build step generates (gitignored, or *.generated.* / *.gen.*) is not a bug
fn build_artifact(target: &Path) -> bool {
    let base = target.file_name().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
    let parent = target.parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
    if re(r"[.-](generated|gen|auto)\.").is_match(&base) || ["generated", "__generated__", "gen"].contains(&parent.as_str()) {
        return true;
    }
    let mut d = target.parent().map(Path::to_path_buf).unwrap_or_default();
    for _ in 0..10 {
        let rules = gitignore_rules(&d);
        if !rules.is_empty() {
            if let Ok(r) = target.strip_prefix(&d) {
                let rel = r.to_string_lossy().replace('\\', "/");
                let parts: Vec<&str> = rel.split('/').collect();
                for r in &rules {
                    let r2 = r.trim_end_matches('/');
                    let r2 = r2.strip_prefix('/').unwrap_or(r2);
                    if r2.contains('/') {
                        if fnmatch(&rel, r2) || rel.starts_with(&format!("{r2}/")) {
                            return true;
                        }
                    } else if parts.iter().any(|p| fnmatch(p, r2)) {
                        return true;
                    }
                }
            }
        }
        if d.join(".git").is_dir() {
            break;
        }
        match d.parent() {
            Some(p) if p != d => d = p.to_path_buf(),
            _ => break,
        }
    }
    false
}

fn is_relative(spec: &str) -> bool {
    spec.starts_with("./") || spec.starts_with("../") || spec == "." || spec == ".."
}

fn is_js(p: &Path) -> bool {
    let s = p.to_string_lossy().to_lowercase();
    JS_EXTS.iter().any(|e| s.ends_with(e))
}

/// (names, has_default, unknown, spans) for module p, following export * chains
fn module_exports(p: &Path) -> (HashSet<String>, bool, bool, String) {
    let Some(info) = js_info(p) else { return (HashSet::new(), false, true, String::new()) };
    if info.unknown {
        return (HashSet::new(), false, true, String::new());
    }
    let (mut names, mut spans) = (info.exports.clone(), info.spans.clone());
    let mut unknown = false;
    let dir = p.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut todo: Vec<(PathBuf, String)> = info.stars.iter().map(|s| (dir.clone(), s.clone())).collect();
    let mut seen: HashSet<String> = [ncase(p)].into();
    while let Some((d, spec)) = todo.pop() {
        if !is_relative(&spec) {
            unknown = true;
            break;
        }
        let t = resolve(&d, &spec);
        let Some(t) = t.filter(|t| is_js(t)) else {
            unknown = true;
            break;
        };
        if !seen.insert(ncase(&t)) {
            continue;
        }
        let Some(ti) = js_info(&t).filter(|ti| !ti.unknown) else {
            unknown = true;
            break;
        };
        names.extend(ti.exports.iter().cloned());
        spans += &format!("\n{}", ti.spans);
        let td = t.parent().map(Path::to_path_buf).unwrap_or_default();
        todo.extend(ti.stars.iter().map(|s| (td.clone(), s.clone())));
    }
    (names, info.has_default, unknown, spans)
}

fn maybe_exported(name: &str, spans: &str) -> bool {
    fre(&format!(r"(?<![\w$]){}(?![\w$])", fesc(name))).is_match(spans).unwrap_or(false)
}

/// difflib.SequenceMatcher(None, a, b).ratio()
fn ratio(a: &str, b: &str) -> f64 {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    fn matches(a: &[char], b: &[char]) -> usize {
        let (mut bi, mut bj, mut bk) = (0, 0, 0);
        for i in 0..a.len() {
            for j in 0..b.len() {
                let mut k = 0;
                while i + k < a.len() && j + k < b.len() && a[i + k] == b[j + k] {
                    k += 1;
                }
                if k > bk {
                    (bi, bj, bk) = (i, j, k);
                }
            }
        }
        if bk == 0 {
            return 0;
        }
        bk + matches(&a[..bi], &b[..bj]) + matches(&a[bi + bk..], &b[bj + bk..])
    }
    let t = a.len() + b.len();
    if t == 0 { 1.0 } else { 2.0 * matches(&a, &b) as f64 / t as f64 }
}

fn close_match(name: &str, cands: &[String]) -> Option<String> {
    let mut best: Option<(f64, &String)> = None;
    for c in cands {
        let r = ratio(name, c);
        // difflib takes the largest (score, word): on a tie the larger word wins
        if r >= 0.6 && best.map(|b| r > b.0 || (r == b.0 && c > b.1)).unwrap_or(true) {
            best = Some((r, c));
        }
    }
    best.map(|b| b.1.clone())
}

fn sorted_names(names: &HashSet<String>) -> Vec<String> {
    let mut l: Vec<String> = names.iter().cloned().collect();
    l.sort_by_key(|s| (s.starts_with('_'), s.to_lowercase()));
    l
}

fn fmt_exports(names: &HashSet<String>, has_default: bool, name: Option<&str>) -> String {
    let lst = sorted_names(names);
    let hint = name.and_then(|n| close_match(n, &lst)).map(|c| format!("; did you mean '{c}'?")).unwrap_or_default();
    let mut shown: Vec<String> = lst.iter().take(10).cloned().collect();
    if has_default {
        shown.push("default".into());
    }
    let more = if lst.len() > 10 { format!(", … {} more", lst.len() - 10) } else { String::new() };
    format!("(exports: {}{more}{hint})", if shown.is_empty() { "nothing".to_string() } else { shown.join(", ") })
}

type Out = Vec<(Option<usize>, String)>;

fn check_imports(path: &Path, info: &JsInfo, out: &mut Out) {
    let d = path.parent().map(Path::to_path_buf).unwrap_or_default();
    for imp in &info.imports {
        let spec = &imp.spec;
        if !is_relative(spec) {
            continue;
        }
        let Some(t) = resolve(&d, spec) else {
            if !build_artifact(&normpath(&d.join(strip_query(spec)))) {
                out.push((Some(imp.line), format!("cannot resolve import '{spec}' (no such file)")));
            }
            continue;
        };
        if imp.type_only || !imp.parsed || ["side", "dynamic", "require"].contains(&imp.kind) {
            continue;
        }
        let tl = t.to_string_lossy().to_lowercase();
        if !is_js(&t) || tl.ends_with(".d.ts") {
            continue;
        }
        let (names, has_def, unknown, spans) = module_exports(&t);
        if unknown {
            continue;
        }
        let tinfo = js_info(&t);
        for (imp_name, _, ln) in &imp.names {
            if imp_name == "default" {
                if !has_def {
                    out.push((Some(*ln), format!("'{spec}' has no default export {}", fmt_exports(&names, has_def, None))));
                }
                continue;
            }
            if names.contains(imp_name) || maybe_exported(imp_name, &spans) {
                continue;
            }
            if tinfo.as_ref().map(|ti| ti.fuzzy && maybe_exported(imp_name, &ti.masked)).unwrap_or(false) {
                continue;
            }
            out.push((Some(*ln), format!("'{imp_name}' is not exported by {spec} {}", fmt_exports(&names, has_def, Some(imp_name)))));
        }
        if let Some(dn) = &imp.default {
            if !has_def {
                out.push((Some(imp.line), format!("'{spec}' has no default export, but is imported as `import {dn} from` {}", fmt_exports(&names, has_def, None))));
            }
        }
    }
}

fn global_directive(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    for m in re(r"/\*\s*(?:global|globals|eslint-env)\s+([^*]*)\*/").captures_iter(text) {
        out.extend(re(ID).find_iter(&m[1]).map(|x| x.as_str().to_string()));
    }
    out
}

fn counter(r: &FRegex, t: &str, group: usize) -> HashMap<String, usize> {
    let mut c = HashMap::new();
    for m in fcaps(r, t) {
        *c.entry(m.get(group).unwrap().as_str().to_string()).or_insert(0) += 1;
    }
    c
}

/// calls to names that occur in the file only as calls (never declared / imported / assigned / passed)
fn check_calls(info: &JsInfo, out: &mut Out, extra_masked: &str, extra_globals: &HashSet<String>) {
    let code = &info.masked;
    let b = code.as_bytes();
    if code.matches('\n').count() > CALL_CHECK_MAX_LINES {
        return;
    }
    let mut called: Vec<(String, Vec<usize>)> = vec![];
    for m in fcaps(&fre(&format!(r"(?<![\w$#@.])({ID})\s*\(")), code) {
        let g = m.get(1).unwrap();
        let nm = g.as_str();
        if js_keywords().contains(nm) || js_globals().contains(nm) || extra_globals.contains(nm) {
            continue;
        }
        match called.iter_mut().find(|x| x.0 == nm) {
            Some(x) => x.1.push(g.start()),
            None => called.push((nm.to_string(), vec![g.start()])),
        }
    }
    if called.is_empty() {
        return;
    }
    let total = counter(&fre(&format!(r"(?<![\w$#])({ID})")), code, 1);
    let calls_any = counter(&fre(&format!(r"(?<![\w$#])({ID})\s*\(")), code, 1);
    let extra = if extra_masked.is_empty() { HashMap::new() } else { counter(&fre(&format!(r"(?<![\w$#])({ID})")), extra_masked, 1) };
    for (nm, poss) in called {
        if total.get(&nm) != calls_any.get(&nm) || extra.get(&nm).copied().unwrap_or(0) > 0 {
            continue;
        }
        let (mut bare, mut declared) = (vec![], false);
        for o in poss {
            let k = prev_sig(b, o);
            if k >= 0 && b[k as usize] == b'.' && !(k >= 2 && &b[k as usize - 2..=k as usize] == b"...") {
                continue; // member call (multi-line chain)
            }
            let pw = if k >= 0 && is_idb(b[k as usize]) { prev_word(b, k) } else { String::new() };
            if ["function", "get", "set", "static", "async", "class", "interface", "type", "declare", "abstract", "public", "private", "protected", "override", "readonly"].contains(&pw.as_str()) {
                declared = true;
                break;
            }
            if k >= 0 && b[k as usize] == b'*' {
                declared = true;
                break;
            }
            if pw == "new" {
                continue;
            }
            let Some(par) = code[o..].find('(').map(|x| x + o) else {
                declared = true;
                break;
            };
            let Some(e) = match_close(b, par) else {
                declared = true;
                break;
            };
            let after = code[e + 1..(e + 40).min(code.len())].trim_start();
            if after.starts_with('{') || after.starts_with(':') || after.starts_with("=>") {
                declared = true;
                break;
            }
            bare.push(o);
        }
        if declared || bare.is_empty() {
            continue;
        }
        out.push((Some(info.lines.line(bare[0])), format!("'{nm}' is called but not defined or imported in this file")));
    }
}

fn check_jsx_tags(info: &JsInfo, out: &mut Out, extra_globals: &HashSet<String>) {
    let mut seen = HashSet::new();
    for (nm, pos) in &info.tags {
        if seen.contains(nm) || js_globals().contains(nm.as_str()) || extra_globals.contains(nm) {
            continue;
        }
        seen.insert(nm.clone());
        let tagpos: HashSet<usize> = info.tags.iter().filter(|t| &t.0 == nm).map(|t| t.1).collect();
        let occ: Vec<usize> = fcaps(&fre(&format!(r"(?<![\w$#]){}(?![\w$])", fesc(nm))), &info.masked).iter().map(|m| m.get(0).unwrap().start()).collect();
        if occ.iter().any(|o| !tagpos.contains(o)) {
            continue;
        }
        out.push((Some(info.lines.line(*pos)), format!("<{nm}> is used in JSX but not defined or imported in this file")));
    }
}

fn is_statement_start(code: &str, pos: usize) -> bool {
    let b = code.as_bytes();
    let mut k = prev_sig(b, pos);
    while k >= 0 && is_idb(b[k as usize]) {
        let w = prev_word(b, k);
        if ["export", "default", "async", "declare", "abstract"].contains(&w.as_str()) {
            k = prev_sig(b, (k - w.len() as isize + 1) as usize);
            continue;
        }
        return !["return", "yield", "await", "typeof", "void", "new", "case", "in", "of", "instanceof", "delete", "throw"].contains(&w.as_str()) && code[(k + 1) as usize..pos].contains('\n');
    }
    k < 0 || b";{}".contains(&b[k as usize]) || (b")]".contains(&b[k as usize]) && code[(k + 1) as usize..pos].contains('\n'))
}

fn check_duplicates(info: &JsInfo, out: &mut Out, is_module: bool, is_ts: bool) {
    let code = &info.masked;
    let b = code.as_bytes();
    let idx = depth_index(code);
    let mut seen: Vec<(String, usize)> = vec![];
    let mut found: Vec<(usize, &str, String, usize)> = vec![]; // (start, kind, name, name end)
    for (kind, p) in [
        ("function", format!(r"function(?<![\w$.]function)\s*\*?\s*({ID})")),
        ("class", format!(r"class(?<![\w$.]class)\s+({ID})")),
        ("const", format!(r"const(?<![\w$.]const)\s+({ID})\s*[=:;,\n]")),
        ("let", format!(r"let(?<![\w$.]let)\s+({ID})\s*[=:;,\n]")),
    ] {
        for m in fcaps(&fre(&p), code) {
            let g = m.get(0).unwrap();
            found.push((g.start(), kind, m[1].to_string(), g.end()));
        }
    }
    found.sort_by_key(|x| x.0);
    for (start, kind, name, end) in found {
        if depth_at(&idx, start) != 0 || !is_statement_start(code, start) {
            continue;
        }
        if kind == "function" {
            if !is_module {
                continue; // sloppy scripts may redeclare functions
            }
            // TS overload signatures have no body
            let Some(par) = code[end..].find('(').map(|x| x + end) else { continue };
            let Some(e) = match_close(b, par) else { continue };
            let tail = &code[e + 1..(e + 300).min(code.len())];
            if !re(r"^\s*(?::[^{;\n]*)?\s*\{").is_match(tail) {
                continue;
            }
        }
        let ln = info.lines.line(start);
        match seen.iter().find(|s| s.0 == name) {
            Some((_, prev)) => out.push((Some(ln), format!("duplicate top-level declaration of '{name}' (first declared at line {prev})"))),
            None => seen.push((name, ln)),
        }
    }
    if is_module {
        let mut imported: HashMap<String, usize> = HashMap::new();
        for imp in &info.imports {
            if imp.kind != "import" || imp.type_only {
                continue;
            }
            for (_, loc, ln) in &imp.names {
                imported.insert(loc.clone(), *ln);
            }
            if let Some(d) = &imp.default {
                imported.insert(d.clone(), imp.line);
            }
        }
        for (name, ln) in &seen {
            if let Some(il) = imported.get(name) {
                if !is_ts {
                    out.push((Some(*ln), format!("'{name}' is declared here but also imported at line {il}")));
                }
            }
        }
    }
}

// ---------------------------------------------------------------- reverse index

fn walk(root: &Path) -> Vec<PathBuf> {
    static C: OnceLock<Mutex<HashMap<String, (Instant, Vec<PathBuf>)>>> = OnceLock::new();
    let c = C.get_or_init(|| Mutex::new(HashMap::new()));
    let key = ncase(root);
    if let Some((t, v)) = c.lock().unwrap().get(&key) {
        if t.elapsed().as_secs_f64() < 10.0 {
            return v.clone();
        }
    }
    let mut files = vec![];
    let mut stack = vec![root.to_path_buf()];
    'w: while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let mut ents: Vec<_> = rd.flatten().collect();
        ents.sort_by_key(|e| e.file_name());
        for e in ents {
            let name = e.file_name().to_string_lossy().to_string();
            let p = e.path();
            if p.is_dir() {
                if !SKIP_DIRS.contains(&name.as_str()) && !name.starts_with('.') {
                    stack.push(p);
                }
            } else {
                let low = name.to_lowercase();
                if (JS_EXTS.iter().any(|x| low.ends_with(x)) || low.ends_with(".html") || low.ends_with(".htm")) && !low.ends_with(".min.js") && !low.ends_with(".bundle.js") && !low.ends_with(".d.ts") {
                    files.push(p);
                    if files.len() >= INDEX_MAX_FILES {
                        break 'w;
                    }
                }
            }
        }
    }
    c.lock().unwrap().insert(key, (Instant::now(), files.clone()));
    files
}

fn raw_specs(p: &Path) -> HashSet<String> {
    read(p).map(|t| re(r#"['"](\.{1,2}/[^'"\n]*)['"]"#).captures_iter(&t).map(|c| c[1].to_string()).collect()).unwrap_or_default()
}

fn split_ext(s: &str) -> (&str, &str) {
    let name_start = s.rfind(['\\', '/']).map(|i| i + 1).unwrap_or(0);
    match s[name_start..].rfind('.') {
        Some(i) if i > 0 => (&s[..name_start + i], &s[name_start + i..]),
        _ => (s, ""),
    }
}

/// does a relative spec from `from` (probably) point at target? string-only
fn spec_targets(from: &Path, spec: &str, target_nc: &str) -> bool {
    let base = ncase(&normpath(&from.join(strip_query(spec))));
    if base == target_nc {
        return true;
    }
    let (mut troot, text) = split_ext(target_nc);
    if text == ".ts" && troot.ends_with(".d") {
        troot = &troot[..troot.len() - 2];
    }
    let (broot, bext) = split_ext(&base);
    if base == troot {
        return true;
    }
    if [".js", ".jsx", ".mjs", ".cjs"].contains(&bext) && broot == troot {
        return true;
    }
    if let Some(i) = troot.rfind('\\') {
        if &troot[i + 1..] == "index" && base == troot[..i] {
            return true;
        }
    }
    false
}

fn check_importers(path: &Path, info: &JsInfo, root: &Path, rel_of: &dyn Fn(&Path) -> String, out: &mut Out) {
    if info.unknown || !info.has_esm || !info.stars.is_empty() {
        return;
    }
    let names = &info.exports;
    let mut spans = info.spans.clone();
    if info.fuzzy {
        spans += &format!("\n{}", info.masked);
    }
    let target_nc = ncase(path);
    let mut stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    if stem.ends_with(".d") {
        stem.truncate(stem.len() - 2);
    }
    if stem == "index" {
        stem = path.parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    }
    let mut found = 0;
    for f in walk(root) {
        if ncase(&f) == target_nc {
            continue;
        }
        let specs = raw_specs(&f);
        if specs.is_empty() || !specs.iter().any(|s| s.contains(&stem)) {
            continue;
        }
        let fd = f.parent().map(Path::to_path_buf).unwrap_or_default();
        let hits: Vec<&String> = specs.iter().filter(|s| spec_targets(&fd, s, &target_nc)).collect();
        if hits.is_empty() {
            continue;
        }
        let fl = f.to_string_lossy().to_lowercase();
        if fl.ends_with(".html") || fl.ends_with(".htm") {
            continue;
        }
        let Some(fi) = js_info(&f) else { continue };
        for imp in &fi.imports {
            if !hits.contains(&&imp.spec) || imp.type_only || !imp.parsed || !["import", "export-from"].contains(&imp.kind) {
                continue;
            }
            for (imp_name, _, ln) in &imp.names {
                if imp_name == "default" {
                    if !info.has_default {
                        out.push((None, format!("default export is imported by {}:{ln} but this file has none", rel_of(&f))));
                    }
                    continue;
                }
                if names.contains(imp_name) || maybe_exported(imp_name, &spans) {
                    continue;
                }
                let hint = close_match(imp_name, &sorted_names(names)).map(|c| format!(" (did you mean '{c}'?)")).unwrap_or_default();
                out.push((None, format!("'{imp_name}' is imported by {}:{ln} but no longer exported{hint}", rel_of(&f))));
                found += 1;
            }
            if imp.default.is_some() && !info.has_default {
                out.push((None, format!("default export is imported by {}:{} but this file has none", rel_of(&f), imp.line)));
            }
        }
        if found >= MAX_PROBLEMS {
            break;
        }
    }
}

// ---------------------------------------------------------------- HTML

fn blank_keep(s: &str) -> String {
    s.bytes().map(|b| if b == b'\n' { '\n' } else { ' ' }).collect()
}

fn html_diagnose(path: &Path, text: &str, out: &mut Out) {
    let d = path.parent().map(Path::to_path_buf).unwrap_or_default();
    // html comments can hold commented-out <script> tags: blank them (keeping offsets)
    let text = re(r"(?s)<!--.*?-->").replace_all(text, |c: &regex::Captures| blank_keep(&c[0])).into_owned();
    let mut blocks = vec![];
    let mut classic_external = false;
    for m in re(r"(?is)<script\b([^>]*)>(.*?)</script\s*>").captures_iter(&text) {
        let attrs = &m[1];
        let is_mod = re(r#"(?i)type\s*=\s*['"]?module"#).is_match(attrs);
        if let Some(t) = re(r#"(?i)type\s*=\s*['"]?([\w/+-]+)"#).captures(attrs) {
            if !is_mod && !["text/javascript", "application/javascript"].contains(&t[1].to_lowercase().as_str()) {
                continue; // importmap, json, shaders, templates
            }
        }
        if let Some(src) = re(r#"(?i)\bsrc\s*=\s*(?:"([^"]+)"|'([^']+)')"#).captures(attrs) {
            let s = src.get(1).or(src.get(2)).unwrap().as_str().trim().to_string();
            if !is_mod {
                classic_external = true;
            }
            if !re(r"(?i)^(?:[a-z][\w+.-]*:|//|/|#|\{|\$|<)").is_match(&s) && !s.contains("{{") && !s.contains("${") && resolve(&d, &s).is_none() && !isfile(&normpath(&d.join(strip_query(&s)))) {
                let start = m.get(0).unwrap().start();
                out.push((Some(text[..start].matches('\n').count() + 1), format!("<script src=\"{s}\"> does not exist")));
            }
            continue;
        }
        let g = m.get(2).unwrap();
        blocks.push((g.start(), g.end(), is_mod));
    }
    if blocks.is_empty() {
        return;
    }
    let mut masked_all = vec![];
    let mut infos = vec![];
    for &(a, b, is_mod) in &blocks {
        let virt = format!("{}{}", blank_keep(&text[..a]), &text[a..b]);
        let (masked, tags) = mask_js(&virt, false);
        masked_all.push(masked[a..].to_string());
        infos.push((analyze_js(&virt, masked, tags), is_mod));
    }
    let g = global_directive(&text);
    for (i, (info, is_mod)) in infos.iter().enumerate() {
        if !is_mod {
            continue;
        }
        check_imports(path, info, out);
        check_duplicates(info, out, true, false);
        if !classic_external {
            let others: Vec<&str> = masked_all.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, s)| s.as_str()).collect();
            check_calls(info, out, &others.join("\n"), &g);
        }
    }
}

// ---------------------------------------------------------------- Solidity

#[derive(Clone, Default)]
struct SolMembers {
    funcs: HashSet<String>,
    mods: HashSet<String>,
    events: HashMap<String, HashSet<Option<usize>>>,
    errors: HashMap<String, HashSet<Option<usize>>>,
    types: HashSet<String>,
    vars: HashSet<String>,
    headers: Vec<(usize, String)>,
}

#[derive(Clone)]
struct SolContract {
    name: String,
    parents: Vec<String>,
    parents_ok: bool,
    start: usize,
    end: usize,
    m: SolMembers,
}

#[derive(Clone)]
struct SolImport {
    spec: String,
    line: usize,
    aliases: HashMap<String, String>,
}

struct SolInfo {
    code: String,
    asm: String,
    lines: Lines,
    imports: Vec<SolImport>,
    contracts: Vec<SolContract>,
    top: SolMembers,
}

/// i at '(' -> number of params / args, None for named args `({a: 1})`
fn sol_params(code: &str, i: usize) -> Option<usize> {
    let e = match_close(code.as_bytes(), i)?;
    let inner = code[i + 1..e].trim();
    if inner.is_empty() {
        return Some(0);
    }
    if inner.starts_with('{') {
        return None;
    }
    Some(split_top(inner).len())
}

fn sol_members(body: &str, off: usize) -> SolMembers {
    let mut r = SolMembers::default();
    for m in fcaps(&fre(r"(?<![\w$])(function|modifier)\s+(\w+)\s*\("), body) {
        if &m[1] == "function" { r.funcs.insert(m[2].to_string()) } else { r.mods.insert(m[2].to_string()) };
    }
    for m in fcaps(&fre(r"(?<![\w$])modifier\s+(\w+)\s*[{;]"), body) {
        r.mods.insert(m[1].to_string());
    }
    for m in fcaps(&fre(r"(?<![\w$])(event|error)\s+(\w+)\s*\("), body) {
        let cnt = sol_params(body, m.get(0).unwrap().end() - 1);
        let t = if &m[1] == "event" { &mut r.events } else { &mut r.errors };
        t.entry(m[2].to_string()).or_default().insert(cnt);
    }
    for m in fcaps(&fre(r"(?<![\w$])(?:struct|enum)\s+(\w+)|(?<![\w$])type\s+(\w+)\s+is\b"), body) {
        r.types.insert(m.get(1).or(m.get(2)).unwrap().as_str().to_string());
    }
    // state variables / constants: last identifier before = or ; in depth-0 statements
    let (mut depth, mut stmt_start) = (0i32, 0usize);
    let words = re(r"\w+");
    for (k, ch) in body.bytes().enumerate() {
        if b"({[".contains(&ch) {
            depth += 1;
        } else if b")}]".contains(&ch) {
            depth -= 1;
            if depth == 0 && ch == b'}' {
                stmt_start = k + 1;
            }
        } else if depth == 0 && ch == b';' {
            let stmt = &body[stmt_start.min(k)..k];
            stmt_start = k + 1;
            // split at the first '=' that is not part of '=>'
            let sb = stmt.as_bytes();
            let cut = (0..sb.len()).find(|&i| sb[i] == b'=' && sb.get(i + 1) != Some(&b'>')).unwrap_or(sb.len());
            let ws: Vec<&str> = words.find_iter(&stmt[..cut]).map(|m| m.as_str()).collect();
            if let (Some(f), Some(l)) = (ws.first(), ws.last()) {
                if !["using", "import", "pragma", "function", "event", "error", "modifier"].contains(f) {
                    r.vars.insert(l.to_string());
                }
            }
        }
    }
    let bb = body.as_bytes();
    for m in fcaps(&fre(r"(?<![\w$])(function\s+\w+|constructor|modifier\s+\w+|fallback|receive)\s*\("), body) {
        let p = m.get(0).unwrap().end() - 1;
        let Some(e) = match_close(bb, p) else { continue };
        let hm = re(r"^[^{;]*").find(&body[e + 1..]).map(|x| x.as_str()).unwrap_or("");
        r.headers.push((off + e + 1, hm.to_string()));
    }
    r
}

fn parse_sol(text: &str) -> SolInfo {
    let code = mask_sol(text);
    let l = Lines::new(&code);
    let mut imports = vec![];
    for m in fcaps(&fre(r"(?<![\w$])import\s+([^;]*);"), &code) {
        let g = m.get(1).unwrap();
        let body = g.as_str();
        let Some(q) = body.find(['\'', '"']) else { continue };
        let Some((spec, _)) = string_at(text, &code, g.start() + q) else { continue };
        let mut aliases = HashMap::new();
        if let Some(sel) = re(r"^\s*\{([^}]*)\}").captures(body) {
            for part in sel[1].split(',') {
                if let Some(pm) = re(r"^\s*(\w+)(?:\s+as\s+(\w+))?\s*$").captures(part) {
                    if let Some(a) = pm.get(2) {
                        aliases.insert(a.as_str().to_string(), pm[1].to_string());
                    }
                }
            }
        }
        imports.push(SolImport { spec, line: l.line(m.get(0).unwrap().start()), aliases });
    }
    // blank assembly blocks (Yul has its own builtins) for the call checks
    let mut asm = code.clone().into_bytes();
    for m in fcaps(&fre(r#"(?<![\w$])assembly\s*(?:"[^"]*"\s*)?(?:\([^)]*\)\s*)?\{"#), &code) {
        let end = m.get(0).unwrap().end();
        if let Some(e) = match_close(code.as_bytes(), end - 1) {
            for x in asm.iter_mut().take(e).skip(end) {
                if *x != b'\n' {
                    *x = b' ';
                }
            }
        }
    }
    let asm = String::from_utf8_lossy(&asm).into_owned();
    let mut contracts: Vec<SolContract> = vec![];
    let mut spans: Vec<(usize, usize)> = vec![];
    for m in fcaps(&fre(r"(?<![\w$])(?:abstract\s+)?(contract|interface|library)\s+(\w+)\s*(?:is\s+([^{]*))?\{"), &code) {
        let g0 = m.get(0).unwrap();
        let bo = g0.end() - 1;
        let Some(e) = match_close(code.as_bytes(), bo) else { continue };
        if let Some(last) = spans.last() {
            if last.0 < g0.start() && g0.start() < last.1 {
                continue;
            }
        }
        spans.push((g0.start(), e));
        let (mut parents, mut parents_ok) = (vec![], true);
        if let Some(ps) = m.get(3) {
            for part in split_top(ps.as_str()) {
                match re(r"(?s)^([\w.]+)\s*(\(.*\))?\s*$").captures(part.trim()) {
                    Some(pm) => parents.push(pm[1].to_string()),
                    None => parents_ok = false,
                }
            }
        }
        let mem = sol_members(&code[bo + 1..e], bo + 1);
        let c = SolContract { name: m[2].to_string(), parents, parents_ok, start: bo + 1, end: e, m: mem };
        contracts.retain(|x| x.name != c.name);
        contracts.push(c);
    }
    let mut outside = code.clone().into_bytes();
    for (a, b) in &spans {
        for x in outside.iter_mut().take(b + 1).skip(*a) {
            *x = b' ';
        }
    }
    let outside = String::from_utf8_lossy(&outside).into_owned();
    let top = sol_members(&outside, 0);
    SolInfo { code, asm, lines: l, imports, contracts, top }
}

fn sol_info(p: &Path) -> Option<Arc<SolInfo>> {
    static C: OnceLock<Mutex<HashMap<String, (Stamp, Option<Arc<SolInfo>>)>>> = OnceLock::new();
    let c = C.get_or_init(|| Mutex::new(HashMap::new()));
    let st = stamp(p)?;
    let key = ncase(p);
    if let Some((s, v)) = c.lock().unwrap().get(&key) {
        if *s == st {
            return v.clone();
        }
    }
    let v = if st.1 > MAX_BYTES { None } else { read(p).map(|t| Arc::new(parse_sol(&t))) };
    let mut g = c.lock().unwrap();
    if g.len() > 5000 {
        g.clear();
    }
    g.insert(key, (st, v.clone()));
    v
}

fn sol_resolve(from: &Path, spec: &str) -> Option<PathBuf> {
    if spec.starts_with("./") || spec.starts_with("../") {
        let t = normpath(&from.join(spec));
        return isfile(&t).then_some(t);
    }
    let mut d = from.to_path_buf();
    for _ in 0..12 {
        let rm = d.join("remappings.txt");
        if isfile(&rm) {
            for line in read(&rm).unwrap_or_default().lines() {
                if let Some((k, v)) = line.split_once('=') {
                    let k = k.rsplit(':').next().unwrap_or("").trim();
                    if !k.is_empty() && spec.starts_with(k) {
                        let t = normpath(&d.join(format!("{}{}", v.trim(), &spec[k.len()..])));
                        if isfile(&t) {
                            return Some(t);
                        }
                    }
                }
            }
        }
        let t = d.join("node_modules").join(spec);
        if isfile(&t) {
            return Some(normpath(&t));
        }
        let t = d.join(spec);
        if isfile(&t) && (isfile(&d.join("hardhat.config.js")) || isfile(&d.join("foundry.toml")) || isfile(&d.join("hardhat.config.ts"))) {
            return Some(normpath(&t));
        }
        match d.parent() {
            Some(p) if p != d => d = p.to_path_buf(),
            _ => break,
        }
    }
    None
}

fn sol_chain<'a>(c: &'a SolContract, all: &'a HashMap<String, SolContract>) -> (Vec<&'a SolContract>, bool) {
    let (mut chain, mut seen, mut todo) = (vec![], HashSet::new(), vec![c]);
    while let Some(x) = todo.pop() {
        if !seen.insert(x.name.clone()) {
            continue;
        }
        if !x.parents_ok {
            return (chain, false);
        }
        chain.push(x);
        for p in &x.parents {
            match all.get(p) {
                Some(pc) if !p.contains('.') => todo.push(pc),
                _ => return (chain, false),
            }
        }
    }
    (chain, true)
}

fn sol_diagnose(path: &Path, info: Arc<SolInfo>, out: &mut Out) {
    let d = path.parent().map(Path::to_path_buf).unwrap_or_default();
    for imp in &info.imports {
        let s = &imp.spec;
        if (s.starts_with("./") || s.starts_with("../")) && sol_resolve(&d, s).is_none() {
            out.push((Some(imp.line), format!("cannot resolve import \"{s}\" (no such file)")));
        }
    }
    // the universe: every file reachable through imports
    let (mut files, mut aliases, mut complete): (Vec<Arc<SolInfo>>, HashMap<String, String>, bool) = (vec![], HashMap::new(), true);
    let mut seen = HashSet::new();
    let mut todo: Vec<(PathBuf, Arc<SolInfo>)> = vec![(path.to_path_buf(), info.clone())];
    while let Some((p, inf)) = todo.pop() {
        if !seen.insert(ncase(&p)) {
            continue;
        }
        files.push(inf.clone());
        if seen.len() > 120 {
            complete = false;
            break;
        }
        let pd = p.parent().map(Path::to_path_buf).unwrap_or_default();
        for imp in &inf.imports {
            aliases.extend(imp.aliases.clone());
            match sol_resolve(&pd, &imp.spec).and_then(|t| sol_info(&t).map(|i| (t, i))) {
                Some(x) => todo.push(x),
                None => complete = false,
            }
        }
    }
    if !complete {
        return;
    }
    let mut all: HashMap<String, SolContract> = HashMap::new();
    for f in files.iter().rev() {
        for c in &f.contracts {
            all.insert(c.name.clone(), c.clone());
        }
    }
    for c in &info.contracts {
        all.insert(c.name.clone(), c.clone());
    }
    for (a, orig) in &aliases {
        if let Some(c) = all.get(orig).cloned() {
            all.entry(a.clone()).or_insert(c);
        }
    }
    let mut u = SolMembers { types: all.keys().cloned().collect(), ..Default::default() };
    for f in &files {
        let t = &f.top;
        u.funcs.extend(t.funcs.iter().cloned());
        u.types.extend(t.types.iter().cloned());
        u.vars.extend(t.vars.iter().cloned());
        for (n, c) in &t.events {
            u.events.entry(n.clone()).or_default().extend(c.iter().cloned());
        }
        for (n, c) in &t.errors {
            u.errors.entry(n.clone()).or_default().extend(c.iter().cloned());
        }
        for c in &f.contracts {
            u.types.extend(c.m.types.iter().cloned());
        }
    }
    u.types.extend(aliases.keys().cloned());
    let (asm, l) = (&info.asm, &info.lines);
    let universe_text: String = files.iter().map(|f| f.code.as_str()).collect::<Vec<_>>().join("\n");
    let kw = set(SOL_KEYWORDS);
    let builtins = set(SOL_BUILTINS);
    let elementary = re(r"^(u?int\d*|bytes\d*|u?fixed[\dx]*|address|bool|string|bytes|byte)$");
    for c in &info.contracts {
        let (chain, ok) = sol_chain(c, &all);
        if !ok {
            continue;
        }
        let mut s = u.clone();
        for cc in &chain {
            s.funcs.extend(cc.m.funcs.iter().cloned());
            s.mods.extend(cc.m.mods.iter().cloned());
            s.types.extend(cc.m.types.iter().cloned());
            s.vars.extend(cc.m.vars.iter().cloned());
            for (n, x) in &cc.m.events {
                s.events.entry(n.clone()).or_default().extend(x.iter().cloned());
            }
            for (n, x) in &cc.m.errors {
                s.errors.entry(n.clone()).or_default().extend(x.iter().cloned());
            }
        }
        let (a, b) = (c.start, c.end);
        let body = &asm[a..b];
        for m in fcaps(&fre(r"(?<![\w$])(emit|revert)\s+(\w+)\s*\("), body) {
            let (kind, nm) = (&m[1], &m[2]);
            let table = if kind == "emit" { &s.events } else { &s.errors };
            let pos = a + m.get(2).unwrap().start();
            let Some(cnts) = table.get(nm) else {
                if kind == "revert" && (s.funcs.contains(nm) || s.types.contains(nm)) {
                    continue;
                }
                let what = if kind == "emit" { "event" } else { "custom error" };
                let mut known: Vec<String> = table.keys().cloned().collect();
                known.sort();
                let hint = match close_match(nm, &known) {
                    Some(cm) => format!("; did you mean '{cm}'?"),
                    None if !known.is_empty() => format!(" (known: {})", known.iter().take(8).cloned().collect::<Vec<_>>().join(", ")),
                    None => String::new(),
                };
                out.push((Some(l.line(pos)), format!("{kind} {nm}(...): {what} '{nm}' is not declared in {} or its bases{hint}", c.name)));
                continue;
            };
            let cnt = sol_params(asm, a + m.get(0).unwrap().end() - 1);
            if let Some(cnt) = cnt {
                if !cnts.contains(&None) && !cnts.contains(&Some(cnt)) {
                    let mut ex: Vec<usize> = cnts.iter().flatten().copied().collect();
                    ex.sort();
                    out.push((Some(l.line(pos)), format!("{kind} {nm}: {cnt} argument(s) given, but {nm} is declared with {}", ex.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("/"))));
                }
            }
        }
        // modifiers in headers
        for (hpos, header) in &c.m.headers {
            if !(a <= *hpos && *hpos <= b) {
                continue;
            }
            let mut h = header.clone();
            for _ in 0..6 {
                let h2 = re(r"\([^()]*\)").replace_all(&h, |cp: &regex::Captures| " ".repeat(cp[0].len())).into_owned();
                if h2 == h {
                    break;
                }
                h = h2;
            }
            for m in fcaps(&fre(r"(?<![\w$.])(\w+)\s*(\()?"), &h) {
                let w = &m[1];
                if SOL_HEADER_WORDS.contains(&w) || kw.contains(w) || w.bytes().all(|x| x.is_ascii_digit()) {
                    continue;
                }
                if s.mods.contains(w) || s.types.contains(w) || all.contains_key(w) {
                    continue;
                }
                let st = m.get(0).unwrap().start();
                if h[..st].trim_end().ends_with('.') {
                    continue;
                }
                out.push((Some(l.line(hpos + st)), format!("modifier '{w}' is not declared in {} or its bases", c.name)));
            }
        }
        // internal calls and this.f()
        let ab = asm.as_bytes();
        for m in fcaps(&fre(r"(?<![\w$])(this\s*\.\s*)?(\w+)\s*\("), body) {
            let nm = &m[2];
            let pos = a + m.get(2).unwrap().start();
            if m.get(1).is_some() {
                if s.funcs.contains(nm) || s.vars.contains(nm) {
                    continue;
                }
                out.push((Some(l.line(pos)), format!("this.{nm}(): no function '{nm}' in {} or its bases", c.name)));
                continue;
            }
            let k = prev_sig(ab, a + m.get(0).unwrap().start());
            if k >= 0 && ab[k as usize] == b'.' {
                continue;
            }
            let pw = if k >= 0 && (ab[k as usize].is_ascii_alphanumeric() || ab[k as usize] == b'_') { prev_word(ab, k) } else { String::new() };
            if kw.contains(pw.as_str()) || ["emit", "revert", "new", "catch", "function", "modifier", "event", "error", "returns", "is", "constructor", "contract", "interface", "library"].contains(&pw.as_str()) {
                continue;
            }
            if kw.contains(nm) || builtins.contains(nm) || elementary.is_match(nm) {
                continue;
            }
            if s.funcs.contains(nm) || s.mods.contains(nm) || s.types.contains(nm) || s.vars.contains(nm) || s.events.contains_key(nm) || s.errors.contains_key(nm) || all.contains_key(nm) {
                continue;
            }
            let occ = fcaps(&fre(&format!(r"(?<![\w$]){}(?![\w$])", fesc(nm))), &universe_text).len();
            let calls = fcaps(&fre(&format!(r"(?<![\w$]){}\s*\(", fesc(nm))), &universe_text).len();
            if occ != calls || nm == "_" {
                continue;
            }
            out.push((Some(l.line(pos)), format!("'{nm}(...)' is not a function of {} or its bases (nor imported)", c.name)));
        }
    }
}

// ---------------------------------------------------------------- entry point

/// Semantic problems in one file: ["rel/path.js:12: message", ...] (at most MAX_PROBLEMS), [] when fine.
/// Never panics outward: internal failures give [].
pub fn diagnose(path: &Path, root: Option<&Path>, text: Option<&str>) -> Vec<String> {
    let path = path.to_path_buf();
    let root = root.map(Path::to_path_buf);
    let text = text.map(String::from);
    std::panic::catch_unwind(move || diagnose_inner(&path, root.as_deref(), text.as_deref())).unwrap_or_default()
}

fn diagnose_inner(p: &Path, root: Option<&Path>, text: Option<&str>) -> Vec<String> {
    let ext = ext_of(p);
    let is_html = ext == ".html" || ext == ".htm";
    if !(JS_EXTS.contains(&ext.as_str()) || is_html || ext == ".sol") {
        return vec![];
    }
    let owned;
    let text = match text {
        Some(t) => t,
        None => {
            match std::fs::metadata(p) {
                Ok(m) if m.is_file() && m.len() <= MAX_BYTES => {}
                _ => return vec![],
            }
            let Some(t) = read(p) else { return vec![] };
            owned = t;
            &owned
        }
    };
    let rel_of = |f: &Path| -> String {
        if let Some(r) = root {
            if let Ok(x) = f.strip_prefix(r) {
                return x.to_string_lossy().replace('\\', "/");
            }
        }
        f.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
    };
    let mut out: Out = vec![];
    if ext == ".sol" {
        sol_diagnose(p, Arc::new(parse_sol(text)), &mut out);
    } else if is_html {
        html_diagnose(p, text, &mut out);
    } else {
        let info = parse_js(p, text);
        let is_ts = [".ts", ".tsx", ".mts", ".cts"].contains(&ext.as_str());
        let is_module = info.has_esm || ext == ".mjs" || ext == ".mts" || is_ts || ext == ".jsx" || ext == ".tsx";
        check_imports(p, &info, &mut out);
        let is_node_script = ext == ".cjs" || ext == ".cts" || (fre(r"require(?<![\w$.]require)\s*\(").is_match(&info.masked).unwrap_or(false) && info.is_cjs);
        if is_module || is_node_script {
            let g = global_directive(text);
            check_calls(&info, &mut out, "", &g);
            if !info.tags.is_empty() {
                check_jsx_tags(&info, &mut out, &g);
            }
        }
        check_duplicates(&info, &mut out, is_module && !info.is_cjs, is_ts);
        if let Some(r) = root {
            if info.has_esm {
                check_importers(p, &info, r, &rel_of, &mut out);
            }
        }
    }
    let me = rel_of(p);
    out.sort_by_key(|x| (x.0.is_none(), x.0.unwrap_or(0)));
    let mut res: Vec<String> = vec![];
    for (ln, msg) in out {
        let s = match ln {
            Some(l) => format!("{me}:{l}: {msg}"),
            None => format!("{me}: {msg}"),
        };
        if !res.contains(&s) {
            res.push(s);
        }
        if res.len() >= MAX_PROBLEMS {
            break;
        }
    }
    res
}
