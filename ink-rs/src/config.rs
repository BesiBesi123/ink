//! Paths, ~/.ink/config.json and the knobs the Python ink had (same names, same defaults).
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub fn home() -> PathBuf {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_else(|| ".".into())
}
/// ~/.ink (INK_STATE overrides it: tests run against a scratch folder)
pub fn state() -> PathBuf {
    std::env::var_os("INK_STATE").map(PathBuf::from).unwrap_or_else(|| home().join(".ink"))
}
pub fn sess_dir() -> PathBuf {
    state().join("sessions")
}
pub fn memory_dir() -> PathBuf {
    state().join("memory")
}
pub fn log_file() -> PathBuf {
    state().join("ink-rs.log")
}
/// The Python ink's app folder: guides/ and skills/ live there.
pub fn app_dir() -> PathBuf {
    if let Some(v) = cfg_str("app_dir") {
        return v.into();
    }
    home().join("llm-tune").join("inkcode")
}
pub fn guides_dir() -> PathBuf {
    app_dir().join("guides")
}

fn config() -> &'static Value {
    static C: OnceLock<Value> = OnceLock::new();
    C.get_or_init(|| {
        std::fs::read_to_string(state().join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null)
    })
}
pub fn cfg(key: &str) -> Option<&'static Value> {
    config().get(key).filter(|v| !v.is_null())
}
pub fn cfg_str(key: &str) -> Option<String> {
    cfg(key).and_then(|v| v.as_str()).map(String::from)
}
pub fn cfg_i(key: &str, d: i64) -> i64 {
    cfg(key).and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64))).unwrap_or(d)
}
pub fn cfg_b(key: &str, d: bool) -> bool {
    cfg(key).and_then(|v| v.as_bool()).unwrap_or(d)
}

pub struct Profile {
    pub title: String,
    pub port: u16,
    pub ctx: usize,
    pub exe: PathBuf,
    pub model: PathBuf,
    pub effort: String,
}

pub fn profile() -> Profile {
    let qdir = home().join("llm-tune").join("models").join("qwen4-35b-ud-iq4xs");
    Profile {
        title: "Qwen4 35B-A3B".into(),
        port: std::env::var("INK_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(cfg_i("qwen_port", 18670) as u16),
        ctx: cfg_i("qwen_ctx", 131072) as usize,
        exe: cfg_str("qwen_exe").map(PathBuf::from).unwrap_or_else(|| state().join("bin").join("inkcpp").join("inkcpp-server.exe")),
        model: cfg_str("qwen_model").map(PathBuf::from).unwrap_or_else(|| qdir.join("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")),
        effort: cfg_str("qwen_effort").unwrap_or_else(|| "high".into()),
    }
}

pub const EFFORTS: [&str; 6] = ["none", "minimal", "low", "medium", "high", "max"];

/// The Qwen4 template knows only off/low/high/xhigh: ink's scale maps onto it.
pub fn effort_wire(e: &str) -> &'static str {
    match e {
        "none" | "minimal" => "off",
        "low" => "low",
        "max" => "xhigh",
        _ => "high",
    }
}

pub struct Limits {
    pub read_lines: usize,
    pub read_chars: usize,
    pub grep_matches: usize,
    pub grep_per_file: usize,
    pub glob_show: usize,
    pub run_chars: usize,
    pub max_tokens: usize,
    pub max_steps: usize,
    pub keep_reasoning: i64,
    pub review_min_lines: usize,
    pub check_rounds: usize,
}

pub fn limits() -> &'static Limits {
    static L: OnceLock<Limits> = OnceLock::new();
    L.get_or_init(|| Limits {
        read_lines: cfg_i("read_lines", 150) as usize,
        read_chars: cfg_i("read_chars", 16000) as usize,
        grep_matches: cfg_i("grep_matches", 40) as usize,
        grep_per_file: cfg_i("grep_per_file", 20) as usize,
        glob_show: cfg_i("glob_show", 80) as usize,
        run_chars: cfg_i("run_chars", 5000) as usize,
        max_tokens: cfg_i("max_tokens", 32768) as usize,
        max_steps: cfg_i("steps_hard_cap", 250) as usize,
        keep_reasoning: cfg_i("keep_reasoning", 1),
        review_min_lines: cfg_i("review_min_lines", 8) as usize,
        check_rounds: cfg_i("check_rounds", 3) as usize,
    })
}

pub fn log(msg: &str) {
    use std::io::Write;
    let _ = std::fs::create_dir_all(state());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(log_file()) {
        let _ = writeln!(f, "{} {}", chrono::Local::now().format("%Y-%m-%d %H:%M:%S"), msg);
    }
}

pub fn short(s: &str, n: usize) -> String {
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.chars().count() <= n {
        s
    } else {
        s.chars().take(n.saturating_sub(1)).collect::<String>() + "…"
    }
}

pub fn git_bash() -> Option<PathBuf> {
    let p = Path::new(r"C:\Program Files\Git\bin\bash.exe");
    if cfg!(windows) {
        p.is_file().then(|| p.to_path_buf())
    } else {
        Some("bash".into())
    }
}
