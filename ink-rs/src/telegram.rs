//! Control Ink from your phone through your own Telegram bot (`ink telegram`). The engine runs in this process.
//! Setup once: @BotFather -> /newbot -> token into ~/.ink/config.json "telegram_token"; run `ink telegram`; send
//! the bot `/pair <code>` (saved as telegram_chat_id: only that chat is obeyed from then on).
//! In the chat: any message is a task (the session continues). One live progress message shows the tools and the
//! plan; approvals come as buttons. /new /cwd <dir> /status /stop /rewind /steer <text>; other /commands go to ink.
//! Also notify(): Telegram when configured, else a Windows notification; every alert goes to ~/.ink/alerts.log.
use crate::agent::Agent;
use crate::config::{self, cfg_str};
use crate::events::{Answer, Ev, Level, Mode, Op, Shared};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

fn token() -> Option<String> {
    std::env::var("INK_TELEGRAM_TOKEN").ok().filter(|t| !t.is_empty()).or_else(|| cfg_str("telegram_token").filter(|t| !t.is_empty()))
}

pub fn api(method: &str, params: Value, timeout: u64) -> Result<Value> {
    let Some(tok) = token() else { bail!("no telegram_token in ~/.ink/config.json") };
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(timeout))).http_status_as_error(false).build().into();
    let mut r = agent.post(&format!("https://api.telegram.org/bot{tok}/{method}")).header("Content-Type", "application/json").send(params.to_string())?;
    let body: Value = serde_json::from_str(&r.body_mut().read_to_string()?)?;
    if body["ok"].as_bool() != Some(true) {
        bail!("{}", body["description"].as_str().unwrap_or("telegram error"));
    }
    Ok(body["result"].clone())
}

fn chat_id() -> Option<i64> {
    // read fresh (pairing writes it while running)
    let p = config::state().join("config.json");
    let c: Value = std::fs::read_to_string(p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({}));
    let v = &c["telegram_chat_id"];
    v.as_i64().or_else(|| v.as_str().and_then(|s| s.parse().ok()))
}

pub fn send(text: &str, chat: i64) -> Result<()> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        api("sendMessage", json!({"chat_id": chat, "text": "(empty)"}), 30)?;
    }
    for part in chars.chunks(4000) {
        api("sendMessage", json!({"chat_id": chat, "text": part.iter().collect::<String>()}), 30)?;
    }
    Ok(())
}

fn toast(title: &str, text: &str) -> bool {
    let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('\'', "''");
    let body: String = text.chars().take(300).collect();
    let ps = format!("[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime] > $null;[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType=WindowsRuntime] > $null;$x = New-Object Windows.Data.Xml.Dom.XmlDocument;$x.LoadXml('<toast><visual><binding template=\"ToastGeneric\"><text>{}</text><text>{}</text></binding></visual></toast>');$app = '{{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}}\\WindowsPowerShell\\v1.0\\powershell.exe';[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($x))", esc(title), esc(&body));
    let mut c = std::process::Command::new("powershell");
    c.args(["-NoProfile", "-NonInteractive", "-Command", &ps]);
    crate::tools::hide_window(&mut c);
    c.output().map(|o| o.status.success()).unwrap_or(false)
}

/// Deliver an alert -> how it was delivered.
pub fn notify(text: &str, title: &str) -> &'static str {
    let _ = std::fs::create_dir_all(config::state());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(config::state().join("alerts.log")) {
        use std::io::Write;
        let _ = writeln!(f, "{} {title}: {text}", chrono::Local::now().format("%Y-%m-%d %H:%M:%S"));
    }
    if let Some(c) = chat_id() {
        if token().is_some() && send(&format!("{title}\n{text}"), c).is_ok() {
            return "telegram";
        }
    }
    if toast(title, text) { "windows notification" } else { "log only" }
}

fn save_config(k: &str, v: Value) {
    let p = config::state().join("config.json");
    let mut c: Value = std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({}));
    c[k] = v;
    let _ = std::fs::create_dir_all(config::state());
    let _ = std::fs::write(&p, serde_json::to_string_pretty(&c).unwrap_or_default());
}

#[derive(Default)]
struct Turn {
    busy: bool,
    text: String,
    lines: Vec<String>,
    plan: Vec<(String, String)>,
    msg_id: Option<i64>,
    t0: Option<Instant>,
    dirty: bool,
    model: String,
}

impl Turn {
    fn progress(&self) -> String {
        let mut parts = vec![format!("⏳ working… {}s", self.t0.map(|t| t.elapsed().as_secs()).unwrap_or(0))];
        if !self.plan.is_empty() {
            parts.push(self.plan.iter().take(12).map(|(s, st)| format!("{} {s}", match st.as_str() { "done" => "✔", "doing" => "▶", "dropped" => "✘", _ => "☐" })).collect::<Vec<_>>().join("\n"));
        }
        if !self.lines.is_empty() {
            parts.push(self.lines[self.lines.len().saturating_sub(12)..].join("\n"));
        }
        parts.join("\n\n").chars().take(3900).collect()
    }
}

struct Engine {
    sh: Arc<Shared>,
    ops: mpsc::Sender<Op>,
    st: Arc<Mutex<Turn>>,
    done: Arc<std::sync::atomic::AtomicBool>,
}

impl Engine {
    fn start(chat: i64, cwd: PathBuf) -> Engine {
        let prof = config::profile();
        let sh = Arc::new(Shared::new(&prof.effort, Mode::Auto));
        let (etx, erx) = mpsc::channel::<Ev>();
        let (otx, orx) = mpsc::channel::<Op>();
        let mut ag = Agent::new(sh.clone(), etx, cwd);
        ag.resume(None);
        std::thread::spawn(move || ag.run(orx));
        let st = Arc::new(Mutex::new(Turn::default()));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        // events -> the turn state, answers and outputs to the chat
        {
            let (st, done) = (st.clone(), done.clone());
            std::thread::spawn(move || {
                for e in erx.iter() {
                    let mut t = st.lock().unwrap();
                    match e {
                        Ev::Hello { model, .. } => t.model = model,
                        Ev::TurnStart(_) => {
                            let m = std::mem::take(&mut t.model);
                            *t = Turn { busy: true, t0: Some(Instant::now()), model: m, ..Default::default() };
                        }
                        Ev::ToolStart { label, .. } => {
                            t.lines.push(format!("● {label}"));
                            t.dirty = true;
                        }
                        Ev::ToolEnd { ok, summary, .. } if !summary.is_empty() => {
                            t.lines.push(format!("{}{}", if ok { "   ⎿ " } else { "   ✗ " }, config::short(&summary, 120)));
                            t.dirty = true;
                        }
                        Ev::Plan { steps, .. } => {
                            t.plan = steps.into_iter().map(|s| (s.step, s.status)).collect();
                            t.dirty = true;
                        }
                        Ev::Text(x) => t.text.push_str(&x),
                        Ev::Notice { level, text } if level != Level::Info => {
                            t.lines.push(format!("⚠ {}", config::short(&text, 150)));
                            t.dirty = true;
                        }
                        Ev::Output(x) => {
                            drop(t);
                            let _ = send(&x.chars().take(3900).collect::<String>(), chat);
                            continue;
                        }
                        Ev::Ask { id, title, detail, .. } => {
                            let kb = json!({"inline_keyboard": [[{"text": "✅ Yes", "callback_data": format!("ask:{id}:yes")}, {"text": "♾ Always", "callback_data": format!("ask:{id}:always")}, {"text": "⛔ No", "callback_data": format!("ask:{id}:no")}]]});
                            let _ = api("sendMessage", json!({"chat_id": chat, "reply_markup": kb, "text": format!("❓ {title}\n\n{}", detail.chars().take(3000).collect::<String>())}), 30);
                        }
                        Ev::TurnEnd { secs, steps, interrupted } => {
                            let was = t.busy;
                            t.busy = false;
                            let answer = t.text.trim().to_string();
                            if let Some(mid) = t.msg_id {
                                let tail = if t.lines.is_empty() { String::new() } else { format!("\n\n{}", t.lines[t.lines.len().saturating_sub(8)..].join("\n")) };
                                let _ = api("editMessageText", json!({"chat_id": chat, "message_id": mid, "text": format!("✔ done in {secs:.0}s · {steps} steps{tail}")}), 30);
                            }
                            if !answer.is_empty() {
                                let _ = send(&answer, chat);
                            } else if was && interrupted {
                                let _ = send("⏹ stopped.", chat);
                            }
                            t.text.clear();
                            t.lines.clear();
                            t.msg_id = None;
                        }
                        Ev::Bye => break,
                        _ => {}
                    }
                }
                done.store(true, Ordering::Relaxed);
            });
        }
        // the one progress message, edited every few seconds (Telegram rate limits)
        {
            let (st, done) = (st.clone(), done.clone());
            std::thread::spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_secs(4));
                    let (text, mid) = {
                        let mut t = st.lock().unwrap();
                        if !(t.busy && t.dirty) {
                            continue;
                        }
                        t.dirty = false;
                        (t.progress(), t.msg_id)
                    };
                    match mid {
                        None => {
                            if let Ok(r) = api("sendMessage", json!({"chat_id": chat, "text": text}), 30) {
                                st.lock().unwrap().msg_id = r["message_id"].as_i64();
                            }
                        }
                        Some(m) => {
                            let _ = api("editMessageText", json!({"chat_id": chat, "message_id": m, "text": text}), 30);
                        }
                    }
                    let _ = api("sendChatAction", json!({"chat_id": chat, "action": "typing"}), 30);
                }
            });
        }
        Engine { sh, ops: otx, st, done }
    }

    fn alive(&self) -> bool {
        !self.done.load(Ordering::Relaxed)
    }

    fn busy(&self) -> bool {
        self.st.lock().unwrap().busy
    }

    fn close(self) {
        self.sh.stop.store(true, Ordering::Relaxed);
        let _ = self.ops.send(Op::Quit);
        let t0 = Instant::now();
        while self.alive() && t0.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

pub fn main() {
    if token().is_none() {
        eprintln!("ink telegram: control Ink from your phone.\n  1. In Telegram, talk to @BotFather -> /newbot -> copy the token.\n  2. Put it in ~/.ink/config.json:  \"telegram_token\": \"123456:ABC...\"\n  3. Run `ink telegram` again: it prints a pairing code; send your bot  /pair <code>");
        std::process::exit(1);
    }
    let me = match api("getMe", json!({}), 30) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("telegram: {e}");
            std::process::exit(1);
        }
    };
    let bot = me["username"].as_str().unwrap_or("bot").to_string();
    println!("Ink is listening as @{bot}");
    let mut code = None;
    if chat_id().is_none() {
        let c = format!("{:06}", (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() ^ (std::process::id() as u128 * 7919)) % 1_000_000);
        println!("Pair your chat: send  /pair {c}  to @{bot}");
        code = Some(c);
    }
    let mut cwd = cfg_str("telegram_cwd").map(PathBuf::from).unwrap_or_else(config::home);
    let mut eng: Option<Engine> = None;
    let mut offset: Option<i64> = None;
    loop {
        let updates = match api("getUpdates", json!({"timeout": 50, "offset": offset}), 70) {
            Ok(u) => u,
            Err(e) => {
                eprintln!("telegram: {e}");
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        };
        for u in updates.as_array().into_iter().flatten() {
            offset = u["update_id"].as_i64().map(|i| i + 1);
            let owner = chat_id();
            if let Some(cq) = u.get("callback_query").filter(|c| c.is_object()) {
                let chat = cq["message"]["chat"]["id"].as_i64();
                let _ = api("answerCallbackQuery", json!({"callback_query_id": cq["id"]}), 30);
                let data = cq["data"].as_str().unwrap_or("");
                if let (Some(o), Some(c), Some(e)) = (owner, chat, eng.as_ref()) {
                    if o == c {
                        if let Some(rest) = data.strip_prefix("ask:") {
                            let (aid, choice) = rest.split_once(':').unwrap_or(("0", "no"));
                            if let Some(tx) = e.sh.answers.lock().unwrap().as_ref() {
                                let _ = tx.send(Answer { id: aid.parse().unwrap_or(0), choice: choice.into(), text: String::new() });
                            }
                            let _ = send(match choice { "yes" => "✅ allowed", "always" => "♾ allowed for this session", _ => "⛔ refused" }, c);
                        }
                    }
                }
                continue;
            }
            let msg = &u["message"];
            let (Some(chat), text) = (msg["chat"]["id"].as_i64(), msg["text"].as_str().unwrap_or("").trim().to_string()) else { continue };
            if text.is_empty() {
                continue;
            }
            let Some(owner) = owner else {
                if code.as_deref().map(|c| text == format!("/pair {c}")).unwrap_or(false) {
                    save_config("telegram_chat_id", json!(chat));
                    code = None;
                    let _ = send("Paired. Send me a task. /new starts a fresh conversation.", chat);
                    println!("paired with chat {chat}");
                }
                continue;
            };
            if chat != owner {
                continue; // strangers are ignored silently
            }
            if eng.as_ref().map(|e| !e.alive()).unwrap_or(true) {
                eng = Some(Engine::start(chat, cwd.clone()));
            }
            let e = eng.as_ref().unwrap();
            let (cmd, arg) = text.split_once(' ').map(|(a, b)| (a.to_string(), b.trim().to_string())).unwrap_or((text.clone(), String::new()));
            match cmd.as_str() {
                "/start" => {
                    let _ = send("Ink here. Send me a task.", chat);
                }
                "/new" => {
                    let _ = e.ops.send(Op::Command("clear".into(), String::new()));
                    let _ = send("New conversation. What's next?", chat);
                }
                "/cwd" => {
                    let p = PathBuf::from(&arg);
                    if p.is_dir() {
                        cwd = crate::tools::normalize_path(&std::fs::canonicalize(&p).unwrap_or(p));
                        save_config("telegram_cwd", json!(cwd.to_string_lossy()));
                        eng.take().unwrap().close();
                        eng = Some(Engine::start(chat, cwd.clone()));
                        let _ = send(&format!("Folder: {}", cwd.display()), chat);
                    } else {
                        let _ = send(&format!("Not a folder: {arg}"), chat);
                    }
                }
                "/status" => {
                    let m = e.st.lock().unwrap().model.clone();
                    let _ = send(&format!("Folder: {}\nModel: {} ({})\nBusy: {}", cwd.display(), if m.is_empty() { "?" } else { &m }, e.sh.effort(), if e.busy() { "yes" } else { "no" }), chat);
                }
                "/stop" => e.sh.stop.store(true, Ordering::Relaxed),
                "/steer" => e.sh.steer.lock().unwrap().push(arg),
                "/rewind" => {
                    let _ = e.ops.send(Op::Command("undo".into(), arg));
                }
                c if c.starts_with('/') => {
                    let _ = e.ops.send(Op::Command(c[1..].to_string(), arg));
                }
                _ => {
                    if e.busy() {
                        let _ = send("Queued - I'll start it when the current task is done. (/steer <text> guides the running task instead.)", chat);
                    }
                    let _ = e.ops.send(Op::Prompt(text.clone()));
                }
            }
        }
    }
}
