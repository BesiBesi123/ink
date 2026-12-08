//! Engine <-> UI: events from the engine (EQ) and operations from the UI (SQ), plus the state both share
//! for the things that must act at once - interrupt, effort, mode, steering - never queued behind a turn.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};

#[derive(Clone, Debug)]
pub struct Step {
    pub step: String,
    pub status: String,
    pub subs: Vec<String>,
}

#[derive(Clone, Debug)]
pub enum Ev {
    Hello { model: String, cwd: String, session: String, resumed: usize, ctx: usize },
    Status(String),
    TurnStart(String),
    Progress(u64, u64),
    Thinking(String),
    ThinkingEnd { secs: f64, tokens: usize },
    Text(String),
    TextEnd,
    ToolStart { id: String, label: String },
    ToolArgs { name: String, chars: usize },
    ToolEnd { id: String, ok: bool, summary: String, preview: Vec<String> },
    Diff { path: String, diff: String, added: usize, removed: usize, created: bool },
    Plan { goal: String, steps: Vec<Step> },
    Notice { level: Level, text: String },
    Output(String),
    Ask { id: u64, title: String, detail: String, always: String, diff: String },
    Stats { tps: f64, pps: f64, ctx_used: u64, ctx: usize, cache_hit: f64 },
    TurnEnd { secs: f64, steps: usize, interrupted: bool },
    Sessions(Vec<(String, String, String)>),
    Bye,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Level {
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub enum Op {
    Prompt(String),
    Command(String, String),
    Quit,
}

#[derive(Clone, Debug)]
pub struct Answer {
    pub id: u64,
    pub choice: String, // yes / always / no
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Auto,
    Safe,
    Plan,
}
impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Safe => "safe",
            Mode::Plan => "plan",
        }
    }
    pub fn next(self) -> Mode {
        match self {
            Mode::Auto => Mode::Safe,
            Mode::Safe => Mode::Plan,
            Mode::Plan => Mode::Auto,
        }
    }
}

/// Read by the engine at every model call / tool boundary; written by the UI at any time.
pub struct Shared {
    pub stop: AtomicBool,
    pub busy: AtomicBool,
    pub effort: Mutex<String>,
    pub ultra: AtomicBool,
    pub mode: Mutex<Mode>,
    pub steer: Mutex<Vec<String>>,
    pub answers: Mutex<Option<mpsc::Sender<Answer>>>,
}

impl Shared {
    pub fn new(effort: &str, mode: Mode) -> Self {
        Shared {
            stop: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            effort: Mutex::new(effort.into()),
            ultra: AtomicBool::new(false),
            mode: Mutex::new(mode),
            steer: Mutex::new(Vec::new()),
            answers: Mutex::new(None),
        }
    }
    pub fn effort(&self) -> String {
        self.effort.lock().unwrap().clone()
    }
    pub fn mode(&self) -> Mode {
        *self.mode.lock().unwrap()
    }
    pub fn ultra(&self) -> bool {
        self.ultra.load(Ordering::Relaxed)
    }
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}
