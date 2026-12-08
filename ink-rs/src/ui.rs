//! The terminal UI: finished output goes into the terminal's own scrollback (selectable, scrolls like a normal
//! terminal); only the live area at the bottom (streaming text, running tools, plan, input, status line, pickers)
//! is redrawn. Effort, mode, ultracode, interrupt and steering act at once through `Shared`, even mid-turn.
use crate::config::{effort_wire, short, EFFORTS};
use crate::events::{Answer, Ev, Level, Mode, Op, Shared, Step};
use crate::md::{self, plain, wrap, Line, Md, St, ACCENT, BLUE, FAINT, GRAY, GREEN, PURPLE, RED, YELLOW};
use crossterm::cursor::{MoveToColumn, MoveUp};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::style::{Attribute, Print, ResetColor, SetAttribute, SetBackgroundColor, SetForegroundColor};
use crossterm::terminal::{self, Clear, ClearType};
use crossterm::{execute, queue};
use std::collections::{BTreeMap, VecDeque};
use std::io::{stdout, Write};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unicode_width::UnicodeWidthStr;

const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const VERBS: [&str; 8] = ["Working", "Thinking", "Crafting", "Reasoning", "Building", "Pondering", "Computing", "Brewing"];

enum Msg {
    Key(Event),
    Eng(Ev),
}

struct Pending {
    label: String,
    start: Instant,
    diff: Option<(String, String, usize, usize, bool)>,
}

enum Overlay {
    None,
    Effort(usize),
    Ask { id: u64, title: String, detail: String, always: String, diff: String, sel: usize, text: String },
    Sessions(Vec<(String, String, String)>, usize),
}

struct Editor {
    text: String,
    cur: usize, // byte offset
}
impl Editor {
    fn insert(&mut self, s: &str) {
        self.text.insert_str(self.cur, s);
        self.cur += s.len();
    }
    fn back(&mut self) {
        if let Some(c) = self.text[..self.cur].chars().last() {
            self.cur -= c.len_utf8();
            self.text.remove(self.cur);
        }
    }
    fn del(&mut self) {
        if self.cur < self.text.len() {
            self.text.remove(self.cur);
        }
    }
    fn left(&mut self) {
        if let Some(c) = self.text[..self.cur].chars().last() {
            self.cur -= c.len_utf8();
        }
    }
    fn right(&mut self) {
        if let Some(c) = self.text[self.cur..].chars().next() {
            self.cur += c.len_utf8();
        }
    }
    fn set(&mut self, s: &str) {
        self.text = s.to_string();
        self.cur = s.len();
    }
    fn clear(&mut self) {
        self.set("");
    }
}

pub struct Ui {
    sh: Arc<Shared>,
    ops: Sender<Op>,
    rx: Receiver<Msg>,
    commands: Vec<(String, String)>,
    // scrollback waiting to be printed, and the live area last drawn
    out: Vec<Line>,
    live_rows: u16,
    cur_row: u16,
    // engine state mirrored
    model: String,
    ctx: usize,
    busy: bool,
    turn_start: Instant,
    thinking: Option<(Instant, String)>,
    answer: String,
    md: Md,
    pending: BTreeMap<String, Pending>,
    writing: Option<(String, usize)>,
    status: String,
    progress: Option<(u64, u64)>,
    plan: (String, Vec<Step>),
    plan_dirty: bool,
    stats: (f64, f64, u64, f64),
    queue: VecDeque<String>,
    ed: Editor,
    hist: Vec<String>,
    hist_i: Option<usize>,
    pal_sel: usize,
    overlay: Overlay,
    flash: Option<(String, Instant)>,
    ctrl_c: Option<Instant>,
    tick: usize,
    verb: &'static str,
    quitting: bool,
}

pub fn commands() -> Vec<(String, String)> {
    crate::agent::HELP
        .lines()
        .filter_map(|l| {
            let t = l.trim_start();
            let name = t.strip_prefix('/')?.split_whitespace().next()?.to_string();
            let desc = t.splitn(2, "  ").nth(1).map(|d| d.trim().to_string()).unwrap_or_default();
            Some((name, desc))
        })
        .chain([("quit".to_string(), "exit ink".to_string()), ("stop".to_string(), "interrupt the running turn".to_string())])
        .collect()
}

impl Ui {
    pub fn run(sh: Arc<Shared>, ops: Sender<Op>, evs: Receiver<Ev>, first: Option<String>) -> anyhow::Result<()> {
        let (tx, rx) = mpsc::channel();
        let t2 = tx.clone();
        std::thread::spawn(move || {
            while let Ok(e) = evs.recv() {
                if t2.send(Msg::Eng(e)).is_err() {
                    break;
                }
            }
        });
        std::thread::spawn(move || loop {
            match event::poll(Duration::from_millis(250)) {
                Ok(true) => {
                    if let Ok(e) = event::read() {
                        if tx.send(Msg::Key(e)).is_err() {
                            break;
                        }
                    }
                }
                Ok(false) => {}
                Err(_) => break,
            }
        });
        let hist_file = crate::config::state().join("history-rs.txt");
        let hist: Vec<String> = std::fs::read_to_string(&hist_file).unwrap_or_default().lines().rev().take(500).collect::<Vec<_>>().into_iter().rev().map(|l| l.replace("\\n", "\n")).collect();
        let mut ui = Ui {
            sh, ops, rx, commands: commands(), out: Vec::new(), live_rows: 0, cur_row: 0, model: String::new(), ctx: 0, busy: false,
            turn_start: Instant::now(), thinking: None, answer: String::new(), md: Md::default(), pending: BTreeMap::new(),
            writing: None, status: "starting…".into(), progress: None, plan: (String::new(), vec![]), plan_dirty: false,
            stats: (0.0, 0.0, 0, 0.0), queue: VecDeque::new(), ed: Editor { text: String::new(), cur: 0 }, hist, hist_i: None,
            pal_sel: 0, overlay: Overlay::None, flash: None, ctrl_c: None, tick: 0, verb: VERBS[0], quitting: false,
        };
        if let Some(f) = first {
            ui.queue.push_back(f);
        }
        terminal::enable_raw_mode()?;
        let mut so = stdout();
        let _ = execute!(so, crossterm::event::EnableBracketedPaste);
        let res = ui.main_loop();
        let _ = ui.clear_live();
        let _ = execute!(so, crossterm::event::DisableBracketedPaste, ResetColor, Print("\r\n"));
        terminal::disable_raw_mode()?;
        let _ = std::fs::write(hist_file, ui.hist.iter().rev().take(500).rev().map(|h| h.replace('\n', "\\n")).collect::<Vec<_>>().join("\n"));
        res
    }

    fn main_loop(&mut self) -> anyhow::Result<()> {
        let mut last_draw = Instant::now() - Duration::from_secs(1);
        let mut dirty = true;
        loop {
            match self.rx.recv_timeout(Duration::from_millis(100)) {
                Ok(Msg::Key(e)) => {
                    self.on_input(e);
                    dirty = true;
                }
                Ok(Msg::Eng(Ev::Bye)) => {
                    self.flush_answer();
                    self.draw()?;
                    return Ok(());
                }
                Ok(Msg::Eng(e)) => {
                    self.on_event(e);
                    dirty = true;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(_) => return Ok(()),
            }
            if self.quitting {
                let _ = self.ops.send(Op::Quit);
                self.quitting = false;
                self.status = "saving…".into();
            }
            // drain bursts (streaming) before drawing; redraw at most ~30 fps, spinner at 10 fps
            if (dirty && last_draw.elapsed() > Duration::from_millis(33)) || last_draw.elapsed() > Duration::from_millis(100) {
                self.tick += 1;
                self.draw()?;
                last_draw = Instant::now();
                dirty = false;
            }
        }
    }

    // ------------------------------------------------------------------ engine events
    fn push(&mut self, l: Line) {
        self.out.push(l);
    }
    fn blank(&mut self) {
        self.out.push(vec![]);
    }

    fn on_event(&mut self, e: Ev) {
        match e {
            Ev::Hello { model, cwd, session, resumed, ctx } => {
                self.model = model.clone();
                self.ctx = ctx;
                self.status.clear();
                self.push(vec![("✻ ".into(), St::fg(ACCENT)), ("ink".into(), St::default().bold()), (format!("  {model} · local · Rust"), St::fg(GRAY))]);
                self.push(plain(&format!("  {cwd}"), St::fg(GRAY)));
                if resumed > 0 {
                    self.push(plain(&format!("  resumed session {session} ({resumed} prompt{})", if resumed == 1 { "" } else { "s" }), St::fg(GRAY)));
                }
                self.push(plain("  /help for commands · ctrl+e effort · /ultracode · shift+tab mode · esc interrupts", St::fg(FAINT)));
                self.blank();
                self.pump_queue();
            }
            Ev::Status(s) => self.status = s,
            Ev::TurnStart(t) => {
                self.flush_answer();
                self.busy = true;
                self.turn_start = Instant::now();
                self.verb = VERBS[(self.tick + t.len()) % VERBS.len()];
                self.progress = None;
                let mut first = true;
                for l in t.lines() {
                    self.out.push(vec![((if first { "> " } else { "  " }).to_string(), St::fg(GRAY)), (l.to_string(), St::fg(GRAY))]);
                    first = false;
                }
                self.blank();
            }
            Ev::Progress(a, b) => self.progress = Some((a, b)),
            Ev::Thinking(t) => {
                self.progress = None;
                match &mut self.thinking {
                    Some((_, s)) => s.push_str(&t),
                    None => self.thinking = Some((Instant::now(), t)),
                }
            }
            Ev::ThinkingEnd { secs, .. } => {
                if self.thinking.take().is_some() {
                    self.push(plain(&format!("∴ Thought for {}", fmt_secs(secs)), St::fg(GRAY).italic()));
                    self.blank();
                }
            }
            Ev::Text(t) => {
                self.progress = None;
                self.writing = None;
                if self.thinking.take().is_some() {
                    self.blank();
                }
                if self.answer.is_empty() {
                    self.md = Md::default();
                }
                self.answer.push_str(&t);
                // commit finished lines straight to the scrollback; only the line being written stays live
                while let Some(i) = self.answer.find('\n') {
                    let line: String = self.answer.drain(..=i).collect();
                    let rendered = self.md.line(line.trim_end_matches('\n'));
                    self.push_answer_line(rendered);
                }
            }
            Ev::TextEnd => {
                self.flush_answer();
                self.blank();
            }
            Ev::ToolArgs { name, chars } => self.writing = Some((name, chars)),
            Ev::ToolStart { id, label } => {
                self.writing = None;
                if self.thinking.take().is_some() {
                    self.blank();
                }
                self.flush_answer();
                self.pending.insert(id, Pending { label, start: Instant::now(), diff: None });
            }
            Ev::Diff { path, diff, added, removed, created } => {
                if let Some(p) = self.pending.values_mut().last() {
                    p.diff = Some((path, diff, added, removed, created));
                }
            }
            Ev::ToolEnd { id, ok, summary, preview } => {
                let p = self.pending.remove(&id).unwrap_or(Pending { label: id.clone(), start: Instant::now(), diff: None });
                self.push(vec![("● ".into(), St::fg(if ok { GREEN } else { RED })), (p.label.clone(), St::default().bold())]);
                let summ = if summary.is_empty() { if ok { "done".into() } else { "failed".into() } } else { summary };
                self.push(vec![("  ⎿  ".into(), St::fg(GRAY)), (summ, St::fg(if ok { GRAY } else { RED }))]);
                for l in preview.iter().take(6) {
                    self.push(plain(&format!("     {l}"), St::fg(GRAY)));
                }
                if let Some((_, d, _, _, _)) = p.diff {
                    self.push_diff(&d, 24);
                }
                self.blank();
            }
            Ev::Plan { goal, steps } => {
                self.plan = (goal, steps);
                self.plan_dirty = true;
                if !self.busy {
                    self.commit_plan();
                }
            }
            Ev::Notice { level, text } => {
                self.flush_answer();
                let st = match level {
                    Level::Info => St::fg(GRAY),
                    Level::Warn => St::fg(YELLOW),
                    Level::Error => St::fg(RED),
                };
                for l in text.lines() {
                    self.push(plain(l, st));
                }
            }
            Ev::Output(t) => {
                self.flush_answer();
                let mut m = Md::default();
                for l in t.lines() {
                    let r = if l.starts_with('+') && !l.starts_with("+++") {
                        plain(l, St::fg(GREEN))
                    } else if l.starts_with('-') && !l.starts_with("---") {
                        plain(l, St::fg(RED))
                    } else {
                        m.line(l)
                    };
                    self.push(r);
                }
                self.blank();
            }
            Ev::Ask { id, title, detail, always, diff } => {
                self.flush_answer();
                self.overlay = Overlay::Ask { id, title, detail, always, diff, sel: 0, text: String::new() };
            }
            Ev::Stats { tps, pps, ctx_used, ctx, cache_hit } => {
                self.stats = (tps, pps, ctx_used, cache_hit);
                self.ctx = ctx;
            }
            Ev::TurnEnd { secs, steps, interrupted } => {
                self.flush_answer();
                self.thinking = None;
                self.pending.clear();
                self.writing = None;
                self.progress = None;
                self.status.clear();
                if self.plan_dirty {
                    self.commit_plan();
                }
                if steps > 0 && !interrupted {
                    let (tps, _, _, _) = self.stats;
                    self.push(plain(&format!("✻ {} in {} · {} step{} · {:.0} tok/s", self.verb_past(), fmt_secs(secs), steps, if steps == 1 { "" } else { "s" }, tps), St::fg(FAINT)));
                    self.blank();
                }
                self.busy = false;
                if matches!(self.overlay, Overlay::Ask { .. }) {
                    self.overlay = Overlay::None;
                }
                self.pump_queue();
            }
            Ev::Sessions(items) => {
                if items.is_empty() {
                    self.push(plain("no sessions yet", St::fg(GRAY)));
                } else {
                    self.overlay = Overlay::Sessions(items, 0);
                }
            }
            Ev::Bye => {}
        }
    }

    fn verb_past(&self) -> &'static str {
        match self.verb {
            "Thinking" => "Thought",
            "Crafting" => "Crafted",
            "Reasoning" => "Reasoned",
            "Building" => "Built",
            "Pondering" => "Pondered",
            "Computing" => "Computed",
            "Brewing" => "Brewed",
            _ => "Worked",
        }
    }

    fn push_answer_line(&mut self, l: Line) {
        if l.is_empty() && self.md.in_code {
            return;
        }
        self.out.push(l);
    }

    fn flush_answer(&mut self) {
        if !self.answer.is_empty() {
            let rest = std::mem::take(&mut self.answer);
            let l = self.md.line(&rest);
            self.out.push(l);
        }
    }

    fn push_diff(&mut self, d: &str, cap: usize) {
        let lines: Vec<&str> = d.lines().filter(|l| !l.starts_with("---") && !l.starts_with("+++")).collect();
        for l in lines.iter().take(cap) {
            let (st, bg) = if l.starts_with('+') {
                (St::fg(GREEN), Some(crossterm::style::Color::Rgb { r: 2, g: 40, b: 0 }))
            } else if l.starts_with('-') {
                (St::fg(RED), Some(crossterm::style::Color::Rgb { r: 61, g: 1, b: 0 }))
            } else if l.starts_with("@@") {
                (St::fg(FAINT), None)
            } else {
                (St::fg(GRAY), None)
            };
            let mut st = st;
            st.bg = bg;
            self.out.push(plain(&format!("     {l}"), st));
        }
        if lines.len() > cap {
            self.out.push(plain(&format!("     … {} more diff lines (/diff shows all)", lines.len() - cap), St::fg(FAINT)));
        }
    }

    fn commit_plan(&mut self) {
        self.plan_dirty = false;
        let (goal, steps) = self.plan.clone();
        if steps.is_empty() {
            return;
        }
        self.push(vec![("● ".into(), St::fg(ACCENT)), ("Plan".into(), St::default().bold()), (if goal.is_empty() { String::new() } else { format!("  {}", short(&goal, 100)) }, St::fg(GRAY))]);
        for l in plan_lines(&steps, 30) {
            let mut x = vec![("  ⎿  ".to_string(), St::default())];
            x.extend(l);
            self.push(x);
        }
        self.blank();
    }

    fn pump_queue(&mut self) {
        if self.busy || self.model.is_empty() {
            return;
        }
        if let Some(t) = self.queue.pop_front() {
            self.send_text(t);
        }
    }

    // ------------------------------------------------------------------ input
    fn on_input(&mut self, e: Event) {
        match e {
            Event::Paste(s) => {
                let s = s.replace("\r\n", "\n").replace('\r', "\n");
                match &mut self.overlay {
                    Overlay::Ask { text, sel, .. } if *sel == 2 => text.push_str(&s),
                    _ => self.ed.insert(&s),
                }
            }
            Event::Resize(..) => {
                let _ = self.clear_live();
            }
            Event::Key(k) if k.kind != KeyEventKind::Release => self.on_key(k),
            _ => {}
        }
    }

    fn interrupt(&mut self) {
        if self.busy {
            self.sh.stop.store(true, Ordering::Relaxed);
            self.flash("interrupting…");
        }
    }

    fn flash(&mut self, s: &str) {
        self.flash = Some((s.to_string(), Instant::now()));
    }

    fn set_effort(&mut self, e: &str) {
        let before = self.sh.effort();
        *self.sh.effort.lock().unwrap() = e.to_string();
        let note = if effort_wire(&before) != effort_wire(e) { " · costs one re-read of the context" } else { "" };
        if self.sh.ultra() {
            self.flash(&format!("effort {e} · ultracode is on and keeps max until /ultracode off"));
            return;
        }
        self.flash(&format!("effort {e}{}{note}", if self.busy { " · applies from the next model call" } else { "" }));
    }

    fn on_key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        let shift = k.modifiers.contains(KeyModifiers::SHIFT);
        // ----- overlays first
        match &mut self.overlay {
            Overlay::Effort(i) => {
                match k.code {
                    KeyCode::Left | KeyCode::Char('h') => *i = i.saturating_sub(1),
                    KeyCode::Right | KeyCode::Char('l') => *i = (*i + 1).min(EFFORTS.len() - 1),
                    KeyCode::Enter => {
                        let e = EFFORTS[*i];
                        self.overlay = Overlay::None;
                        self.set_effort(e);
                    }
                    KeyCode::Esc => self.overlay = Overlay::None,
                    KeyCode::Char(c) if c.is_ascii_digit() => {
                        let d = c as usize - '0' as usize;
                        if (1..=EFFORTS.len()).contains(&d) {
                            *i = d - 1;
                        }
                    }
                    _ => {}
                }
                return;
            }
            Overlay::Ask { id, sel, text, .. } => {
                let id = *id;
                let send = |sh: &Shared, choice: &str, text: String| {
                    if let Some(tx) = sh.answers.lock().unwrap().as_ref() {
                        let _ = tx.send(Answer { id, choice: choice.into(), text });
                    }
                };
                match k.code {
                    KeyCode::Up => *sel = sel.saturating_sub(1),
                    KeyCode::Down | KeyCode::Tab => *sel = (*sel + 1).min(2),
                    KeyCode::Char('y') if *sel != 2 => { send(&self.sh, "yes", String::new()); self.overlay = Overlay::None; }
                    KeyCode::Char('a') if *sel != 2 => { send(&self.sh, "always", String::new()); self.overlay = Overlay::None; }
                    KeyCode::Char('n') if *sel != 2 => *sel = 2,
                    KeyCode::Char(c) if *sel == 2 => text.push(c),
                    KeyCode::Char(c) if c.is_ascii_digit() => *sel = (c as usize - '1' as usize).min(2),
                    KeyCode::Backspace if *sel == 2 => { text.pop(); }
                    KeyCode::Enter => {
                        let choice = ["yes", "always", "no"][*sel];
                        let t = std::mem::take(text);
                        send(&self.sh, choice, t);
                        self.overlay = Overlay::None;
                    }
                    KeyCode::Esc => {
                        send(&self.sh, "no", String::new());
                        self.overlay = Overlay::None;
                    }
                    _ => {}
                }
                return;
            }
            Overlay::Sessions(items, sel) => {
                match k.code {
                    KeyCode::Up => *sel = sel.saturating_sub(1),
                    KeyCode::Down => *sel = (*sel + 1).min(items.len().saturating_sub(1)),
                    KeyCode::Enter => {
                        let id = items[*sel].0.clone();
                        self.overlay = Overlay::None;
                        self.send_cmd("resume", &id);
                    }
                    KeyCode::Esc => self.overlay = Overlay::None,
                    _ => {}
                }
                return;
            }
            Overlay::None => {}
        }
        // ----- global keys
        match k.code {
            KeyCode::Char('c') if ctrl => {
                if !self.ed.text.is_empty() {
                    self.ed.clear();
                } else if self.busy {
                    self.interrupt();
                } else if self.ctrl_c.map(|t| t.elapsed() < Duration::from_millis(1500)).unwrap_or(false) {
                    self.quitting = true;
                } else {
                    self.ctrl_c = Some(Instant::now());
                    self.flash("ctrl+c again to quit");
                }
                return;
            }
            KeyCode::Char('d') if ctrl && self.ed.text.is_empty() => {
                self.quitting = true;
                return;
            }
            KeyCode::Char('e') if ctrl => {
                let cur = EFFORTS.iter().position(|e| *e == self.sh.effort()).unwrap_or(4);
                self.overlay = Overlay::Effort(cur);
                return;
            }
            KeyCode::BackTab => {
                let m = self.sh.mode().next();
                *self.sh.mode.lock().unwrap() = m;
                self.flash(&format!("mode: {}", m.name()));
                return;
            }
            KeyCode::Tab if shift => {
                let m = self.sh.mode().next();
                *self.sh.mode.lock().unwrap() = m;
                return;
            }
            KeyCode::Esc => {
                if self.palette().len() > 0 && self.ed.text.starts_with('/') {
                    self.ed.clear();
                } else if self.busy {
                    self.interrupt();
                }
                return;
            }
            _ => {}
        }
        // ----- palette
        let pal = self.palette();
        if !pal.is_empty() {
            match k.code {
                KeyCode::Up => { self.pal_sel = (self.pal_sel + pal.len() - 1) % pal.len(); return; }
                KeyCode::Down => { self.pal_sel = (self.pal_sel + 1) % pal.len(); return; }
                KeyCode::Tab => { let n = pal[self.pal_sel.min(pal.len() - 1)].0.clone(); self.ed.set(&format!("/{n} ")); return; }
                KeyCode::Enter if !shift && !alt && !ctrl => {
                    let n = pal[self.pal_sel.min(pal.len() - 1)].0.clone();
                    self.ed.set(&format!("/{n}"));
                }
                _ => {}
            }
        }
        // ----- editor
        match k.code {
            KeyCode::Enter if shift || (ctrl && !self.busy) => self.ed.insert("\n"),
            KeyCode::Char('j') if ctrl => self.ed.insert("\n"),
            KeyCode::Enter if (ctrl || alt) && self.busy => {
                // steer the running turn: injected at the next tool boundary
                let t = std::mem::take(&mut self.ed.text);
                self.ed.cur = 0;
                if !t.trim().is_empty() {
                    self.sh.steer.lock().unwrap().push(t.trim().to_string());
                    self.push(vec![("↳ ".into(), St::fg(ACCENT)), (t.trim().to_string(), St::fg(GRAY)), ("  (guidance for the running turn)".into(), St::fg(FAINT))]);
                }
            }
            KeyCode::Enter => {
                let t = std::mem::take(&mut self.ed.text);
                self.ed.cur = 0;
                self.hist_i = None;
                self.pal_sel = 0;
                if !t.trim().is_empty() {
                    if self.hist.last() != Some(&t) {
                        self.hist.push(t.clone());
                    }
                    self.submit(t.trim().to_string());
                }
            }
            KeyCode::Backspace => self.ed.back(),
            KeyCode::Delete => self.ed.del(),
            KeyCode::Left => self.ed.left(),
            KeyCode::Right => self.ed.right(),
            KeyCode::Home => self.ed.cur = self.ed.text[..self.ed.cur].rfind('\n').map(|i| i + 1).unwrap_or(0),
            KeyCode::End => self.ed.cur = self.ed.text[self.ed.cur..].find('\n').map(|i| i + self.ed.cur).unwrap_or(self.ed.text.len()),
            KeyCode::Char('a') if ctrl => self.ed.cur = 0,
            KeyCode::Char('u') if ctrl => self.ed.clear(),
            KeyCode::Char('w') if ctrl => {
                let before = self.ed.text[..self.ed.cur].trim_end();
                let cut = before.rfind(' ').map(|i| i + 1).unwrap_or(0);
                self.ed.text.replace_range(cut..self.ed.cur, "");
                self.ed.cur = cut;
            }
            KeyCode::Up if !self.ed.text.contains('\n') => {
                if self.ed.text.is_empty() && !self.queue.is_empty() {
                    let q = self.queue.pop_back().unwrap();
                    self.ed.set(&q);
                } else if !self.hist.is_empty() {
                    let i = self.hist_i.map(|i| i.saturating_sub(1)).unwrap_or(self.hist.len() - 1);
                    self.hist_i = Some(i);
                    let h = self.hist[i].clone();
                    self.ed.set(&h);
                }
            }
            KeyCode::Down if !self.ed.text.contains('\n') => {
                if let Some(i) = self.hist_i {
                    if i + 1 < self.hist.len() {
                        self.hist_i = Some(i + 1);
                        let h = self.hist[i + 1].clone();
                        self.ed.set(&h);
                    } else {
                        self.hist_i = None;
                        self.ed.clear();
                    }
                }
            }
            KeyCode::Char(c) if !ctrl => {
                let mut b = [0u8; 4];
                self.ed.insert(c.encode_utf8(&mut b));
                self.pal_sel = 0;
            }
            _ => {}
        }
    }

    fn palette(&self) -> Vec<(String, String)> {
        let t = &self.ed.text;
        if !t.starts_with('/') || t.contains(' ') || t.contains('\n') {
            return vec![];
        }
        let p = &t[1..];
        let v: Vec<_> = self.commands.iter().filter(|(n, _)| n.starts_with(p)).cloned().collect();
        if v.len() == 1 && v[0].0 == p { vec![] } else { v.into_iter().take(8).collect() }
    }

    /// Typed text: instant commands act now (effort, ultracode, mode, stop, quit) - never queued behind a turn.
    fn submit(&mut self, t: String) {
        if let Some(rest) = t.strip_prefix('/') {
            let (name, arg) = rest.split_once(' ').map(|(a, b)| (a.to_string(), b.trim().to_string())).unwrap_or((rest.to_string(), String::new()));
            match name.as_str() {
                "effort" => {
                    if EFFORTS.contains(&arg.as_str()) {
                        self.set_effort(&arg);
                    } else {
                        let cur = EFFORTS.iter().position(|e| *e == self.sh.effort()).unwrap_or(4);
                        self.overlay = Overlay::Effort(cur);
                    }
                    return;
                }
                "ultracode" | "ultra" if arg != "review" => {
                    let on = match arg.as_str() { "on" => true, "off" => false, _ => !self.sh.ultra() };
                    self.sh.ultra.store(on, Ordering::Relaxed);
                    self.push(plain(if on { "✦ ultracode ON · max effort · plan critique · a review agent after every step · 4 reviewers + a verifier at the end (slower, all local)" } else { "ultracode off" }, St::fg(if on { PURPLE } else { GRAY })));
                    return;
                }
                "stop" => return self.interrupt(),
                "quit" | "exit" => {
                    self.quitting = true;
                    return;
                }
                "plan" if arg.is_empty() || arg == "off" => {
                    let m = if arg == "off" { Mode::Auto } else { Mode::Plan };
                    *self.sh.mode.lock().unwrap() = m;
                    self.flash(&format!("mode: {}", m.name()));
                    return;
                }
                _ => {}
            }
            if self.busy {
                self.queue.push_back(t);
            } else {
                self.push(plain(&format!("> {t}"), St::fg(GRAY)));
                self.send_cmd(&name, &arg);
            }
            return;
        }
        if self.busy || self.model.is_empty() {
            self.queue.push_back(t);
        } else {
            self.send_text(t);
        }
    }

    fn send_text(&mut self, t: String) {
        if let Some(rest) = t.strip_prefix('/') {
            let (name, arg) = rest.split_once(' ').map(|(a, b)| (a.to_string(), b.trim().to_string())).unwrap_or((rest.to_string(), String::new()));
            self.push(plain(&format!("> {t}"), St::fg(GRAY)));
            return self.send_cmd(&name, &arg);
        }
        self.busy = true;
        self.turn_start = Instant::now();
        let _ = self.ops.send(Op::Prompt(t));
    }

    fn send_cmd(&mut self, name: &str, arg: &str) {
        self.busy = true;
        self.turn_start = Instant::now();
        let _ = self.ops.send(Op::Command(name.into(), arg.into()));
    }

    // ------------------------------------------------------------------ drawing
    fn clear_live(&mut self) -> std::io::Result<()> {
        let mut so = stdout();
        if self.cur_row > 0 {
            queue!(so, MoveUp(self.cur_row))?;
        }
        queue!(so, MoveToColumn(0), Clear(ClearType::FromCursorDown))?;
        so.flush()?;
        self.live_rows = 0;
        self.cur_row = 0;
        Ok(())
    }

    fn live(&self, w: usize) -> (Vec<Line>, Option<(usize, usize)>) {
        let mut v: Vec<Line> = Vec::new();
        if let Some((t0, text)) = &self.thinking {
            v.push(vec![("∴ ".into(), St::fg(GRAY)), (format!("Thinking… {}", fmt_secs(t0.elapsed().as_secs_f64())), St::fg(GRAY).italic())]);
            let tail: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
            for l in tail.iter().rev().take(3).rev() {
                v.extend(wrap(&plain(&format!("  {}", short(l, w.saturating_sub(4).max(20) * 2)), St::fg(FAINT).italic()), w, 2).into_iter().take(2));
            }
        }
        if !self.answer.is_empty() {
            let mut m = Md { in_code: self.md.in_code };
            v.extend(wrap(&m.line(&self.answer), w, 0));
        }
        for p in self.pending.values() {
            let blink = if (self.tick / 5) % 2 == 0 { "●" } else { " " };
            v.push(vec![(format!("{blink} "), St::fg(ACCENT)), (p.label.clone(), St::default().bold()), (format!("  {}", fmt_secs(p.start.elapsed().as_secs_f64())), St::fg(FAINT))]);
        }
        if self.busy || !self.status.is_empty() {
            let el = self.turn_start.elapsed().as_secs_f64();
            let mut what = if let Some((a, b)) = self.progress {
                format!("reading {}/{} tok", a, b)
            } else if let Some((n, c)) = &self.writing {
                format!("writing {n} call… {c} chars")
            } else if !self.status.is_empty() {
                self.status.clone()
            } else {
                String::new()
            };
            if !what.is_empty() {
                what = format!(" · {what}");
            }
            if self.busy {
                v.push(vec![(format!("{} ", SPIN[self.tick % 10]), St::fg(ACCENT)), (format!("{}…", self.verb), St::fg(ACCENT)),
                            (format!(" ({}{} · esc to interrupt)", fmt_secs(el), what), St::fg(GRAY))]);
            } else {
                v.push(plain(&format!("{} {}", SPIN[self.tick % 10], self.status), St::fg(GRAY)));
            }
        }
        if self.busy && !self.plan.1.is_empty() {
            for l in plan_lines(&self.plan.1, 10) {
                let mut x = vec![("   ".to_string(), St::default())];
                x.extend(l);
                v.push(x);
            }
        }
        // bottom: overlay or queue + input + palette + status line
        let mut cursor = None;
        match &self.overlay {
            Overlay::Effort(i) => {
                v.push(vec![]);
                v.push(plain("─".repeat(w).as_str(), St::fg(ACCENT)));
                let mut l: Line = vec![(" Effort  ".into(), St::default().bold()), ("◀ ".into(), St::fg(GRAY))];
                for (k, e) in EFFORTS.iter().enumerate() {
                    if k == *i {
                        l.push((format!("[ {e} ]"), St::fg(ACCENT).bold()));
                    } else {
                        l.push((format!(" {e} "), St::fg(GRAY)));
                    }
                    l.push((" ".into(), St::default()));
                }
                l.push(("▶".into(), St::fg(GRAY)));
                v.push(l);
                let wire = effort_wire(EFFORTS[*i]);
                v.push(plain(&format!(" model reasoning: {wire} · ←/→ change · enter apply (now, even mid-turn) · esc cancel"), St::fg(FAINT)));
                v.push(plain(" none/minimal = no thinking · medium = high on Qwen4 · max = deepest · a change re-reads the context once", St::fg(FAINT)));
                v.push(plain("─".repeat(w).as_str(), St::fg(ACCENT)));
            }
            Overlay::Ask { title, detail, always, diff, sel, text, .. } => {
                v.push(vec![]);
                v.push(plain("─".repeat(w).as_str(), St::fg(YELLOW)));
                v.push(plain(&format!(" {title}"), St::fg(YELLOW).bold()));
                let dl: Vec<&str> = detail.lines().collect();
                for l in dl.iter().take(10) {
                    v.extend(wrap(&plain(&format!("   {l}"), St::default()), w, 3));
                }
                if dl.len() > 10 {
                    v.push(plain(&format!("   … {} more lines", dl.len() - 10), St::fg(GRAY)));
                }
                let dd: Vec<&str> = diff.lines().filter(|l| !l.starts_with("---") && !l.starts_with("+++")).collect();
                for l in dd.iter().take(14) {
                    let st = if l.starts_with('+') { St::fg(GREEN) } else if l.starts_with('-') { St::fg(RED) } else { St::fg(GRAY) };
                    v.push(plain(&format!("   {}", short(l, w.saturating_sub(4))), st));
                }
                if dd.len() > 14 {
                    v.push(plain(&format!("   … {} more diff lines", dd.len() - 14), St::fg(GRAY)));
                }
                let opts = ["Yes".to_string(), if always.is_empty() { "Yes, and don't ask again".into() } else { format!("Yes, {always}") }, "No, and tell ink what to do differently".to_string()];
                for (k, o) in opts.iter().enumerate() {
                    let on = k == *sel;
                    let mut l = vec![(format!(" {} {}. {o}", if on { "❯" } else { " " }, k + 1), if on { St::fg(ACCENT).bold() } else { St::default() })];
                    if k == 2 && on {
                        l.push((format!(": {text}"), St::default()));
                    }
                    v.push(l);
                }
                v.push(plain(" ↑/↓ choose · enter confirm · y / a / n · esc = no", St::fg(FAINT)));
                v.push(plain("─".repeat(w).as_str(), St::fg(YELLOW)));
            }
            Overlay::Sessions(items, sel) => {
                v.push(vec![]);
                v.push(plain(" Resume a session  (↑/↓ · enter · esc)", St::default().bold()));
                for (k, (id, cwd, first)) in items.iter().enumerate().take(15) {
                    let on = k == *sel;
                    v.push(vec![(format!(" {} {id}  ", if on { "❯" } else { " " }), if on { St::fg(ACCENT).bold() } else { St::fg(GRAY) }),
                                (short(first, 60), St::default()), (format!("  {}", short(cwd, 40)), St::fg(FAINT))]);
                }
            }
            Overlay::None => {
                if !self.queue.is_empty() {
                    v.push(vec![]);
                    for q in &self.queue {
                        v.push(vec![("  ⏵ ".into(), St::fg(GRAY)), (short(q, w.saturating_sub(10)), St::fg(GRAY)), ("  (queued)".into(), St::fg(FAINT))]);
                    }
                    v.push(plain("  ↑ edits the last queued message · ctrl+enter sends text as guidance to the running turn", St::fg(FAINT)));
                }
                v.push(vec![]);
                v.push(plain("─".repeat(w).as_str(), St::fg(FAINT)));
                let lines: Vec<&str> = self.ed.text.split('\n').collect();
                let before = &self.ed.text[..self.ed.cur];
                let crow = before.matches('\n').count();
                let ccol = before.rsplit('\n').next().unwrap_or("").width();
                let base = v.len();
                for (k, l) in lines.iter().enumerate() {
                    let pre = if k == 0 { "> " } else { "  " };
                    v.push(vec![(pre.into(), St::fg(if self.busy { GRAY } else { md::ACCENT })), (l.to_string(), St::default())]);
                }
                if self.ed.text.is_empty() {
                    let hint = if self.busy { "type to queue · ctrl+enter to steer the running turn" } else { "describe what you want · /help" };
                    v.last_mut().unwrap().push((hint.into(), St::fg(FAINT)));
                }
                cursor = Some((base + crow, 2 + ccol));
                v.push(plain("─".repeat(w).as_str(), St::fg(FAINT)));
                let pal = self.palette();
                if !pal.is_empty() {
                    for (k, (n, d)) in pal.iter().enumerate() {
                        let on = k == self.pal_sel.min(pal.len() - 1);
                        v.push(vec![(format!("  /{n:<14}"), if on { St::fg(ACCENT).bold() } else { St::fg(GRAY) }), (short(d, w.saturating_sub(20)), St::fg(if on { md::GRAY } else { FAINT }))]);
                    }
                } else {
                    v.push(self.status_line(w));
                }
            }
        }
        (v, cursor)
    }

    fn status_line(&self, w: usize) -> Line {
        let mode = self.sh.mode();
        let (mc, mt) = match mode {
            Mode::Auto => (GREEN, "⏵⏵ auto"),
            Mode::Safe => (BLUE, "⏸ safe (asks before changes)"),
            Mode::Plan => (YELLOW, "⏸ plan mode"),
        };
        let mut l: Line = vec![(format!("  {mt}"), St::fg(mc)), (" · shift+tab".into(), St::fg(FAINT))];
        let e = self.sh.effort();
        l.push(("  effort ".into(), St::fg(GRAY)));
        l.push((if self.sh.ultra() { "max".to_string() } else { e }, St::fg(ACCENT)));
        if self.sh.ultra() {
            l.push(("  ✦ ultracode".into(), St::fg(PURPLE).bold()));
        }
        let (tps, pps, used, hit) = self.stats;
        if used > 0 {
            l.push((format!("  ctx {}k/{}k", used / 1000, self.ctx / 1000), St::fg(GRAY)));
            l.push((format!(" · write {:.0} tok/s · read {:.0} tok/s · cache {:.0}%", tps, pps, hit * 100.0), St::fg(FAINT)));
        }
        if let Some((f, t)) = &self.flash {
            if t.elapsed() < Duration::from_secs(4) {
                return vec![(format!("  {f}"), St::fg(ACCENT))];
            }
        }
        if md::width(&l) > w {
            l.truncate(5);
        }
        l
    }

    fn draw(&mut self) -> std::io::Result<()> {
        let (cols, rows) = terminal::size().unwrap_or((100, 30));
        let w = (cols as usize).saturating_sub(1).max(20);
        let mut so = stdout();
        queue!(so, crossterm::terminal::BeginSynchronizedUpdate)?;
        if self.cur_row > 0 {
            queue!(so, MoveUp(self.cur_row))?;
        }
        queue!(so, MoveToColumn(0), Clear(ClearType::FromCursorDown))?;
        // scrollback first: these lines are never redrawn again
        for l in std::mem::take(&mut self.out) {
            for wl in wrap(&l, w, 2) {
                put(&mut so, &wl)?;
                queue!(so, Print("\r\n"))?;
            }
        }
        let (live, cursor) = self.live(w);
        let mut rows_v: Vec<Line> = Vec::new();
        let mut cur_abs = None;
        for (k, l) in live.iter().enumerate() {
            if cursor.map(|c| c.0 == k).unwrap_or(false) {
                cur_abs = Some((rows_v.len(), cursor.unwrap().1));
            }
            rows_v.extend(wrap(l, w, 2));
        }
        // never taller than the screen: drop from the top of the live area
        let maxr = (rows as usize).saturating_sub(1).max(3);
        if rows_v.len() > maxr {
            let cut = rows_v.len() - maxr;
            rows_v.drain(..cut);
            cur_abs = cur_abs.map(|(r, c)| (r.saturating_sub(cut), c));
        }
        let n = rows_v.len();
        for (k, l) in rows_v.iter().enumerate() {
            put(&mut so, l)?;
            if k + 1 < n {
                queue!(so, Print("\r\n"))?;
            }
        }
        // park the cursor in the input box
        let last = n.saturating_sub(1);
        let (cr, cc) = cur_abs.unwrap_or((last, 0));
        let up = last.saturating_sub(cr) as u16;
        if up > 0 {
            queue!(so, MoveUp(up))?;
        }
        queue!(so, MoveToColumn(cc.min(w) as u16))?;
        self.cur_row = cr as u16;
        self.live_rows = n as u16;
        queue!(so, crossterm::terminal::EndSynchronizedUpdate)?;
        so.flush()
    }
}

fn put(so: &mut impl Write, l: &Line) -> std::io::Result<()> {
    for (s, st) in l {
        if let Some(c) = st.fg {
            queue!(so, SetForegroundColor(c))?;
        }
        if let Some(c) = st.bg {
            queue!(so, SetBackgroundColor(c))?;
        }
        if st.bold {
            queue!(so, SetAttribute(Attribute::Bold))?;
        }
        if st.dim {
            queue!(so, SetAttribute(Attribute::Dim))?;
        }
        if st.italic {
            queue!(so, SetAttribute(Attribute::Italic))?;
        }
        if st.strike {
            queue!(so, SetAttribute(Attribute::CrossedOut))?;
        }
        queue!(so, Print(s))?;
        if *st != St::default() {
            queue!(so, SetAttribute(Attribute::Reset), ResetColor)?;
        }
    }
    Ok(())
}

fn plan_lines(steps: &[Step], max: usize) -> Vec<Line> {
    let doing = steps.iter().position(|s| s.status == "doing").unwrap_or(0);
    let start = if steps.len() > max { doing.saturating_sub(3).min(steps.len() - max) } else { 0 };
    let mut v = Vec::new();
    if start > 0 {
        v.push(plain(&format!("… {start} earlier"), St::fg(FAINT)));
    }
    for s in steps.iter().skip(start).take(max) {
        v.push(match s.status.as_str() {
            "done" => plain(&format!("✔ {}", s.step), St::fg(FAINT).strike()),
            "doing" => plain(&format!("▶ {}", s.step), St::fg(ACCENT).bold()),
            "dropped" => plain(&format!("✘ {}", s.step), St::fg(FAINT).strike()),
            _ => plain(&format!("☐ {}", s.step), St::default()),
        });
        if s.status == "doing" {
            for sub in s.subs.iter().take(6) {
                v.push(plain(&format!("  · {sub}"), St::fg(FAINT)));
            }
        }
    }
    if start + max < steps.len() {
        v.push(plain(&format!("… {} more", steps.len() - start - max), St::fg(FAINT)));
    }
    v
}

pub fn fmt_secs(s: f64) -> String {
    if s < 60.0 {
        format!("{s:.0}s")
    } else {
        format!("{}m {:02}s", (s / 60.0) as u64, (s % 60.0) as u64)
    }
}
