//! ink (Rust): a local coding agent for the inkcpp / llama-server Qwen4 model. One binary: the engine runs on a
//! thread, the terminal UI on the main thread (or -p for one headless prompt).
mod agent;
mod checks;
mod codemode;
mod config;
mod dream;
mod events;
mod llm;
mod lsp;
mod hooks;
mod jobs;
mod md;
mod playtest;
mod recall;
mod repomap;
mod telegram;
mod tools;
mod ui;
mod web;

use events::{Ev, Level, Mode, Op, Shared};
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};

fn usage() -> ! {
    println!("ink - local coding agent (Rust)\n\nusage: ink [options] [prompt]\n  -c, --continue      resume the newest session of this folder\n  --resume ID         resume a session by id\n  -p PROMPT           run one prompt headless (auto mode) and exit\n  --cwd DIR           project folder (default: current)\n  --effort LEVEL      none minimal low medium high max\n  --ultracode         start with ultracode on\n  --mode auto|safe|plan\n  --port N            model server port (default 18670 / qwen_port)\n");
    std::process::exit(0)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|a| a == "web").unwrap_or(false) {
        // ink web <query> | ink web --url <url>: what the web tool returns
        let (q, u) = if args.get(1).map(|a| a == "--url").unwrap_or(false) { (String::new(), args.get(2).cloned().unwrap_or_default()) } else { (args[1..].join(" "), String::new()) };
        match web::tool(&q, &u) { Ok((t, s)) => println!("{}
--- {s}", t.chars().take(3000).collect::<String>()), Err(e) => println!("error: {e}") }
        return;
    }
    if args.first().map(|a| a == "lsp").unwrap_or(false) {
        // ink lsp <file> [root]: the semantic diagnostics ink adds after an edit
        let t0 = std::time::Instant::now();
        let p = tools::normalize_path(&std::fs::canonicalize(args.get(1).map(String::as_str).unwrap_or(".")).unwrap_or_default());
        let root = args.get(2).map(|r| tools::normalize_path(&std::fs::canonicalize(r).unwrap_or_default()));
        for l in lsp::diagnose(&p, root.as_deref(), None) {
            println!("{l}");
        }
        eprintln!("--- {} ms", t0.elapsed().as_millis());
        return;
    }
    if args.first().map(|a| a == "telegram").unwrap_or(false) {
        telegram::main();
        return;
    }
    if args.first().map(|a| a == "notify").unwrap_or(false) {
        println!("{}", telegram::notify(args[1..].join(" ").trim(), "Ink"));
        return;
    }
    if args.first().map(|a| a == "dream").unwrap_or(false) {
        // detached memory review of one session (started after /quit)
        if let Some(f) = args.get(1) {
            dream::run_detached(std::path::Path::new(f), config::profile().port);
        }
        return;
    }
    if args.first().map(|a| a == "recall").unwrap_or(false) {
        println!("{}", recall::search(&args[1..].join(" "), 5, ""));
        return;
    }
    if args.first().map(|a| a == "map").unwrap_or(false) {
        // ink map [dir] [query]: the code map the model sees
        let root = std::path::PathBuf::from(args.get(1).cloned().unwrap_or(".".into()));
        let (t, s) = repomap::repo_map(&tools::normalize_path(&std::fs::canonicalize(&root).unwrap_or(root)), "", args.get(2).map(String::as_str).unwrap_or(""), 7000);
        println!("{t}
--- {s}");
        return;
    }
    let (mut cont, mut resume, mut headless, mut ultra) = (false, None::<String>, None::<String>, false);
    let mut cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
    let mut effort = None::<String>;
    let mut mode = Mode::Auto;
    let mut rest = Vec::new();
    while !args.is_empty() {
        let a = args.remove(0);
        let mut val = || if args.is_empty() { usage() } else { args.remove(0) };
        match a.as_str() {
            "-h" | "--help" => usage(),
            "-c" | "--continue" => cont = true,
            "--resume" => resume = Some(val()),
            "-p" | "--print" => headless = Some(val()),
            "--cwd" => cwd = val().into(),
            "--effort" => effort = Some(val()),
            "--ultracode" | "--ultra" => ultra = true,
            "--port" => std::env::set_var("INK_PORT", val()),
            "--no-start" => std::env::set_var("INK_NO_START", "1"),
            "--mode" => mode = match val().as_str() { "safe" => Mode::Safe, "plan" => Mode::Plan, _ => Mode::Auto },
            _ => rest.push(a),
        }
    }
    let cwd = tools::normalize_path(&std::fs::canonicalize(&cwd).map(|p| {
        let s = p.to_string_lossy().to_string();
        std::path::PathBuf::from(s.strip_prefix(r"\\?\").unwrap_or(&s))
    }).unwrap_or(cwd));
    let prof = config::profile();
    let sh = Arc::new(Shared::new(effort.as_deref().filter(|e| config::EFFORTS.contains(e)).unwrap_or(&prof.effort), mode));
    sh.ultra.store(ultra, Ordering::Relaxed);
    let (etx, erx) = mpsc::channel::<Ev>();
    let (otx, orx) = mpsc::channel::<Op>();
    let mut ag = agent::Agent::new(sh.clone(), etx, cwd);
    if let Some(r) = &resume {
        if !ag.resume(Some(r)) {
            eprintln!("no session {r}");
            std::process::exit(1);
        }
    } else if cont {
        ag.resume(None);
    }
    if let Some(e) = &effort {
        *sh.effort.lock().unwrap() = e.clone();
    }

    if let Some(p) = headless {
        dream::OFF.store(true, std::sync::atomic::Ordering::Relaxed);
        // -p: one prompt, plain output, auto-answers "no" to anything needing approval outside auto mode
        let h = std::thread::spawn(move || ag.run(orx));
        let _ = otx.send(Op::Prompt(p));
        let mut started = false;
        for e in erx.iter() {
            match e {
                Ev::Text(t) => print!("{t}"),
                Ev::TextEnd => println!(),
                Ev::ToolStart { label, .. } => eprintln!("● {label}"),
                Ev::ToolEnd { summary, ok, .. } => eprintln!("  ⎿ {}{summary}", if ok { "" } else { "FAILED " }),
                Ev::Notice { level, text } => eprintln!("{}{text}", if level == Level::Error { "error: " } else { "" }),
                Ev::Ask { id, title, .. } => {
                    eprintln!("(needs approval, refused in -p mode: {title})");
                    if let Some(tx) = sh.answers.lock().unwrap().as_ref() {
                        let _ = tx.send(events::Answer { id, choice: "no".into(), text: "ink runs headless (-p): not approved".into() });
                    }
                }
                Ev::TurnStart(_) => started = true,
                Ev::TurnEnd { secs, steps, .. } if started => {
                    eprintln!("[done in {secs:.0}s, {steps} steps]");
                    let _ = otx.send(Op::Quit);
                }
                Ev::Bye => break,
                _ => {}
            }
        }
        let _ = h.join();
        return;
    }

    let first = (!rest.is_empty()).then(|| rest.join(" "));
    let h = std::thread::spawn(move || ag.run(orx));
    if let Err(e) = ui::Ui::run(sh, otx, erx, first) {
        eprintln!("ui error: {e}");
    }
    let _ = h.join();
}
