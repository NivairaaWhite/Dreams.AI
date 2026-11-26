//! The `dreams` command line.
//!
//! ```text
//! dreams -w my_workspace chat init                    create the folders and a config.json to edit
//! dreams -w my_workspace chat train --minutes 10      read data/, train, evaluate, promote only if better
//! dreams -w my_workspace chat talk                    talk to the live model
//! dreams -w my_workspace chat serve                   HTTP server (OpenAI-compatible); token in run/server.json
//! dreams -w my_workspace agent run "what is 17*23?"   run the permissioned agent
//! ```

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use dreams_agent::memory::Memory;
use dreams_agent::{default_tools, Agent, AgentConfig, LocalBrain, LocalLm, Perm, Policy, RouterBrain, ToolContext};
use dreams_chat::engine::{ChatSession, Engine, ReplyOpts};
use dreams_chat::train::{train, TrainOpts};
use dreams_chat::{serve, Config, Layout};
use dreams_core::model::{count_params, Model};
use dreams_core::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "dreams", version, about = "Train a small language model on your own data, talk to it, and give it tools - on your own machine")]
struct Cli {
    /// the workspace folder (config.json, data/, models/, ...)
    #[arg(short, long, global = true, env = "DREAMS_WORKSPACE", default_value = "dreams_workspace")]
    workspace: PathBuf,
    /// override a configuration value for this run, e.g. --set generation.temperature=0.5 (repeatable)
    #[arg(long = "set", global = true, value_name = "KEY=VALUE")]
    set: Vec<String>,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// train, talk to and serve a chat model
    #[command(subcommand)]
    Chat(ChatCmd),
    /// run the tool-using agent
    #[command(subcommand)]
    Agent(AgentCmd),
    /// work with the tokenizer
    #[command(subcommand)]
    Tokenizer(TokCmd),
    /// inspect a checkpoint
    Model {
        path: PathBuf,
    },
}

#[derive(Subcommand)]
enum ChatCmd {
    /// create the workspace folders and a starter config.json
    Init,
    /// train on data/ (continues from the live model; promotes the result only if it is at least as good)
    Train {
        /// wall-clock budget (default: train.budget_minutes, 30)
        #[arg(long)]
        minutes: Option<f64>,
        /// stop after this many optimizer steps
        #[arg(long)]
        steps: Option<usize>,
        /// ignore the live model and tokenizer and start over
        #[arg(long)]
        fresh: bool,
    },
    /// an interactive conversation with the live model
    Talk,
    /// one question, one answer
    Ask {
        text: String,
        #[arg(long)]
        temperature: Option<f64>,
        #[arg(long)]
        max_tokens: Option<usize>,
    },
    /// start the HTTP server
    Serve {
        #[arg(long)]
        port: Option<u16>,
        /// listen on all interfaces (an access token is always required then)
        #[arg(long)]
        lan: bool,
    },
    /// what is trained, how well
    Status,
    /// print the configuration values that are set
    Config,
}

#[derive(Args)]
struct AgentOpts {
    /// which brain decides: "router" (patterns, works with no model) or "local" (your trained model under grammar-constrained decoding)
    #[arg(long, default_value = "router")]
    brain: String,
    /// extra permissions to grant: write, exec, net (default: read, memory, compute)
    #[arg(long, value_delimiter = ',')]
    allow: Vec<String>,
    /// ask before each call that needs a permission that is not granted
    #[arg(long)]
    approve: bool,
    /// the agent's folder (file tools cannot leave it); default <workspace>/agent/files
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long, default_value_t = 8)]
    max_steps: usize,
    #[arg(long, default_value_t = 120.0)]
    max_seconds: f64,
    /// print every step as it happens
    #[arg(short, long)]
    verbose: bool,
}

#[derive(Subcommand)]
enum AgentCmd {
    /// run one task and print the answer
    Run {
        task: String,
        #[command(flatten)]
        opts: AgentOpts,
        /// print the whole run record as JSON
        #[arg(long)]
        json: bool,
    },
    /// an interactive loop: each line is a task
    Chat {
        #[command(flatten)]
        opts: AgentOpts,
    },
    /// list the tools and what each needs
    Tools,
}

#[derive(Subcommand)]
enum TokCmd {
    Encode { text: String },
    Decode { ids: Vec<u32> },
}

fn load_config(cli: &Cli) -> Result<Config> {
    let mut cfg = Config::load(&cli.workspace)?;
    for kv in &cli.set {
        let (k, v) = kv.split_once('=').ok_or_else(|| anyhow!("--set expects KEY=VALUE, got {kv:?}"))?;
        cfg.set(k.trim(), v.trim());
    }
    Ok(cfg)
}

fn stop_flag() -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    let _ = ctrlc::set_handler(move || {
        if s.swap(true, Ordering::SeqCst) {
            std::process::exit(130); // a second Ctrl-C means it
        }
        eprintln!("\nstopping after the current step (Ctrl-C again to quit immediately)...");
    });
    stop
}

fn print_event(v: &Value) {
    match v["event"].as_str().unwrap_or("") {
        "step" => println!("step {:>6}  loss {:.4}  ema {:.4}  lr {:.2e}  |g| {:.2}  {:.0}s", v["step"], v["loss"].as_f64().unwrap_or(f64::NAN), v["ema"].as_f64().unwrap_or(f64::NAN), v["lr"].as_f64().unwrap_or(0.0), v["grad_norm"].as_f64().unwrap_or(0.0), v["seconds"].as_f64().unwrap_or(0.0)),
        "eval" => println!("   eval  step {}  validation loss {:.4}", v["step"], v["val_loss"].as_f64().unwrap_or(f64::NAN)),
        "skipped" => eprintln!("skipped {}: {}", v["file"], v["why"]),
        "end" => {}
        _ => println!("{v}"),
    }
}

fn init(cfg: &Config) -> Result<()> {
    let layout = Layout::new(cfg);
    layout.ensure()?;
    let path = cfg.workspace.join("config.json");
    if !path.exists() {
        let starter = json!({"generation": {"temperature": 0.8, "top_k": 50, "top_p": 0.95}, "train": {"budget_minutes": 30}, "assistant": {"system_prompt": ""}});
        dreams_core::fsx::write_json(&path, &starter, true)?;
    }
    println!("workspace ready: {}\n  put training data in {}\n  then: dreams -w {} chat train", cfg.workspace.display(), layout.data.display(), cfg.workspace.display());
    Ok(())
}

fn engine(cfg: Config) -> Result<Arc<Engine>> {
    let e = Arc::new(Engine::new(cfg));
    e.reload_if_changed().context("loading the live model")?;
    if e.loaded().is_none() {
        bail!("no trained model yet: put data in {} and run `dreams chat train`", e.layout.data.display());
    }
    Ok(e)
}

fn talk(e: &Engine) -> Result<()> {
    let st = e.status();
    println!("model: {} params, step {}, validation loss {}   (/reset starts over, /quit leaves)", st["params"], st["step"], st["val_loss"]);
    let mut session = ChatSession::new("cli", e);
    let stdin = std::io::stdin();
    loop {
        print!("you> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        match line.trim() {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                session.reset();
                println!("(conversation cleared)");
                continue;
            }
            _ => {}
        }
        print!("bot> ");
        std::io::stdout().flush()?;
        let r = session.say(e, line.trim(), &ReplyOpts::default(), &mut |piece| {
            print!("{piece}");
            let _ = std::io::stdout().flush();
            true
        });
        println!();
        if let Err(err) = r {
            eprintln!("error: {err:#}");
        }
    }
    Ok(())
}

fn build_agent(cfg: &Config, o: &AgentOpts) -> Result<(Agent, Arc<ToolContext>)> {
    let mut grants = Vec::new();
    for a in &o.allow {
        grants.push(Perm::parse(a.trim()).ok_or_else(|| anyhow!("unknown permission {a:?} (known: read, memory, compute, write, exec, net)"))?);
    }
    let mut policy = Policy::with_grants(&grants);
    if o.approve {
        policy.approve = Some(Arc::new(|tool, args, perm| {
            eprint!("\nallow {tool} (needs '{perm}') with {args}? [y/N] ");
            let _ = std::io::stderr().flush();
            let mut s = String::new();
            std::io::stdin().lock().read_line(&mut s).map(|_| s.trim().eq_ignore_ascii_case("y")).unwrap_or(false)
        }));
    }
    let home = cfg.workspace.join("agent");
    let root = o.root.clone().unwrap_or_else(|| home.join("files"));
    let layout = Layout::new(cfg);
    let mem = Arc::new(Memory::new(&home.join("memory")));
    let mut ctx = ToolContext::new(&root, mem, policy.clone(), &[layout.models.clone(), layout.data.clone()]).map_err(|e| anyhow!(e))?;
    ctx.ask_user = Some(Arc::new(|q| {
        eprint!("\nagent asks: {q}\n> ");
        let _ = std::io::stderr().flush();
        let mut s = String::new();
        let _ = std::io::stdin().lock().read_line(&mut s);
        s.trim().to_string()
    }));
    let ctx = Arc::new(ctx);
    let tools = default_tools(&ctx);
    let brain: Box<dyn dreams_agent::Brain> = match o.brain.as_str() {
        "router" => Box::new(RouterBrain::new()),
        "local" => Box::new(LocalBrain::new(engine(cfg.clone())? as Arc<dyn LocalLm>)),
        other => bail!("unknown brain {other:?} (use router or local)"),
    };
    let verbose = o.verbose;
    let on_event: Option<dreams_agent::agent::EventFn> = if verbose {
        Some(Arc::new(|ev: &Value| match ev["type"].as_str() {
            Some("step") => eprintln!("  [{}] {} {} -> {}", ev["step"], ev["kind"].as_str().unwrap_or(""), ev["name"].as_str().unwrap_or(""), ev["observation"].as_str().unwrap_or("")),
            _ => {}
        }))
    } else {
        None
    };
    let cfg_a = AgentConfig { max_steps: o.max_steps, max_seconds: o.max_seconds, ..AgentConfig::default() };
    Ok((Agent::new(brain, tools, policy, Some(ctx.clone()), cfg_a, on_event, Some(home.join("runs"))), ctx))
}

fn report(r: &dreams_agent::RunResult, as_json: bool) {
    if as_json {
        println!("{}", serde_json::to_string_pretty(&r.to_json()).unwrap_or_default());
        return;
    }
    match &r.final_text {
        Some(t) => println!("{t}"),
        None => println!("(no answer: {}{})", r.status, r.steps.last().map(|s| format!(" - {}", s.observation)).unwrap_or_default()),
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let cfg = load_config(&cli)?;
    match &cli.command {
        Cmd::Chat(ChatCmd::Init) => init(&cfg)?,
        Cmd::Chat(ChatCmd::Train { minutes, steps, fresh }) => {
            let stop = stop_flag();
            let s = train(&cfg, &TrainOpts { minutes: *minutes, max_steps: *steps, fresh: *fresh }, &stop, &mut |v| print_event(v))?;
            println!(
                "\ndone: {} steps in {:.0}s, {:.2}M parameters, validation loss {}{}\n{}",
                s.steps,
                s.seconds,
                s.params as f64 / 1e6,
                s.val_loss.map_or("n/a".to_string(), |v| format!("{v:.4}")),
                s.live_val_loss.map_or(String::new(), |v| format!(" (the previous live model: {v:.4})")),
                if s.promoted { "promoted: this is now the live model." } else { "NOT promoted: the previous model did better on the held-out data and stays live." }
            );
        }
        Cmd::Chat(ChatCmd::Talk) => {
            let e = engine(cfg)?;
            talk(&e)?
        }
        Cmd::Chat(ChatCmd::Ask { text, temperature, max_tokens }) => {
            let e = engine(cfg)?;
            let mut s = ChatSession::new("ask", &e);
            let o = ReplyOpts { temperature: *temperature, max_new: *max_tokens, ..ReplyOpts::default() };
            s.say(&e, text, &o, &mut |p| {
                print!("{p}");
                let _ = std::io::stdout().flush();
                true
            })?;
            println!();
        }
        Cmd::Chat(ChatCmd::Serve { port, lan }) => {
            let e = Arc::new(Engine::new(cfg));
            let _ = e.reload_if_changed();
            let opts = serve::options(&e, None, *port, *lan)?;
            let server = serve::bind(&opts.host, opts.port)?;
            let info = json!({"host": opts.host, "port": opts.port, "token": opts.token, "pid": std::process::id()});
            std::fs::create_dir_all(&e.layout.run)?;
            let info_path = e.layout.run.join("server.json");
            dreams_core::fsx::write_json(&info_path, &info, true)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&info_path, std::fs::Permissions::from_mode(0o600)); // the token is a secret
            }
            println!("listening on http://{}:{}", opts.host, opts.port);
            if let Some(t) = &opts.token {
                println!("access token: {t}   (also in {})\n  try: curl -H 'Authorization: Bearer {t}' http://{}:{}/api/status", info_path.display(), opts.host, opts.port);
            }
            if e.loaded().is_none() {
                println!("note: no trained model yet; chat endpoints answer 503 until `dreams chat train` has produced one (the server picks it up by itself).");
            }
            serve::run(server, e, opts, stop_flag())?;
        }
        Cmd::Chat(ChatCmd::Status) => {
            let e = Engine::new(cfg);
            let _ = e.reload_if_changed();
            println!("{}", serde_json::to_string_pretty(&e.status())?);
            println!("data folder: {}", e.layout.data.display());
        }
        Cmd::Chat(ChatCmd::Config) => println!("{}", serde_json::to_string_pretty(&cfg.dump())?),
        Cmd::Agent(AgentCmd::Run { task, opts, json }) => {
            let (agent, _ctx) = build_agent(&cfg, opts)?;
            report(&agent.run(task, &[]), *json);
        }
        Cmd::Agent(AgentCmd::Chat { opts }) => {
            let (agent, _ctx) = build_agent(&cfg, opts)?;
            let stdin = std::io::stdin();
            loop {
                print!("task> ");
                std::io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 || matches!(line.trim(), "/quit" | "/exit") {
                    break;
                }
                if !line.trim().is_empty() {
                    report(&agent.run(line.trim(), &[]), false);
                }
            }
        }
        Cmd::Agent(AgentCmd::Tools) => {
            let (agent, ctx) = build_agent(&cfg, &AgentOpts { brain: "router".into(), allow: vec![], approve: false, root: None, max_steps: 8, max_seconds: 120.0, verbose: false })?;
            let all = default_tools(&ctx);
            for t in all.iter() {
                let shown = agent.tools().get(&t.name).is_some();
                println!("{:<12} {:<8} {} {}", t.name, t.perm.as_str(), if shown { "granted" } else { "off    " }, t.signature());
            }
        }
        Cmd::Tokenizer(TokCmd::Encode { text }) => {
            let tok = Tokenizer::load(&Layout::new(&cfg).tokenizer_path())?;
            println!("{}", serde_json::to_string(&tok.encode(text))?);
        }
        Cmd::Tokenizer(TokCmd::Decode { ids }) => {
            let tok = Tokenizer::load(&Layout::new(&cfg).tokenizer_path())?;
            println!("{}", tok.decode(ids, false));
        }
        Cmd::Model { path } => {
            let (m, meta) = Model::load(path)?;
            let (total, non_emb) = count_params(&m.cfg);
            println!("{}\nparameters: {total} ({non_emb} outside the embedding)\nmeta: {meta}", serde_json::to_string_pretty(&m.cfg)?);
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}
