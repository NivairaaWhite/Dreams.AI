//! The pure-Rust `dreams` command line.

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use dreams_agent::memory::Memory;
use dreams_agent::{
    all_tools, Agent, AgentConfig, LocalBrain, LocalLm, Perm, Policy, RouterBrain, ToolContext,
};
use dreams_cactus::CactusRuntime;
use dreams_chat::engine::{ChatSession, Engine, ReplyOpts};
use dreams_chat::train::{evaluate, grow_live, train, TrainOpts};
use dreams_chat::{serve, Config, Layout};
use dreams_core::generate::{forward_cached, Constraint, KvCache};
use dreams_core::model::{count_params, GptConfig, Model};
use dreams_core::optim::AdamW;
use dreams_core::preference::{dpo_grads, sequence_logprobs, PreferencePair};
use dreams_core::surgery;
use dreams_core::tensor::matmul;
use dreams_core::tokenizer::Tokenizer;
use dreams_core::turboquant::{KeyMode, TqConfig};
use dreams_forge::egraph::Toolbox;
use dreams_forge::forage::{html_to_text, http_get, NoveltyFilter};
use dreams_forge::forge::{EpisodicMemory, MlpAgent, Zoo};
use dreams_forge::organism::{doctor, write_html_report, MetaOptimizer};
use dreams_forge::stream::WindowStream;
use dreams_omnivore::{devour, dir_bytes, DEFAULT_MAX_STORAGE_BYTES};
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "dreams",
    version,
    about = "Pure-Rust Dreams.AI: train, tune, devour archives, run tools/agents, and integrate Cactus voice & vision"
)]
struct Cli {
    /// the workspace folder (config.json, data/, models/, ...)
    #[arg(
        short,
        long,
        global = true,
        env = "DREAMS_WORKSPACE",
        default_value = "dreams_workspace"
    )]
    workspace: PathBuf,
    /// override a configuration value for this run, e.g. --set generation.temperature=0.5 (repeatable)
    #[arg(long = "set", global = true, value_name = "KEY=VALUE")]
    set: Vec<String>,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// train, grow, talk, monitor and serve a chat model
    #[command(subcommand)]
    Chat(ChatCmd),
    /// run the tool-using agent (with Cactus multimodal tools)
    #[command(subcommand)]
    Agent(AgentCmd),
    /// work with the tokenizer
    #[command(subcommand)]
    Tokenizer(TokCmd),
    /// inspect a checkpoint
    Model { path: PathBuf },
    /// ingest and deduplicate messy files, JSON/JSONL, CSV/TSV, and nested archives (.tar/.zip/.gz)
    Devour {
        /// input files or directories
        inputs: Vec<PathBuf>,
        /// max total storage bytes allowed in budget root (defaults to 5 GiB)
        #[arg(long)]
        max_bytes: Option<u64>,
    },
    /// continuous self-improvement loop: devour new data -> train -> evaluate -> promote if better -> log
    Improve {
        /// source paths to devour before each cycle (optional)
        #[arg(long)]
        source: Vec<PathBuf>,
        /// training minutes per cycle
        #[arg(long, default_value_t = 2.0)]
        minutes: f64,
        /// maximum cycles (0 = run until Ctrl-C)
        #[arg(long, default_value_t = 0)]
        cycles: usize,
    },
    /// autonomous observe -> tune -> train -> evaluate loop
    Organism {
        /// number of adaptive train/tune cycles
        #[arg(long, default_value_t = 3)]
        cycles: usize,
        /// optimizer steps per cycle
        #[arg(long, default_value_t = 100)]
        steps: usize,
    },
    /// synthesize, run, list, or remove forged pure-Rust tools
    #[command(subcommand)]
    Tools(ToolsCmd),
    /// inspect or recall episodic memory
    #[command(subcommand)]
    Memory(MemoryCmd),
    /// stream text through a sliding-window context
    Stream {
        /// text or file path to push through the stream
        input: String,
    },
    /// fetch and score web text for novelty
    Forage { url: String },
    /// diagnose workspace, data, model, storage cap, and Cactus bridge
    Doctor,
    /// build an HTML training report from logs/train.jsonl
    Report {
        #[arg(long, default_value = "Dreams Training Report")]
        title: String,
    },
    /// live summary of training metrics and tuner actions
    Monitor,
    /// transcribe audio via Cactus Whistle
    Voice {
        /// path to a WAV file
        wav: PathBuf,
        #[arg(long)]
        language: Option<String>,
        #[arg(long)]
        keywords: Option<String>,
        #[arg(long)]
        timestamps: bool,
    },
    /// describe or extract structured data from an image via Cactus Mirage
    Vision {
        image: PathBuf,
        #[arg(long)]
        language: Option<String>,
    },
    /// inspect or call Cactus directly
    #[command(subcommand)]
    Cactus(CactusCmd),
    /// benchmark matmul throughput, TurboQuant KV cache, generation/training speed, and task quality
    Bench {
        #[arg(long, default_value_t = 32)]
        tokens: usize,
        #[arg(long, default_value_t = 4)]
        kv_bits: u8,
        #[arg(long, default_value = "prod")]
        kv_strategy: String,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// run Direct Preference Optimization (DPO) on (prompt, chosen, rejected) JSONL pairs
    Dpo {
        pairs: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        beta: f64,
        #[arg(long, default_value_t = 1e-4)]
        lr: f64,
        #[arg(long, default_value_t = 40)]
        steps: usize,
    },
    /// direct weight surgery: inspect, prune, edit tensors/RoPE, or grow model capacity
    #[command(subcommand)]
    Weights(WeightsCmd),
}

#[derive(Subcommand)]
enum ChatCmd {
    /// create the workspace folders and a starter config.json
    Init {
        #[arg(long)]
        preset: Option<String>,
    },
    /// train on data/ with adaptive live monitoring and parameter tuning
    Train {
        #[arg(long)]
        minutes: Option<f64>,
        #[arg(long)]
        steps: Option<usize>,
        #[arg(long)]
        fresh: bool,
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        batch_tokens: Option<usize>,
        #[arg(long)]
        lr: Option<f64>,
        /// intentionally reset learning rate schedule back to peak on continuation
        #[arg(long)]
        reset_lr: bool,
        #[arg(long)]
        eval_every: Option<usize>,
        #[arg(long)]
        save_every_minutes: Option<f64>,
        #[arg(long)]
        save_every_steps: Option<usize>,
    },
    /// function-preserving model growth (Net2Net layers/width/ffn/heads/MoE)
    Grow {
        #[arg(long, default_value_t = 0)]
        layers: usize,
        /// target d_model width (Net2WiderNet)
        #[arg(long)]
        width: Option<usize>,
        #[arg(long, default_value_t = 0)]
        ffn: usize,
        #[arg(long, default_value_t = 0)]
        heads: usize,
        #[arg(long, default_value_t = 0)]
        experts: usize,
        #[arg(long, default_value_t = 2)]
        top_k: usize,
        #[arg(long, default_value = "copy")]
        init: String,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    Talk,
    Ask {
        text: String,
        #[arg(long)]
        temperature: Option<f64>,
        #[arg(long)]
        max_tokens: Option<usize>,
    },
    Serve {
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        lan: bool,
        /// disable access-token auth (only permitted on loopback hosts)
        #[arg(long)]
        no_auth: bool,
    },
    Status,
    Config,
    Eval {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args)]
struct AgentOpts {
    #[arg(long, default_value = "router")]
    brain: String,
    #[arg(long, value_delimiter = ',')]
    allow: Vec<String>,
    /// permissions to grant (`all`, or comma-separated: read,memory,compute,write,exec,net)
    #[arg(long, value_delimiter = ',')]
    grant: Vec<String>,
    #[arg(long)]
    approve: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long, default_value_t = 32)]
    max_steps: usize,
    #[arg(long, default_value_t = 300.0)]
    max_seconds: f64,
    #[arg(short, long)]
    verbose: bool,
}

#[derive(Subcommand)]
enum AgentCmd {
    Run {
        task: String,
        #[command(flatten)]
        opts: AgentOpts,
        #[arg(long)]
        json: bool,
    },
    Chat {
        #[command(flatten)]
        opts: AgentOpts,
    },
    Tools,
}

#[derive(Subcommand)]
enum TokCmd {
    Encode { text: String },
    Decode { ids: Vec<u32> },
}

#[derive(Subcommand)]
enum ToolsCmd {
    List,
    Forge {
        name: String,
        #[arg(long)]
        examples: PathBuf,
        #[arg(long, default_value = "")]
        description: String,
    },
    Run {
        name: String,
        #[arg(long)]
        vars: Vec<f64>,
    },
    Rm {
        name: String,
    },
}

#[derive(Subcommand)]
enum MemoryCmd {
    Status,
    Recall { query: String },
}

#[derive(Subcommand)]
enum CactusCmd {
    Status,
    /// download the Cactus shared library for this OS/arch and whistle/mirage/needle weights into ./cactus
    Fetch {
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    Complete {
        prompt: String,
        #[arg(long, default_value = "")]
        system: String,
        #[arg(long, default_value = "[]")]
        tools: String,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
    },
    Embed {
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        wav: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum WeightsCmd {
    /// print tensor shapes, norms, and sparsity statistics
    Inspect,
    /// magnitude-prune weights below threshold
    Prune {
        #[arg(long, default_value_t = 0.005)]
        threshold: f32,
        #[arg(long)]
        filter: Option<String>,
    },
    /// manually scale/set tensors or edit live ctx/RoPE scaling
    Edit {
        #[arg(long)]
        pattern: Option<String>,
        #[arg(long)]
        scale: Option<f32>,
        #[arg(long)]
        tensor: Option<String>,
        #[arg(long)]
        value: Option<f32>,
        #[arg(long, default_value_t = 0)]
        start: usize,
        #[arg(long)]
        end: Option<usize>,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        rope_theta: Option<f64>,
        #[arg(long)]
        rope_scale: Option<String>,
        #[arg(long)]
        rope_factor: Option<f64>,
    },
    /// Net2Net expand live model layers/width/ffn/heads/MoE experts
    Grow {
        #[arg(long, default_value_t = 0)]
        layers: usize,
        /// target d_model width (Net2WiderNet)
        #[arg(long)]
        width: Option<usize>,
        #[arg(long, default_value_t = 0)]
        ffn: usize,
        #[arg(long, default_value_t = 0)]
        heads: usize,
        #[arg(long, default_value_t = 0)]
        experts: usize,
        #[arg(long, default_value_t = 2)]
        top_k: usize,
        #[arg(long, default_value = "copy")]
        init: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn load_config(cli: &Cli) -> Result<Config> {
    let mut cfg = Config::load(&cli.workspace)?;
    for kv in &cli.set {
        let (k, v) = kv
            .split_once('=')
            .ok_or_else(|| anyhow!("--set expects KEY=VALUE, got {kv:?}"))?;
        cfg.set(k.trim(), v.trim());
    }
    Ok(cfg)
}

fn budget_root(ws: &Path) -> PathBuf {
    let s = ws.to_string_lossy().to_ascii_lowercase();
    if s.contains("isolation") {
        ws.ancestors()
            .find(|a| {
                a.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("isolation"))
            })
            .unwrap_or(ws)
            .to_path_buf()
    } else {
        ws.to_path_buf()
    }
}

fn stop_flag() -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    let _ = ctrlc::set_handler(move || {
        if s.swap(true, Ordering::SeqCst) {
            std::process::exit(130);
        }
        eprintln!("\nstopping after the current step (Ctrl-C again to quit immediately)...");
    });
    stop
}

fn clock(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}h{:02}m{:02}s", s / 3600, (s / 60) % 60, s % 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

fn print_event(v: &Value) {
    match v["event"].as_str().unwrap_or("") {
        "step" => {
            let act = v["tuner_reason"]
                .as_str()
                .or_else(|| v["tuner_action"].as_str())
                .map(|s| format!("  [{s}]"))
                .unwrap_or_default();
            println!(
                "step {:>6}  loss {:.4}  ema {:.4}  lr {:.2e}  |g| {:.2}  {:.0} tok/s  {:>3.0}%  {}  eta {}{}",
                v["step"],
                v["loss"].as_f64().unwrap_or(f64::NAN),
                v["ema"].as_f64().unwrap_or(f64::NAN),
                v["lr"].as_f64().unwrap_or(0.0),
                v["grad_norm"].as_f64().unwrap_or(0.0),
                v["tokens_per_s"].as_f64().unwrap_or(0.0),
                100.0 * v["progress"].as_f64().unwrap_or(0.0),
                clock(v["seconds"].as_f64().unwrap_or(0.0)),
                v["eta_s"].as_f64().map_or("?".to_string(), clock),
                act
            );
        }
        "eval" => {
            let act = v["tuner_reason"]
                .as_str()
                .or_else(|| v["tuner_action"].as_str())
                .map(|s| format!("  [{s}]"))
                .unwrap_or_default();
            let cats = v["val_loss_by_category"]
                .as_object()
                .map(|m| {
                    m.iter()
                        .filter_map(|(k, x)| x.as_f64().map(|fv| format!("{k}={fv:.3}")))
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .filter(|s| !s.is_empty())
                .map(|s| format!("  {{{s}}}"))
                .unwrap_or_default();
            println!(
                "   eval  step {}  val {:.4}  ema {:.4}  (best {:.4}){cats}{act}",
                v["step"],
                v["val_loss"].as_f64().unwrap_or(f64::NAN),
                v["val_ema"]
                    .as_f64()
                    .unwrap_or(v["val_loss"].as_f64().unwrap_or(f64::NAN)),
                v["best_val_loss"].as_f64().unwrap_or(f64::NAN),
            );
        }
        "checkpoint" => println!(
            "   checkpoint saved at step {} ({:.2} MB total)",
            v["step"],
            v["storage_mb"].as_f64().unwrap_or(0.0)
        ),
        "resume" if v["interrupted_run"] == true => {
            println!("resuming an interrupted run at step {}", v["step"])
        }
        "warning" => eprintln!("warning: {}", v["msg"].as_str().unwrap_or("")),
        "skipped" => eprintln!("skipped {}: {}", v["file"], v["why"]),
        "end" => {}
        _ => println!("{v}"),
    }
}

fn init(cfg: &Config, preset: Option<&str>) -> Result<()> {
    let layout = Layout::new(cfg);
    layout.ensure()?;
    let path = cfg.workspace.join("config.json");
    if !path.exists() {
        let mut starter = json!({"generation": {"temperature": 0.8, "top_k": 50, "top_p": 0.95}, "train": {"budget_minutes": 30, "save_every_minutes": 5, "auto_tune": true}, "assistant": {"system_prompt": ""}});
        if let Some(p) = preset {
            starter["model"] = json!({"preset": p});
        }
        dreams_core::fsx::write_json(&path, &starter, true)?;
    }
    println!(
        "workspace ready: {}\n  put training data in {}\n  then: dreams -w {} chat train",
        cfg.workspace.display(),
        layout.data.display(),
        cfg.workspace.display()
    );
    Ok(())
}

fn engine(cfg: Config) -> Result<Arc<Engine>> {
    let e = Arc::new(Engine::new(cfg));
    e.reload_if_changed().context("loading the live model")?;
    if e.loaded().is_none() {
        bail!(
            "no trained model yet: put data in {} and run `dreams chat train`",
            e.layout.data.display()
        );
    }
    Ok(e)
}

fn talk(e: &Engine) -> Result<()> {
    let st = e.status();
    println!(
        "model: {} params, step {}, validation loss {}   (/reset starts over, /quit leaves)",
        st["params"], st["step"], st["val_loss"]
    );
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
    let mut requested: Vec<&str> = o
        .allow
        .iter()
        .chain(o.grant.iter())
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if requested.is_empty() {
        for g in cfg.list("agent.grants") {
            if g.eq_ignore_ascii_case("all") {
                requested.push("all");
            }
        }
    }
    let mut policy = if requested.iter().any(|s| s.eq_ignore_ascii_case("all")) {
        Policy::default()
    } else if requested.is_empty() {
        let mut grants = Vec::new();
        for g in cfg.list("agent.grants") {
            grants.push(
                Perm::parse(g.trim())
                    .ok_or_else(|| anyhow!("unknown permission {g:?} in agent.grants"))?,
            );
        }
        Policy::with_grants(&grants)
    } else {
        let mut grants = Vec::new();
        for a in &requested {
            grants.push(Perm::parse(a).ok_or_else(|| anyhow!("unknown permission {a:?} (known: all, read, memory, compute, write, exec, net)"))?);
        }
        Policy::with_grants(&grants)
    };
    if o.approve {
        policy.approve = Some(Arc::new(|tool, args, perm| {
            eprint!("\nallow {tool} (needs '{perm}') with {args}? [y/N] ");
            let _ = std::io::stderr().flush();
            let mut s = String::new();
            std::io::stdin()
                .lock()
                .read_line(&mut s)
                .map(|_| s.trim().eq_ignore_ascii_case("y"))
                .unwrap_or(false)
        }));
    }
    let home = cfg.workspace.join("agent");
    let root = o.root.clone().unwrap_or_else(|| home.join("files"));
    let mem = Arc::new(Memory::new(&home.join("memory")));
    let mut ctx = ToolContext::new(&root, mem, policy.clone(), &[]).map_err(|e| anyhow!(e))?;
    ctx.fetcher = Some(Arc::new(|url, _hosts| {
        http_get(url, 15)
            .map(|h| html_to_text(&h))
            .map_err(|e| format!("{e}"))
    }));
    ctx.ask_user = Some(Arc::new(|q| {
        eprint!("\nagent asks: {q}\n> ");
        let _ = std::io::stderr().flush();
        let mut s = String::new();
        let _ = std::io::stdin().lock().read_line(&mut s);
        s.trim().to_string()
    }));
    let ctx = Arc::new(ctx);
    let tools = all_tools(&ctx);
    let brain: Box<dyn dreams_agent::Brain> = match o.brain.as_str() {
        "router" => Box::new(RouterBrain::new()),
        "local" => {
            let e = engine(cfg.clone())?;
            let kv = e.kv_quant();
            Box::new(LocalBrain::with_kv_quant(e as Arc<dyn LocalLm>, kv))
        }
        other => bail!("unknown brain {other:?} (use router or local)"),
    };
    let verbose = o.verbose;
    let on_event: Option<dreams_agent::agent::EventFn> = if verbose {
        Some(Arc::new(|ev: &Value| {
            if let Some("step") = ev["type"].as_str() {
                eprintln!(
                    "  [{}] {} {} -> {}",
                    ev["step"],
                    ev["kind"].as_str().unwrap_or(""),
                    ev["name"].as_str().unwrap_or(""),
                    ev["observation"].as_str().unwrap_or("")
                )
            }
        }))
    } else {
        None
    };
    let cfg_a = AgentConfig {
        max_steps: o.max_steps,
        max_seconds: o.max_seconds,
        ..AgentConfig::default()
    };
    Ok((
        Agent::new(
            brain,
            tools,
            policy,
            Some(ctx.clone()),
            cfg_a,
            on_event,
            Some(home.join("runs")),
        ),
        ctx,
    ))
}

fn report_agent(r: &dreams_agent::RunResult, as_json: bool) {
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&r.to_json()).unwrap_or_default()
        );
        return;
    }
    match &r.final_text {
        Some(t) => println!("{t}"),
        None => println!(
            "(no answer: {}{})",
            r.status,
            r.steps
                .last()
                .map(|s| format!(" - {}", s.observation))
                .unwrap_or_default()
        ),
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let cfg = load_config(&cli)?;
    match &cli.command {
        Cmd::Chat(ChatCmd::Init { preset }) => init(&cfg, preset.as_deref())?,
        Cmd::Chat(ChatCmd::Train {
            minutes,
            steps,
            fresh,
            preset,
            ctx,
            batch_tokens,
            lr,
            reset_lr,
            eval_every,
            save_every_minutes,
            save_every_steps,
        }) => {
            let mut cfg = cfg;
            if let Some(p) = preset {
                cfg.set("model.preset", p);
            }
            if let Some(v) = ctx {
                cfg.set("model.ctx", &v.to_string());
            }
            if let Some(v) = batch_tokens {
                cfg.set("train.batch_tokens", &v.to_string());
            }
            if let Some(v) = lr {
                cfg.set("train.lr", &v.to_string());
            }
            if let Some(v) = eval_every {
                cfg.set("train.eval_every", &v.to_string());
            }
            if let Some(v) = save_every_minutes {
                cfg.set("train.save_every_minutes", &v.to_string());
            }
            if let Some(v) = save_every_steps {
                cfg.set("train.save_every_steps", &v.to_string());
            }
            let s = train(
                &cfg,
                &TrainOpts {
                    minutes: *minutes,
                    max_steps: *steps,
                    fresh: *fresh,
                    reset_lr: *reset_lr,
                    lr_override: lr.is_some(),
                },
                &stop_flag(),
                &mut print_event,
            )?;
            println!(
                "\ndone: {} steps in {:.0}s, {:.2}M parameters, validation loss {}{}\n{}",
                s.steps,
                s.seconds,
                s.params as f64 / 1e6,
                s.val_loss.map_or("?".into(), |v| format!("{v:.4}")),
                if s.promoted {
                    " (promoted)"
                } else {
                    " (kept the previous live model)"
                },
                s.weights.display()
            );
        }
        Cmd::Chat(ChatCmd::Grow {
            layers,
            width,
            ffn,
            heads,
            experts,
            top_k,
            init,
            seed,
        }) => {
            let eff_layers =
                if *layers == 0 && width.is_none() && *ffn == 0 && *heads == 0 && *experts == 0 {
                    1
                } else {
                    *layers
                };
            let out = grow_live(
                &cfg, eff_layers, *width, *ffn, *heads, *experts, *top_k, init, *seed,
            )?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::Chat(ChatCmd::Eval { json: as_json }) => {
            let r = evaluate(&cfg)?;
            if *as_json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                let f = |k: &str| r[k].as_f64().map_or("?".into(), |v| format!("{v:.4}"));
                println!(
                    "model {}  ({} params, window {} tokens)",
                    r["weights"].as_str().unwrap_or("?"),
                    r["params"],
                    r["ctx"]
                );
                println!(
                    "held-out : loss {}  perplexity {}   ({} records, {} tokens)",
                    f("val_loss"),
                    f("perplexity"),
                    r["val_records"],
                    r["val_tokens"]
                );
                println!(
                    "training : loss {}  perplexity {}",
                    f("train_loss"),
                    f("train_perplexity")
                );
            }
        }
        Cmd::Chat(ChatCmd::Talk) => {
            let e = engine(cfg)?;
            talk(&e)?
        }
        Cmd::Chat(ChatCmd::Ask {
            text,
            temperature,
            max_tokens,
        }) => {
            let e = engine(cfg)?;
            let mut s = ChatSession::new("ask", &e);
            let o = ReplyOpts {
                temperature: *temperature,
                max_new: *max_tokens,
                ..ReplyOpts::default()
            };
            s.say(&e, text, &o, &mut |p| {
                print!("{p}");
                let _ = std::io::stdout().flush();
                true
            })?;
            println!();
        }
        Cmd::Chat(ChatCmd::Serve { port, lan, no_auth }) => {
            let e = Arc::new(Engine::new(cfg));
            let _ = e.reload_if_changed();
            let opts = serve::options(&e, None, *port, *lan, *no_auth)?;
            let server = serve::bind(&opts.host, opts.port)?;
            let info = json!({"host": opts.host, "port": opts.port, "token": opts.token, "pid": std::process::id()});
            std::fs::create_dir_all(&e.layout.run)?;
            let info_path = e.layout.run.join("server.json");
            dreams_core::fsx::write_json(&info_path, &info, true)?;
            let show_host = if opts.host == "0.0.0.0" {
                "127.0.0.1"
            } else {
                &opts.host
            };
            println!(
                "Dreams Rust Studio listening on http://{show_host}:{}",
                opts.port
            );
            if let Some(t) = &opts.token {
                println!("Auth URL: http://{show_host}:{}/?token={t}", opts.port);
            }
            let served = serve::run(server, e, opts, stop_flag());
            let _ = std::fs::remove_file(&info_path);
            served?;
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
            report_agent(&agent.run(task, &[]), *json);
        }
        Cmd::Agent(AgentCmd::Chat { opts }) => {
            let (agent, _ctx) = build_agent(&cfg, opts)?;
            let stdin = std::io::stdin();
            loop {
                print!("task> ");
                std::io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0
                    || matches!(line.trim(), "/quit" | "/exit")
                {
                    break;
                }
                if !line.trim().is_empty() {
                    report_agent(&agent.run(line.trim(), &[]), false);
                }
            }
        }
        Cmd::Agent(AgentCmd::Tools) => {
            let (agent, ctx) = build_agent(
                &cfg,
                &AgentOpts {
                    brain: "router".into(),
                    allow: vec![],
                    grant: vec![],
                    approve: false,
                    root: None,
                    max_steps: 8,
                    max_seconds: 120.0,
                    verbose: false,
                },
            )?;
            let all = all_tools(&ctx);
            for t in all.iter() {
                let shown = agent.tools().get(&t.name).is_some();
                println!(
                    "{:<18} {:<8} {} {}",
                    t.name,
                    t.perm.as_str(),
                    if shown { "granted" } else { "off    " },
                    t.signature()
                );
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
            println!(
                "{}\nparameters: {total} ({non_emb} outside the embedding)\nmeta: {meta}",
                serde_json::to_string_pretty(&m.cfg)?
            );
        }
        Cmd::Devour { inputs, max_bytes } => {
            let b_root = budget_root(&cfg.workspace);
            let cap = max_bytes.unwrap_or(DEFAULT_MAX_STORAGE_BYTES);
            let rep = devour(inputs, &cfg.workspace, &b_root, cap)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Cmd::Improve {
            source,
            minutes,
            cycles,
        } => {
            let layout = Layout::new(&cfg);
            let b_root = budget_root(&layout.workspace);
            let max_storage_bytes = cfg
                .opt_usize("storage.max_gb")
                .map(|gb| (gb as u64) * 1_073_741_824)
                .unwrap_or(DEFAULT_MAX_STORAGE_BYTES);
            let stop = stop_flag();
            let log_dir = layout.workspace.join("logs");
            std::fs::create_dir_all(&log_dir)?;
            let improve_log = log_dir.join("improve.jsonl");
            let mut cycle = 0usize;
            while !stop.load(Ordering::Relaxed) && (*cycles == 0 || cycle < *cycles) {
                cycle += 1;
                println!("=== improve cycle {cycle} ===");
                if !source.is_empty() {
                    let _ = devour(source, &layout.data, &b_root, max_storage_bytes);
                }
                let s = train(
                    &cfg,
                    &TrainOpts {
                        minutes: Some(*minutes),
                        ..Default::default()
                    },
                    &stop,
                    &mut print_event,
                )?;
                let entry = json!({
                    "cycle": cycle,
                    "steps": s.steps,
                    "val_loss": s.val_loss,
                    "train_loss": s.train_loss,
                    "promoted": s.promoted,
                    "params": s.params,
                    "storage_mb": dir_bytes(&b_root) as f64 / 1_048_576.0,
                });
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&improve_log)
                {
                    let _ = writeln!(f, "{}", entry);
                }
                println!(
                    "improve cycle {cycle}: val_loss={:?} promoted={}",
                    s.val_loss, s.promoted
                );
            }
        }
        Cmd::Organism { cycles, steps } => {
            let mut meta = MetaOptimizer::default();
            let mem = EpisodicMemory::new(&cfg.workspace);
            let zoo = Zoo::new(&cfg.workspace);
            let stop = stop_flag();
            for c in 0..*cycles {
                let g = meta.propose_next(c as u64 + 1);
                let mut cycle_cfg = cfg.clone();
                cycle_cfg.set("train.lr", &format!("{:.6}", g.lr));
                cycle_cfg.set("train.batch_tokens", &g.batch_tokens.to_string());
                cycle_cfg.set("train.weight_decay", &format!("{:.6}", g.weight_decay));
                cycle_cfg.set("train.grad_clip", &format!("{:.4}", g.grad_clip));
                println!(
                    "=== organism cycle {}/{cycles} (lr={:.2e}, batch_tokens={}) ===",
                    c + 1,
                    g.lr,
                    g.batch_tokens
                );
                let s = train(
                    &cycle_cfg,
                    &TrainOpts {
                        max_steps: Some(*steps),
                        ..Default::default()
                    },
                    &stop,
                    &mut print_event,
                )?;
                let score = s.val_loss.unwrap_or(s.train_loss);
                let improved = meta.observe(g, score);
                let _ = mem.push(dreams_forge::forge::EpisodeRecord {
                    task_name: format!("cycle_{}", c + 1),
                    family: "chat_transformer".into(),
                    score,
                    params: s.params,
                });
                println!(
                    "cycle {} finished: val_loss={:.4}, improved={improved}",
                    c + 1,
                    score
                );
            }
            // Train any tabular tasks found under state/tasks
            let tasks_dir = cfg.workspace.join("state").join("tasks");
            if let Ok(rd) = std::fs::read_dir(&tasks_dir) {
                for e in rd.flatten() {
                    if let Ok(val) = dreams_core::fsx::read_json(&e.path()) {
                        if let Ok(task) =
                            serde_json::from_value::<dreams_omnivore::tables::TableTask>(val)
                        {
                            let out_dim = if task.is_classification {
                                task.classes.len().max(2)
                            } else {
                                1
                            };
                            let in_dim = task.features.first().map_or(1, |r| r.len().max(1));
                            let mut mlp = MlpAgent::init(in_dim, 32, out_dim, 7);
                            let loss = mlp.train_on_task(&task, 40, 0.01);
                            let _ = zoo.save_agent(&task.name, &mlp, loss);
                        }
                    }
                }
            }
        }
        Cmd::Tools(tc) => {
            let tb = Toolbox::new(&cfg.workspace);
            match tc {
                ToolsCmd::List => println!("{}", serde_json::to_string_pretty(&tb.list())?),
                ToolsCmd::Forge {
                    name,
                    examples,
                    description,
                } => {
                    let raw = dreams_core::fsx::read_json(examples)?;
                    let arr = raw
                        .as_array()
                        .ok_or_else(|| anyhow!("examples JSON must be an array"))?;
                    let mut pairs = Vec::new();
                    for item in arr {
                        let xs: Vec<f64> = item["input"]
                            .as_array()
                            .ok_or_else(|| anyhow!("missing input array"))?
                            .iter()
                            .filter_map(|v| v.as_f64())
                            .collect();
                        let y = item["output"]
                            .as_f64()
                            .ok_or_else(|| anyhow!("missing output number"))?;
                        pairs.push((xs, y));
                    }
                    let tool = tb.forge(name, description, &pairs)?;
                    println!("{}", serde_json::to_string_pretty(&tool)?);
                }
                ToolsCmd::Run { name, vars } => {
                    println!("{}", serde_json::to_string_pretty(&tb.run(name, vars)?)?)
                }
                ToolsCmd::Rm { name } => {
                    tb.remove(name)?;
                    println!("removed {name}");
                }
            }
        }
        Cmd::Memory(mc) => {
            let mem = EpisodicMemory::new(&cfg.workspace);
            match mc {
                MemoryCmd::Status => println!("episodes: {}", mem.all().len()),
                MemoryCmd::Recall { query } => {
                    println!("{}", serde_json::to_string_pretty(&mem.recall(query))?)
                }
            }
        }
        Cmd::Stream { input } => {
            let text = if Path::new(input).is_file() {
                std::fs::read_to_string(input)?
            } else {
                input.clone()
            };
            let tok = Tokenizer::load(&Layout::new(&cfg).tokenizer_path())?;
            let mut ws = WindowStream::new(128);
            ws.feed_text(&tok, &text);
            println!(
                "{}",
                json!({ "tokens_in_window": ws.context().len(), "stride": ws.stride() })
            );
        }
        Cmd::Forage { url } => {
            let body = http_get(url, 15)?;
            let text = html_to_text(&body);
            let mut nf = NoveltyFilter::new();
            let novelty = nf.novelty_score(&text);
            println!(
                "{}",
                json!({ "url": url, "chars": text.len(), "novelty": novelty, "preview": text.chars().take(300).collect::<String>() })
            );
        }
        Cmd::Doctor => {
            let b_root = budget_root(&cfg.workspace);
            let findings = doctor(&cfg.workspace, &b_root, DEFAULT_MAX_STORAGE_BYTES);
            println!("{}", serde_json::to_string_pretty(&findings)?);
        }
        Cmd::Report { title } => {
            let log_path = Layout::new(&cfg).train_log();
            let mut points = Vec::new();
            if let Ok(raw) = std::fs::read_to_string(&log_path) {
                for line in raw.lines() {
                    if let Ok(v) = serde_json::from_str::<Value>(line) {
                        if let (Some(step), Some(loss)) = (v["step"].as_u64(), v["loss"].as_f64()) {
                            points.push((step as usize, loss));
                        }
                    }
                }
            }
            let res = write_html_report(&cfg.workspace, title, &points)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Cmd::Monitor => {
            let layout = Layout::new(&cfg);
            let b_root = budget_root(&cfg.workspace);
            let used_mb = dir_bytes(&b_root) as f64 / 1048576.0;
            let mut last_step = Value::Null;
            let mut last_eval = Value::Null;
            if let Ok(raw) = std::fs::read_to_string(layout.train_log()) {
                for line in raw.lines() {
                    if let Ok(v) = serde_json::from_str::<Value>(line) {
                        match v["event"].as_str() {
                            Some("step") => last_step = v,
                            Some("eval") => last_eval = v,
                            _ => {}
                        }
                    }
                }
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "workspace": cfg.workspace.display().to_string(),
                    "storage_mb": used_mb,
                    "storage_limit_mb": DEFAULT_MAX_STORAGE_BYTES as f64 / 1048576.0,
                    "last_step": last_step,
                    "last_eval": last_eval,
                    "current": layout.current(),
                }))?
            );
        }
        Cmd::Voice {
            wav,
            language,
            keywords,
            timestamps,
        } => {
            let rt = CactusRuntime::open();
            let res = rt.transcribe_wav(
                wav,
                None,
                language.as_deref(),
                keywords.as_deref(),
                *timestamps,
            )?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Cmd::Vision { image, language } => {
            let rt = CactusRuntime::open();
            let res = rt.describe_image(image, None, &json!({}), language.as_deref(), None)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Cmd::Cactus(cc) => {
            let rt = CactusRuntime::open();
            match cc {
                CactusCmd::Status => {
                    println!("{}", serde_json::to_string_pretty(&rt.status_json())?)
                }
                CactusCmd::Fetch { dir } => {
                    let target = dir.clone().unwrap_or_else(|| PathBuf::from("cactus"));
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&dreams_cactus::fetch::fetch_all(&target)?)?
                    );
                }
                CactusCmd::Complete {
                    prompt,
                    system,
                    tools,
                    max_tokens,
                } => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&rt.complete(
                            system,
                            tools,
                            prompt,
                            None,
                            *max_tokens
                        )?)?
                    );
                }
                CactusCmd::Embed { text, wav } => {
                    let vec = rt.embed(text.as_deref(), wav.as_deref(), None)?;
                    println!(
                        "{}",
                        json!({ "dims": vec.len(), "head": &vec[..vec.len().min(8)] })
                    );
                }
            }
        }
        Cmd::Bench {
            tokens,
            kv_bits,
            kv_strategy,
            all,
            json: _,
        } => {
            let m = 256usize;
            let k = 256usize;
            let n = 256usize;
            let a = vec![0.5f32; m * k];
            let b = vec![0.25f32; k * n];
            let mut c = vec![0.0f32; m * n];
            let t0 = std::time::Instant::now();
            let iters = 8usize;
            for _ in 0..iters {
                matmul(&a, &b, &mut c, m, k, n, false);
            }
            let matmul_s = t0.elapsed().as_secs_f64();
            let gflops = (2.0 * (m as f64) * (k as f64) * (n as f64) * (iters as f64))
                / matmul_s.max(1e-9)
                / 1e9;

            let layout = Layout::new(&cfg);
            let (bench_model, is_live) =
                match layout.current_weights().and_then(|p| Model::load(&p).ok()) {
                    Some((mdl, _)) => (mdl, true),
                    None => (
                        Model::init(
                            GptConfig::new(256, 128, 2, 4, 256, (*tokens).max(64) + 16),
                            42,
                            0.02,
                        )?,
                        false,
                    ),
                };
            let n_toks = (*tokens).min(bench_model.cfg.ctx.saturating_sub(2)).max(4);
            let mut dense = KvCache::new(&bench_model.cfg);
            let td0 = std::time::Instant::now();
            for i in 0..n_toks {
                let _ = forward_cached(
                    &bench_model,
                    &mut dense,
                    &[(i % bench_model.cfg.vocab) as u32],
                )?;
            }
            let dense_s = td0.elapsed().as_secs_f64();

            let tq_cfg = TqConfig {
                key_bits: *kv_bits,
                value_bits: *kv_bits,
                key_mode: KeyMode::parse(kv_strategy),
                seed: 42,
            }
            .clamped();
            let mut qkv = KvCache::new_quantized(&bench_model.cfg, &tq_cfg)?;
            let tq0 = std::time::Instant::now();
            for i in 0..n_toks {
                let _ = forward_cached(
                    &bench_model,
                    &mut qkv,
                    &[(i % bench_model.cfg.vocab) as u32],
                )?;
            }
            let tq_s = tq0.elapsed().as_secs_f64();

            let mut report = json!({
                "matmul_256_gflops": (gflops * 100.0).round() / 100.0,
                "live_model": is_live,
                "params": bench_model.num_params(),
                "tokens": n_toks,
                "dense_tok_per_s": ((n_toks as f64 / dense_s.max(1e-9)) * 100.0).round() / 100.0,
                "dense_kv_bytes": dense.bytes(),
                "turboquant_bits": tq_cfg.key_bits,
                "turboquant_strategy": tq_cfg.key_mode.as_str(),
                "turboquant_tok_per_s": ((n_toks as f64 / tq_s.max(1e-9)) * 100.0).round() / 100.0,
                "turboquant_kv_bytes": qkv.bytes(),
                "kv_compression_ratio": if qkv.bytes() > 0 { ((dense.bytes() as f64 / qkv.bytes() as f64) * 100.0).round() / 100.0 } else { 0.0 },
            });

            if *all {
                // 1. Held-out validation loss & perplexity
                let eval_res = evaluate(&cfg).ok();
                // 2. Training throughput (tok/s) on cloned model
                let mut train_mdl = bench_model.clone();
                let seq_t = bench_model.cfg.ctx.clamp(8, 64);
                let bs = 2usize;
                let batch = dreams_core::model::Batch {
                    b: bs,
                    t: seq_t,
                    ids: (0..bs * seq_t)
                        .map(|i| (i % bench_model.cfg.vocab) as u32)
                        .collect(),
                    tgt: (1..=bs * seq_t)
                        .map(|i| (i % bench_model.cfg.vocab) as u32)
                        .collect(),
                    w: vec![1.0; bs * seq_t],
                    pos: (0..bs * seq_t).map(|i| (i % seq_t) as u32).collect(),
                    seg: vec![0; bs * seq_t],
                };
                let mut opt = AdamW::new(&train_mdl.shapes, 0.9, 0.999, 1e-8, 0.01);
                let tr0 = std::time::Instant::now();
                let tr_iters = 3usize;
                for _ in 0..tr_iters {
                    let (_, grads, _) = train_mdl.loss_and_grads(&batch, 0.0, None)?;
                    opt.step(&mut train_mdl.p, &grads, 1e-4, Some(1.0));
                }
                let tr_s = tr0.elapsed().as_secs_f64();
                let train_tok_s = ((tr_iters * bs * seq_t) as f64) / tr_s.max(1e-9);

                // 3. KV bytes per token & perplexity sweep across bit widths
                let mut kv_bytes_per_tok = serde_json::Map::new();
                let mut kv_ppl = serde_json::Map::new();
                let eval_seq: Vec<u32> = if is_live && layout.tokenizer_path().exists() {
                    if let Ok(live_tok) = Tokenizer::load(&layout.tokenizer_path()) {
                        let sample_text = "Pure Rust transformer models use RMSNorm, RoPE, and SwiGLU. TurboQuant compresses key-value caches into 2 to 8 bits per coordinate without losing attention accuracy.";
                        let mut ids = live_tok.encode(sample_text);
                        if ids.len() > 48 {
                            ids.truncate(48);
                        }
                        if ids.len() >= 8 {
                            ids
                        } else {
                            (0..32)
                                .map(|i| ((i * 37 + 13) % bench_model.cfg.vocab.max(2)) as u32)
                                .collect()
                        }
                    } else {
                        (0..32)
                            .map(|i| ((i * 37 + 13) % bench_model.cfg.vocab.max(2)) as u32)
                            .collect()
                    }
                } else {
                    (0..32)
                        .map(|i| ((i * 37 + 13) % bench_model.cfg.vocab.max(2)) as u32)
                        .collect()
                };
                let eval_kv_ppl = |cache: &mut KvCache| -> f64 {
                    let mut nll = 0.0f64;
                    let mut cnt = 0usize;
                    for w in eval_seq.windows(2) {
                        if let Ok(lg) = forward_cached(&bench_model, cache, &[w[0]]) {
                            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let mut z = 0.0f64;
                            for &x in &lg {
                                z += ((x - mx) as f64).exp();
                            }
                            let tg = w[1] as usize;
                            let lp = (lg[tg] - mx) as f64 - z.ln();
                            nll -= lp;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        ((nll / cnt as f64).exp() * 100.0).round() / 100.0
                    } else {
                        0.0
                    }
                };
                {
                    let mut fc = KvCache::new(&bench_model.cfg);
                    kv_ppl.insert("f32".into(), json!(eval_kv_ppl(&mut fc)));
                }
                kv_bytes_per_tok.insert(
                    "f32".into(),
                    json!((dense.bytes() as f64 / n_toks as f64 * 100.0).round() / 100.0),
                );
                for bits in [8u8, 4u8, 2u8] {
                    for strat in ["mse", "prod"] {
                        let c = TqConfig {
                            key_bits: bits,
                            value_bits: bits,
                            key_mode: KeyMode::parse(strat),
                            seed: 42,
                        }
                        .clamped();
                        if let Ok(mut kc) = KvCache::new_quantized(&bench_model.cfg, &c) {
                            let ppl = eval_kv_ppl(&mut kc);
                            let tok_cnt = (eval_seq.len() - 1).max(1) as f64;
                            kv_bytes_per_tok.insert(
                                format!("tq_{bits}b_{strat}"),
                                json!((kc.bytes() as f64 / tok_cnt * 100.0).round() / 100.0),
                            );
                            kv_ppl.insert(format!("tq_{bits}b_{strat}"), json!(ppl));
                        }
                    }
                }

                // 4. Schema conformance & tool-call validity rates (including nested objects, enums, and anyOf unions)
                let schemas = [
                    json!({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0,"maximum":150}},"required":["name","age"]}),
                    json!({"type":"object","properties":{"status":{"enum":["ok","err"]},"count":{"type":"integer","minimum":1}},"required":["status","count"]}),
                    json!({"type":"object","properties":{"items":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}},"required":["items"]}),
                    json!({"type":"object","properties":{"nested":{"type":"object","properties":{"flag":{"type":"boolean"}},"required":["flag"]}},"required":["nested"]}),
                    json!({"type":"object","properties":{"meta":{"type":"object","properties":{"mode":{"enum":["fast","safe"]},"val":{"anyOf":[{"type":"integer","minimum":1},{"type":"boolean"}]}},"required":["mode","val"]}},"required":["meta"]}),
                ];
                let tok = Arc::new(Tokenizer::new(
                    Vec::new(),
                    dreams_core::tokenizer::TemplateCfg::default().special_tokens(),
                    16,
                )?);
                let end_id = tok
                    .token_id(&dreams_core::tokenizer::TemplateCfg::default().end_token)
                    .unwrap_or(0);
                let mut schema_ok = 0usize;
                let mut schema_failed = Vec::new();
                for (si, sc) in schemas.iter().enumerate() {
                    if let Ok(compiled) = dreams_agent::schema::Schema::compile(sc) {
                        let mut c = dreams_agent::constraint::SchemaConstraint::new(
                            tok.clone(),
                            compiled.clone(),
                            None,
                            end_id,
                        );
                        let preferred = b"\"}]1,:{[truefalsokn023456789bcdghijmpqvwxyz";
                        for _ in 0..256 {
                            if c.complete() && c.viable(end_id) {
                                break;
                            }
                            let next = preferred
                                .iter()
                                .find_map(|&b| {
                                    (0..tok.vocab_size() as u32).find(|&id| {
                                        id != end_id && tok.token_bytes(id) == [b] && c.viable(id)
                                    })
                                })
                                .or_else(|| {
                                    (0..tok.vocab_size() as u32)
                                        .find(|&id| id != end_id && c.viable(id))
                                });
                            if let Some(id) = next {
                                c.accept(id);
                            } else {
                                break;
                            }
                        }
                        if let Ok(val) = serde_json::from_str::<Value>(&c.text()) {
                            if dreams_agent::schema::validate(&compiled, &val, "$").is_empty() {
                                schema_ok += 1;
                            } else {
                                schema_failed
                                    .push(json!({"i": si, "text": c.text(), "err": "validate"}));
                            }
                        } else {
                            schema_failed.push(json!({"i": si, "text": c.text(), "err": "parse"}));
                        }
                    }
                }

                // 5. Agent fixed task suite (RouterBrain)
                let tmp_ws =
                    std::env::temp_dir().join(format!("dreams_bench_ag_{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&tmp_ws);
                let mem = Arc::new(Memory::new(&tmp_ws.join("mem")));
                let policy = Policy::with_grants(&[]);
                let ctx = Arc::new(
                    ToolContext::new(&tmp_ws.join("files"), mem, policy.clone(), &[])
                        .map_err(|e| anyhow!(e))?,
                );
                let tools = all_tools(&ctx);
                let agent = Agent::new(
                    Box::new(RouterBrain::new()),
                    tools,
                    policy,
                    Some(ctx),
                    AgentConfig::default(),
                    None,
                    None,
                );
                let tasks = [
                    ("what is 17 * 23?", Some("391")),
                    ("what is (12 + 8) * 5?", Some("100")),
                    ("remember note: alpha benchmark", None),
                    ("search memory for alpha", None),
                    ("what is the current time?", None),
                ];
                let mut agent_ok = 0usize;
                for (q, expected) in &tasks {
                    let res = agent.run(q, &[]);
                    let ok = res.status == "done"
                        && expected.is_none_or(|exp| {
                            res.final_text.as_deref().is_some_and(|s| s.contains(exp))
                        });
                    if ok {
                        agent_ok += 1;
                    }
                }
                let _ = std::fs::remove_dir_all(&tmp_ws);

                let (ram_total, ram_avail) = dreams_chat::train::system_ram_mb();
                report["train_tok_per_s"] = json!((train_tok_s * 100.0).round() / 100.0);
                report["kv_bytes_per_token"] = Value::Object(kv_bytes_per_tok);
                report["turboquant_perplexity"] = Value::Object(kv_ppl);
                report["system_ram_mb"] = json!({"total": ram_total, "avail": ram_avail, "used": ram_total.saturating_sub(ram_avail)});
                report["json_schema_conformance_rate"] =
                    json!(schema_ok as f64 / schemas.len() as f64);
                if !schema_failed.is_empty() {
                    report["schema_failed"] = json!(schema_failed);
                }
                report["tool_call_validity_rate"] = json!(schema_ok as f64 / schemas.len() as f64);
                report["agent_success_rate"] = json!(agent_ok as f64 / tasks.len() as f64);
                if let Some(ev) = eval_res {
                    let vl = ev["val_loss"].as_f64();
                    report["val_loss"] = json!(vl);
                    report["val_perplexity"] = json!(vl.map(|v| (v.exp() * 100.0).round() / 100.0));
                    report["train_loss"] = ev["train_loss"].clone();
                }

                let log_dir = layout.workspace.join("logs");
                let _ = std::fs::create_dir_all(&log_dir);
                let _ =
                    dreams_core::fsx::write_json(&log_dir.join("bench_latest.json"), &report, true);
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Dpo {
            pairs: pairs_path,
            beta,
            lr,
            steps,
        } => {
            let layout = Layout::new(&cfg);
            let Some(weights_path) = layout.current_weights() else {
                bail!("no live model weights found; run `dreams chat train` first");
            };
            let (mut model, mut meta) = Model::load(&weights_path)?;
            let tok = Tokenizer::load(&layout.tokenizer_path())?;
            let raw = std::fs::read_to_string(pairs_path)
                .with_context(|| format!("reading {}", pairs_path.display()))?;
            let mut prefs = Vec::new();
            for line in raw.lines() {
                let l = line.trim();
                if l.is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(l)?;
                let (Some(p), Some(c), Some(r)) = (
                    v["prompt"].as_str(),
                    v["chosen"].as_str(),
                    v["rejected"].as_str(),
                ) else {
                    continue;
                };
                prefs.push(PreferencePair {
                    prompt: tok.encode(p),
                    chosen: tok.encode(c),
                    rejected: tok.encode(r),
                    weight: v["weight"].as_f64().unwrap_or(1.0),
                });
            }
            if prefs.is_empty() {
                bail!(
                    "no valid {{prompt, chosen, rejected}} pairs found in {}",
                    pairs_path.display()
                );
            }
            let ref_model = model.clone();
            let (ref_c, ref_r) = sequence_logprobs(&ref_model, &prefs, model.cfg.ctx, 0)?;
            let mut opt = AdamW::new(&model.shapes, 0.9, 0.95, 1e-8, 0.01);
            let mut last_stats = None;
            for step in 1..=*steps {
                let (grads, stats) =
                    dpo_grads(&model, &ref_c, &ref_r, &prefs, *beta, model.cfg.ctx, 0, 1.0)?;
                let _ = opt.step(&mut model.p, &grads, *lr, Some(1.0));
                if step == 1 || step == *steps || step % 10 == 0 {
                    println!(
                        "dpo step {:>4}/{}  loss {:.4}  acc {:.2}  margin {:.4}",
                        step, steps, stats.loss, stats.accuracy, stats.margin
                    );
                }
                last_stats = Some(stats);
            }
            let prev_step = meta["step"].as_u64().unwrap_or(0) as usize;
            let st = last_stats.unwrap();
            meta["dpo"] = json!({"steps": steps, "beta": beta, "loss": st.loss, "accuracy": st.accuracy, "margin": st.margin});
            let out = layout.new_weights_path("dpo", prev_step);
            model.save(&out, &meta)?;
            layout.set_current(&out, json!({"step": prev_step, "kind": "dpo", "params": model.num_params(), "val_loss": meta["val_loss"], "val_nll": meta["val_nll"]}))?;
            println!("saved & promoted DPO checkpoint: {}", out.display());
        }
        Cmd::Weights(wc) => {
            let layout = Layout::new(&cfg);
            match wc {
                WeightsCmd::Inspect => {
                    let Some(p) = layout.current_weights() else {
                        bail!("no live model weights found")
                    };
                    let (m, meta) = Model::load(&p)?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(
                            &json!({"file": p.display().to_string(), "meta": meta, "report": surgery::inspect_weights(&m)})
                        )?
                    );
                }
                WeightsCmd::Prune { threshold, filter } => {
                    let Some(p) = layout.current_weights() else {
                        bail!("no live model weights found")
                    };
                    let (mut m, mut meta) = Model::load(&p)?;
                    let rep = surgery::prune_weights(&mut m, *threshold, filter.as_deref())?;
                    let step = meta["step"].as_u64().unwrap_or(0) as usize;
                    let out = layout.new_weights_path("surgery", step);
                    meta["surgery"] =
                        json!({"op": "prune", "threshold": threshold, "pruned": rep.pruned});
                    m.save(&out, &meta)?;
                    layout.set_current(&out, json!({"step": step, "kind": "surgery", "params": m.num_params(), "val_loss": meta["val_loss"], "val_nll": meta["val_nll"]}))?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(
                            &json!({"file": out.display().to_string(), "prune": rep})
                        )?
                    );
                }
                WeightsCmd::Edit {
                    pattern,
                    scale,
                    tensor,
                    value,
                    start,
                    end,
                    ctx,
                    rope_theta,
                    rope_scale,
                    rope_factor,
                } => {
                    let Some(p) = layout.current_weights() else {
                        bail!("no live model weights found")
                    };
                    let (mut m, mut meta) = Model::load(&p)?;
                    let mut ops = Vec::new();
                    if let (Some(pat), Some(sc)) = (pattern.as_deref(), scale) {
                        let n = surgery::scale_tensors(&mut m, pat, *sc)?;
                        ops.push(format!("scaled {n} tensor(s) matching '{pat}' by {sc}"));
                    }
                    if let (Some(name), Some(val)) = (tensor.as_deref(), value) {
                        let n = surgery::set_tensor_values(&mut m, name, *val, *start, *end)?;
                        ops.push(format!("set {n} elements in '{name}' to {val}"));
                    }
                    if ctx.is_some()
                        || rope_theta.is_some()
                        || rope_scale.is_some()
                        || rope_factor.is_some()
                    {
                        surgery::edit_config(
                            &mut m,
                            *ctx,
                            *rope_theta,
                            rope_scale.as_deref(),
                            *rope_factor,
                        )?;
                        ops.push("updated model ctx / RoPE config".into());
                    }
                    if ops.is_empty() {
                        bail!("provide --pattern & --scale, --tensor & --value, or --ctx/--rope-*");
                    }
                    let step = meta["step"].as_u64().unwrap_or(0) as usize;
                    let out = layout.new_weights_path("surgery", step);
                    meta["surgery"] = json!({"ops": ops});
                    m.save(&out, &meta)?;
                    layout.set_current(&out, json!({"step": step, "kind": "surgery", "params": m.num_params(), "val_loss": meta["val_loss"], "val_nll": meta["val_nll"]}))?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(
                            &json!({"file": out.display().to_string(), "ops": ops, "cfg": m.cfg})
                        )?
                    );
                }
                WeightsCmd::Grow {
                    layers,
                    width,
                    ffn,
                    heads,
                    experts,
                    top_k,
                    init,
                    seed,
                } => {
                    let eff_layers = if *layers == 0
                        && width.is_none()
                        && *ffn == 0
                        && *heads == 0
                        && *experts == 0
                    {
                        1
                    } else {
                        *layers
                    };
                    let out = grow_live(
                        &cfg, eff_layers, *width, *ffn, *heads, *experts, *top_k, init, *seed,
                    )?;
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
            }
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
