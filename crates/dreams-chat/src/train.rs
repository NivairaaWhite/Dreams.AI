//! Training: data folder -> tokenizer -> packed rows -> AdamW with a cosine schedule -> checkpoints, with a promotion gate.
//!
//! One call to [`train`] does everything a run needs and nothing it does not:
//!
//! 1. read the records under `data/` ([`crate::records`]); with no tokenizer yet, train a byte-level BPE on them;
//! 2. derive the model size from the amount of data (about 20 tokens per parameter, shaped by `model.aspect_ratio`) unless you pinned it;
//! 3. continue from the live model if there is one (with a gentler learning rate), otherwise start fresh;
//! 4. train for `--minutes` / `--steps` (default 30 minutes), skipping any step whose gradient is not finite, evaluating on held-out records;
//! 5. save a new weights file and PROMOTE it (move `current.json`) only if it does at least as well on the held-out data as the live model.
//!    A bad run can never replace a good model.
//!
//! Ctrl-C (the `stop` flag) ends the run cleanly: the model so far is evaluated, saved and gated like any other.

use crate::config::Config;
use crate::layout::{timestamp, Layout};
use crate::pack::{load_shards, make_batch, pack, save_shards, windows_for, Row};
use crate::records::load_corpus;
use anyhow::{bail, Context, Result};
use dreams_core::model::{count_params, GptConfig, Model};
use dreams_core::npz::{self, Npy};
use dreams_core::optim::{cosine_lr, AdamW};
use dreams_core::rng::Rng;
use dreams_core::tokenizer::{derive_vocab_size, ChatTemplate, Tokenizer, Window};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, Default)]
pub struct TrainOpts {
    pub minutes: Option<f64>,
    pub max_steps: Option<usize>,
    /// ignore the live model and the saved optimizer state; start from random weights
    pub fresh: bool,
}

#[derive(Clone, Debug)]
pub struct TrainSummary {
    pub steps: usize,
    pub train_loss: f64,
    pub val_loss: Option<f64>,
    pub live_val_loss: Option<f64>,
    pub promoted: bool,
    pub weights: PathBuf,
    pub seconds: f64,
    pub params: usize,
    pub corpus_tokens: usize,
    pub stopped_early: bool,
    pub config: GptConfig,
}

/// What a run needs to carry across an interruption (besides the weights and the optimizer): where it was in its schedule.
struct RunState {
    step: usize,
    tokens_seen: usize,
    seconds_done: f64,
    continuing: bool,
    ema: Option<f64>,
    resumed_from: Option<String>,
}

impl RunState {
    fn from_json(v: &Value) -> Option<RunState> {
        Some(RunState {
            step: v["step"].as_u64()? as usize,
            tokens_seen: v["tokens_seen"].as_u64().unwrap_or(0) as usize,
            seconds_done: v["seconds_done"].as_f64().unwrap_or(0.0),
            continuing: v["continuing"].as_bool().unwrap_or(false),
            ema: v["ema"].as_f64(),
            resumed_from: v["resumed_from"].as_str().map(|s| s.to_string()),
        })
    }
}

/// Write the run checkpoint: the weights (ordinary checkpoint format, bookkeeping under `meta.run`) and, next to them, the optimizer state.
/// Both writes are atomic; the optimizer file records the step so a pair that does not belong together is recognised and not used.
fn save_run_checkpoint(layout: &Layout, model: &Model, opt: &AdamW, names: &[String], run: &Value) -> Result<()> {
    model.save(&layout.run_checkpoint(), &json!({"kind": "run", "run": run}))?;
    let mut state = opt.state_arrays(names, "opt");
    state.push(("__meta__".to_string(), Npy::u8(serde_json::to_vec(&json!({"step": run["step"]}))?)));
    npz::save_npz(&layout.run_checkpoint_opt(), &state)
}

fn remove_run_checkpoint(layout: &Layout) {
    let _ = std::fs::remove_file(layout.run_checkpoint());
    let _ = std::fs::remove_file(layout.run_checkpoint_opt());
}

/// Returns `(total_ram_mb, avail_ram_mb)` from the OS without external crates so training stays safe inside laptop RAM.
pub fn system_ram_mb() -> (u64, u64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(lp: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut st as *mut MemoryStatusEx) };
        if ok != 0 {
            return (st.ull_total_phys / 1_048_576, st.ull_avail_phys / 1_048_576);
        }
    }
    #[cfg(unix)]
    {
        if let Ok(raw) = std::fs::read_to_string("/proc/meminfo") {
            let mut total_kb = 0u64;
            let mut avail_kb = 0u64;
            for line in raw.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                }
            }
            if total_kb > 0 {
                return (total_kb / 1024, avail_kb / 1024);
            }
        }
    }
    (16_384, 8_192)
}

/// Choose model dimensions from `tokens` and compute/CPU characteristics without artificial preset or parameter caps.
pub fn derive_model_config(cfg: &Config, vocab: usize, ctx: usize, tokens: usize) -> Result<(GptConfig, String)> {
    let head_dim = cfg.usize("model.head_dim", 32).max(2) & !1;
    let aspect = cfg.f64("model.aspect_ratio", 72.0);
    let ffn_mult = cfg.f64("model.ffn_mult", 2.6667);
    let raw_target = (tokens as f64 / 20.0).max(2.0e5);
    let (_, avail_mb) = system_ram_mb();
    // Compute-aware autoscaling: scale freely from corpus size unless user pins `model.target_params` (no artificial param caps).
    let target = cfg.opt_f64("model.target_params").unwrap_or(raw_target);
    // per layer ~ (4 + 3*ffn_mult) d^2 with d = aspect * L  =>  total ~ (4 + 3*ffn_mult) * aspect^2 * L^3
    let n_layer = cfg
        .opt_usize("model.n_layer")
        .unwrap_or_else(|| ((target / ((4.0 + 3.0 * ffn_mult) * aspect * aspect)).cbrt().round() as usize).max(2));
    let d_model = cfg
        .opt_usize("model.d_model")
        .unwrap_or_else(|| (((aspect * n_layer as f64) / head_dim as f64).round() as usize).max(2) * head_dim);
    let n_head = cfg.opt_usize("model.n_head").unwrap_or(d_model / head_dim);
    let ffn = (((d_model as f64 * ffn_mult) / 8.0).round() as usize).max(1) * 8;
    let mut c = GptConfig::new(vocab, d_model, n_layer, n_head, ffn, ctx);
    c.rope_theta = cfg.f64("model.rope_theta", 10_000.0);
    c.rope_scale_type = cfg.str("model.rope_scale_type", "none");
    c.rope_scale_factor = cfg.f64("model.rope_scale_factor", 1.0);
    c.eps = cfg.f64("model.norm_eps", 1e-5);
    c.tie = cfg.bool("model.tie_embeddings", true);
    c.validate()?;
    let (total, non_emb) = count_params(&c);
    Ok((c, format!("{tokens} tokens (avail RAM {avail_mb} MB) -> ~{:.1}M params wanted; chose d_model {d_model}, {n_layer} layers, {n_head} heads ({:.2}M total, {:.2}M non-embedding)", target / 1e6, total as f64 / 1e6, non_emb as f64 / 1e6)))
}

/// Mean NLL per target token over up to `max_rows` rows (None when there is nothing to score).
pub fn eval_rows(model: &Model, rows: &[Row], t: usize, max_rows: usize) -> Option<f64> {
    let (mut sum, mut n) = (0f64, 0usize);
    for chunk in rows.iter().take(max_rows).collect::<Vec<_>>().chunks(8) {
        if let Some(b) = make_batch(chunk, t, false) {
            if let Ok((s, k)) = model.eval_nll(&b) {
                sum += s;
                n += k;
            }
        }
    }
    (n > 0).then(|| sum / n as f64)
}

/// Score the LIVE model on the held-out part of the data folder without training anything. The split is the trainer's own (by content hash), so
/// these are the documents every run holds out. `val_loss` is the mean negative log-likelihood per target token (`perplexity` is its exponential);
/// `train_loss` is the same measure on a sample of training rows, so a large gap between the two is overfitting. Both use the live model's own
/// tokenizer and window size.
pub fn evaluate(cfg: &Config) -> Result<Value> {
    let layout = Layout::new(cfg);
    let Some(weights) = layout.current_weights() else { bail!("there is no trained model yet: run `dreams chat train`") };
    let (model, _meta) = Model::load(&weights)?;
    let tok_path = layout.tokenizer_path();
    if !tok_path.exists() {
        bail!("{} is missing, so the data cannot be tokenised the way the model expects", tok_path.display());
    }
    let tok = Arc::new(Tokenizer::load(&tok_path)?);
    if tok.vocab_size() != model.cfg.vocab {
        bail!("the tokenizer has vocab {} but the live model has {}: they do not belong together", tok.vocab_size(), model.cfg.vocab);
    }
    let tpl = ChatTemplate::new(tok.clone(), &cfg.template())?;
    let corpus = load_corpus(&layout.data, cfg)?;
    if corpus.records.is_empty() {
        bail!("no data found in {}", layout.data.display());
    }
    let ctx = model.cfg.ctx;
    let default_system = cfg.system_prompt();
    let (train_recs, val_recs) = corpus.split(cfg.f64("data.val_fraction", 0.02), cfg.usize("data.val_min_docs", 20));
    let to_rows = |recs: &[&crate::records::Record]| -> (Vec<Row>, usize) {
        let mut wins: Vec<Window> = Vec::new();
        for r in recs {
            wins.extend(windows_for(r, &tpl, default_system.as_deref(), ctx + 1));
        }
        let toks: usize = wins.iter().map(|w| w.0.len()).sum();
        (pack(&wins, ctx, tpl.pad_id), toks)
    };
    let (train_rows, train_tokens) = to_rows(&train_recs);
    let (val_rows, val_tokens) = to_rows(&val_recs);
    let max_rows = (cfg.opt_usize("train.eval_tokens").unwrap_or(200_000) / ctx).max(8);
    let val_loss = eval_rows(&model, &val_rows, ctx, max_rows);
    let train_loss = eval_rows(&model, &train_rows, ctx, max_rows);
    Ok(json!({
        "weights": weights.file_name().map(|f| f.to_string_lossy().into_owned()), "params": model.num_params(), "ctx": ctx,
        "records": corpus.records.len(), "val_records": val_recs.len(), "val_rows": val_rows.len(), "val_tokens": val_tokens, "train_tokens": train_tokens,
        "val_loss": val_loss, "perplexity": val_loss.map(f64::exp), "train_loss": train_loss, "train_perplexity": train_loss.map(f64::exp),
    }))
}

fn texts_for_tokenizer(records: &[crate::records::Record], max_bytes: Option<usize>) -> Vec<String> {
    let mut out = Vec::new();
    let mut total = 0usize;
    for r in records {
        let t = r.text();
        total += t.len();
        out.push(t);
        if let Some(cap) = max_bytes {
            if total >= cap {
                break;
            }
        }
    }
    out
}

pub fn train(cfg: &Config, opts: &TrainOpts, stop: &AtomicBool, on_log: &mut dyn FnMut(&Value)) -> Result<TrainSummary> {
    let mut cfg_with_preset = cfg.clone();
    let preset = cfg_with_preset.apply_preset()?;
    let cfg = &cfg_with_preset;
    let layout = Layout::new(cfg);
    layout.ensure()?;
    let mut log = |v: Value| {
        let _ = dreams_core::fsx::append_jsonl(&layout.train_log(), &v);
        on_log(&v);
    };
    let t_start = Instant::now();
    // Elapsed timer for training budget starts right after data/tokenizer/shard preparation so setup never eats the step budget.

    // ---- 1. data ----------------------------------------------------------------------------------------------------
    let corpus = load_corpus(&layout.data, cfg)?;
    for (f, why) in &corpus.skipped {
        log(json!({"event": "skipped", "file": f, "why": why}));
    }
    if corpus.records.is_empty() {
        bail!("no training data found in {}: put .jsonl / .json / .txt / .md files there (see the README for the accepted shapes)", layout.data.display());
    }
    log(json!({"event": "data", "files": corpus.files, "records": corpus.records.len(), "chars": corpus.total_chars(), "duplicates_dropped": corpus.duplicates}));

    // ---- 2. tokenizer -----------------------------------------------------------------------------------------------
    let tcfg = cfg.template();
    let tok_path = layout.tokenizer_path();
    let tok = if tok_path.exists() && !opts.fresh {
        Tokenizer::load(&tok_path)?
    } else {
        if opts.fresh && tok_path.exists() {
            let backup = tok_path.with_extension(format!("json.bak-{}", timestamp()));
            if std::fs::copy(&tok_path, &backup).is_ok() {
                log(json!({"event": "warning", "msg": format!("--fresh: the previous tokenizer was kept as {}", backup.display())}));
            }
        }
        let specials = tcfg.special_tokens();
        let sample_cap = cfg.opt_f64("tokenizer.train_sample_mb").map(|mb| (mb * 1e6) as usize);
        let sample = texts_for_tokenizer(&corpus.records, sample_cap);
        let bytes: usize = sample.iter().map(|s| s.len()).sum();
        let (auto_vocab, why) = derive_vocab_size(bytes, specials.len());
        let vocab = cfg.opt_usize("tokenizer.vocab_size").unwrap_or(auto_vocab);
        log(json!({"event": "tokenizer", "vocab": vocab, "why": why}));
        let tok = Tokenizer::train(sample.iter(), vocab, &specials, cfg.usize("tokenizer.min_frequency", 2), cfg.usize("tokenizer.max_piece_bytes", 64), &mut |_, _| {})?;
        tok.save(&tok_path)?;
        tok
    };
    let tok = Arc::new(tok);
    let tpl = ChatTemplate::new(tok.clone(), &tcfg)?;

    // ---- 3. model ---------------------------------------------------------------------------------------------------
    if opts.fresh {
        // starting over must not be able to destroy a good model: keep the live weights under a name no pruning touches, drop a half-finished run
        if let Some(p) = layout.current_weights() {
            let backup = layout.weights_dir().join(format!("backup-{}.npz", timestamp()));
            if std::fs::copy(&p, &backup).is_ok() {
                log(json!({"event": "warning", "msg": format!("--fresh: the live model was copied to {} before starting over", backup.display())}));
            }
        }
        remove_run_checkpoint(&layout);
    }
    // an earlier run that was cut short (crash, kill, lost connection) left a run checkpoint: pick it up where it stopped
    let mut interrupted: Option<(Model, RunState)> = None;
    if !opts.fresh && layout.run_checkpoint().exists() {
        match Model::load(&layout.run_checkpoint()) {
            Ok((m, meta)) => {
                let same_tok = meta["run"]["tokenizer"].as_str() == Some(tok.fingerprint().as_str()) && m.cfg.vocab == tok.vocab_size();
                match (same_tok, RunState::from_json(&meta["run"])) {
                    (true, Some(r)) => interrupted = Some((m, r)),
                    _ => log(json!({"event": "warning", "msg": "an unfinished run was found but it does not match the current tokenizer; it is ignored (--fresh deletes it)"})),
                }
            }
            Err(e) => log(json!({"event": "warning", "msg": format!("an unfinished run was found but could not be read ({e:#}); it is ignored")})),
        }
    }
    let live_path = if opts.fresh { None } else { layout.current_weights() };
    let mut resumed_from: Option<String> = None;
    let live_model: Option<Model> = match &live_path {
        Some(p) => match Model::load(p) {
            Ok((m, _)) => Some(m),
            Err(e) => {
                log(json!({"event": "warning", "msg": format!("the live model could not be loaded ({e:#}); starting fresh")}));
                None
            }
        },
        None => None,
    };
    let ctx = match (&interrupted, &live_model) {
        (Some((m, _)), _) => m.cfg.ctx,
        (None, Some(m)) => m.cfg.ctx,
        (None, None) => cfg.opt_usize("model.ctx").unwrap_or(256).max(16),
    };
    let default_system = cfg.system_prompt();
    let (train_recs, val_recs) = corpus.split(cfg.f64("data.val_fraction", 0.02), cfg.usize("data.val_min_docs", 20));
    let corpus_sig = format!("{}:{}:{}:{}", tok.fingerprint(), ctx, train_recs.len(), corpus.total_chars());
    let train_shard_path = layout.shards_dir().join("train_rows.bin");
    let val_shard_path = layout.shards_dir().join("val_rows.bin");
    let to_rows = |recs: &[&crate::records::Record]| -> (Vec<Row>, usize) {
        let mut wins: Vec<Window> = Vec::new();
        for r in recs {
            wins.extend(windows_for(r, &tpl, default_system.as_deref(), ctx + 1));
        }
        let toks: usize = wins.iter().map(|w| w.0.len()).sum();
        (pack(&wins, ctx, tpl.pad_id), toks)
    };
    let (train_rows, train_tokens, val_rows) = match (
        load_shards(&train_shard_path, &corpus_sig).ok().flatten(),
        load_shards(&val_shard_path, &corpus_sig).ok().flatten(),
    ) {
        (Some((toks, tr)), Some((_, va))) if !tr.is_empty() => {
            log(json!({"event": "shards_loaded", "train_rows": tr.len(), "val_rows": va.len(), "train_tokens": toks}));
            (tr, toks, va)
        }
        _ => {
            let (tr, toks) = to_rows(&train_recs);
            let (va, vtoks) = to_rows(&val_recs);
            let _ = save_shards(&train_shard_path, &corpus_sig, toks, &tr);
            let _ = save_shards(&val_shard_path, &corpus_sig, vtoks, &va);
            (tr, toks, va)
        }
    };
    if train_rows.is_empty() {
        bail!("the data produced no trainable text (is every file empty or too short?)");
    }
    log(json!({"event": "rows", "train_rows": train_rows.len(), "val_rows": val_rows.len(), "train_tokens": train_tokens, "ctx": ctx}));

    let mut run: Option<RunState> = None;
    let mut model = if let Some((m, r)) = interrupted.take() {
        resumed_from = r.resumed_from.clone();
        run = Some(r);
        m
    } else {
        match live_model.clone() {
            Some(m) if m.cfg.vocab == tok.vocab_size() => {
                resumed_from = live_path.as_ref().and_then(|p| p.file_name()).map(|f| f.to_string_lossy().into_owned());
                if let Some(p) = &preset {
                    log(json!({"event": "warning", "msg": format!("model.preset = {p} only shapes a NEW model; this run continues the live one (d_model {}, {} layers). Use --fresh to start over with the preset", m.cfg.d_model, m.cfg.n_layer)}));
                }
                m
            }
            Some(m) => bail!("the live model has vocab {} but the tokenizer has {}: they do not belong together; rerun with --fresh to start over", m.cfg.vocab, tok.vocab_size()),
            None => {
                let (mc, why) = derive_model_config(cfg, tok.vocab_size(), ctx, train_tokens)?;
                log(json!({"event": "model", "preset": preset, "why": why}));
                Model::init(mc, cfg.usize("train.seed", 0) as u64, cfg.f64("model.init_std", 0.02))?
            }
        }
    };
    let (d_model, params) = (model.cfg.d_model, model.num_params());

    // ---- 4. optimisation --------------------------------------------------------------------------------------------
    let continuing = match &run {
        Some(r) => r.continuing, // the learning-rate treatment the run started with
        None => resumed_from.is_some(),
    };
    let peak_lr = cfg.opt_f64("train.lr").unwrap_or_else(|| (3e-3 * (256.0 / d_model as f64).sqrt()).max(1e-4)) * if continuing { cfg.f64("train.continual.lr_scale", 0.5) } else { 1.0 };
    let min_ratio = cfg.f64("train.min_lr_ratio", 0.1);
    let warmup = cfg.usize("train.warmup_steps", 20);
    let clip = cfg.f64("train.grad_clip", 1.0);
    let dropout = cfg.f64("train.dropout", 0.0) as f32;
    let (_, avail_mb) = system_ram_mb();
    // Bounded safely by available RAM so training never freezes the laptop, while removing small fixed batch caps when explicitly requested.
    let auto_cap = (avail_mb.max(512) as usize * 8).clamp(ctx * 16, ctx * 64);
    let batch_tokens = cfg.opt_usize("train.batch_tokens").unwrap_or_else(|| (train_tokens / 16).clamp(ctx * 4, auto_cap));
    let bs = (batch_tokens / ctx).max(1).min(train_rows.len());
    let eval_every = cfg.usize("train.eval_every", 50).max(1);
    let log_every = cfg.usize("train.log_every", 10).max(1);
    let eval_rows_n = (cfg.opt_usize("train.eval_tokens").unwrap_or(200_000) / ctx).max(8);
    let auto_tune = cfg.bool("train.auto_tune", true);
    let max_storage_bytes: u64 = std::env::var("DREAMS_MAX_STORAGE_BYTES")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or_else(|| cfg.opt_usize("train.max_storage_mb").map(|mb| mb as u64 * 1024 * 1024).unwrap_or(dreams_omnivore::DEFAULT_MAX_STORAGE_BYTES));
    let budget_root = {
        let p = &layout.workspace;
        let s = p.to_string_lossy().to_ascii_lowercase();
        if s.contains("isolation") {
            p.ancestors()
                .find(|a| a.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case("isolation")))
                .unwrap_or(p)
                .to_path_buf()
        } else {
            p.clone()
        }
    };
    let budget = match (opts.minutes, opts.max_steps) {
        (Some(m), _) => Some(m * 60.0),
        (None, Some(_)) => None,
        (None, None) => Some(cfg.f64("train.budget_minutes", 30.0) * 60.0),
    };
    let max_skipped = cfg.usize("train.max_skipped_steps", 5);
    let names = model.names.clone();
    let shapes = model.shapes.clone();
    let mut opt = AdamW::new(&shapes, cfg.f64("train.beta1", 0.9), cfg.f64("train.beta2", 0.95), 1e-8, cfg.f64("train.weight_decay", 0.1));
    if let Some(r) = &run {
        // the optimizer state of the interrupted run (only if it was saved at the same step as the weights)
        let restored = match npz::load_npz_map(&layout.run_checkpoint_opt()) {
            Ok(map) => {
                let same = map.get("__meta__").and_then(|m| m.as_bytes()).and_then(|b| serde_json::from_slice::<Value>(b).ok()).is_some_and(|m| m["step"].as_u64() == Some(r.step as u64));
                same && opt.load_state(&names, &map, "opt").unwrap_or(false)
            }
            Err(_) => false,
        };
        log(json!({"event": "resume", "interrupted_run": true, "step": r.step, "seconds_done": r.seconds_done, "optimizer_restored": restored}));
    } else if let (true, Some(file), true) = (continuing && cfg.bool("train.resume", true), resumed_from.as_deref(), layout.train_state().exists()) {
        if let Ok(map) = npz::load_npz_map(&layout.train_state()) {
            let same = map.get("__meta__").and_then(|m| m.as_bytes()).and_then(|b| serde_json::from_slice::<Value>(b).ok()).is_some_and(|m| m["weights"] == file);
            if same && opt.load_state(&names, &map, "opt").unwrap_or(false) {
                log(json!({"event": "resume", "optimizer_step": opt.t}));
            }
        }
    }
    log(json!({"event": "start", "params": params, "d_model": d_model, "n_layer": model.cfg.n_layer, "ctx": ctx, "preset": preset, "batch_rows": bs, "batch_tokens": bs * ctx, "lr": peak_lr, "continuing": continuing, "budget_s": budget, "max_steps": opts.max_steps, "train_tokens": train_tokens, "kv_bits": cfg.kv_bits(), "kv_strategy": cfg.kv_strategy()}));

    let mut rng = Rng::new(cfg.usize("train.seed", 0) as u64 ^ 0x5eed);
    let mut order: Vec<usize> = (0..train_rows.len()).collect();
    rng.shuffle(&mut order);
    let mut cursor = 0usize;
    let carried = run.as_ref().map_or(0.0, |r| r.seconds_done); // time an interrupted run had already used
    let (mut step, mut tokens_seen, mut skipped_in_row) = (run.as_ref().map_or(0, |r| r.step), run.as_ref().map_or(0, |r| r.tokens_seen), 0usize);
    let mut ema: Option<f64> = run.as_ref().and_then(|r| r.ema);
    let mut session_tokens = 0usize;
    let save_every_s = cfg.f64("train.save_every_minutes", 5.0) * 60.0;
    let save_every_steps = cfg.usize("train.save_every_steps", 0);
    let mut last_save = carried;
    let mut stopped_early = false;
    let mut lr_scale = 1.0f64;
    let mut clip_scale = 1.0f64;
    let mut best_val_loss: Option<f64> = None;
    let mut plateau_evals = 0usize;
    let mut last_tuner_action: Option<String> = None;
    let t_loop = Instant::now();
    loop {
        if stop.load(Ordering::Relaxed) {
            stopped_early = true;
            break;
        }
        let elapsed = carried + t_loop.elapsed().as_secs_f64();
        let frac = match (opts.max_steps, budget) {
            (Some(ms), Some(b)) => (step as f64 / ms as f64).max(elapsed / b),
            (Some(ms), None) => step as f64 / ms as f64,
            (None, Some(b)) => elapsed / b,
            (None, None) => 1.0,
        };
        if frac >= 1.0 {
            break;
        }
        if cursor + bs > order.len() {
            rng.shuffle(&mut order);
            cursor = 0;
        }
        let rows: Vec<&Row> = order[cursor..cursor + bs].iter().map(|&i| &train_rows[i]).collect();
        cursor += bs;
        let Some(batch) = make_batch(&rows, ctx, true) else { continue };
        let lr = cosine_lr(peak_lr * lr_scale, min_ratio, warmup, step, frac);
        let eff_clip = (clip * clip_scale).max(0.1);
        let (loss, grads, info) = model.loss_and_grads(&batch, dropout, Some(&mut rng)).context("forward/backward failed")?;
        let nll = if info.n > 0 { info.nll_sum / info.n as f64 } else { loss };
        let si = opt.step(&mut model.p, &grads, lr, Some(eff_clip));
        if !si.applied {
            skipped_in_row += 1;
            if auto_tune {
                lr_scale = (lr_scale * 0.5).max(0.05);
                clip_scale = (clip_scale * 0.75).max(0.25);
                last_tuner_action = Some(format!("non_finite_backoff(lr_scale={lr_scale:.3},clip={eff_clip:.2})"));
            }
            log(json!({"event": "skipped_step", "step": step, "why": "non-finite gradient", "tuner_action": last_tuner_action}));
            if skipped_in_row > max_skipped {
                bail!("{skipped_in_row} steps in a row had non-finite gradients: training diverged (try a lower train.lr)");
            }
            continue;
        }
        if auto_tune && si.grad_norm > eff_clip * 8.0 && step > warmup {
            lr_scale = (lr_scale * 0.85).max(0.05);
            clip_scale = (clip_scale * 0.9).max(0.25);
            last_tuner_action = Some(format!("grad_spike_damp(norm={:.2},lr_scale={lr_scale:.3})", si.grad_norm));
        }
        skipped_in_row = 0;
        step += 1;
        tokens_seen += info.n;
        session_tokens += info.n;
        ema = Some(ema.map_or(nll, |e| 0.95 * e + 0.05 * nll));
        if step % log_every == 0 {
            let session_s = t_loop.elapsed().as_secs_f64();
            let total_s = carried + session_s;
            let eta = (frac > 0.0).then(|| (total_s / frac - total_s).max(0.0));
            log(json!({
                "event": "step",
                "step": step,
                "loss": nll,
                "ema": ema,
                "lr": lr,
                "lr_scale": lr_scale,
                "grad_clip": eff_clip,
                "grad_norm": si.grad_norm,
                "tokens": tokens_seen,
                "tokens_per_s": session_tokens as f64 / session_s.max(1e-9),
                "progress": frac.min(1.0),
                "eta_s": eta,
                "seconds": total_s,
                "tuner_action": last_tuner_action.take()
            }));
        }
        if step % eval_every == 0 {
            if let Some(v) = eval_rows(&model, &val_rows, ctx, eval_rows_n) {
                let mut tuner_note: Option<String> = None;
                if auto_tune {
                    let improved = best_val_loss.map_or(true, |b| v < b - 1e-4);
                    if improved {
                        best_val_loss = Some(v);
                        plateau_evals = 0;
                    } else {
                        plateau_evals += 1;
                        if plateau_evals >= 2 {
                            lr_scale = (lr_scale * 0.7).max(0.05);
                            plateau_evals = 0;
                            tuner_note = Some(format!("plateau_lr_decay(lr_scale={lr_scale:.3})"));
                        }
                    }
                }
                log(json!({"event": "eval", "step": step, "val_loss": v, "best_val_loss": best_val_loss, "lr_scale": lr_scale, "tuner_action": tuner_note}));
            }
        }
        let now = carried + t_loop.elapsed().as_secs_f64();
        if (save_every_s > 0.0 && now - last_save >= save_every_s) || (save_every_steps > 0 && step % save_every_steps == 0) {
            let used = dreams_omnivore::dir_bytes(&budget_root);
            if used > max_storage_bytes {
                layout.prune("train", 1);
            }
            let progress = json!({"step": step, "tokens_seen": tokens_seen, "seconds_done": now, "continuing": continuing, "ema": ema, "tokenizer": tok.fingerprint(), "resumed_from": resumed_from});
            match save_run_checkpoint(&layout, &model, &opt, &names, &progress) {
                Ok(()) => log(json!({"event": "checkpoint", "step": step, "seconds": now, "storage_mb": dreams_omnivore::dir_bytes(&budget_root) as f64 / 1048576.0})),
                Err(e) => log(json!({"event": "warning", "msg": format!("could not save a run checkpoint ({e:#}); training goes on")})),
            }
            last_save = now;
        }
    }

    // ---- 5. evaluate, save, gate ------------------------------------------------------------------------------------
    let gate_rows: &[Row] = if val_rows.is_empty() { &train_rows[..train_rows.len().min(32)] } else { &val_rows };
    let val_loss = eval_rows(&model, gate_rows, ctx, eval_rows_n);
    let live_val = live_model.as_ref().and_then(|m| if m.cfg.ctx == ctx { eval_rows(m, gate_rows, ctx, eval_rows_n) } else { None });
    let promoted = match (val_loss, live_val) {
        (_, None) => true,
        (Some(v), Some(l)) => v <= l,
        (None, Some(_)) => false,
    };
    let path = layout.new_weights_path("train", step);
    let meta = json!({"kind": "train", "step": step, "val_loss": val_loss, "val_nll": val_loss, "train_loss": ema, "tokens_seen": tokens_seen, "corpus_tokens": train_tokens, "tokenizer": tok.fingerprint(), "seconds": carried + t_loop.elapsed().as_secs_f64(), "continued_from": resumed_from, "lr_scale": lr_scale});
    model.save(&path, &meta)?;
    let mut state = opt.state_arrays(&names, "opt");
    state.push(("__meta__".to_string(), Npy::u8(serde_json::to_vec(&json!({"weights": path.file_name().map(|f| f.to_string_lossy().into_owned()), "step": step}))?)));
    let _ = npz::save_npz(&layout.train_state(), &state);
    if promoted {
        layout.set_current(&path, json!({"step": step, "val_loss": val_loss, "val_nll": val_loss, "kind": "train", "params": params}))?;
    }
    let keep = if dreams_omnivore::dir_bytes(&budget_root) > (max_storage_bytes * 9 / 10) { 1 } else { cfg.usize("train.keep_checkpoints", 2) };
    layout.prune("train", keep);
    remove_run_checkpoint(&layout); // the run is over (finished or stopped on purpose): its result has been saved and gated above
    let storage_mb = dreams_omnivore::dir_bytes(&budget_root) as f64 / 1048576.0;
    log(json!({"event": "end", "steps": step, "val_loss": val_loss, "live_val_loss": live_val, "promoted": promoted, "weights": path.file_name().map(|f| f.to_string_lossy().into_owned()), "stopped_early": stopped_early, "storage_mb": storage_mb, "lr_scale": lr_scale, "timestamp": timestamp()}));
    let _ = t_start;
    Ok(TrainSummary { steps: step, train_loss: ema.unwrap_or(f64::NAN), val_loss, live_val_loss: live_val, promoted, weights: path, seconds: carried + t_loop.elapsed().as_secs_f64(), params, corpus_tokens: train_tokens, stopped_early, config: model.cfg.clone() })
}

/// Function-preserving expansion of the live workspace model (`dreams chat grow`), saving a new promoted version.
pub fn grow_live(cfg: &Config, layers: usize, ffn: usize, heads: usize, experts: usize, top_k: usize, init: &str, seed: u64) -> Result<Value> {
    let layout = Layout::new(cfg);
    let Some(weights) = layout.current_weights() else {
        bail!("there is no trained model to grow yet: run `dreams chat train` first");
    };
    let (model, mut meta) = Model::load(&weights)?;
    let old_cfg = model.cfg.clone();
    let mut grown = dreams_core::grow::grow_model(&model, layers, ffn, heads, None, init, seed)?;
    if experts >= 2 {
        grown = dreams_core::grow::to_moe(&grown, experts, top_k.max(1).min(experts), 0.02, 0.01, seed)?;
    }
    let step = meta["step"].as_u64().unwrap_or(0) as usize;
    let out = layout.new_weights_path("grow", step);
    let summary = dreams_core::grow::describe_growth(&old_cfg, &grown.cfg);
    meta["grown_summary"] = json!(summary);
    meta["params"] = json!(grown.num_params());
    grown.save(&out, &meta)?;
    layout.set_current(&out, json!({"step": step, "kind": "grow", "params": grown.num_params(), "val_loss": meta["val_loss"], "val_nll": meta["val_nll"]}))?;
    Ok(json!({
        "file": out.display().to_string(),
        "summary": summary,
        "params": grown.num_params(),
        "config": grown.cfg
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_size_follows_the_amount_of_data() {
        let cfg = Config::new(std::path::Path::new("."));
        let (small, _) = derive_model_config(&cfg, 1100, 128, 200_000).unwrap();
        let (big, _) = derive_model_config(&cfg, 1100, 128, 500_000_000).unwrap();
        assert!(count_params(&big).1 > 20 * count_params(&small).1);
        assert!(small.n_layer >= 2 && small.d_model % small.n_head == 0 && (small.d_model / small.n_head) % 2 == 0);
        let mut pinned = Config::new(std::path::Path::new("."));
        pinned.set("model.d_model", "96");
        pinned.set("model.n_layer", "3");
        pinned.set("model.n_head", "3");
        let (p, _) = derive_model_config(&pinned, 500, 64, 1_000_000).unwrap();
        assert_eq!((p.d_model, p.n_layer, p.n_head), (96, 3, 3));
    }

    /// A run that is cut off (crash, kill, lost connection) leaves a run checkpoint behind; the next `train` call picks it up where it stopped.
    /// The crash is simulated by keeping a copy of the checkpoint at the moment it is written and putting it back after the run has ended.
    #[test]
    fn an_interrupted_run_resumes_from_its_last_checkpoint() {
        let ws = std::env::temp_dir().join(format!("dreams_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(ws.join("data")).unwrap();
        let mut lines = String::new();
        for i in 0..300 {
            let (a, b) = (i % 13, (i * 7) % 11);
            lines.push_str(&format!("{{\"prompt\":\"what is {a} plus {b}?\",\"completion\":\"{a} plus {b} is {}.\"}}\n", a + b));
        }
        std::fs::write(ws.join("data/qa.jsonl"), lines).unwrap();
        let mut cfg = Config::load(&ws).unwrap();
        for (k, v) in [("model.d_model", "32"), ("model.n_layer", "2"), ("model.n_head", "2"), ("model.ctx", "64"), ("tokenizer.vocab_size", "400"), ("train.batch_tokens", "512"), ("train.lr", "0.006"), ("train.warmup_steps", "2"), ("train.eval_every", "1000"), ("train.save_every_steps", "10"), ("train.save_every_minutes", "0")] {
            cfg.set(k, v);
        }
        let layout = Layout::new(&cfg);
        let keep = ws.join("kept");
        std::fs::create_dir_all(&keep).unwrap();
        let (ck, ck_opt) = (layout.run_checkpoint(), layout.run_checkpoint_opt());
        let stop = AtomicBool::new(false);
        let first = train(&cfg, &TrainOpts { max_steps: Some(10), ..Default::default() }, &stop, &mut |v| {
            if v["event"] == "checkpoint" {
                let _ = std::fs::copy(&ck, keep.join("weights.npz"));
                let _ = std::fs::copy(&ck_opt, keep.join("optimizer.npz"));
            }
        })
        .unwrap();
        assert_eq!(first.steps, 10);
        assert!(!ck.exists() && !ck_opt.exists(), "a run that ends cleans up after itself");
        assert!(keep.join("weights.npz").exists(), "a checkpoint was written at step 10");
        // "the process died right after step 10": put the checkpoint back and start the same command again
        std::fs::copy(keep.join("weights.npz"), &ck).unwrap();
        std::fs::copy(keep.join("optimizer.npz"), &ck_opt).unwrap();
        let mut events: Vec<Value> = Vec::new();
        let second = train(&cfg, &TrainOpts { max_steps: Some(20), ..Default::default() }, &stop, &mut |v| events.push(v.clone())).unwrap();
        let resumed = events.iter().find(|e| e["event"] == "resume" && e["interrupted_run"] == true).expect("the run should have resumed");
        assert_eq!(resumed["step"], 10);
        assert_eq!(resumed["optimizer_restored"], true);
        assert_eq!(second.steps, 20, "10 steps carried over from the checkpoint plus 10 new ones");
        assert!(!ck.exists(), "finished: the checkpoint is gone");
        // --fresh throws a leftover checkpoint away instead of resuming it
        std::fs::copy(keep.join("weights.npz"), &ck).unwrap();
        std::fs::copy(keep.join("optimizer.npz"), &ck_opt).unwrap();
        let mut fresh_events: Vec<Value> = Vec::new();
        let _ = train(&cfg, &TrainOpts { max_steps: Some(5), fresh: true, ..Default::default() }, &stop, &mut |v| fresh_events.push(v.clone())).unwrap();
        assert!(!fresh_events.iter().any(|e| e["event"] == "resume" && e["interrupted_run"] == true));
        assert!(fresh_events.iter().any(|e| e["event"] == "warning" && e["msg"].as_str().is_some_and(|m| m.contains("tokenizer was kept"))), "{fresh_events:?}");
        assert!(!layout.versions("backup").is_empty(), "the live model was backed up before starting over");
        // `chat eval` scores the live model on the held-out split without training
        let ev = evaluate(&cfg).unwrap();
        let (v, p) = (ev["val_loss"].as_f64().unwrap_or(f64::NAN), ev["perplexity"].as_f64().unwrap_or(f64::NAN));
        assert!(v.is_finite() && v > 0.0 && (p - v.exp()).abs() <= 1e-9 * p.max(1.0), "{ev}");
        assert!(ev["train_loss"].as_f64().is_some_and(|t| t.is_finite()), "{ev}");
        assert!(ev["val_records"].as_u64().unwrap_or(0) > 0, "{ev}");
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn evaluate_without_a_model_says_what_to_do() {
        let ws = std::env::temp_dir().join(format!("dreams_eval_nomodel_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(ws.join("data")).unwrap();
        let err = evaluate(&Config::new(&ws)).unwrap_err();
        assert!(format!("{err:#}").contains("no trained model"), "{err:#}");
        let _ = std::fs::remove_dir_all(&ws);
    }

    /// End to end on a tiny corpus: it must learn (validation loss clearly below the uniform-guess baseline), promote the first model, and then
    /// REFUSE to promote a deliberately sabotaged second run.
    #[test]
    fn trains_promotes_and_gates() {
        let ws = std::env::temp_dir().join(format!("dreams_train_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(ws.join("data")).unwrap();
        let mut lines = String::new();
        for i in 0..300 {
            let (a, b) = (i % 13, (i * 7) % 11);
            lines.push_str(&format!("{{\"prompt\":\"what is {a} plus {b}?\",\"completion\":\"{a} plus {b} is {}.\"}}\n", a + b));
        }
        std::fs::write(ws.join("data/qa.jsonl"), lines).unwrap();
        let mut cfg = Config::load(&ws).unwrap();
        for (k, v) in [("model.d_model", "64"), ("model.n_layer", "2"), ("model.n_head", "2"), ("model.ctx", "64"), ("tokenizer.vocab_size", "400"), ("train.batch_tokens", "1024"), ("train.lr", "0.006"), ("train.warmup_steps", "5"), ("train.eval_every", "1000")] {
            cfg.set(k, v);
        }
        let stop = AtomicBool::new(false);
        let first = train(&cfg, &TrainOpts { max_steps: Some(200), ..Default::default() }, &stop, &mut |_| {}).unwrap();
        let baseline = (400f64).ln();
        let v = first.val_loss.expect("a validation loss");
        assert!(v < baseline * 0.6, "validation loss {v:.3} should be far below the uniform baseline {baseline:.3}");
        assert!(first.promoted);
        let layout = Layout::new(&cfg);
        assert_eq!(layout.current_weights().unwrap(), first.weights);
        // a second run at an absurd learning rate must not replace the good model
        cfg.set("train.lr", "5.0");
        cfg.set("train.continual.lr_scale", "1.0");
        let second = train(&cfg, &TrainOpts { max_steps: Some(30), ..Default::default() }, &stop, &mut |_| {});
        match second {
            Ok(s) => {
                assert!(!s.promoted || s.val_loss.unwrap() <= first.val_loss.unwrap(), "a worse model must not be promoted");
                if !s.promoted {
                    assert_eq!(layout.current_weights().unwrap(), first.weights);
                }
            }
            Err(e) => assert!(format!("{e:#}").contains("diverged"), "unexpected error: {e:#}"),
        }
        let _ = std::fs::remove_dir_all(&ws);
    }
}
