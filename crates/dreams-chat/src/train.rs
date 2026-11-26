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
use crate::pack::{make_batch, pack, windows_for, Row};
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

/// Choose model dimensions for `tokens` of training data. Returns the config and a one-line explanation.
pub fn derive_model_config(cfg: &Config, vocab: usize, ctx: usize, tokens: usize) -> Result<(GptConfig, String)> {
    let max_params = cfg.usize("model.max_params", 120_000_000) as f64;
    let head_dim = cfg.usize("model.head_dim", 32).max(2) & !1;
    let aspect = cfg.f64("model.aspect_ratio", 48.0);
    let ffn_mult = cfg.f64("model.ffn_mult", 2.6667);
    let target = cfg.opt_f64("model.target_params").unwrap_or((tokens as f64 / 20.0).clamp(2.0e5, max_params));
    // per layer ~ (4 + 3*ffn_mult) d^2 with d = aspect * L  =>  total ~ (4 + 3*ffn_mult) * aspect^2 * L^3
    let n_layer = cfg.opt_usize("model.n_layer").unwrap_or_else(|| ((target / ((4.0 + 3.0 * ffn_mult) * aspect * aspect)).cbrt().round() as usize).clamp(2, 24));
    let d_model = cfg.opt_usize("model.d_model").unwrap_or_else(|| (((aspect * n_layer as f64) / head_dim as f64).round() as usize).max(2) * head_dim);
    let n_head = cfg.opt_usize("model.n_head").unwrap_or(d_model / head_dim);
    let ffn = (((d_model as f64 * ffn_mult) / 8.0).round() as usize).max(1) * 8;
    let mut c = GptConfig::new(vocab, d_model, n_layer, n_head, ffn, ctx);
    c.rope_theta = cfg.f64("model.rope_theta", 10_000.0);
    c.eps = cfg.f64("model.norm_eps", 1e-5);
    c.tie = cfg.bool("model.tie_embeddings", true);
    c.validate()?;
    let (total, non_emb) = count_params(&c);
    Ok((c, format!("{tokens} tokens -> ~{:.1}M non-embedding params wanted; chose d_model {d_model}, {n_layer} layers, {n_head} heads ({:.2}M total, {:.2}M non-embedding)", target / 1e6, total as f64 / 1e6, non_emb as f64 / 1e6)))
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

fn texts_for_tokenizer(records: &[crate::records::Record], max_bytes: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut total = 0usize;
    for r in records {
        let t = r.text();
        total += t.len();
        out.push(t);
        if total >= max_bytes {
            break;
        }
    }
    out
}

pub fn train(cfg: &Config, opts: &TrainOpts, stop: &AtomicBool, on_log: &mut dyn FnMut(&Value)) -> Result<TrainSummary> {
    let layout = Layout::new(cfg);
    layout.ensure()?;
    let mut log = |v: Value| {
        let _ = dreams_core::fsx::append_jsonl(&layout.train_log(), &v);
        on_log(&v);
    };
    let t_start = Instant::now();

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
        let specials = tcfg.special_tokens();
        let sample = texts_for_tokenizer(&corpus.records, (cfg.f64("tokenizer.train_sample_mb", 64.0) * 1e6) as usize);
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
    let ctx = match &live_model {
        Some(m) => m.cfg.ctx,
        None => cfg.opt_usize("model.ctx").unwrap_or(256).max(16),
    };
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
    let (val_rows, _) = to_rows(&val_recs);
    if train_rows.is_empty() {
        bail!("the data produced no trainable text (is every file empty or too short?)");
    }
    log(json!({"event": "rows", "train_rows": train_rows.len(), "val_rows": val_rows.len(), "train_tokens": train_tokens, "ctx": ctx}));

    let mut model = match live_model.clone() {
        Some(m) if m.cfg.vocab == tok.vocab_size() => {
            resumed_from = live_path.as_ref().and_then(|p| p.file_name()).map(|f| f.to_string_lossy().into_owned());
            m
        }
        Some(m) => bail!("the live model has vocab {} but the tokenizer has {}: they do not belong together; rerun with --fresh to start over", m.cfg.vocab, tok.vocab_size()),
        None => {
            let (mc, why) = derive_model_config(cfg, tok.vocab_size(), ctx, train_tokens)?;
            log(json!({"event": "model", "why": why}));
            Model::init(mc, cfg.usize("train.seed", 0) as u64, cfg.f64("model.init_std", 0.02))?
        }
    };
    let (d_model, params) = (model.cfg.d_model, model.num_params());

    // ---- 4. optimisation --------------------------------------------------------------------------------------------
    let continuing = resumed_from.is_some();
    let peak_lr = cfg.opt_f64("train.lr").unwrap_or_else(|| (3e-3 * (256.0 / d_model as f64).sqrt()).clamp(3e-4, 6e-3)) * if continuing { cfg.f64("train.continual.lr_scale", 0.5) } else { 1.0 };
    let min_ratio = cfg.f64("train.min_lr_ratio", 0.1);
    let warmup = cfg.usize("train.warmup_steps", 20);
    let clip = cfg.f64("train.grad_clip", 1.0);
    let dropout = cfg.f64("train.dropout", 0.0) as f32;
    let batch_tokens = cfg.opt_usize("train.batch_tokens").unwrap_or_else(|| (train_tokens / 8).clamp(ctx * 4, 32_768));
    let bs = (batch_tokens / ctx).max(1).min(train_rows.len());
    let eval_every = cfg.usize("train.eval_every", 50).max(1);
    let log_every = cfg.usize("train.log_every", 10).max(1);
    let eval_rows_n = (cfg.opt_usize("train.eval_tokens").unwrap_or(200_000) / ctx).max(8);
    let budget = match (opts.minutes, opts.max_steps) {
        (Some(m), _) => Some(m * 60.0),
        (None, Some(_)) => None,
        (None, None) => Some(cfg.f64("train.budget_minutes", 30.0) * 60.0),
    };
    let max_skipped = cfg.usize("train.max_skipped_steps", 5);
    let names = model.names.clone();
    let shapes = model.shapes.clone();
    let mut opt = AdamW::new(&shapes, cfg.f64("train.beta1", 0.9), cfg.f64("train.beta2", 0.95), 1e-8, cfg.f64("train.weight_decay", 0.1));
    if let (true, Some(file), true) = (continuing && cfg.bool("train.resume", true), resumed_from.as_deref(), layout.train_state().exists()) {
        if let Ok(map) = npz::load_npz_map(&layout.train_state()) {
            let same = map.get("__meta__").and_then(|m| m.as_bytes()).and_then(|b| serde_json::from_slice::<Value>(b).ok()).map_or(false, |m| m["weights"] == file);
            if same && opt.load_state(&names, &map, "opt").unwrap_or(false) {
                log(json!({"event": "resume", "optimizer_step": opt.t}));
            }
        }
    }
    log(json!({"event": "start", "params": params, "d_model": d_model, "n_layer": model.cfg.n_layer, "batch_rows": bs, "lr": peak_lr, "continuing": continuing, "budget_s": budget, "max_steps": opts.max_steps}));

    let mut rng = Rng::new(cfg.usize("train.seed", 0) as u64 ^ 0x5eed);
    let mut order: Vec<usize> = (0..train_rows.len()).collect();
    rng.shuffle(&mut order);
    let mut cursor = 0usize;
    let (mut step, mut tokens_seen, mut skipped_in_row) = (0usize, 0usize, 0usize);
    let mut ema: Option<f64> = None;
    let mut stopped_early = false;
    loop {
        if stop.load(Ordering::Relaxed) {
            stopped_early = true;
            break;
        }
        let elapsed = t_start.elapsed().as_secs_f64();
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
        let lr = cosine_lr(peak_lr, min_ratio, warmup, step, frac);
        let (loss, grads, info) = model.loss_and_grads(&batch, dropout, Some(&mut rng)).context("forward/backward failed")?;
        let nll = if info.n > 0 { info.nll_sum / info.n as f64 } else { loss };
        let si = opt.step(&mut model.p, &grads, lr, Some(clip));
        if !si.applied {
            skipped_in_row += 1;
            log(json!({"event": "skipped_step", "step": step, "why": "non-finite gradient"}));
            if skipped_in_row > max_skipped {
                bail!("{skipped_in_row} steps in a row had non-finite gradients: training diverged (try a lower train.lr)");
            }
            continue;
        }
        skipped_in_row = 0;
        step += 1;
        tokens_seen += info.n;
        ema = Some(ema.map_or(nll, |e| 0.95 * e + 0.05 * nll));
        if step % log_every == 0 {
            log(json!({"event": "step", "step": step, "loss": nll, "ema": ema, "lr": lr, "grad_norm": si.grad_norm, "tokens": tokens_seen, "seconds": t_start.elapsed().as_secs_f64()}));
        }
        if step % eval_every == 0 {
            if let Some(v) = eval_rows(&model, &val_rows, ctx, eval_rows_n) {
                log(json!({"event": "eval", "step": step, "val_loss": v}));
            }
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
    let meta = json!({"kind": "train", "step": step, "val_loss": val_loss, "train_loss": ema, "tokens_seen": tokens_seen, "corpus_tokens": train_tokens, "tokenizer": tok.fingerprint(), "seconds": t_start.elapsed().as_secs_f64(), "continued_from": resumed_from});
    model.save(&path, &meta)?;
    let mut state = opt.state_arrays(&names, "opt");
    state.push(("__meta__".to_string(), Npy::u8(serde_json::to_vec(&json!({"weights": path.file_name().map(|f| f.to_string_lossy().into_owned()), "step": step}))?)));
    let _ = npz::save_npz(&layout.train_state(), &state);
    if promoted {
        layout.set_current(&path, json!({"step": step, "val_loss": val_loss, "kind": "train", "params": params}))?;
    }
    layout.prune("train", cfg.usize("train.keep_checkpoints", 3));
    log(json!({"event": "end", "steps": step, "val_loss": val_loss, "live_val_loss": live_val, "promoted": promoted, "weights": path.file_name().map(|f| f.to_string_lossy().into_owned()), "stopped_early": stopped_early, "timestamp": timestamp()}));
    Ok(TrainSummary { steps: step, train_loss: ema.unwrap_or(f64::NAN), val_loss, live_val_loss: live_val, promoted, weights: path, seconds: t_start.elapsed().as_secs_f64(), params, corpus_tokens: train_tokens, stopped_early, config: model.cfg.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_size_follows_the_amount_of_data() {
        let cfg = Config::new(std::path::Path::new("."));
        let (small, _) = derive_model_config(&cfg, 1100, 128, 200_000).unwrap();
        let (big, _) = derive_model_config(&cfg, 1100, 128, 200_000_000).unwrap();
        assert!(count_params(&big).1 > 20 * count_params(&small).1);
        assert!(small.n_layer >= 2 && small.d_model % small.n_head == 0 && (small.d_model / small.n_head) % 2 == 0);
        let mut pinned = Config::new(std::path::Path::new("."));
        pinned.set("model.d_model", "96");
        pinned.set("model.n_layer", "3");
        pinned.set("model.n_head", "3");
        let (p, _) = derive_model_config(&pinned, 500, 64, 1_000_000).unwrap();
        assert_eq!((p.d_model, p.n_layer, p.n_head), (96, 3, 3));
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
