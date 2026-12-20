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
use crate::pack::{
    category_id, category_name, is_primary_category, load_shards, make_batch, pack_with_cat,
    save_shards, windows_for, Row, SPLIT_VERSION,
};
use crate::records::load_corpus;
use anyhow::{bail, Context, Result};
use dreams_core::model::{count_params, GptConfig, Model};
use dreams_core::npz::{self, Npy};
use dreams_core::optim::{cosine_lr, AdamW};
use dreams_core::rng::Rng;
use dreams_core::tokenizer::{derive_vocab_size, ChatTemplate, Tokenizer, Window};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, Default)]
pub struct TrainOpts {
    pub minutes: Option<f64>,
    pub max_steps: Option<usize>,
    /// ignore the live model and the saved optimizer state; start from random weights
    pub fresh: bool,
    /// intentionally reset LR schedule back to peak on continuation
    pub reset_lr: bool,
    /// true when the caller explicitly passed `--lr <val>` (CLI or HTTP API)
    pub lr_override: bool,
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
    val_ema: Option<f64>,
    best_val_loss: Option<f64>,
    plateau_evals: usize,
    lr_scale: f64,
    clip_scale: f64,
    last_lr: Option<f64>,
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
            val_ema: v["val_ema"].as_f64(),
            best_val_loss: v["best_val_loss"].as_f64(),
            plateau_evals: v["plateau_evals"].as_u64().unwrap_or(0) as usize,
            lr_scale: v["lr_scale"].as_f64().unwrap_or(1.0),
            clip_scale: v["clip_scale"].as_f64().unwrap_or(1.0),
            last_lr: v["last_lr"].as_f64(),
            resumed_from: v["resumed_from"].as_str().map(|s| s.to_string()),
        })
    }
}

/// Global L2 norm of all gradient tensors (used for spike detection before applying AdamW).
fn grads_l2_norm(grads: &[Vec<f32>]) -> f64 {
    let mut sq = 0.0f64;
    for g in grads {
        for &v in g {
            if !v.is_finite() {
                return f64::NAN;
            }
            sq += (v as f64) * (v as f64);
        }
    }
    sq.sqrt()
}

/// Smooth continuation LR schedule: brief gentle warmup (2-5% of expected steps) up to `base_lr`,
/// followed by gentle cosine decay down to `base_lr * min_ratio`.
fn resume_lr(base_lr: f64, min_ratio: f64, warmup: usize, local_step: usize, frac: f64) -> f64 {
    let floor = base_lr * min_ratio.clamp(0.05, 1.0);
    if warmup > 0 && local_step < warmup {
        let start = base_lr * 0.5;
        let t = (local_step + 1) as f64 / warmup as f64;
        return start + (base_lr - start) * t;
    }
    let f = frac.clamp(0.0, 1.0);
    floor + 0.5 * (base_lr - floor) * (1.0 + (std::f64::consts::PI * f).cos())
}

/// Balanced category-mixing batch sampler so one large category cannot dominate consecutive steps.
struct StratifiedBatchSampler {
    buckets: Vec<Vec<usize>>,
    cursors: Vec<usize>,
    quotas: Vec<usize>,
    turn: usize,
    rng: Rng,
}

impl StratifiedBatchSampler {
    fn new(rows: &[Row], seed: u64) -> Self {
        let mut by_cat: BTreeMap<u8, Vec<usize>> = BTreeMap::new();
        for (i, r) in rows.iter().enumerate() {
            by_cat.entry(r.cat).or_default().push(i);
        }
        let mut rng = Rng::new(seed);
        let mut buckets = Vec::new();
        let mut cursors = Vec::new();
        let mut quotas = Vec::new();
        let min_len = by_cat.values().map(|v| v.len()).min().unwrap_or(1).max(1) as f64;
        for (_, mut idxs) in by_cat {
            rng.shuffle(&mut idxs);
            // sqrt-weighted quota capped to [1, 4] prevents huge categories from starving small ones while still seeing more of big corpora.
            let q = ((idxs.len() as f64 / min_len).sqrt().round() as usize).clamp(1, 4);
            buckets.push(idxs);
            cursors.push(0);
            quotas.push(q);
        }
        Self {
            buckets,
            cursors,
            quotas,
            turn: 0,
            rng,
        }
    }

    fn next_batch<'a>(&mut self, rows: &'a [Row], bs: usize) -> Vec<&'a Row> {
        let mut out = Vec::with_capacity(bs);
        let nb = self.buckets.len();
        if nb == 0 {
            return out;
        }
        while out.len() < bs {
            let b = self.turn % nb;
            self.turn = self.turn.wrapping_add(1);
            let take = self.quotas[b].min(bs - out.len());
            for _ in 0..take {
                if self.cursors[b] >= self.buckets[b].len() {
                    self.rng.shuffle(&mut self.buckets[b]);
                    self.cursors[b] = 0;
                }
                let row_idx = self.buckets[b][self.cursors[b]];
                self.cursors[b] += 1;
                out.push(&rows[row_idx]);
            }
        }
        out
    }
}

/// Stratified validation result with per-category loss breakdown and primary-language weighted loss.
#[derive(Clone, Debug)]
pub struct EvalReport {
    pub primary_loss: Option<f64>,
    pub overall_loss: Option<f64>,
    pub by_category: BTreeMap<String, f64>,
    pub tokens_by_category: BTreeMap<String, usize>,
    pub rows_evaluated: usize,
}

/// Write the run checkpoint: the weights (ordinary checkpoint format, bookkeeping under `meta.run`) and, next to them, the optimizer state.
/// Both writes are atomic; the optimizer file records the step so a pair that does not belong together is recognised and not used.
fn save_run_checkpoint(
    layout: &Layout,
    model: &Model,
    opt: &AdamW,
    names: &[String],
    run: &Value,
) -> Result<()> {
    model.save(
        &layout.run_checkpoint(),
        &json!({"kind": "run", "run": run}),
    )?;
    let mut state = opt.state_arrays(names, "opt");
    state.push((
        "__meta__".to_string(),
        Npy::u8(serde_json::to_vec(&json!({"step": run["step"]}))?),
    ));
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
                    total_kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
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
pub fn derive_model_config(
    cfg: &Config,
    vocab: usize,
    ctx: usize,
    tokens: usize,
) -> Result<(GptConfig, String)> {
    let head_dim = cfg.usize("model.head_dim", 32).max(2) & !1;
    let aspect = cfg.f64("model.aspect_ratio", 72.0);
    let ffn_mult = cfg.f64("model.ffn_mult", 2.6667);
    let raw_target = (tokens as f64 / 20.0).max(2.0e5);
    let (_, avail_mb) = system_ram_mb();
    // Compute-aware autoscaling: scale freely from corpus size unless user pins `model.target_params` (no artificial param caps).
    let target = cfg.opt_f64("model.target_params").unwrap_or(raw_target);
    // per layer ~ (4 + 3*ffn_mult) d^2 with d = aspect * L  =>  total ~ (4 + 3*ffn_mult) * aspect^2 * L^3
    let n_layer = cfg.opt_usize("model.n_layer").unwrap_or_else(|| {
        ((target / ((4.0 + 3.0 * ffn_mult) * aspect * aspect))
            .cbrt()
            .round() as usize)
            .max(2)
    });
    let d_model = cfg.opt_usize("model.d_model").unwrap_or_else(|| {
        (((aspect * n_layer as f64) / head_dim as f64).round() as usize).max(2) * head_dim
    });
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

/// Fast directory metadata signature (`files:bytes:newest_mtime_ns`) so `train` and `eval` reuse `cache/shards` without scanning corpus text.
fn data_dir_sig(dir: &Path, cfg: &Config) -> String {
    fn walk(p: &Path, count: &mut u64, bytes: &mut u64, max_mtime: &mut u128) {
        let Ok(rd) = std::fs::read_dir(p) else { return };
        for e in rd.flatten() {
            let ep = e.path();
            if ep.is_dir() {
                walk(&ep, count, bytes, max_mtime);
            } else if let Ok(md) = e.metadata() {
                *count += 1;
                *bytes = bytes.saturating_add(md.len());
                if let Ok(mt) = md.modified() {
                    if let Ok(dur) = mt.duration_since(std::time::UNIX_EPOCH) {
                        *max_mtime = (*max_mtime).max(dur.as_nanos());
                    }
                }
            }
        }
    }
    let (mut count, mut bytes, mut max_mtime) = (0u64, 0u64, 0u128);
    walk(dir, &mut count, &mut bytes, &mut max_mtime);
    format!(
        "{SPLIT_VERSION}:{count}:{bytes}:{max_mtime}:{}:{}:{}:{}",
        cfg.bool("data.include_media_blobs", false),
        cfg.usize("data.text_chunk_chars", 4000),
        cfg.f64("data.val_fraction", 0.02),
        cfg.usize("data.val_min_docs", 20)
    )
}

/// Tokenize records in parallel, pack **within** each modality category so rows preserve exact category tags,
/// then deterministically interleave/shuffle rows across all categories.
fn to_rows_stratified(
    recs: &[(&crate::records::Record, &str)],
    tpl: &ChatTemplate,
    default_system: Option<&str>,
    ctx: usize,
    seed: u64,
) -> (Vec<Row>, usize, BTreeMap<String, usize>) {
    let per_rec: Vec<(u8, Vec<Window>)> = recs
        .par_iter()
        .map(|(r, cat)| {
            (
                category_id(cat),
                windows_for(r, tpl, default_system, ctx + 1),
            )
        })
        .collect();
    let mut wins_by_cat: BTreeMap<u8, Vec<Window>> = BTreeMap::new();
    let mut toks = 0usize;
    for (cid, mut wins) in per_rec {
        toks += wins.iter().map(|w| w.0.len()).sum::<usize>();
        wins_by_cat.entry(cid).or_default().append(&mut wins);
    }
    let mut rows_by_cat: BTreeMap<u8, Vec<Row>> = BTreeMap::new();
    let mut cat_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_rows = 0usize;
    for (cid, wins) in wins_by_cat {
        let mut r = pack_with_cat(&wins, ctx, tpl.pad_id, cid);
        let mut crng = Rng::new(seed ^ ((cid as u64 + 1) * 0x9E37_79B9_7F4A_7C15));
        crng.shuffle(&mut r);
        cat_counts.insert(category_name(cid).to_string(), r.len());
        total_rows += r.len();
        rows_by_cat.insert(cid, r);
    }
    // Round-robin interleave across categories so head slices and checkpoints see every category proportionally.
    let mut out = Vec::with_capacity(total_rows);
    let mut active: Vec<Vec<Row>> = rows_by_cat.into_values().collect();
    let mut progressed = true;
    while progressed {
        progressed = false;
        for bucket in &mut active {
            if let Some(row) = bucket.pop() {
                out.push(row);
                progressed = true;
            }
        }
    }
    let mut rng = Rng::new(seed ^ 0x51A7_1F1E_u64);
    rng.shuffle(&mut out);
    (out, toks, cat_counts)
}

#[allow(clippy::type_complexity)]
fn try_load_cached_shards(
    layout: &Layout,
    dir_sig: &str,
    tok_fp: &str,
    ctx: usize,
) -> Option<(Vec<Row>, usize, Vec<Row>, usize, Value)> {
    let manifest_path = layout.shards_dir().join("manifest.json");
    let m = dreams_core::fsx::read_json(&manifest_path).ok()?;
    if m["split_version"].as_str() != Some(SPLIT_VERSION)
        || m["dir_sig"].as_str() != Some(dir_sig)
        || m["tok"].as_str() != Some(tok_fp)
        || m["ctx"].as_u64() != Some(ctx as u64)
    {
        return None;
    }
    let corpus_sig = m["corpus_sig"].as_str()?;
    let (train_toks, tr) = load_shards(&layout.shards_dir().join("train_rows.bin"), corpus_sig)
        .ok()
        .flatten()?;
    let (val_toks, va) = load_shards(&layout.shards_dir().join("val_rows.bin"), corpus_sig)
        .ok()
        .flatten()?;
    if tr.is_empty() {
        return None;
    }
    Some((tr, train_toks, va, val_toks, m))
}

/// Select a deterministic category-balanced subset of up to `max_rows` validation rows.
fn stratified_eval_indices(rows: &[Row], max_rows: usize) -> Vec<usize> {
    if rows.len() <= max_rows {
        return (0..rows.len()).collect();
    }
    let mut by_cat: BTreeMap<u8, Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        by_cat.entry(r.cat).or_default().push(i);
    }
    let mut chosen = Vec::with_capacity(max_rows);
    let mut taken: BTreeMap<u8, usize> = BTreeMap::new();
    let total = rows.len() as f64;
    // Proportional allocation with floor of at least 1 row per present category (up to max_rows).
    for (&cid, idxs) in &by_cat {
        let share = ((idxs.len() as f64 / total) * max_rows as f64).round() as usize;
        let want = share.max(1).min(idxs.len()).min(max_rows - chosen.len());
        chosen.extend_from_slice(&idxs[..want]);
        taken.insert(cid, want);
        if chosen.len() >= max_rows {
            break;
        }
    }
    // Fill any remaining slots round-robin across categories with spare rows.
    let mut progressed = true;
    while chosen.len() < max_rows && progressed {
        progressed = false;
        for (&cid, idxs) in &by_cat {
            if chosen.len() >= max_rows {
                break;
            }
            let cur = taken.get(&cid).copied().unwrap_or(0);
            if cur < idxs.len() {
                chosen.push(idxs[cur]);
                taken.insert(cid, cur + 1);
                progressed = true;
            }
        }
    }
    chosen
}

/// Compute stratified per-category validation loss and primary-language weighted `val_loss`.
pub fn eval_stratified(model: &Model, rows: &[Row], t: usize, max_rows: usize) -> EvalReport {
    let idxs = stratified_eval_indices(rows, max_rows);
    let mut by_cat_rows: BTreeMap<u8, Vec<&Row>> = BTreeMap::new();
    for &i in &idxs {
        by_cat_rows.entry(rows[i].cat).or_default().push(&rows[i]);
    }
    let mut by_category: BTreeMap<String, f64> = BTreeMap::new();
    let mut tokens_by_category: BTreeMap<String, usize> = BTreeMap::new();
    let (mut prim_sum, mut prim_n) = (0.0f64, 0usize);
    let (mut all_sum, mut all_n) = (0.0f64, 0usize);

    for (cid, crows) in by_cat_rows {
        let (sum, n): (f64, usize) = crows
            .par_chunks(8)
            .filter_map(|chunk| {
                let b = make_batch(chunk, t, false)?;
                model.eval_nll(&b).ok()
            })
            .reduce(|| (0.0, 0), |(sa, na), (sb, nb)| (sa + sb, na + nb));
        if n > 0 {
            let cname = category_name(cid).to_string();
            by_category.insert(cname.clone(), sum / n as f64);
            tokens_by_category.insert(cname, n);
            all_sum += sum;
            all_n += n;
            if is_primary_category(cid) {
                prim_sum += sum;
                prim_n += n;
            }
        }
    }
    let overall_loss = (all_n > 0).then(|| all_sum / all_n as f64);
    let primary_loss = if prim_n > 0 {
        Some(prim_sum / prim_n as f64)
    } else {
        overall_loss
    };
    EvalReport {
        primary_loss,
        overall_loss,
        by_category,
        tokens_by_category,
        rows_evaluated: idxs.len(),
    }
}

/// Mean NLL per target token over a deterministic stratified subset of up to `max_rows` rows.
pub fn eval_rows(model: &Model, rows: &[Row], t: usize, max_rows: usize) -> Option<f64> {
    eval_stratified(model, rows, t, max_rows).primary_loss
}

/// Score the LIVE model on the held-out part of the data folder without training anything. The split is the trainer's own (by content hash), so
/// these are the documents every run holds out. `val_loss` is the mean negative log-likelihood per target token (`perplexity` is its exponential);
/// `train_loss` is the same measure on a sample of training rows, so a large gap between the two is overfitting. Both use the live model's own
/// tokenizer and window size.
pub fn evaluate(cfg: &Config) -> Result<Value> {
    let layout = Layout::new(cfg);
    let Some(weights) = layout.current_weights() else {
        bail!("there is no trained model yet: run `dreams chat train`")
    };
    let (model, _meta) = Model::load(&weights)?;
    let tok_path = layout.tokenizer_path();
    if !tok_path.exists() {
        bail!(
            "{} is missing, so the data cannot be tokenised the way the model expects",
            tok_path.display()
        );
    }
    let tok = Arc::new(Tokenizer::load(&tok_path)?);
    if tok.vocab_size() != model.cfg.vocab {
        bail!(
            "the tokenizer has vocab {} but the live model has {}: they do not belong together",
            tok.vocab_size(),
            model.cfg.vocab
        );
    }
    let ctx = model.cfg.ctx;
    let dir_sig = data_dir_sig(&layout.data, cfg);
    let max_rows = (cfg.opt_usize("train.eval_tokens").unwrap_or(16_384) / ctx).max(8);
    if let Some((train_rows, train_tokens, val_rows, val_tokens, m)) =
        try_load_cached_shards(&layout, &dir_sig, &tok.fingerprint(), ctx)
    {
        let vr = eval_stratified(&model, &val_rows, ctx, max_rows);
        let tr = eval_stratified(&model, &train_rows, ctx, max_rows);
        let val_loss = vr.primary_loss;
        let train_loss = tr.primary_loss;
        return Ok(json!({
            "weights": weights.file_name().map(|f| f.to_string_lossy().into_owned()), "params": model.num_params(), "ctx": ctx,
            "split_version": SPLIT_VERSION,
            "records": m["records"], "val_records": m["val_records"], "val_rows": val_rows.len(), "val_tokens": val_tokens, "train_tokens": train_tokens,
            "val_loss": val_loss, "val_loss_overall": vr.overall_loss, "val_loss_by_category": vr.by_category, "perplexity": val_loss.map(f64::exp),
            "train_loss": train_loss, "train_loss_by_category": tr.by_category, "train_perplexity": train_loss.map(f64::exp),
        }));
    }
    let tpl = ChatTemplate::new(tok.clone(), &cfg.template())?;
    let corpus = load_corpus(&layout.data, cfg)?;
    if corpus.records.is_empty() {
        bail!("no data found in {}", layout.data.display());
    }
    let default_system = cfg.system_prompt();
    let (train_recs, val_recs) = corpus.split_stratified(
        cfg.f64("data.val_fraction", 0.02),
        cfg.usize("data.val_min_docs", 20),
    );
    let (train_rows, train_tokens, _) = to_rows_stratified(
        &train_recs,
        &tpl,
        default_system.as_deref(),
        ctx,
        0x7A11_0001,
    );
    let (val_rows, val_tokens, _) =
        to_rows_stratified(&val_recs, &tpl, default_system.as_deref(), ctx, 0xBA11_0002);
    let vr = eval_stratified(&model, &val_rows, ctx, max_rows);
    let tr = eval_stratified(&model, &train_rows, ctx, max_rows);
    let val_loss = vr.primary_loss;
    let train_loss = tr.primary_loss;
    Ok(json!({
        "weights": weights.file_name().map(|f| f.to_string_lossy().into_owned()), "params": model.num_params(), "ctx": ctx,
        "split_version": SPLIT_VERSION,
        "records": corpus.records.len(), "val_records": val_recs.len(), "val_rows": val_rows.len(), "val_tokens": val_tokens, "train_tokens": train_tokens,
        "val_loss": val_loss, "val_loss_overall": vr.overall_loss, "val_loss_by_category": vr.by_category, "perplexity": val_loss.map(f64::exp),
        "train_loss": train_loss, "train_loss_by_category": tr.by_category, "train_perplexity": train_loss.map(f64::exp),
    }))
}

fn texts_for_tokenizer(
    records: &[crate::records::Record],
    max_bytes: Option<usize>,
) -> Vec<String> {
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

pub fn train(
    cfg: &Config,
    opts: &TrainOpts,
    stop: &AtomicBool,
    on_log: &mut dyn FnMut(&Value),
) -> Result<TrainSummary> {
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
    let tcfg = cfg.template();
    let tok_path = layout.tokenizer_path();
    let dir_sig = data_dir_sig(&layout.data, cfg);

    // Fast path: if tokenizer + live/expected ctx + data/ directory signature already match cached shards, skip reading/parsing raw files.
    let cached_tok_opt = if tok_path.exists() && !opts.fresh {
        Tokenizer::load(&tok_path).ok()
    } else {
        None
    };
    let live_ctx_hint = if opts.fresh {
        None
    } else {
        layout
            .current_weights()
            .and_then(|p| Model::load(&p).ok())
            .map(|(m, _)| m.cfg.ctx)
    };
    let hint_ctx =
        live_ctx_hint.unwrap_or_else(|| cfg.opt_usize("model.ctx").unwrap_or(256).max(16));
    let fast_hit = cached_tok_opt.and_then(|tok| {
        try_load_cached_shards(&layout, &dir_sig, &tok.fingerprint(), hint_ctx).map(|s| (tok, s))
    });

    let (tok, tpl, train_rows, train_tokens, val_rows) = if let Some((
        tok,
        (tr, toks, va, _vtoks, m),
    )) = fast_hit
    {
        let tok = Arc::new(tok);
        let tpl = ChatTemplate::new(tok.clone(), &tcfg)?;
        log(
            json!({"event": "data", "files": m["files"], "records": m["records"], "chars": m["chars"], "cached": true}),
        );
        log(
            json!({"event": "shards_loaded", "train_rows": tr.len(), "val_rows": va.len(), "train_tokens": toks}),
        );
        (tok, tpl, tr, toks, va)
    } else {
        // ---- 1. data ----------------------------------------------------------------------------------------------------
        let corpus = load_corpus(&layout.data, cfg)?;
        for (f, why) in &corpus.skipped {
            log(json!({"event": "skipped", "file": f, "why": why}));
        }
        if corpus.records.is_empty() {
            bail!("no training data found in {}: put .jsonl / .json / .txt / .md files there (see the README for the accepted shapes)", layout.data.display());
        }
        log(
            json!({"event": "data", "files": corpus.files, "records": corpus.records.len(), "chars": corpus.total_chars(), "duplicates_dropped": corpus.duplicates}),
        );

        // ---- 2. tokenizer -----------------------------------------------------------------------------------------------
        let tok = if tok_path.exists() && !opts.fresh {
            Tokenizer::load(&tok_path)?
        } else {
            if opts.fresh && tok_path.exists() {
                let backup = tok_path.with_extension(format!("json.bak-{}", timestamp()));
                if std::fs::copy(&tok_path, &backup).is_ok() {
                    log(
                        json!({"event": "warning", "msg": format!("--fresh: the previous tokenizer was kept as {}", backup.display())}),
                    );
                }
            }
            let specials = tcfg.special_tokens();
            let sample_cap = cfg
                .opt_f64("tokenizer.train_sample_mb")
                .map(|mb| (mb * 1e6) as usize);
            let sample = texts_for_tokenizer(&corpus.records, sample_cap);
            let bytes: usize = sample.iter().map(|s| s.len()).sum();
            let (auto_vocab, why) = derive_vocab_size(bytes, specials.len());
            let vocab = cfg.opt_usize("tokenizer.vocab_size").unwrap_or(auto_vocab);
            log(json!({"event": "tokenizer", "vocab": vocab, "why": why}));
            let tok = Tokenizer::train(
                sample.iter(),
                vocab,
                &specials,
                cfg.usize("tokenizer.min_frequency", 2),
                cfg.usize("tokenizer.max_piece_bytes", 64),
                &mut |_, _| {},
            )?;
            tok.save(&tok_path)?;
            tok
        };
        let tok = Arc::new(tok);
        let tpl = ChatTemplate::new(tok.clone(), &tcfg)?;
        let default_system = cfg.system_prompt();
        let (train_recs, val_recs) = corpus.split_stratified(
            cfg.f64("data.val_fraction", 0.02),
            cfg.usize("data.val_min_docs", 20),
        );
        let corpus_sig = format!(
            "{SPLIT_VERSION}:{}:{}:{}:{}",
            tok.fingerprint(),
            hint_ctx,
            train_recs.len(),
            corpus.total_chars()
        );
        let train_shard_path = layout.shards_dir().join("train_rows.bin");
        let val_shard_path = layout.shards_dir().join("val_rows.bin");
        let (tr, toks, va, tr_cats, va_cats) = match (
            load_shards(&train_shard_path, &corpus_sig).ok().flatten(),
            load_shards(&val_shard_path, &corpus_sig).ok().flatten(),
        ) {
            (Some((toks, tr)), Some((_, va))) if !tr.is_empty() => {
                log(
                    json!({"event": "shards_loaded", "train_rows": tr.len(), "val_rows": va.len(), "train_tokens": toks, "split_version": SPLIT_VERSION}),
                );
                let mut tc: BTreeMap<String, usize> = BTreeMap::new();
                for r in &tr {
                    *tc.entry(category_name(r.cat).to_string()).or_insert(0) += 1;
                }
                let mut vc: BTreeMap<String, usize> = BTreeMap::new();
                for r in &va {
                    *vc.entry(category_name(r.cat).to_string()).or_insert(0) += 1;
                }
                (tr, toks, va, tc, vc)
            }
            _ => {
                let (tr, toks, tr_cats) = to_rows_stratified(
                    &train_recs,
                    &tpl,
                    default_system.as_deref(),
                    hint_ctx,
                    0x7A11_0001,
                );
                let (va, vtoks, va_cats) = to_rows_stratified(
                    &val_recs,
                    &tpl,
                    default_system.as_deref(),
                    hint_ctx,
                    0xBA11_0002,
                );
                let _ = save_shards(&train_shard_path, &corpus_sig, toks, &tr);
                let _ = save_shards(&val_shard_path, &corpus_sig, vtoks, &va);
                log(
                    json!({"event": "shards_built", "split_version": SPLIT_VERSION, "train_rows": tr.len(), "val_rows": va.len(), "train_tokens": toks, "train_categories": tr_cats, "val_categories": va_cats}),
                );
                (tr, toks, va, tr_cats, va_cats)
            }
        };
        let _ = dreams_core::fsx::write_json(
            &layout.shards_dir().join("manifest.json"),
            &json!({
                "split_version": SPLIT_VERSION,
                "dir_sig": dir_sig,
                "tok": tok.fingerprint(),
                "ctx": hint_ctx,
                "corpus_sig": corpus_sig,
                "files": corpus.files,
                "records": corpus.records.len(),
                "val_records": val_recs.len(),
                "chars": corpus.total_chars(),
                "train_categories": tr_cats,
                "val_categories": va_cats
            }),
            true,
        );
        (tok, tpl, tr, toks, va)
    };
    let _ = tpl;

    // ---- 3. model ---------------------------------------------------------------------------------------------------
    if opts.fresh {
        // starting over must not be able to destroy a good model: keep the live weights under a name no pruning touches, drop a half-finished run
        if let Some(p) = layout.current_weights() {
            let backup = layout
                .weights_dir()
                .join(format!("backup-{}.npz", timestamp()));
            if std::fs::copy(&p, &backup).is_ok() {
                log(
                    json!({"event": "warning", "msg": format!("--fresh: the live model was copied to {} before starting over", backup.display())}),
                );
            }
        }
        remove_run_checkpoint(&layout);
    }
    // an earlier run that was cut short (crash, kill, lost connection) left a run checkpoint: pick it up where it stopped
    let mut interrupted: Option<(Model, RunState)> = None;
    if !opts.fresh && layout.run_checkpoint().exists() {
        match Model::load(&layout.run_checkpoint()) {
            Ok((m, meta)) => {
                let same_tok = meta["run"]["tokenizer"].as_str()
                    == Some(tok.fingerprint().as_str())
                    && m.cfg.vocab == tok.vocab_size();
                match (same_tok, RunState::from_json(&meta["run"])) {
                    (true, Some(r)) => interrupted = Some((m, r)),
                    _ => log(
                        json!({"event": "warning", "msg": "an unfinished run was found but it does not match the current tokenizer; it is ignored (--fresh deletes it)"}),
                    ),
                }
            }
            Err(e) => log(
                json!({"event": "warning", "msg": format!("an unfinished run was found but could not be read ({e:#}); it is ignored")}),
            ),
        }
    }
    let live_path = if opts.fresh {
        None
    } else {
        layout.current_weights()
    };
    let mut resumed_from: Option<String> = None;
    let live_model: Option<Model> = match &live_path {
        Some(p) => match Model::load(p) {
            Ok((m, _)) => Some(m),
            Err(e) => {
                log(
                    json!({"event": "warning", "msg": format!("the live model could not be loaded ({e:#}); starting fresh")}),
                );
                None
            }
        },
        None => None,
    };
    let ctx = match (&interrupted, &live_model) {
        (Some((m, _)), _) => m.cfg.ctx,
        (None, Some(m)) => m.cfg.ctx,
        (None, None) => hint_ctx,
    };
    if train_rows.is_empty() {
        bail!("the data produced no trainable text (is every file empty or too short?)");
    }
    log(
        json!({"event": "rows", "train_rows": train_rows.len(), "val_rows": val_rows.len(), "train_tokens": train_tokens, "ctx": ctx}),
    );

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
    let scratch_peak_lr = cfg
        .opt_f64("train.lr")
        .unwrap_or_else(|| (3e-3 * (256.0 / d_model as f64).sqrt()).max(1e-4));
    let min_ratio = cfg.f64("train.min_lr_ratio", 0.1);
    let resume_min_ratio = cfg
        .f64("train.continual.min_lr_ratio", 0.5)
        .clamp(0.05, 1.0);
    let min_lr_floor = cfg.f64("train.min_lr", 1e-5).max(1e-7);
    let warmup = cfg.usize("train.warmup_steps", 20);
    let clip = cfg.f64("train.grad_clip", 1.0);
    let dropout = cfg.f64("train.dropout", 0.0) as f32;
    let (_, avail_mb) = system_ram_mb();
    // Bounded safely by available RAM and CPU step latency so training gets plenty of optimizer updates per minute.
    let auto_cap = (avail_mb.max(512) as usize * 4).clamp(ctx * 8, ctx * 16);
    let batch_tokens = cfg
        .opt_usize("train.batch_tokens")
        .unwrap_or_else(|| (train_tokens / 16).clamp(ctx * 4, auto_cap));
    let bs = (batch_tokens / ctx).max(1).min(train_rows.len());
    let eval_every = cfg.usize("train.eval_every", 50).max(1);
    let log_every = cfg.usize("train.log_every", 10).max(1);
    let eval_rows_n = (cfg.opt_usize("train.eval_tokens").unwrap_or(16_384) / ctx).max(8);
    let auto_tune = cfg.bool("train.auto_tune", true);
    let tuner_decay = cfg.f64("train.tuner.decay_factor", 0.5).clamp(0.1, 0.99);
    let tuner_patience = cfg.usize("train.tuner.patience", 3).max(1);
    let tuner_min_lr_scale = cfg.f64("train.tuner.min_lr_scale", 0.15).clamp(0.01, 1.0);
    let tuner_val_alpha = cfg.f64("train.tuner.val_ema_alpha", 0.35).clamp(0.05, 1.0);
    let tuner_min_delta = cfg.f64("train.tuner.min_delta", 0.002).max(0.0);
    let max_storage_bytes: u64 = std::env::var("DREAMS_MAX_STORAGE_BYTES")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or_else(|| {
            cfg.opt_usize("train.max_storage_mb")
                .map(|mb| mb as u64 * 1024 * 1024)
                .unwrap_or(dreams_omnivore::DEFAULT_MAX_STORAGE_BYTES)
        });
    let budget_root = {
        let p = &layout.workspace;
        let s = p.to_string_lossy().to_ascii_lowercase();
        if s.contains("isolation") {
            p.ancestors()
                .find(|a| {
                    a.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case("isolation"))
                })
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
    let mut opt = AdamW::new(
        &shapes,
        cfg.f64("train.beta1", 0.9),
        cfg.f64("train.beta2", 0.95),
        1e-8,
        cfg.f64("train.weight_decay", 0.1),
    );
    let mut saved_last_lr: Option<f64> = run.as_ref().and_then(|r| r.last_lr);
    let mut saved_lr_scale: Option<f64> = run.as_ref().map(|r| r.lr_scale);
    let mut saved_clip_scale: Option<f64> = run.as_ref().map(|r| r.clip_scale);
    let mut saved_ema: Option<f64> = run.as_ref().and_then(|r| r.ema);
    let mut saved_val_ema: Option<f64> = run.as_ref().and_then(|r| r.val_ema);
    let mut saved_best_val: Option<f64> = run.as_ref().and_then(|r| r.best_val_loss);
    let mut saved_plateau: Option<usize> = run.as_ref().map(|r| r.plateau_evals);
    let mut saved_global_step: Option<usize> = run.as_ref().map(|r| r.step);
    let mut optimizer_restored = false;

    if let Some(r) = &run {
        // the optimizer state of the interrupted run (only if it was saved at the same step as the weights)
        let restored = match npz::load_npz_map(&layout.run_checkpoint_opt()) {
            Ok(map) => {
                let same = map
                    .get("__meta__")
                    .and_then(|m| m.as_bytes())
                    .and_then(|b| serde_json::from_slice::<Value>(b).ok())
                    .is_some_and(|m| m["step"].as_u64() == Some(r.step as u64));
                same && opt.load_state(&names, &map, "opt").unwrap_or(false)
            }
            Err(_) => false,
        };
        optimizer_restored = restored;
        log(
            json!({"event": "resume", "interrupted_run": true, "step": r.step, "seconds_done": r.seconds_done, "optimizer_restored": restored, "last_lr": saved_last_lr, "lr_scale": saved_lr_scale}),
        );
    } else if let (true, Some(file), true) = (
        continuing && cfg.bool("train.resume", true),
        resumed_from.as_deref(),
        layout.train_state().exists(),
    ) {
        if let Ok(map) = npz::load_npz_map(&layout.train_state()) {
            let meta_opt = map
                .get("__meta__")
                .and_then(|m| m.as_bytes())
                .and_then(|b| serde_json::from_slice::<Value>(b).ok());
            if let Some(m) = meta_opt.filter(|m| m["weights"] == file) {
                if opt.load_state(&names, &map, "opt").unwrap_or(false) {
                    optimizer_restored = true;
                    saved_global_step = m["step"].as_u64().map(|x| x as usize);
                    saved_last_lr = m["last_lr"].as_f64();
                    saved_lr_scale = m["lr_scale"].as_f64();
                    saved_clip_scale = m["clip_scale"].as_f64();
                    saved_ema = m["ema"].as_f64();
                    saved_val_ema = m["val_ema"].as_f64();
                    saved_best_val = m["best_val_loss"].as_f64();
                    saved_plateau = m["plateau_evals"].as_u64().map(|x| x as usize);
                    log(
                        json!({"event": "resume", "optimizer_step": opt.t, "last_lr": saved_last_lr, "lr_scale": saved_lr_scale, "best_val_loss": saved_best_val, "val_ema": saved_val_ema}),
                    );
                }
            }
        }
    }

    // Decide LR schedule carefully: preserve saved LR on resume unless caller explicitly passed `--lr` or `--reset-lr`.
    let use_resume_schedule = continuing && !opts.fresh && !opts.reset_lr && !opts.lr_override;
    let peak_lr = if opts.lr_override {
        scratch_peak_lr
    } else if use_resume_schedule {
        if let Some(last_lr) = saved_last_lr.filter(|x| x.is_finite() && *x > 0.0) {
            last_lr.clamp(min_lr_floor, scratch_peak_lr * 0.5)
        } else {
            // Legacy checkpoint without saved `last_lr`: use a conservative continuation LR (never spike back to full peak).
            let cont_scale = cfg.f64("train.continual.lr_scale", 0.25).clamp(0.05, 1.0);
            (scratch_peak_lr * cont_scale).max(min_lr_floor)
        }
    } else if continuing {
        scratch_peak_lr * cfg.f64("train.continual.lr_scale", 0.5)
    } else {
        scratch_peak_lr
    };
    let est_total_steps = opts.max_steps.unwrap_or_else(|| {
        let b_s = budget.unwrap_or(180.0);
        ((b_s / 3.0).round() as usize).max(20)
    });
    let resume_warmup = ((est_total_steps as f64) * 0.04).round().clamp(2.0, 12.0) as usize;
    let lr_mode = if opts.lr_override {
        "override"
    } else if opts.reset_lr {
        "reset"
    } else if use_resume_schedule {
        "preserved"
    } else {
        "fresh"
    };
    // When preserving `last_lr` directly, start `lr_scale` at 1.0 so we don't double-apply previous decay!
    let mut lr_scale = if use_resume_schedule && saved_last_lr.is_some() {
        1.0
    } else if use_resume_schedule {
        saved_lr_scale.unwrap_or(1.0).clamp(tuner_min_lr_scale, 1.0)
    } else {
        1.0
    };
    let mut clip_scale = if use_resume_schedule {
        saved_clip_scale.unwrap_or(1.0).clamp(0.4, 1.0)
    } else {
        1.0
    };
    let base_global_step = if run.is_some() {
        0
    } else {
        saved_global_step.unwrap_or(0)
    };
    log(json!({
        "event": "start",
        "params": params,
        "d_model": d_model,
        "n_layer": model.cfg.n_layer,
        "ctx": ctx,
        "preset": preset,
        "batch_rows": bs,
        "batch_tokens": bs * ctx,
        "lr": peak_lr,
        "lr_mode": lr_mode,
        "lr_scale": lr_scale,
        "resume_warmup": if use_resume_schedule { resume_warmup } else { warmup },
        "continuing": continuing,
        "optimizer_restored": optimizer_restored,
        "base_step": base_global_step,
        "budget_s": budget,
        "max_steps": opts.max_steps,
        "train_tokens": train_tokens,
        "kv_bits": cfg.kv_bits(),
        "kv_strategy": cfg.kv_strategy(),
        "split_version": SPLIT_VERSION
    }));

    let mut rng = Rng::new(cfg.usize("train.seed", 0) as u64 ^ 0x5eed);
    let mut sampler =
        StratifiedBatchSampler::new(&train_rows, cfg.usize("train.seed", 0) as u64 ^ 0xBA7C_1234);
    let carried = run.as_ref().map_or(0.0, |r| r.seconds_done); // time an interrupted run had already used
    let (mut step, mut tokens_seen, mut skipped_in_row) = (
        run.as_ref().map_or(0, |r| r.step),
        run.as_ref().map_or(0, |r| r.tokens_seen),
        0usize,
    );
    let mut ema: Option<f64> = run.as_ref().and_then(|r| r.ema).or(saved_ema);
    let mut val_ema: Option<f64> = if use_resume_schedule {
        saved_val_ema
    } else {
        None
    };
    let mut best_val_loss: Option<f64> = if use_resume_schedule {
        saved_best_val
    } else {
        None
    };
    let mut plateau_evals = if use_resume_schedule {
        saved_plateau.unwrap_or(0)
    } else {
        0
    };
    let mut grad_norm_ema: Option<f64> = None;
    let mut last_lr = peak_lr;
    let grad_accum = cfg.usize("train.grad_accum", 1).max(1);
    let weight_ema_decay = cfg.f64("train.weight_ema_decay", 0.995).clamp(0.0, 0.9999);
    let mut ema_params: Option<Vec<Vec<f32>>> = (weight_ema_decay > 0.0).then(|| model.p.clone());
    let mut last_good_params: Option<Vec<Vec<f32>>> = Some(model.p.clone());
    let mut session_tokens = 0usize;
    let save_every_s = cfg.f64("train.save_every_minutes", 5.0) * 60.0;
    let save_every_steps = cfg.usize("train.save_every_steps", 0);
    let mut last_save = carried;
    let mut stopped_early = false;
    let mut last_tuner_action: Option<String> = None;
    let mut last_tuner_reason: Option<String> = None;
    let mut last_val_by_cat: BTreeMap<String, f64> = BTreeMap::new();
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
        let rows = sampler.next_batch(&train_rows, bs);
        let Some(first_batch) = make_batch(&rows, ctx, true) else {
            continue;
        };
        let eff_base = (peak_lr * lr_scale).max(min_lr_floor);
        let lr = if use_resume_schedule {
            resume_lr(eff_base, resume_min_ratio, resume_warmup, step, frac)
        } else {
            cosine_lr(eff_base, min_ratio, warmup, step, frac)
        };
        let eff_clip = (clip * clip_scale).max(0.25);
        let mut accum_grads: Option<Vec<Vec<f32>>> = None;
        let mut nll_sum = 0.0f64;
        let mut n_tok_acc = 0usize;
        let mut micro_ok = 0usize;
        let mut first_opt = Some(first_batch);
        for _ in 0..grad_accum {
            let m_batch = if let Some(fb) = first_opt.take() {
                fb
            } else {
                let m_rows = sampler.next_batch(&train_rows, bs);
                let Some(mb) = make_batch(&m_rows, ctx, true) else {
                    continue;
                };
                mb
            };
            let (m_loss, m_grads, m_info) = model
                .loss_and_grads(&m_batch, dropout, Some(&mut rng))
                .context("forward/backward failed")?;
            nll_sum += if m_info.n > 0 { m_info.nll_sum } else { m_loss };
            n_tok_acc += m_info.n.max(1);
            micro_ok += 1;
            match &mut accum_grads {
                None => accum_grads = Some(m_grads),
                Some(acc) => {
                    for (a, g) in acc.iter_mut().zip(&m_grads) {
                        for (av, &gv) in a.iter_mut().zip(g) {
                            *av += gv;
                        }
                    }
                }
            }
        }
        let Some(mut grads) = accum_grads else {
            continue;
        };
        if micro_ok > 1 {
            let inv_m = 1.0 / (micro_ok as f32);
            for g in &mut grads {
                for v in g.iter_mut() {
                    *v *= inv_m;
                }
            }
        }
        let nll = nll_sum / n_tok_acc.max(1) as f64;
        let info_n = n_tok_acc;
        let raw_gnorm = grads_l2_norm(&grads);
        if !raw_gnorm.is_finite() {
            skipped_in_row += 1;
            if auto_tune {
                let prev = lr_scale;
                lr_scale = (lr_scale * tuner_decay).max(tuner_min_lr_scale);
                clip_scale = (clip_scale * 0.85).max(0.4);
                let reason = format!(
                    "non-finite gradient; lr_scale {prev:.3}->{lr_scale:.3}, clip={eff_clip:.2}"
                );
                last_tuner_action = Some(format!(
                    "non_finite_backoff(lr_scale={lr_scale:.3},clip={eff_clip:.2})"
                ));
                last_tuner_reason = Some(reason);
            }
            log(
                json!({"event": "skipped_step", "step": step, "why": "non-finite gradient", "tuner_action": last_tuner_action, "tuner_reason": last_tuner_reason}),
            );
            if skipped_in_row > max_skipped {
                bail!("{skipped_in_row} steps in a row had non-finite gradients: training diverged (try a lower train.lr)");
            }
            continue;
        }
        // Destructive gradient-spike protection (stricter right after resuming).
        let on_resume_start = use_resume_schedule && step < resume_warmup.max(10);
        let ref_norm = grad_norm_ema.unwrap_or(eff_clip).max(eff_clip);
        let skip_mult = if on_resume_start { 12.0 } else { 25.0 };
        let damp_mult = if on_resume_start { 5.0 } else { 8.0 };
        if auto_tune && grad_norm_ema.is_some() && raw_gnorm > ref_norm * skip_mult {
            skipped_in_row += 1;
            let prev = lr_scale;
            lr_scale = (lr_scale * 0.75).max(tuner_min_lr_scale);
            clip_scale = (clip_scale * 0.9).max(0.4);
            let action = format!("grad_spike_skip(norm={raw_gnorm:.2},lr_scale={lr_scale:.3})");
            let reason = format!("skipped abnormal grad spike |g|={raw_gnorm:.2} > {skip_mult:.0}x ref={ref_norm:.2}; lr_scale {prev:.3}->{lr_scale:.3}");
            last_tuner_action = Some(action.clone());
            last_tuner_reason = Some(reason.clone());
            log(
                json!({"event": "skipped_step", "step": step, "why": "abnormal gradient spike", "grad_norm": raw_gnorm, "ref_norm": ref_norm, "tuner_action": action, "tuner_reason": reason}),
            );
            if skipped_in_row > max_skipped {
                bail!("{skipped_in_row} steps in a row were skipped for gradient spikes: training diverged (try a lower --lr)");
            }
            continue;
        }
        if auto_tune && step > 10 && ema.is_some_and(|e| nll > e * 3.0 && nll.is_finite()) {
            skipped_in_row += 1;
            if let Some(good) = &last_good_params {
                model.p = good.clone();
            }
            let prev = lr_scale;
            lr_scale = (lr_scale * 0.5).max(tuner_min_lr_scale);
            let action = format!("loss_spike_rollback(nll={nll:.2},lr_scale={lr_scale:.3})");
            let reason = format!("loss spike nll={nll:.2} > 3x ema; rolled back weights and scaled lr {prev:.3}->{lr_scale:.3}");
            last_tuner_action = Some(action.clone());
            last_tuner_reason = Some(reason.clone());
            log(
                json!({"event": "skipped_step", "step": step, "why": "loss spike rollback", "loss": nll, "tuner_action": action, "tuner_reason": reason}),
            );
            if skipped_in_row > max_skipped {
                bail!("{skipped_in_row} steps in a row were skipped for loss spikes");
            }
            continue;
        }
        let si = opt.step(&mut model.p, &grads, lr, Some(eff_clip));
        if !si.applied {
            skipped_in_row += 1;
            if auto_tune {
                let prev = lr_scale;
                lr_scale = (lr_scale * tuner_decay).max(tuner_min_lr_scale);
                clip_scale = (clip_scale * 0.85).max(0.4);
                last_tuner_action = Some(format!(
                    "non_finite_backoff(lr_scale={lr_scale:.3},clip={eff_clip:.2})"
                ));
                last_tuner_reason = Some(format!(
                    "optimizer refused non-finite update; lr_scale {prev:.3}->{lr_scale:.3}"
                ));
            }
            log(
                json!({"event": "skipped_step", "step": step, "why": "non-finite gradient", "tuner_action": last_tuner_action, "tuner_reason": last_tuner_reason}),
            );
            if skipped_in_row > max_skipped {
                bail!("{skipped_in_row} steps in a row had non-finite gradients: training diverged (try a lower train.lr)");
            }
            continue;
        }
        if auto_tune && grad_norm_ema.is_some() && raw_gnorm > ref_norm * damp_mult && step > 0 {
            let prev = lr_scale;
            lr_scale = (lr_scale * 0.85).max(tuner_min_lr_scale);
            clip_scale = (clip_scale * 0.92).max(0.4);
            last_tuner_action = Some(format!(
                "grad_spike_damp(norm={raw_gnorm:.2},lr_scale={lr_scale:.3})"
            ));
            last_tuner_reason = Some(format!("damped grad spike |g|={raw_gnorm:.2} > {damp_mult:.0}x ref={ref_norm:.2}; lr_scale {prev:.3}->{lr_scale:.3}"));
        }
        skipped_in_row = 0;
        step += 1;
        last_lr = lr;
        tokens_seen += info_n;
        session_tokens += info_n;
        if let Some(ep) = &mut ema_params {
            let eff_d = weight_ema_decay.min((1.0 + step as f64) / (10.0 + step as f64)) as f32;
            let one_m = 1.0 - eff_d;
            for (ea, wa) in ep.iter_mut().zip(&model.p) {
                for (ev, &wv) in ea.iter_mut().zip(wa) {
                    *ev = eff_d * *ev + one_m * wv;
                }
            }
        }
        ema = Some(ema.map_or(nll, |e| 0.95 * e + 0.05 * nll));
        grad_norm_ema = Some(grad_norm_ema.map_or(si.grad_norm, |g| 0.9 * g + 0.1 * si.grad_norm));
        if step % log_every == 0 {
            let session_s = t_loop.elapsed().as_secs_f64();
            let total_s = carried + session_s;
            let eta = (frac > 0.0).then(|| (total_s / frac - total_s).max(0.0));
            log(json!({
                "event": "step",
                "step": step,
                "global_step": base_global_step + step,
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
                "tuner_action": last_tuner_action.take(),
                "tuner_reason": last_tuner_reason.take()
            }));
        }
        if step % eval_every == 0 {
            let er = eval_stratified(&model, &val_rows, ctx, eval_rows_n);
            if let Some(v) = er.primary_loss {
                last_val_by_cat = er.by_category.clone();
                let smoothed = val_ema.map_or(v, |prev| {
                    tuner_val_alpha * v + (1.0 - tuner_val_alpha) * prev
                });
                val_ema = Some(smoothed);
                let mut tuner_note: Option<String> = None;
                let mut tuner_reason: Option<String> = None;
                if auto_tune {
                    let improved = best_val_loss.is_none_or(|b| smoothed < b - tuner_min_delta);
                    if improved {
                        best_val_loss = Some(smoothed);
                        plateau_evals = 0;
                        last_good_params = Some(model.p.clone());
                    } else {
                        plateau_evals += 1;
                        if plateau_evals >= tuner_patience && lr_scale > tuner_min_lr_scale + 1e-6 {
                            let prev = lr_scale;
                            lr_scale = (lr_scale * tuner_decay).max(tuner_min_lr_scale);
                            plateau_evals = 0;
                            tuner_note = Some(format!("plateau_lr_decay(lr_scale={lr_scale:.3})"));
                            tuner_reason = Some(format!(
                                "val_ema={smoothed:.4} did not beat best={:.4} for {tuner_patience} evals (delta<{tuner_min_delta:.4}); decayed lr_scale {prev:.3}->{lr_scale:.3}",
                                best_val_loss.unwrap_or(smoothed)
                            ));
                        }
                    }
                }
                log(json!({
                    "event": "eval",
                    "step": step,
                    "global_step": base_global_step + step,
                    "val_loss": v,
                    "val_ema": smoothed,
                    "val_loss_overall": er.overall_loss,
                    "val_loss_by_category": er.by_category,
                    "best_val_loss": best_val_loss,
                    "plateau_evals": plateau_evals,
                    "lr": lr,
                    "lr_scale": lr_scale,
                    "tuner_action": tuner_note,
                    "tuner_reason": tuner_reason
                }));
            }
        }
        let now = carried + t_loop.elapsed().as_secs_f64();
        if (save_every_s > 0.0 && now - last_save >= save_every_s)
            || (save_every_steps > 0 && step % save_every_steps == 0)
        {
            let used = dreams_omnivore::dir_bytes(&budget_root);
            if used > max_storage_bytes {
                layout.prune("train", 1);
            }
            let progress = json!({
                "step": step,
                "tokens_seen": tokens_seen,
                "seconds_done": now,
                "continuing": continuing,
                "ema": ema,
                "val_ema": val_ema,
                "best_val_loss": best_val_loss,
                "plateau_evals": plateau_evals,
                "lr_scale": lr_scale,
                "clip_scale": clip_scale,
                "last_lr": last_lr,
                "tokenizer": tok.fingerprint(),
                "resumed_from": resumed_from
            });
            match save_run_checkpoint(&layout, &model, &opt, &names, &progress) {
                Ok(()) => log(
                    json!({"event": "checkpoint", "step": step, "seconds": now, "storage_mb": dreams_omnivore::dir_bytes(&budget_root) as f64 / 1048576.0}),
                ),
                Err(e) => log(
                    json!({"event": "warning", "msg": format!("could not save a run checkpoint ({e:#}); training goes on")}),
                ),
            }
            last_save = now;
        }
    }

    // ---- 5. evaluate, save, gate ------------------------------------------------------------------------------------
    let gate_rows: &[Row] = if val_rows.is_empty() {
        &train_rows[..train_rows.len().min(32)]
    } else {
        &val_rows
    };
    let mut cand_report = eval_stratified(&model, gate_rows, ctx, eval_rows_n);
    if let Some(ep) = ema_params {
        let mut ema_model = model.clone();
        ema_model.p = ep;
        let ema_report = eval_stratified(&ema_model, gate_rows, ctx, eval_rows_n);
        if let (Some(ev), Some(cv)) = (ema_report.primary_loss, cand_report.primary_loss) {
            if ev < cv {
                model = ema_model;
                cand_report = ema_report;
            }
        }
    }
    let val_loss = cand_report.primary_loss;
    let live_report = live_model.as_ref().and_then(|m| {
        if m.cfg.ctx == ctx {
            Some(eval_stratified(m, gate_rows, ctx, eval_rows_n))
        } else {
            None
        }
    });
    let live_val = live_report.as_ref().and_then(|r| r.primary_loss);
    let promoted = match (val_loss, live_val) {
        (_, None) => true,
        (Some(v), Some(l)) => v <= l,
        (None, Some(_)) => false,
    };
    let final_global_step = base_global_step + step;
    let path = layout.new_weights_path("train", final_global_step);
    let meta = json!({
        "kind": "train",
        "step": final_global_step,
        "run_steps": step,
        "val_loss": val_loss,
        "val_nll": val_loss,
        "val_ema": val_ema,
        "val_loss_by_category": if cand_report.by_category.is_empty() { &last_val_by_cat } else { &cand_report.by_category },
        "train_loss": ema,
        "tokens_seen": tokens_seen,
        "corpus_tokens": train_tokens,
        "tokenizer": tok.fingerprint(),
        "seconds": carried + t_loop.elapsed().as_secs_f64(),
        "continued_from": resumed_from,
        "last_lr": last_lr,
        "lr_scale": lr_scale,
        "clip_scale": clip_scale,
        "split_version": SPLIT_VERSION
    });
    model.save(&path, &meta)?;
    if promoted {
        let mut state = opt.state_arrays(&names, "opt");
        state.push((
            "__meta__".to_string(),
            Npy::u8(serde_json::to_vec(&json!({
                "weights": path.file_name().map(|f| f.to_string_lossy().into_owned()),
                "step": final_global_step,
                "last_lr": last_lr,
                "lr_scale": lr_scale,
                "clip_scale": clip_scale,
                "ema": ema,
                "val_ema": val_ema,
                "best_val_loss": val_loss.into_iter().chain(best_val_loss).reduce(f64::min),
                "plateau_evals": plateau_evals
            }))?),
        ));
        let _ = npz::save_npz(&layout.train_state(), &state);
        layout.set_current(&path, json!({"step": final_global_step, "val_loss": val_loss, "val_nll": val_loss, "val_ema": val_ema, "kind": "train", "params": params}))?;
    }
    let keep = if dreams_omnivore::dir_bytes(&budget_root) > (max_storage_bytes * 9 / 10) {
        1
    } else {
        cfg.usize("train.keep_checkpoints", 2)
    };
    layout.prune("train", keep);
    remove_run_checkpoint(&layout); // the run is over (finished or stopped on purpose): its result has been saved and gated above
    let storage_mb = dreams_omnivore::dir_bytes(&budget_root) as f64 / 1048576.0;
    log(json!({
        "event": "end",
        "steps": step,
        "global_step": final_global_step,
        "val_loss": val_loss,
        "val_ema": val_ema,
        "val_loss_by_category": cand_report.by_category,
        "live_val_loss": live_val,
        "promoted": promoted,
        "weights": path.file_name().map(|f| f.to_string_lossy().into_owned()),
        "stopped_early": stopped_early,
        "storage_mb": storage_mb,
        "last_lr": last_lr,
        "lr_mode": lr_mode,
        "lr_scale": lr_scale,
        "timestamp": timestamp()
    }));
    let _ = t_start;
    Ok(TrainSummary {
        steps: step,
        train_loss: ema.unwrap_or(f64::NAN),
        val_loss,
        live_val_loss: live_val,
        promoted,
        weights: path,
        seconds: carried + t_loop.elapsed().as_secs_f64(),
        params,
        corpus_tokens: train_tokens,
        stopped_early,
        config: model.cfg.clone(),
    })
}

/// Resize `train_state.npz` Adam `m`/`v` buffers to match `grown` shapes so `chat train` resumes seamlessly.
fn resize_optimizer_state_for_growth(layout: &Layout, grown: &Model, new_weights_file: &str) {
    let state_path = layout.train_state();
    if !state_path.exists() {
        return;
    }
    let Ok(old_map) = npz::load_npz_map(&state_path) else {
        return;
    };
    let mut new_meta = old_map
        .get("__meta__")
        .and_then(|m| m.as_bytes())
        .and_then(|b| serde_json::from_slice::<Value>(b).ok())
        .unwrap_or_else(|| json!({}));
    new_meta["weights"] = json!(new_weights_file);
    let (names, shapes, _) = dreams_core::model::layout(&grown.cfg);
    let mut out_vec: Vec<(String, npz::Npy)> = Vec::with_capacity(names.len() * 2 + 2);
    out_vec.push((
        "__meta__".into(),
        npz::Npy::u8(serde_json::to_vec(&new_meta).unwrap_or_default()),
    ));
    if let Some(t_arr) = old_map.get("opt.t") {
        out_vec.push(("opt.t".into(), t_arr.clone()));
    }
    for (name, new_shape) in names.iter().zip(shapes.iter()) {
        for prefix in ["opt.m.", "opt.v."] {
            let key = format!("{prefix}{name}");
            let new_len: usize = new_shape.iter().product();
            let mut dst = vec![0.0f32; new_len];
            if let Some(old_arr) = old_map.get(&key) {
                let old_vals = old_arr.to_f32();
                let old_shape = &old_arr.shape;
                if old_shape == new_shape {
                    dst.copy_from_slice(&old_vals);
                } else if old_shape.len() == 1 && new_shape.len() == 1 {
                    let n = old_shape[0].min(new_shape[0]);
                    dst[..n].copy_from_slice(&old_vals[..n]);
                } else if old_shape.len() == 2 && new_shape.len() == 2 {
                    let (r0, c0) = (old_shape[0], old_shape[1]);
                    let (r1, c1) = (new_shape[0], new_shape[1]);
                    let rows = r0.min(r1);
                    let cols = c0.min(c1);
                    for r in 0..rows {
                        dst[r * c1..r * c1 + cols]
                            .copy_from_slice(&old_vals[r * c0..r * c0 + cols]);
                    }
                }
            }
            out_vec.push((key, npz::Npy::f32(new_shape.clone(), dst)));
        }
    }
    let _ = npz::save_npz(&state_path, &out_vec);
}

/// Function-preserving expansion of the live workspace model (`dreams chat grow`), saving a new promoted version.
#[allow(clippy::too_many_arguments)]
pub fn grow_live(
    cfg: &Config,
    layers: usize,
    width: Option<usize>,
    ffn: usize,
    heads: usize,
    experts: usize,
    top_k: usize,
    init: &str,
    seed: u64,
) -> Result<Value> {
    let layout = Layout::new(cfg);
    let Some(weights) = layout.current_weights() else {
        bail!("there is no trained model to grow yet: run `dreams chat train` first");
    };
    let (model, mut meta) = Model::load(&weights)?;
    let old_cfg = model.cfg.clone();
    let mut grown = dreams_core::grow::grow_model_with_width(
        &model, layers, width, ffn, heads, None, init, seed,
    )?;
    if experts >= 2 {
        grown = dreams_core::grow::to_moe(
            &grown,
            experts,
            top_k.max(1).min(experts),
            0.02,
            0.01,
            seed,
        )?;
    }
    let step = meta["step"].as_u64().unwrap_or(0) as usize;
    let out = layout.new_weights_path("grow", step);
    let summary = dreams_core::grow::describe_growth(&old_cfg, &grown.cfg);
    meta["grown_summary"] = json!(summary);
    meta["params"] = json!(grown.num_params());
    grown.save(&out, &meta)?;
    let out_name = out
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("current.npz");
    resize_optimizer_state_for_growth(&layout, &grown, out_name);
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
        assert!(
            small.n_layer >= 2
                && small.d_model % small.n_head == 0
                && (small.d_model / small.n_head) % 2 == 0
        );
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
            lines.push_str(&format!(
                "{{\"prompt\":\"what is {a} plus {b}?\",\"completion\":\"{a} plus {b} is {}.\"}}\n",
                a + b
            ));
        }
        std::fs::write(ws.join("data/qa.jsonl"), lines).unwrap();
        let mut cfg = Config::load(&ws).unwrap();
        for (k, v) in [
            ("model.d_model", "32"),
            ("model.n_layer", "2"),
            ("model.n_head", "2"),
            ("model.ctx", "64"),
            ("tokenizer.vocab_size", "400"),
            ("train.batch_tokens", "512"),
            ("train.lr", "0.006"),
            ("train.warmup_steps", "2"),
            ("train.eval_every", "1000"),
            ("train.save_every_steps", "10"),
            ("train.save_every_minutes", "0"),
        ] {
            cfg.set(k, v);
        }
        let layout = Layout::new(&cfg);
        let keep = ws.join("kept");
        std::fs::create_dir_all(&keep).unwrap();
        let (ck, ck_opt) = (layout.run_checkpoint(), layout.run_checkpoint_opt());
        let stop = AtomicBool::new(false);
        let first = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(10),
                ..Default::default()
            },
            &stop,
            &mut |v| {
                if v["event"] == "checkpoint" {
                    let _ = std::fs::copy(&ck, keep.join("weights.npz"));
                    let _ = std::fs::copy(&ck_opt, keep.join("optimizer.npz"));
                }
            },
        )
        .unwrap();
        assert_eq!(first.steps, 10);
        assert!(
            !ck.exists() && !ck_opt.exists(),
            "a run that ends cleans up after itself"
        );
        assert!(
            keep.join("weights.npz").exists(),
            "a checkpoint was written at step 10"
        );
        // "the process died right after step 10": put the checkpoint back and start the same command again
        std::fs::copy(keep.join("weights.npz"), &ck).unwrap();
        std::fs::copy(keep.join("optimizer.npz"), &ck_opt).unwrap();
        let mut events: Vec<Value> = Vec::new();
        let second = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(20),
                ..Default::default()
            },
            &stop,
            &mut |v| events.push(v.clone()),
        )
        .unwrap();
        let resumed = events
            .iter()
            .find(|e| e["event"] == "resume" && e["interrupted_run"] == true)
            .expect("the run should have resumed");
        assert_eq!(resumed["step"], 10);
        assert_eq!(resumed["optimizer_restored"], true);
        assert_eq!(
            second.steps, 20,
            "10 steps carried over from the checkpoint plus 10 new ones"
        );
        assert!(!ck.exists(), "finished: the checkpoint is gone");
        // --fresh throws a leftover checkpoint away instead of resuming it
        std::fs::copy(keep.join("weights.npz"), &ck).unwrap();
        std::fs::copy(keep.join("optimizer.npz"), &ck_opt).unwrap();
        let mut fresh_events: Vec<Value> = Vec::new();
        let _ = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(5),
                fresh: true,
                ..Default::default()
            },
            &stop,
            &mut |v| fresh_events.push(v.clone()),
        )
        .unwrap();
        assert!(!fresh_events
            .iter()
            .any(|e| e["event"] == "resume" && e["interrupted_run"] == true));
        assert!(
            fresh_events.iter().any(|e| e["event"] == "warning"
                && e["msg"]
                    .as_str()
                    .is_some_and(|m| m.contains("tokenizer was kept"))),
            "{fresh_events:?}"
        );
        assert!(
            !layout.versions("backup").is_empty(),
            "the live model was backed up before starting over"
        );
        // `chat eval` scores the live model on the held-out split without training
        let ev = evaluate(&cfg).unwrap();
        let (v, p) = (
            ev["val_loss"].as_f64().unwrap_or(f64::NAN),
            ev["perplexity"].as_f64().unwrap_or(f64::NAN),
        );
        assert!(
            v.is_finite() && v > 0.0 && (p - v.exp()).abs() <= 1e-9 * p.max(1.0),
            "{ev}"
        );
        assert!(
            ev["train_loss"].as_f64().is_some_and(|t| t.is_finite()),
            "{ev}"
        );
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
            lines.push_str(&format!(
                "{{\"prompt\":\"what is {a} plus {b}?\",\"completion\":\"{a} plus {b} is {}.\"}}\n",
                a + b
            ));
        }
        std::fs::write(ws.join("data/qa.jsonl"), lines).unwrap();
        let mut cfg = Config::load(&ws).unwrap();
        for (k, v) in [
            ("model.d_model", "64"),
            ("model.n_layer", "2"),
            ("model.n_head", "2"),
            ("model.ctx", "64"),
            ("tokenizer.vocab_size", "400"),
            ("train.batch_tokens", "1024"),
            ("train.lr", "0.006"),
            ("train.warmup_steps", "5"),
            ("train.eval_every", "1000"),
        ] {
            cfg.set(k, v);
        }
        let stop = AtomicBool::new(false);
        let first = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(200),
                ..Default::default()
            },
            &stop,
            &mut |_| {},
        )
        .unwrap();
        let baseline = (400f64).ln();
        let v = first.val_loss.expect("a validation loss");
        assert!(
            v < baseline * 0.6,
            "validation loss {v:.3} should be far below the uniform baseline {baseline:.3}"
        );
        assert!(first.promoted);
        let layout = Layout::new(&cfg);
        assert_eq!(layout.current_weights().unwrap(), first.weights);
        // a second run at an absurd learning rate must not replace the good model
        cfg.set("train.lr", "5.0");
        cfg.set("train.continual.lr_scale", "1.0");
        let second = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(30),
                lr_override: true,
                ..Default::default()
            },
            &stop,
            &mut |_| {},
        );
        match second {
            Ok(s) => {
                assert!(
                    !s.promoted || s.val_loss.unwrap() <= first.val_loss.unwrap(),
                    "a worse model must not be promoted"
                );
                if !s.promoted {
                    assert_eq!(layout.current_weights().unwrap(), first.weights);
                }
            }
            Err(e) => assert!(
                format!("{e:#}").contains("diverged"),
                "unexpected error: {e:#}"
            ),
        }
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn resume_preserves_lr_and_sampler_mixes_categories() {
        let ws = std::env::temp_dir().join(format!("dreams_lr_preserve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(ws.join("data")).unwrap();
        let mut lines = String::new();
        for i in 0..200 {
            let (a, b) = (i % 13, (i * 7) % 11);
            lines.push_str(&format!(
                "{{\"prompt\":\"sum {a} and {b}?\",\"completion\":\"{}\"}}\n",
                a + b
            ));
        }
        std::fs::write(ws.join("data/qa.jsonl"), lines).unwrap();
        let mut cfg = Config::load(&ws).unwrap();
        for (k, v) in [
            ("model.d_model", "32"),
            ("model.n_layer", "2"),
            ("model.n_head", "2"),
            ("model.ctx", "64"),
            ("tokenizer.vocab_size", "350"),
            ("train.batch_tokens", "256"),
            ("train.lr", "0.005"),
            ("train.warmup_steps", "2"),
            ("train.eval_every", "1000"),
        ] {
            cfg.set(k, v);
        }
        let stop = AtomicBool::new(false);
        let mut ev1 = Vec::new();
        let _ = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(12),
                ..Default::default()
            },
            &stop,
            &mut |v| ev1.push(v.clone()),
        )
        .unwrap();
        let end1_lr = ev1
            .iter()
            .find(|e| e["event"] == "end")
            .and_then(|e| e["last_lr"].as_f64())
            .expect("end last_lr");

        // Second run WITHOUT --lr or --reset-lr must preserve `end1_lr` (not spike back up to 0.005).
        let mut ev2 = Vec::new();
        let _ = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(6),
                ..Default::default()
            },
            &stop,
            &mut |v| ev2.push(v.clone()),
        )
        .unwrap();
        let start2 = ev2
            .iter()
            .find(|e| e["event"] == "start")
            .expect("start event");
        let start2_lr = start2["lr"].as_f64().unwrap();
        assert_eq!(start2["lr_mode"].as_str(), Some("preserved"));
        assert!(
            start2_lr <= end1_lr * 1.05 + 1e-9,
            "resume spiked LR from {end1_lr} to {start2_lr}"
        );

        // Verify StratifiedBatchSampler mixes all categories inside a single batch.
        let r_conv = Row {
            ids: vec![1; 4],
            mask: vec![1; 4],
            seg: vec![1; 4],
            pos: vec![0, 1, 2, 3],
            cat: crate::pack::CAT_CONVERSATIONS,
        };
        let r_code = Row {
            ids: vec![2; 4],
            mask: vec![1; 4],
            seg: vec![1; 4],
            pos: vec![0, 1, 2, 3],
            cat: crate::pack::CAT_CODE,
        };
        let r_text = Row {
            ids: vec![3; 4],
            mask: vec![1; 4],
            seg: vec![1; 4],
            pos: vec![0, 1, 2, 3],
            cat: crate::pack::CAT_TEXT,
        };
        let mut rows = Vec::new();
        for _ in 0..50 {
            rows.push(r_text.clone());
        }
        for _ in 0..5 {
            rows.push(r_conv.clone());
        }
        for _ in 0..5 {
            rows.push(r_code.clone());
        }
        let mut sampler = StratifiedBatchSampler::new(&rows, 42);
        let batch = sampler.next_batch(&rows, 8);
        let cats: std::collections::HashSet<u8> = batch.iter().map(|r| r.cat).collect();
        assert_eq!(
            cats.len(),
            3,
            "expected all 3 categories mixed in one batch, got {cats:?}"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn eval_stratified_ignores_other_for_primary_loss() {
        let cfg = Config::new(std::path::Path::new("."));
        let _ = cfg;
        let model = Model::init(GptConfig::new(64, 16, 1, 2, 32, 16), 7, 0.02).unwrap();
        let rows = vec![
            Row {
                ids: vec![1, 2, 3, 4, 5],
                mask: vec![1; 5],
                seg: vec![1; 5],
                pos: vec![0, 1, 2, 3, 4],
                cat: crate::pack::CAT_TEXT,
            },
            Row {
                ids: vec![10, 20, 30, 40, 50],
                mask: vec![1; 5],
                seg: vec![1; 5],
                pos: vec![0, 1, 2, 3, 4],
                cat: crate::pack::CAT_OTHER,
            },
        ];
        let rep = eval_stratified(&model, &rows, 4, 10);
        assert!(rep.by_category.contains_key("text"));
        assert!(rep.by_category.contains_key("other"));
        let text_only = rep.by_category["text"];
        assert!(
            (rep.primary_loss.unwrap() - text_only).abs() < 1e-9,
            "primary_loss must reflect only primary language categories"
        );
    }

    #[test]
    fn grow_width_and_depth_resizes_optimizer_and_resumes_training() {
        let ws = std::env::temp_dir().join(format!("dreams_grow_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        std::fs::create_dir_all(ws.join("data")).unwrap();
        let mut lines = String::new();
        for i in 0..120 {
            lines.push_str(&format!(
                "{{\"prompt\":\"count {i}\",\"completion\":\"number {i}\"}}\n"
            ));
        }
        std::fs::write(ws.join("data/qa.jsonl"), lines).unwrap();
        let mut cfg = Config::load(&ws).unwrap();
        for (k, v) in [
            ("model.d_model", "32"),
            ("model.n_layer", "2"),
            ("model.n_head", "2"),
            ("model.ctx", "64"),
            ("tokenizer.vocab_size", "350"),
            ("train.batch_tokens", "256"),
            ("train.lr", "0.005"),
            ("train.eval_every", "100"),
        ] {
            cfg.set(k, v);
        }
        let stop = AtomicBool::new(false);
        let s1 = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(4),
                ..Default::default()
            },
            &stop,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(s1.steps, 4);

        // Grow both width (32 -> 48) and depth (2 -> 3 layers)
        let g = grow_live(&cfg, 1, Some(48), 0, 0, 0, 2, "copy", 42).unwrap();
        assert_eq!(g["config"]["d_model"].as_u64(), Some(48));
        assert_eq!(g["config"]["n_layer"].as_u64(), Some(3));

        // Resume training seamlessly on the grown checkpoint with resized optimizer state
        let s2 = train(
            &cfg,
            &TrainOpts {
                max_steps: Some(4),
                ..Default::default()
            },
            &stop,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(s2.steps, 4);
        assert!(s2.train_loss.is_finite());
        let _ = std::fs::remove_dir_all(&ws);
    }
}
