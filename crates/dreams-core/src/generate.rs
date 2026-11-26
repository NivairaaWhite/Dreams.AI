//! Fast text generation: KV-cache decoding, sampling, and the constraint hook that makes grammar-constrained decoding possible.
//!
//! * [`forward_cached`] runs only the new tokens through the network and keeps every layer's keys/values, so a reply of N tokens costs N
//!   small steps instead of N full forward passes. It is verified against the training forward pass (golden tests).
//! * A [`Generator`] keeps its cache between turns of one conversation: when the next prompt starts with the tokens already cached (the usual
//!   case) only the new user message is processed.
//! * A [`Constraint`] restricts every sampled token to ones a grammar allows. Sampling is by rejection (draw, ask, ban, redraw), which is the
//!   same distribution as masking and renormalising but only asks the constraint about the few tokens actually drawn; if the draws all fail,
//!   the remaining tokens are scanned in order of decreasing logit so a viable token is always found when one exists.

use crate::model::{moe_forward, silu_mul, FfnIx, GptConfig, Model};
use crate::rng::Rng;
use crate::tensor::*;
use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::fmt;

pub struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    pub n: usize,
    layers: usize,
    heads: usize,
    ctx: usize,
    hd: usize,
}

impl KvCache {
    pub fn new(cfg: &GptConfig) -> KvCache {
        let size = cfg.n_layer * cfg.n_head * cfg.ctx * cfg.head_dim();
        KvCache { k: vec![0.0; size], v: vec![0.0; size], n: 0, layers: cfg.n_layer, heads: cfg.n_head, ctx: cfg.ctx, hd: cfg.head_dim() }
    }

    pub fn matches(&self, cfg: &GptConfig) -> bool {
        self.layers == cfg.n_layer && self.heads == cfg.n_head && self.ctx == cfg.ctx && self.hd == cfg.head_dim()
    }
}

/// Feed `ids` after the `cache.n` tokens already cached; returns the logits (vocab) for the last fed token.
pub fn forward_cached(model: &Model, cache: &mut KvCache, ids: &[u32]) -> Result<Vec<f32>> {
    let c = &model.cfg;
    let n = ids.len();
    let start = cache.n;
    let total = start + n;
    if n == 0 || total > c.ctx {
        bail!("cannot feed {n} tokens after {start} cached ones (context window {})", c.ctx);
    }
    if ids.iter().any(|&i| i as usize >= c.vocab) {
        bail!("a token id is outside the vocabulary (size {})", c.vocab);
    }
    let (d, h, hd) = (c.d_model, c.n_head, c.head_dim());
    let eps = c.eps as f32;
    let scale = 1.0 / (hd as f32).sqrt();
    let pos: Vec<usize> = (start..total).collect();
    let tok = &model.p[model.ix.tok_emb];
    let mut x = vec![0f32; n * d];
    for (i, &id) in ids.iter().enumerate() {
        let id = id as usize;
        x[i * d..(i + 1) * d].copy_from_slice(&tok[id * d..(id + 1) * d]);
    }
    for (l, lx) in model.ix.layers.iter().enumerate() {
        let (n1, _, _) = rms_forward(&x, &model.p[lx.n1], n, d, eps);
        let mut q = vec![0f32; n * d];
        let mut k = vec![0f32; n * d];
        let mut v = vec![0f32; n * d];
        matmul(&n1, &model.p[lx.wq], &mut q, n, d, d, false);
        matmul(&n1, &model.p[lx.wk], &mut k, n, d, d, false);
        matmul(&n1, &model.p[lx.wv], &mut v, n, d, d, false);
        let mut qh = to_heads(&q, 1, n, h, hd);
        let mut kh = to_heads(&k, 1, n, h, hd);
        let vh = to_heads(&v, 1, n, h, hd);
        for hh in 0..h {
            model.rope.apply(&mut qh[hh * n * hd..(hh + 1) * n * hd], &pos, false);
            model.rope.apply(&mut kh[hh * n * hd..(hh + 1) * n * hd], &pos, false);
            let base = ((l * h + hh) * c.ctx + start) * hd;
            cache.k[base..base + n * hd].copy_from_slice(&kh[hh * n * hd..(hh + 1) * n * hd]);
            cache.v[base..base + n * hd].copy_from_slice(&vh[hh * n * hd..(hh + 1) * n * hd]);
        }
        let mut aoh = vec![0f32; h * n * hd];
        {
            let (kc, vc) = (&cache.k, &cache.v);
            let ctx = c.ctx;
            aoh.par_chunks_mut(n * hd).enumerate().for_each(|(hh, ao)| {
                let base = (l * h + hh) * ctx * hd;
                for i in 0..n {
                    let qi = &qh[(hh * n + i) * hd..(hh * n + i + 1) * hd];
                    let upto = start + i + 1; // keys 0..upto are visible to this query
                    let mut s = vec![0f32; upto];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..upto {
                        let sc = dot(qi, &kc[base + j * hd..base + (j + 1) * hd]) * scale;
                        s[j] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum = 0f32;
                    for sj in s.iter_mut() {
                        *sj = (*sj - mx).exp();
                        sum += *sj;
                    }
                    let inv = 1.0 / sum;
                    let out = &mut ao[i * hd..(i + 1) * hd];
                    for j in 0..upto {
                        let pj = s[j] * inv;
                        let vj = &vc[base + j * hd..base + (j + 1) * hd];
                        for dd in 0..hd {
                            out[dd] += pj * vj[dd];
                        }
                    }
                }
            });
        }
        let aof = from_heads(&aoh, 1, n, h, hd);
        let mut att = vec![0f32; n * d];
        matmul(&aof, &model.p[lx.wo], &mut att, n, d, d, false);
        for (xi, a) in x.iter_mut().zip(&att) {
            *xi += *a;
        }
        let (n2, _, _) = rms_forward(&x, &model.p[lx.n2], n, d, eps);
        let mlp = match &lx.ffn {
            FfnIx::Dense { wg, wu, wd } => {
                let f = c.ffn;
                let mut a = vec![0f32; n * f];
                let mut b = vec![0f32; n * f];
                matmul(&n2, &model.p[*wg], &mut a, n, d, f, false);
                matmul(&n2, &model.p[*wu], &mut b, n, d, f, false);
                let hh = silu_mul(&a, &b);
                let mut out = vec![0f32; n * d];
                matmul(&hh, &model.p[*wd], &mut out, n, f, d, false);
                out
            }
            FfnIx::Moe { rt, experts } => moe_forward(c, &model.p, *rt, experts, &n2, n, false).0,
        };
        for (xi, a) in x.iter_mut().zip(&mlp) {
            *xi += *a;
        }
    }
    cache.n = total;
    let (xf, _, _) = rms_forward(&x[(n - 1) * d..n * d], &model.p[model.ix.nf], 1, d, eps);
    let mut logits = vec![0f32; c.vocab];
    matmul_nt(&xf, model.embedding(), &mut logits, 1, d, c.vocab, false);
    Ok(logits)
}

// ------------------------------------------------------------------------------------------------ sampling

#[derive(Clone, Debug)]
pub struct SampleParams {
    /// 0 (or less) = greedy
    pub temperature: f64,
    /// 0 = off
    pub top_k: usize,
    /// 1 (or more) = off
    pub top_p: f64,
    /// 1 = off
    pub rep_penalty: f64,
    /// how many recent tokens the penalty looks at (0 = all)
    pub rep_window: usize,
}

impl Default for SampleParams {
    fn default() -> Self {
        SampleParams { temperature: 0.8, top_k: 50, top_p: 0.95, rep_penalty: 1.1, rep_window: 128 }
    }
}

/// Sample one token. Returns None only when nothing is left to sample (every token banned or truncated away).
pub fn sample_token(logits: &[f32], history: &[u32], rng: &mut Rng, sp: &SampleParams, banned: &[u32]) -> Option<u32> {
    let mut lg: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
    if sp.rep_penalty != 0.0 && sp.rep_penalty != 1.0 && !history.is_empty() {
        let recent: &[u32] = if sp.rep_window > 0 && history.len() > sp.rep_window { &history[history.len() - sp.rep_window..] } else { history };
        let uniq: HashSet<u32> = recent.iter().copied().collect();
        for id in uniq {
            if let Some(v) = lg.get_mut(id as usize) {
                *v = if *v > 0.0 { *v / sp.rep_penalty } else { *v * sp.rep_penalty };
            }
        }
    }
    for &b in banned {
        if let Some(v) = lg.get_mut(b as usize) {
            *v = f64::NEG_INFINITY;
        }
    }
    if sp.temperature <= 0.0 {
        let mut best: Option<usize> = None;
        for (i, &v) in lg.iter().enumerate() {
            if v.is_finite() && best.map_or(true, |b| v > lg[b]) {
                best = Some(i);
            }
        }
        return best.map(|i| i as u32);
    }
    lg.iter_mut().for_each(|x| *x /= sp.temperature);
    if sp.top_k > 0 && sp.top_k < lg.len() {
        let mut tmp = lg.clone();
        let idx = tmp.len() - sp.top_k;
        let _ = tmp.select_nth_unstable_by(idx, |a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let kth = tmp[idx];
        for x in lg.iter_mut() {
            if *x < kth {
                *x = f64::NEG_INFINITY;
            }
        }
    }
    let mx = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return None;
    }
    let mut pr: Vec<f64> = lg.iter().map(|&x| (x - mx).exp()).collect();
    let sum: f64 = pr.iter().sum();
    pr.iter_mut().for_each(|p| *p /= sum);
    if sp.top_p > 0.0 && sp.top_p < 1.0 {
        let mut order: Vec<usize> = (0..pr.len()).collect();
        order.sort_by(|&a, &b| pr[b].partial_cmp(&pr[a]).unwrap_or(Ordering::Equal).then(a.cmp(&b)));
        let mut cum = 0.0;
        let mut keep = order.len();
        for (rank, &i) in order.iter().enumerate() {
            cum += pr[i];
            if cum >= sp.top_p {
                keep = rank + 1;
                break;
            }
        }
        let mut masked = vec![0f64; pr.len()];
        for &i in &order[..keep.min(order.len())] {
            masked[i] = pr[i];
        }
        let s: f64 = masked.iter().sum();
        if s > 0.0 {
            masked.iter_mut().for_each(|p| *p /= s);
            pr = masked;
        }
    }
    let u = rng.f64();
    let mut acc = 0.0;
    let mut last = None;
    for (i, &p) in pr.iter().enumerate() {
        if p > 0.0 {
            last = Some(i as u32);
            acc += p;
            if u < acc {
                return last;
            }
        }
    }
    last
}

/// A constraint left no token to sample (the grammar cannot continue and may not end here).
#[derive(Debug)]
pub struct ConstraintDeadEnd;

impl fmt::Display for ConstraintDeadEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "no token keeps the output inside the grammar")
    }
}

impl std::error::Error for ConstraintDeadEnd {}

/// `viable(id)`: would appending this token keep the output inside the grammar? `accept(id)`: the token was chosen.
pub trait Constraint {
    fn viable(&mut self, id: u32) -> bool;
    fn accept(&mut self, id: u32);
}

pub fn sample_viable(logits: &[f32], history: &[u32], rng: &mut Rng, sp: &SampleParams, banned: &[u32], constraint: &mut dyn Constraint, tries: usize) -> Result<u32, ConstraintDeadEnd> {
    let mut ban: Vec<u32> = banned.to_vec();
    for _ in 0..tries {
        let Some(t) = sample_token(logits, history, rng, sp, &ban) else { break };
        if constraint.viable(t) {
            return Ok(t);
        }
        ban.push(t);
    }
    let banset: HashSet<u32> = banned.iter().copied().collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(Ordering::Equal).then(a.cmp(&b)));
    for i in order {
        let t = i as u32;
        if !banset.contains(&t) && constraint.viable(t) {
            return Ok(t);
        }
    }
    Err(ConstraintDeadEnd)
}

// ------------------------------------------------------------------------------------------------ generator

pub struct GenOpts<'a> {
    pub max_new: usize,
    pub end_id: u32,
    pub banned: &'a [u32],
    pub sample: SampleParams,
}

/// Generation state of ONE conversation (its KV cache). Create one per chat session.
#[derive(Default)]
pub struct Generator {
    cache: Option<KvCache>,
    cached: Vec<u32>,
    model_key: u64,
}

impl Generator {
    pub fn new() -> Generator {
        Generator::default()
    }

    pub fn reset(&mut self) {
        self.cached.clear();
        if let Some(c) = self.cache.as_mut() {
            c.n = 0;
        }
    }

    /// Sample up to `max_new` tokens after `prompt`, calling `on_token` for each one (including the end token). `on_token` returns
    /// false to stop early (for example when a client disconnects). `model_key` must change whenever the weights do, so a stale cache is
    /// never reused.
    pub fn stream_ids(&mut self, model: &Model, model_key: u64, prompt: &[u32], opts: &GenOpts, rng: &mut Rng, mut constraint: Option<&mut dyn Constraint>, on_token: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        let c = &model.cfg;
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        if prompt.len() >= c.ctx {
            bail!("prompt of {} tokens does not fit the {}-token window", prompt.len(), c.ctx);
        }
        if self.cache.as_ref().map_or(true, |k| self.model_key != model_key || !k.matches(c)) {
            self.cache = Some(KvCache::new(c));
            self.cached.clear();
            self.model_key = model_key;
        }
        let mut lcp = self.cached.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        lcp = lcp.min(prompt.len() - 1); // always feed at least one token to get logits
        let cache = self.cache.as_mut().ok_or_else(|| anyhow!("no cache"))?;
        cache.n = lcp;
        self.cached.truncate(lcp);
        let mut logits = forward_cached(model, cache, &prompt[lcp..])?;
        self.cached = prompt.to_vec();
        let mut history = prompt.to_vec();
        let steps = opts.max_new.min(c.ctx - prompt.len());
        for _ in 0..steps {
            let t = match constraint.as_mut() {
                None => sample_token(&logits, &history, rng, &opts.sample, opts.banned).ok_or_else(|| anyhow!("no token can be sampled"))?,
                Some(cons) => {
                    let t = sample_viable(&logits, &history, rng, &opts.sample, opts.banned, &mut **cons, 24)?;
                    cons.accept(t);
                    t
                }
            };
            if !on_token(t) || t == opts.end_id {
                return Ok(());
            }
            history.push(t);
            self.cached.push(t);
            if cache.n + 1 > c.ctx {
                return Ok(());
            }
            logits = forward_cached(model, cache, &[t])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model {
        Model::init(GptConfig::new(30, 16, 2, 2, 24, 32), 4, 0.3).unwrap()
    }

    #[test]
    fn incremental_feeding_matches_feeding_everything() {
        let m = model();
        let prompt: Vec<u32> = vec![3, 9, 14, 2, 27, 5, 11, 8];
        let mut c1 = KvCache::new(&m.cfg);
        let full = forward_cached(&m, &mut c1, &prompt).unwrap();
        let mut c2 = KvCache::new(&m.cfg);
        forward_cached(&m, &mut c2, &prompt[..3]).unwrap();
        let part = forward_cached(&m, &mut c2, &prompt[3..]).unwrap();
        let mut c3 = KvCache::new(&m.cfg);
        let mut last = Vec::new();
        for t in &prompt {
            last = forward_cached(&m, &mut c3, &[*t]).unwrap();
        }
        for i in 0..full.len() {
            assert!((full[i] - part[i]).abs() < 1e-3, "chunked vs full at {i}");
            assert!((full[i] - last[i]).abs() < 1e-3, "one-by-one vs full at {i}");
        }
    }

    #[test]
    fn sampler_respects_greedy_topk_and_bans() {
        let logits = vec![0.1f32, 2.0, 0.5, 1.9, -1.0];
        let mut rng = Rng::new(1);
        let greedy = SampleParams { temperature: 0.0, ..SampleParams::default() };
        assert_eq!(sample_token(&logits, &[], &mut rng, &greedy, &[]), Some(1));
        assert_eq!(sample_token(&logits, &[], &mut rng, &greedy, &[1]), Some(3));
        let k1 = SampleParams { temperature: 1.0, top_k: 1, top_p: 1.0, rep_penalty: 1.0, rep_window: 0 };
        for _ in 0..50 {
            assert_eq!(sample_token(&logits, &[], &mut rng, &k1, &[]), Some(1));
        }
        let all = SampleParams { temperature: 1.0, top_k: 0, top_p: 1.0, rep_penalty: 1.0, rep_window: 0 };
        assert_eq!(sample_token(&logits, &[], &mut rng, &all, &[0, 1, 2, 3, 4]), None);
        let mut seen = HashSet::new();
        for _ in 0..400 {
            seen.insert(sample_token(&logits, &[], &mut rng, &all, &[1]).unwrap());
        }
        assert!(!seen.contains(&1) && seen.len() >= 3);
    }

    struct OnlyEven;
    impl Constraint for OnlyEven {
        fn viable(&mut self, id: u32) -> bool {
            id % 2 == 0
        }
        fn accept(&mut self, _: u32) {}
    }

    #[test]
    fn constraint_is_always_obeyed_even_when_the_model_prefers_otherwise() {
        let logits: Vec<f32> = (0..20).map(|i| if i % 2 == 1 { 10.0 } else { 0.0 }).collect();
        let mut rng = Rng::new(2);
        let sp = SampleParams { temperature: 1.0, top_k: 0, top_p: 1.0, rep_penalty: 1.0, rep_window: 0 };
        for _ in 0..100 {
            let t = sample_viable(&logits, &[], &mut rng, &sp, &[], &mut OnlyEven, 24).unwrap();
            assert_eq!(t % 2, 0);
        }
        struct Never;
        impl Constraint for Never {
            fn viable(&mut self, _: u32) -> bool {
                false
            }
            fn accept(&mut self, _: u32) {}
        }
        assert!(sample_viable(&logits, &[], &mut rng, &sp, &[], &mut Never, 24).is_err());
    }

    #[test]
    fn generator_reuses_its_cache_and_stops_at_the_end_token() {
        let m = model();
        let mut g = Generator::new();
        let mut rng = Rng::new(3);
        let banned: Vec<u32> = Vec::new();
        let greedy = SampleParams { temperature: 0.0, ..SampleParams::default() };
        let opts = GenOpts { max_new: 6, end_id: 1, banned: &banned, sample: greedy };
        let prompt = vec![4u32, 7, 9];
        let mut a = Vec::new();
        g.stream_ids(&m, 1, &prompt, &opts, &mut rng, None, &mut |t| {
            a.push(t);
            true
        })
        .unwrap();
        assert!(!a.is_empty() && a.len() <= 6);
        // the same prompt again (cache hit on everything but the last token) must give the same greedy continuation
        let mut b = Vec::new();
        g.stream_ids(&m, 1, &prompt, &opts, &mut rng, None, &mut |t| {
            b.push(t);
            true
        })
        .unwrap();
        assert_eq!(a, b);
    }
}
