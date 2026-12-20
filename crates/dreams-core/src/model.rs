//! A decoder-only transformer with a hand-written backward pass (the Llama recipe):
//!
//! ```text
//! token embedding -> N x [ RMSNorm -> multi-head causal attention (RoPE) -> residual
//!                          RMSNorm -> SwiGLU feed-forward (or a mixture of experts)  -> residual ] -> RMSNorm -> tied output
//! ```
//!
//! There is no autograd graph: every layer saves what its backward pass needs, float32 throughout, attention probabilities kept,
//! and the cross-entropy head is chunked so the (tokens x vocab) logit matrix never exists in full. Correctness is guarded by
//! golden tests against the Python implementation (`tests/golden.rs`) and a finite-difference check below.
//!
//! A [`Batch`] is a set of (B,T) arrays:
//! `ids` input tokens, `tgt` next tokens, `w` loss weight per position (0 = not trained on, may be negative for unlikelihood
//! updates), `pos` position inside the token's own document (RoPE restarts per document), `seg` document number: tokens only
//! attend inside their own document, so several conversations can be packed into one row without leaking context.

#![allow(clippy::too_many_arguments)]

use crate::npz::{self, Npy};
use crate::rng::Rng;
use crate::tensor::*;
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::Path;

fn d_rope() -> f64 {
    10000.0
}
fn d_eps() -> f64 {
    1e-5
}
fn d_true() -> bool {
    true
}
fn d_dtype() -> String {
    "float32".to_string()
}
fn d_one() -> usize {
    1
}
fn d_aux() -> f64 {
    0.01
}
fn d_scale_type() -> String {
    "none".to_string()
}
fn d_scale_factor() -> f64 {
    1.0
}

/// Model architecture configuration (supports RoPE linear/NTK scaling and MoE).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GptConfig {
    pub vocab: usize,
    pub d_model: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub ffn: usize,
    pub ctx: usize,
    #[serde(default = "d_rope")]
    pub rope_theta: f64,
    #[serde(default = "d_scale_type")]
    pub rope_scale_type: String,
    #[serde(default = "d_scale_factor")]
    pub rope_scale_factor: f64,
    #[serde(default = "d_eps")]
    pub eps: f64,
    #[serde(default = "d_true")]
    pub tie: bool,
    #[serde(default = "d_dtype")]
    pub dtype: String,
    #[serde(default = "d_one")]
    pub n_experts: usize,
    #[serde(default = "d_one")]
    pub top_k: usize,
    #[serde(default = "d_aux")]
    pub moe_aux: f64,
}

impl GptConfig {
    pub fn new(
        vocab: usize,
        d_model: usize,
        n_layer: usize,
        n_head: usize,
        ffn: usize,
        ctx: usize,
    ) -> GptConfig {
        GptConfig {
            vocab,
            d_model,
            n_layer,
            n_head,
            ffn,
            ctx,
            rope_theta: d_rope(),
            rope_scale_type: d_scale_type(),
            rope_scale_factor: d_scale_factor(),
            eps: d_eps(),
            tie: true,
            dtype: d_dtype(),
            n_experts: 1,
            top_k: 1,
            moe_aux: d_aux(),
        }
    }

    /// Number of key/value heads. This model uses plain multi-head attention, so it equals `n_head`; grouped-query attention would change only this.
    pub fn kv_head(&self) -> usize {
        self.n_head
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_head.max(1)
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab == 0
            || self.d_model == 0
            || self.n_layer == 0
            || self.n_head == 0
            || self.ffn == 0
            || self.ctx == 0
        {
            bail!("vocab, d_model, n_layer, n_head, ffn and ctx must all be positive");
        }
        if self.n_experts < 1 || self.top_k < 1 || self.top_k > self.n_experts {
            bail!(
                "need n_experts >= 1 and 1 <= top_k <= n_experts (got {}, {})",
                self.n_experts,
                self.top_k
            );
        }
        if !self.d_model.is_multiple_of(self.n_head) {
            bail!(
                "d_model {} must be divisible by n_head {}",
                self.d_model,
                self.n_head
            );
        }
        if !(self.d_model / self.n_head).is_multiple_of(2) {
            bail!("head_dim must be even (rotary embeddings rotate pairs)");
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum FfnIx {
    Dense { wg: usize, wu: usize, wd: usize },
    Moe { rt: usize, experts: Vec<[usize; 3]> },
}

#[derive(Clone, Debug)]
pub struct LayerIx {
    pub n1: usize,
    pub wq: usize,
    pub wk: usize,
    pub wv: usize,
    pub wo: usize,
    pub n2: usize,
    pub ffn: FfnIx,
}

/// Where each named parameter lives in [`Model::p`].
#[derive(Clone, Debug)]
pub struct Ix {
    pub tok_emb: usize,
    pub nf: usize,
    pub lm_head: Option<usize>,
    pub layers: Vec<LayerIx>,
}

fn push(names: &mut Vec<String>, shapes: &mut Vec<Vec<usize>>, n: String, s: Vec<usize>) -> usize {
    names.push(n);
    shapes.push(s);
    names.len() - 1
}

/// Parameter names and shapes in the same order as the Python `param_shapes`, plus the index table.
pub fn layout(c: &GptConfig) -> (Vec<String>, Vec<Vec<usize>>, Ix) {
    let (d, f) = (c.d_model, c.ffn);
    let mut names = Vec::new();
    let mut shapes = Vec::new();
    let tok_emb = push(&mut names, &mut shapes, "tok_emb".into(), vec![c.vocab, d]);
    let mut layers = Vec::new();
    for l in 0..c.n_layer {
        let n1 = push(&mut names, &mut shapes, format!("b{l}.n1"), vec![d]);
        let wq = push(&mut names, &mut shapes, format!("b{l}.wq"), vec![d, d]);
        let wk = push(&mut names, &mut shapes, format!("b{l}.wk"), vec![d, d]);
        let wv = push(&mut names, &mut shapes, format!("b{l}.wv"), vec![d, d]);
        let wo = push(&mut names, &mut shapes, format!("b{l}.wo"), vec![d, d]);
        let n2 = push(&mut names, &mut shapes, format!("b{l}.n2"), vec![d]);
        let ffn = if c.n_experts > 1 {
            let rt = push(
                &mut names,
                &mut shapes,
                format!("b{l}.rt"),
                vec![d, c.n_experts],
            );
            let mut experts = Vec::new();
            for j in 0..c.n_experts {
                let wg = push(&mut names, &mut shapes, format!("b{l}.e{j}.wg"), vec![d, f]);
                let wu = push(&mut names, &mut shapes, format!("b{l}.e{j}.wu"), vec![d, f]);
                let wd = push(&mut names, &mut shapes, format!("b{l}.e{j}.wd"), vec![f, d]);
                experts.push([wg, wu, wd]);
            }
            FfnIx::Moe { rt, experts }
        } else {
            let wg = push(&mut names, &mut shapes, format!("b{l}.wg"), vec![d, f]);
            let wu = push(&mut names, &mut shapes, format!("b{l}.wu"), vec![d, f]);
            let wd = push(&mut names, &mut shapes, format!("b{l}.wd"), vec![f, d]);
            FfnIx::Dense { wg, wu, wd }
        };
        layers.push(LayerIx {
            n1,
            wq,
            wk,
            wv,
            wo,
            n2,
            ffn,
        });
    }
    let nf = push(&mut names, &mut shapes, "nf".into(), vec![d]);
    let lm_head = if !c.tie {
        Some(push(
            &mut names,
            &mut shapes,
            "lm_head".into(),
            vec![c.vocab, d],
        ))
    } else {
        None
    };
    (
        names,
        shapes,
        Ix {
            tok_emb,
            nf,
            lm_head,
            layers,
        },
    )
}

/// (total parameters, non-embedding parameters)
pub fn count_params(c: &GptConfig) -> (usize, usize) {
    let (names, shapes, _) = layout(c);
    let mut tot = 0usize;
    let mut emb = 0usize;
    for (n, s) in names.iter().zip(&shapes) {
        let k: usize = s.iter().product();
        tot += k;
        if n == "tok_emb" || n == "lm_head" {
            emb += k;
        }
    }
    (tot, tot - emb)
}

#[derive(Clone, Debug)]
pub struct Batch {
    pub b: usize,
    pub t: usize,
    pub ids: Vec<u32>,
    pub tgt: Vec<u32>,
    pub w: Vec<f32>,
    pub pos: Vec<u32>,
    pub seg: Vec<u32>,
}

impl Batch {
    pub fn check(&self, c: &GptConfig, rope_len: usize) -> Result<()> {
        let n = self.b * self.t;
        if n == 0 {
            bail!("empty batch");
        }
        if self.ids.len() != n
            || self.tgt.len() != n
            || self.w.len() != n
            || self.pos.len() != n
            || self.seg.len() != n
        {
            bail!("batch arrays must all have b*t = {n} entries");
        }
        if self
            .ids
            .iter()
            .chain(self.tgt.iter())
            .any(|&i| i as usize >= c.vocab)
        {
            bail!("a token id is outside the vocabulary (size {})", c.vocab);
        }
        if self.pos.iter().any(|&p| p as usize >= rope_len) {
            bail!("a position is beyond the rotary table ({rope_len})");
        }
        Ok(())
    }
}

pub struct LossInfo {
    pub nll_sum: f64,
    pub n: usize,
}

// ------------------------------------------------------------------------------------------------ caches

struct ExpertCache {
    rows: Vec<usize>,
    slot: Vec<usize>,
    xj: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    h: Vec<f32>,
    y: Vec<f32>,
}

pub(crate) struct MoeCache {
    idx: Vec<usize>,
    w: Vec<f32>,
    experts: Vec<Option<ExpertCache>>,
    p: Vec<f32>,
    f: Vec<f32>,
}

enum FfnCache {
    Dense {
        a: Vec<f32>,
        b: Vec<f32>,
        h: Vec<f32>,
    },
    Moe(Option<MoeCache>),
}

struct LayerCache {
    xh1: Vec<f32>,
    inv1: Vec<f32>,
    n1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    aof: Vec<f32>,
    m1: Option<Vec<f32>>,
    xh2: Vec<f32>,
    inv2: Vec<f32>,
    n2: Vec<f32>,
    ffn: FfnCache,
    m2: Option<Vec<f32>>,
}

struct FwdCtx {
    layers: Vec<LayerCache>,
    xhf: Vec<f32>,
    invf: Vec<f32>,
    aux: f64,
}

// ------------------------------------------------------------------------------------------------ the model

#[derive(Clone)]
pub struct Model {
    pub cfg: GptConfig,
    pub names: Vec<String>,
    pub shapes: Vec<Vec<usize>>,
    pub p: Vec<Vec<f32>>,
    pub ix: Ix,
    pub rope: Rope,
}

pub(crate) fn silu_mul(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(&x, &y)| x * sigmoid(x) * y).collect()
}

fn drop_mask(rng: &mut Rng, n: usize, p: f32) -> Vec<f32> {
    let keep = 1.0 / (1.0 - p);
    (0..n)
        .map(|_| if (rng.f64() as f32) >= p { keep } else { 0.0 })
        .collect()
}

impl Model {
    fn assemble(
        cfg: GptConfig,
        names: Vec<String>,
        shapes: Vec<Vec<usize>>,
        p: Vec<Vec<f32>>,
        ix: Ix,
    ) -> Model {
        let rscale = RopeScale::from_config(&cfg.rope_scale_type, cfg.rope_scale_factor);
        let rope = Rope::new_scaled(cfg.head_dim(), cfg.ctx + 1, cfg.rope_theta, rscale);
        Model {
            cfg,
            names,
            shapes,
            p,
            ix,
            rope,
        }
    }

    /// Random initialisation (normal, std `init_std`; residual projections scaled by 1/sqrt(2*n_layer); norms = 1).
    pub fn init(cfg: GptConfig, seed: u64, init_std: f64) -> Result<Model> {
        cfg.validate()?;
        let (names, shapes, ix) = layout(&cfg);
        let mut rng = Rng::new(seed);
        let res_scale = 1.0 / (2.0 * cfg.n_layer as f64).sqrt();
        let mut p = Vec::with_capacity(names.len());
        for (name, shp) in names.iter().zip(&shapes) {
            let n: usize = shp.iter().product();
            if name.ends_with(".n1") || name.ends_with(".n2") || name == "nf" {
                p.push(vec![1.0f32; n]);
            } else {
                let scale = if name.ends_with(".wo") || name.ends_with(".wd") {
                    res_scale
                } else {
                    1.0
                };
                let std = init_std * scale;
                p.push((0..n).map(|_| (rng.normal() * std) as f32).collect());
            }
        }
        Ok(Model::assemble(cfg, names, shapes, p, ix))
    }

    /// Build from named arrays (shapes are checked).
    pub fn from_named(cfg: GptConfig, mut map: HashMap<String, Vec<f32>>) -> Result<Model> {
        cfg.validate()?;
        let (names, shapes, ix) = layout(&cfg);
        let mut p = Vec::with_capacity(names.len());
        for (name, shp) in names.iter().zip(&shapes) {
            let v = map
                .remove(name)
                .ok_or_else(|| anyhow!("parameter '{name}' is missing"))?;
            let want: usize = shp.iter().product();
            if v.len() != want {
                bail!(
                    "parameter '{name}' has {} values, expected {} (shape {:?})",
                    v.len(),
                    want,
                    shp
                );
            }
            p.push(v);
        }
        Ok(Model::assemble(cfg, names, shapes, p, ix))
    }

    pub fn num_params(&self) -> usize {
        self.p.iter().map(|v| v.len()).sum()
    }

    pub fn embedding(&self) -> &[f32] {
        &self.p[self.ix.lm_head.unwrap_or(self.ix.tok_emb)]
    }

    // ---- persistence -------------------------------------------------------------------------------------------------
    pub fn save(&self, path: &Path, meta: &serde_json::Value) -> Result<()> {
        let mut arrays: Vec<(String, Npy)> = Vec::with_capacity(self.p.len() + 1);
        for ((name, shp), v) in self.names.iter().zip(&self.shapes).zip(&self.p) {
            arrays.push((format!("p.{name}"), Npy::f32(shp.clone(), v.clone())));
        }
        let info = serde_json::json!({ "config": self.cfg, "meta": meta });
        arrays.push(("__meta__".to_string(), Npy::u8(serde_json::to_vec(&info)?)));
        npz::save_npz(path, &arrays)
    }

    pub fn load(path: &Path) -> Result<(Model, serde_json::Value)> {
        let mut map = npz::load_npz_map(path)?;
        let meta_arr = map.remove("__meta__").ok_or_else(|| {
            anyhow!(
                "{} has no __meta__ entry: not a Dreams checkpoint",
                path.display()
            )
        })?;
        let raw = meta_arr
            .as_bytes()
            .ok_or_else(|| anyhow!("__meta__ is not a byte array"))?;
        let info: serde_json::Value =
            serde_json::from_slice(raw).context("parsing checkpoint metadata")?;
        let cfg: GptConfig =
            serde_json::from_value(info["config"].clone()).context("parsing checkpoint config")?;
        let mut params = HashMap::new();
        for (k, v) in map {
            if let Some(name) = k.strip_prefix("p.") {
                params.insert(name.to_string(), v.to_f32());
            }
        }
        let model = Model::from_named(cfg, params)
            .with_context(|| format!("loading {}", path.display()))?;
        Ok((
            model,
            info.get("meta").cloned().unwrap_or(serde_json::Value::Null),
        ))
    }

    // ---- forward -----------------------------------------------------------------------------------------------------
    fn rope_heads(&self, x: &mut [f32], pos: &[usize], h: usize, t: usize, hd: usize, back: bool) {
        let rope = &self.rope;
        x.par_chunks_mut(t * hd).enumerate().for_each(|(bh, blk)| {
            let bi = bh / h;
            rope.apply(blk, &pos[bi * t..(bi + 1) * t], back);
        });
    }

    fn forward(
        &self,
        batch: &Batch,
        keep: bool,
        dropout: f32,
        mut rng: Option<&mut Rng>,
    ) -> Result<(Vec<f32>, FwdCtx)> {
        let c = &self.cfg;
        batch.check(c, self.rope.len)?;
        let (b, t) = (batch.b, batch.t);
        let n = b * t;
        let (d, h, hd) = (c.d_model, c.n_head, c.head_dim());
        let eps = c.eps as f32;
        let scale = 1.0 / (hd as f32).sqrt();
        let pos: Vec<usize> = batch.pos.iter().map(|&x| x as usize).collect();
        let tok = &self.p[self.ix.tok_emb];
        let mut x = vec![0f32; n * d];
        for (i, &id) in batch.ids.iter().enumerate() {
            let id = id as usize;
            x[i * d..(i + 1) * d].copy_from_slice(&tok[id * d..(id + 1) * d]);
        }
        let mut layers = Vec::new();
        let mut aux_total = 0f64;
        for lx in &self.ix.layers {
            let (n1, xh1, inv1) = rms_forward(&x, &self.p[lx.n1], n, d, eps);
            let mut q = vec![0f32; n * d];
            let mut k = vec![0f32; n * d];
            let mut v = vec![0f32; n * d];
            matmul(&n1, &self.p[lx.wq], &mut q, n, d, d, false);
            matmul(&n1, &self.p[lx.wk], &mut k, n, d, d, false);
            matmul(&n1, &self.p[lx.wv], &mut v, n, d, d, false);
            let mut qh = to_heads(&q, b, t, h, hd);
            let mut kh = to_heads(&k, b, t, h, hd);
            let vh = to_heads(&v, b, t, h, hd);
            self.rope_heads(&mut qh, &pos, h, t, hd, false);
            self.rope_heads(&mut kh, &pos, h, t, hd, false);
            let mut aoh = vec![0f32; b * h * t * hd];
            attn_forward_all(&qh, &kh, &vh, &batch.seg, h, t, hd, scale, &mut aoh);
            let aof = from_heads(&aoh, b, t, h, hd);
            let mut att = vec![0f32; n * d];
            matmul(&aof, &self.p[lx.wo], &mut att, n, d, d, false);
            let m1 = match (dropout > 0.0, rng.as_mut()) {
                (true, Some(r)) => {
                    let m = drop_mask(r, n * d, dropout);
                    att.iter_mut().zip(&m).for_each(|(a, mm)| *a *= *mm);
                    Some(m)
                }
                _ => None,
            };
            let x_mid: Vec<f32> = x.iter().zip(&att).map(|(a, b)| a + b).collect();
            let (n2, xh2, inv2) = rms_forward(&x_mid, &self.p[lx.n2], n, d, eps);
            let (mut mlp, ffn_cache) = match &lx.ffn {
                FfnIx::Dense { wg, wu, wd } => {
                    let f = c.ffn;
                    let mut a = vec![0f32; n * f];
                    let mut bb = vec![0f32; n * f];
                    matmul(&n2, &self.p[*wg], &mut a, n, d, f, false);
                    matmul(&n2, &self.p[*wu], &mut bb, n, d, f, false);
                    let hh = silu_mul(&a, &bb);
                    let mut out = vec![0f32; n * d];
                    matmul(&hh, &self.p[*wd], &mut out, n, f, d, false);
                    (out, FfnCache::Dense { a, b: bb, h: hh })
                }
                FfnIx::Moe { rt, experts } => {
                    let (out, cache, aux) = moe_forward(c, &self.p, *rt, experts, &n2, n, keep);
                    aux_total += aux;
                    (out, FfnCache::Moe(cache))
                }
            };
            let m2 = match (dropout > 0.0, rng.as_mut()) {
                (true, Some(r)) => {
                    let m = drop_mask(r, n * d, dropout);
                    mlp.iter_mut().zip(&m).for_each(|(a, mm)| *a *= *mm);
                    Some(m)
                }
                _ => None,
            };
            let x_new: Vec<f32> = x_mid.iter().zip(&mlp).map(|(a, b)| a + b).collect();
            if keep {
                layers.push(LayerCache {
                    xh1,
                    inv1,
                    n1,
                    q: qh,
                    k: kh,
                    v: vh,
                    aof,
                    m1,
                    xh2,
                    inv2,
                    n2,
                    ffn: ffn_cache,
                    m2,
                });
            }
            x = x_new;
        }
        let (xf, xhf, invf) = rms_forward(&x, &self.p[self.ix.nf], n, d, eps);
        Ok((
            xf,
            FwdCtx {
                layers,
                xhf,
                invf,
                aux: aux_total,
            },
        ))
    }

    // ---- loss head ---------------------------------------------------------------------------------------------------
    /// Weighted NLL over the rows with w != 0, in chunks. Returns (sum w*nll, sum nll, rows, dxf, dE).
    fn head(
        &self,
        xf: &[f32],
        tgt: &[u32],
        w: &[f32],
        want_grad: bool,
    ) -> (f64, f64, usize, Option<Vec<f32>>, Option<Vec<f32>>) {
        let c = &self.cfg;
        let (d, v) = (c.d_model, c.vocab);
        let n = w.len();
        let e = self.embedding();
        let sel: Vec<usize> = (0..n).filter(|&i| w[i] != 0.0).collect();
        let mut dxf = if want_grad {
            Some(vec![0f32; n * d])
        } else {
            None
        };
        let mut de = if want_grad {
            Some(vec![0f32; v * d])
        } else {
            None
        };
        if sel.is_empty() {
            return (0.0, 0.0, 0, dxf, de);
        }
        let chunk = std::cmp::max(128, (1usize << 24) / v);
        let (mut loss_w, mut loss_u) = (0f64, 0f64);
        for s in (0..sel.len()).step_by(chunk) {
            let rows = &sel[s..(s + chunk).min(sel.len())];
            let m = rows.len();
            let mut xc = vec![0f32; m * d];
            for (ri, &r) in rows.iter().enumerate() {
                xc[ri * d..(ri + 1) * d].copy_from_slice(&xf[r * d..(r + 1) * d]);
            }
            let mut lg = vec![0f32; m * v];
            matmul_nt(&xc, e, &mut lg, m, d, v, false);
            let (cw, cu) = lg
                .par_chunks_mut(v)
                .enumerate()
                .map(|(ri, row)| {
                    let tg = tgt[rows[ri]] as usize;
                    let wi = w[rows[ri]];
                    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0f32;
                    for x in row.iter_mut() {
                        *x -= mx;
                        z += x.exp();
                    }
                    let lp = row[tg] - z.ln();
                    if want_grad {
                        for x in row.iter_mut() {
                            *x = x.exp() / z;
                        }
                        row[tg] -= 1.0;
                        for x in row.iter_mut() {
                            *x *= wi;
                        }
                    }
                    (-(wi as f64) * lp as f64, -(lp as f64))
                })
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            loss_w += cw;
            loss_u += cu;
            if want_grad {
                let mut tmp = vec![0f32; m * d];
                matmul(&lg, e, &mut tmp, m, v, d, false);
                let dx = dxf.as_mut().unwrap();
                for (ri, &r) in rows.iter().enumerate() {
                    dx[r * d..(r + 1) * d].copy_from_slice(&tmp[ri * d..(ri + 1) * d]);
                }
                matmul_tn(&lg, &xc, de.as_mut().unwrap(), v, m, d, true);
            }
        }
        (loss_w, loss_u, sel.len(), dxf, de)
    }

    /// Unweighted negative log-likelihood summed over the positions with w != 0 (no dropout, no auxiliary loss).
    pub fn eval_nll(&self, batch: &Batch) -> Result<(f64, usize)> {
        let (xf, _) = self.forward(batch, false, 0.0, None)?;
        let (_, loss_u, n, _, _) = self.head(&xf, &batch.tgt, &batch.w, false);
        Ok((loss_u, n))
    }

    /// Per-row summed weighted log-probability (used by DPO / preference optimization).
    pub fn sequence_logprobs(&self, batch: &Batch) -> Result<Vec<f64>> {
        let (xf, _) = self.forward(batch, false, 0.0, None)?;
        let c = &self.cfg;
        let (d, v) = (c.d_model, c.vocab);
        let e = self.embedding();
        let mut out = vec![0.0f64; batch.b];
        for (r, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for t in 0..batch.t {
                let idx = r * batch.t + t;
                let wi = batch.w[idx] as f64;
                if wi == 0.0 {
                    continue;
                }
                let mut lg = vec![0f32; v];
                matmul_nt(&xf[idx * d..(idx + 1) * d], e, &mut lg, 1, d, v, false);
                let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f64;
                for &x in &lg {
                    z += ((x - mx) as f64).exp();
                }
                let tg = batch.tgt[idx] as usize;
                let lp = (lg[tg] - mx) as f64 - z.ln();
                sum += wi * lp;
            }
            *slot = sum;
        }
        Ok(out)
    }

    /// Clone parameters into a name -> tensor map.
    pub fn named_params(&self) -> HashMap<String, Vec<f32>> {
        self.names
            .iter()
            .cloned()
            .zip(self.p.iter().cloned())
            .collect()
    }

    // ---- loss + gradients --------------------------------------------------------------------------------------------
    /// Returns (weighted loss incl. the MoE balancing term, gradients (same order as `self.p`), info).
    pub fn loss_and_grads(
        &self,
        batch: &Batch,
        dropout: f32,
        rng: Option<&mut Rng>,
    ) -> Result<(f64, Vec<Vec<f32>>, LossInfo)> {
        let c = &self.cfg;
        let (xf, ctx) = self.forward(batch, true, dropout, rng)?;
        let (b, t) = (batch.b, batch.t);
        let n = b * t;
        let (d, h, hd, f) = (c.d_model, c.n_head, c.head_dim(), c.ffn);
        let (loss_w, loss_u, nsel, dxf, de_head) = self.head(&xf, &batch.tgt, &batch.w, true);
        let loss = loss_w + ctx.aux;
        let mut grads: Vec<Vec<f32>> = self.p.iter().map(|v| vec![0f32; v.len()]).collect();
        let (mut dx, dnf) = rms_backward(
            &dxf.unwrap(),
            &self.p[self.ix.nf],
            &ctx.xhf,
            &ctx.invf,
            n,
            d,
        );
        grads[self.ix.nf] = dnf;
        let scale = 1.0 / (hd as f32).sqrt();
        let pos: Vec<usize> = batch.pos.iter().map(|&x| x as usize).collect();
        for l in (0..c.n_layer).rev() {
            let ly = &ctx.layers[l];
            let lx = &self.ix.layers[l];
            // ---- feed-forward branch
            let dmf: Vec<f32> = match &ly.m2 {
                Some(m) => dx.iter().zip(m).map(|(a, b)| a * b).collect(),
                None => dx.clone(),
            };
            let mut dn2 = vec![0f32; n * d];
            match (&lx.ffn, &ly.ffn) {
                (FfnIx::Dense { wg, wu, wd }, FfnCache::Dense { a, b: bb, h: hh }) => {
                    matmul_tn(hh, &dmf, &mut grads[*wd], f, n, d, true);
                    let mut dh = vec![0f32; n * f];
                    matmul_nt(&dmf, &self.p[*wd], &mut dh, n, d, f, false);
                    let mut da = vec![0f32; n * f];
                    let mut db = vec![0f32; n * f];
                    for i in 0..n * f {
                        let sg = sigmoid(a[i]);
                        db[i] = dh[i] * a[i] * sg;
                        da[i] = dh[i] * bb[i] * (sg * (1.0 + a[i] * (1.0 - sg)));
                    }
                    matmul_tn(&ly.n2, &da, &mut grads[*wg], d, n, f, true);
                    matmul_tn(&ly.n2, &db, &mut grads[*wu], d, n, f, true);
                    matmul_nt(&da, &self.p[*wg], &mut dn2, n, f, d, false);
                    matmul_nt(&db, &self.p[*wu], &mut dn2, n, f, d, true);
                }
                (FfnIx::Moe { rt, experts }, FfnCache::Moe(Some(mc))) => {
                    moe_backward(
                        c, &self.p, *rt, experts, &dmf, &ly.n2, mc, n, &mut grads, &mut dn2,
                    );
                }
                _ => bail!("internal error: feed-forward cache does not match the layer type"),
            }
            let (dxm, dn2w) = rms_backward(&dn2, &self.p[lx.n2], &ly.xh2, &ly.inv2, n, d);
            grads[lx.n2] = dn2w;
            let dx_mid: Vec<f32> = dx.iter().zip(&dxm).map(|(a, b)| a + b).collect();
            // ---- attention branch
            let dof: Vec<f32> = match &ly.m1 {
                Some(m) => dx_mid.iter().zip(m).map(|(a, b)| a * b).collect(),
                None => dx_mid.clone(),
            };
            matmul_tn(&ly.aof, &dof, &mut grads[lx.wo], d, n, d, true);
            let mut dao = vec![0f32; n * d];
            matmul_nt(&dof, &self.p[lx.wo], &mut dao, n, d, d, false);
            let daoh = to_heads(&dao, b, t, h, hd);
            let mut dq = vec![0f32; b * h * t * hd];
            let mut dk = vec![0f32; b * h * t * hd];
            let mut dv = vec![0f32; b * h * t * hd];
            attn_backward_all(
                &ly.q, &ly.k, &ly.v, &daoh, &batch.seg, h, t, hd, scale, &mut dq, &mut dk, &mut dv,
            );
            self.rope_heads(&mut dq, &pos, h, t, hd, true);
            self.rope_heads(&mut dk, &pos, h, t, hd, true);
            let dqf = from_heads(&dq, b, t, h, hd);
            let dkf = from_heads(&dk, b, t, h, hd);
            let dvf = from_heads(&dv, b, t, h, hd);
            matmul_tn(&ly.n1, &dqf, &mut grads[lx.wq], d, n, d, true);
            matmul_tn(&ly.n1, &dkf, &mut grads[lx.wk], d, n, d, true);
            matmul_tn(&ly.n1, &dvf, &mut grads[lx.wv], d, n, d, true);
            let mut dn1 = vec![0f32; n * d];
            matmul_nt(&dqf, &self.p[lx.wq], &mut dn1, n, d, d, false);
            matmul_nt(&dkf, &self.p[lx.wk], &mut dn1, n, d, d, true);
            matmul_nt(&dvf, &self.p[lx.wv], &mut dn1, n, d, d, true);
            let (dxa, dn1w) = rms_backward(&dn1, &self.p[lx.n1], &ly.xh1, &ly.inv1, n, d);
            grads[lx.n1] = dn1w;
            dx = dx_mid.iter().zip(&dxa).map(|(a, b)| a + b).collect();
        }
        let head_ix = self.ix.lm_head.unwrap_or(self.ix.tok_emb);
        let de = de_head.unwrap();
        grads[head_ix]
            .iter_mut()
            .zip(&de)
            .for_each(|(g, x)| *g += *x);
        let te = &mut grads[self.ix.tok_emb];
        for (i, &id) in batch.ids.iter().enumerate() {
            let id = id as usize;
            for j in 0..d {
                te[id * d + j] += dx[i * d + j];
            }
        }
        Ok((
            loss,
            grads,
            LossInfo {
                nll_sum: loss_u,
                n: nsel,
            },
        ))
    }
}

// ------------------------------------------------------------------------------------------------ attention kernels (with backward recomputation)

fn attn_forward_all(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seg: &[u32],
    h: usize,
    t: usize,
    hd: usize,
    scale: f32,
    ao: &mut [f32],
) {
    ao.par_chunks_mut(t * hd).enumerate().for_each(|(bh, ac)| {
        let bi = bh / h;
        let r = bh * t * hd..(bh + 1) * t * hd;
        attn_block_forward(
            &q[r.clone()],
            &k[r.clone()],
            &v[r],
            &seg[bi * t..(bi + 1) * t],
            t,
            hd,
            scale,
            ac,
        );
    });
}

/// One (batch, head) block. Uses O(t) row scratch rather than O(t^2) per layer.
fn attn_block_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seg: &[u32],
    t: usize,
    hd: usize,
    scale: f32,
    ao: &mut [f32],
) {
    let mut prow = vec![0f32; t];
    for i in 0..t {
        let qi = &q[i * hd..(i + 1) * hd];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..=i {
            if seg[j] == seg[i] {
                let s = dot(qi, &k[j * hd..(j + 1) * hd]) * scale;
                prow[j] = s;
                if s > mx {
                    mx = s;
                }
            }
        }
        let mut sum = 0f32;
        for j in 0..=i {
            if seg[j] == seg[i] {
                let e = (prow[j] - mx).exp();
                prow[j] = e;
                sum += e;
            }
        }
        let inv = 1.0 / sum;
        let aoi = &mut ao[i * hd..(i + 1) * hd];
        for j in 0..=i {
            if seg[j] == seg[i] {
                let pj = prow[j] * inv;
                let vj = &v[j * hd..(j + 1) * hd];
                for dd in 0..hd {
                    aoi[dd] += pj * vj[dd];
                }
            }
        }
    }
}

fn attn_backward_all(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dao: &[f32],
    seg: &[u32],
    h: usize,
    t: usize,
    hd: usize,
    scale: f32,
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    dq.par_chunks_mut(t * hd)
        .zip(dk.par_chunks_mut(t * hd))
        .zip(dv.par_chunks_mut(t * hd))
        .enumerate()
        .for_each(|(bh, ((dqc, dkc), dvc))| {
            let bi = bh / h;
            let r = bh * t * hd..(bh + 1) * t * hd;
            attn_block_backward(
                &q[r.clone()],
                &k[r.clone()],
                &v[r.clone()],
                &dao[r],
                &seg[bi * t..(bi + 1) * t],
                t,
                hd,
                scale,
                dqc,
                dkc,
                dvc,
            );
        });
}

fn attn_block_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dao: &[f32],
    seg: &[u32],
    t: usize,
    hd: usize,
    scale: f32,
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    let mut prow = vec![0f32; t];
    let mut dp = vec![0f32; t];
    for i in 0..t {
        let qi = &q[i * hd..(i + 1) * hd];
        let dai = &dao[i * hd..(i + 1) * hd];
        // Recompute causal softmax row i on the fly
        let mut mx = f32::NEG_INFINITY;
        for j in 0..=i {
            if seg[j] == seg[i] {
                let s = dot(qi, &k[j * hd..(j + 1) * hd]) * scale;
                prow[j] = s;
                if s > mx {
                    mx = s;
                }
            }
        }
        let mut sum = 0f32;
        for j in 0..=i {
            if seg[j] == seg[i] {
                let e = (prow[j] - mx).exp();
                prow[j] = e;
                sum += e;
            }
        }
        let inv = 1.0 / sum;
        for j in 0..=i {
            if seg[j] == seg[i] {
                prow[j] *= inv;
            }
        }
        let mut dpp = 0f32;
        for j in 0..=i {
            if seg[j] == seg[i] {
                dp[j] = dot(dai, &v[j * hd..(j + 1) * hd]);
                dpp += dp[j] * prow[j];
                for dd in 0..hd {
                    dv[j * hd + dd] += prow[j] * dai[dd];
                }
            }
        }
        for j in 0..=i {
            if seg[j] == seg[i] {
                let ds = prow[j] * (dp[j] - dpp) * scale;
                for dd in 0..hd {
                    dq[i * hd + dd] += ds * k[j * hd + dd];
                    dk[j * hd + dd] += ds * q[i * hd + dd];
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ mixture of experts

/// Mixture-of-experts feed-forward for the rows of `n2f` (N, D). Each row goes to its top_k experts (by router logit), the k logits are
/// soft-maxed into gates summing to 1, and the output is the gate-weighted sum of the chosen SwiGLU experts' outputs. Identical experts
/// therefore give exactly the dense feed-forward's output whatever the router says (that is what makes `grow.to_moe` function-preserving).
/// Returns (output, cache when `keep`, auxiliary load-balancing loss when `keep`).
pub(crate) fn moe_forward(
    c: &GptConfig,
    p: &[Vec<f32>],
    rt: usize,
    experts: &[[usize; 3]],
    n2f: &[f32],
    n: usize,
    keep: bool,
) -> (Vec<f32>, Option<MoeCache>, f64) {
    let (e, kk, d, f) = (c.n_experts, c.top_k, c.d_model, c.ffn);
    let mut g = vec![0f32; n * e];
    matmul(n2f, &p[rt], &mut g, n, d, e, false);
    let mut idx = vec![0usize; n * kk];
    let mut w = vec![0f32; n * kk];
    for r in 0..n {
        let row = &g[r * e..(r + 1) * e];
        let sel: Vec<usize> = if kk < e {
            let mut o: Vec<usize> = (0..e).collect();
            o.sort_by(|&a, &b| {
                row[b]
                    .partial_cmp(&row[a])
                    .unwrap_or(Ordering::Equal)
                    .then(a.cmp(&b))
            });
            o.truncate(kk);
            o
        } else {
            (0..e).collect()
        };
        let mx = sel
            .iter()
            .map(|&j| row[j])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0f32;
        for (s, &j) in sel.iter().enumerate() {
            idx[r * kk + s] = j;
            let ex = (row[j] - mx).exp();
            w[r * kk + s] = ex;
            z += ex;
        }
        for s in 0..kk {
            w[r * kk + s] /= z;
        }
    }
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); e];
    for r in 0..n {
        for s in 0..kk {
            by_expert[idx[r * kk + s]].push((r, s));
        }
    }
    let mut out = vec![0f32; n * d];
    let mut caches: Vec<Option<ExpertCache>> = Vec::with_capacity(e);
    for (j, list) in by_expert.iter().enumerate() {
        if list.is_empty() {
            caches.push(None);
            continue;
        }
        let m = list.len();
        let [wg, wu, wd] = experts[j];
        let mut xj = vec![0f32; m * d];
        for (i, &(r, _)) in list.iter().enumerate() {
            xj[i * d..(i + 1) * d].copy_from_slice(&n2f[r * d..(r + 1) * d]);
        }
        let mut a = vec![0f32; m * f];
        let mut b = vec![0f32; m * f];
        matmul(&xj, &p[wg], &mut a, m, d, f, false);
        matmul(&xj, &p[wu], &mut b, m, d, f, false);
        let h = silu_mul(&a, &b);
        let mut y = vec![0f32; m * d];
        matmul(&h, &p[wd], &mut y, m, f, d, false);
        for (i, &(r, s)) in list.iter().enumerate() {
            let gw = w[r * kk + s];
            for dd in 0..d {
                out[r * d + dd] += gw * y[i * d + dd];
            }
        }
        if keep {
            caches.push(Some(ExpertCache {
                rows: list.iter().map(|x| x.0).collect(),
                slot: list.iter().map(|x| x.1).collect(),
                xj,
                a,
                b,
                h,
                y,
            }));
        } else {
            caches.push(None);
        }
    }
    if !keep {
        return (out, None, 0.0);
    }
    // softmax over ALL router logits: the balancing loss and its gradient use it
    let mut pm = vec![0f32; n * e];
    for r in 0..n {
        let row = &g[r * e..(r + 1) * e];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0f32;
        for j in 0..e {
            let ex = (row[j] - mx).exp();
            pm[r * e + j] = ex;
            z += ex;
        }
        for j in 0..e {
            pm[r * e + j] /= z;
        }
    }
    let mut mean = vec![0f64; e];
    for r in 0..n {
        for j in 0..e {
            mean[j] += pm[r * e + j] as f64;
        }
    }
    mean.iter_mut().for_each(|x| *x /= n as f64);
    let mut fcount = vec![0f32; e];
    for &j in &idx {
        fcount[j] += 1.0;
    }
    fcount.iter_mut().for_each(|x| *x /= (n * kk) as f32);
    let aux = if c.moe_aux != 0.0 {
        c.moe_aux * e as f64 * (0..e).map(|j| fcount[j] as f64 * mean[j]).sum::<f64>()
    } else {
        0.0
    };
    (
        out,
        Some(MoeCache {
            idx,
            w,
            experts: caches,
            p: pm,
            f: fcount,
        }),
        aux,
    )
}

/// Gradient of [`moe_forward`] (and of its load-balancing loss) w.r.t. its input and parameters. Adds into `grads` and `dn2`.
#[allow(clippy::too_many_arguments)]
fn moe_backward(
    c: &GptConfig,
    p: &[Vec<f32>],
    rt: usize,
    experts: &[[usize; 3]],
    dmf: &[f32],
    n2f: &[f32],
    mc: &MoeCache,
    n: usize,
    grads: &mut [Vec<f32>],
    dn2: &mut [f32],
) {
    let (e, kk, d, f) = (c.n_experts, c.top_k, c.d_model, c.ffn);
    let mut dw = vec![0f32; n * kk];
    for (j, ex) in mc.experts.iter().enumerate() {
        let Some(ec) = ex else { continue };
        let [wg, wu, wd] = experts[j];
        let m = ec.rows.len();
        let mut dy = vec![0f32; m * d];
        for i in 0..m {
            let (r, s) = (ec.rows[i], ec.slot[i]);
            let wj = mc.w[r * kk + s];
            let mut acc = 0f32;
            for dd in 0..d {
                let dm = dmf[r * d + dd];
                dy[i * d + dd] = wj * dm;
                acc += dm * ec.y[i * d + dd];
            }
            dw[r * kk + s] = acc;
        }
        matmul_tn(&ec.h, &dy, &mut grads[wd], f, m, d, true);
        let mut dh = vec![0f32; m * f];
        matmul_nt(&dy, &p[wd], &mut dh, m, d, f, false);
        let mut da = vec![0f32; m * f];
        let mut db = vec![0f32; m * f];
        for i in 0..m * f {
            let sg = sigmoid(ec.a[i]);
            db[i] = dh[i] * ec.a[i] * sg;
            da[i] = dh[i] * ec.b[i] * (sg * (1.0 + ec.a[i] * (1.0 - sg)));
        }
        matmul_tn(&ec.xj, &da, &mut grads[wg], d, m, f, true);
        matmul_tn(&ec.xj, &db, &mut grads[wu], d, m, f, true);
        let mut back = vec![0f32; m * d];
        matmul_nt(&da, &p[wg], &mut back, m, f, d, false);
        matmul_nt(&db, &p[wu], &mut back, m, f, d, true);
        for i in 0..m {
            let r = ec.rows[i];
            for dd in 0..d {
                dn2[r * d + dd] += back[i * d + dd];
            }
        }
    }
    // softmax Jacobian over the selected logits
    let mut dg = vec![0f32; n * e];
    for r in 0..n {
        let mut s = 0f32;
        for k in 0..kk {
            s += mc.w[r * kk + k] * dw[r * kk + k];
        }
        for k in 0..kk {
            dg[r * e + mc.idx[r * kk + k]] += mc.w[r * kk + k] * (dw[r * kk + k] - s);
        }
    }
    if c.moe_aux != 0.0 {
        // d/dg of moe_aux * E * sum_j f_j * mean_n(P_nj), f treated as a constant (Switch Transformer's balancing loss)
        let coef = (c.moe_aux * e as f64 / n as f64) as f32;
        for r in 0..n {
            let mut s = 0f32;
            for j in 0..e {
                s += mc.p[r * e + j] * coef * mc.f[j];
            }
            for j in 0..e {
                dg[r * e + j] += mc.p[r * e + j] * (coef * mc.f[j] - s);
            }
        }
    }
    matmul_tn(n2f, &dg, &mut grads[rt], d, n, e, true);
    matmul_nt(&dg, &p[rt], dn2, n, e, d, true);
}

// ------------------------------------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_batch(cfg: &GptConfig, seed: u64) -> Batch {
        let (b, t) = (2usize, 8usize);
        let mut rng = Rng::new(seed);
        let n = b * t;
        let ids: Vec<u32> = (0..n).map(|_| rng.below(cfg.vocab) as u32).collect();
        let tgt: Vec<u32> = (0..n).map(|_| rng.below(cfg.vocab) as u32).collect();
        let mut w = vec![1f32; n];
        w[0] = 0.0;
        w[9] = 0.5;
        let seg: Vec<u32> = (0..n).map(|i| if i % t < 5 { 1 } else { 2 }).collect();
        let pos: Vec<u32> = (0..n)
            .map(|i| {
                if i % t < 5 {
                    (i % t) as u32
                } else {
                    (i % t - 5) as u32
                }
            })
            .collect();
        Batch {
            b,
            t,
            ids,
            tgt,
            w,
            pos,
            seg,
        }
    }

    /// Central finite differences on a few entries of a few parameters, in f32 with a large step: coarse but catches a wrong formula.
    fn fd_check(cfg: GptConfig) {
        let model = Model::init(cfg, 11, 0.3).unwrap();
        let batch = tiny_batch(&model.cfg, 5);
        let (_, grads, _) = model.loss_and_grads(&batch, 0.0, None).unwrap();
        let loss_of = |m: &Model| -> f64 {
            let (l, _, _) = m.loss_and_grads(&batch, 0.0, None).unwrap();
            l
        };
        let mut checked = 0;
        for (pi, name) in model.names.iter().enumerate() {
            // the largest-gradient entries are the ones where relative error is meaningful
            let mut order: Vec<usize> = (0..grads[pi].len()).collect();
            order.sort_by(|&a, &b| grads[pi][b].abs().partial_cmp(&grads[pi][a].abs()).unwrap());
            for &j in order.iter().take(2) {
                let g = grads[pi][j] as f64;
                if g.abs() < 1e-3 {
                    continue;
                }
                let eps = 1e-2f32;
                let mut plus = model.clone();
                plus.p[pi][j] += eps;
                let mut minus = model.clone();
                minus.p[pi][j] -= eps;
                let fd = (loss_of(&plus) - loss_of(&minus)) / (2.0 * eps as f64);
                let rel = (fd - g).abs() / (g.abs() + fd.abs() + 1e-6);
                assert!(rel < 0.05, "gradient of {name}[{j}]: analytic {g:.5} vs finite-difference {fd:.5} (rel {rel:.3})");
                checked += 1;
            }
        }
        assert!(
            checked > 8,
            "too few gradient entries were checked ({checked})"
        );
    }

    #[test]
    fn gradients_match_finite_differences_dense() {
        fd_check(GptConfig::new(24, 16, 2, 2, 24, 16));
    }

    #[test]
    fn gradients_match_finite_differences_untied() {
        let mut c = GptConfig::new(20, 12, 1, 3, 16, 16);
        c.tie = false;
        fd_check(c);
    }

    #[test]
    fn gradients_match_finite_differences_moe() {
        // top_k == n_experts keeps the function smooth (a discrete top-k choice can flip under a finite-difference step);
        // the real top-2-of-3 routing is checked against the Python implementation in tests/golden.rs
        let mut c = GptConfig::new(24, 16, 1, 2, 12, 16);
        c.n_experts = 3;
        c.top_k = 3;
        fd_check(c);
    }

    #[test]
    fn documents_in_one_row_do_not_see_each_other() {
        let cfg = GptConfig::new(24, 16, 2, 2, 24, 16);
        let model = Model::init(cfg, 2, 0.3).unwrap();
        let mut a = tiny_batch(&model.cfg, 9);
        let (nll_a, _) = model.eval_nll(&a).unwrap();
        // change a token of the FIRST document's early part; the second document's targets must not change
        let mut only_second = a.clone();
        only_second.w.iter_mut().enumerate().for_each(|(i, w)| {
            if i % 8 < 5 {
                *w = 0.0;
            }
        });
        let (before, _) = model.eval_nll(&only_second).unwrap();
        a.ids[1] = (a.ids[1] + 1) % model.cfg.vocab as u32;
        only_second.ids[1] = a.ids[1];
        let (after, _) = model.eval_nll(&only_second).unwrap();
        assert!(
            (before - after).abs() < 1e-5,
            "second document changed when only the first did: {before} vs {after}"
        );
        let _ = nll_a;
    }

    #[test]
    fn save_and_load_round_trip() {
        let cfg = GptConfig::new(24, 16, 1, 2, 24, 16);
        let model = Model::init(cfg, 3, 0.1).unwrap();
        let dir = std::env::temp_dir().join(format!("dreams_model_rt_{}", std::process::id()));
        let path = dir.join("m.npz");
        model.save(&path, &serde_json::json!({"step": 7})).unwrap();
        let (back, meta) = Model::load(&path).unwrap();
        assert_eq!(back.cfg, model.cfg);
        assert_eq!(back.p, model.p);
        assert_eq!(meta["step"], 7);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
