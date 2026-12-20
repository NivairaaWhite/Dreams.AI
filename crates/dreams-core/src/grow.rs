//! Function-preserving model growth (Net2Net-style) and MoE conversion.
//!
//! A grown model computes the exact same function (same logits and loss) as the original model,
//! then training continues with the new capacity ready to specialize.

use crate::model::{count_params, GptConfig, Model};
use crate::rng::Rng;
use anyhow::{bail, Result};
use std::collections::HashMap;

fn tensor_std(a: &[f32], default: f64) -> f64 {
    if a.is_empty() {
        return default;
    }
    let mean = a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
    let var = a.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
    let s = var.sqrt();
    if s > 1e-8 {
        s
    } else {
        default
    }
}

fn grow_heads(
    p: &HashMap<String, Vec<f32>>,
    c: &GptConfig,
    k: usize,
    rng: &mut Rng,
) -> (HashMap<String, Vec<f32>>, GptConfig) {
    let hd = c.head_dim();
    let d = c.d_model;
    let d2 = d + k * hd;
    let scale = (d as f64 / d2 as f64).sqrt() as f32;
    let mut q = HashMap::new();
    for (name, a) in p {
        if name == "tok_emb" || name == "lm_head" {
            let rows = c.vocab;
            let mut w = vec![0f32; rows * d2];
            for r in 0..rows {
                w[r * d2..r * d2 + d].copy_from_slice(&a[r * d..(r + 1) * d]);
            }
            q.insert(name.clone(), w);
        } else if name == "nf" || name.ends_with(".n1") || name.ends_with(".n2") {
            let mut w = vec![1.0f32; d2];
            for i in 0..d {
                w[i] = a[i] * scale;
            }
            q.insert(name.clone(), w);
        } else if name.ends_with(".wq") || name.ends_with(".wk") || name.ends_with(".wv") {
            let mut w = vec![0f32; d2 * d2];
            let s = tensor_std(a, 0.02);
            for r in 0..d2 {
                for col in 0..d2 {
                    if r < d && col < d {
                        w[r * d2 + col] = a[r * d + col];
                    } else {
                        w[r * d2 + col] = (rng.normal() * s) as f32;
                    }
                }
            }
            q.insert(name.clone(), w);
        } else if name.ends_with(".wo") {
            let mut w = vec![0f32; d2 * d2];
            for r in 0..d {
                w[r * d2..r * d2 + d].copy_from_slice(&a[r * d..(r + 1) * d]);
            }
            q.insert(name.clone(), w);
        } else if name.ends_with(".wg") || name.ends_with(".wu") {
            let f = c.ffn;
            let mut w = vec![0f32; d2 * f];
            w[..d * f].copy_from_slice(a);
            let s = tensor_std(a, 0.02);
            for v in &mut w[d * f..] {
                *v = (rng.normal() * s) as f32;
            }
            q.insert(name.clone(), w);
        } else if name.ends_with(".wd") {
            let f = c.ffn;
            let mut w = vec![0f32; f * d2];
            for r in 0..f {
                w[r * d2..r * d2 + d].copy_from_slice(&a[r * d..(r + 1) * d]);
            }
            q.insert(name.clone(), w);
        }
    }
    let mut cfg = c.clone();
    cfg.d_model = d2;
    cfg.n_head = c.n_head + k;
    cfg.eps = c.eps * (d as f64 / d2 as f64);
    (q, cfg)
}

fn grow_ffn(
    p: &HashMap<String, Vec<f32>>,
    c: &GptConfig,
    extra: usize,
    rng: &mut Rng,
) -> (HashMap<String, Vec<f32>>, GptConfig) {
    let mut q = p.clone();
    let d = c.d_model;
    let f = c.ffn;
    let f2 = f + extra;
    for l in 0..c.n_layer {
        let wg = &p[&format!("b{l}.wg")];
        let wu = &p[&format!("b{l}.wu")];
        let wd = &p[&format!("b{l}.wd")];
        let sg = tensor_std(wg, 0.02);
        let su = tensor_std(wu, 0.02);
        let mut nwg = vec![0f32; d * f2];
        let mut nwu = vec![0f32; d * f2];
        for r in 0..d {
            nwg[r * f2..r * f2 + f].copy_from_slice(&wg[r * f..(r + 1) * f]);
            nwu[r * f2..r * f2 + f].copy_from_slice(&wu[r * f..(r + 1) * f]);
            for col in f..f2 {
                nwg[r * f2 + col] = (rng.normal() * sg) as f32;
                nwu[r * f2 + col] = (rng.normal() * su) as f32;
            }
        }
        let mut nwd = vec![0f32; f2 * d];
        nwd[..f * d].copy_from_slice(wd);
        q.insert(format!("b{l}.wg"), nwg);
        q.insert(format!("b{l}.wu"), nwu);
        q.insert(format!("b{l}.wd"), nwd);
    }
    let mut cfg = c.clone();
    cfg.ffn = f2;
    (q, cfg)
}

fn grow_layers(
    p: &HashMap<String, Vec<f32>>,
    c: &GptConfig,
    n: usize,
    at: Option<usize>,
    init: &str,
    rng: &mut Rng,
) -> Result<(HashMap<String, Vec<f32>>, GptConfig)> {
    let l_old = c.n_layer;
    let pos = at.unwrap_or(l_old);
    if pos > l_old {
        bail!("layer insertion position {pos} exceeds n_layer {l_old}");
    }
    let mut q: HashMap<String, Vec<f32>> = HashMap::new();
    for (k, v) in p {
        if !k.starts_with('b') {
            q.insert(k.clone(), v.clone());
        }
    }
    let keys = ["n1", "wq", "wk", "wv", "wo", "n2", "wg", "wu", "wd"];
    for i in 0..l_old {
        let dst = if i < pos { i } else { i + n };
        for key in keys {
            if let Some(v) = p.get(&format!("b{i}.{key}")) {
                q.insert(format!("b{dst}.{key}"), v.clone());
            }
        }
    }
    for j in 0..n {
        let dst = pos + j;
        let ref_layer = pos.saturating_sub(1);
        for key in ["n1", "wq", "wk", "wv", "n2", "wg", "wu"] {
            let ref_w = &p[&format!("b{ref_layer}.{key}")];
            if init == "copy" {
                q.insert(format!("b{dst}.{key}"), ref_w.clone());
            } else if key == "n1" || key == "n2" {
                q.insert(format!("b{dst}.{key}"), vec![1.0f32; ref_w.len()]);
            } else {
                let s = tensor_std(ref_w, 0.02);
                q.insert(
                    format!("b{dst}.{key}"),
                    (0..ref_w.len())
                        .map(|_| (rng.normal() * s) as f32)
                        .collect(),
                );
            }
        }
        q.insert(format!("b{dst}.wo"), vec![0f32; p["b0.wo"].len()]);
        q.insert(format!("b{dst}.wd"), vec![0f32; p["b0.wd"].len()]);
    }
    let mut cfg = c.clone();
    cfg.n_layer = l_old + n;
    Ok((q, cfg))
}

/// Widen `d_model` to `target_d` while keeping `n_head` fixed (widening each head from `hd` to `hd2`).
fn grow_width_head_dim(
    p: &HashMap<String, Vec<f32>>,
    c: &GptConfig,
    target_d: usize,
    rng: &mut Rng,
) -> (HashMap<String, Vec<f32>>, GptConfig) {
    let d = c.d_model;
    let d2 = target_d;
    let h = c.n_head;
    let hd = c.head_dim();
    let hd2 = d2 / h;
    let scale = (d as f64 / d2 as f64).sqrt() as f32;
    let mut q = HashMap::new();
    for (name, a) in p {
        if name == "tok_emb" || name == "lm_head" {
            let rows = c.vocab;
            let mut w = vec![0f32; rows * d2];
            for r in 0..rows {
                w[r * d2..r * d2 + d].copy_from_slice(&a[r * d..(r + 1) * d]);
            }
            q.insert(name.clone(), w);
        } else if name == "nf" || name.ends_with(".n1") || name.ends_with(".n2") {
            let mut w = vec![1.0f32; d2];
            for i in 0..d {
                w[i] = a[i] * scale;
            }
            q.insert(name.clone(), w);
        } else if name.ends_with(".wq") || name.ends_with(".wk") || name.ends_with(".wv") {
            let mut w = vec![0f32; d2 * d2];
            let s = tensor_std(a, 0.02);
            for r in 0..d2 {
                for hh in 0..h {
                    for j in 0..hd2 {
                        let col = hh * hd2 + j;
                        if r < d && j < hd {
                            w[r * d2 + col] = a[r * d + hh * hd + j];
                        } else {
                            w[r * d2 + col] = (rng.normal() * s) as f32;
                        }
                    }
                }
            }
            q.insert(name.clone(), w);
        } else if name.ends_with(".wo") {
            let mut w = vec![0f32; d2 * d2];
            for hh in 0..h {
                for j in 0..hd {
                    let r_old = hh * hd + j;
                    let r_new = hh * hd2 + j;
                    w[r_new * d2..r_new * d2 + d].copy_from_slice(&a[r_old * d..(r_old + 1) * d]);
                }
            }
            q.insert(name.clone(), w);
        } else if name.ends_with(".wg") || name.ends_with(".wu") {
            let f = c.ffn;
            let mut w = vec![0f32; d2 * f];
            w[..d * f].copy_from_slice(a);
            let s = tensor_std(a, 0.02);
            for v in &mut w[d * f..] {
                *v = (rng.normal() * s) as f32;
            }
            q.insert(name.clone(), w);
        } else if name.ends_with(".wd") {
            let f = c.ffn;
            let mut w = vec![0f32; f * d2];
            for r in 0..f {
                w[r * d2..r * d2 + d].copy_from_slice(&a[r * d..(r + 1) * d]);
            }
            q.insert(name.clone(), w);
        }
    }
    let mut cfg = c.clone();
    cfg.d_model = d2;
    cfg.eps = c.eps * (d as f64 / d2 as f64);
    (q, cfg)
}

/// Function-preserving expansion of a dense model (adds attention heads, FFN width, and/or transformer layers).
pub fn grow_model(
    model: &Model,
    layers: usize,
    ffn: usize,
    heads: usize,
    at: Option<usize>,
    init: &str,
    seed: u64,
) -> Result<Model> {
    grow_model_with_width(model, layers, None, ffn, heads, at, init, seed)
}

/// Function-preserving expansion supporting joint width (`target_d_model`) and depth (`layers`) growth.
#[allow(clippy::too_many_arguments)]
pub fn grow_model_with_width(
    model: &Model,
    layers: usize,
    width: Option<usize>,
    ffn: usize,
    heads: usize,
    at: Option<usize>,
    init: &str,
    seed: u64,
) -> Result<Model> {
    let want_width = width.is_some_and(|w| w != model.cfg.d_model);
    if model.cfg.n_experts > 1 && (layers > 0 || ffn > 0 || heads > 0 || want_width) {
        bail!("layers/ffn/heads/width can only be added to a dense model; grow before converting to MoE");
    }
    let norm_init = match init.trim().to_ascii_lowercase().as_str() {
        "zero" | "copy" => "copy",
        "random" => "random",
        _ => bail!("init must be 'copy', 'zero', or 'random'"),
    };
    if layers == 0 && ffn == 0 && heads == 0 && !want_width {
        return Ok(model.clone());
    }
    let mut rng = Rng::new(seed);
    let mut p = model.named_params();
    let mut cfg = model.cfg.clone();
    let mut extra_heads = heads;
    let mut head_dim_target: Option<usize> = None;
    if let Some(target_d) = width {
        if target_d < cfg.d_model {
            bail!(
                "target width {target_d} is smaller than current d_model {}",
                cfg.d_model
            );
        }
        if target_d > cfg.d_model {
            let hd = cfg.head_dim();
            let diff = target_d - cfg.d_model;
            if diff.is_multiple_of(hd) {
                extra_heads += diff / hd;
            } else if target_d.is_multiple_of(cfg.n_head)
                && (target_d / cfg.n_head).is_multiple_of(2)
            {
                head_dim_target = Some(target_d);
            } else {
                bail!(
                    "target width {target_d} must equal d_model + k * {hd} or be divisible by n_head ({}) with even head_dim",
                    cfg.n_head
                );
            }
        }
    }
    if extra_heads > 0 {
        let (np, nc) = grow_heads(&p, &cfg, extra_heads, &mut rng);
        p = np;
        cfg = nc;
    }
    if let Some(target_d) = head_dim_target {
        let (np, nc) = grow_width_head_dim(&p, &cfg, target_d, &mut rng);
        p = np;
        cfg = nc;
    }
    if ffn > 0 {
        let (np, nc) = grow_ffn(&p, &cfg, ffn, &mut rng);
        p = np;
        cfg = nc;
    }
    if layers > 0 {
        let (np, nc) = grow_layers(&p, &cfg, layers, at, norm_init, &mut rng)?;
        p = np;
        cfg = nc;
    }
    Model::from_named(cfg, p)
}

/// Convert every dense FFN block into a mixture of `experts` copies with a small random router (function-preserving).
pub fn to_moe(
    model: &Model,
    experts: usize,
    top_k: usize,
    router_std: f64,
    aux: f64,
    seed: u64,
) -> Result<Model> {
    let c = &model.cfg;
    if c.n_experts > 1 {
        bail!("model is already a mixture of experts");
    }
    if experts < 2 || top_k == 0 || top_k > experts {
        bail!("need experts >= 2 and 1 <= top_k <= experts");
    }
    let mut rng = Rng::new(seed);
    let p = model.named_params();
    let mut q: HashMap<String, Vec<f32>> = p
        .iter()
        .filter(|(k, _)| !k.ends_with(".wg") && !k.ends_with(".wu") && !k.ends_with(".wd"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for l in 0..c.n_layer {
        let rt: Vec<f32> = (0..c.d_model * experts)
            .map(|_| (rng.normal() * router_std) as f32)
            .collect();
        q.insert(format!("b{l}.rt"), rt);
        for j in 0..experts {
            for key in ["wg", "wu", "wd"] {
                q.insert(
                    format!("b{l}.e{j}.{key}"),
                    p[&format!("b{l}.{key}")].clone(),
                );
            }
        }
    }
    let mut cfg = c.clone();
    cfg.n_experts = experts;
    cfg.top_k = top_k;
    cfg.moe_aux = aux;
    Model::from_named(cfg, q)
}

pub fn describe_growth(old: &GptConfig, new: &GptConfig) -> String {
    let a = count_params(old).0;
    let b = count_params(new).0;
    format!(
        "{} layers x d_model {} x {} heads x ffn {} ({} params) -> {} x {} x {} x {} ({} params)",
        old.n_layer,
        old.d_model,
        old.n_head,
        old.ffn,
        a,
        new.n_layer,
        new.d_model,
        new.n_head,
        new.ffn,
        b
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Batch;

    #[test]
    fn growth_and_moe_conversion_preserve_loss() {
        let cfg = GptConfig::new(32, 16, 2, 4, 32, 16);
        let m = Model::init(cfg, 42, 0.04).unwrap();
        let batch = Batch {
            b: 2,
            t: 6,
            ids: vec![1, 2, 3, 4, 5, 6, 2, 4, 6, 8, 10, 12],
            tgt: vec![2, 3, 4, 5, 6, 7, 4, 6, 8, 10, 12, 14],
            w: vec![1.0; 12],
            pos: vec![0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5],
            seg: vec![1; 12],
        };
        let (base_loss, n) = m.eval_nll(&batch).unwrap();
        let grown = grow_model(&m, 1, 8, 2, None, "copy", 7).unwrap();
        let (grown_loss, n2) = grown.eval_nll(&batch).unwrap();
        assert_eq!(n, n2);
        assert!(
            (base_loss - grown_loss).abs() < 1e-4,
            "base={base_loss} grown={grown_loss}"
        );

        let moe = to_moe(&grown, 4, 2, 0.02, 0.01, 9).unwrap();
        let (moe_loss, _) = moe.eval_nll(&batch).unwrap();
        assert!(
            (grown_loss - moe_loss).abs() < 1e-4,
            "grown={grown_loss} moe={moe_loss}"
        );
    }

    #[test]
    fn joint_width_and_depth_growth_preserve_output() {
        let cfg = GptConfig::new(32, 16, 2, 4, 32, 16);
        let m = Model::init(cfg, 11, 0.04).unwrap();
        let batch = Batch {
            b: 1,
            t: 4,
            ids: vec![1, 3, 5, 7],
            tgt: vec![3, 5, 7, 9],
            w: vec![1.0; 4],
            pos: vec![0, 1, 2, 3],
            seg: vec![1; 4],
        };
        let (base_loss, _) = m.eval_nll(&batch).unwrap();
        // Width only (16 -> 24, adding 2 heads of dim 4)
        let wider = grow_model_with_width(&m, 0, Some(24), 0, 0, None, "copy", 13).unwrap();
        assert_eq!(wider.cfg.d_model, 24);
        assert_eq!(wider.cfg.n_layer, 2);
        let (wider_loss, _) = wider.eval_nll(&batch).unwrap();
        assert!((base_loss - wider_loss).abs() < 1e-4);

        // Depth only (2 -> 3 layers)
        let deeper = grow_model_with_width(&m, 1, None, 0, 0, None, "copy", 17).unwrap();
        assert_eq!(deeper.cfg.d_model, 16);
        assert_eq!(deeper.cfg.n_layer, 3);
        let (deeper_loss, _) = deeper.eval_nll(&batch).unwrap();
        assert!((base_loss - deeper_loss).abs() < 1e-4);

        // Joint width + depth (16 -> 24 and 2 -> 3)
        let both = grow_model_with_width(&m, 1, Some(24), 8, 0, None, "copy", 19).unwrap();
        assert_eq!(both.cfg.d_model, 24);
        assert_eq!(both.cfg.n_layer, 3);
        assert_eq!(both.cfg.ffn, 40);
        let (both_loss, _) = both.eval_nll(&batch).unwrap();
        assert!((base_loss - both_loss).abs() < 1e-4);
    }
}
