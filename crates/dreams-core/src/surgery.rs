//! Weight surgery and live parameter inspection/manipulation for Dreams models.

use crate::model::{GptConfig, Model};
use crate::tensor::{Rope, RopeScale};
use anyhow::{anyhow, bail, Result};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct TensorSummary {
    pub name: String,
    pub len: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub rms: f32,
    pub l2_norm: f32,
    pub zeros: usize,
    pub sparsity: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct WeightReport {
    pub total_params: usize,
    pub total_zeros: usize,
    pub overall_sparsity: f64,
    pub cfg: GptConfig,
    pub tensors: Vec<TensorSummary>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PruneReport {
    pub threshold: f32,
    pub pruned: usize,
    pub considered: usize,
    pub new_sparsity: f64,
}

fn summarize(name: String, data: &[f32]) -> TensorSummary {
    if data.is_empty() {
        return TensorSummary {
            name,
            len: 0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            rms: 0.0,
            l2_norm: 0.0,
            zeros: 0,
            sparsity: 0.0,
        };
    }
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut zeros = 0usize;
    for &v in data {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        sum += v as f64;
        sq += (v as f64) * (v as f64);
        if v.abs() <= 1e-7 {
            zeros += 1;
        }
    }
    let n = data.len() as f64;
    TensorSummary {
        name,
        len: data.len(),
        min,
        max,
        mean: (sum / n) as f32,
        rms: (sq / n).sqrt() as f32,
        l2_norm: sq.sqrt() as f32,
        zeros,
        sparsity: zeros as f64 / n,
    }
}

/// Collect per-tensor statistics across every weight matrix in the model.
pub fn inspect_weights(model: &Model) -> WeightReport {
    let mut tensors = Vec::new();
    let mut total_params = 0usize;
    let mut total_zeros = 0usize;
    for (ix, name) in model.names.iter().enumerate() {
        let s = summarize(name.clone(), &model.p[ix]);
        total_params += s.len;
        total_zeros += s.zeros;
        tensors.push(s);
    }
    WeightReport {
        total_params,
        total_zeros,
        overall_sparsity: if total_params > 0 {
            total_zeros as f64 / total_params as f64
        } else {
            0.0
        },
        cfg: model.cfg.clone(),
        tensors,
    }
}

/// Magnitude-prune weights below `threshold`. If `filter` is None, norm layers (`*.n1`, `*.n2`, `nf`) are skipped unless `filter` explicitly matches.
pub fn prune_weights(
    model: &mut Model,
    threshold: f32,
    filter: Option<&str>,
) -> Result<PruneReport> {
    if threshold < 0.0 || !threshold.is_finite() {
        bail!("prune threshold must be a finite non-negative number (got {threshold})");
    }
    let mut pruned = 0usize;
    let mut considered = 0usize;
    for ix in 0..model.p.len() {
        let name = model.names.get(ix).map(|s| s.as_str()).unwrap_or("");
        let matched = match filter {
            Some(f) if !f.trim().is_empty() => name.contains(f.trim()),
            _ => !name.ends_with(".n1") && !name.ends_with(".n2") && name != "nf",
        };
        if !matched {
            continue;
        }
        for w in &mut model.p[ix] {
            considered += 1;
            if w.abs() < threshold {
                *w = 0.0;
                pruned += 1;
            }
        }
    }
    let rep = inspect_weights(model);
    Ok(PruneReport {
        threshold,
        pruned,
        considered,
        new_sparsity: rep.overall_sparsity,
    })
}

/// Multiply all elements in tensors matching `pattern` by `factor`.
pub fn scale_tensors(model: &mut Model, pattern: &str, factor: f32) -> Result<usize> {
    if !factor.is_finite() {
        bail!("scale factor must be finite");
    }
    let pat = pattern.trim();
    if pat.is_empty() {
        bail!("tensor pattern must not be empty");
    }
    let mut touched = 0usize;
    for ix in 0..model.p.len() {
        let name = model.names.get(ix).map(|s| s.as_str()).unwrap_or("");
        if name == pat || name.contains(pat) {
            for w in &mut model.p[ix] {
                *w *= factor;
            }
            touched += 1;
        }
    }
    if touched == 0 {
        bail!("no tensor matched '{pat}'");
    }
    Ok(touched)
}

/// Zero or fill a specific slice `[start..end)` (or entire tensor when `end` is None) in an exact tensor `name`.
pub fn set_tensor_values(
    model: &mut Model,
    name: &str,
    value: f32,
    start: usize,
    end: Option<usize>,
) -> Result<usize> {
    if !value.is_finite() {
        bail!("value must be finite");
    }
    let ix = model
        .names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| anyhow!("unknown tensor '{name}'"))?;
    let len = model.p[ix].len();
    let end = end.unwrap_or(len).min(len);
    if start > end {
        bail!("invalid range {start}..{end} for tensor '{name}' (len {len})");
    }
    for w in &mut model.p[ix][start..end] {
        *w = value;
    }
    Ok(end - start)
}

/// Update live sequence/RoPE parameters on an existing model without losing weights.
pub fn edit_config(
    model: &mut Model,
    ctx: Option<usize>,
    rope_theta: Option<f64>,
    rope_scale_type: Option<&str>,
    rope_scale_factor: Option<f64>,
) -> Result<()> {
    if let Some(c) = ctx {
        if c < 4 {
            bail!("ctx must be at least 4");
        }
        model.cfg.ctx = c;
    }
    if let Some(th) = rope_theta {
        if th <= 1.0 || !th.is_finite() {
            bail!("rope_theta must be > 1.0");
        }
        model.cfg.rope_theta = th;
    }
    if let Some(st) = rope_scale_type {
        model.cfg.rope_scale_type = st.trim().to_ascii_lowercase();
    }
    if let Some(sf) = rope_scale_factor {
        if sf <= 0.0 || !sf.is_finite() {
            bail!("rope_scale_factor must be positive");
        }
        model.cfg.rope_scale_factor = sf;
    }
    let scale = RopeScale::from_config(&model.cfg.rope_scale_type, model.cfg.rope_scale_factor);
    model.rope = Rope::new_scaled(
        model.cfg.head_dim(),
        model.cfg.ctx + 1,
        model.cfg.rope_theta,
        scale,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surgery_inspect_prune_scale_and_edit_config_work() {
        let mut m = Model::init(GptConfig::new(32, 16, 2, 2, 24, 32), 7, 0.25).unwrap();
        let rep0 = inspect_weights(&m);
        assert!(rep0.total_params > 0);
        assert!(!rep0.tensors.is_empty());

        let pr = prune_weights(&mut m, 0.05, None).unwrap();
        assert!(pr.considered > 0);
        assert!(pr.new_sparsity >= rep0.overall_sparsity);

        let target = rep0
            .tensors
            .iter()
            .find(|t| t.name.contains("wq"))
            .map(|t| t.name.clone())
            .expect("model has wq parameter");
        let touched = scale_tensors(&mut m, "wq", 0.5).unwrap();
        assert!(touched >= 1);

        let changed = set_tensor_values(&mut m, &target, 0.125, 0, Some(4)).unwrap();
        assert_eq!(changed, 4);

        edit_config(&mut m, Some(64), Some(20_000.0), Some("ntk"), Some(2.0)).unwrap();
        assert_eq!(m.cfg.ctx, 64);
        assert_eq!(m.cfg.rope_scale_type, "ntk");
        assert!((m.cfg.rope_scale_factor - 2.0).abs() < 1e-6);
        assert_eq!(m.rope.len, 65);
        assert_eq!(m.rope.half * 2, m.cfg.head_dim());
        let batch = crate::model::Batch {
            b: 1,
            t: 4,
            ids: vec![1, 2, 3, 4],
            tgt: vec![2, 3, 4, 5],
            w: vec![1.0; 4],
            pos: vec![0, 1, 2, 3],
            seg: vec![1; 4],
        };
        let (loss, _) = m.eval_nll(&batch).unwrap();
        assert!(loss.is_finite());
    }
}
