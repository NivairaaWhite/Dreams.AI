//! Direct Preference Optimization (DPO) on (prompt, chosen, rejected) pairs.

use crate::model::{Batch, Model};
use anyhow::{bail, Result};

#[derive(Clone, Debug)]
pub struct PreferencePair {
    pub prompt: Vec<u32>,
    pub chosen: Vec<u32>,
    pub rejected: Vec<u32>,
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub struct DpoStats {
    pub loss: f64,
    pub accuracy: f64,
    pub margin: f64,
}

fn trim_row(prompt: &[u32], answer: &[u32], ctx: usize) -> (Vec<u32>, usize) {
    let mut ids = Vec::with_capacity(prompt.len() + answer.len());
    ids.extend_from_slice(prompt);
    ids.extend_from_slice(answer);
    let max_tokens = ctx + 1;
    let n_ans = if ids.len() > max_tokens {
        let cut = ids.len() - max_tokens;
        ids.drain(0..cut);
        answer.len().min(ids.len().saturating_sub(1))
    } else {
        answer.len()
    };
    (ids, n_ans)
}

pub fn make_dpo_batch(
    seqs: &[(&[u32], &[u32])],
    coefs: &[f32],
    ctx: usize,
    pad: u32,
) -> Result<Batch> {
    if seqs.is_empty() || seqs.len() != coefs.len() {
        bail!("invalid DPO batch dimensions");
    }
    let rows: Vec<(Vec<u32>, usize)> = seqs.iter().map(|(p, a)| trim_row(p, a, ctx)).collect();
    let l = rows
        .iter()
        .map(|(r, _)| r.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
        .max(1);
    let b = rows.len();
    let mut ids = vec![pad; b * l];
    let mut tgt = vec![0u32; b * l];
    let mut w = vec![0.0f32; b * l];
    let mut pos = vec![0u32; b * l];
    let mut seg = vec![0u32; b * l];
    for (row_idx, (r, n_ans)) in rows.iter().enumerate() {
        let n = r.len().saturating_sub(1);
        let base = row_idx * l;
        for i in 0..n {
            ids[base + i] = r[i];
            tgt[base + i] = r[i + 1];
            pos[base + i] = i as u32;
            seg[base + i] = 1;
        }
        let start = n.saturating_sub(*n_ans);
        for i in start..n {
            w[base + i] = coefs[row_idx];
        }
    }
    Ok(Batch {
        b,
        t: l,
        ids,
        tgt,
        w,
        pos,
        seg,
    })
}

pub fn sequence_logprobs(
    model: &Model,
    pairs: &[PreferencePair],
    ctx: usize,
    pad: u32,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let ones = vec![1.0f32; pairs.len()];
    let c_seqs: Vec<(&[u32], &[u32])> = pairs
        .iter()
        .map(|p| (p.prompt.as_slice(), p.chosen.as_slice()))
        .collect();
    let r_seqs: Vec<(&[u32], &[u32])> = pairs
        .iter()
        .map(|p| (p.prompt.as_slice(), p.rejected.as_slice()))
        .collect();
    let bc = make_dpo_batch(&c_seqs, &ones, ctx, pad)?;
    let br = make_dpo_batch(&r_seqs, &ones, ctx, pad)?;
    Ok((model.sequence_logprobs(&bc)?, model.sequence_logprobs(&br)?))
}

#[allow(clippy::too_many_arguments)]
pub fn dpo_grads(
    model: &Model,
    ref_chosen: &[f64],
    ref_rejected: &[f64],
    pairs: &[PreferencePair],
    beta: f64,
    ctx: usize,
    pad: u32,
    pair_weight: f64,
) -> Result<(Vec<Vec<f32>>, DpoStats)> {
    let (lp_c, lp_r) = sequence_logprobs(model, pairs, ctx, pad)?;
    let n = pairs.len().max(1) as f64;
    let mut coefs = Vec::with_capacity(pairs.len() * 2);
    let mut z_vals = Vec::with_capacity(pairs.len());
    for i in 0..pairs.len() {
        let z = beta * ((lp_c[i] - ref_chosen[i]) - (lp_r[i] - ref_rejected[i]));
        z_vals.push(z);
        let sig_neg = 1.0 / (1.0 + z.clamp(-30.0, 30.0).exp());
        let c = (beta * sig_neg * pairs[i].weight * pair_weight / n) as f32;
        coefs.push(c);
    }
    for i in 0..pairs.len() {
        coefs.push(-coefs[i]);
    }
    let mut seqs: Vec<(&[u32], &[u32])> = Vec::with_capacity(pairs.len() * 2);
    for p in pairs {
        seqs.push((p.prompt.as_slice(), p.chosen.as_slice()));
    }
    for p in pairs {
        seqs.push((p.prompt.as_slice(), p.rejected.as_slice()));
    }
    let batch = make_dpo_batch(&seqs, &coefs, ctx, pad)?;
    let (_, grads, _) = model.loss_and_grads(&batch, 0.0, None)?;
    let loss = z_vals
        .iter()
        .map(|&z| {
            if -z > 20.0 {
                -z
            } else {
                (1.0 + (-z).exp()).ln()
            }
        })
        .sum::<f64>()
        / n;
    let accuracy = z_vals.iter().filter(|&&z| z > 0.0).count() as f64 / n;
    let margin = z_vals.iter().sum::<f64>() / n;
    Ok((
        grads,
        DpoStats {
            loss,
            accuracy,
            margin,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::GptConfig;

    #[test]
    fn dpo_computes_finite_gradients_and_stats() {
        let cfg = GptConfig::new(32, 16, 2, 4, 32, 16);
        let m = Model::init(cfg, 1, 0.05).unwrap();
        let pairs = vec![PreferencePair {
            prompt: vec![1, 2],
            chosen: vec![3, 4, 5],
            rejected: vec![6, 7, 8],
            weight: 1.0,
        }];
        let (rc, rr) = sequence_logprobs(&m, &pairs, 16, 0).unwrap();
        let (grads, stats) = dpo_grads(&m, &rc, &rr, &pairs, 0.1, 16, 0, 1.0).unwrap();
        assert!(stats.loss.is_finite());
        assert!((stats.loss - (2.0f64).ln()).abs() < 1e-6);
        assert!(grads.iter().any(|g| g.iter().any(|&v| v != 0.0)));
    }
}
