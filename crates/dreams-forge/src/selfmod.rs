//! Evolutionary search (`Evolver`), statistical gate (`StatsGate`), and content-addressed history (`HistoryStore`).

use dreams_core::fsx;
use dreams_core::rng::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Genome {
    pub lr: f64,
    pub batch_tokens: usize,
    pub weight_decay: f64,
    pub grad_clip: f64,
    pub sigma: f64,
    pub score: f64,
}

impl Default for Genome {
    fn default() -> Self {
        Self {
            lr: 0.003,
            batch_tokens: 4096,
            weight_decay: 0.01,
            grad_clip: 1.0,
            sigma: 0.15,
            score: f64::INFINITY,
        }
    }
}

pub fn select_parent<'a>(pool: &'a [Genome], rng: &mut Rng) -> &'a Genome {
    let best = pool
        .iter()
        .min_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap();
    if rng.f64() < 0.7 || pool.len() == 1 {
        best
    } else {
        &pool[rng.below(pool.len())]
    }
}

pub fn sigma_update(sigma: f64, improved: bool) -> f64 {
    if improved {
        (sigma * 1.1).min(0.5)
    } else {
        (sigma * 0.85).max(0.01)
    }
}

pub fn mutate_genome(parent: &Genome, rng: &mut Rng) -> Genome {
    let s = parent.sigma;
    let bt_scale = (1.0 + rng.normal() * s).clamp(0.5, 2.0);
    let batch_tokens = ((parent.batch_tokens as f64 * bt_scale).round() as usize).max(128);
    let mut mul = |val: f64| -> f64 { (val * (1.0 + rng.normal() * s)).max(1e-7) };
    let lr = mul(parent.lr).clamp(1e-6, 0.2);
    let weight_decay = mul(parent.weight_decay).clamp(0.0, 0.2);
    let grad_clip = mul(parent.grad_clip).clamp(0.1, 10.0);
    Genome {
        lr,
        batch_tokens,
        weight_decay,
        grad_clip,
        sigma: parent.sigma,
        score: f64::INFINITY,
    }
}

/// Sign-flip / paired improvement gate: checks whether candidate losses beat baseline consistently.
pub fn stats_gate(baseline: &[f64], candidate: &[f64]) -> (bool, f64) {
    if baseline.is_empty() || baseline.len() != candidate.len() {
        return (false, 0.0);
    }
    let diffs: Vec<f64> = baseline.iter().zip(candidate).map(|(b, c)| b - c).collect();
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let var = diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / diffs.len().max(1) as f64;
    let se = (var / diffs.len() as f64).sqrt();
    let z = if se > 1e-12 {
        mean / se
    } else if mean > 0.0 {
        10.0
    } else {
        0.0
    };
    (mean > 0.0 && z >= 1.5, mean)
}

pub struct HistoryStore {
    dir: PathBuf,
}

impl HistoryStore {
    pub fn new(workspace: &Path) -> Self {
        Self {
            dir: workspace.join("state").join("history"),
        }
    }

    pub fn record(&self, tag: &str, payload: &serde_json::Value) -> anyhow::Result<String> {
        std::fs::create_dir_all(&self.dir)?;
        let raw = serde_json::to_vec_pretty(payload)?;
        let mut h = Sha256::new();
        h.update(&raw);
        let hex = format!("{:x}", h.finalize());
        let id = &hex[..16];
        fsx::write_bytes(&self.dir.join(format!("{tag}_{id}.json")), &raw)?;
        Ok(id.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutation_and_stats_gate_work() {
        let mut rng = Rng::new(1);
        let g = Genome::default();
        let child = mutate_genome(&g, &mut rng);
        assert!(child.lr > 0.0 && child.batch_tokens >= 128);
        let (ok, mean) = stats_gate(&[3.0, 2.9, 3.1, 3.05], &[2.5, 2.4, 2.6, 2.55]);
        assert!(ok && mean > 0.4);
    }
}
