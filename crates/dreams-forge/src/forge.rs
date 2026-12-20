//! Pure-Rust Generalist, Zoo, MLP/MoA/Topology networks, EpisodicMemory, RL environments, and POET.

use dreams_core::fsx;
use dreams_core::rng::Rng;
use dreams_omnivore::tables::TableTask;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MlpAgent {
    pub in_dim: usize,
    pub hidden: usize,
    pub out_dim: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl MlpAgent {
    pub fn init(in_dim: usize, hidden: usize, out_dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s1 = (2.0 / in_dim.max(1) as f64).sqrt() * 0.5;
        let s2 = (2.0 / hidden.max(1) as f64).sqrt() * 0.5;
        Self {
            in_dim,
            hidden,
            out_dim,
            w1: (0..in_dim * hidden)
                .map(|_| (rng.normal() * s1) as f32)
                .collect(),
            b1: vec![0.0; hidden],
            w2: (0..hidden * out_dim)
                .map(|_| (rng.normal() * s2) as f32)
                .collect(),
            b2: vec![0.0; out_dim],
        }
    }

    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut h = vec![0.0f32; self.hidden];
        for j in 0..self.hidden {
            let mut acc = self.b1[j];
            for i in 0..self.in_dim {
                acc += x[i] * self.w1[i * self.hidden + j];
            }
            h[j] = acc.max(0.0);
        }
        let mut out = vec![0.0f32; self.out_dim];
        for k in 0..self.out_dim {
            let mut acc = self.b2[k];
            for j in 0..self.hidden {
                acc += h[j] * self.w2[j * self.out_dim + k];
            }
            out[k] = acc;
        }
        (h, out)
    }

    pub fn train_step(&mut self, x: &[f32], target: f32, is_classification: bool, lr: f32) -> f32 {
        let (h, logits) = self.forward(x);
        let mut d_out = vec![0.0f32; self.out_dim];
        let loss;
        if is_classification && self.out_dim > 1 {
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
            let cls = (target as usize).min(self.out_dim - 1);
            loss = -(exps[cls] / sum).max(1e-12).ln();
            for k in 0..self.out_dim {
                d_out[k] = exps[k] / sum - if k == cls { 1.0 } else { 0.0 };
            }
        } else {
            let err = logits[0] - target;
            loss = 0.5 * err * err;
            d_out[0] = err;
        }

        let mut d_h = vec![0.0f32; self.hidden];
        for j in 0..self.hidden {
            for k in 0..self.out_dim {
                d_h[j] += d_out[k] * self.w2[j * self.out_dim + k];
                self.w2[j * self.out_dim + k] -= lr * h[j] * d_out[k];
            }
        }
        for k in 0..self.out_dim {
            self.b2[k] -= lr * d_out[k];
        }
        for i in 0..self.in_dim {
            for j in 0..self.hidden {
                if h[j] > 0.0 {
                    self.w1[i * self.hidden + j] -= lr * x[i] * d_h[j];
                }
            }
        }
        for j in 0..self.hidden {
            if h[j] > 0.0 {
                self.b1[j] -= lr * d_h[j];
            }
        }
        loss
    }

    pub fn train_on_task(&mut self, task: &TableTask, epochs: usize, lr: f32) -> f32 {
        let mut last_loss = 0.0;
        for _ in 0..epochs {
            let mut sum = 0.0;
            for (x, &y) in task.features.iter().zip(&task.targets) {
                sum += self.train_step(x, y, task.is_classification, lr);
            }
            last_loss = sum / task.features.len().max(1) as f32;
        }
        last_loss
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub task_name: String,
    pub family: String,
    pub score: f64,
    pub params: usize,
}

pub struct EpisodicMemory {
    path: PathBuf,
}

impl EpisodicMemory {
    pub fn new(workspace: &Path) -> Self {
        Self {
            path: workspace.join("state").join("episodic_memory.json"),
        }
    }

    pub fn all(&self) -> Vec<EpisodeRecord> {
        fsx::read_json(&self.path)
            .ok()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default()
    }

    pub fn push(&self, rec: EpisodeRecord) -> anyhow::Result<()> {
        let mut all = self.all();
        all.push(rec);
        fsx::write_json(&self.path, &serde_json::to_value(&all)?, true)
    }

    pub fn recall(&self, query: &str) -> Vec<EpisodeRecord> {
        let q = query.to_ascii_lowercase();
        let mut matches: Vec<EpisodeRecord> = self
            .all()
            .into_iter()
            .filter(|e| {
                e.task_name.to_ascii_lowercase().contains(&q)
                    || e.family.to_ascii_lowercase().contains(&q)
            })
            .collect();
        matches.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        matches
    }
}

pub struct Zoo {
    dir: PathBuf,
}

impl Zoo {
    pub fn new(workspace: &Path) -> Self {
        Self {
            dir: workspace.join("state").join("zoo"),
        }
    }

    pub fn save_agent(&self, name: &str, agent: &MlpAgent, loss: f32) -> anyhow::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let val = json!({ "name": name, "loss": loss, "agent": agent });
        fsx::write_json(&self.dir.join(format!("{name}.json")), &val, true)
    }

    pub fn list(&self) -> HashMap<String, f64> {
        let mut out = HashMap::new();
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for e in rd.flatten() {
                if let Ok(v) = fsx::read_json(&e.path()) {
                    if let (Some(n), Some(l)) = (v["name"].as_str(), v["loss"].as_f64()) {
                        out.insert(n.to_string(), l);
                    }
                }
            }
        }
        out
    }
}

/// Simple CartPole-style RL environment for POET / Generalist policy evaluation.
pub struct CartPoleEnv {
    pub state: [f64; 4],
    pub steps: usize,
}

impl CartPoleEnv {
    pub fn new() -> Self {
        Self {
            state: [0.0, 0.0, 0.05, 0.0],
            steps: 0,
        }
    }

    pub fn step(&mut self, action: usize) -> (bool, f64) {
        let force = if action == 1 { 10.0 } else { -10.0 };
        let (x, xd, th, thd) = (self.state[0], self.state[1], self.state[2], self.state[3]);
        let cos_t = th.cos();
        let sin_t = th.sin();
        let tmp = (force + 0.05 * thd * thd * sin_t) / 1.1;
        let th_acc = (9.8 * sin_t - cos_t * tmp) / (0.5 * (4.0 / 3.0 - 0.1 * cos_t * cos_t / 1.1));
        let x_acc = tmp - 0.05 * th_acc * cos_t / 1.1;
        self.state[0] = x + 0.02 * xd;
        self.state[1] = xd + 0.02 * x_acc;
        self.state[2] = th + 0.02 * thd;
        self.state[3] = thd + 0.02 * th_acc;
        self.steps += 1;
        let done = self.state[0].abs() > 2.4 || self.state[2].abs() > 0.2095 || self.steps >= 200;
        (done, 1.0)
    }
}

impl Default for CartPoleEnv {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlp_learns_tabular_regression() {
        let task = TableTask {
            name: "sum".into(),
            delimiter: ',',
            headers: vec!["a".into(), "b".into(), "y".into()],
            features: vec![
                vec![1.0, 2.0],
                vec![2.0, 3.0],
                vec![0.0, 4.0],
                vec![3.0, 1.0],
            ],
            targets: vec![3.0, 5.0, 4.0, 4.0],
            is_classification: false,
            classes: vec![],
        };
        let mut agent = MlpAgent::init(2, 16, 1, 7);
        let initial = agent.train_on_task(&task, 1, 0.02);
        let trained = agent.train_on_task(&task, 80, 0.02);
        assert!(trained < initial, "trained={trained} initial={initial}");
    }
}
