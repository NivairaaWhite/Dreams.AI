//! Autonomous `Organism` loop, `MetaOptimizer`, `Forecast`, `MetricBits`, `Doctor`, and HTML `Report`.
//!
//! Zero hardware or device-spec gating: runs anywhere and enforces only explicit storage budgets.

use crate::selfmod::{mutate_genome, select_parent, sigma_update, Genome, HistoryStore};
use anyhow::Result;
use dreams_cactus::CactusRuntime;
use dreams_core::fsx;
use dreams_core::rng::Rng;
use dreams_omnivore::{dir_bytes, DEFAULT_MAX_STORAGE_BYTES};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DoctorFinding {
    pub check: String,
    pub ok: bool,
    pub detail: String,
}

/// Inspect workspace, corpus, tokenizer, live model, Cactus multimodal status, and 5 GB storage usage.
pub fn doctor(workspace: &Path, budget_root: &Path, max_bytes: u64) -> Vec<DoctorFinding> {
    let mut findings = Vec::new();
    let data_dir = workspace.join("data");
    let has_data = data_dir.exists() && dir_bytes(&data_dir) > 0;
    findings.push(DoctorFinding {
        check: "data".into(),
        ok: has_data,
        detail: if has_data {
            format!("{} bytes in {}", dir_bytes(&data_dir), data_dir.display())
        } else {
            "no training data yet".into()
        },
    });

    let tok_ok = workspace.join("models").join("tokenizer.json").is_file();
    findings.push(DoctorFinding {
        check: "tokenizer".into(),
        ok: tok_ok,
        detail: if tok_ok {
            "tokenizer.json present".into()
        } else {
            "not trained yet".into()
        },
    });

    let cur_ok = workspace.join("models").join("current.json").is_file();
    findings.push(DoctorFinding {
        check: "live_model".into(),
        ok: cur_ok,
        detail: if cur_ok {
            "models/current.json present".into()
        } else {
            "no live model yet".into()
        },
    });

    let used = dir_bytes(budget_root);
    findings.push(DoctorFinding {
        check: "storage_budget".into(),
        ok: used <= max_bytes,
        detail: format!(
            "{:.2} MB / {:.2} MB used in {}",
            used as f64 / 1048576.0,
            max_bytes as f64 / 1048576.0,
            budget_root.display()
        ),
    });

    let cactus = CactusRuntime::open().status_json();
    findings.push(DoctorFinding {
        check: "cactus_bridge".into(),
        ok: true,
        detail: cactus.to_string(),
    });
    findings
}

pub fn nll_to_bits(nll: f64) -> f64 {
    nll / std::f64::consts::LN_2
}

#[derive(Clone, Debug, Default)]
pub struct MetaOptimizer {
    pub best_val_loss: Option<f64>,
    pub plateau_evals: usize,
    pub pool: Vec<Genome>,
}

impl MetaOptimizer {
    pub fn propose_next(&mut self, seed: u64) -> Genome {
        if self.pool.is_empty() {
            let g = Genome::default();
            self.pool.push(g.clone());
            return g;
        }
        let mut rng = Rng::new(seed);
        let parent = select_parent(&self.pool, &mut rng).clone();
        mutate_genome(&parent, &mut rng)
    }

    pub fn observe(&mut self, mut g: Genome, val_loss: f64) -> bool {
        g.score = val_loss;
        let improved = self.best_val_loss.is_none_or(|b| val_loss < b - 1e-4);
        if improved {
            self.best_val_loss = Some(val_loss);
            self.plateau_evals = 0;
        } else {
            self.plateau_evals += 1;
        }
        g.sigma = sigma_update(g.sigma, improved);
        self.pool.push(g);
        if self.pool.len() > 16 {
            self.pool.sort_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            self.pool.truncate(16);
        }
        improved
    }
}

pub fn write_html_report(workspace: &Path, title: &str, metrics: &[(usize, f64)]) -> Result<Value> {
    let mut rows = String::new();
    for (step, loss) in metrics {
        rows.push_str(&format!(
            "<tr><td>{step}</td><td>{loss:.5}</td><td>{:.4}</td></tr>\n",
            nll_to_bits(*loss)
        ));
    }
    let html = format!(
        "<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>\
        <style>body{{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem}}\
        table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:6px 10px;text-align:left}}</style></head>\
        <body><h1>{title}</h1><p>Storage budget: {} GiB</p>\
        <table><thead><tr><th>Step</th><th>Loss (NLL)</th><th>Bits/token</th></tr></thead><tbody>{rows}</tbody></table></body></html>",
        DEFAULT_MAX_STORAGE_BYTES / (1024 * 1024 * 1024)
    );
    let out = workspace.join("state").join("report.html");
    std::fs::create_dir_all(out.parent().unwrap())?;
    fsx::write_bytes(&out, html.as_bytes())?;
    let hist = HistoryStore::new(workspace);
    let snap = json!({ "title": title, "points": metrics.len(), "last_loss": metrics.last().map(|x| x.1) });
    let id = hist.record("report", &snap)?;
    Ok(json!({ "report_path": out.display().to_string(), "history_id": id }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_optimizer_tracks_best_and_plateaus() {
        let mut mo = MetaOptimizer::default();
        let g1 = mo.propose_next(1);
        assert!(mo.observe(g1, 4.0));
        let g2 = mo.propose_next(2);
        assert!(!mo.observe(g2, 4.1));
        assert_eq!(mo.plateau_evals, 1);
    }
}
