//! The on-disk layout of a chat workspace (identical to the Python implementation's, so the two can share one folder):
//!
//! ```text
//! <workspace>/config.json          settings (optional)
//!             data/                DROP DATASETS HERE (any sub-folders)
//!             models/tokenizer.json
//!                    current.json  pointer to the live model {file, step, val_loss, ...}
//!                    weights/<kind>-<stamp>-s<step>.npz   every saved model version
//!                    train_state.npz                      optimizer + step (resume)
//!             state/sessions/      chat transcripts
//!             logs/train.jsonl
//!             run/server.json      port + access token of a running server
//! ```

use crate::config::Config;
use anyhow::Result;
use dreams_core::fsx;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Layout {
    pub workspace: PathBuf,
    pub data: PathBuf,
    pub models: PathBuf,
    pub state: PathBuf,
    pub logs: PathBuf,
    pub run: PathBuf,
    tokenizer_override: Option<PathBuf>,
}

pub fn timestamp() -> String {
    let secs = dreams_agent::util::now_secs().floor() as i64;
    let (y, mo, d, h, mi, s) = dreams_agent::builtin::civil(secs);
    format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}")
}

impl Layout {
    pub fn new(cfg: &Config) -> Layout {
        Layout {
            workspace: cfg.workspace.clone(),
            data: cfg.path("data"),
            models: cfg.path("models"),
            state: cfg.path("state"),
            logs: cfg.path("logs"),
            run: cfg.path("run"),
            tokenizer_override: cfg.raw("tokenizer.path").and_then(|v| v.as_str()).map(|p| {
                if Path::new(p).is_absolute() {
                    PathBuf::from(p)
                } else {
                    cfg.workspace.join(p)
                }
            }),
        }
    }

    pub fn ensure(&self) -> Result<()> {
        for d in [
            &self.workspace,
            &self.data,
            &self.models,
            &self.weights_dir(),
            &self.sessions_dir(),
            &self.logs,
            &self.run,
            &self.shards_dir(),
        ] {
            std::fs::create_dir_all(d)?;
        }
        Ok(())
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.workspace.join("cache")
    }
    pub fn shards_dir(&self) -> PathBuf {
        self.cache_dir().join("shards")
    }

    pub fn tokenizer_path(&self) -> PathBuf {
        self.tokenizer_override
            .clone()
            .unwrap_or_else(|| self.models.join("tokenizer.json"))
    }
    pub fn weights_dir(&self) -> PathBuf {
        self.models.join("weights")
    }
    pub fn sessions_dir(&self) -> PathBuf {
        self.state.join("sessions")
    }
    pub fn current_pointer(&self) -> PathBuf {
        self.models.join("current.json")
    }
    pub fn train_state(&self) -> PathBuf {
        self.models.join("train_state.npz")
    }
    /// The latest checkpoint of a training run that is still going (weights, in the ordinary checkpoint format). It exists only while a
    /// run is in progress or was cut short: a run that ends, normally or by Ctrl-C, deletes it after saving and gating its result.
    pub fn run_checkpoint(&self) -> PathBuf {
        self.models.join("run_checkpoint.npz")
    }
    /// The optimizer state that belongs to [`Layout::run_checkpoint`].
    pub fn run_checkpoint_opt(&self) -> PathBuf {
        self.models.join("run_checkpoint_opt.npz")
    }
    pub fn train_log(&self) -> PathBuf {
        self.logs.join("train.jsonl")
    }
    pub fn new_weights_path(&self, kind: &str, step: usize) -> PathBuf {
        self.weights_dir()
            .join(format!("{kind}-{}-s{step:07}.npz", timestamp()))
    }

    /// The live-model pointer, or None when nothing has been trained yet.
    pub fn current(&self) -> Option<Value> {
        fsx::read_json(&self.current_pointer())
            .ok()
            .filter(|v| v.is_object())
    }

    pub fn current_weights(&self) -> Option<PathBuf> {
        let cur = self.current()?;
        let p = self.weights_dir().join(cur.get("file")?.as_str()?);
        p.exists().then_some(p)
    }

    pub fn set_current(&self, file: &Path, meta: Value) -> Result<Value> {
        let mut rec = json!({"file": file.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default(), "updated": dreams_agent::util::now_secs()});
        if let (Some(r), Some(m)) = (rec.as_object_mut(), meta.as_object()) {
            for (k, v) in m {
                r.insert(k.clone(), v.clone());
            }
        }
        fsx::write_json(&self.current_pointer(), &rec, true)?;
        Ok(rec)
    }

    /// Saved model files of one kind, newest first.
    pub fn versions(&self, kind: &str) -> Vec<PathBuf> {
        let mut out: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
        if let Ok(rd) = std::fs::read_dir(self.weights_dir()) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.ends_with(".npz")
                    && !name.starts_with('.')
                    && name.split('-').next() == Some(kind)
                {
                    if let Ok(m) = e.metadata().and_then(|m| m.modified()) {
                        out.push((m, e.path()));
                    }
                }
            }
        }
        out.sort_by_key(|b| std::cmp::Reverse(b.0));
        out.into_iter().map(|x| x.1).collect()
    }

    /// Delete weakest/oldest files of `kind`, keeping at most `keep` highest-accuracy checkpoints (lowest `val_loss`) and never the live model.
    pub fn prune(&self, kind: &str, keep: usize) -> usize {
        let live = self.current_weights();
        let mut items: Vec<(Option<f64>, std::time::SystemTime, PathBuf)> = Vec::new();
        for p in self.versions(kind) {
            let modified = p
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            let val_loss = dreams_core::model::Model::load(&p)
                .ok()
                .and_then(|(_, meta)| {
                    meta["val_loss"]
                        .as_f64()
                        .or_else(|| meta["val_nll"].as_f64())
                });
            items.push((val_loss, modified, p));
        }
        // Best accuracy (lowest val_loss) first; ties / missing val_loss break by newest timestamp.
        items.sort_by(|a, b| match (a.0, b.0) {
            (Some(va), Some(vb)) => va
                .partial_cmp(&vb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.1.cmp(&a.1)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => b.1.cmp(&a.1),
        });
        let mut removed = 0;
        for (i, (_, _, p)) in items.into_iter().enumerate() {
            if i >= keep && Some(&p) != live.as_ref() && std::fs::remove_file(&p).is_ok() {
                removed += 1;
            }
        }
        removed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointer_prune_and_paths() {
        let d = std::env::temp_dir().join(format!("dreams_layout_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let cfg = Config::new(&d);
        let l = Layout::new(&cfg);
        l.ensure().unwrap();
        assert!(l.current().is_none());
        for i in 0..4 {
            std::fs::write(
                l.weights_dir()
                    .join(format!("train-2026010{i}-000000-s000000{i}.npz")),
                b"x",
            )
            .unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let live = l.weights_dir().join("train-20260100-000000-s0000000.npz"); // the OLDEST file is the live one
        l.set_current(&live, json!({"step": 0, "val_loss": 3.5}))
            .unwrap();
        assert_eq!(l.current_weights().unwrap(), live);
        assert_eq!(
            l.prune("train", 1),
            2,
            "keeps the newest and the live model"
        );
        assert!(live.exists());
        assert_eq!(l.current().unwrap()["val_loss"], 3.5);
        let _ = std::fs::remove_dir_all(&d);
    }
}
