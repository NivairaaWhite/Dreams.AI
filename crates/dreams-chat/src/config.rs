//! The workspace configuration: `<workspace>/config.json`, the same nested JSON the Python implementation reads (a subset of its options).
//!
//! Every value has a default. A value that is missing, `null` or the string `"auto"` means "derive it from the data and the machine"
//! (see [`crate::train`]). Dotted keys (`generation.temperature`) address the nested JSON.

use anyhow::{bail, Context, Result};
use dreams_core::tokenizer::TemplateCfg;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Config {
    pub workspace: PathBuf,
    flat: BTreeMap<String, Value>,
}

fn flatten(prefix: &str, v: &Value, out: &mut BTreeMap<String, Value>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                let key = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                flatten(&key, x, out);
            }
        }
        other => {
            out.insert(prefix.to_string(), other.clone());
        }
    }
}

impl Config {
    pub fn new(workspace: &Path) -> Config {
        Config { workspace: workspace.to_path_buf(), flat: BTreeMap::new() }
    }

    /// Read `<workspace>/config.json` (absent = all defaults).
    pub fn load(workspace: &Path) -> Result<Config> {
        let mut c = Config::new(workspace);
        let p = workspace.join("config.json");
        if p.exists() {
            let v = dreams_core::fsx::read_json(&p).with_context(|| format!("reading {}", p.display()))?;
            if !v.is_object() {
                bail!("{} must contain a JSON object", p.display());
            }
            flatten("", &v, &mut c.flat);
        }
        Ok(c)
    }

    /// `--set key=value` style overrides (the value is parsed as JSON, falling back to a plain string).
    pub fn set(&mut self, key: &str, raw: &str) {
        let v = serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
        self.flat.insert(key.to_string(), v);
    }

    pub fn raw(&self, key: &str) -> Option<&Value> {
        self.flat.get(key).filter(|v| !v.is_null() && v.as_str().map_or(true, |s| s != "auto"))
    }

    pub fn f64(&self, key: &str, default: f64) -> f64 {
        self.opt_f64(key).unwrap_or(default)
    }
    pub fn opt_f64(&self, key: &str) -> Option<f64> {
        self.raw(key).and_then(|v| v.as_f64())
    }
    pub fn opt_usize(&self, key: &str) -> Option<usize> {
        self.raw(key).and_then(|v| v.as_u64().map(|x| x as usize).or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f as usize)))
    }
    pub fn usize(&self, key: &str, default: usize) -> usize {
        self.opt_usize(key).unwrap_or(default)
    }
    pub fn bool(&self, key: &str, default: bool) -> bool {
        self.raw(key).and_then(|v| v.as_bool()).unwrap_or(default)
    }
    pub fn str(&self, key: &str, default: &str) -> String {
        self.raw(key).and_then(|v| v.as_str().map(|s| s.to_string())).unwrap_or_else(|| default.to_string())
    }
    pub fn list(&self, key: &str) -> Vec<String> {
        self.raw(key).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default()
    }

    /// A folder option (`paths.data`, ...), relative to the workspace unless absolute.
    pub fn path(&self, name: &str) -> PathBuf {
        match self.raw(&format!("paths.{name}")).and_then(|v| v.as_str()) {
            Some(p) if Path::new(p).is_absolute() => PathBuf::from(p),
            Some(p) => self.workspace.join(p),
            None => self.workspace.join(name),
        }
    }

    pub fn template(&self) -> TemplateCfg {
        let d = TemplateCfg::default();
        TemplateCfg {
            pad_token: self.str("template.pad_token", &d.pad_token),
            system_token: self.str("template.system_token", &d.system_token),
            user_token: self.str("template.user_token", &d.user_token),
            assistant_token: self.str("template.assistant_token", &d.assistant_token),
            end_token: self.str("template.end_token", &d.end_token),
            extra_tokens: self.list("template.extra_tokens"),
            train_on: self.str("template.train_on", &d.train_on),
        }
    }

    // ---- defaults the rest of the crate shares ----------------------------------------------------------------------
    pub fn temperature(&self) -> f64 {
        self.f64("generation.temperature", 0.8)
    }
    pub fn top_k(&self) -> usize {
        self.usize("generation.top_k", 50)
    }
    pub fn top_p(&self) -> f64 {
        self.f64("generation.top_p", 0.95)
    }
    pub fn repetition_penalty(&self) -> f64 {
        self.f64("generation.repetition_penalty", 1.1)
    }
    pub fn repetition_window(&self) -> usize {
        self.usize("generation.repetition_window", 128)
    }
    pub fn stop_strings(&self) -> Vec<String> {
        self.list("generation.stop")
    }
    pub fn system_prompt(&self) -> Option<String> {
        self.raw("assistant.system_prompt").and_then(|v| v.as_str()).map(|s| s.to_string()).filter(|s| !s.is_empty())
    }

    pub fn dump(&self) -> Value {
        let mut m = serde_json::Map::new();
        for (k, v) in &self.flat {
            m.insert(k.clone(), v.clone());
        }
        Value::Object(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_json_dotted_keys_and_auto() {
        let d = std::env::temp_dir().join(format!("dreams_cfg_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), r####"{"generation": {"temperature": 0.3, "top_k": "auto", "stop": ["###"]}, "paths": {"data": "mydata"}, "template": {"end_token": "<|eot|>"}}"####).unwrap();
        let mut c = Config::load(&d).unwrap();
        assert_eq!(c.temperature(), 0.3);
        assert_eq!(c.top_k(), 50, "\"auto\" means: use the derived/default value");
        assert_eq!(c.stop_strings(), vec!["###".to_string()]);
        assert_eq!(c.path("data"), d.join("mydata"));
        assert_eq!(c.path("models"), d.join("models"));
        assert_eq!(c.template().end_token, "<|eot|>");
        c.set("generation.top_k", "7");
        assert_eq!(c.top_k(), 7);
        let _ = std::fs::remove_dir_all(&d);
    }
}
