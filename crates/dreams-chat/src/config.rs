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
                let key = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten(&key, x, out);
            }
        }
        other => {
            out.insert(prefix.to_string(), other.clone());
        }
    }
}

/// Remove `//` and `/* */` comments from JSON text, leaving anything inside a string alone. The Python implementation reads config files
/// this way, and a workspace's `config.json` is shared between the two.
pub fn strip_json_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut it = src.chars().peekable();
    let mut in_str = false;
    while let Some(c) = it.next() {
        if in_str {
            out.push(c);
            if c == '\\' {
                if let Some(n) = it.next() {
                    out.push(n);
                }
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => {
                in_str = true;
                out.push(c);
            }
            '/' if it.peek() == Some(&'/') => {
                for n in it.by_ref() {
                    if n == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            '/' if it.peek() == Some(&'*') => {
                it.next();
                let mut prev = ' ';
                for n in it.by_ref() {
                    if prev == '*' && n == '/' {
                        break;
                    }
                    if n == '\n' {
                        out.push('\n');
                    }
                    prev = n;
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// Legacy optional shape hints; dreams-chat scales generally without enforcing fixed preset tiers.
pub const PRESETS: [(&str, usize, usize, usize, usize); 0] = [];

impl Config {
    pub fn new(workspace: &Path) -> Config {
        Config {
            workspace: workspace.to_path_buf(),
            flat: BTreeMap::new(),
        }
    }

    /// Read `<workspace>/config.json` (absent = all defaults).
    pub fn load(workspace: &Path) -> Result<Config> {
        let mut c = Config::new(workspace);
        let p = workspace.join("config.json");
        if p.exists() {
            let raw =
                std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
            let v: Value =
                serde_json::from_str(&strip_json_comments(raw.trim_start_matches('\u{feff}')))
                    .with_context(|| format!("parsing {}", p.display()))?;
            if !v.is_object() {
                bail!("{} must contain a JSON object", p.display());
            }
            flatten("", &v, &mut c.flat);
        }
        Ok(c)
    }

    /// General shape resolution: removes tiny/small/medium/large preset restrictions so all models scale freely from data or explicit `model.*` settings.
    pub fn apply_preset(&mut self) -> Result<Option<String>> {
        let name = self.str("model.preset", "auto").trim().to_lowercase();
        if name.is_empty() || name == "auto" {
            return Ok(None);
        }
        Ok(Some(name))
    }

    /// `--set key=value` style overrides (the value is parsed as JSON, falling back to a plain string).
    pub fn set(&mut self, key: &str, raw: &str) {
        let v =
            serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
        self.flat.insert(key.to_string(), v);
    }

    pub fn raw(&self, key: &str) -> Option<&Value> {
        self.flat
            .get(key)
            .filter(|v| !v.is_null() && (v.as_str() != Some("auto")))
    }

    pub fn f64(&self, key: &str, default: f64) -> f64 {
        self.opt_f64(key).unwrap_or(default)
    }
    pub fn opt_f64(&self, key: &str) -> Option<f64> {
        self.raw(key).and_then(|v| v.as_f64())
    }
    pub fn opt_usize(&self, key: &str) -> Option<usize> {
        self.raw(key).and_then(|v| {
            v.as_u64()
                .map(|x| x as usize)
                .or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f as usize))
        })
    }
    pub fn usize(&self, key: &str, default: usize) -> usize {
        self.opt_usize(key).unwrap_or(default)
    }
    pub fn bool(&self, key: &str, default: bool) -> bool {
        self.raw(key).and_then(|v| v.as_bool()).unwrap_or(default)
    }
    pub fn str(&self, key: &str, default: &str) -> String {
        self.raw(key)
            .and_then(|v| v.as_str().map(|s| s.to_string()))
            .unwrap_or_else(|| default.to_string())
    }
    pub fn list(&self, key: &str) -> Vec<String> {
        self.raw(key)
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default()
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
    pub fn kv_bits(&self) -> usize {
        self.usize("generation.kv_bits", 0)
    }
    pub fn kv_strategy(&self) -> String {
        if let Some(s) = self.raw("generation.kv_strategy").and_then(|v| v.as_str()) {
            return s.to_string();
        }
        self.str("generation.kv_key_mode", "prod")
    }
    pub fn backend(&self) -> String {
        self.str("generation.backend", "auto")
    }
    pub fn stop_strings(&self) -> Vec<String> {
        self.list("generation.stop")
    }
    pub fn system_prompt(&self) -> Option<String> {
        self.raw("assistant.system_prompt")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
    }

    pub fn dump(&self) -> Value {
        let mut m = serde_json::Map::new();
        for (k, v) in &self.flat {
            m.insert(k.clone(), v.clone());
        }
        Value::Object(m)
    }

    /// Persist a dotted key (e.g. `"server.token"`) into `<workspace>/config.json`, preserving existing keys.
    pub fn persist_key(&self, dotted_key: &str, value: Value) -> Result<()> {
        let p = self.workspace.join("config.json");
        let mut root = if p.exists() {
            let raw =
                std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
            serde_json::from_str::<Value>(&strip_json_comments(raw.trim_start_matches('\u{feff}')))
                .unwrap_or_else(|_| Value::Object(Default::default()))
        } else {
            Value::Object(Default::default())
        };
        if !root.is_object() {
            root = Value::Object(Default::default());
        }
        let parts: Vec<&str> = dotted_key.split('.').collect();
        let mut cur = &mut root;
        for (i, part) in parts.iter().enumerate() {
            if i + 1 == parts.len() {
                if let Some(obj) = cur.as_object_mut() {
                    obj.insert((*part).to_string(), value.clone());
                }
            } else {
                let obj = cur.as_object_mut().expect("object");
                cur = obj
                    .entry((*part).to_string())
                    .or_insert_with(|| Value::Object(Default::default()));
                if !cur.is_object() {
                    *cur = Value::Object(Default::default());
                }
            }
        }
        std::fs::create_dir_all(&self.workspace)?;
        dreams_core::fsx::write_json(&p, &root, true)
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
        assert_eq!(
            c.top_k(),
            50,
            "\"auto\" means: use the derived/default value"
        );
        assert_eq!(c.stop_strings(), vec!["###".to_string()]);
        assert_eq!(c.path("data"), d.join("mydata"));
        assert_eq!(c.path("models"), d.join("models"));
        assert_eq!(c.template().end_token, "<|eot|>");
        c.set("generation.top_k", "7");
        assert_eq!(c.top_k(), 7);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn comments_and_a_byte_order_mark_are_allowed_but_not_inside_strings() {
        let src = "\u{feff}{\n  // the temperature\n  \"generation\": {\"temperature\": 0.25, /* inline */ \"stop\": [\"http://x//y\", \"a\\\"//b\"]},\n  \"train\": {\"budget_minutes\": 5} // trailing\n}";
        let d = std::env::temp_dir().join(format!("dreams_cfg_comments_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), src).unwrap();
        let c = Config::load(&d).unwrap();
        assert_eq!(c.temperature(), 0.25);
        assert_eq!(c.f64("train.budget_minutes", 0.0), 5.0);
        assert_eq!(
            c.stop_strings(),
            vec!["http://x//y".to_string(), "a\"//b".to_string()]
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_preset_fills_only_what_is_not_set() {
        let mut c = Config::new(Path::new("."));
        assert_eq!(c.apply_preset().unwrap(), None);
        c.set("model.preset", "\"custom\"");
        c.set("model.ctx", "128");
        assert_eq!(c.apply_preset().unwrap().as_deref(), Some("custom"));
        assert_eq!(c.usize("model.ctx", 0), 128);
    }
}
