//! Turning whatever is in the data folder into training records.
//!
//! Drop files anywhere under `data/`:
//!
//! * `.jsonl` / `.json`   one object per row. Recognised shapes: `{"messages":[{"role","content"}...]}` (OpenAI), `{"conversations":[{"from","value"}...]}`
//!   (ShareGPT), `{"instruction","input"?,"output"}` (Alpaca), `{"prompt","completion"|"response"|"answer"|"chosen"}`, `{"question","answer"}`, `{"text"}`;
//!   an optional `"system"` string is used as the system message
//! * text-like files (`.txt .md .rst .py .rs .c .js .html ...`) become plain-text records, cut into pieces of `data.text_chunk_chars`
//!
//! Anything unreadable is skipped and REPORTED, never fatal. Records are de-duplicated and split into training and validation by a hash of their
//! content, so the split is stable when you add data.

use crate::config::Config;
use anyhow::Result;
use dreams_agent::memory::chunk_text;
use dreams_core::tokenizer::Msg;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub enum Record {
    Chat { system: Option<String>, turns: Vec<Msg> },
    Text(String),
}

impl Record {
    pub fn chars(&self) -> usize {
        match self {
            Record::Text(t) => t.chars().count(),
            Record::Chat { system, turns } => system.as_ref().map_or(0, |s| s.chars().count()) + turns.iter().map(|t| t.content.chars().count()).sum::<usize>(),
        }
    }

    /// All the text of the record (for training the tokenizer and for hashing).
    pub fn text(&self) -> String {
        match self {
            Record::Text(t) => t.clone(),
            Record::Chat { system, turns } => {
                let mut parts: Vec<&str> = Vec::new();
                if let Some(s) = system {
                    parts.push(s);
                }
                parts.extend(turns.iter().map(|t| t.content.as_str()));
                parts.join("\n")
            }
        }
    }

    pub fn hash(&self) -> u64 {
        let mut h = fnv64(&self.text());
        if let Record::Chat { turns, .. } = self {
            h = h.wrapping_mul(31).wrapping_add(turns.len() as u64);
        }
        h
    }
}

pub fn fnv64(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    // finalise so that nearby inputs spread over the whole range (the validation split uses the value modulo 10000)
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

#[derive(Default)]
pub struct Corpus {
    pub records: Vec<Record>,
    pub files: usize,
    pub skipped: Vec<(String, String)>,
    pub duplicates: usize,
}

impl Corpus {
    pub fn total_chars(&self) -> usize {
        self.records.iter().map(|r| r.chars()).sum()
    }

    /// (train, validation): by content hash, at least `min_docs` validation records when the corpus is big enough to spare them.
    pub fn split(&self, val_fraction: f64, min_docs: usize) -> (Vec<&Record>, Vec<&Record>) {
        let cut = (val_fraction.clamp(0.0, 0.5) * 10_000.0) as u64;
        let mut val_idx: HashSet<usize> = self.records.iter().enumerate().filter(|(_, r)| r.hash() % 10_000 < cut).map(|(i, _)| i).collect();
        let want = min_docs.min(self.records.len() / 5);
        if val_idx.len() < want {
            let mut order: Vec<usize> = (0..self.records.len()).filter(|i| !val_idx.contains(i)).collect();
            order.sort_by_key(|&i| self.records[i].hash());
            for i in order.into_iter().take(want - val_idx.len()) {
                val_idx.insert(i);
            }
        }
        let (mut train, mut val) = (Vec::new(), Vec::new());
        for (i, r) in self.records.iter().enumerate() {
            if val_idx.contains(&i) {
                val.push(r);
            } else {
                train.push(r);
            }
        }
        (train, val)
    }
}

fn role_of(s: &str) -> Option<&'static str> {
    match s.to_lowercase().as_str() {
        "system" => Some("system"),
        "user" | "human" | "prompter" | "customer" => Some("user"),
        "assistant" | "gpt" | "bot" | "model" | "ai" | "chatgpt" => Some("assistant"),
        _ => None,
    }
}

fn str_field<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| v.get(*k).and_then(|x| x.as_str())).filter(|s| !s.trim().is_empty())
}

fn chat_from_messages(arr: &[Value], system: Option<String>) -> Option<Record> {
    let mut sys = system;
    let mut turns: Vec<Msg> = Vec::new();
    for m in arr {
        let Some(role) = m.get("role").or_else(|| m.get("from")).and_then(|x| x.as_str()).and_then(role_of) else { continue }; // tool/function messages are skipped
        let Some(content) = m.get("content").or_else(|| m.get("value")).or_else(|| m.get("text")).and_then(|x| x.as_str()).map(|c| c.trim().to_string()) else { continue };
        if content.is_empty() {
            continue;
        }
        if role == "system" {
            if sys.is_none() && turns.is_empty() {
                sys = Some(content);
            }
            continue;
        }
        turns.push(Msg { role: role.to_string(), content });
    }
    if turns.iter().any(|t| t.role == "assistant") {
        Some(Record::Chat { system: sys, turns })
    } else {
        None
    }
}

pub fn row_to_record(v: &Value) -> Option<Record> {
    let system = str_field(v, &["system", "system_prompt"]).map(|s| s.trim().to_string());
    for key in ["messages", "conversations", "conversation", "dialog"] {
        if let Some(arr) = v.get(key).and_then(|x| x.as_array()) {
            return chat_from_messages(arr, system);
        }
    }
    let user = match (str_field(v, &["instruction", "prompt", "question", "query", "input_text"]), str_field(v, &["input", "context"])) {
        (Some(i), Some(c)) if v.get("instruction").is_some() => Some(format!("{}\n\n{}", i.trim(), c.trim())),
        (Some(i), _) => Some(i.trim().to_string()),
        _ => None,
    };
    let answer = str_field(v, &["output", "completion", "response", "answer", "chosen", "target"]);
    if let (Some(u), Some(a)) = (user, answer) {
        return Some(Record::Chat { system, turns: vec![Msg::new("user", &u), Msg::new("assistant", a.trim())] });
    }
    str_field(v, &["text", "content", "body"]).map(|t| Record::Text(t.trim().to_string()))
}

fn glob_match(pat: &[char], name: &[char]) -> bool {
    match (pat.first(), name.first()) {
        (None, None) => true,
        (Some('*'), _) => glob_match(&pat[1..], name) || (!name.is_empty() && glob_match(pat, &name[1..])),
        (Some('?'), Some(_)) => glob_match(&pat[1..], &name[1..]),
        (Some(p), Some(n)) if p == n => glob_match(&pat[1..], &name[1..]),
        _ => false,
    }
}

pub fn ignored(name: &str, patterns: &[String]) -> bool {
    let n: Vec<char> = name.to_lowercase().chars().collect();
    patterns.iter().any(|p| glob_match(&p.to_lowercase().chars().collect::<Vec<_>>(), &n))
}

const TEXT_EXT: [&str; 22] = ["txt", "md", "markdown", "rst", "py", "rs", "c", "h", "cpp", "js", "ts", "java", "go", "sh", "html", "htm", "tex", "log", "toml", "yaml", "yml", "xml"];

fn collect_files(dir: &Path, recursive: bool, ignore: &[String], out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if ignored(&name, ignore) {
            continue;
        }
        match e.file_type() {
            Ok(ft) if ft.is_dir() => {
                if recursive {
                    collect_files(&p, recursive, ignore, out);
                }
            }
            Ok(_) => out.push(p),
            Err(_) => {}
        }
    }
}

fn rows_of(path: &Path, text: &str) -> std::result::Result<Vec<Value>, String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if ext == "jsonl" || ext == "ndjson" {
        let mut rows = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            rows.push(serde_json::from_str::<Value>(l).map_err(|e| format!("line {}: {e}", i + 1))?);
        }
        return Ok(rows);
    }
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    Ok(match v {
        Value::Array(a) => a,
        Value::Object(ref m) => {
            let list = ["data", "train", "examples", "rows", "records", "items"].iter().find_map(|k| m.get(*k).and_then(|x| x.as_array()).cloned());
            list.unwrap_or_else(|| vec![v.clone()])
        }
        other => vec![other],
    })
}

/// Read everything under the data folder.
pub fn load_corpus(data_dir: &Path, cfg: &Config) -> Result<Corpus> {
    let mut ignore = cfg.list("data.ignore");
    if ignore.is_empty() {
        ignore = ["*.tmp", ".*", "~*", "*.part", "*.crdownload", "*.swp", "thumbs.db", "desktop.ini", "dataset.json", "readme*"].iter().map(|s| s.to_string()).collect();
    }
    let allowed: Vec<String> = cfg.list("data.extensions").iter().map(|e| e.trim_start_matches('.').to_lowercase()).collect();
    let chunk = cfg.usize("data.text_chunk_chars", 4000).max(200);
    let (min_chars, max_chars) = (cfg.usize("data.min_chars", 2), cfg.opt_usize("data.max_chars"));
    let dedupe = cfg.bool("data.dedupe", true);
    let mut files = Vec::new();
    collect_files(data_dir, cfg.bool("data.recursive", true), &ignore, &mut files);
    files.sort();
    let mut corpus = Corpus::default();
    let mut seen: HashSet<u64> = HashSet::new();
    for path in files {
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let wanted = if allowed.is_empty() { ext == "jsonl" || ext == "ndjson" || ext == "json" || TEXT_EXT.contains(&ext.as_str()) } else { allowed.contains(&ext) };
        let shown = path.strip_prefix(data_dir).unwrap_or(&path).to_string_lossy().into_owned();
        if !wanted {
            continue;
        }
        let raw = match std::fs::read(&path) {
            Ok(r) => r,
            Err(e) => {
                corpus.skipped.push((shown, format!("unreadable: {e}")));
                continue;
            }
        };
        if raw.iter().take(4096).any(|&b| b == 0) {
            corpus.skipped.push((shown, "looks binary".into()));
            continue;
        }
        let text = String::from_utf8_lossy(&raw).into_owned();
        let found: Vec<Record> = if matches!(ext.as_str(), "jsonl" | "ndjson" | "json") {
            match rows_of(&path, &text) {
                Ok(rows) => {
                    let n = rows.len();
                    let found: Vec<Record> = rows.iter().filter_map(row_to_record).collect();
                    if found.len() < n {
                        corpus.skipped.push((shown.clone(), format!("{} of {n} rows had no recognisable shape", n - found.len())));
                    }
                    found
                }
                Err(e) => {
                    corpus.skipped.push((shown, format!("not valid JSON: {e}")));
                    continue;
                }
            }
        } else {
            chunk_text(&text, chunk).into_iter().map(Record::Text).collect()
        };
        corpus.files += 1;
        for mut r in found {
            if let (Some(m), Record::Text(t)) = (max_chars, &mut r) {
                *t = t.chars().take(m).collect();
            }
            if r.chars() < min_chars {
                continue;
            }
            if dedupe && !seen.insert(r.hash()) {
                corpus.duplicates += 1;
                continue;
            }
            corpus.records.push(r);
        }
    }
    Ok(corpus)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn recognises_the_common_dataset_shapes() {
        let chat = row_to_record(&json!({"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})).unwrap();
        assert_eq!(chat, Record::Chat { system: Some("be brief".into()), turns: vec![Msg::new("user", "hi"), Msg::new("assistant", "hello")] });
        let sharegpt = row_to_record(&json!({"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]})).unwrap();
        assert!(matches!(sharegpt, Record::Chat { .. }));
        let alpaca = row_to_record(&json!({"instruction": "Translate", "input": "chat", "output": "cat"})).unwrap();
        assert_eq!(alpaca, Record::Chat { system: None, turns: vec![Msg::new("user", "Translate\n\nchat"), Msg::new("assistant", "cat")] });
        assert_eq!(row_to_record(&json!({"prompt": "p", "completion": "c"})).unwrap().text(), "p\nc");
        assert_eq!(row_to_record(&json!({"text": " plain "})).unwrap(), Record::Text("plain".into()));
        assert!(row_to_record(&json!({"messages": [{"role": "user", "content": "only a question"}]})).is_none());
        assert!(row_to_record(&json!({"numbers": [1, 2]})).is_none());
    }

    #[test]
    fn globs() {
        let pats: Vec<String> = ["*.tmp", ".*", "readme*"].iter().map(|s| s.to_string()).collect();
        assert!(ignored("a.TMP", &pats) && ignored(".hidden", &pats) && ignored("README.md", &pats));
        assert!(!ignored("data.jsonl", &pats));
    }

    #[test]
    fn loads_a_folder_reports_problems_and_dedupes() {
        let d = std::env::temp_dir().join(format!("dreams_rec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("sub")).unwrap();
        std::fs::write(d.join("a.jsonl"), "{\"prompt\":\"2+2?\",\"completion\":\"4\"}\n{\"prompt\":\"2+2?\",\"completion\":\"4\"}\n{\"nothing\":1}\n").unwrap();
        std::fs::write(d.join("sub/notes.md"), "# Title\n\nSome notes about cats.").unwrap();
        std::fs::write(d.join("bad.json"), "{not json").unwrap();
        std::fs::write(d.join("blob.txt"), [0u8, 1, 2, 3]).unwrap();
        std::fs::write(d.join("README.md"), "ignored").unwrap();
        let c = load_corpus(&d, &Config::new(&d)).unwrap();
        assert_eq!(c.records.len(), 2, "{:?}", c.skipped);
        assert_eq!(c.duplicates, 1);
        assert!(c.skipped.iter().any(|s| s.0 == "bad.json") && c.skipped.iter().any(|s| s.0 == "blob.txt"));
        let (tr, va) = c.split(0.02, 20);
        assert_eq!(tr.len() + va.len(), 2);
        let _ = std::fs::remove_dir_all(&d);
    }
}
