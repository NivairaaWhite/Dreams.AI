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
use dreams_core::rng::Rng;
use dreams_core::tokenizer::Msg;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub enum Record {
    Chat {
        system: Option<String>,
        turns: Vec<Msg>,
    },
    Text(String),
}

impl Record {
    pub fn chars(&self) -> usize {
        match self {
            Record::Text(t) => t.chars().count(),
            Record::Chat { system, turns } => {
                system.as_ref().map_or(0, |s| s.chars().count())
                    + turns
                        .iter()
                        .map(|t| t.content.chars().count())
                        .sum::<usize>()
            }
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

/// Returns true for clean language/code categories that drive primary `val_loss` and auto-tuner decisions.
pub fn is_primary_language_category(cat: &str) -> bool {
    matches!(cat, "conversations" | "code" | "text")
}

/// Infer the logical modality category of a relative path under `data/`.
pub fn category_of(rel_path: &str, is_chat: bool) -> String {
    let norm = rel_path.replace('\\', "/").to_ascii_lowercase();
    for known in [
        "conversations",
        "code",
        "text",
        "images",
        "audio",
        "video",
        "3d",
        "other",
    ] {
        let prefix = format!("devoured/{known}/");
        if norm.starts_with(&prefix) {
            return known.to_string();
        }
    }
    let ext = norm.rsplit('.').next().unwrap_or("");
    if matches!(
        ext,
        "rs" | "py"
            | "js"
            | "ts"
            | "tsx"
            | "jsx"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "hpp"
            | "java"
            | "go"
            | "sh"
            | "ps1"
            | "bat"
            | "sql"
            | "toml"
            | "yaml"
            | "yml"
            | "css"
            | "html"
    ) {
        return "code".to_string();
    }
    if is_chat {
        "conversations".to_string()
    } else {
        "text".to_string()
    }
}

#[derive(Default)]
pub struct Corpus {
    pub records: Vec<Record>,
    /// Modality category parallel to `records` (`conversations`, `code`, `text`, `other`, ...).
    pub categories: Vec<String>,
    /// Relative source file path parallel to `records`.
    pub sources: Vec<String>,
    pub files: usize,
    pub skipped: Vec<(String, String)>,
    pub duplicates: usize,
}

impl Corpus {
    pub fn total_chars(&self) -> usize {
        self.records.iter().map(|r| r.chars()).sum()
    }

    /// Deterministic stratified split within and across every `(category, source_file)` group.
    /// Ensures validation has the exact same distribution as training and interleaves both outputs.
    #[allow(clippy::type_complexity)]
    pub fn split_stratified(
        &self,
        val_fraction: f64,
        min_docs: usize,
    ) -> (Vec<(&Record, &str)>, Vec<(&Record, &str)>) {
        let n = self.records.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let frac = val_fraction.clamp(0.0, 0.5);
        let mut groups: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
        for i in 0..n {
            let cat = self
                .categories
                .get(i)
                .map(|s| s.as_str())
                .unwrap_or_else(|| {
                    if matches!(self.records[i], Record::Chat { .. }) {
                        "conversations"
                    } else {
                        "text"
                    }
                });
            let src = self.sources.get(i).map(|s| s.as_str()).unwrap_or("");
            groups
                .entry((cat.to_string(), src.to_string()))
                .or_default()
                .push(i);
        }

        let mut train_idx: Vec<usize> = Vec::new();
        let mut val_idx: Vec<usize> = Vec::new();
        let mut leftover_groups: Vec<Vec<usize>> = Vec::new();

        for ((cat, src), mut idxs) in groups {
            let seed = 0xD8EA_1A55_u64 ^ fnv64(&format!("{cat}::{src}"));
            let mut rng = Rng::new(seed);
            rng.shuffle(&mut idxs);
            let mut vcount = ((idxs.len() as f64) * frac).round() as usize;
            if frac > 0.0 && idxs.len() >= 10 && vcount == 0 {
                vcount = 1;
            }
            vcount = vcount.min(idxs.len() / 2);
            val_idx.extend_from_slice(&idxs[..vcount]);
            let rem = idxs[vcount..].to_vec();
            leftover_groups.push(rem);
        }

        // Top up round-robin across groups if below `min_docs` (capped at 20% of corpus).
        let want = min_docs.min(n / 5);
        let mut added = true;
        while val_idx.len() < want && added {
            added = false;
            for g in &mut leftover_groups {
                if val_idx.len() >= want {
                    break;
                }
                if g.len() > 1 {
                    if let Some(idx) = g.pop() {
                        val_idx.push(idx);
                        added = true;
                    }
                }
            }
        }
        for g in leftover_groups {
            train_idx.extend(g);
        }

        // Deterministically shuffle across all categories and files so neither split is ever file-ordered.
        let mut tr_rng = Rng::new(0x7A11_5EED_u64 ^ (n as u64));
        let mut va_rng = Rng::new(0xBA11_5EED_u64 ^ (n as u64));
        tr_rng.shuffle(&mut train_idx);
        va_rng.shuffle(&mut val_idx);

        let cat_of = |i: usize| -> &str {
            self.categories
                .get(i)
                .map(|s| s.as_str())
                .unwrap_or_else(|| {
                    if matches!(self.records[i], Record::Chat { .. }) {
                        "conversations"
                    } else {
                        "text"
                    }
                })
        };
        let train = train_idx
            .into_iter()
            .map(|i| (&self.records[i], cat_of(i)))
            .collect();
        let val = val_idx
            .into_iter()
            .map(|i| (&self.records[i], cat_of(i)))
            .collect();
        (train, val)
    }

    /// (train, validation): deterministic stratified shuffle across every file and category.
    pub fn split(&self, val_fraction: f64, min_docs: usize) -> (Vec<&Record>, Vec<&Record>) {
        let (tr, va) = self.split_stratified(val_fraction, min_docs);
        (
            tr.into_iter().map(|(r, _)| r).collect(),
            va.into_iter().map(|(r, _)| r).collect(),
        )
    }
}

fn role_of(s: &str) -> Option<&'static str> {
    match s.to_lowercase().as_str() {
        "system" => Some("system"),
        "user" | "human" | "prompter" | "customer" | "a" | "speaker_a" => Some("user"),
        "assistant" | "gpt" | "bot" | "model" | "ai" | "chatgpt" | "b" | "speaker_b" => {
            Some("assistant")
        }
        _ => None,
    }
}

fn str_field<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| v.get(*k).and_then(|x| x.as_str()))
        .filter(|s| !s.trim().is_empty())
}

fn chat_from_messages(arr: &[Value], system: Option<String>) -> Option<Record> {
    let mut sys = system;
    let mut turns: Vec<Msg> = Vec::new();
    for m in arr {
        let Some(role) = m
            .get("role")
            .or_else(|| m.get("from"))
            .and_then(|x| x.as_str())
            .and_then(role_of)
        else {
            continue;
        }; // tool/function messages are skipped
        let Some(content) = m
            .get("content")
            .or_else(|| m.get("value"))
            .or_else(|| m.get("text"))
            .and_then(|x| x.as_str())
            .map(|c| c.trim().to_string())
        else {
            continue;
        };
        if content.is_empty() {
            continue;
        }
        if role == "system" {
            if sys.is_none() && turns.is_empty() {
                sys = Some(content);
            }
            continue;
        }
        turns.push(Msg {
            role: role.to_string(),
            content,
        });
    }
    if turns.iter().any(|t| t.role == "assistant") {
        Some(Record::Chat { system: sys, turns })
    } else {
        None
    }
}

pub fn row_to_record(v: &Value) -> Option<Record> {
    let system = str_field(v, &["system", "system_prompt"]).map(|s| s.trim().to_string());
    for key in [
        "messages",
        "conversations",
        "conversation",
        "dialog",
        "turns",
    ] {
        if let Some(arr) = v.get(key).and_then(|x| x.as_array()) {
            return chat_from_messages(arr, system);
        }
    }
    let user = match (
        str_field(
            v,
            &["instruction", "prompt", "question", "query", "input_text"],
        ),
        str_field(v, &["input", "context"]),
    ) {
        (Some(i), Some(c)) if v.get("instruction").is_some() => {
            Some(format!("{}\n\n{}", i.trim(), c.trim()))
        }
        (Some(i), _) => Some(i.trim().to_string()),
        _ => None,
    };
    let answer = str_field(
        v,
        &[
            "output",
            "completion",
            "response",
            "answer",
            "chosen",
            "target",
        ],
    );
    if let (Some(u), Some(a)) = (user, answer) {
        return Some(Record::Chat {
            system,
            turns: vec![Msg::new("user", &u), Msg::new("assistant", a.trim())],
        });
    }
    str_field(v, &["text", "content", "body"]).map(|t| Record::Text(t.trim().to_string()))
}

fn glob_match(pat: &[char], name: &[char]) -> bool {
    match (pat.first(), name.first()) {
        (None, None) => true,
        (Some('*'), _) => {
            glob_match(&pat[1..], name) || (!name.is_empty() && glob_match(pat, &name[1..]))
        }
        (Some('?'), Some(_)) => glob_match(&pat[1..], &name[1..]),
        (Some(p), Some(n)) if p == n => glob_match(&pat[1..], &name[1..]),
        _ => false,
    }
}

pub fn ignored(name: &str, patterns: &[String]) -> bool {
    let n: Vec<char> = name.to_lowercase().chars().collect();
    patterns
        .iter()
        .any(|p| glob_match(&p.to_lowercase().chars().collect::<Vec<_>>(), &n))
}

const IGNORE_TEMP: [&str; 4] = ["*.tmp", "*.part", "*.crdownload", "*.swp"];

fn collect_files(dir: &Path, recursive: bool, ignore: &[String], out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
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

/// The rows of a JSON / JSON Lines file, and a note about anything dropped. JSON Lines is read leniently: a line that is not JSON (a torn
/// last line, a stray log message) costs that line, not the file; only a file with no usable line at all is an error.
fn rows_of(path: &Path, text: &str) -> std::result::Result<(Vec<Value>, Option<String>), String> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let text = text.trim_start_matches('\u{feff}'); // a byte-order mark is not part of the JSON
    if ext == "jsonl" || ext == "ndjson" {
        let mut rows = Vec::new();
        let mut bad: Vec<String> = Vec::new();
        let mut bad_count = 0usize;
        for (i, line) in text.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            match serde_json::from_str::<Value>(l) {
                Ok(v) => rows.push(v),
                Err(e) => {
                    bad_count += 1;
                    if bad.len() < 3 {
                        bad.push(format!("line {}: {e}", i + 1));
                    }
                }
            }
        }
        if rows.is_empty() && bad_count > 0 {
            return Err(bad.join("; "));
        }
        let note = (bad_count > 0).then(|| {
            format!(
                "{bad_count} line(s) were not valid JSON and were left out ({})",
                bad.join("; ")
            )
        });
        return Ok((rows, note));
    }
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let rows = match v {
        Value::Array(a) => a,
        Value::Object(ref m) => {
            let list = ["data", "train", "examples", "rows", "records", "items"]
                .iter()
                .find_map(|k| m.get(*k).and_then(|x| x.as_array()).cloned());
            list.unwrap_or_else(|| vec![v.clone()])
        }
        other => vec![other],
    };
    Ok((rows, None))
}

/// Read everything under the data folder without closed extension filters or silent binary skips.
pub fn load_corpus(data_dir: &Path, cfg: &Config) -> Result<Corpus> {
    let mut ignore = cfg.list("data.ignore");
    if ignore.is_empty() {
        ignore = IGNORE_TEMP.iter().map(|s| s.to_string()).collect();
    }
    let allowed: Vec<String> = cfg
        .list("data.extensions")
        .iter()
        .map(|e| e.trim_start_matches('.').to_lowercase())
        .collect();
    let chunk = cfg.usize("data.text_chunk_chars", 4000).max(200);
    let (min_chars, max_chars) = (
        cfg.usize("data.min_chars", 1),
        cfg.opt_usize("data.max_chars"),
    );
    let dedupe = cfg.bool("data.dedupe", true);
    let mut files = Vec::new();
    collect_files(
        data_dir,
        cfg.bool("data.recursive", true),
        &ignore,
        &mut files,
    );
    files.sort();
    let mut corpus = Corpus::default();
    let mut seen: HashSet<u64> = HashSet::new();
    let include_media = cfg.bool("data.include_media_blobs", false);
    for path in files {
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if !allowed.is_empty() && !allowed.contains(&ext) {
            continue;
        }
        let shown = path
            .strip_prefix(data_dir)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();
        if !include_media {
            let norm = shown.replace('\\', "/").to_ascii_lowercase();
            if norm.starts_with("devoured/images/")
                || norm.starts_with("devoured/audio/")
                || norm.starts_with("devoured/video/")
                || norm.starts_with("devoured/3d/")
            {
                continue;
            }
        }
        let raw = match std::fs::read(&path) {
            Ok(r) => r,
            Err(e) => {
                corpus.skipped.push((shown, format!("unreadable: {e}")));
                continue;
            }
        };
        let is_binary = dreams_omnivore::sniff::is_binary_magic(&raw, &shown.to_ascii_lowercase())
            || raw.iter().take(4096).any(|&b| b == 0);
        let found: Vec<Record> = if is_binary {
            let ud = dreams_omnivore::universal::digest_universal(&shown, &raw);
            chunk_text(&ud.summary_text, chunk)
                .into_iter()
                .map(Record::Text)
                .collect()
        } else {
            let text = dreams_omnivore::sniff::decode_text(&raw);
            if matches!(ext.as_str(), "jsonl" | "ndjson" | "json") {
                match rows_of(&path, &text) {
                    Ok((rows, note)) => {
                        if let Some(note) = note {
                            corpus.skipped.push((shown.clone(), note));
                        }
                        let mut found = Vec::with_capacity(rows.len());
                        for r in &rows {
                            if let Some(rec) = row_to_record(r) {
                                found.push(rec);
                            } else {
                                found.push(Record::Text(format!("// source: {shown}\n{r}")));
                            }
                        }
                        found
                    }
                    Err(e) => {
                        corpus
                            .skipped
                            .push((shown.clone(), format!("salvaged as plain text ({e})")));
                        chunk_text(&text, chunk)
                            .into_iter()
                            .map(Record::Text)
                            .collect()
                    }
                }
            } else {
                chunk_text(&text, chunk)
                    .into_iter()
                    .map(Record::Text)
                    .collect()
            }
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
            let cat = category_of(&shown, matches!(r, Record::Chat { .. }));
            corpus.categories.push(cat);
            corpus.sources.push(shown.clone());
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
        assert_eq!(
            chat,
            Record::Chat {
                system: Some("be brief".into()),
                turns: vec![Msg::new("user", "hi"), Msg::new("assistant", "hello")]
            }
        );
        let sharegpt = row_to_record(&json!({"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]})).unwrap();
        assert!(matches!(sharegpt, Record::Chat { .. }));
        let alpaca =
            row_to_record(&json!({"instruction": "Translate", "input": "chat", "output": "cat"}))
                .unwrap();
        assert_eq!(
            alpaca,
            Record::Chat {
                system: None,
                turns: vec![
                    Msg::new("user", "Translate\n\nchat"),
                    Msg::new("assistant", "cat")
                ]
            }
        );
        assert_eq!(
            row_to_record(&json!({"prompt": "p", "completion": "c"}))
                .unwrap()
                .text(),
            "p\nc"
        );
        assert_eq!(
            row_to_record(&json!({"text": " plain "})).unwrap(),
            Record::Text("plain".into())
        );
        assert!(row_to_record(
            &json!({"messages": [{"role": "user", "content": "only a question"}]})
        )
        .is_none());
        assert!(row_to_record(&json!({"numbers": [1, 2]})).is_none());
    }

    #[test]
    fn globs() {
        let pats: Vec<String> = ["*.tmp", ".*", "readme*"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(
            ignored("a.TMP", &pats) && ignored(".hidden", &pats) && ignored("README.md", &pats)
        );
        assert!(!ignored("data.jsonl", &pats));
    }

    #[test]
    fn loads_every_file_including_binaries_and_salvages_json() {
        let d = std::env::temp_dir().join(format!("dreams_rec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("sub")).unwrap();
        std::fs::write(d.join("a.jsonl"), "{\"prompt\":\"2+2?\",\"completion\":\"4\"}\n{\"prompt\":\"2+2?\",\"completion\":\"4\"}\n{\"nothing\":1}\n").unwrap();
        std::fs::write(d.join("sub/notes.md"), "# Title\n\nSome notes about cats.").unwrap();
        std::fs::write(d.join("bad.json"), "{not json").unwrap();
        std::fs::write(d.join("blob.bin"), [0u8, 1, 2, 3]).unwrap();
        std::fs::write(d.join("README.md"), "included").unwrap();
        // a byte-order mark, and a torn last line: good rows survive and nothing is silently dropped
        std::fs::write(d.join("bom.jsonl"), "\u{feff}{\"text\":\"first good row\"}\n{\"text\":\"second good row\"}\n{\"text\":\"torn").unwrap();
        let c = load_corpus(&d, &Config::new(&d)).unwrap();
        assert!(
            c.records.iter().any(|r| r.text() == "first good row")
                && c.records.iter().any(|r| r.text() == "second good row"),
            "{:?}",
            c.skipped
        );
        assert!(
            c.records
                .iter()
                .any(|r| r.text().contains("Universal Binary Digest")
                    || r.text().contains("blob.bin"))
        );
        assert!(c.records.iter().any(|r| r.text() == "included"));
        assert!(
            c.skipped
                .iter()
                .any(|s| s.0 == "bom.jsonl" && s.1.contains("1 line(s) were not valid JSON")),
            "{:?}",
            c.skipped
        );
        let (tr, va) = c.split(0.02, 20);
        assert_eq!(tr.len() + va.len(), c.records.len());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn stratified_split_balances_categories_and_is_deterministic() {
        let mut c = Corpus::default();
        for i in 0..100 {
            c.records
                .push(Record::Text(format!("conv message number {i} hello")));
            c.categories.push("conversations".into());
            c.sources.push("devoured/conversations/a.jsonl".into());
        }
        for i in 0..100 {
            c.records.push(Record::Text(format!(
                "fn code_item_{i}() {{ let x = {i}; }}"
            )));
            c.categories.push("code".into());
            c.sources.push("devoured/code/b.rs".into());
        }
        for i in 0..100 {
            c.records
                .push(Record::Text(format!("article paragraph {i} world")));
            c.categories.push("text".into());
            c.sources.push("devoured/text/c.txt".into());
        }
        let (tr1, va1) = c.split_stratified(0.1, 10);
        let (tr2, va2) = c.split_stratified(0.1, 10);
        assert_eq!(tr1.len() + va1.len(), 300);
        assert_eq!(va1.len(), 30);
        assert_eq!(va1, va2, "stratified split must be deterministic");
        assert_eq!(tr1, tr2);
        for cat in ["conversations", "code", "text"] {
            let vc = va1.iter().filter(|(_, k)| *k == cat).count();
            assert_eq!(vc, 10, "expected 10 val records for {cat}, got {vc}");
        }
        // Verify validation rows are interleaved across categories (not file-ordered).
        let first10_cats: HashSet<&str> = va1.iter().take(10).map(|(_, k)| *k).collect();
        assert!(
            first10_cats.len() >= 2,
            "expected mixed categories at head of val split, got {first10_cats:?}"
        );
    }
}
