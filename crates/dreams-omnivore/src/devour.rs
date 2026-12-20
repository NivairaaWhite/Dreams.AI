//! `devour`: ingest EVERY file and archive without skipping anything, deduplicate by SHA-256,
//! decode JSON/JSONL/Parquet/CSV/DOCX/Cornell/DailyDialog/3D/media/binaries into neatly separated
//! modality folders under `data/devoured/`, and enforce workspace storage limits.

use crate::archives::expand_path;
use crate::sniff::{decode_text, identify, salvage_json_records, sha256_hex, FileKind};
use crate::tables::build_table_task;
use crate::universal::digest_universal;
use anyhow::{bail, Result};
use dreams_core::fsx;
use parquet::file::reader::{FileReader, SerializedFileReader};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Default storage limit requested for D:\Isolation (5 GiB).
pub const DEFAULT_MAX_STORAGE_BYTES: u64 = 5 * 1024 * 1024 * 1024;

pub const MODALITIES: [&str; 8] = [
    "conversations",
    "code",
    "text",
    "images",
    "audio",
    "video",
    "3d",
    "other",
];

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct DigestReport {
    pub files_seen: usize,
    pub unique_files: usize,
    pub duplicates_skipped: usize,
    pub json_records_fed: usize,
    pub text_docs_fed: usize,
    pub tables_built: usize,
    pub universal_digested: usize,
    pub universal_by_category: BTreeMap<String, usize>,
    pub bytes_written: u64,
    pub notes: Vec<String>,
    pub fed_files: Vec<String>,
}

/// Recursively measure total bytes used under `dir`.
pub fn dir_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                total = total.saturating_add(dir_bytes(&p));
            } else if let Ok(m) = e.metadata() {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

/// Count files and bytes per modality folder under `data/devoured/`.
pub fn modality_stats(devoured_dir: &Path) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    for m in MODALITIES {
        let p = devoured_dir.join(m);
        let mut files = 0usize;
        let mut bytes = 0u64;
        if let Ok(rd) = std::fs::read_dir(&p) {
            for e in rd.flatten() {
                if let Ok(md) = e.metadata() {
                    if md.is_file() {
                        files += 1;
                        bytes = bytes.saturating_add(md.len());
                    }
                }
            }
        }
        out.insert(m.to_string(), json!({ "files": files, "bytes": bytes }));
    }
    out
}

fn collect_inputs(input: &Path, out: &mut Vec<PathBuf>) {
    if input.is_file() {
        out.push(input.to_path_buf());
    } else if input.is_dir() {
        if let Ok(rd) = std::fs::read_dir(input) {
            let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            entries.sort();
            for p in entries {
                collect_inputs(&p, out);
            }
        }
    }
}

fn load_seen_hashes(library_path: &Path) -> HashSet<String> {
    if let Ok(v) = fsx::read_json(library_path) {
        if let Some(arr) = v["hashes"].as_array() {
            return arr
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect();
        }
    }
    HashSet::new()
}

fn save_seen_hashes(library_path: &Path, hashes: &HashSet<String>) -> Result<()> {
    let mut list: Vec<&str> = hashes.iter().map(String::as_str).collect();
    list.sort();
    fsx::write_json(library_path, &json!({ "hashes": list }), true)
}

fn is_code_label(label: &str) -> bool {
    let base = label.rsplit("::").next().unwrap_or(label);
    let low = base
        .rsplit('/')
        .next()
        .unwrap_or(base)
        .rsplit('\\')
        .next()
        .unwrap_or(base)
        .to_ascii_lowercase();
    if matches!(
        low.as_str(),
        "makefile" | "cmakelists.txt" | "dockerfile" | "cargo.toml" | "cargo.lock"
    ) {
        return true;
    }
    let ext = low.rsplit('.').next().unwrap_or("");
    matches!(
        ext,
        "rs" | "py"
            | "js"
            | "ts"
            | "tsx"
            | "jsx"
            | "mjs"
            | "cjs"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "hpp"
            | "java"
            | "go"
            | "sh"
            | "bash"
            | "ps1"
            | "bat"
            | "cmd"
            | "sql"
            | "css"
            | "scss"
            | "html"
            | "htm"
            | "toml"
            | "yaml"
            | "yml"
            | "xml"
            | "ini"
            | "cfg"
            | "conf"
            | "cmake"
            | "gradle"
            | "r"
            | "rb"
            | "php"
            | "swift"
            | "kt"
            | "scala"
            | "lua"
            | "zig"
            | "nim"
    )
}

fn str_val(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => None,
    }
}

fn alternating_dialogue(lines: &[String], system: Option<&str>) -> Option<Value> {
    let clean: Vec<&str> = lines
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if clean.len() < 2 {
        return None;
    }
    let mut msgs = Vec::with_capacity(clean.len() + 1);
    if let Some(s) = system.filter(|s| !s.trim().is_empty()) {
        msgs.push(json!({ "role": "system", "content": s.trim() }));
    }
    for (i, line) in clean.iter().enumerate() {
        let role = if i % 2 == 0 { "user" } else { "assistant" };
        msgs.push(json!({ "role": role, "content": line }));
    }
    Some(json!({ "messages": msgs }))
}

/// Normalize ANY dialogue / instruction / Q&A shape into clean `{"messages":[...]}` or `{"text":...}`.
fn normalize_trainable_record(v: &Value) -> Option<Value> {
    let system = v
        .get("system")
        .or_else(|| v.get("system_prompt"))
        .and_then(str_val);
    if let Some(arr) = v
        .get("messages")
        .or_else(|| v.get("conversations"))
        .or_else(|| v.get("conversation"))
        .or_else(|| v.get("dialog"))
        .and_then(|x| x.as_array())
    {
        let mut msgs = Vec::new();
        if let Some(s) = &system {
            msgs.push(json!({ "role": "system", "content": s }));
        }
        for m in arr {
            if let Some(s) = m.as_str() {
                let role = if msgs.len() % 2 == 0 {
                    "user"
                } else {
                    "assistant"
                };
                if !s.trim().is_empty() {
                    msgs.push(json!({ "role": role, "content": s.trim() }));
                }
                continue;
            }
            let r = m
                .get("role")
                .or_else(|| m.get("from"))
                .or_else(|| m.get("speaker"))
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let role = match r.to_ascii_lowercase().as_str() {
                "system" => "system",
                "user" | "human" | "prompter" | "customer" | "a" | "speaker_a" => "user",
                "assistant" | "gpt" | "bot" | "model" | "ai" | "chatgpt" | "b" | "speaker_b" => {
                    "assistant"
                }
                _ => continue,
            };
            if let Some(c) = m
                .get("content")
                .or_else(|| m.get("value"))
                .or_else(|| m.get("text"))
                .and_then(str_val)
            {
                msgs.push(json!({ "role": role, "content": c }));
            }
        }
        if msgs.iter().any(|m| m["role"] == "assistant") {
            return Some(json!({ "messages": msgs }));
        }
    }
    if let Some(turns) = v.get("turns").and_then(|t| t.as_array()) {
        let mut msgs = Vec::new();
        for t in turns {
            let role_raw = t
                .get("role")
                .or_else(|| t.get("from"))
                .or_else(|| t.get("speaker"))
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let role = match role_raw.to_ascii_lowercase().as_str() {
                "system" => "system",
                "user" | "human" | "a" | "speaker_a" => "user",
                "assistant" | "ai" | "bot" | "b" | "speaker_b" => "assistant",
                _ => continue,
            };
            if let Some(content) = t
                .get("content")
                .or_else(|| t.get("value"))
                .or_else(|| t.get("text"))
                .and_then(str_val)
            {
                msgs.push(json!({ "role": role, "content": content }));
            }
        }
        if msgs.iter().any(|m| m["role"] == "assistant") {
            return Some(json!({ "messages": msgs }));
        }
    }
    // EmpatheticDialogues parquet rows: prompt/context + utterance
    if let (Some(p), Some(u)) = (
        v.get("prompt")
            .or_else(|| v.get("context"))
            .and_then(str_val),
        v.get("utterance").and_then(str_val),
    ) {
        let mut msgs = Vec::new();
        if let Some(s) = system {
            msgs.push(json!({ "role": "system", "content": s }));
        }
        msgs.push(json!({ "role": "user", "content": p }));
        msgs.push(json!({ "role": "assistant", "content": u }));
        return Some(json!({ "messages": msgs }));
    }
    // BlendedSkillTalk parquet rows: free_messages / guided_messages / previous_utterance
    if let (Some(free), Some(guided)) = (
        v.get("free_messages").and_then(|x| x.as_array()),
        v.get("guided_messages").and_then(|x| x.as_array()),
    ) {
        let mut lines = Vec::new();
        if let Some(prev) = v.get("previous_utterance").and_then(|x| x.as_array()) {
            for p in prev {
                if let Some(s) = str_val(p) {
                    lines.push(s);
                }
            }
        }
        for i in 0..free.len().max(guided.len()) {
            if let Some(s) = free.get(i).and_then(str_val) {
                lines.push(s);
            }
            if let Some(s) = guided.get(i).and_then(str_val) {
                lines.push(s);
            }
        }
        if let Some(d) = alternating_dialogue(&lines, v.get("context").and_then(str_val).as_deref())
        {
            return Some(d);
        }
    }
    // Alpaca, Dolly-15k (instruction + context + response), QA
    let user = match (
        v.get("instruction")
            .or_else(|| v.get("prompt"))
            .or_else(|| v.get("question"))
            .or_else(|| v.get("query"))
            .and_then(str_val),
        v.get("input")
            .or_else(|| v.get("context"))
            .and_then(str_val),
    ) {
        (Some(i), Some(c)) => Some(format!("{i}\n\n{c}")),
        (Some(i), None) => Some(i),
        _ => None,
    };
    let ans = v
        .get("output")
        .or_else(|| v.get("response"))
        .or_else(|| v.get("completion"))
        .or_else(|| v.get("answer"))
        .or_else(|| v.get("chosen"))
        .or_else(|| v.get("target"))
        .and_then(str_val);
    if let (Some(u), Some(a)) = (user, ans) {
        let mut msgs = Vec::new();
        if let Some(s) = system {
            msgs.push(json!({ "role": "system", "content": s }));
        }
        msgs.push(json!({ "role": "user", "content": u }));
        msgs.push(json!({ "role": "assistant", "content": a }));
        return Some(json!({ "messages": msgs }));
    }
    if let Some(t) = v
        .get("text")
        .or_else(|| v.get("utterance"))
        .or_else(|| v.get("dialogue"))
        .and_then(str_val)
    {
        return Some(json!({ "text": t }));
    }
    None
}

fn parse_parquet_rows(bytes: &[u8]) -> Result<Vec<Value>> {
    let reader = SerializedFileReader::new(bytes::Bytes::copy_from_slice(bytes))?;
    let mut rows = Vec::new();
    for row in reader.get_row_iter(None)?.flatten() {
        rows.push(row.to_json_value());
    }
    Ok(rows)
}

fn extract_cornell_and_dailydialog(
    label: &str,
    text: &str,
    cornell_lines: &mut HashMap<String, String>,
) -> Vec<Value> {
    let mut convs = Vec::new();
    let lower = label.to_ascii_lowercase();
    if lower.ends_with("movie_lines.txt") {
        for line in text.lines() {
            let parts: Vec<&str> = line.split("+++$+++").map(str::trim).collect();
            if parts.len() >= 5 {
                cornell_lines.insert(parts[0].to_string(), parts[4].to_string());
            }
        }
        return convs;
    }
    if lower.ends_with("movie_conversations.txt") && !cornell_lines.is_empty() {
        for line in text.lines() {
            let parts: Vec<&str> = line.split("+++$+++").map(str::trim).collect();
            if parts.len() >= 4 {
                let list_str = parts[3].trim_matches(|c| c == '[' || c == ']');
                let utts: Vec<String> = list_str
                    .split(',')
                    .map(|id| id.trim().trim_matches(|c| c == '\'' || c == '"'))
                    .filter_map(|id| cornell_lines.get(id).cloned())
                    .collect();
                if let Some(d) = alternating_dialogue(&utts, None) {
                    convs.push(d);
                }
            }
        }
        return convs;
    }
    if text.contains("__eou__") {
        for line in text.lines() {
            let utts: Vec<String> = line
                .split("__eou__")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if let Some(d) = alternating_dialogue(&utts, None) {
                convs.push(d);
            }
        }
    }
    convs
}

struct CategoryWriters {
    devoured_dir: PathBuf,
    budget_root: PathBuf,
    max_bytes: u64,
    used_bytes: u64,
    buffers: BTreeMap<String, Vec<u8>>,
    shard_idx: usize,
    written_files: Vec<String>,
    total_written: u64,
}

impl CategoryWriters {
    fn new(devoured_dir: &Path, budget_root: &Path, max_bytes: u64) -> Result<Self> {
        for m in MODALITIES {
            std::fs::create_dir_all(devoured_dir.join(m))?;
        }
        Ok(Self {
            devoured_dir: devoured_dir.to_path_buf(),
            budget_root: budget_root.to_path_buf(),
            max_bytes,
            used_bytes: dir_bytes(budget_root),
            buffers: BTreeMap::new(),
            shard_idx: 0,
            written_files: Vec::new(),
            total_written: 0,
        })
    }

    fn push_bytes(&mut self, category: &str, ext: &str, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let key = format!("{category}.{ext}");
        let buf = self.buffers.entry(key).or_default();
        buf.extend_from_slice(data);
        if buf.len() >= 16 * 1024 * 1024 {
            self.flush_one(category, ext)?;
        }
        Ok(())
    }

    fn write_asset_if_fits(
        &mut self,
        category: &str,
        label: &str,
        hash: &str,
        bytes: &[u8],
    ) -> Result<()> {
        let headroom = self.max_bytes.saturating_sub(self.used_bytes);
        if (bytes.len() as u64) * 2 >= headroom
            || self.used_bytes + (bytes.len() as u64) > self.max_bytes * 85 / 100
        {
            return Ok(());
        }
        let base = label.rsplit("::").next().unwrap_or(label);
        let ext = base
            .rsplit('.')
            .next()
            .filter(|e| e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()))
            .unwrap_or("bin");
        let fname = format!(
            "{}_{}.{}",
            &hash[..12],
            base.chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                .take(24)
                .collect::<String>(),
            ext
        );
        let dest = self.devoured_dir.join(category).join(fname);
        if !dest.exists() {
            fsx::write_bytes(&dest, bytes)?;
            self.used_bytes = self.used_bytes.saturating_add(bytes.len() as u64);
            self.total_written = self.total_written.saturating_add(bytes.len() as u64);
            self.written_files.push(dest.display().to_string());
        }
        Ok(())
    }

    fn flush_one(&mut self, category: &str, ext: &str) -> Result<()> {
        let key = format!("{category}.{ext}");
        let Some(buf) = self.buffers.get_mut(&key) else {
            return Ok(());
        };
        if buf.is_empty() {
            return Ok(());
        }
        let data = std::mem::take(buf);
        let needed = data.len() as u64;
        let current = dir_bytes(&self.budget_root);
        if current.saturating_add(needed) > self.max_bytes {
            bail!(
                "storage cap exceeded: adding {needed} bytes would exceed {} bytes limit in {}",
                self.max_bytes,
                self.budget_root.display()
            );
        }
        let short = &sha256_hex(&data)[..12];
        self.shard_idx += 1;
        let path = self
            .devoured_dir
            .join(category)
            .join(format!("{category}_{:03}_{short}.{ext}", self.shard_idx));
        let mut f = std::fs::File::create(&path)?;
        f.write_all(&data)?;
        self.used_bytes = current.saturating_add(needed);
        self.total_written = self.total_written.saturating_add(needed);
        self.written_files.push(path.display().to_string());
        Ok(())
    }

    fn flush_all(&mut self) -> Result<()> {
        let keys: Vec<String> = self.buffers.keys().cloned().collect();
        for key in keys {
            if let Some((cat, ext)) = key.split_once('.') {
                self.flush_one(cat, ext)?;
            }
        }
        Ok(())
    }
}

/// Ingest `inputs` (files, folders, `.tar`, `.zip`, `.gz`, `.parquet`, `.docx`, 3D, audio, video, images, binaries)
/// into `workspace/data/devoured/<modality>/` with ZERO silent skips and SHA-256 deduplication, staying within `max_isolation_bytes`.
pub fn devour(
    inputs: &[PathBuf],
    workspace: &Path,
    budget_root: &Path,
    max_isolation_bytes: u64,
) -> Result<DigestReport> {
    let devoured_dir = workspace.join("data").join("devoured");
    let tasks_dir = workspace.join("state").join("tasks");
    let lib_path = workspace.join("state").join("omnivore_library.json");
    std::fs::create_dir_all(&devoured_dir)?;
    std::fs::create_dir_all(&tasks_dir)?;

    let mut seen = load_seen_hashes(&lib_path);
    let mut all_inputs = Vec::new();
    for inp in inputs {
        collect_inputs(inp, &mut all_inputs);
    }
    if all_inputs.is_empty() {
        bail!("no input files found to devour");
    }

    // Ensure movie_lines.txt sorts before movie_conversations.txt when scanning Cornell datasets.
    all_inputs.sort_by_key(|p| {
        let s = p.to_string_lossy().to_ascii_lowercase();
        let rank = if s.ends_with("movie_lines.txt") {
            0u8
        } else if s.ends_with("movie_conversations.txt") {
            1u8
        } else {
            2u8
        };
        (rank, s)
    });

    let mut report = DigestReport::default();
    let mut writers = CategoryWriters::new(&devoured_dir, budget_root, max_isolation_bytes)?;
    let mut cornell_lines: HashMap<String, String> = HashMap::new();

    for path in all_inputs {
        let (entries, notes) = expand_path(&path);
        report.notes.extend(notes);
        for entry in entries {
            report.files_seen += 1;
            let hash = sha256_hex(&entry.bytes);
            if !seen.insert(hash.clone()) {
                report.duplicates_skipped += 1;
                continue;
            }
            report.unique_files += 1;

            match identify(&entry.bytes, &entry.label) {
                FileKind::Parquet => match parse_parquet_rows(&entry.bytes) {
                    Ok(rows) => {
                        for r in rows {
                            if let Some(norm) = normalize_trainable_record(&r) {
                                let cat = if norm.get("messages").is_some() {
                                    "conversations"
                                } else {
                                    "text"
                                };
                                writers.push_bytes(
                                    cat,
                                    "jsonl",
                                    format!("{}\n", norm).as_bytes(),
                                )?;
                                report.json_records_fed += 1;
                            } else {
                                let doc =
                                    json!({ "text": format!("// source: {}\n{}", entry.label, r) });
                                writers.push_bytes(
                                    "text",
                                    "jsonl",
                                    format!("{doc}\n").as_bytes(),
                                )?;
                                report.json_records_fed += 1;
                            }
                        }
                    }
                    Err(e) => {
                        report.notes.push(format!(
                            "{}: parquet structured fallback ({e})",
                            entry.label
                        ));
                        let ud = digest_universal(&entry.label, &entry.bytes);
                        *report
                            .universal_by_category
                            .entry("other".into())
                            .or_insert(0) += 1;
                        report.universal_digested += 1;
                        writers.push_bytes(
                            "other",
                            "jsonl",
                            format!("{}\n", json!({"text": ud.summary_text})).as_bytes(),
                        )?;
                        report.text_docs_fed += 1;
                    }
                },
                FileKind::Binary => {
                    let ud = digest_universal(&entry.label, &entry.bytes);
                    let target_dir = match ud.category.as_str() {
                        "3d" => "3d",
                        "image" => "images",
                        "audio" => "audio",
                        "video" => "video",
                        "document" => "text",
                        _ => "other",
                    };
                    *report
                        .universal_by_category
                        .entry(target_dir.to_string())
                        .or_insert(0) += 1;
                    report.universal_digested += 1;
                    writers.push_bytes(
                        target_dir,
                        "jsonl",
                        format!("{}\n", json!({"text": ud.summary_text})).as_bytes(),
                    )?;
                    if matches!(target_dir, "images" | "audio" | "3d" | "video") {
                        let _ = writers.write_asset_if_fits(
                            target_dir,
                            &entry.label,
                            &hash,
                            &entry.bytes,
                        );
                    }
                    report.text_docs_fed += 1;
                }
                FileKind::Json | FileKind::Jsonl => {
                    let text = decode_text(&entry.bytes);
                    let (recs, bad) = salvage_json_records(&text);
                    for r in recs {
                        if let Some(norm) = normalize_trainable_record(&r) {
                            let cat = if norm.get("messages").is_some() {
                                "conversations"
                            } else if is_code_label(&entry.label) {
                                "code"
                            } else {
                                "text"
                            };
                            writers.push_bytes(cat, "jsonl", format!("{norm}\n").as_bytes())?;
                            report.json_records_fed += 1;
                        } else {
                            let cat = if is_code_label(&entry.label) {
                                "code"
                            } else {
                                "text"
                            };
                            let doc =
                                json!({ "text": format!("// source: {}\n{}", entry.label, r) });
                            writers.push_bytes(cat, "jsonl", format!("{doc}\n").as_bytes())?;
                            report.json_records_fed += 1;
                        }
                    }
                    if bad > 0 {
                        // Never silently drop unparsed lines: preserve raw text cleanly.
                        report.notes.push(format!(
                            "{}: preserved {bad} non-JSON lines into text/",
                            entry.label
                        ));
                        let trimmed = text.trim();
                        if !trimmed.is_empty() {
                            writers.push_bytes(
                                "text",
                                "txt",
                                format!("### {}\n{}\n\n", entry.label, trimmed).as_bytes(),
                            )?;
                            report.text_docs_fed += 1;
                        }
                    }
                }
                FileKind::Delimited => {
                    let text = decode_text(&entry.bytes);
                    let safe_name: String = entry
                        .label
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                        .collect();
                    let short = &hash[..12];
                    if let Ok(task) = build_table_task(&entry.label, &text) {
                        let out_p = tasks_dir.join(format!(
                            "table_{short}_{}.json",
                            &safe_name[safe_name.len().saturating_sub(24)..]
                        ));
                        if fsx::write_json(&out_p, &serde_json::to_value(&task)?, true).is_ok() {
                            report.tables_built += 1;
                        }
                    }
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        writers.push_bytes(
                            "text",
                            "txt",
                            format!("### {}\n{}\n\n", entry.label, trimmed).as_bytes(),
                        )?;
                        report.text_docs_fed += 1;
                    }
                }
                FileKind::Text | FileKind::OfficeDoc => {
                    let text = decode_text(&entry.bytes);
                    let convs =
                        extract_cornell_and_dailydialog(&entry.label, &text, &mut cornell_lines);
                    if !convs.is_empty() {
                        for c in convs {
                            writers.push_bytes(
                                "conversations",
                                "jsonl",
                                format!("{c}\n").as_bytes(),
                            )?;
                            report.json_records_fed += 1;
                        }
                    } else if entry
                        .label
                        .to_ascii_lowercase()
                        .ends_with("movie_lines.txt")
                        && !cornell_lines.is_empty()
                    {
                        // Already indexed in memory for movie_conversations.txt; avoid duplicating raw `+++$+++` markup into text/.
                    } else {
                        let trimmed = text.trim();
                        let cat = if is_code_label(&entry.label) {
                            "code"
                        } else {
                            "text"
                        };
                        let payload = if trimmed.is_empty() {
                            format!(
                                "### {}\n[empty file {} bytes]\n\n",
                                entry.label,
                                entry.bytes.len()
                            )
                        } else {
                            format!("### {}\n{}\n\n", entry.label, trimmed)
                        };
                        writers.push_bytes(cat, "txt", payload.as_bytes())?;
                        report.text_docs_fed += 1;
                    }
                }
                FileKind::ArchiveZip | FileKind::ArchiveTar | FileKind::ArchiveGzip => {
                    let ud = digest_universal(&entry.label, &entry.bytes);
                    writers.push_bytes(
                        "other",
                        "jsonl",
                        format!("{}\n", json!({"text": ud.summary_text})).as_bytes(),
                    )?;
                    report.text_docs_fed += 1;
                }
            }
        }
    }

    writers.flush_all()?;
    report.bytes_written = writers.total_written;
    report.fed_files = writers.written_files;
    save_seen_hashes(&lib_path, &seen)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devours_categorized_and_deduplicates_nested_zip_in_tar() {
        let dir = std::env::temp_dir().join(format!("dreams_omnivore_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut zip_buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(std::io::Cursor::new(&mut zip_buf));
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("a.txt", opts).unwrap();
            zw.write_all(b"hello world from dreams").unwrap();
            zw.start_file("dup.txt", opts).unwrap();
            zw.write_all(b"hello world from dreams").unwrap();
            zw.start_file("b.jsonl", opts).unwrap();
            zw.write_all(b"{\"prompt\":\"hi\",\"completion\":\"hello\"}\n{bad json\n")
                .unwrap();
            zw.start_file("lib.rs", opts).unwrap();
            zw.write_all(b"pub fn add(a: i32, b: i32) -> i32 { a + b }")
                .unwrap();
            zw.finish().unwrap();
        }
        let tar_path = dir.join("pack.tar");
        {
            let f = std::fs::File::create(&tar_path).unwrap();
            let mut tb = tar::Builder::new(f);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(zip_buf.len() as u64);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            tb.append_data(&mut hdr, "inner.zip", &zip_buf[..]).unwrap();
            tb.finish().unwrap();
        }

        let ws = dir.join("ws");
        let rep = devour(&[tar_path], &ws, &ws, DEFAULT_MAX_STORAGE_BYTES).unwrap();
        assert_eq!(rep.files_seen, 4);
        assert_eq!(rep.unique_files, 3);
        assert_eq!(rep.duplicates_skipped, 1);
        assert_eq!(rep.json_records_fed, 1);
        assert!(ws.join("data/devoured/conversations").exists());
        assert!(ws.join("data/devoured/code").exists());
        assert!(ws.join("data/devoured/text").exists());
        let stats = modality_stats(&ws.join("data/devoured"));
        assert!(stats["conversations"]["files"].as_u64().unwrap() >= 1);
        assert!(stats["code"]["files"].as_u64().unwrap() >= 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
