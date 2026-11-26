//! Long-term memory for the agent: notes it is told to keep, plus any text files you index, searchable by BM25.
//!
//! Retrieval is the one "modern assistant" ability that does not depend on how good the language model is: the answer comes back as the stored
//! text, verbatim, with its source. It is also what lets a small model "know" things it was never trained on.
//!
//! * a NOTE is a short piece of text the agent (or you) saved on purpose, with tags and a time;
//! * a DOC chunk is a paragraph-sized piece of an indexed text file (re-indexed only when the file's content changes);
//! * [`Memory::search`] ranks both with Okapi BM25 over lower-cased `[a-z0-9]+` tokens. No embeddings, no model, no downloads.
//!
//! Everything lives in one JSONL file (`<dir>/chunks.jsonl`, the same format the Python implementation writes) replaced atomically, so a crash
//! cannot corrupt it. The index is rebuilt in memory after each change; it is meant for thousands of chunks, not millions.

use crate::tools::{safe_path, ToolError};
use crate::util::{now_secs, py_strip};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

pub const MAX_CHUNKS: usize = 50_000;
pub const CHUNK_CHARS: usize = 700;
pub const TEXT_EXT: [&str; 27] = [
    ".txt", ".md", ".rst", ".py", ".json", ".jsonl", ".csv", ".tsv", ".log", ".html", ".htm", ".xml", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".js", ".ts", ".c", ".h", ".cpp", ".java", ".go",
    ".rs", ".sh", ".tex",
];
pub const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
const K1: f64 = 1.5;
const B: f64 = 0.75;

/// Lower-cased `[a-z0-9]+` runs.
pub fn tokens(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in lower.chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn rfind_in(hay: &[char], needle: &[char], end: usize) -> isize {
    // last start s with s + needle.len() <= end (Python's str.rfind(needle, 0, end))
    let end = end.min(hay.len());
    if needle.len() > end {
        return -1;
    }
    let mut s = end - needle.len();
    loop {
        if &hay[s..s + needle.len()] == needle {
            return s as isize;
        }
        if s == 0 {
            return -1;
        }
        s -= 1;
    }
}

fn blank_line() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\n\s*\n").expect("static regex"))
}

/// Cut text into pieces of about `size` characters, at blank lines or line ends where possible.
pub fn chunk_text(text: &str, size: usize) -> Vec<String> {
    let text = text.replace("\r\n", "\n");
    let text = py_strip(&text);
    if text.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for para in blank_line().split(text) {
        let mut para: Vec<char> = py_strip(para).chars().collect();
        if para.is_empty() {
            continue;
        }
        while (para.len() as f64) > size as f64 * 1.5 {
            // a very long paragraph: cut at a line end, else a sentence end, else a space, else hard
            let cut = rfind_in(&para, &['\n'], size).max(rfind_in(&para, &['.', ' '], size)).max(rfind_in(&para, &[' '], size));
            let cut = if cut > (size / 3) as isize { (cut + 1) as usize } else { size };
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            let head: String = para[..cut].iter().collect();
            out.push(py_strip(&head).to_string());
            let rest: String = para[cut..].iter().collect();
            para = py_strip(&rest).chars().collect();
        }
        let ptext: String = para.iter().collect();
        if !cur.is_empty() && cur.chars().count() + para.len() + 2 > size {
            out.push(std::mem::take(&mut cur));
        }
        cur = if cur.is_empty() { ptext } else { format!("{cur}\n\n{ptext}") };
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out.into_iter().filter(|c| !py_strip(c).is_empty()).collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chunk {
    pub id: u64,
    pub kind: String,
    pub text: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub t: f64,
    #[serde(default)]
    pub sha: String,
}

#[derive(Clone, Debug)]
pub struct Hit {
    pub id: u64,
    pub kind: String,
    pub source: String,
    pub score: f64,
    pub text: String,
    pub tags: Vec<String>,
}

struct Index {
    inv: HashMap<String, Vec<(usize, f64)>>,
    lens: Vec<usize>,
    avg: f64,
}

struct Inner {
    path: PathBuf,
    chunks: Vec<Chunk>,
    next: u64,
    ix: Option<Index>,
}

pub struct Memory {
    pub dir: PathBuf,
    inner: Mutex<Inner>,
}

fn io_err(e: impl std::fmt::Display) -> ToolError {
    ToolError::new(format!("memory could not be saved: {e}"))
}

impl Memory {
    pub fn new(dir: &Path) -> Memory {
        let dir = if dir.is_absolute() { dir.to_path_buf() } else { std::env::current_dir().map(|c| c.join(dir)).unwrap_or_else(|_| dir.to_path_buf()) };
        let path = dir.join("chunks.jsonl");
        let mut chunks = Vec::new();
        if let Ok(text) = dreams_core::fsx::read_text(&path) {
            for line in crate::util::py_splitlines(&text) {
                if let Ok(c) = serde_json::from_str::<Chunk>(line) {
                    chunks.push(c); // a damaged line costs that one chunk, never the memory
                }
            }
        }
        let next = 1 + chunks.iter().map(|c| c.id).max().unwrap_or(0);
        Memory { dir, inner: Mutex::new(Inner { path, chunks, next, ix: None }) }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn len(&self) -> usize {
        self.lock().chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Inner {
    fn save(&mut self) -> Result<(), ToolError> {
        let mut s = String::new();
        for c in &self.chunks {
            s.push_str(&serde_json::to_string(c).map_err(io_err)?);
            s.push('\n');
        }
        self.ix = None;
        dreams_core::fsx::write_text(&self.path, &s).map_err(io_err)
    }

    fn add(&mut self, kind: &str, text: &str, source: &str, tags: Vec<String>, sha: &str) -> Result<u64, ToolError> {
        if self.chunks.len() >= MAX_CHUNKS {
            return Err(ToolError::new(format!("memory is full ({MAX_CHUNKS} chunks); forget some notes or index fewer files")));
        }
        let id = self.next;
        self.next += 1;
        self.chunks.push(Chunk { id, kind: kind.to_string(), text: text.to_string(), source: source.to_string(), tags, t: now_secs(), sha: sha.to_string() });
        Ok(id)
    }

    fn index(&mut self) -> &Index {
        if self.ix.is_none() {
            let mut inv: HashMap<String, Vec<(usize, f64)>> = HashMap::new();
            let mut lens = Vec::with_capacity(self.chunks.len());
            for (di, c) in self.chunks.iter().enumerate() {
                let toks = tokens(&format!("{} {}", c.text, c.tags.join(" ")));
                lens.push(toks.len());
                let mut tf: Vec<(String, f64)> = Vec::new(); // first-seen order, like a Python dict
                let mut pos: HashMap<String, usize> = HashMap::new();
                for t in toks {
                    match pos.get(&t) {
                        Some(&p) => tf[p].1 += 1.0,
                        None => {
                            pos.insert(t.clone(), tf.len());
                            tf.push((t, 1.0));
                        }
                    }
                }
                for (t, f) in tf {
                    inv.entry(t).or_default().push((di, f));
                }
            }
            let avg = if lens.is_empty() { 1.0 } else { lens.iter().sum::<usize>() as f64 / lens.len() as f64 };
            self.ix = Some(Index { inv, lens, avg: if avg > 0.0 { avg } else { 1.0 } });
        }
        self.ix.as_ref().expect("index just built")
    }
}

impl Memory {
    // ---- notes ------------------------------------------------------------------------------------------------------
    pub fn add_note(&self, text: &str, tags: &[String]) -> Result<u64, ToolError> {
        let text = py_strip(text);
        if text.is_empty() {
            return Err(ToolError::new("a note cannot be empty"));
        }
        let mut g = self.lock();
        let id = g.add("note", &crate::util::take_chars(text, 4000), "note", tags.iter().take(8).cloned().collect(), "")?;
        g.save()?;
        Ok(id)
    }

    pub fn forget(&self, id: u64) -> Result<bool, ToolError> {
        let mut g = self.lock();
        let n = g.chunks.len();
        g.chunks.retain(|c| !(c.id == id && c.kind == "note"));
        if g.chunks.len() == n {
            return Ok(false);
        }
        g.save()?;
        Ok(true)
    }

    // ---- documents --------------------------------------------------------------------------------------------------
    /// Index one text file under the name `source`. Returns the number of chunks added (0 = unchanged or not text).
    pub fn index_file(&self, abspath: &Path, source: &str) -> usize {
        let name = abspath.to_string_lossy().to_lowercase();
        if !TEXT_EXT.iter().any(|e| name.ends_with(e)) {
            return 0;
        }
        match std::fs::metadata(abspath) {
            Ok(m) if m.len() <= MAX_FILE_BYTES => {}
            _ => return 0,
        }
        let Ok(raw) = std::fs::read(abspath) else { return 0 };
        if raw.iter().take(4096).any(|&b| b == 0) {
            return 0;
        }
        let sha: String = Sha256::digest(&raw).iter().take(8).map(|b| format!("{b:02x}")).collect();
        let mut g = self.lock();
        let have: Vec<&Chunk> = g.chunks.iter().filter(|c| c.kind == "doc" && c.source == source).collect();
        if !have.is_empty() && have.iter().all(|c| c.sha == sha) {
            return 0;
        }
        g.chunks.retain(|c| !(c.kind == "doc" && c.source == source));
        let mut added = 0;
        for piece in chunk_text(&String::from_utf8_lossy(&raw), CHUNK_CHARS) {
            if g.add("doc", &piece, source, Vec::new(), &sha).is_err() {
                break;
            }
            added += 1;
        }
        let _ = g.save();
        added
    }

    /// Index every text file under `root/rel` (sources are stored relative to `root`).
    pub fn index_tree(&self, root: &Path, rel: &str, max_files: usize) -> Result<(usize, usize, usize), ToolError> {
        let top = safe_path(root, rel, true)?;
        let root_real = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        let mut paths = if top.is_file() { vec![top.clone()] } else { walk_files(&top, &root_real) };
        paths.sort();
        let (mut files, mut chunks) = (0, 0);
        for p in paths.into_iter().take(max_files) {
            let source = p.strip_prefix(&root_real).unwrap_or(&p).to_string_lossy().replace('\\', "/");
            let n = self.index_file(&p, &source);
            if n > 0 {
                files += 1;
                chunks += n;
            }
        }
        Ok((files, chunks, self.len()))
    }

    // ---- search -----------------------------------------------------------------------------------------------------
    pub fn search(&self, query: &str, k: usize, kind: Option<&str>) -> Vec<Hit> {
        let mut g = self.lock();
        let n = g.chunks.len();
        let mut q: Vec<String> = Vec::new();
        for t in tokens(query) {
            if !q.contains(&t) {
                q.push(t);
            }
        }
        if q.is_empty() || n == 0 {
            return Vec::new();
        }
        let mut order: Vec<usize> = Vec::new(); // documents in the order they were first scored (Python dict order)
        let mut score: HashMap<usize, f64> = HashMap::new();
        {
            let ix = g.index();
            for t in &q {
                let Some(post) = ix.inv.get(t) else { continue };
                let idf = (1.0 + (n as f64 - post.len() as f64 + 0.5) / (post.len() as f64 + 0.5)).ln();
                for &(di, f) in post {
                    let dl = ix.lens[di] as f64;
                    let s = idf * f * (K1 + 1.0) / (f + K1 * (1.0 - B + B * dl / ix.avg));
                    match score.get_mut(&di) {
                        Some(x) => *x += s,
                        None => {
                            score.insert(di, s);
                            order.push(di);
                        }
                    }
                }
            }
        }
        let mut hits: Vec<(usize, f64)> = order.into_iter().map(|di| (di, score[&di])).collect();
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(g.chunks[b.0].t.partial_cmp(&g.chunks[a.0].t).unwrap_or(std::cmp::Ordering::Equal)));
        let mut out = Vec::new();
        for (di, sc) in hits {
            let c = &g.chunks[di];
            if kind.map_or(false, |k| c.kind != k) {
                continue;
            }
            let rounded = format!("{:.3}", sc).parse::<f64>().unwrap_or(sc);
            out.push(Hit { id: c.id, kind: c.kind.clone(), source: c.source.clone(), score: rounded, text: c.text.clone(), tags: c.tags.clone() });
            if out.len() >= k.max(1) {
                break;
            }
        }
        out
    }
}

/// All files under `dir` (not following symlinked folders), skipping any whose real path escapes `root_real`.
pub fn walk_files(dir: &Path, root_real: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_symlink() {
                match std::fs::canonicalize(&p) {
                    Ok(real) if real.is_file() && real.starts_with(root_real) => out.push(p),
                    _ => {}
                }
            } else {
                out.push(p);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dreams_mem_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn tokens_are_ascii_words() {
        assert_eq!(tokens("Hello, World_42! naïve café"), vec!["hello", "world", "42", "na", "ve", "caf"]);
    }

    #[test]
    fn chunking_respects_size_and_loses_nothing_important() {
        let text = (0..6).map(|i| format!("Paragraph {i}: {}", "alpha beta gamma delta ".repeat(12))).collect::<Vec<_>>().join("\n\n") + "\n\n" + &"z".repeat(1200) + "\n" + &"word ".repeat(400);
        let chunks = chunk_text(&text, 700);
        assert!(chunks.len() >= 4);
        assert!(chunks.iter().all(|c| c.chars().count() <= 1100), "no chunk should run far past the size");
        assert!(chunks.concat().contains("Paragraph 5"));
    }

    #[test]
    fn notes_search_forget_and_persistence() {
        let d = tmpdir("notes");
        let m = Memory::new(&d);
        let a = m.add_note("Miso is my cat; Miso likes fish and sleeping.", &["pets".to_string()]).unwrap();
        m.add_note("The capital of France is Paris, a large city on the Seine.", &[]).unwrap();
        m.add_note("wifi password is hunter2", &[]).unwrap();
        let hits = m.search("cat fish", 3, None);
        assert_eq!(hits[0].id, a);
        assert!(m.search("zzzz nothing", 3, None).is_empty());
        let again = Memory::new(&d); // reloads from chunks.jsonl
        assert_eq!(again.len(), 3);
        assert!(again.forget(a).unwrap());
        assert!(!again.forget(a).unwrap());
        assert!(again.search("cat fish", 3, None).is_empty());
        assert!(m.add_note("   ", &[]).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn indexing_is_incremental_and_stays_inside_the_root() {
        let d = tmpdir("index");
        let root = d.join("files");
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::write(root.join("docs/a.md"), "Quarterly budget review with Ana on Tuesday.").unwrap();
        std::fs::write(root.join("bin.dat"), [0u8, 1, 2]).unwrap();
        let m = Memory::new(&d.join("mem"));
        let (files, chunks, total) = m.index_tree(&root, ".", 100).unwrap();
        assert_eq!((files, chunks, total), (1, 1, 1));
        assert_eq!(m.index_tree(&root, ".", 100).unwrap().1, 0, "unchanged files are not re-indexed");
        let hit = &m.search("budget Ana", 3, None)[0];
        assert_eq!(hit.source, "docs/a.md");
        assert!(m.index_tree(&root, "../x", 100).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
