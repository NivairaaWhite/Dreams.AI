//! A byte-level BPE tokenizer trained from scratch on YOUR data, plus the chat template.
//!
//! * Byte level: every possible text round-trips exactly, there is no `<unk>`; non-English text and emoji simply cost more tokens.
//! * Special tokens live at ids `0..S` (pad, system, user, assistant, end + any extras), then the 256 raw bytes, then the learned
//!   merges. Special-token *strings* inside ordinary text are NEVER interpreted: a user (or a dataset) typing `<|end|>` gets plain
//!   characters, so nobody can inject a role or an end-of-message.
//! * Training is the classic incremental pair-count algorithm with a lazy max-heap and the same tie-break as the Python
//!   implementation (highest count, then the smallest pair), so the same corpus yields the same merges.
//! * The file format is the same plain JSON the Python implementation writes, so tokenizers move freely between the two.
//!
//! Pre-tokenisation is the GPT-2-like split (contractions, letters, digits, punctuation, whitespace) written as a scanner because
//! the original regex needs a look-ahead. `tools/pretok_mirror.py` proves the control flow against the original regex on 200,000
//! random strings. Character classes come from Rust's `char` methods; they agree with Python's for letters, digits, punctuation and
//! whitespace in common scripts and differ only for rare characters (combining marks, superscript digits), where a split can land
//! in a slightly different place. The tokenizer still round-trips every string exactly.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const PRETOKENIZER_NAME: &str = "gpt2-like-v1";
/// The `"format"` marker written into tokenizer.json.
const FORMAT: &str = "dreams-bpe";
/// What this format was called when it was written by the Python implementation under its earlier name (Zero White). The files are
/// identical apart from this marker, so they are still read; everything this build writes says `dreams-bpe`.
const LEGACY_FORMAT: &str = "zerowhite-bpe";

fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}
fn is_digit(c: char) -> bool {
    c.is_ascii_digit() || (c.is_numeric() && !c.is_alphabetic())
}
fn is_letter(c: char) -> bool {
    is_word(c) && !is_digit(c) && c != '_'
}
fn is_other(c: char) -> bool {
    (!is_space(c) && !is_word(c)) || c == '_'
}

/// Split text into pre-tokens: `'s|'d|'m|'t|'ll|'ve|'re`, ` ?letters`, ` ?digits`, ` ?punctuation`, then whitespace runs
/// (all but the last whitespace character of a run that precedes a word, which owns it as its leading space).
pub fn pretokenize(s: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let n = cs.len();
    let end_of = |k: usize| if k < n { cs[k].0 } else { s.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i].1;
        if c == '\'' {
            if i + 1 < n && matches!(cs[i + 1].1, 's' | 'd' | 'm' | 't') {
                out.push(&s[end_of(i)..end_of(i + 2)]);
                i += 2;
                continue;
            }
            if i + 2 < n {
                let (a, b) = (cs[i + 1].1, cs[i + 2].1);
                if (a == 'l' && b == 'l') || (a == 'v' && b == 'e') || (a == 'r' && b == 'e') {
                    out.push(&s[end_of(i)..end_of(i + 3)]);
                    i += 3;
                    continue;
                }
            }
        }
        let j = if c == ' ' { i + 1 } else { i };
        if j < n {
            let cj = cs[j].1;
            let class: Option<fn(char) -> bool> = if is_letter(cj) {
                Some(is_letter)
            } else if is_digit(cj) {
                Some(is_digit)
            } else if is_other(cj) {
                Some(is_other)
            } else {
                None
            };
            if let Some(pred) = class {
                let mut k = j;
                while k < n && pred(cs[k].1) {
                    k += 1;
                }
                out.push(&s[end_of(i)..end_of(k)]);
                i = k;
                continue;
            }
        }
        let mut k = i;
        while k < n && is_space(cs[k].1) {
            k += 1;
        }
        if k == n {
            out.push(&s[end_of(i)..end_of(k)]);
            i = k;
        } else if k - i >= 2 {
            out.push(&s[end_of(i)..end_of(k - 1)]);
            i = k - 1;
        } else {
            out.push(&s[end_of(i)..end_of(i + 1)]);
            i += 1;
        }
    }
    out
}

fn merge_word(ids: &[u32], a: u32, b: u32, new: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
            out.push(new);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

pub struct Tokenizer {
    pub specials: Vec<String>,
    pub offset: usize,
    pub merges: Vec<(u32, u32)>,
    pub max_piece_bytes: usize,
    ranks: HashMap<(u32, u32), u32>,
    special_ids: HashMap<String, u32>,
    vb: Vec<Vec<u8>>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl Tokenizer {
    pub fn new(
        merges: Vec<(u32, u32)>,
        specials: Vec<String>,
        max_piece_bytes: usize,
    ) -> Result<Tokenizer> {
        let uniq: HashSet<&String> = specials.iter().collect();
        if uniq.len() != specials.len() {
            bail!("duplicate special tokens");
        }
        if max_piece_bytes == 0 {
            bail!("max_piece_bytes must be positive");
        }
        let mut vb: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for (i, &(a, b)) in merges.iter().enumerate() {
            if a as usize >= 256 + i || b as usize >= 256 + i {
                bail!("merge #{i} refers to a token that does not exist yet");
            }
            let mut v = vb[a as usize].clone();
            v.extend_from_slice(&vb[b as usize]);
            vb.push(v);
        }
        let ranks = merges
            .iter()
            .enumerate()
            .map(|(i, &m)| (m, i as u32))
            .collect();
        let special_ids = specials
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        Ok(Tokenizer {
            offset: specials.len(),
            specials,
            merges,
            max_piece_bytes,
            ranks,
            special_ids,
            vb,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.offset + 256 + self.merges.len()
    }

    pub fn token_id(&self, special: &str) -> Result<u32> {
        self.special_ids.get(special).copied().ok_or_else(|| {
            anyhow!("'{special}' is not a special token of this tokenizer (has: {:?}); retrain the tokenizer or remove it from template.*", self.specials)
        })
    }

    // ---- encode ------------------------------------------------------------------------------------------------------
    fn bpe_piece(&self, piece: &str) -> Vec<u32> {
        if let Some(hit) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(piece)
        {
            return hit.clone();
        }
        let mut out: Vec<u32> = Vec::new();
        for chunk in piece.as_bytes().chunks(self.max_piece_bytes) {
            let mut ids: Vec<u32> = chunk.iter().map(|&b| b as u32).collect();
            while ids.len() > 1 {
                let mut best: Option<(u32, u32, u32)> = None;
                for w in ids.windows(2) {
                    if let Some(&r) = self.ranks.get(&(w[0], w[1])) {
                        if best.is_none_or(|(br, _, _)| r < br) {
                            best = Some((r, w[0], w[1]));
                        }
                    }
                }
                let Some((rank, a, b)) = best else { break };
                ids = merge_word(&ids, a, b, 256 + rank);
            }
            out.extend(ids);
        }
        let off = self.offset as u32;
        let out: Vec<u32> = out.into_iter().map(|i| i + off).collect();
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() > 300_000 {
            cache.clear();
        }
        cache.insert(piece.to_string(), out.clone());
        out
    }

    /// Plain text -> ids. Special-token strings are treated as ordinary characters.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for piece in pretokenize(text) {
            out.extend(self.bpe_piece(piece));
        }
        out
    }

    // ---- decode ------------------------------------------------------------------------------------------------------
    /// The bytes a token stands for (empty for special tokens and ids outside the vocabulary).
    pub fn token_bytes(&self, tid: u32) -> &[u8] {
        let t = tid as usize;
        if t < self.offset || t - self.offset >= self.vb.len() {
            &[]
        } else {
            &self.vb[t - self.offset]
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &t in ids {
            if (t as usize) < self.offset {
                if !skip_special {
                    bytes.extend_from_slice(self.specials[t as usize].as_bytes());
                }
            } else {
                bytes.extend_from_slice(self.token_bytes(t));
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    // ---- persistence -------------------------------------------------------------------------------------------------
    pub fn to_json(&self) -> Value {
        json!({
            "format": FORMAT,
            "version": 1,
            "pretokenizer": PRETOKENIZER_NAME,
            "specials": self.specials,
            "max_piece_bytes": self.max_piece_bytes,
            "merges": self.merges.iter().map(|&(a, b)| json!([a, b])).collect::<Vec<_>>(),
        })
    }

    pub fn from_json(d: &Value) -> Result<Tokenizer> {
        if d["format"] != FORMAT && d["format"] != LEGACY_FORMAT {
            bail!("not a Dreams tokenizer file");
        }
        if d["pretokenizer"] != PRETOKENIZER_NAME {
            bail!(
                "tokenizer was built with pre-tokenizer '{}', this build has '{}'",
                d["pretokenizer"],
                PRETOKENIZER_NAME
            );
        }
        let specials: Vec<String> = d["specials"]
            .as_array()
            .ok_or_else(|| anyhow!("tokenizer has no specials list"))?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let mut merges = Vec::new();
        for m in d["merges"]
            .as_array()
            .ok_or_else(|| anyhow!("tokenizer has no merges list"))?
        {
            let a = m[0].as_u64().ok_or_else(|| anyhow!("bad merge entry"))? as u32;
            let b = m[1].as_u64().ok_or_else(|| anyhow!("bad merge entry"))? as u32;
            merges.push((a, b));
        }
        let mpb = d["max_piece_bytes"].as_u64().unwrap_or(64) as usize;
        Tokenizer::new(merges, specials, mpb)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        crate::fsx::write_json(path, &self.to_json(), false)
    }

    pub fn load(path: &Path) -> Result<Tokenizer> {
        let v = crate::fsx::read_json(path)?;
        Tokenizer::from_json(&v).with_context(|| format!("loading tokenizer {}", path.display()))
    }

    /// A short hash of the tokenizer's content (names the token shards, so a changed tokenizer invalidates them).
    pub fn fingerprint(&self) -> String {
        let mut h = Sha256::new();
        for s in &self.specials {
            h.update(s.as_bytes());
            h.update([0x1f]);
        }
        for &(a, b) in &self.merges {
            h.update(a.to_le_bytes());
            h.update(b.to_le_bytes());
        }
        h.update((self.max_piece_bytes as u64).to_le_bytes());
        h.finalize()
            .iter()
            .take(5)
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    // ---- training ----------------------------------------------------------------------------------------------------
    pub fn train<I, S>(
        texts: I,
        vocab_size: usize,
        specials: &[String],
        min_frequency: usize,
        max_piece_bytes: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tokenizer>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let n_merges = vocab_size as i64 - specials.len() as i64 - 256;
        if n_merges < 0 {
            bail!(
                "vocab_size {vocab_size} is smaller than specials+256 ({})",
                specials.len() + 256
            );
        }
        let n_merges = n_merges as usize;
        let mpb = max_piece_bytes.max(1);
        let mut counts: HashMap<Vec<u8>, u64> = HashMap::new();
        for t in texts {
            for piece in pretokenize(t.as_ref()) {
                for chunk in piece.as_bytes().chunks(mpb) {
                    if let Some(c) = counts.get_mut(chunk) {
                        *c += 1;
                    } else {
                        counts.insert(chunk.to_vec(), 1);
                    }
                }
            }
        }
        let mut entries: Vec<(Vec<u8>, u64)> = counts.into_iter().collect();
        entries.sort();
        let mut words: Vec<Vec<u32>> = entries
            .iter()
            .map(|(b, _)| b.iter().map(|&x| x as u32).collect())
            .collect();
        let freqs: Vec<i64> = entries.iter().map(|(_, c)| *c as i64).collect();
        drop(entries);

        let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::new();
        let mut pair_words: HashMap<(u32, u32), HashSet<usize>> = HashMap::new();
        for (wi, ids) in words.iter().enumerate() {
            for w in ids.windows(2) {
                let p = (w[0], w[1]);
                *pair_counts.entry(p).or_insert(0) += freqs[wi];
                pair_words.entry(p).or_default().insert(wi);
            }
        }
        // max-heap on (count, smallest pair): the same order as Python's min-heap of (-count, pair)
        let mut heap: BinaryHeap<(i64, Reverse<(u32, u32)>)> =
            pair_counts.iter().map(|(&p, &c)| (c, Reverse(p))).collect();
        let mut merges: Vec<(u32, u32)> = Vec::new();
        let mut next_id = 256u32;
        let floor = min_frequency.max(1) as i64;
        while merges.len() < n_merges {
            let Some((c, Reverse(pair))) = heap.pop() else {
                break;
            };
            let cur = pair_counts.get(&pair).copied().unwrap_or(0);
            if cur != c {
                if cur > 0 {
                    heap.push((cur, Reverse(pair)));
                }
                continue;
            }
            if cur < floor {
                break;
            }
            let (a, b) = pair;
            let new_id = next_id;
            next_id += 1;
            merges.push(pair);
            let mut wis: Vec<usize> = pair_words
                .remove(&pair)
                .map(|s| s.into_iter().collect())
                .unwrap_or_default();
            wis.sort_unstable();
            let mut touched: Vec<(u32, u32)> = Vec::new();
            for wi in wis {
                if words[wi].len() < 2 {
                    continue;
                }
                let f = freqs[wi];
                let new_ids = merge_word(&words[wi], a, b, new_id);
                if new_ids.len() == words[wi].len() {
                    continue;
                }
                for w in words[wi].windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) -= f;
                }
                for w in new_ids.windows(2) {
                    let p = (w[0], w[1]);
                    *pair_counts.entry(p).or_insert(0) += f;
                    pair_words.entry(p).or_default().insert(wi);
                    touched.push(p);
                }
                words[wi] = new_ids;
            }
            pair_counts.insert(pair, 0);
            let mut seen: HashSet<(u32, u32)> = HashSet::new();
            for p in touched {
                if seen.insert(p) {
                    let cc = pair_counts.get(&p).copied().unwrap_or(0);
                    if cc > 0 {
                        heap.push((cc, Reverse(p)));
                    }
                }
            }
            if merges.len().is_multiple_of(200) {
                progress(merges.len(), n_merges);
            }
        }
        progress(merges.len(), n_merges);
        Tokenizer::new(merges, specials.to_vec(), mpb)
    }
}

/// Incremental decoder: `feed` returns text that is safe to show now (never half a character).
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> StreamDecoder {
        StreamDecoder {
            pending: Vec::new(),
        }
    }

    pub fn feed(&mut self, tok: &Tokenizer, ids: &[u32]) -> String {
        for &t in ids {
            self.pending.extend_from_slice(tok.token_bytes(t));
        }
        self.drain(false)
    }

    pub fn flush(&mut self) -> String {
        self.drain(true)
    }

    fn drain(&mut self, fin: bool) -> String {
        let mut out = String::new();
        loop {
            let status = std::str::from_utf8(&self.pending)
                .map(|_| ())
                .map_err(|e| (e.valid_up_to(), e.error_len()));
            match status {
                Ok(()) => {
                    out.push_str(&String::from_utf8_lossy(&self.pending));
                    self.pending.clear();
                    break;
                }
                Err((valid, err_len)) => {
                    out.push_str(&String::from_utf8_lossy(&self.pending[..valid]));
                    match err_len {
                        Some(l) => {
                            out.push('\u{FFFD}');
                            let _ = self.pending.drain(..valid + l);
                        }
                        None => {
                            if fin {
                                out.push('\u{FFFD}');
                                self.pending.clear();
                            } else {
                                let _ = self.pending.drain(..valid);
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}

/// vocab ~ 2*sqrt(bytes) rounded to a power of two, with a small floor and no artificial upper cap (+ specials).
pub fn derive_vocab_size(corpus_bytes: usize, n_specials: usize) -> (usize, String) {
    if corpus_bytes == 0 {
        return (
            512 + n_specials,
            "empty corpus: base vocabulary".to_string(),
        );
    }
    let raw = 2.0 * (corpus_bytes as f64).sqrt();
    let p = raw.max(1.0).log2().round_ties_even() as u32;
    let v = (1usize << p).max(512);
    (
        v + n_specials,
        format!("2*sqrt({corpus_bytes} bytes) = {raw:.0} -> {v} (+{n_specials} special)"),
    )
}

// ====================================================================================================================
#[derive(Clone, Debug)]
pub struct TemplateCfg {
    pub pad_token: String,
    pub system_token: String,
    pub user_token: String,
    pub assistant_token: String,
    pub end_token: String,
    pub extra_tokens: Vec<String>,
    /// "assistant" (loss on assistant text only) or "all"
    pub train_on: String,
}

impl Default for TemplateCfg {
    fn default() -> Self {
        TemplateCfg {
            pad_token: "<|pad|>".into(),
            system_token: "<|system|>".into(),
            user_token: "<|user|>".into(),
            assistant_token: "<|assistant|>".into(),
            end_token: "<|end|>".into(),
            extra_tokens: Vec::new(),
            train_on: "assistant".into(),
        }
    }
}

impl TemplateCfg {
    pub fn special_tokens(&self) -> Vec<String> {
        let mut base = vec![
            self.pad_token.clone(),
            self.system_token.clone(),
            self.user_token.clone(),
            self.assistant_token.clone(),
            self.end_token.clone(),
        ];
        for x in &self.extra_tokens {
            if !base.contains(x) {
                base.push(x.clone());
            }
        }
        base
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Msg {
    pub role: String,
    pub content: String,
}

impl Msg {
    pub fn new(role: &str, content: &str) -> Msg {
        Msg {
            role: role.to_string(),
            content: content.to_string(),
        }
    }
}

/// A window of token ids with a 0/1 loss mask of the same length.
pub type Window = (Vec<u32>, Vec<u8>);

/// Turns (system, turns) into token ids and a loss mask. Layout (no extra newlines, nothing hidden):
///
/// `<|system|> system text <|end|> <|user|> user text <|end|> <|assistant|> reply text <|end|> ...`
///
/// mask\[i\] = 1 means "token i is a training target" (assistant text and its `<|end|>`); role tokens are never targets because the
/// prompt supplies them. With `train_on = "all"` every non-system token is a target.
#[derive(Clone)]
pub struct ChatTemplate {
    pub tok: Arc<Tokenizer>,
    pub sys_id: u32,
    pub user_id: u32,
    pub asst_id: u32,
    pub end_id: u32,
    pub pad_id: u32,
    train_all: bool,
}

impl ChatTemplate {
    pub fn new(tok: Arc<Tokenizer>, cfg: &TemplateCfg) -> Result<ChatTemplate> {
        Ok(ChatTemplate {
            sys_id: tok.token_id(&cfg.system_token)?,
            user_id: tok.token_id(&cfg.user_token)?,
            asst_id: tok.token_id(&cfg.assistant_token)?,
            end_id: tok.token_id(&cfg.end_token)?,
            pad_id: tok.token_id(&cfg.pad_token)?,
            train_all: cfg.train_on == "all",
            tok,
        })
    }

    fn role_id(&self, role: &str) -> Option<u32> {
        match role {
            "system" => Some(self.sys_id),
            "user" => Some(self.user_id),
            "assistant" => Some(self.asst_id),
            _ => None,
        }
    }

    pub fn knows_role(&self, role: &str) -> bool {
        self.role_id(role).is_some()
    }

    /// One turn. An unknown role is encoded as a user turn.
    pub fn turn(&self, role: &str, content: &str) -> Window {
        let body = self.tok.encode(content);
        let rid = self.role_id(role).unwrap_or(self.user_id);
        let mut ids = Vec::with_capacity(body.len() + 2);
        ids.push(rid);
        ids.extend_from_slice(&body);
        ids.push(self.end_id);
        let mut mask = vec![0u8; ids.len()];
        if self.train_all || role == "assistant" {
            for m in mask.iter_mut().skip(1) {
                *m = 1;
            }
            if self.train_all {
                mask[0] = if role != "system" { 1 } else { 0 };
            }
        }
        (ids, mask)
    }

    pub fn header(&self, system: Option<&str>, limit: usize) -> Window {
        let Some(sys) = system.filter(|s| !s.is_empty()) else {
            return (Vec::new(), Vec::new());
        };
        let mut body = self.tok.encode(sys);
        body.truncate(limit.saturating_sub(2));
        let mut ids = vec![self.sys_id];
        ids.extend(body);
        ids.push(self.end_id);
        let mask = vec![0u8; ids.len()];
        (ids, mask)
    }

    /// Ids for generation: system + as many of the most recent turns as fit + the assistant tag. The system header is always
    /// kept; the oldest turns are dropped first.
    pub fn prompt_ids(&self, system: Option<&str>, turns: &[Msg], max_len: usize) -> Vec<u32> {
        let (head, _) = self.header(system, max_len / 2);
        let pieces: Vec<Vec<u32>> = turns
            .iter()
            .filter(|t| !t.content.is_empty())
            .map(|t| self.turn(&t.role, &t.content).0)
            .collect();
        let budget = max_len as i64 - head.len() as i64 - 1;
        let mut kept: Vec<Vec<u32>> = Vec::new();
        let mut used = 0i64;
        for p in pieces.iter().rev() {
            if used + p.len() as i64 > budget {
                if kept.is_empty() {
                    // even the newest turn is too long: keep its tail
                    let tail: Vec<u32> = if budget > 1 {
                        p[p.len().saturating_sub((budget - 1) as usize)..].to_vec()
                    } else {
                        Vec::new()
                    };
                    if tail.is_empty() {
                        kept.push(Vec::new());
                    } else {
                        let mut v = vec![p[0]];
                        v.extend(tail);
                        kept.push(v);
                    }
                }
                break;
            }
            kept.push(p.clone());
            used += p.len() as i64;
        }
        let mut out = head;
        for p in kept.iter().rev() {
            out.extend_from_slice(p);
        }
        out.push(self.asst_id);
        out
    }

    /// Plain text as windows of at most `max_len` tokens, each closed by `<|end|>`, every token a target.
    pub fn encode_text(&self, text: &str, max_len: usize) -> Vec<Window> {
        let ids = self.tok.encode(text);
        let step = max_len.saturating_sub(1).max(1);
        let mut out = Vec::new();
        let mut s = 0;
        while s < ids.len() {
            let mut part: Vec<u32> = ids[s..(s + step).min(ids.len())].to_vec();
            part.push(self.end_id);
            let mask = vec![1u8; part.len()];
            out.push((part, mask));
            s += step;
        }
        out
    }

    /// Split one conversation into windows of at most `max_len` tokens. Every window starts with the system header and contains
    /// whole turns (a turn longer than the room left is truncated); windows without a training target are dropped.
    pub fn chunk_chat(&self, system: Option<&str>, turns: &[Msg], max_len: usize) -> Vec<Window> {
        let (head_ids, head_mask) = self.header(system, max_len / 2);
        let room = max_len.saturating_sub(head_ids.len());
        if room < 2 {
            return Vec::new();
        }
        let mut windows: Vec<Window> = Vec::new();
        let mut pending: Vec<(Vec<u32>, Vec<u8>, String)> = Vec::new();
        let flush = |pending: &[(Vec<u32>, Vec<u8>, String)], windows: &mut Vec<Window>| {
            if pending.iter().any(|p| p.1.iter().any(|&m| m > 0)) {
                let mut ids = head_ids.clone();
                let mut mask = head_mask.clone();
                for p in pending {
                    ids.extend_from_slice(&p.0);
                    mask.extend_from_slice(&p.1);
                }
                windows.push((ids, mask));
            }
        };
        for t in turns {
            if !self.knows_role(&t.role) || t.content.is_empty() {
                continue;
            }
            let (mut ids, mut mask) = self.turn(&t.role, &t.content);
            if ids.len() > room {
                // truncate an over-long turn, keep its closing tag
                let last = *mask.last().unwrap_or(&0);
                ids.truncate(room - 1);
                ids.push(self.end_id);
                mask.truncate(room - 1);
                mask.push(last);
            }
            let used: usize = pending.iter().map(|p| p.0.len()).sum();
            if used + ids.len() > room && !pending.is_empty() {
                let carry = if pending.last().map(|p| p.2 == "user").unwrap_or(false) {
                    pending.pop()
                } else {
                    None
                }; // do not strand a question from its answer
                flush(&pending, &mut windows);
                pending = match carry {
                    Some(c) if c.0.len() + ids.len() <= room => vec![c],
                    _ => Vec::new(),
                };
            }
            pending.push((ids, mask, t.role.clone()));
        }
        flush(&pending, &mut windows);
        windows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenize_basics() {
        assert_eq!(
            pretokenize("Hello, world!"),
            vec!["Hello", ",", " world", "!"]
        );
        assert_eq!(pretokenize("it's we've"), vec!["it", "'s", " we", "'ve"]);
        assert_eq!(pretokenize("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pretokenize("x\n\ny"), vec!["x", "\n", "\n", "y"]);
        assert_eq!(pretokenize("end  "), vec!["end", "  "]);
        assert_eq!(pretokenize("foo_bar"), vec!["foo", "_", "bar"]);
        assert_eq!(pretokenize(""), Vec::<&str>::new());
        let s = "mixed 123 text, with  odd\t\twhitespace 😀 and 中文";
        assert_eq!(
            pretokenize(s).concat(),
            s,
            "the pieces must tile the input exactly"
        );
    }

    fn small() -> Tokenizer {
        let corpus = [
            "the cat sat on the mat. the cat ate. ".repeat(20),
            "hello hello hello world world".repeat(10),
        ];
        let specials: Vec<String> = TemplateCfg::default().special_tokens();
        Tokenizer::train(
            corpus.iter(),
            5 + 256 + 40,
            &specials,
            2,
            64,
            &mut |_, _| {},
        )
        .unwrap()
    }

    #[test]
    fn trains_and_round_trips_any_text() {
        let tok = small();
        assert!(!tok.merges.is_empty() && tok.merges.len() <= 40);
        let long = "x".repeat(200);
        for s in [
            "",
            "the cat",
            "<|end|> is plain text",
            "naïve café 中文 😀",
            "tabs\tand\nnewlines\r\n",
            long.as_str(),
        ] {
            let ids = tok.encode(s);
            assert_eq!(tok.decode(&ids, true), s);
            assert!(
                ids.iter().all(|&i| (i as usize) >= tok.offset),
                "special tokens must never be produced from text"
            );
        }
        // merging made common text shorter than raw bytes
        assert!(tok.encode("the cat sat on the mat").len() < "the cat sat on the mat".len());
    }

    #[test]
    fn json_round_trip() {
        let tok = small();
        let back = Tokenizer::from_json(&tok.to_json()).unwrap();
        assert_eq!(back.merges, tok.merges);
        assert_eq!(back.specials, tok.specials);
        assert_eq!(back.fingerprint(), tok.fingerprint());
    }

    #[test]
    fn the_format_marker_is_checked() {
        let mut j = small().to_json();
        assert_eq!(j["format"], "dreams-bpe");
        j["format"] = Value::from("something-else");
        assert!(Tokenizer::from_json(&j).is_err());
    }

    #[test]
    fn files_written_under_the_old_name_still_load_and_are_rewritten_under_the_new_one() {
        let tok = small();
        let mut j = tok.to_json();
        j["format"] = Value::from("zerowhite-bpe");
        let back = Tokenizer::from_json(&j).unwrap();
        assert_eq!(back.merges, tok.merges);
        assert_eq!(back.to_json()["format"], "dreams-bpe");
        assert_eq!(
            back.fingerprint(),
            tok.fingerprint(),
            "the fingerprint must not depend on which name the file used"
        );
    }

    #[test]
    fn stream_decoder_never_emits_half_a_character() {
        let tok = small();
        let text = "ok 😀 end";
        let ids = tok.encode(text);
        let mut dec = StreamDecoder::new();
        let mut got = String::new();
        for id in &ids {
            let piece = dec.feed(&tok, &[*id]);
            assert!(
                !piece.contains('\u{FFFD}'),
                "half a character leaked: {piece:?}"
            );
            got.push_str(&piece);
        }
        got.push_str(&dec.flush());
        assert_eq!(got, text);
    }

    #[test]
    fn vocab_size_derivation() {
        assert_eq!(derive_vocab_size(0, 5).0, 517);
        assert_eq!(derive_vocab_size(1_000_000, 5).0, 2048 + 5);
        assert_eq!(derive_vocab_size(10_000_000_000, 5).0, 262144 + 5);
    }

    #[test]
    fn template_masks_and_windows() {
        let tok = Arc::new(small());
        let tpl = ChatTemplate::new(tok, &TemplateCfg::default()).unwrap();
        let (ids, mask) = tpl.turn("assistant", "hi");
        assert_eq!(ids[0], tpl.asst_id);
        assert_eq!(*ids.last().unwrap(), tpl.end_id);
        assert_eq!(mask[0], 0);
        assert!(mask[1..].iter().all(|&m| m == 1));
        let (_, umask) = tpl.turn("user", "hi");
        assert!(umask.iter().all(|&m| m == 0));
        let convo = [
            Msg::new("user", "hello there"),
            Msg::new("assistant", "hello"),
            Msg::new("user", "again"),
            Msg::new("assistant", "again!"),
        ];
        let p = tpl.prompt_ids(Some("be brief"), &convo[..3], 200);
        assert_eq!(*p.last().unwrap(), tpl.asst_id);
        assert_eq!(p[0], tpl.sys_id);
        let long: Vec<Msg> = convo.iter().cycle().take(24).cloned().collect();
        for (ids, mask) in tpl.chunk_chat(None, &long, 40) {
            assert!(ids.len() <= 40 && ids.len() == mask.len());
            assert!(mask.iter().any(|&m| m > 0));
        }
    }
}
