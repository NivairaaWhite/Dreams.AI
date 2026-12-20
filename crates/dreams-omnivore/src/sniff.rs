//! Byte-level file sniffing, encoding repair (UTF-8, UTF-16, cp1252), SHA-256 hashing, and JSON/JSONL salvage.

use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileKind {
    ArchiveZip,
    ArchiveTar,
    ArchiveGzip,
    OfficeDoc,
    Parquet,
    Json,
    Jsonl,
    Delimited,
    Text,
    Binary,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

pub fn shannon_entropy(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let n = bytes.len() as f64;
    let mut h = 0.0;
    for c in counts {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    h
}

pub fn is_binary_magic(bytes: &[u8], lower_name: &str) -> bool {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(b"\xff\xd8\xff")
        || bytes.starts_with(b"GIF87a")
        || bytes.starts_with(b"GIF89a")
        || bytes.starts_with(b"BM")
        || bytes.starts_with(b"%PDF-")
        || bytes.starts_with(b"\x7fELF")
        || bytes.starts_with(b"\x00asm")
        || bytes.starts_with(b"OggS")
        || bytes.starts_with(b"fLaC")
        || bytes.starts_with(b"ID3")
        || bytes.starts_with(b"glTF")
        || bytes.starts_with(b"SQLite format 3\0")
        || (bytes.len() >= 12
            && &bytes[0..4] == b"RIFF"
            && (matches!(&bytes[8..12], b"WAVE" | b"WEBP" | b"AVI ")))
    {
        return true;
    }
    let ext = lower_name.rsplit('.').next().unwrap_or("");
    matches!(
        ext,
        "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "bmp"
            | "ico"
            | "tiff"
            | "tif"
            | "avif"
            | "wav"
            | "mp3"
            | "ogg"
            | "flac"
            | "m4a"
            | "aac"
            | "opus"
            | "mp4"
            | "mkv"
            | "webm"
            | "avi"
            | "mov"
            | "obj"
            | "stl"
            | "ply"
            | "glb"
            | "gltf"
            | "fbx"
            | "pdf"
            | "exe"
            | "dll"
            | "so"
            | "dylib"
            | "bin"
            | "cact"
            | "npz"
            | "npy"
            | "ttf"
            | "otf"
            | "woff"
            | "woff2"
            | "pyc"
            | "class"
            | "o"
            | "a"
            | "lib"
    )
}

pub fn identify(bytes: &[u8], name: &str) -> FileKind {
    let lower = name.to_ascii_lowercase();
    if bytes.starts_with(b"PAR1") || lower.ends_with(".parquet") {
        return FileKind::Parquet;
    }
    if lower.ends_with(".docx") || lower.ends_with(".odt") {
        return FileKind::OfficeDoc;
    }
    if bytes.starts_with(b"PK\x03\x04")
        || bytes.starts_with(b"PK\x05\x06")
        || lower.ends_with(".zip")
    {
        return FileKind::ArchiveZip;
    }
    if bytes.starts_with(&[0x1f, 0x8b]) || lower.ends_with(".gz") || lower.ends_with(".tgz") {
        return FileKind::ArchiveGzip;
    }
    if (bytes.len() > 265 && &bytes[257..262] == b"ustar") || lower.ends_with(".tar") {
        return FileKind::ArchiveTar;
    }
    if is_binary_magic(bytes, &lower) {
        return FileKind::Binary;
    }
    let sample = &bytes[..bytes.len().min(8192)];
    let is_utf16 = sample.starts_with(&[0xff, 0xfe]) || sample.starts_with(&[0xfe, 0xff]);
    if !is_utf16 && !sample.is_empty() {
        let nul_count = sample.iter().filter(|&&b| b == 0).count();
        let ctrl_count = sample
            .iter()
            .filter(|&&b| (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')) || b == 0x7f)
            .count();
        if nul_count > 0 || (ctrl_count as f64 / sample.len() as f64) > 0.03 {
            return FileKind::Binary;
        }
    }
    let text = decode_text(bytes);
    let trimmed = text.trim_start_matches('\u{feff}').trim();
    if lower.ends_with(".jsonl") || lower.ends_with(".ndjson") {
        return FileKind::Jsonl;
    }
    if lower.ends_with(".json")
        || ((trimmed.starts_with('{') || trimmed.starts_with('['))
            && serde_json::from_str::<Value>(trimmed).is_ok())
    {
        return FileKind::Json;
    }
    if trimmed.starts_with('{')
        && trimmed
            .lines()
            .filter(|l| !l.trim().is_empty())
            .take(5)
            .filter(|l| serde_json::from_str::<Value>(l).is_ok())
            .count()
            >= 2
    {
        return FileKind::Jsonl;
    }
    if lower.ends_with(".csv") || lower.ends_with(".tsv") {
        return FileKind::Delimited;
    }
    if crate::tables::looks_delimited(&text) {
        return FileKind::Delimited;
    }
    FileKind::Text
}

pub fn decode_text(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        return decode_utf8_or_cp1252(&bytes[3..]);
    }
    if bytes.starts_with(&[0xff, 0xfe]) {
        let u16s: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s);
    }
    if bytes.starts_with(&[0xfe, 0xff]) {
        let u16s: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s);
    }
    decode_utf8_or_cp1252(bytes)
}

fn decode_utf8_or_cp1252(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => bytes.iter().map(|&b| cp1252_char(b)).collect(),
    }
}

fn cp1252_char(b: u8) -> char {
    match b {
        0x80 => '\u{20AC}',
        0x82 => '\u{201A}',
        0x83 => '\u{0192}',
        0x84 => '\u{201E}',
        0x85 => '\u{2026}',
        0x86 => '\u{2020}',
        0x87 => '\u{2021}',
        0x88 => '\u{02C6}',
        0x89 => '\u{2030}',
        0x8A => '\u{0160}',
        0x8B => '\u{2039}',
        0x8C => '\u{0152}',
        0x8E => '\u{017D}',
        0x91 => '\u{2018}',
        0x92 => '\u{2019}',
        0x93 => '\u{201C}',
        0x94 => '\u{201D}',
        0x95 => '\u{2022}',
        0x96 => '\u{2013}',
        0x97 => '\u{2014}',
        0x98 => '\u{02DC}',
        0x99 => '\u{2122}',
        0x9A => '\u{0161}',
        0x9B => '\u{203A}',
        0x9C => '\u{0153}',
        0x9E => '\u{017E}',
        0x9F => '\u{0178}',
        other => other as char,
    }
}

/// Salvage valid JSON objects from potentially damaged JSON or JSONL text (strips BOM, repairs torn tails).
pub fn salvage_json_records(text: &str) -> (Vec<Value>, usize) {
    let clean = text.trim_start_matches('\u{feff}').trim();
    if clean.is_empty() {
        return (Vec::new(), 0);
    }
    if let Ok(v) = serde_json::from_str::<Value>(clean) {
        return match v {
            Value::Array(arr) => (arr, 0),
            obj @ Value::Object(_) => (vec![obj], 0),
            _ => (Vec::new(), 1),
        };
    }
    let mut out = Vec::new();
    let mut bad = 0usize;
    for line in clean.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(l) {
            Ok(Value::Object(m)) => out.push(Value::Object(m)),
            Ok(Value::Array(arr)) => out.extend(arr),
            Ok(_) => bad += 1,
            Err(_) => {
                // Attempt tail repair if truncated JSON object
                if let Some(last_brace) = l.rfind('}') {
                    if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&l[..=last_brace]) {
                        out.push(Value::Object(m));
                        continue;
                    }
                }
                bad += 1;
            }
        }
    }
    (out, bad)
}
