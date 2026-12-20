//! Recursive archive expansion & salvage (tar, gzip, zip, docx/odt XML text, and nested archives) with streaming disk I/O.

use crate::sniff::{decode_text, identify, FileKind};
use flate2::read::GzDecoder;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;
use tar::Archive;
use zip::ZipArchive;

#[derive(Clone, Debug)]
pub struct ExtractedEntry {
    pub label: String,
    pub bytes: Vec<u8>,
}

/// Strip XML tags into clean paragraph/word text for `.docx`, `.odt`, etc.
pub fn strip_xml_text(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len() / 3);
    let mut in_tag = false;
    let mut tag = String::new();
    let mut last_space = true;
    for c in xml.chars() {
        if c == '<' {
            in_tag = true;
            tag.clear();
            continue;
        }
        if in_tag {
            if c == '>' {
                in_tag = false;
                let low = tag.to_ascii_lowercase();
                if low.starts_with("/w:p")
                    || low.starts_with("/text:p")
                    || low.starts_with("w:br")
                    || low.starts_with("text:line-break")
                {
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                    last_space = true;
                } else if (low.starts_with("w:tab") || low.starts_with("text:tab")) && !last_space {
                    out.push(' ');
                    last_space = true;
                }
            } else if tag.len() < 32 {
                tag.push(c);
            }
            continue;
        }
        if c.is_whitespace() {
            if !last_space {
                out.push(if c == '\n' { '\n' } else { ' ' });
                last_space = true;
            }
        } else {
            out.push(c);
            last_space = false;
        }
    }
    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .trim()
        .to_string()
}

fn expand_office_zip<R: Read + std::io::Seek>(
    label: &str,
    reader: R,
    out: &mut Vec<ExtractedEntry>,
    notes: &mut Vec<String>,
) {
    let Ok(mut archive) = ZipArchive::new(reader) else {
        notes.push(format!("{label}: unreadable office archive"));
        return;
    };
    let mut doc_parts = Vec::new();
    for i in 0..archive.len() {
        let Ok(mut file) = archive.by_index(i) else {
            continue;
        };
        if file.is_dir() {
            continue;
        }
        let name = file.name().to_string();
        let low = name.to_ascii_lowercase();
        let mut buf = Vec::new();
        let _ = file.read_to_end(&mut buf);
        if buf.is_empty() {
            continue;
        }
        if low == "word/document.xml"
            || low.starts_with("word/header")
            || low.starts_with("word/footer")
            || low == "word/footnotes.xml"
            || low == "content.xml"
            || low.ends_with(".txt")
        {
            let txt = strip_xml_text(&decode_text(&buf));
            if !txt.is_empty() {
                doc_parts.push(txt);
            }
        } else if low.starts_with("word/media/") || low.starts_with("pictures/") {
            expand_rec(&format!("{label}::{name}"), buf, out, notes);
        }
    }
    if !doc_parts.is_empty() {
        let joined = doc_parts.join("\n\n");
        out.push(ExtractedEntry {
            label: format!("{label}::document.txt"),
            bytes: joined.into_bytes(),
        });
    } else {
        notes.push(format!(
            "{label}: office archive contained no readable text nodes"
        ));
    }
}

/// Stream-expand top-level archives directly from disk to keep laptop RAM bounded even for large archives (e.g., 400 MB+ tars).
pub fn expand_path(path: &Path) -> (Vec<ExtractedEntry>, Vec<String>) {
    let label = path.display().to_string();
    let lower = label.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut notes = Vec::new();

    if lower.ends_with(".docx") || lower.ends_with(".odt") {
        match std::fs::File::open(path) {
            Ok(f) => expand_office_zip(&label, BufReader::new(f), &mut out, &mut notes),
            Err(e) => notes.push(format!("{label}: open failed: {e}")),
        }
        return (out, notes);
    }
    if lower.ends_with(".zip") {
        match std::fs::File::open(path) {
            Ok(f) => expand_zip_reader(&label, BufReader::new(f), &mut out, &mut notes),
            Err(e) => notes.push(format!("{label}: open failed: {e}")),
        }
        return (out, notes);
    }
    if lower.ends_with(".tar") {
        match std::fs::File::open(path) {
            Ok(f) => expand_tar_reader(&label, BufReader::new(f), &mut out, &mut notes),
            Err(e) => notes.push(format!("{label}: open failed: {e}")),
        }
        return (out, notes);
    }
    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        match std::fs::File::open(path) {
            Ok(f) => expand_tar_reader(
                &label,
                GzDecoder::new(BufReader::new(f)),
                &mut out,
                &mut notes,
            ),
            Err(e) => notes.push(format!("{label}: open failed: {e}")),
        }
        return (out, notes);
    }

    match std::fs::read(path) {
        Ok(bytes) => {
            expand_rec(&label, bytes, &mut out, &mut notes);
            (out, notes)
        }
        Err(e) => (out, vec![format!("{label}: read failed: {e}")]),
    }
}

pub fn expand_bytes(label: &str, bytes: Vec<u8>) -> (Vec<ExtractedEntry>, Vec<String>) {
    let mut out = Vec::new();
    let mut notes = Vec::new();
    expand_rec(label, bytes, &mut out, &mut notes);
    (out, notes)
}

fn expand_zip_reader<R: Read + std::io::Seek>(
    label: &str,
    reader: R,
    out: &mut Vec<ExtractedEntry>,
    notes: &mut Vec<String>,
) {
    match ZipArchive::new(reader) {
        Ok(mut archive) => {
            for i in 0..archive.len() {
                match archive.by_index(i) {
                    Ok(mut file) => {
                        if file.is_dir() {
                            continue;
                        }
                        let child_label = format!("{label}::{}", file.name());
                        let mut buf = Vec::new();
                        match file.read_to_end(&mut buf) {
                            Ok(_) => expand_rec(&child_label, buf, out, notes),
                            Err(e) => {
                                if !buf.is_empty() {
                                    notes.push(format!(
                                        "{child_label}: partial zip read salvaged ({e})"
                                    ));
                                    expand_rec(&child_label, buf, out, notes);
                                } else {
                                    notes.push(format!("{child_label}: zip read failed: {e}"));
                                }
                            }
                        }
                    }
                    Err(e) => notes.push(format!("{label}: zip entry {i} skipped: {e}")),
                }
            }
        }
        Err(e) => notes.push(format!("{label}: corrupt zip: {e}")),
    }
}

fn expand_tar_reader<R: Read>(
    label: &str,
    reader: R,
    out: &mut Vec<ExtractedEntry>,
    notes: &mut Vec<String>,
) {
    let mut archive = Archive::new(reader);
    match archive.entries() {
        Ok(entries) => {
            for entry in entries {
                match entry {
                    Ok(mut e) => {
                        if !e.header().entry_type().is_file() {
                            continue;
                        }
                        let path_str = e
                            .path()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|_| "entry".into());
                        let child_label = format!("{label}::{path_str}");
                        let mut buf = Vec::new();
                        if let Err(err) = e.read_to_end(&mut buf) {
                            notes.push(format!("{child_label}: tar read note: {err}"));
                        }
                        if !buf.is_empty() {
                            expand_rec(&child_label, buf, out, notes);
                        }
                    }
                    Err(err) => notes.push(format!("{label}: tar entry skipped: {err}")),
                }
            }
        }
        Err(e) => notes.push(format!("{label}: tar parse failed: {e}")),
    }
}

fn expand_rec(label: &str, bytes: Vec<u8>, out: &mut Vec<ExtractedEntry>, notes: &mut Vec<String>) {
    match identify(&bytes, label) {
        FileKind::OfficeDoc => expand_office_zip(label, Cursor::new(&bytes), out, notes),
        FileKind::ArchiveZip => expand_zip_reader(label, Cursor::new(&bytes), out, notes),
        FileKind::ArchiveTar => expand_tar_reader(label, Cursor::new(&bytes), out, notes),
        FileKind::ArchiveGzip => {
            let mut dec = GzDecoder::new(Cursor::new(&bytes));
            let mut buf = Vec::new();
            if let Err(e) = dec.read_to_end(&mut buf) {
                if buf.is_empty() {
                    notes.push(format!("{label}: gzip failed: {e}"));
                    return;
                }
                notes.push(format!(
                    "{label}: truncated gzip salvaged ({} bytes)",
                    buf.len()
                ));
            }
            let inner_label = label.strip_suffix(".gz").unwrap_or(label);
            let inner_label = if let Some(stem) = inner_label.strip_suffix(".tgz") {
                format!("{stem}.tar")
            } else {
                inner_label.to_string()
            };
            expand_rec(&inner_label, buf, out, notes);
        }
        _ => out.push(ExtractedEntry {
            label: label.to_string(),
            bytes,
        }),
    }
}
