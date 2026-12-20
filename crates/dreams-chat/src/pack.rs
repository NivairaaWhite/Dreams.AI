//! Packing token windows into training rows and batches.
//!
//! Several short conversations are packed into one row of `T+1` tokens (so no compute is wasted on padding). Each document keeps its own positions
//! (`pos` restarts at 0) and its own segment number (`seg`), and the model only attends inside a segment, so packing never leaks context between
//! documents. A target counts only when it belongs to the same document as its input and its loss-mask bit is set.

use crate::records::Record;
use anyhow::Result;
use dreams_core::model::Batch;
use dreams_core::tokenizer::{ChatTemplate, Window};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const SHARD_MAGIC: &[u8; 6] = b"DRSH03";
pub const SPLIT_VERSION: &str = "stratified_v1";

pub const CAT_CONVERSATIONS: u8 = 0;
pub const CAT_CODE: u8 = 1;
pub const CAT_TEXT: u8 = 2;
pub const CAT_OTHER: u8 = 3;
pub const CAT_IMAGES: u8 = 4;
pub const CAT_AUDIO: u8 = 5;
pub const CAT_VIDEO: u8 = 6;
pub const CAT_3D: u8 = 7;

pub fn category_id(name: &str) -> u8 {
    match name {
        "conversations" => CAT_CONVERSATIONS,
        "code" => CAT_CODE,
        "text" => CAT_TEXT,
        "images" => CAT_IMAGES,
        "audio" => CAT_AUDIO,
        "video" => CAT_VIDEO,
        "3d" => CAT_3D,
        _ => CAT_OTHER,
    }
}

pub fn category_name(id: u8) -> &'static str {
    match id {
        CAT_CONVERSATIONS => "conversations",
        CAT_CODE => "code",
        CAT_TEXT => "text",
        CAT_IMAGES => "images",
        CAT_AUDIO => "audio",
        CAT_VIDEO => "video",
        CAT_3D => "3d",
        _ => "other",
    }
}

pub fn is_primary_category(id: u8) -> bool {
    matches!(id, CAT_CONVERSATIONS | CAT_CODE | CAT_TEXT)
}

#[derive(Clone, Debug)]
pub struct Row {
    pub ids: Vec<u32>,
    pub mask: Vec<u8>,
    pub seg: Vec<u32>,
    pub pos: Vec<u32>,
    pub cat: u8,
}

/// Persistent compact compressed binary corpus shard (`DRSH03`) under `cache/shards/` with per-row modality category tags.
/// Intentionally rejects older `DRSH01`/`DRSH02` shards so stale unshuffled splits rebuild cleanly once.
pub fn save_shards(
    path: &Path,
    fingerprint: &str,
    total_tokens: usize,
    rows: &[Row],
) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let max_val = rows
        .iter()
        .flat_map(|r| r.ids.iter().chain(&r.seg).chain(&r.pos))
        .copied()
        .max()
        .unwrap_or(0);
    let use_u16 = max_val <= u16::MAX as u32;
    let tmp = path.with_extension("tmp");
    let f = std::fs::File::create(&tmp)?;
    let mut w = BufWriter::new(f);
    w.write_all(SHARD_MAGIC)?;
    let fp = fingerprint.as_bytes();
    w.write_all(&(fp.len() as u32).to_le_bytes())?;
    w.write_all(fp)?;
    w.write_all(&(total_tokens as u64).to_le_bytes())?;
    w.write_all(&(rows.len() as u64).to_le_bytes())?;
    w.write_all(&[if use_u16 { 1u8 } else { 0u8 }])?;
    let mut enc = ZlibEncoder::new(w, Compression::fast());
    let mut row_buf: Vec<u8> = Vec::with_capacity(2048);
    for r in rows {
        let n = r.ids.len();
        row_buf.clear();
        row_buf.extend_from_slice(&(n as u32).to_le_bytes());
        row_buf.push(r.cat);
        if use_u16 {
            for &v in &r.ids {
                row_buf.extend_from_slice(&(v as u16).to_le_bytes());
            }
            row_buf.extend_from_slice(&r.mask);
            for &v in &r.seg {
                row_buf.extend_from_slice(&(v as u16).to_le_bytes());
            }
            for &v in &r.pos {
                row_buf.extend_from_slice(&(v as u16).to_le_bytes());
            }
        } else {
            for &v in &r.ids {
                row_buf.extend_from_slice(&v.to_le_bytes());
            }
            row_buf.extend_from_slice(&r.mask);
            for &v in &r.seg {
                row_buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &r.pos {
                row_buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        enc.write_all(&row_buf)?;
    }
    let mut w = enc.finish()?;
    w.flush()?;
    w.get_ref().sync_all()?;
    drop(w);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load_shards(path: &Path, expected_fingerprint: &str) -> Result<Option<(usize, Vec<Row>)>> {
    if !path.exists() {
        return Ok(None);
    }
    let mut f = BufReader::new(std::fs::File::open(path)?);
    let mut magic = [0u8; 6];
    if f.read_exact(&mut magic).is_err() || &magic != SHARD_MAGIC {
        return Ok(None);
    }
    let mut u32b = [0u8; 4];
    let mut u64b = [0u8; 8];
    f.read_exact(&mut u32b)?;
    let fplen = u32::from_le_bytes(u32b) as usize;
    let mut fp = vec![0u8; fplen];
    f.read_exact(&mut fp)?;
    if fp != expected_fingerprint.as_bytes() {
        return Ok(None);
    }
    f.read_exact(&mut u64b)?;
    let total_tokens = u64::from_le_bytes(u64b) as usize;
    f.read_exact(&mut u64b)?;
    let count = u64::from_le_bytes(u64b) as usize;
    let mut flag = [0u8; 1];
    f.read_exact(&mut flag)?;
    let use_u16 = flag[0] != 0;
    let mut dec = ZlibDecoder::new(f);
    let mut rows = Vec::with_capacity(count);
    let mut cat_b = [0u8; 1];
    for _ in 0..count {
        dec.read_exact(&mut u32b)?;
        let n = u32::from_le_bytes(u32b) as usize;
        dec.read_exact(&mut cat_b)?;
        let cat = cat_b[0];
        if use_u16 {
            let mut raw = vec![0u8; n * 2];
            dec.read_exact(&mut raw)?;
            let ids: Vec<u32> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
                .collect();
            let mut mask = vec![0u8; n];
            dec.read_exact(&mut mask)?;
            dec.read_exact(&mut raw)?;
            let seg: Vec<u32> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
                .collect();
            dec.read_exact(&mut raw)?;
            let pos: Vec<u32> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
                .collect();
            rows.push(Row {
                ids,
                mask,
                seg,
                pos,
                cat,
            });
        } else {
            let mut raw = vec![0u8; n * 4];
            dec.read_exact(&mut raw)?;
            let ids: Vec<u32> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut mask = vec![0u8; n];
            dec.read_exact(&mut mask)?;
            dec.read_exact(&mut raw)?;
            let seg: Vec<u32> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            dec.read_exact(&mut raw)?;
            let pos: Vec<u32> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            rows.push(Row {
                ids,
                mask,
                seg,
                pos,
                cat,
            });
        }
    }
    Ok(Some((total_tokens, rows)))
}

/// Token windows for one record, each at most `max_len` tokens.
pub fn windows_for(
    rec: &Record,
    tpl: &ChatTemplate,
    default_system: Option<&str>,
    max_len: usize,
) -> Vec<Window> {
    match rec {
        Record::Text(t) => tpl.encode_text(t, max_len),
        Record::Chat { system, turns } => {
            tpl.chunk_chat(system.as_deref().or(default_system), turns, max_len)
        }
    }
}

/// Greedy sequential packing into rows of exactly `t + 1` tokens tagged with modality `cat`.
pub fn pack_with_cat(windows: &[Window], t: usize, pad: u32, cat: u8) -> Vec<Row> {
    let width = t + 1;
    let mut rows: Vec<Row> = Vec::new();
    let mut cur = Row {
        ids: Vec::with_capacity(width),
        mask: Vec::with_capacity(width),
        seg: Vec::with_capacity(width),
        pos: Vec::with_capacity(width),
        cat,
    };
    let mut nseg = 0u32;
    let finish = |mut r: Row, rows: &mut Vec<Row>| {
        if r.ids.is_empty() {
            return;
        }
        while r.ids.len() < width {
            r.ids.push(pad);
            r.mask.push(0);
            r.seg.push(0);
            r.pos.push(0);
        }
        rows.push(r);
    };
    for (ids, mask) in windows {
        if ids.len() < 2 || ids.len() > width {
            continue; // nothing to learn from one token, or it cannot fit (chunking already guarantees <= width)
        }
        if cur.ids.len() + ids.len() > width {
            let full = std::mem::replace(
                &mut cur,
                Row {
                    ids: Vec::with_capacity(width),
                    mask: Vec::with_capacity(width),
                    seg: Vec::with_capacity(width),
                    pos: Vec::with_capacity(width),
                    cat,
                },
            );
            finish(full, &mut rows);
            nseg = 0;
        }
        nseg += 1;
        for (i, (&id, &m)) in ids.iter().zip(mask).enumerate() {
            cur.ids.push(id);
            cur.mask.push(m);
            cur.seg.push(nseg);
            cur.pos.push(i as u32);
        }
    }
    finish(cur, &mut rows);
    rows
}

/// Greedy sequential packing into rows of exactly `t + 1` tokens (the remainder is padding with segment 0 and no loss).
pub fn pack(windows: &[Window], t: usize, pad: u32) -> Vec<Row> {
    pack_with_cat(windows, t, pad, CAT_TEXT)
}

/// Build a [`Batch`] from rows. With `normalize`, loss weights sum to 1 over the batch (the loss is then the mean per-target NLL). Returns None
/// when no row contains a trainable target.
pub fn make_batch(rows: &[&Row], t: usize, normalize: bool) -> Option<Batch> {
    let b = rows.len();
    let n = b * t;
    let (mut ids, mut tgt, mut w, mut pos, mut seg) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let mut total = 0f32;
    for r in rows {
        for i in 0..t {
            ids.push(r.ids[i]);
            tgt.push(r.ids[i + 1]);
            let same_doc = r.seg[i] == r.seg[i + 1] && r.seg[i + 1] != 0;
            let wi = if same_doc && r.mask[i + 1] > 0 {
                1.0
            } else {
                0.0
            };
            total += wi;
            w.push(wi);
            pos.push(r.pos[i]);
            seg.push(r.seg[i]);
        }
    }
    if total == 0.0 {
        return None;
    }
    if normalize {
        w.iter_mut().for_each(|x| *x /= total);
    }
    Some(Batch {
        b,
        t,
        ids,
        tgt,
        w,
        pos,
        seg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(n: usize, base: u32, masked_from: usize) -> Window {
        let ids: Vec<u32> = (0..n as u32).map(|i| base + i).collect();
        let mask: Vec<u8> = (0..n)
            .map(|i| if i >= masked_from { 1 } else { 0 })
            .collect();
        (ids, mask)
    }

    #[test]
    fn packs_documents_without_mixing_them() {
        let windows = vec![
            win(5, 100, 2),
            win(4, 200, 1),
            win(6, 300, 3),
            win(1, 400, 0),
        ];
        let rows = pack(&windows, 9, 0); // rows of 10
        assert_eq!(
            rows.len(),
            2,
            "5+4 = 9 fit in the first row; 6 starts the second; the 1-token window is dropped"
        );
        let r = &rows[0];
        assert_eq!(r.ids.len(), 10);
        assert_eq!(r.seg, vec![1, 1, 1, 1, 1, 2, 2, 2, 2, 0]);
        assert_eq!(r.pos, vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 0]);
        let b = make_batch(&[r], 9, false).unwrap();
        // target i is token i+1; the boundary pair (last of doc 1 -> first of doc 2) and the padding pair carry no weight
        assert_eq!(b.w[4], 0.0);
        assert_eq!(b.w[8], 0.0);
        assert_eq!(b.w[1], 1.0); // token 2 of doc 1 is a target (mask from index 2)
        assert_eq!(b.w[0], 0.0); // token 1 is not
        assert_eq!(b.w.iter().sum::<f32>(), 3.0 + 3.0); // three targets in each document
    }

    #[test]
    fn weights_normalise_and_an_untrainable_batch_is_none() {
        let rows = pack(&[win(6, 10, 1)], 5, 0);
        let b = make_batch(&[&rows[0]], 5, true).unwrap();
        assert!((b.w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let rows = pack(&[win(6, 10, 99)], 5, 0);
        assert!(make_batch(&[&rows[0]], 5, true).is_none());
    }

    #[test]
    fn shards_drsh03_preserve_categories_and_reject_stale_magic() {
        let dir = std::env::temp_dir().join(format!("dreams_shard_v3_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("rows.bin");
        let r0 = Row {
            ids: vec![1, 2, 3, 4],
            mask: vec![0, 1, 1, 1],
            seg: vec![1, 1, 1, 1],
            pos: vec![0, 1, 2, 3],
            cat: CAT_CONVERSATIONS,
        };
        let r1 = Row {
            ids: vec![5, 6, 7, 8],
            mask: vec![1, 1, 1, 1],
            seg: vec![1, 1, 1, 1],
            pos: vec![0, 1, 2, 3],
            cat: CAT_CODE,
        };
        save_shards(&p, "fp-v3", 8, &[r0.clone(), r1.clone()]).unwrap();
        let (toks, loaded) = load_shards(&p, "fp-v3").unwrap().unwrap();
        assert_eq!(toks, 8);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].cat, CAT_CONVERSATIONS);
        assert_eq!(loaded[1].cat, CAT_CODE);
        assert_eq!(loaded[0].ids, r0.ids);
        // Stale DRSH02 header must be rejected so shards rebuild cleanly.
        let stale = dir.join("stale.bin");
        std::fs::write(&stale, b"DRSH02\x00\x00\x00\x00").unwrap();
        assert!(load_shards(&stale, "fp-v3").unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
