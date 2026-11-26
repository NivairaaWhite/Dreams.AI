//! Packing token windows into training rows and batches.
//!
//! Several short conversations are packed into one row of `T+1` tokens (so no compute is wasted on padding). Each document keeps its own positions
//! (`pos` restarts at 0) and its own segment number (`seg`), and the model only attends inside a segment, so packing never leaks context between
//! documents. A target counts only when it belongs to the same document as its input and its loss-mask bit is set.

use crate::records::Record;
use dreams_core::model::Batch;
use dreams_core::tokenizer::{ChatTemplate, Window};

#[derive(Clone, Debug)]
pub struct Row {
    pub ids: Vec<u32>,
    pub mask: Vec<u8>,
    pub seg: Vec<u32>,
    pub pos: Vec<u32>,
}

/// Token windows for one record, each at most `max_len` tokens.
pub fn windows_for(rec: &Record, tpl: &ChatTemplate, default_system: Option<&str>, max_len: usize) -> Vec<Window> {
    match rec {
        Record::Text(t) => tpl.encode_text(t, max_len),
        Record::Chat { system, turns } => tpl.chunk_chat(system.as_deref().or(default_system), turns, max_len),
    }
}

/// Greedy sequential packing into rows of exactly `t + 1` tokens (the remainder is padding with segment 0 and no loss).
pub fn pack(windows: &[Window], t: usize, pad: u32) -> Vec<Row> {
    let width = t + 1;
    let mut rows: Vec<Row> = Vec::new();
    let mut cur = Row { ids: Vec::with_capacity(width), mask: Vec::with_capacity(width), seg: Vec::with_capacity(width), pos: Vec::with_capacity(width) };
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
            let full = std::mem::replace(&mut cur, Row { ids: Vec::with_capacity(width), mask: Vec::with_capacity(width), seg: Vec::with_capacity(width), pos: Vec::with_capacity(width) });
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

/// Build a [`Batch`] from rows. With `normalize`, loss weights sum to 1 over the batch (the loss is then the mean per-target NLL). Returns None
/// when no row contains a trainable target.
pub fn make_batch(rows: &[&Row], t: usize, normalize: bool) -> Option<Batch> {
    let b = rows.len();
    let n = b * t;
    let (mut ids, mut tgt, mut w, mut pos, mut seg) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let mut total = 0f32;
    for r in rows {
        for i in 0..t {
            ids.push(r.ids[i]);
            tgt.push(r.ids[i + 1]);
            let same_doc = r.seg[i] == r.seg[i + 1] && r.seg[i + 1] != 0;
            let wi = if same_doc && r.mask[i + 1] > 0 { 1.0 } else { 0.0 };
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
    Some(Batch { b, t, ids, tgt, w, pos, seg })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(n: usize, base: u32, masked_from: usize) -> Window {
        let ids: Vec<u32> = (0..n as u32).map(|i| base + i).collect();
        let mask: Vec<u8> = (0..n).map(|i| if i >= masked_from { 1 } else { 0 }).collect();
        (ids, mask)
    }

    #[test]
    fn packs_documents_without_mixing_them() {
        let windows = vec![win(5, 100, 2), win(4, 200, 1), win(6, 300, 3), win(1, 400, 0)];
        let rows = pack(&windows, 9, 0); // rows of 10
        assert_eq!(rows.len(), 2, "5+4 = 9 fit in the first row; 6 starts the second; the 1-token window is dropped");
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
}
