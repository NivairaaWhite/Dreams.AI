//! Tabular CSV/TSV detection, repair, supervised task building, and learned delimiter ranker.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableTask {
    pub name: String,
    pub delimiter: char,
    pub headers: Vec<String>,
    pub features: Vec<Vec<f32>>,
    pub targets: Vec<f32>,
    pub is_classification: bool,
    pub classes: Vec<String>,
}

const DELIMS: [char; 4] = [',', '\t', ';', '|'];

pub fn looks_delimited(text: &str) -> bool {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(12)
        .collect();
    if lines.len() < 3 {
        return false;
    }
    DELIMS.iter().any(|&d| {
        let counts: Vec<usize> = lines.iter().map(|l| l.matches(d).count()).collect();
        counts[0] >= 1 && counts.iter().all(|&c| c == counts[0])
    })
}

pub fn find_delimiter(text: &str) -> Option<char> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(20)
        .collect();
    if lines.len() < 2 {
        return None;
    }
    let mut best: Option<(char, f64)> = None;
    for d in DELIMS {
        let counts: Vec<usize> = lines.iter().map(|l| split_csv_line(l, d).len()).collect();
        if counts[0] < 2 {
            continue;
        }
        let mode_count = counts.iter().filter(|&&c| c == counts[0]).count();
        let score = (mode_count as f64 / counts.len() as f64) * (counts[0] as f64).ln_1p();
        if best.is_none_or(|(_, bs)| score > bs) && mode_count * 2 >= counts.len() {
            best = Some((d, score));
        }
    }
    best.map(|(d, _)| d)
}

pub fn split_csv_line(line: &str, delim: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if c == delim && !in_quotes {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    out.push(cur.trim().to_string());
    out
}

pub fn build_table_task(name: &str, text: &str) -> Result<TableTask> {
    let delim =
        find_delimiter(text).ok_or_else(|| anyhow::anyhow!("{name}: could not infer delimiter"))?;
    let mut rows: Vec<Vec<String>> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| split_csv_line(l, delim))
        .collect();
    if rows.len() < 4 {
        bail!("{name}: need at least 4 rows for a table task");
    }
    let headers = rows.remove(0);
    let ncols = headers.len();
    if ncols < 2 {
        bail!("{name}: need at least 2 columns");
    }
    rows.retain(|r| r.len() == ncols);
    if rows.len() < 3 {
        bail!("{name}: too few consistent rows");
    }

    let tgt_col = ncols - 1;
    let mut cat_maps: Vec<Vec<String>> = vec![Vec::new(); ncols];
    let mut is_num = vec![true; ncols];
    for c in 0..ncols {
        for r in &rows {
            if r[c].parse::<f64>().is_err() {
                is_num[c] = false;
                break;
            }
        }
        if !is_num[c] {
            for r in &rows {
                if !cat_maps[c].contains(&r[c]) {
                    cat_maps[c].push(r[c].clone());
                }
            }
        }
    }

    let mut features = Vec::with_capacity(rows.len());
    let mut targets = Vec::with_capacity(rows.len());
    for r in &rows {
        let mut feat = Vec::new();
        for c in 0..tgt_col {
            if is_num[c] {
                feat.push(r[c].parse::<f32>().unwrap_or(0.0));
            } else {
                let idx = cat_maps[c].iter().position(|v| v == &r[c]).unwrap_or(0);
                feat.push(idx as f32);
            }
        }
        features.push(feat);
        if is_num[tgt_col] {
            targets.push(r[tgt_col].parse::<f32>().unwrap_or(0.0));
        } else {
            let idx = cat_maps[tgt_col]
                .iter()
                .position(|v| v == &r[tgt_col])
                .unwrap_or(0);
            targets.push(idx as f32);
        }
    }

    Ok(TableTask {
        name: name.to_string(),
        delimiter: delim,
        headers,
        features,
        targets,
        is_classification: !is_num[tgt_col],
        classes: cat_maps[tgt_col].clone(),
    })
}
