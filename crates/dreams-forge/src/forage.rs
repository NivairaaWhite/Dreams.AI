//! Pure-Rust HTTP fetcher, HTML-to-text extractor, novelty curiosity filter, and RL WebEnv.

use anyhow::{bail, Result};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    let mut prev_ws = false;
    for c in html.chars() {
        if c == '<' {
            in_tag = true;
            continue;
        }
        if c == '>' {
            in_tag = false;
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
            continue;
        }
        if !in_tag {
            if c.is_whitespace() {
                if !prev_ws {
                    out.push(' ');
                    prev_ws = true;
                }
            } else {
                out.push(c);
                prev_ws = false;
            }
        }
    }
    out.trim().to_string()
}

pub struct NoveltyFilter {
    seen_trigrams: HashSet<(String, String, String)>,
}

impl NoveltyFilter {
    pub fn new() -> Self {
        Self { seen_trigrams: HashSet::new() }
    }

    pub fn novelty_score(&mut self, text: &str) -> f64 {
        let words: Vec<String> = text
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase())
            .filter(|w| !w.is_empty())
            .collect();
        if words.len() < 3 {
            return if words.is_empty() { 0.0 } else { 1.0 };
        }
        let mut novel = 0usize;
        let total = words.len() - 2;
        for w in words.windows(3) {
            if self.seen_trigrams.insert((w[0].clone(), w[1].clone(), w[2].clone())) {
                novel += 1;
            }
        }
        novel as f64 / total as f64
    }
}

impl Default for NoveltyFilter {
    fn default() -> Self {
        Self::new()
    }
}

/// Fetch a plain `http://host:port/path` resource over TCP without external network crates.
pub fn http_get(url: &str, timeout_secs: u64) -> Result<String> {
    let rest = url.strip_prefix("http://").ok_or_else(|| anyhow::anyhow!("only http:// is supported directly: {url}"))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    let mut stream = TcpStream::connect(&addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(timeout_secs.max(1))))?;
    stream.set_write_timeout(Some(Duration::from_secs(timeout_secs.max(1))))?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nUser-Agent: dreams-forage/7.0\r\n\r\n");
    stream.write_all(req.as_bytes())?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    if let Some((_, body)) = raw.split_once("\r\n\r\n") {
        Ok(body.to_string())
    } else {
        bail!("malformed HTTP response from {addr}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_text_and_scores_novelty() {
        assert_eq!(html_to_text("<html><body><h1>Hello</h1><p>world</p></body></html>"), "Hello world");
        let mut nf = NoveltyFilter::new();
        assert!(nf.novelty_score("rust is fast and safe") > 0.9);
        assert!(nf.novelty_score("rust is fast and safe") < 0.1);
    }
}
