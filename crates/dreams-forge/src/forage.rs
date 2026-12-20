//! Pure-Rust HTTP fetcher, HTML-to-text extractor, novelty curiosity filter, and RL WebEnv.

use anyhow::{bail, Result};
use std::collections::HashSet;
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
        Self {
            seen_trigrams: HashSet::new(),
        }
    }

    pub fn novelty_score(&mut self, text: &str) -> f64 {
        let words: Vec<String> = text
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();
        if words.len() < 3 {
            return if words.is_empty() { 0.0 } else { 1.0 };
        }
        let mut novel = 0usize;
        let total = words.len() - 2;
        for w in words.windows(3) {
            if self
                .seen_trigrams
                .insert((w[0].clone(), w[1].clone(), w[2].clone()))
            {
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

/// Fetch an `http://` or `https://` resource via pure-Rust `ureq` with configurable timeout.
pub fn http_get(url: &str, timeout_secs: u64) -> Result<String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        bail!("unsupported URL scheme (expected http:// or https://): {trimmed}");
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs.max(1))))
        .user_agent("dreams-forage/7.0")
        .build()
        .into();
    let resp = agent.get(trimmed).call()?;
    let body = resp.into_body().read_to_string()?;
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_text_and_scores_novelty() {
        assert_eq!(
            html_to_text("<html><body><h1>Hello</h1><p>world</p></body></html>"),
            "Hello world"
        );
        let mut nf = NoveltyFilter::new();
        assert!(nf.novelty_score("rust is fast and safe") > 0.9);
        assert!(nf.novelty_score("rust is fast and safe") < 0.1);
    }
}
