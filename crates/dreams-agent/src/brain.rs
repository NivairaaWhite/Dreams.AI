//! Whatever decides the next turn. The loop asks `brain.next(system, turns, tools, pinned)` and gets raw text back.
//!
//! * [`LocalBrain`]     the transformer trained from YOUR data, decoding under the turn grammar (so every call is well-formed). How GOOD its choices
//!   are depends entirely on what it was trained on: until it has seen demonstrations of tool use it picks well-formed but arbitrary calls.
//! * [`RouterBrain`]    a small deterministic controller (patterns, not learning). It makes the agent useful on day one. It handles single-tool
//!   requests (arithmetic, a named file, a note, a search, ...) and says so when it cannot.
//! * [`ScriptedBrain`]  replays fixed turns: for tests, demos and for driving the agent from your own code.
//!
//! None of these calls an outside service. A brain is just an object with a `next` method; write your own if you like.

use crate::calc::safe_eval;
use crate::constraint::{ByteConstraint, TurnGrammar};
use crate::protocol::{render_call, render_final};
use crate::schema::Ground;
use crate::tools::ToolRegistry;
use crate::util::{py_strip, take_chars};
use anyhow::{anyhow, bail, Result};
use dreams_core::generate::{Constraint, Generator, SampleParams};
use dreams_core::tokenizer::{ChatTemplate, Msg};
use dreams_core::turboquant::TqConfig;
use regex::Regex;
use serde_json::{json, Value};
use std::sync::{Arc, OnceLock};

pub trait Brain: Send {
    fn name(&self) -> String;
    /// The next turn as raw text. `pinned` = how many leading turns (the task and any earlier conversation) must never be trimmed away.
    fn next(
        &mut self,
        system: &str,
        turns: &[Msg],
        tools: &ToolRegistry,
        pinned: usize,
    ) -> Result<String>;
}

// ====================================================================================================================== scripted
type ScriptFn = Box<dyn FnMut(&str, &[Msg], &ToolRegistry) -> String + Send>;

pub enum ScriptItem {
    Text(String),
    Func(ScriptFn),
}

pub struct ScriptedBrain {
    script: Vec<ScriptItem>,
    i: usize,
}

impl ScriptedBrain {
    pub fn new<S: Into<String>>(turns: Vec<S>) -> ScriptedBrain {
        ScriptedBrain {
            script: turns
                .into_iter()
                .map(|t| ScriptItem::Text(t.into()))
                .collect(),
            i: 0,
        }
    }
}

impl Brain for ScriptedBrain {
    fn name(&self) -> String {
        "scripted".into()
    }
    fn next(
        &mut self,
        system: &str,
        turns: &[Msg],
        tools: &ToolRegistry,
        _pinned: usize,
    ) -> Result<String> {
        if self.i >= self.script.len() {
            bail!("the script has no more turns");
        }
        let idx = self.i;
        self.i += 1;
        Ok(match &mut self.script[idx] {
            ScriptItem::Text(t) => t.clone(),
            ScriptItem::Func(f) => f(system, turns, tools),
        })
    }
}

// ====================================================================================================================== local model
/// The slice of a chat engine the agent needs. Implemented by `dreams_chat::Engine`; defined here so this crate does not depend on it.
pub trait LocalLm: Send + Sync {
    fn ready(&self) -> bool;
    /// the model's context window in tokens
    fn ctx(&self) -> usize;
    fn template(&self) -> Option<ChatTemplate>;
    /// Generate one reply under `constraint` (the constraint is fed every sampled token).
    #[allow(clippy::too_many_arguments)]
    fn reply_constrained(
        &self,
        gen: &mut Generator,
        system: Option<&str>,
        turns: &[Msg],
        constraint: &mut dyn Constraint,
        sample: &SampleParams,
        max_new: usize,
        seed: Option<u64>,
    ) -> Result<()>;
}

pub struct LocalBrain {
    lm: Arc<dyn LocalLm>,
    pub sample: SampleParams,
    pub max_new: Option<usize>,
    pub seed: Option<u64>,
    /// arguments marked `grounded` are constrained to be a substring of what the person and the tools have said so far
    pub grounded: bool,
    gen: Generator,
    pub dead_ends: usize,
}

impl LocalBrain {
    pub fn new(lm: Arc<dyn LocalLm>) -> LocalBrain {
        LocalBrain {
            lm,
            sample: SampleParams {
                temperature: 0.2,
                top_k: 0,
                top_p: 1.0,
                rep_penalty: 1.0,
                rep_window: 0,
                ..SampleParams::default()
            },
            max_new: None,
            seed: None,
            grounded: true,
            gen: Generator::new(),
            dead_ends: 0,
        }
    }

    pub fn with_kv_quant(lm: Arc<dyn LocalLm>, kv_quant: Option<TqConfig>) -> LocalBrain {
        LocalBrain {
            lm,
            sample: SampleParams {
                temperature: 0.2,
                top_k: 0,
                top_p: 1.0,
                rep_penalty: 1.0,
                rep_window: 0,
                ..SampleParams::default()
            },
            max_new: None,
            seed: None,
            grounded: true,
            gen: Generator::with_kv_quant(kv_quant),
            dead_ends: 0,
        }
    }
}

/// Trim `turns` so system + turns fit in `budget` tokens WITHOUT losing the first `pinned` turns (the task). The template's own trimming drops the
/// OLDEST turns, which in a long run would drop the task itself; here the oldest *steps* go first, in assistant/observation pairs, and only then the
/// task text is shortened.
pub fn fit_turns(
    tpl: &ChatTemplate,
    system: Option<&str>,
    turns: &[Msg],
    pinned: usize,
    budget: usize,
) -> Vec<Msg> {
    if turns.is_empty() {
        return Vec::new();
    }
    let head = tpl.header(system, budget / 2).0.len() as i64;
    let room = budget as i64 - head;
    let lens: Vec<i64> = turns
        .iter()
        .map(|t| tpl.turn(&t.role, &t.content).0.len() as i64)
        .collect();
    let pin = pinned.min(turns.len()).max(1);
    let pinned_len: i64 = lens[..pin].iter().sum();
    let mut tail: Vec<usize> = (pin..turns.len()).collect();
    while !tail.is_empty() && pinned_len + tail.iter().map(|&i| lens[i]).sum::<i64>() > room {
        let n = tail.len().min(2);
        tail.drain(..n); // drop the oldest assistant/observation pair
    }
    let mut keep: Vec<Msg> = turns[..pin].to_vec();
    keep.extend(tail.iter().map(|&i| turns[i].clone()));
    let total = |keep: &[Msg]| -> i64 {
        keep.iter()
            .map(|t| tpl.turn(&t.role, &t.content).0.len() as i64)
            .sum()
    };
    let mut over = total(&keep) - room;
    let k = pin - 1;
    while over > 0 && keep[k].content.chars().count() > 20 {
        // still too long: shorten the task itself (from the end of the text)
        let n = keep[k].content.chars().count();
        let new_len = 20usize.max((n as f64 * 0.7) as usize);
        keep[k].content = take_chars(&keep[k].content, new_len);
        over = total(&keep) - room;
    }
    keep
}

impl Brain for LocalBrain {
    fn name(&self) -> String {
        "local".into()
    }

    fn next(
        &mut self,
        system: &str,
        turns: &[Msg],
        tools: &ToolRegistry,
        pinned: usize,
    ) -> Result<String> {
        if !self.lm.ready() {
            bail!("no trained language model yet: train one first (`dreams chat train`)");
        }
        let tpl = self
            .lm
            .template()
            .ok_or_else(|| anyhow!("the language model has no chat template"))?;
        let ctx = self.lm.ctx();
        let max_new = 8usize.max(self.max_new.unwrap_or(ctx / 2).min(ctx / 2));
        let turns = fit_turns(
            &tpl,
            Some(system),
            turns,
            pinned,
            ctx.saturating_sub(max_new + 1),
        );
        let ground = if self.grounded {
            let text = turns
                .iter()
                .filter(|t| t.role == "user")
                .map(|t| t.content.as_str())
                .collect::<Vec<_>>()
                .join("\n"); // the task and tool results, never the model's own words
            Some(Ground::from_text(&text))
        } else {
            None
        };
        let grammar = TurnGrammar::new(tools, true, true, ground).map_err(|e| anyhow!(e))?;
        let mut cons = ByteConstraint::new(tpl.tok.clone(), grammar, tpl.end_id);
        if let Err(e) = self.lm.reply_constrained(
            &mut self.gen,
            Some(system),
            &turns,
            &mut cons,
            &self.sample,
            max_new,
            self.seed,
        ) {
            if e.downcast_ref::<dreams_core::generate::ConstraintDeadEnd>()
                .is_some()
            {
                self.dead_ends += 1; // cannot happen for a byte-level vocabulary; counted so a test can say so
            } else {
                return Err(e);
            }
        }
        Ok(cons.text())
    }
}

// ====================================================================================================================== router
struct Rx {
    write: Regex,
    note: Regex,
    url: Regex,
    fetch_kw: Regex,
    list: Regex,
    grep: Regex,
    read_kw: Regex,
    vision_kw: Regex,
    audio_kw: Regex,
    devour_kw: Regex,
    path: Regex,
    datetime: Regex,
    search: Regex,
    lead: Regex,
    sqrt: Regex,
    pct: Regex,
    words: Vec<(Regex, &'static str)>,
    math_cands: Regex,
    has_digit: Regex,
    has_op: Regex,
}

fn rx() -> &'static Rx {
    static R: OnceLock<Rx> = OnceLock::new();
    R.get_or_init(|| {
        let re = |p: &str| Regex::new(p).unwrap_or_else(|e| panic!("bad built-in regex {p}: {e}"));
        let words = [
            (r"\bto the power of\b", "**"),
            (r"\bmultiplied by\b", "*"),
            (r"\bdivided by\b", "/"),
            (r"\bmodulo\b|\bmod\b", "%"),
            (r"\bplus\b", "+"),
            (r"\bminus\b", "-"),
            (r"\btimes\b", "*"),
            (r"\bover\b", "/"),
            (r"\bsquared\b", "**2"),
            (r"\bcubed\b", "**3"),
        ];
        Rx {
            write: re(r#"(?is)^(?:please\s+)?(?:write|save|put)\s+(?:the text\s+)?["'“](.+?)["'”]\s+(?:to|into|in)\s+(?:a\s+)?(?:file\s+)?(?:called\s+|named\s+)?["']?([\w\-./]+\.\w+)["']?\s*\.?$"#),
            note: re(r"(?is)^(?:please\s+)?(?:remember|note|save|store|keep in mind)(?:\s+that|:)?\s+(.+)$"),
            url: re(r#"https?://[^\s"'<>)]+"#),
            fetch_kw: re(r"\b(fetch|read|open|get|summari[sz]e|load|visit|download)\b"),
            list: re(r"\b(list|show|what)\b.*\b(files|folders?|directory|directories)\b|^ls\b"),
            grep: re(r#"(?i)^(?:please\s+)?(?:grep|find|search for|look for)\s+["'“]?(.+?)["'”]?\s+in\s+(?:the\s+)?(?:files?|folder|directory|code|agent folder)\s*\??$"#),
            read_kw: re(r"\b(read|open|show|cat|print|display|contents? of|what(?:'s| is) in)\b"),
            vision_kw: re(r"\b(describe|inspect|ocr|vision|detect|identify|what(?:'s| is) in)\b.*\b(image|photo|picture|png|bmp|ppm)\b|\.(?:png|bmp|ppm)\b"),
            audio_kw: re(r"\b(transcribe|stt|whistle|listen|audio|speech)\b.*\b(wav|audio|recording|sound|file)\b|\.wav\b"),
            devour_kw: re(r"^(?:please\s+)?(?:devour|ingest)\s+(.+)$"),
            path: re(r"(?:[A-Za-z]:[/\\])?[\w\-./\\]+\.[A-Za-z0-9]{1,6}\b"),
            datetime: re(r"^(?:what|which)?\s*(?:is\s+)?(?:the\s+)?(?:current\s+)?(?:date|time)\b|what time is it|what day is it"),
            search: re(r"(?is)^(?:please\s+)?(?:search(?: for| my notes for)?|look up|recall|what do (?:my )?notes (?:say|have) (?:about|on)|what do you (?:know|remember) about|find)\s+(.+?)\s*\??$"),
            lead: re(r"(?i)^(?:please\s+)?(?:what(?:'s| is| are)?|calculate|compute|evaluate|solve|work out|how much is|tell me)\s+"),
            sqrt: re(r"^(?:the\s+)?square root of\s+([\d.]+)$"),
            pct: re(r"^([\d.]+)\s*(?:%|percent)\s+of\s+([\d.]+)$"),
            words: words.iter().map(|(p, r)| (re(p), *r)).collect(),
            math_cands: re(r"(?:sqrt|sin|cos|tan|log|exp|abs|round|min|max|floor|ceil|pi|[\d.]|[+\-*/%^()]|\s)+"),
            has_digit: re(r"\d"),
            has_op: re(r"[+\-*/%^]|sqrt|sin|cos|tan|log|exp|abs|round|min|max|floor|ceil"),
        }
    })
}

fn extract_math(task: &str) -> Option<String> {
    let r = rx();
    let s0 = py_strip(task)
        .trim_end_matches(['?', '.', '!', ' '])
        .to_lowercase();
    let s = r.lead.replace(&s0, "").to_string();
    if let Some(m) = r.sqrt.captures(&s) {
        return Some(format!("sqrt({})", &m[1]));
    }
    if let Some(m) = r.pct.captures(&s) {
        return Some(format!("{}*{}/100", &m[2], &m[1]));
    }
    let mut s = s;
    for (re, rep) in &r.words {
        s = re.replace_all(&s, *rep).to_string();
    }
    let s = py_strip(&s.replace([',', '='], "")).to_string();
    let mut cands: Vec<String> = vec![s.clone()];
    cands.extend(
        r.math_cands
            .find_iter(&s)
            .map(|m| py_strip(m.as_str()).to_string()),
    );
    let mut uniq: Vec<String> = Vec::new();
    for c in cands {
        if !uniq.contains(&c) {
            uniq.push(c);
        }
    }
    uniq.sort_by_key(|c| std::cmp::Reverse(c.chars().count())); // longest first (stable)
    uniq.into_iter()
        .find(|c| r.has_digit.is_match(c) && r.has_op.is_match(c) && safe_eval(c).is_ok())
}

/// Pattern-based controller: pick ONE tool for the request, then answer from its result. Honest scope: it recognises the request shapes below and
/// nothing else; anything it does not recognise falls through to a memory search.
#[derive(Default)]
pub struct RouterBrain;

impl RouterBrain {
    pub fn new() -> RouterBrain {
        RouterBrain
    }

    fn choose(&self, task: &str, names: &[String]) -> Option<(String, Value)> {
        let r = rx();
        let t = py_strip(task);
        let low = t.to_lowercase();
        let pick = |name: &str, args: Value| -> Option<(String, Value)> {
            if names.iter().any(|n| n == name) {
                Some((name.to_string(), args))
            } else {
                None
            }
        };
        // a file write is checked before a note: `save "x" into a.txt` is a write, `save that x` is a note
        if let Some(m) = r.write.captures(t) {
            return pick("write_file", json!({"path": &m[2], "content": &m[1]}));
        }
        if let Some(m) = r.note.captures(t) {
            if !(low.starts_with("remember when") || low.starts_with("remember how")) {
                return pick("note_add", json!({"text": py_strip(&m[1])}));
            }
        }
        if let Some(u) = r.url.find(t) {
            if r.fetch_kw.is_match(&low) {
                return pick(
                    "fetch_url",
                    json!({"url": u.as_str().trim_end_matches(['.', ',', ';'])}),
                );
            }
        }
        if r.list.is_match(&low) {
            return pick("list_dir", json!({}));
        }
        if let Some(m) = r.devour_kw.captures(t) {
            let p = py_strip(&m[1]).trim_matches(['"', '\'']).to_string();
            if !p.is_empty() {
                return pick("devour", json!({"path": p}));
            }
        }
        if r.audio_kw.is_match(&low) {
            if let Some(pm) = r.path.find(t) {
                return pick("audio_transcribe", json!({"path": pm.as_str()}));
            }
        }
        if r.vision_kw.is_match(&low) {
            if let Some(pm) = r.path.find(t) {
                return pick("vision_describe", json!({"path": pm.as_str()}));
            }
        }
        if let Some(m) = r.grep.captures(t) {
            return pick("grep", json!({"text": &m[1]}));
        }
        if r.read_kw.is_match(&low) {
            for pm in r.path.find_iter(t) {
                let p = pm.as_str();
                let at = t.find(p).unwrap_or(0);
                if !t[..at].ends_with("://") {
                    return pick("read_file", json!({"path": p}));
                }
            }
        }
        if let Some(expr) = extract_math(t) {
            return pick("calc", json!({"expression": expr}));
        }
        if r.datetime.is_match(&low) {
            return pick("now", json!({}));
        }
        let query = match r.search.captures(t) {
            Some(m) => m[1].to_string(),
            None => t.to_string(),
        };
        pick("search", json!({"query": take_chars(&query, 300)}))
    }

    /// The answer, from the last observation.
    fn answer(&self, steps: &[Msg]) -> String {
        let obs = &steps[steps.len() - 1].content;
        let call = if steps.len() >= 2 {
            steps[steps.len() - 2].content.as_str()
        } else {
            ""
        };
        let ok = obs.starts_with("OBSERVATION: ");
        let body: &str = if ok {
            &obs["OBSERVATION: ".len()..]
        } else if let Some(b) = obs.strip_prefix("ERROR: ") {
            b
        } else {
            obs
        };
        if !ok {
            return render_final(&format!("I could not do that: {}", take_chars(body, 300)));
        }
        if call.contains("\"tool\":\"note_add\"") {
            return render_final(&format!("Noted. {body}"));
        }
        if call.contains("\"tool\":\"write_file\"") {
            return render_final(&format!("Done: {body}"));
        }
        if call.contains("\"tool\":\"search\"") && py_strip(body) == "no results" {
            return render_final("I do not have anything about that.");
        }
        render_final(&take_chars(body, 500))
    }
}

impl Brain for RouterBrain {
    fn name(&self) -> String {
        "router".into()
    }

    fn next(
        &mut self,
        _system: &str,
        turns: &[Msg],
        tools: &ToolRegistry,
        pinned: usize,
    ) -> Result<String> {
        let pinned = pinned.max(1).min(turns.len().max(1));
        let task = turns
            .get(pinned - 1)
            .map(|t| t.content.as_str())
            .unwrap_or("");
        let steps = if turns.len() > pinned {
            &turns[pinned..]
        } else {
            &[][..]
        };
        if !steps.is_empty() {
            return Ok(self.answer(steps));
        }
        match self.choose(task, &tools.names()) {
            None => Ok(render_final("I do not have a tool for that.")),
            Some((name, args)) => render_call(tools, &name, &args).map_err(|e| anyhow!(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_extraction() {
        assert_eq!(extract_math("what is 17*23?").as_deref(), Some("17*23"));
        assert_eq!(
            extract_math("What's 15 percent of 80?").as_deref(),
            Some("80*15/100")
        );
        assert_eq!(
            extract_math("calculate 12 plus 30").as_deref(),
            Some("12 + 30")
        );
        assert_eq!(
            extract_math("square root of 81").as_deref(),
            Some("sqrt(81)")
        );
        assert_eq!(
            extract_math("what is 2 to the power of 8").as_deref(),
            Some("2 ** 8")
        );
        assert_eq!(extract_math("tell me a joke"), None);
    }
}
