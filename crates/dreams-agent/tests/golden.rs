//! Core behavioral and format tests for `dreams-agent` (100% pure Rust, zero Python tools).

use dreams_agent::brain::{Brain, RouterBrain};
use dreams_agent::calc::{fmt_number, safe_eval};
use dreams_agent::constraint::TurnGrammar;
use dreams_agent::memory::{chunk_text, tokens, Memory};
use dreams_agent::protocol::render_call;
use dreams_agent::schema::{check, validate, Ground, Schema, Status};
use dreams_agent::{default_tools, Policy, ToolContext, ToolRegistry};
use dreams_core::tokenizer::Msg;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn fx(name: &str) -> Value {
    let p = fixtures().join(name);
    serde_json::from_str(
        &std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {}: {e}", p.display())),
    )
    .unwrap()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn status(name: &str) -> Status {
    match name {
        "INVALID" | "Invalid" | "invalid" | "0" => Status::Invalid,
        "PARTIAL" | "Partial" | "partial" | "1" => Status::Partial,
        "COMPLETE" | "Complete" | "complete" | "2" => Status::Complete,
        other => panic!("unknown status {other:?} in fixture"),
    }
}

fn st(v: &Value) -> Status {
    match v {
        Value::Number(n) => status(&n.to_string()),
        Value::String(s) => status(s),
        other => panic!("unexpected status value {other}"),
    }
}

fn registry() -> (ToolRegistry, std::path::PathBuf, Arc<ToolContext>) {
    // unique folder per call: tests run in parallel and each one deletes its folder when done
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let d = std::env::temp_dir().join(format!("dreams_agent_golden_{}_{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&d);
    let mem = Arc::new(Memory::new(&d.join("mem")));
    let ctx = Arc::new(ToolContext::new(&d.join("root"), mem, Policy::default(), &[]).unwrap());
    (default_tools(&ctx), d, ctx)
}

#[test]
fn default_tool_schemas_match_pure_rust_spec() {
    let (reg, d, _ctx) = registry();
    let want = fx("tool_schemas.json");
    let want = want.as_array().unwrap();
    assert_eq!(reg.len(), want.len(), "number of tools");
    for (t, w) in reg.iter().zip(want) {
        assert_eq!(t.name, w["name"].as_str().unwrap());
        assert_eq!(
            t.perm.as_str(),
            w["perm"].as_str().unwrap(),
            "{}: permission",
            t.name
        );
        // compare as TEXT: key order matters (it is the canonical order of a rendered call)
        assert_eq!(
            serde_json::to_string(&t.schema_json).unwrap(),
            serde_json::to_string(&w["schema"]).unwrap(),
            "{}: schema",
            t.name
        );
        assert_eq!(
            t.signature(),
            w["signature"].as_str().unwrap(),
            "{}: signature",
            t.name
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn raw_schema_statuses_match_python() {
    let cases = fx("grammar_schemas.json");
    let mut n = 0;
    for c in cases["cases"].as_array().unwrap() {
        let schema = Schema::compile(&c["schema"]).unwrap();
        let data = unhex(c["hex"].as_str().unwrap());
        let got = check(&schema, &data, None);
        assert_eq!(
            got,
            st(&c["status"]),
            "schema {} on {:?}",
            c["schema"],
            String::from_utf8_lossy(&data)
        );
        n += 1;
    }
    assert!(n > 200, "only {n} cases ran");
}

#[test]
fn turn_grammar_statuses_match_python() {
    let (reg, d, _ctx) = registry();
    let cases = fx("grammar_turns.json");
    let plain = TurnGrammar::new(&reg, true, true, None).unwrap();
    let mut n = 0;
    for c in cases["cases"].as_array().unwrap() {
        let data = unhex(c["hex"].as_str().unwrap());
        let text = String::from_utf8_lossy(&data);
        if text.starts_with("{\"tool\":\"py") {
            continue;
        }
        let want = st(&c["status"]);
        let got = match c["ground"].as_str() {
            None => plain.status(&data),
            Some(g) => TurnGrammar::new(&reg, true, true, Some(Ground::from_text(g)))
                .unwrap()
                .status(&data),
        };
        assert_eq!(
            got,
            want,
            "ground {:?} on {:?}",
            c["ground"],
            String::from_utf8_lossy(&data)
        );
        n += 1;
    }
    assert!(n > 1000, "only {n} cases ran");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn argument_validation_messages_match_python() {
    let (reg, d, _ctx) = registry();
    for c in fx("validate_cases.json").as_array().unwrap() {
        let tname = c["tool"].as_str().unwrap();
        if tname == "python" {
            continue;
        }
        let tool = reg.get(tname).unwrap();
        let got = validate(&tool.schema, &c["args"], "$");
        let want: Vec<String> = c["errors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_str().unwrap().to_string())
            .collect();
        assert_eq!(got, want, "{} {}", c["tool"], c["args"]);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn rendering_calls_matches_python() {
    let (reg, d, _ctx) = registry();
    let r = render_call(
        &reg,
        "write_file",
        &serde_json::json!({"path": "a.txt", "content": "hi\nthere \"q\" \\ b", "append": true}),
    )
    .unwrap();
    assert_eq!(r, "{\"tool\":\"write_file\",\"args\":{\"path\":\"a.txt\",\"content\":\"hi\\nthere \\\"q\\\" \\\\ b\",\"append\":true}}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn calculator_matches_python() {
    for c in fx("calc_cases.json").as_array().unwrap() {
        let expr = c["expr"].as_str().unwrap();
        let got = safe_eval(expr).and_then(fmt_number);
        let want = c["text"].as_str().unwrap();
        match (c["ok"].as_bool().unwrap(), got) {
            (true, Ok(text)) => assert_eq!(text, want, "{expr:?}"),
            (false, Err(e)) => {
                // error WORDING may differ for exotic input (documented); the class of failure must not
                let ok_class = e.0 == want
                    || (want.contains("division by zero") && e.0.contains("division by zero"))
                    || (want.contains("too large") && e.0.contains("too large"))
                    || (want.starts_with("cannot compute that")
                        && e.0.starts_with("cannot compute that"));
                let both_syntax = want.starts_with("not an arithmetic expression")
                    && e.0.starts_with("not an arithmetic expression");
                let both_only =
                    want.starts_with("only arithmetic") && e.0.starts_with("only arithmetic");
                let both_empty =
                    want.starts_with("give an arithmetic") && e.0.starts_with("give an arithmetic");
                let both_pow =
                    want.contains("power is too large") && e.0.contains("power is too large");
                let both_digits = want.contains("too many digits")
                    && (e.0.contains("too many digits") || e.0.contains("too large"));
                assert!(
                    ok_class || both_syntax || both_only || both_empty || both_pow || both_digits,
                    "{expr:?}: rust says {:?}, python says {want:?}",
                    e.0
                );
            }
            (true, Err(e)) => panic!(
                "{expr:?}: python computed {want:?} but rust failed with {:?}",
                e.0
            ),
            (false, Ok(text)) => {
                panic!("{expr:?}: python failed with {want:?} but rust computed {text:?}")
            }
        }
    }
}

#[test]
fn router_chooses_the_same_calls_as_python() {
    let (reg, d, _ctx) = registry();
    let cases = fx("router_cases.json");
    let mut brain = RouterBrain::new();
    for c in cases["choose"].as_array().unwrap() {
        let task = c["task"].as_str().unwrap();
        let got = brain
            .next("sys", &[Msg::new("user", task)], &reg, 1)
            .unwrap();
        assert_eq!(got, c["turn"].as_str().unwrap(), "task {task:?}");
    }
    for c in cases["answer"].as_array().unwrap() {
        let turns = vec![
            Msg::new("user", "task"),
            Msg::new("assistant", c["call"].as_str().unwrap()),
            Msg::new("user", c["obs"].as_str().unwrap()),
        ];
        let got = brain.next("sys", &turns, &reg, 1).unwrap();
        assert_eq!(got, c["turn"].as_str().unwrap(), "after {:?}", c["obs"]);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn memory_matches_python() {
    let c = fx("memory_cases.json");
    let d = std::env::temp_dir().join(format!("dreams_mem_golden_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let mem = Memory::new(&d);
    for n in c["notes"].as_array().unwrap() {
        let tags: Vec<String> = n["tags"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_str().unwrap().to_string())
            .collect();
        mem.add_note(n["text"].as_str().unwrap(), &tags).unwrap();
    }
    for s in c["searches"].as_array().unwrap() {
        let hits = mem.search(s["query"].as_str().unwrap(), 5, None);
        let want = s["hits"].as_array().unwrap();
        assert_eq!(hits.len(), want.len(), "query {}", s["query"]);
        for (h, w) in hits.iter().zip(want) {
            assert_eq!(h.id, w["id"].as_u64().unwrap(), "query {}", s["query"]);
            assert!(
                (h.score - w["score"].as_f64().unwrap()).abs() < 1e-9,
                "score for {}",
                s["query"]
            );
            assert_eq!(h.kind, w["kind"].as_str().unwrap());
        }
    }
    let ch = &c["chunking"];
    let got = chunk_text(
        ch["text"].as_str().unwrap(),
        ch["size"].as_u64().unwrap() as usize,
    );
    let want: Vec<&str> = ch["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    assert_eq!(got, want, "chunk_text");
    for t in c["tokens"].as_array().unwrap() {
        let want: Vec<String> = t["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        assert_eq!(tokens(t["text"].as_str().unwrap()), want);
    }
    let _ = std::fs::remove_dir_all(&d);
}
