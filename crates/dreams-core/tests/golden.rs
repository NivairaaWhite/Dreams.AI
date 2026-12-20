//! Parity tests: every expected value in `fixtures/` was produced by the ORIGINAL Python implementation (tools/gen_golden.py).
//! If these pass, the Rust port tokenizes, trains and decodes like the code it replaces.

use dreams_core::generate::{forward_cached, KvCache};
use dreams_core::model::{Batch, Model};
use dreams_core::optim::{cosine_lr, AdamW};
use dreams_core::tokenizer::{pretokenize, ChatTemplate, Msg, TemplateCfg, Tokenizer};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn fx(name: &str) -> Value {
    let p = fixtures().join(name);
    let s =
        std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {}: {e}", p.display()));
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("bad JSON in {}: {e}", p.display()))
}

fn close(a: f64, b: f64, rel: f64, abs: f64) -> bool {
    (a - b).abs() <= abs + rel * a.abs().max(b.abs())
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

// ------------------------------------------------------------------------------------------------ tokenizer

#[test]
fn pretokenizer_matches_the_original_regex() {
    for case in fx("pretok_cases.json").as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let want: Vec<&str> = case["pieces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(pretokenize(text), want, "pre-tokenising {text:?}");
    }
}

#[test]
fn encodes_exactly_like_the_python_tokenizer() {
    let tok = Tokenizer::load(&fixtures().join("tokenizer.json")).unwrap();
    let cases = fx("tok_cases.json");
    assert_eq!(
        tok.vocab_size() as u64,
        cases["vocab_size"].as_u64().unwrap()
    );
    for c in cases["cases"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let ids = tok.encode(text);
        assert_eq!(ids, u32s(&c["ids"]), "encoding {text:?}");
        assert_eq!(
            tok.decode(&ids, true),
            c["roundtrip"].as_str().unwrap(),
            "decoding {text:?}"
        );
    }
}

#[test]
fn bpe_training_learns_the_same_merges_as_python() {
    let cases = fx("tok_cases.json");
    let corpus: Vec<String> = cases["corpus"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let specials: Vec<String> = cases["specials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let vocab = cases["vocab_size"].as_u64().unwrap() as usize;
    let tok = Tokenizer::train(corpus.iter(), vocab, &specials, 2, 64, &mut |_, _| {}).unwrap();
    let want: Vec<(u32, u32)> = cases["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| (m[0].as_u64().unwrap() as u32, m[1].as_u64().unwrap() as u32))
        .collect();
    assert_eq!(tok.merges.len(), want.len(), "number of merges");
    for (i, (got, exp)) in tok.merges.iter().zip(&want).enumerate() {
        assert_eq!(got, exp, "merge #{i}");
    }
}

#[test]
fn chat_template_matches_python() {
    let tok = Arc::new(Tokenizer::load(&fixtures().join("tokenizer.json")).unwrap());
    let tpl = ChatTemplate::new(tok, &TemplateCfg::default()).unwrap();
    let cases = fx("template_cases.json");
    let ids = &cases["template_ids"];
    assert_eq!(
        (tpl.sys_id, tpl.user_id, tpl.asst_id, tpl.end_id, tpl.pad_id),
        (
            ids["sys"].as_u64().unwrap() as u32,
            ids["user"].as_u64().unwrap() as u32,
            ids["asst"].as_u64().unwrap() as u32,
            ids["end"].as_u64().unwrap() as u32,
            ids["pad"].as_u64().unwrap() as u32
        )
    );
    let msgs = |v: &Value| -> Vec<Msg> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|t| Msg::new(t["role"].as_str().unwrap(), t["content"].as_str().unwrap()))
            .collect()
    };
    for c in cases["prompt"].as_array().unwrap() {
        let system = c["system"].as_str();
        let got = tpl.prompt_ids(
            system,
            &msgs(&c["turns"]),
            c["max_len"].as_u64().unwrap() as usize,
        );
        assert_eq!(
            got,
            u32s(&c["ids"]),
            "prompt_ids(system={system:?}, max_len={})",
            c["max_len"]
        );
    }
    for c in cases["chunk"].as_array().unwrap() {
        let got = tpl.chunk_chat(
            c["system"].as_str(),
            &msgs(&c["turns"]),
            c["max_len"].as_u64().unwrap() as usize,
        );
        let want = c["windows"].as_array().unwrap();
        assert_eq!(
            got.len(),
            want.len(),
            "number of windows for max_len {}",
            c["max_len"]
        );
        for (i, ((gi, gm), w)) in got.iter().zip(want).enumerate() {
            assert_eq!(gi, &u32s(&w["ids"]), "window {i} ids");
            let wm: Vec<u8> = w["mask"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(gm, &wm, "window {i} mask");
        }
    }
    let t = &cases["text"];
    let got = tpl.encode_text(
        t["text"].as_str().unwrap(),
        t["max_len"].as_u64().unwrap() as usize,
    );
    let want = t["windows"].as_array().unwrap();
    assert_eq!(got.len(), want.len());
    for ((gi, gm), w) in got.iter().zip(want) {
        assert_eq!(gi, &u32s(&w["ids"]));
        assert!(gm.iter().all(|&m| m == 1));
    }
}

// ------------------------------------------------------------------------------------------------ model

fn check_model(name: &str) {
    let g = fx(&format!("{name}.json"));
    let (model, _) = Model::load(&fixtures().join(format!("{name}.npz"))).unwrap();
    let cfg = &g["config"];
    assert_eq!(model.cfg.vocab as u64, cfg["vocab"].as_u64().unwrap());
    assert_eq!(
        model.cfg.n_experts as u64,
        cfg["n_experts"].as_u64().unwrap()
    );
    assert_eq!(
        model.num_params() as u64,
        g["n_params"].as_u64().unwrap(),
        "parameter count"
    );

    let b = &g["batch"];
    let batch = Batch {
        b: b["B"].as_u64().unwrap() as usize,
        t: b["T"].as_u64().unwrap() as usize,
        ids: u32s(&b["ids"]),
        tgt: u32s(&b["tgt"]),
        w: f64s(&b["w"]).iter().map(|&x| x as f32).collect(),
        pos: u32s(&b["pos"]),
        seg: u32s(&b["seg"]),
    };
    let (loss, grads, info) = model.loss_and_grads(&batch, 0.0, None).unwrap();
    let want_loss = g["loss"].as_f64().unwrap();
    assert!(
        close(loss, want_loss, 2e-4, 1e-4),
        "{name}: loss {loss} vs python {want_loss}"
    );
    assert!(
        close(info.nll_sum, g["nll_sum"].as_f64().unwrap(), 2e-4, 1e-4),
        "{name}: nll_sum"
    );
    assert_eq!(info.n as u64, g["n"].as_u64().unwrap());
    let (nll, n) = model.eval_nll(&batch).unwrap();
    assert!(
        close(nll, g["eval_nll"].as_f64().unwrap(), 2e-4, 1e-4),
        "{name}: eval_nll"
    );
    assert_eq!(n as u64, g["eval_n"].as_u64().unwrap());

    // gradients: per-parameter sum, sum of squares and the first values
    let gs = g["grads"].as_object().unwrap();
    assert_eq!(gs.len(), model.names.len(), "gradient count");
    for (pi, pname) in model.names.iter().enumerate() {
        let want = &gs[pname];
        let ws = want["sum"].as_f64().unwrap();
        let wss = want["sumsq"].as_f64().unwrap();
        let got = &grads[pi];
        let sum: f64 = got.iter().map(|&x| x as f64).sum();
        let sumsq: f64 = got.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let scale = wss.sqrt();
        assert!(
            close(sumsq, wss, 5e-3, 1e-7),
            "{name}/{pname}: sum of squares {sumsq} vs {wss}"
        );
        assert!(
            close(sum, ws, 5e-3, 2e-3 * scale + 1e-6),
            "{name}/{pname}: sum {sum} vs {ws}"
        );
        for (j, h) in f64s(&want["head"]).iter().enumerate() {
            assert!(
                close(got[j] as f64, *h, 5e-3, 1e-3 * scale + 1e-6),
                "{name}/{pname}[{j}]: {} vs {h}",
                got[j]
            );
        }
    }

    // cached inference: all at once and in two pieces must both match Python
    let prompt = u32s(&g["prompt"]);
    let mut c1 = KvCache::new(&model.cfg);
    let full = forward_cached(&model, &mut c1, &prompt).unwrap();
    let want_full = f64s(&g["logits_full"]);
    let mut c2 = KvCache::new(&model.cfg);
    forward_cached(&model, &mut c2, &prompt[..5]).unwrap();
    let part = forward_cached(&model, &mut c2, &prompt[5..]).unwrap();
    let want_part = f64s(&g["logits_incremental"]);
    assert_eq!(full.len(), want_full.len());
    for i in 0..full.len() {
        assert!(
            close(full[i] as f64, want_full[i], 2e-3, 2e-3),
            "{name}: logits_full[{i}] {} vs {}",
            full[i],
            want_full[i]
        );
        assert!(
            close(part[i] as f64, want_part[i], 2e-3, 2e-3),
            "{name}: logits_incremental[{i}] {} vs {}",
            part[i],
            want_part[i]
        );
    }
}

#[test]
fn tiny_tied_model_matches_python() {
    check_model("model_tiny");
}

#[test]
fn untied_model_matches_python() {
    check_model("model_untied");
}

#[test]
fn moe_model_matches_python() {
    check_model("model_moe");
}

// ------------------------------------------------------------------------------------------------ optimiser

#[test]
fn adamw_and_schedule_match_python() {
    let g = fx("optim.json");
    let shapes_obj = g["shapes"].as_object().unwrap();
    let names: Vec<String> = vec!["w".to_string(), "b".to_string()];
    let shapes: Vec<Vec<usize>> = names
        .iter()
        .map(|n| {
            shapes_obj[n]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect()
        })
        .collect();
    let mut params: Vec<Vec<f32>> = names
        .iter()
        .map(|n| f64s(&g["initial"][n]).iter().map(|&x| x as f32).collect())
        .collect();
    let mut opt = AdamW::new(&shapes, 0.9, 0.95, 1e-8, 0.1);
    for (i, s) in g["steps"].as_array().unwrap().iter().enumerate() {
        let grads: Vec<Vec<f32>> = names
            .iter()
            .map(|n| f64s(&s["grads"][n]).iter().map(|&x| x as f32).collect())
            .collect();
        let clip = s["clip"].as_f64();
        let info = opt.step(&mut params, &grads, s["lr"].as_f64().unwrap(), clip);
        assert!(
            close(info.grad_norm, s["grad_norm"].as_f64().unwrap(), 1e-4, 1e-6),
            "step {i}: grad norm"
        );
        for (k, n) in names.iter().enumerate() {
            let want = f64s(&s["params"][n]);
            for (j, w) in want.iter().enumerate() {
                assert!(
                    close(params[k][j] as f64, *w, 1e-4, 1e-6),
                    "step {i}: {n}[{j}] {} vs {w}",
                    params[k][j]
                );
            }
        }
    }
    for c in g["schedule"].as_array().unwrap() {
        let got = cosine_lr(
            c["peak"].as_f64().unwrap(),
            c["min_ratio"].as_f64().unwrap(),
            c["warmup"].as_u64().unwrap() as usize,
            c["step"].as_u64().unwrap() as usize,
            c["frac"].as_f64().unwrap(),
        );
        assert!(
            close(got, c["lr"].as_f64().unwrap(), 1e-9, 1e-12),
            "schedule {c}"
        );
    }
}
