//! Pure-Rust HTTP server + embedded Studio UI (blocking I/O, thread-per-request, auth-free by default).
//!
//! Endpoints:
//! - `GET  /`                     Embedded responsive Studio UI (Chat, Agents, Live Camera Mirage Vision & Whistle, Devour/Train/Weights)
//! - `GET  /api/health`           `{"ok":true}`
//! - `GET  /api/status`           Live model, unified Cactus Needle/Mirage/Whistle status, TurboQuant config
//! - `GET  /api/metrics`          Live system RAM, 5 GB disk cap usage, and categorized `data/devoured/` stats
//! - `POST /api/chat`             Sessioned chat with true LRU eviction
//! - `POST /api/agent`            Unrestricted pure-Rust agent execution
//! - `POST /api/extract`          Grammar-constrained JSON extraction
//! - `POST /api/vision`           Mirage Vision accepting base64/data-URL frames OR file paths
//! - `POST /api/audio`            Whistle STT accepting base64/data-URL WAV OR file paths
//! - `POST /api/cactus/complete`  Direct Cactus Needle prompt completion
//! - `POST /api/devour`           Unrestricted categorized devour
//! - `POST /api/train/start`      Launch training asynchronously
//! - `POST /api/train/stop`       Trigger graceful shutdown of active training
//! - `GET  /api/train/logs`       Recent training log events
//! - `POST /api/grow`             Net2Net model growth
//! - `GET  /api/weights/inspect`  Tensor statistics report
//! - `POST /api/weights/prune`    Magnitude pruning + promote
//! - `POST /api/weights/edit`     Manual scale/set/ctx/RoPE intervention + promote
//! - `POST /api/config`           Live engine backend (`auto`/`local`/`needle`) + TurboQuant (`kv_bits`/`kv_strategy`) update
//! - `GET  /v1/models`            OpenAI-compatible models list
//! - `POST /v1/chat/completions`  OpenAI-compatible chat completions (streaming SSE + non-streaming)

use crate::engine::{ChatSession, Engine, ReplyOpts};
use crate::train::{grow_live, system_ram_mb, train, TrainOpts};
use anyhow::{anyhow, bail, Result};
use dreams_agent::constraint::SchemaConstraint;
use dreams_agent::schema::{validate, Ground, Schema};
use dreams_agent::{Agent, AgentConfig, LocalBrain, LocalLm, Policy, RouterBrain, ToolContext};
use dreams_core::generate::{Generator, SampleParams};
use dreams_core::model::Model;
use dreams_core::rng::Rng;
use dreams_core::surgery;
use dreams_core::tokenizer::Msg;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

#[derive(Clone, Debug)]
pub struct ServeOpts {
    pub host: String,
    pub port: u16,
    pub token: Option<String>,
    pub max_body: usize,
    pub cors_origins: Vec<String>,
}

pub fn is_loopback(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

fn random_token() -> String {
    let mut r = Rng::from_entropy();
    format!("{:016x}{:016x}", r.next_u64(), r.next_u64())
}

/// Options from configuration (+ CLI overrides). Auth is disabled by default so localhost and `--lan` work directly.
pub fn options(engine: &Engine, host: Option<&str>, port: Option<u16>, lan: bool) -> Result<ServeOpts> {
    let cfg = &engine.cfg;
    let host = host.map(|h| h.to_string()).unwrap_or_else(|| if lan { "0.0.0.0".to_string() } else { cfg.str("server.host", "127.0.0.1") });
    let token = if cfg.bool("server.require_token", false) {
        Some(match cfg.raw("server.token").and_then(|v| v.as_str()) {
            Some(t) if !t.is_empty() => t.to_string(),
            _ => random_token(),
        })
    } else {
        None
    };
    Ok(ServeOpts {
        host,
        port: port.unwrap_or_else(|| cfg.usize("server.port", 8787) as u16),
        token,
        max_body: (cfg.f64("server.max_body_mb", 64.0) * 1_048_576.0) as usize,
        cors_origins: cfg.list("server.cors_origins"),
    })
}

pub fn bind(host: &str, port: u16) -> Result<Server> {
    Server::http((host, port)).map_err(|e| anyhow!("cannot listen on {host}:{port}: {e}"))
}

struct State {
    engine: Arc<Engine>,
    opts: ServeOpts,
    sessions: Mutex<VecDeque<(String, Arc<Mutex<ChatSession>>)>>,
    active: AtomicUsize,
    train_running: Arc<AtomicBool>,
    train_stop: Arc<AtomicBool>,
}

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).expect("valid header")
}

fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut diff = (a.len() ^ b.len()) as u8;
    for i in 0..a.len().max(b.len()) {
        diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(1);
    }
    diff == 0
}

fn header_value(req: &Request, name: &'static str) -> Option<String> {
    req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.to_string())
}

fn cors(st: &State, req: &Request) -> Vec<Header> {
    match header_value(req, "Origin") {
        Some(o) if st.opts.cors_origins.is_empty() || st.opts.cors_origins.iter().any(|x| x == &o || x == "*") => vec![
            header("Access-Control-Allow-Origin", &o),
            header("Vary", "Origin"),
            header("Access-Control-Allow-Headers", "Authorization, Content-Type"),
            header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
        ],
        _ => Vec::new(),
    }
}

fn send(st: &State, req: Request, status: u16, content_type: &str, body: Vec<u8>) {
    let mut resp = Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_header(header("Content-Type", content_type))
        .with_header(header("X-Content-Type-Options", "nosniff"));
    for h in cors(st, &req) {
        resp.add_header(h);
    }
    let _ = req.respond(resp);
}

fn send_json(st: &State, req: Request, status: u16, v: &Value) {
    send(st, req, status, "application/json", serde_json::to_vec(v).unwrap_or_default());
}

fn error_json(st: &State, req: Request, status: u16, msg: &str) {
    send_json(st, req, status, &json!({"error": {"message": msg, "code": status}}));
}

fn authorised(st: &State, req: &Request) -> bool {
    let Some(tok) = &st.opts.token else { return true };
    header_value(req, "Authorization").and_then(|v| v.strip_prefix("Bearer ").map(|t| ct_eq(t.trim(), tok))).unwrap_or(false)
}

fn read_body(st: &State, req: &mut Request) -> std::result::Result<Value, (u16, String)> {
    if req.body_length().is_some_and(|n| n > st.opts.max_body) {
        return Err((413, "request body too large".into()));
    }
    let mut buf = Vec::new();
    req.as_reader().take(st.opts.max_body as u64 + 1).read_to_end(&mut buf).map_err(|e| (400u16, format!("could not read the body: {e}")))?;
    if buf.len() > st.opts.max_body {
        return Err((413, "request body too large".into()));
    }
    if buf.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice(&buf).map_err(|e| (400, format!("the body is not valid JSON: {e}")))
}

/// Pure-Rust base64 decoder (handles optional `data:...;base64,` URI prefix, standard or URL-safe alphabet, and whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let payload = input.trim().split_once("base64,").map(|(_, p)| p).unwrap_or(input.trim());
    let mut out = Vec::with_capacity(payload.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in payload.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => bail!("invalid base64 byte: {}", b as char),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// OpenAI-style `messages` -> (system, turns). Content may be a string or a list of `{type:"text",text}` parts.
pub fn split_messages(v: &Value) -> (Option<String>, Vec<Msg>) {
    let mut system: Option<String> = None;
    let mut turns = Vec::new();
    for m in v.as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
        let role = m["role"].as_str().unwrap_or("user");
        let content = match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"),
            _ => String::new(),
        };
        if content.trim().is_empty() {
            continue;
        }
        match role {
            "system" | "developer" => {
                if system.is_none() && turns.is_empty() {
                    system = Some(content);
                }
            }
            "assistant" => turns.push(Msg::new("assistant", &content)),
            _ => turns.push(Msg::new("user", &content)),
        }
    }
    (system, turns)
}

fn reply_opts(b: &Value) -> ReplyOpts {
    let stop: Vec<String> = match &b["stop"] {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
        _ => Vec::new(),
    };
    ReplyOpts {
        max_new: b["max_tokens"].as_u64().or_else(|| b["max_completion_tokens"].as_u64()).map(|x| x as usize),
        temperature: b["temperature"].as_f64(),
        top_p: b["top_p"].as_f64(),
        top_k: b["top_k"].as_u64().map(|x| x as usize),
        repetition_penalty: None,
        seed: b["seed"].as_u64(),
        stop,
    }
}

struct ChanReader {
    rx: mpsc::Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for ChanReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if self.pos < self.buf.len() {
                let n = out.len().min(self.buf.len() - self.pos);
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                return Ok(n);
            }
            match self.rx.recv() {
                Ok(chunk) => {
                    self.buf = chunk;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
    }
}

fn now_unix() -> u64 {
    dreams_agent::util::now_secs() as u64
}

fn completion_chunk(id: &str, model: &str, delta: Value, finish: Value) -> Value {
    json!({"id": id, "object": "chat.completion.chunk", "created": now_unix(), "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

fn budget_root(workspace: &std::path::Path) -> PathBuf {
    let s = workspace.to_string_lossy().to_ascii_lowercase();
    if s.contains("isolation") {
        workspace
            .ancestors()
            .find(|a| a.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case("isolation")))
            .unwrap_or(workspace)
            .to_path_buf()
    } else {
        workspace.to_path_buf()
    }
}

fn apply_request_engine_overrides(engine: &Engine, body: &Value) {
    if let Some(b) = body["backend"].as_str() {
        engine.set_backend(b);
    }
    if let Some(bits) = body["kv_bits"].as_u64() {
        let strat = body["kv_strategy"].as_str().unwrap_or("prod");
        engine.set_kv_override(bits as usize, strat);
    }
}

fn chat_completions(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let (system, turns) = split_messages(&body["messages"]);
    if turns.is_empty() {
        return error_json(st, req, 400, "messages must contain at least one non-empty user message");
    }
    let _ = st.engine.reload_if_changed();
    apply_request_engine_overrides(&st.engine, &body);
    if st.engine.status()["ready"].as_bool() != Some(true) {
        return error_json(st, req, 503, "no trained model or Needle engine ready yet: run `dreams chat train`");
    }
    let opts = reply_opts(&body);
    let model_name = body["model"].as_str().unwrap_or("dreams").to_string();
    let id = format!("chatcmpl-{:012x}", Rng::from_entropy().next_u64() & 0xFFFF_FFFF_FFFF);
    if body["stream"].as_bool() != Some(true) {
        let mut gen = Generator::with_kv_quant(st.engine.kv_quant());
        return match st.engine.reply(&mut gen, system.as_deref(), &turns, &opts, &mut |_| true) {
            Ok(info) => send_json(
                st,
                req,
                200,
                &json!({"id": id, "object": "chat.completion", "created": now_unix(), "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": info.text}, "finish_reason": info.finish}],
                    "usage": {"prompt_tokens": info.prompt_tokens, "completion_tokens": info.completion_tokens, "total_tokens": info.prompt_tokens + info.completion_tokens}}),
            ),
            Err(e) => error_json(st, req, 500, &format!("{e:#}")),
        };
    }
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let engine = st.engine.clone();
    std::thread::spawn(move || {
        let send_chunk = |v: Value| -> bool { tx.send(format!("data: {v}\n\n").into_bytes()).is_ok() };
        send_chunk(completion_chunk(&id, &model_name, json!({"role": "assistant", "content": ""}), Value::Null));
        let mut gen = Generator::with_kv_quant(engine.kv_quant());
        let r = engine.reply(&mut gen, system.as_deref(), &turns, &opts, &mut |piece| send_chunk(completion_chunk(&id, &model_name, json!({"content": piece}), Value::Null)));
        match r {
            Ok(info) => {
                send_chunk(completion_chunk(&id, &model_name, json!({}), json!(info.finish)));
            }
            Err(e) => {
                send_chunk(json!({"error": {"message": format!("{e:#}")}}));
            }
        }
        let _ = tx.send(b"data: [DONE]\n\n".to_vec());
    });
    let mut headers = vec![header("Content-Type", "text/event-stream"), header("Cache-Control", "no-cache"), header("X-Accel-Buffering", "no")];
    headers.extend(cors(st, &req));
    let resp = Response::new(StatusCode(200), headers, ChanReader { rx, buf: Vec::new(), pos: 0 }, None, None);
    let _ = req.respond(resp);
}

/// True LRU session cache (moves touched session to the back; evicts least-recently-used front entry beyond 64 sessions).
fn session_for(st: &State, id: Option<&str>) -> (String, Arc<Mutex<ChatSession>>) {
    let mut all = st.sessions.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(id) = id {
        if let Some(pos) = all.iter().position(|(k, _)| k == id) {
            let entry = all.remove(pos).expect("position in range");
            let cloned = entry.1.clone();
            all.push_back(entry);
            return (id.to_string(), cloned);
        }
    }
    let new_id = format!("{:012x}", Rng::from_entropy().next_u64() & 0xFFFF_FFFF_FFFF);
    let s = Arc::new(Mutex::new(ChatSession::new(&new_id, &st.engine)));
    all.push_back((new_id.clone(), s.clone()));
    while all.len() > 64 {
        all.pop_front();
    }
    (new_id, s)
}

fn api_chat(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(message) = body["message"].as_str().filter(|m| !m.trim().is_empty()) else { return error_json(st, req, 400, "give a non-empty \"message\"") };
    let _ = st.engine.reload_if_changed();
    apply_request_engine_overrides(&st.engine, &body);
    if st.engine.status()["ready"].as_bool() != Some(true) {
        return error_json(st, req, 503, "no trained model yet: run `dreams chat train`");
    }
    let (id, sess) = session_for(st, body["session"].as_str());
    let mut s = sess.lock().unwrap_or_else(|e| e.into_inner());
    if body["reset"].as_bool() == Some(true) {
        s.reset();
    }
    match s.say(&st.engine, message, &reply_opts(&body), &mut |_| true) {
        Ok(info) => send_json(st, req, 200, &json!({"reply": info.text, "session": id, "finish_reason": info.finish, "usage": {"prompt_tokens": info.prompt_tokens, "completion_tokens": info.completion_tokens}})),
        Err(e) => error_json(st, req, 500, &format!("{e:#}")),
    }
}

fn api_extract(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(text) = body["text"].as_str().filter(|t| !t.trim().is_empty()) else { return error_json(st, req, 400, "give a non-empty \"text\"") };
    if !body["schema"].is_object() {
        return error_json(st, req, 400, "give a JSON \"schema\" object");
    }
    let schema = match Schema::compile(&body["schema"]) {
        Ok(s) => s,
        Err(e) => return error_json(st, req, 400, &format!("invalid schema: {e}")),
    };
    let _ = st.engine.reload_if_changed();
    let Some(tpl) = st.engine.template() else { return error_json(st, req, 503, "no trained model yet: run `dreams chat train`") };
    let ctx = st.engine.ctx();
    let max_new = body["max_tokens"].as_u64().map(|n| n as usize).unwrap_or(ctx / 2).max(8);
    let sample = SampleParams { temperature: body["temperature"].as_f64().unwrap_or(0.2), top_k: 0, top_p: 1.0, rep_penalty: 1.0, rep_window: 0 };
    let system = "Read the user's text and answer with one JSON value in the requested shape, using only what the text says.";
    let turns = [Msg::new("user", text)];
    let mut cons = SchemaConstraint::new(tpl.tok.clone(), schema.clone(), Some(Ground::from_text(text)), tpl.end_id);
    let mut gen = Generator::with_kv_quant(st.engine.kv_quant());
    if let Err(e) = st.engine.reply_constrained(&mut gen, Some(system), &turns, &mut cons, &sample, max_new, body["seed"].as_u64()) {
        return error_json(st, req, 500, &format!("{e:#}"));
    }
    if !cons.complete() {
        return error_json(st, req, 422, "the model ran out of room (max_tokens) before it finished the JSON; raise max_tokens or simplify the schema");
    }
    match serde_json::from_str::<Value>(&cons.text()) {
        Ok(v) => {
            let problems = validate(&schema, &v, "$");
            if problems.is_empty() {
                send_json(st, req, 200, &json!({"data": v}))
            } else {
                error_json(st, req, 500, &format!("internal error: the constrained output failed validation: {}", problems.join("; ")))
            }
        }
        Err(e) => error_json(st, req, 500, &format!("internal error: the constrained output is not JSON: {e}")),
    }
}

fn api_agent(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(task) = body["task"].as_str().filter(|t| !t.trim().is_empty()) else { return error_json(st, req, 400, "give a non-empty \"task\"") };
    let _ = st.engine.reload_if_changed();
    let home = st.engine.layout.workspace.join("agent");
    let result: Result<Value> = (|| {
        let mem = Arc::new(dreams_agent::memory::Memory::new(&home.join("memory")));
        let policy = Policy::default();
        let ctx = Arc::new(ToolContext::new(&home.join("files"), mem, policy.clone(), &[]).map_err(|e| anyhow!(e))?);
        let tools = dreams_agent::all_tools(&ctx);
        let brain: Box<dyn dreams_agent::Brain> = match body["brain"].as_str().unwrap_or("router") {
            "local" => {
                if !st.engine.ready() {
                    bail!("the local brain needs a trained model");
                }
                Box::new(LocalBrain::new(st.engine.clone() as Arc<dyn LocalLm>))
            }
            _ => Box::new(RouterBrain::new()),
        };
        let agent = Agent::new(brain, tools, policy, Some(ctx), AgentConfig::default(), None, Some(home.join("runs")));
        Ok(agent.run(task, &[]).to_json())
    })();
    match result {
        Ok(v) => send_json(st, req, 200, &v),
        Err(e) => error_json(st, req, 500, &format!("{e:#}")),
    }
}

fn api_train_logs(st: &Arc<State>, req: Request) {
    let log_path = st.engine.layout.train_log();
    let mut events = Vec::new();
    if let Ok(raw) = std::fs::read_to_string(&log_path) {
        for line in raw.lines().rev().take(80) {
            if let Ok(v) = serde_json::from_str::<Value>(line) {
                events.push(v);
            }
        }
        events.reverse();
    }
    send_json(st, req, 200, &json!({ "events": events, "running": st.train_running.load(Ordering::Relaxed), "log_path": log_path.display().to_string() }));
}

fn api_vision(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let opts = if body["options"].is_object() { body["options"].clone() } else { json!({}) };
    let lang = body["language"].as_str();
    let kw = body["keywords"].as_str();
    let res = if let Some(b64) = body["image"].as_str().or_else(|| body["base64"].as_str()).filter(|s| !s.trim().is_empty()) {
        match decode_base64(b64) {
            Ok(bytes) => st.engine.cactus.describe_image_bytes(&bytes, None, &opts, lang, kw),
            Err(e) => return error_json(st, req, 400, &format!("invalid base64 image: {e}")),
        }
    } else if let Some(path) = body["path"].as_str().filter(|s| !s.trim().is_empty()) {
        st.engine.cactus.describe_image(std::path::Path::new(path), None, &opts, lang, kw)
    } else {
        return error_json(st, req, 400, "give \"image\" (base64/data URL) or \"path\"");
    };
    match res {
        Ok(v) => send_json(st, req, 200, &v),
        Err(e) => error_json(st, req, 503, &format!("{e:#}")),
    }
}

fn api_audio(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let ts = body["word_timestamps"].as_bool().unwrap_or(false);
    let lang = body["language"].as_str();
    let kw = body["keywords"].as_str();
    let res = if let Some(b64) = body["audio"].as_str().or_else(|| body["base64"].as_str()).filter(|s| !s.trim().is_empty()) {
        match decode_base64(b64) {
            Ok(bytes) => st.engine.cactus.transcribe_wav_bytes(&bytes, None, lang, kw, ts),
            Err(e) => return error_json(st, req, 400, &format!("invalid base64 audio: {e}")),
        }
    } else if let Some(path) = body["path"].as_str().filter(|s| !s.trim().is_empty()) {
        st.engine.cactus.transcribe_wav(std::path::Path::new(path), None, lang, kw, ts)
    } else {
        return error_json(st, req, 400, "give \"audio\" (base64/data URL) or \"path\"");
    };
    match res {
        Ok(v) => send_json(st, req, 200, &v),
        Err(e) => error_json(st, req, 503, &format!("{e:#}")),
    }
}

fn api_cactus_complete(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(prompt) = body["prompt"].as_str().filter(|s| !s.trim().is_empty()) else {
        return error_json(st, req, 400, "give a \"prompt\"");
    };
    let system = body["system"].as_str().unwrap_or("");
    let max_tokens = body["max_tokens"].as_u64().unwrap_or(256) as usize;
    match st.engine.cactus.complete(system, "[]", prompt, None, max_tokens) {
        Ok(v) => send_json(st, req, 200, &v),
        Err(e) => error_json(st, req, 503, &format!("{e:#}")),
    }
}

fn api_devour(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(path) = body["path"].as_str().filter(|s| !s.trim().is_empty()) else {
        return error_json(st, req, 400, "give a file or folder \"path\" to devour");
    };
    let ws = &st.engine.layout.workspace;
    let b_root = budget_root(ws);
    match dreams_omnivore::devour(&[PathBuf::from(path)], ws, &b_root, dreams_omnivore::DEFAULT_MAX_STORAGE_BYTES) {
        Ok(rep) => send_json(st, req, 200, &serde_json::to_value(&rep).unwrap_or_default()),
        Err(e) => error_json(st, req, 500, &format!("{e:#}")),
    }
}

fn api_metrics(st: &Arc<State>, req: Request) {
    let (ram_total, ram_avail) = system_ram_mb();
    let b_root = budget_root(&st.engine.layout.workspace);
    let used_bytes = dreams_omnivore::dir_bytes(&b_root);
    let cap_bytes = dreams_omnivore::DEFAULT_MAX_STORAGE_BYTES;
    let devoured = dreams_omnivore::devour::modality_stats(&st.engine.layout.data.join("devoured"));
    send_json(
        st,
        req,
        200,
        &json!({
            "ram": { "total_mb": ram_total, "avail_mb": ram_avail, "used_mb": ram_total.saturating_sub(ram_avail) },
            "disk": { "used_bytes": used_bytes, "cap_bytes": cap_bytes, "used_mb": used_bytes as f64 / 1_048_576.0, "cap_mb": cap_bytes as f64 / 1_048_576.0 },
            "devoured": devoured,
            "training": { "running": st.train_running.load(Ordering::Relaxed) },
        }),
    );
}

fn api_train_start(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    if st.train_running.swap(true, Ordering::SeqCst) {
        return error_json(st, req, 409, "training is already running");
    }
    st.train_stop.store(false, Ordering::SeqCst);
    let mut cfg = st.engine.cfg.clone();
    if let Some(lr) = body["lr"].as_f64() {
        cfg.set("train.lr", &lr.to_string());
    }
    if let Some(ctx) = body["ctx"].as_u64() {
        cfg.set("model.ctx", &ctx.to_string());
    }
    if let Some(bt) = body["batch_tokens"].as_u64() {
        cfg.set("train.batch_tokens", &bt.to_string());
    }
    let opts = TrainOpts {
        minutes: body["minutes"].as_f64(),
        max_steps: body["steps"].as_u64().map(|x| x as usize),
        fresh: body["fresh"].as_bool().unwrap_or(false),
    };
    let running = st.train_running.clone();
    let stop = st.train_stop.clone();
    let engine = st.engine.clone();
    std::thread::spawn(move || {
        let _ = train(&cfg, &opts, &stop, &mut |_| {});
        let _ = engine.reload_force();
        running.store(false, Ordering::SeqCst);
    });
    send_json(st, req, 200, &json!({ "started": true }));
}

fn api_train_stop(st: &Arc<State>, req: Request) {
    st.train_stop.store(true, Ordering::SeqCst);
    send_json(st, req, 200, &json!({ "stopping": true, "running": st.train_running.load(Ordering::Relaxed) }));
}

fn api_grow(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let layers = body["layers"].as_u64().unwrap_or(1) as usize;
    let ffn = body["ffn"].as_u64().unwrap_or(0) as usize;
    let heads = body["heads"].as_u64().unwrap_or(0) as usize;
    let experts = body["experts"].as_u64().unwrap_or(0) as usize;
    let top_k = body["top_k"].as_u64().unwrap_or(1) as usize;
    let init = body["init"].as_str().unwrap_or("zero");
    let seed = body["seed"].as_u64().unwrap_or(42);
    match grow_live(&st.engine.cfg, layers, ffn, heads, experts, top_k, init, seed) {
        Ok(res) => {
            let _ = st.engine.reload_force();
            send_json(st, req, 200, &res);
        }
        Err(e) => error_json(st, req, 400, &format!("{e:#}")),
    }
}

fn api_weights_inspect(st: &Arc<State>, req: Request) {
    let Some(path) = st.engine.layout.current_weights() else {
        return error_json(st, req, 404, "no trained model weights yet");
    };
    match Model::load(&path) {
        Ok((model, meta)) => {
            let rep = surgery::inspect_weights(&model);
            send_json(st, req, 200, &json!({ "file": path.display().to_string(), "meta": meta, "report": rep }));
        }
        Err(e) => error_json(st, req, 500, &format!("{e:#}")),
    }
}

fn api_weights_prune(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let threshold = body["threshold"].as_f64().unwrap_or(0.01) as f32;
    let filter = body["filter"].as_str();
    let Some(path) = st.engine.layout.current_weights() else {
        return error_json(st, req, 404, "no trained model weights yet");
    };
    let result: Result<Value> = (|| {
        let (mut model, mut meta) = Model::load(&path)?;
        let pr = surgery::prune_weights(&mut model, threshold, filter)?;
        let step = meta["step"].as_u64().unwrap_or(0) as usize;
        meta["surgery"] = json!({"op": "prune", "threshold": threshold, "pruned": pr.pruned});
        let out = st.engine.layout.new_weights_path("surgery", step);
        model.save(&out, &meta)?;
        st.engine.layout.set_current(&out, json!({"step": step, "kind": "surgery", "params": model.num_params(), "val_loss": meta["val_loss"], "val_nll": meta["val_nll"]}))?;
        let _ = st.engine.reload_force();
        Ok(json!({ "file": out.display().to_string(), "prune": pr }))
    })();
    match result {
        Ok(v) => send_json(st, req, 200, &v),
        Err(e) => error_json(st, req, 400, &format!("{e:#}")),
    }
}

fn api_weights_edit(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(path) = st.engine.layout.current_weights() else {
        return error_json(st, req, 404, "no trained model weights yet");
    };
    let result: Result<Value> = (|| {
        let (mut model, mut meta) = Model::load(&path)?;
        let mut ops = Vec::new();
        if let (Some(pat), Some(factor)) = (body["pattern"].as_str(), body["scale"].as_f64()) {
            let n = surgery::scale_tensors(&mut model, pat, factor as f32)?;
            ops.push(format!("scaled {n} tensor(s) matching '{pat}' by {factor}"));
        }
        if let (Some(name), Some(val)) = (body["tensor"].as_str(), body["value"].as_f64()) {
            let start = body["start"].as_u64().unwrap_or(0) as usize;
            let end = body["end"].as_u64().map(|x| x as usize);
            let n = surgery::set_tensor_values(&mut model, name, val as f32, start, end)?;
            ops.push(format!("set {n} value(s) of '{name}' to {val}"));
        }
        let ctx = body["ctx"].as_u64().map(|x| x as usize);
        let rope_theta = body["rope_theta"].as_f64();
        let rope_scale_type = body["rope_scale_type"].as_str();
        let rope_scale_factor = body["rope_scale_factor"].as_f64();
        if ctx.is_some() || rope_theta.is_some() || rope_scale_type.is_some() || rope_scale_factor.is_some() {
            surgery::edit_config(&mut model, ctx, rope_theta, rope_scale_type, rope_scale_factor)?;
            ops.push("updated ctx/RoPE config".into());
        }
        if ops.is_empty() {
            bail!("specify pattern+scale, tensor+value, or ctx/rope parameters");
        }
        let step = meta["step"].as_u64().unwrap_or(0) as usize;
        meta["surgery"] = json!({"ops": ops});
        let out = st.engine.layout.new_weights_path("surgery", step);
        model.save(&out, &meta)?;
        st.engine.layout.set_current(&out, json!({"step": step, "kind": "surgery", "params": model.num_params(), "val_loss": meta["val_loss"], "val_nll": meta["val_nll"]}))?;
        let _ = st.engine.reload_force();
        Ok(json!({ "file": out.display().to_string(), "ops": ops, "cfg": model.cfg }))
    })();
    match result {
        Ok(v) => send_json(st, req, 200, &v),
        Err(e) => error_json(st, req, 400, &format!("{e:#}")),
    }
}

fn api_config(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    if let Some(b) = body["backend"].as_str() {
        st.engine.set_backend(b);
    }
    if body["kv_bits"].is_u64() || body["kv_strategy"].is_string() {
        let bits = body["kv_bits"].as_u64().map(|x| x as usize).unwrap_or_else(|| st.engine.kv_quant().map_or(0, |q| q.key_bits as usize));
        let strat = body["kv_strategy"].as_str().unwrap_or("prod");
        st.engine.set_kv_override(bits, strat);
    }
    send_json(st, req, 200, &st.engine.status());
}

const PAGE: &str = r#"<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dreams.AI Studio</title>
<style>
:root{color-scheme:light dark;--bg:#0f172a;--panel:#1e293b;--line:rgba(148,163,184,.25);--tint:rgba(148,163,184,.12);--acc:#3b82f6;--ok:#22c55e;--warn:#f59e0b;--bad:#ef4444}
@media(prefers-color-scheme:light){:root{--bg:#f8fafc;--panel:#ffffff;--line:rgba(15,23,42,.15);--tint:rgba(15,23,42,.05)}}
*{box-sizing:border-box}html,body{height:100%;margin:0;background:var(--bg);font:14px/1.5 system-ui,-apple-system,sans-serif;display:flex;flex-direction:column}
header,nav,.panel,.chat-form{width:100%;max-width:1080px;margin-inline:auto;padding-inline:16px}
header{display:flex;align-items:center;gap:10px;padding-block:10px;border-bottom:1px solid var(--line);flex-wrap:wrap}
#status{flex:1;font-size:12.5px;opacity:.85}
#monitor{font-size:12px;padding:7px 16px;border-bottom:1px solid var(--line);background:var(--tint);display:flex;gap:18px;flex-wrap:wrap;justify-content:center;align-items:center}
.meter{display:inline-flex;align-items:center;gap:6px}.bar{width:84px;height:7px;background:var(--line);border-radius:99px;overflow:hidden}.bar i{display:block;height:100%;background:var(--acc)}
nav{display:flex;gap:6px;padding-block:8px;border-bottom:1px solid var(--line);flex-wrap:wrap}
nav button{padding:6px 14px;border-radius:8px;border:1px solid var(--line);background:transparent;color:inherit;cursor:pointer;font-weight:600}
nav button.active{background:var(--acc);color:#fff;border-color:var(--acc)}
.tab{display:none;flex:1;overflow-y:auto;padding-block:12px}.tab.active{display:flex;flex-direction:column}
#scroll{flex:1;overflow-y:auto}#thread{display:flex;flex-direction:column;gap:12px;padding-block:8px}
.msg{white-space:pre-wrap;overflow-wrap:anywhere;padding:10px 14px;border-radius:10px}.user{align-self:flex-end;max-width:82%;background:var(--tint)}
.ai{align-self:flex-start;max-width:92%;border-left:3px solid var(--acc);background:var(--panel);border-top:1px solid var(--line);border-right:1px solid var(--line);border-bottom:1px solid var(--line)}.err{color:var(--bad)}
.chat-form{display:flex;gap:8px;padding-block:10px;border-top:1px solid var(--line);align-items:flex-end}
textarea,input,select{font:inherit;color:inherit;background:var(--panel);padding:7px 10px;border:1px solid var(--line);border-radius:8px}
textarea{flex:1;min-width:0;max-height:160px;resize:none}
button.btn{font:inherit;padding:7px 14px;cursor:pointer;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:inherit;font-weight:500}
button.btn.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
button.btn.danger{background:var(--bad);color:#fff;border-color:var(--bad)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:12px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}.row input[type=text]{flex:1;min-width:200px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px;margin-top:8px}
.mod{background:var(--tint);border:1px solid var(--line);border-radius:8px;padding:8px;font-size:12px}.mod strong{display:block;font-size:13px;text-transform:capitalize}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--tint);padding:10px;border-radius:8px;font-size:12px;margin:6px 0 0;max-height:280px;overflow-y:auto}
.step{border-left:3px solid var(--acc);padding:8px 10px;margin:6px 0;background:var(--tint);border-radius:6px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;border:1px solid var(--line)}
.badge.ok{border-color:var(--ok);color:var(--ok)}.badge.off{opacity:.65}
.cam-wrap{position:relative;width:100%;max-width:640px;background:#000;border-radius:10px;overflow:hidden;border:1px solid var(--line);margin-top:8px}
.cam-wrap video{display:block;width:100%;height:auto}.cam-wrap canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
</style></head>
<body>
<header>
  <strong>Dreams.AI</strong>
  <span id="status">Connecting…</span>
  <label style="font-size:12px">Engine
    <select id="backend"><option value="auto">Auto (Local + Needle)</option><option value="local">Local (dreams-core)</option><option value="needle">Cactus Needle</option></select>
  </label>
  <button id="new" class="btn" type="button">New Chat</button>
</header>
<div id="monitor">
  <span class="meter">RAM <span class="bar"><i id="ram-bar" style="width:0%"></i></span> <span id="ram-txt">-</span></span>
  <span class="meter">Disk <span class="bar"><i id="disk-bar" style="width:0%"></i></span> <span id="disk-txt">- / 5120 MB</span></span>
  <span id="train-mon">Train: idle</span>
</div>
<nav>
  <button class="active" data-tab="chat">Chat</button>
  <button data-tab="agent">Agents &amp; Tools</button>
  <button data-tab="cactus">Live Vision &amp; Voice</button>
  <button data-tab="devour">Devour, Train &amp; Weights</button>
</nav>

<section id="tab-chat" class="tab active panel">
  <div class="row" style="font-size:12px">
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.7" style="width:66px"></label>
    <label>Max tokens <input id="maxtok" type="number" min="8" value="192" style="width:76px"></label>
    <label>KV Bits
      <select id="kv-bits"><option value="0">Dense (f32)</option><option value="2">TurboQuant 2-bit</option><option value="4" selected>TurboQuant 4-bit</option><option value="8">TurboQuant 8-bit</option></select>
    </label>
    <label>KV Strategy
      <select id="kv-strat"><option value="prod" selected>Prod (keys>=2) + MSE (val)</option><option value="mse">MSE (all)</option></select>
    </label>
    <button id="apply-kv" class="btn" type="button">Apply Engine/KV</button>
  </div>
  <div id="scroll"><div id="thread"></div></div>
  <form id="form" class="chat-form"><textarea id="box" rows="1" placeholder="Ask Dreams anything…" autofocus></textarea><button id="send" class="btn primary" type="submit">Send</button></form>
</section>

<section id="tab-agent" class="tab panel">
  <div class="card">
    <div class="row">
      <select id="ag-brain"><option value="router">Router Brain (deterministic)</option><option value="local">Local Brain (constrained LLM)</option></select>
      <input id="ag-task" type="text" placeholder="Run any unrestricted task (files, HTTP/HTTPS, calc, notes, mirage, whistle, devour)…">
      <button id="ag-run" class="btn primary" type="button">Run Agent</button>
    </div>
    <div style="font-size:12px;opacity:.75">All permissions enabled: read, write, memory, compute, exec, net (HTTP/HTTPS), vision_describe, audio_transcribe, devour</div>
  </div>
  <div id="ag-out"></div>
</section>

<section id="tab-cactus" class="tab panel">
  <div class="card"><div id="cx-badges" class="row">Checking Cactus runtime…</div></div>
  <div class="card">
    <strong>Mirage Live Camera Vision &amp; Image Describe</strong>
    <div class="row" style="margin-top:8px">
      <button id="cam-toggle" class="btn primary" type="button">Start Live Camera</button>
      <label style="font-size:12px">Interval (ms) <input id="cam-ms" type="number" min="250" step="100" value="1200" style="width:82px"></label>
      <input id="vis-path" type="text" placeholder="Or file path (PNG/BMP/PPM)…">
      <button id="vis-run" class="btn" type="button">Describe Path</button>
    </div>
    <div class="cam-wrap" id="cam-wrap" style="display:none">
      <video id="cam-video" autoplay playsinline muted></video>
      <canvas id="vis-overlay"></canvas>
    </div>
    <canvas id="cam-cap" style="display:none"></canvas>
    <pre id="vis-out">Ready.</pre>
  </div>
  <div class="card">
    <strong>Whistle Voice (WAV Audio Path or Upload)</strong>
    <div class="row" style="margin-top:8px">
      <input id="aud-path" type="text" placeholder="Path to WAV audio file">
      <input id="aud-file" type="file" accept=".wav,audio/wav">
      <button id="aud-run" class="btn" type="button">Transcribe</button>
    </div>
    <pre id="aud-out">Ready.</pre>
  </div>
  <div class="card">
    <strong>Needle Text/Tool Completion</strong>
    <div class="row" style="margin-top:8px"><input id="ndl-prompt" type="text" placeholder="Prompt for Cactus Needle"><button id="ndl-run" class="btn" type="button">Complete</button></div>
    <pre id="ndl-out">Ready.</pre>
  </div>
</section>

<section id="tab-devour" class="tab panel">
  <div class="card">
    <strong>Categorized Dataset Library (Zero Skipping)</strong>
    <div class="row" style="margin-top:8px"><input id="dev-path" type="text" placeholder="File, archive (.tar/.zip/.parquet), or folder path (e.g. D:\Isolation\datasets)"><button id="dev-run" class="btn primary" type="button">Devour</button></div>
    <div class="grid" id="mod-grid"></div>
    <pre id="dev-out">Ready.</pre>
  </div>
  <div class="card">
    <strong>Training &amp; Graceful Shutdown</strong>
    <div class="row" style="margin-top:8px">
      <label style="font-size:12px">Steps <input id="tr-steps" type="number" min="1" value="500" style="width:80px"></label>
      <label style="font-size:12px">Minutes <input id="tr-mins" type="number" step="0.5" min="0" placeholder="auto" style="width:76px"></label>
      <label style="font-size:12px"><input id="tr-fresh" type="checkbox"> Fresh</label>
      <button id="tr-start" class="btn primary" type="button">Start Training</button>
      <button id="tr-stop" class="btn danger" type="button">Graceful Stop</button>
    </div>
    <pre id="tr-logs">Loading…</pre>
  </div>
  <div class="card">
    <strong>Evolution (Net2Net Grow) &amp; Weight Surgery</strong>
    <div class="row" style="margin-top:8px">
      <label style="font-size:12px">+Layers <input id="gr-layers" type="number" min="0" value="1" style="width:60px"></label>
      <label style="font-size:12px">+FFN <input id="gr-ffn" type="number" min="0" value="0" style="width:66px"></label>
      <label style="font-size:12px">MoE Experts <input id="gr-exp" type="number" min="0" value="0" style="width:66px"></label>
      <button id="gr-run" class="btn" type="button">Grow Model</button>
      <button id="wt-inspect" class="btn" type="button">Inspect Weights</button>
    </div>
    <div class="row">
      <input id="wt-pat" type="text" placeholder="Tensor pattern (or leave blank for all weights)…" style="max-width:220px">
      <input id="wt-thresh" type="number" step="0.001" min="0" value="0.005" style="width:90px">
      <button id="wt-prune" class="btn" type="button">Prune &lt; Threshold</button>
      <input id="wt-scale" type="number" step="0.05" value="1.0" style="width:80px">
      <button id="wt-scale-btn" class="btn" type="button">Scale Tensor</button>
      <input id="wt-ctx" type="number" min="16" placeholder="new ctx" style="width:92px">
      <button id="wt-ctx-btn" class="btn" type="button">Update Ctx</button>
    </div>
    <pre id="wt-out">No surgery run yet.</pre>
  </div>
</section>

<script>
const tok=new URLSearchParams(location.search).get('token')||'';
const hdr=()=>tok?{'Content-Type':'application/json','Authorization':'Bearer '+tok}:{'Content-Type':'application/json'};
const $=(id)=>document.getElementById(id);
const thread=$('thread'),scroll=$('scroll'),box=$('box'),send=$('send'),status=$('status');
const history=[];let ctrl=null,camStream=null,camTimer=null,visBusy=false;

document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('nav button').forEach(x=>x.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');$('tab-'+b.dataset.tab).classList.add('active');
});

async function refresh(){
  try{
    const [s,lg,mt]=await Promise.all([
      fetch('/api/status',{headers:hdr()}).then(r=>r.json()),
      fetch('/api/train/logs',{headers:hdr()}).then(r=>r.json()),
      fetch('/api/metrics',{headers:hdr()}).then(r=>r.json())
    ]);
    if(s.backend && document.activeElement!==$('backend')) $('backend').value=s.backend;
    status.textContent=s.local_ready
      ? `Local (${(s.params/1e6).toFixed(2)}M params, ctx ${s.ctx}, backend=${s.active_backend})`
      : (s.needle_ready ? `Cactus Needle Active (${s.active_backend})` : 'No weights yet');
    if(mt.ram){
      const pct=mt.ram.total_mb?Math.round((mt.ram.used_mb/mt.ram.total_mb)*100):0;
      $('ram-bar').style.width=pct+'%';
      $('ram-txt').textContent=`${mt.ram.used_mb}/${mt.ram.total_mb} MB`;
    }
    if(mt.disk){
      const pct=Math.min(100,Math.round((mt.disk.used_mb/mt.disk.cap_mb)*100));
      $('disk-bar').style.width=pct+'%';
      $('disk-txt').textContent=`${mt.disk.used_mb.toFixed(1)} / ${mt.disk.cap_mb.toFixed(0)} MB`;
    }
    if(mt.devoured){
      $('mod-grid').innerHTML=Object.entries(mt.devoured).map(([k,v])=>
        `<div class="mod"><strong>${k}</strong>${v.files} files · ${(v.bytes/1048576).toFixed(2)} MB</div>`
      ).join('');
    }
    const evs=lg.events||[];
    const last=[...evs].reverse().find(e=>e.event==='step'||e.event==='eval'||e.event==='end');
    $('train-mon').textContent=`Train: ${lg.running?'RUNNING':'idle'}`+(last?` | step ${last.step??last.steps??'?'} | loss ${last.loss!==undefined?last.loss.toFixed(4):'-'} | val ${last.val_loss!==undefined?last.val_loss.toFixed(4):'-'}`:'');
    $('tr-logs').textContent=evs.slice(-16).map(e=>JSON.stringify(e)).join('\n')||'No logs yet.';
    const cx=s.cactus||{};
    $('cx-badges').innerHTML=[
      ['Engine DLL',cx.native_loaded],['Whistle',!!cx.whistle_weights],['Mirage',!!cx.mirage_weights],['Needle',!!cx.needle_weights]
    ].map(([k,ok])=>`<span class="badge ${ok?'ok':'off'}">${k}: ${ok?'ready':'missing'}</span>`).join('');
  }catch(e){status.textContent='Offline: '+e.message;}
}

$('apply-kv').onclick=$('backend').onchange=async()=>{
  await fetch('/api/config',{method:'POST',headers:hdr(),body:JSON.stringify({
    backend:$('backend').value,kv_bits:parseInt($('kv-bits').value||'0',10),kv_strategy:$('kv-strat').value
  })});
  refresh();
};

function add(role,txt){const d=document.createElement('div');d.className='msg '+role;d.textContent=txt;thread.append(d);scroll.scrollTop=scroll.scrollHeight;return d;}
async function ask(){
  const text=box.value.trim();if(!text)return;box.value='';history.push({role:'user',content:text});add('user',text);
  const el=add('ai','…');let reply='';ctrl=new AbortController();send.textContent='Stop';
  try{
    const r=await fetch('/v1/chat/completions',{method:'POST',headers:hdr(),signal:ctrl.signal,body:JSON.stringify({
      model:'dreams',messages:history,stream:true,backend:$('backend').value,
      kv_bits:parseInt($('kv-bits').value||'0',10),kv_strategy:$('kv-strat').value,
      temperature:parseFloat($('temp').value||'0.7'),max_tokens:parseInt($('maxtok').value||'192',10)
    })});
    if(!r.ok)throw new Error(await r.text());
    const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
    while(true){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
      for(const line of buf.split('\n')){if(!line.startsWith('data: '))continue;const p=line.slice(6).trim();if(p==='[DONE]')continue;
        try{const j=JSON.parse(p);const c=j.choices?.[0]?.delta?.content;if(c){reply+=c;el.textContent=reply;scroll.scrollTop=scroll.scrollHeight;}}catch{}
      }buf=buf.slice(buf.lastIndexOf('\n')+1);
    }
    if(reply)history.push({role:'assistant',content:reply});
  }catch(e){if(e.name!=='AbortError'){el.classList.add('err');el.textContent=e.message;history.pop();}}
  finally{ctrl=null;send.textContent='Send';refresh();}
}
$('form').onsubmit=(e)=>{e.preventDefault();if(ctrl)ctrl.abort();else ask();};
box.onkeydown=(e)=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();if(!ctrl)$('form').requestSubmit();}};
$('new').onclick=()=>{ctrl?.abort();history.length=0;thread.replaceChildren();box.focus();};

$('ag-run').onclick=async()=>{
  const out=$('ag-out');out.textContent='Running agent…';
  try{
    const r=await fetch('/api/agent',{method:'POST',headers:hdr(),body:JSON.stringify({task:$('ag-task').value,brain:$('ag-brain').value})});
    const j=await r.json();if(!r.ok)throw new Error(j.error?.message||JSON.stringify(j));
    out.innerHTML=`<div class="card"><strong>Final (${j.status}, ${j.seconds}s):</strong><pre></pre></div>`+(j.steps||[]).map(s=>`<div class="step"><strong>Step ${s.i} [${s.kind}] ${s.name||''}</strong><pre>${JSON.stringify(s.args||{})}\n-> ${s.observation||''}</pre></div>`).join('');
    out.querySelector('pre').textContent=j.final||'(no final text)';
  }catch(e){out.innerHTML=`<div class="err">${e.message}</div>`;}
};

function drawOverlay(res){
  const v=$('cam-video'),ov=$('vis-overlay');
  ov.width=v.videoWidth||640;ov.height=v.videoHeight||480;
  const ctx=ov.getContext('2d');ctx.clearRect(0,0,ov.width,ov.height);
  const items=res.detections||res.boxes||res.objects||[];
  ctx.lineWidth=2;ctx.font='14px system-ui,sans-serif';
  for(const d of items){
    const b=d.bbox||d.box||[d.x||0,d.y||0,d.w||0,d.h||0];
    let [x,y,w,h]=b;if(x<=1&&y<=1&&w<=1&&h<=1){x*=ov.width;w*=ov.width;y*=ov.height;h*=ov.height;}
    ctx.strokeStyle='#22c55e';ctx.fillStyle='rgba(34,197,94,0.16)';
    ctx.fillRect(x,y,w,h);ctx.strokeRect(x,y,w,h);
    const lbl=d.label||d.class||d.name||'obj';
    ctx.fillStyle='#22c55e';ctx.fillRect(x,Math.max(0,y-20),ctx.measureText(lbl).width+10,20);
    ctx.fillStyle='#000';ctx.fillText(lbl,x+5,Math.max(15,y-5));
  }
}

async function sendCamFrame(){
  if(visBusy||!camStream)return;visBusy=true;
  try{
    const v=$('cam-video'),cap=$('cam-cap');
    if(!v.videoWidth)return;
    cap.width=Math.min(640,v.videoWidth);cap.height=Math.round(cap.width*(v.videoHeight/v.videoWidth));
    cap.getContext('2d').drawImage(v,0,0,cap.width,cap.height);
    const dataUrl=cap.toDataURL('image/png');
    const r=await fetch('/api/vision',{method:'POST',headers:hdr(),body:JSON.stringify({image:dataUrl})});
    const j=await r.json();
    $('vis-out').textContent=JSON.stringify(j,null,2);
    drawOverlay(j);
  }catch(e){$('vis-out').textContent='Camera error: '+e.message;}
  finally{visBusy=false;}
}

$('cam-toggle').onclick=async()=>{
  if(camStream){
    clearInterval(camTimer);camTimer=null;camStream.getTracks().forEach(t=>t.stop());camStream=null;
    $('cam-wrap').style.display='none';$('cam-toggle').textContent='Start Live Camera';return;
  }
  try{
    camStream=await navigator.mediaDevices.getUserMedia({video:true});
    $('cam-video').srcObject=camStream;$('cam-wrap').style.display='block';$('cam-toggle').textContent='Stop Live Camera';
    const ms=Math.max(250,parseInt($('cam-ms').value||'1200',10));
    camTimer=setInterval(sendCamFrame,ms);
  }catch(e){$('vis-out').textContent='Camera access failed: '+e.message;}
};

async function postJson(url,body,el){
  el.textContent='Running…';
  try{const r=await fetch(url,{method:'POST',headers:hdr(),body:JSON.stringify(body)});el.textContent=JSON.stringify(await r.json(),null,2);refresh();}
  catch(e){el.textContent='Error: '+e.message;}
}
$('vis-run').onclick=()=>postJson('/api/vision',{path:$('vis-path').value},$('vis-out'));
$('aud-run').onclick=()=>{
  const f=$('aud-file').files?.[0];
  if(f){const rd=new FileReader();rd.onload=()=>postJson('/api/audio',{audio:rd.result},$('aud-out'));rd.readAsDataURL(f);}
  else{postJson('/api/audio',{path:$('aud-path').value},$('aud-out'));}
};
$('ndl-run').onclick=()=>postJson('/api/cactus/complete',{prompt:$('ndl-prompt').value},$('ndl-out'));
$('dev-run').onclick=()=>postJson('/api/devour',{path:$('dev-path').value},$('dev-out'));
$('tr-start').onclick=()=>postJson('/api/train/start',{
  steps:parseInt($('tr-steps').value||'500',10)||null,
  minutes:parseFloat($('tr-mins').value||'')||null,
  fresh:$('tr-fresh').checked
},$('tr-logs'));
$('tr-stop').onclick=()=>postJson('/api/train/stop',{},$('tr-logs'));
$('gr-run').onclick=()=>postJson('/api/grow',{
  layers:parseInt($('gr-layers').value||'0',10),ffn:parseInt($('gr-ffn').value||'0',10),experts:parseInt($('gr-exp').value||'0',10)
},$('wt-out'));
$('wt-inspect').onclick=async()=>{$('wt-out').textContent=JSON.stringify(await fetch('/api/weights/inspect',{headers:hdr()}).then(r=>r.json()),null,2);};
$('wt-prune').onclick=()=>postJson('/api/weights/prune',{threshold:parseFloat($('wt-thresh').value||'0.005'),filter:$('wt-pat').value||null},$('wt-out'));
$('wt-scale-btn').onclick=()=>postJson('/api/weights/edit',{pattern:$('wt-pat').value||'wq',scale:parseFloat($('wt-scale').value||'1.0')},$('wt-out'));
$('wt-ctx-btn').onclick=()=>postJson('/api/weights/edit',{ctx:parseInt($('wt-ctx').value||'256',10)},$('wt-out'));

refresh();setInterval(refresh,3500);
</script></body></html>"#;

fn handle(st: Arc<State>, req: Request) {
    let url = req.url().to_string();
    let path = url.split('?').next().unwrap_or("/").to_string();
    let method = req.method().clone();
    if method == Method::Options {
        let mut resp = Response::empty(StatusCode(204));
        for h in cors(&st, &req) {
            resp.add_header(h);
        }
        let _ = req.respond(resp);
        return;
    }
    if path == "/" && method == Method::Get {
        return send(&st, req, 200, "text/html; charset=utf-8", PAGE.as_bytes().to_vec());
    }
    if path == "/api/health" && method == Method::Get {
        return send_json(&st, req, 200, &json!({"ok": true}));
    }
    if path == "/api/studio/config" && method == Method::Get {
        return send_json(&st, req, 200, &json!({"studio": "rust", "demo": false, "auth_required": st.opts.token.is_some(), "cactus": st.engine.cactus.status_json()}));
    }
    if !authorised(&st, &req) {
        let mut resp = Response::from_data(serde_json::to_vec(&json!({"error": {"message": "missing or wrong access token", "code": 401}})).unwrap_or_default()).with_status_code(StatusCode(401));
        resp.add_header(header("Content-Type", "application/json"));
        resp.add_header(header("WWW-Authenticate", "Bearer"));
        let _ = req.respond(resp);
        return;
    }
    if st.active.fetch_add(1, Ordering::SeqCst) >= 32 {
        st.active.fetch_sub(1, Ordering::SeqCst);
        return error_json(&st, req, 503, "too many requests in flight");
    }
    struct Done<'a>(&'a AtomicUsize);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let _done = Done(&st.active);
    match (&method, path.as_str()) {
        (Method::Get, "/api/status") => {
            let _ = st.engine.reload_if_changed();
            send_json(&st, req, 200, &st.engine.status())
        }
        (Method::Get, "/api/metrics") => api_metrics(&st, req),
        (Method::Get, "/api/train/logs") => api_train_logs(&st, req),
        (Method::Post, "/api/train/start") => api_train_start(&st, req),
        (Method::Post, "/api/train/stop") => api_train_stop(&st, req),
        (Method::Post, "/api/grow") => api_grow(&st, req),
        (Method::Get, "/api/weights/inspect") => api_weights_inspect(&st, req),
        (Method::Post, "/api/weights/prune") => api_weights_prune(&st, req),
        (Method::Post, "/api/weights/edit") => api_weights_edit(&st, req),
        (Method::Post, "/api/config") => api_config(&st, req),
        (Method::Get, "/api/cactus/status") => send_json(&st, req, 200, &st.engine.cactus.status_json()),
        (Method::Get, "/v1/models") => send_json(&st, req, 200, &json!({"object": "list", "data": [{"id": "dreams", "object": "model", "created": now_unix(), "owned_by": "local"}]})),
        (Method::Post, "/v1/chat/completions") => chat_completions(&st, req),
        (Method::Post, "/api/chat") => api_chat(&st, req),
        (Method::Post, "/api/agent") => api_agent(&st, req),
        (Method::Post, "/api/extract") => api_extract(&st, req),
        (Method::Post, "/api/vision") => api_vision(&st, req),
        (Method::Post, "/api/audio") => api_audio(&st, req),
        (Method::Post, "/api/cactus/complete") => api_cactus_complete(&st, req),
        (Method::Post, "/api/devour") => api_devour(&st, req),
        _ => error_json(&st, req, 404, "no such route"),
    }
}

/// Serve until `stop` is set. A background thread swaps in newly promoted models.
pub fn run(server: Server, engine: Arc<Engine>, opts: ServeOpts, stop: Arc<AtomicBool>) -> Result<()> {
    let _ = engine.reload_if_changed();
    let train_stop = stop.clone();
    let st = Arc::new(State {
        engine: engine.clone(),
        opts,
        sessions: Mutex::new(VecDeque::new()),
        active: AtomicUsize::new(0),
        train_running: Arc::new(AtomicBool::new(false)),
        train_stop,
    });
    {
        let (engine, stop) = (engine.clone(), stop.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_secs(2));
                let _ = engine.reload_if_changed();
            }
        });
    }
    while !stop.load(Ordering::Relaxed) {
        match server.recv_timeout(Duration::from_millis(250)) {
            Ok(Some(req)) => {
                let st = st.clone();
                std::thread::spawn(move || handle(st, req));
            }
            Ok(None) => {}
            Err(e) => bail!("the server stopped: {e}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::io::Write;
    use std::net::TcpStream;

    #[test]
    fn message_splitting_and_base64_decode() {
        let (sys, turns) = split_messages(&json!([
            {"role": "system", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": "there"}]},
            {"role": "assistant", "content": "hello"}, {"role": "tool", "content": "x"}, {"role": "user", "content": "  "}
        ]));
        assert_eq!(sys.as_deref(), Some("be brief"));
        assert_eq!(turns, vec![Msg::new("user", "hi\nthere"), Msg::new("assistant", "hello"), Msg::new("user", "x")]);
        assert!(ct_eq("abc", "abc") && !ct_eq("abc", "abd") && !ct_eq("abc", "abcd") && !ct_eq("", "a"));
        assert!(is_loopback("127.0.0.1") && !is_loopback("0.0.0.0"));
        assert_eq!(decode_base64("data:image/png;base64,SGVsbG8=").unwrap(), b"Hello");
    }

    fn http(addr: std::net::SocketAddr, request: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(request.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn serves_directly_without_token_and_reports_metrics() {
        let ws = std::env::temp_dir().join(format!("dreams_serve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        let mut cfg = Config::new(&ws);
        cfg.set("generation.backend", "local");
        let engine = Arc::new(Engine::new(cfg));
        let opts = options(&engine, Some("0.0.0.0"), Some(0), true).unwrap();
        assert!(opts.token.is_none(), "auth-free default works even on --lan");
        let server = bind("127.0.0.1", 0).unwrap();
        let addr = server.server_addr().to_ip().expect("an IP listener");
        let stop = Arc::new(AtomicBool::new(false));
        let handle = {
            let (e, s) = (engine.clone(), stop.clone());
            std::thread::spawn(move || run(server, e, opts, s))
        };
        let health = http(addr, "GET /api/health HTTP/1.0\r\n\r\n");
        assert!(health.starts_with("HTTP/1.") && health.contains(" 200 ") && health.contains("\"ok\":true"), "{health}");
        let status = http(addr, "GET /api/status HTTP/1.0\r\n\r\n");
        assert!(status.contains(" 200 ") && status.contains("\"local_ready\":false"), "{status}");
        let metrics = http(addr, "GET /api/metrics HTTP/1.0\r\n\r\n");
        assert!(metrics.contains(" 200 ") && metrics.contains("total_mb"), "{metrics}");
        let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        let none = http(addr, &format!("POST /v1/chat/completions HTTP/1.0\r\nContent-Length: {}\r\n\r\n{}", body.len(), body));
        assert!(none.contains(" 503 "), "{none}");
        let agent = http(addr, &format!("POST /api/agent HTTP/1.0\r\nContent-Length: {}\r\n\r\n{}", "{\"task\":\"what is 17*23?\"}".len(), "{\"task\":\"what is 17*23?\"}"));
        assert!(agent.contains(" 200 ") && agent.contains("\"final\":\"391\""), "{agent}");
        let post = |b: &str| http(addr, &format!("POST /api/extract HTTP/1.0\r\nContent-Length: {}\r\n\r\n{}", b.len(), b));
        let bad_schema = post("{\"text\":\"hi\",\"schema\":{\"type\":\"wat\"}}");
        assert!(bad_schema.contains(" 400 ") && bad_schema.contains("invalid schema"), "{bad_schema}");
        let good = post("{\"text\":\"Booking for Amara\",\"schema\":{\"type\":\"object\",\"properties\":{\"guest\":{\"type\":\"string\",\"grounded\":true}},\"required\":[\"guest\"]}}");
        assert!(good.contains(" 503 ") && good.contains("no trained model"), "{good}");
        stop.store(true, Ordering::Relaxed);
        handle.join().unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&ws);
    }
}
