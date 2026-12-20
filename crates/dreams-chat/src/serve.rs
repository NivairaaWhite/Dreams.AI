//! Pure-Rust HTTP server + embedded Studio UI (blocking I/O, thread-per-request, token-authenticated by default).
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
use dreams_agent::{
    Agent, AgentConfig, LocalBrain, LocalLm, Perm, Policy, RouterBrain, ToolContext,
};
use dreams_core::generate::{Generator, SampleParams};
use dreams_core::model::Model;
use dreams_core::rng::Rng;
use dreams_core::surgery;
use dreams_core::tokenizer::Msg;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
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
    pub allowed_hosts: Vec<String>,
}

pub fn is_loopback(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

fn random_token() -> String {
    let mut r = Rng::from_entropy();
    format!("{:016x}{:016x}", r.next_u64(), r.next_u64())
}

/// Options from configuration (+ CLI overrides). Access token is required by default; `--no-auth` is only allowed on loopback.
pub fn options(
    engine: &Engine,
    host: Option<&str>,
    port: Option<u16>,
    lan: bool,
    no_auth: bool,
) -> Result<ServeOpts> {
    let cfg = &engine.cfg;
    let host = host.map(|h| h.to_string()).unwrap_or_else(|| {
        if lan {
            "0.0.0.0".to_string()
        } else {
            cfg.str("server.host", "127.0.0.1")
        }
    });
    let require_token = !no_auth && cfg.bool("server.require_token", true);
    if !require_token && !is_loopback(&host) {
        bail!("disabling authentication (--no-auth or server.require_token=false) is only allowed on loopback hosts, not {host}");
    }
    let token = if require_token {
        Some(match cfg.raw("server.token").and_then(|v| v.as_str()) {
            Some(t) if !t.is_empty() => t.to_string(),
            _ => {
                let t = random_token();
                cfg.persist_key("server.token", json!(t))?;
                t
            }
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
        allowed_hosts: cfg.list("server.allowed_hosts"),
    })
}

pub fn bind(host: &str, port: u16) -> Result<Server> {
    Server::http((host, port)).map_err(|e| anyhow!("cannot listen on {host}:{port}: {e}"))
}

struct PendingApproval {
    id: String,
    tool: String,
    perm: String,
    args: Value,
    tx: mpsc::Sender<bool>,
}

struct State {
    engine: Arc<Engine>,
    opts: ServeOpts,
    sessions: Mutex<VecDeque<(String, Arc<Mutex<ChatSession>>)>>,
    active: AtomicUsize,
    train_running: Arc<AtomicBool>,
    train_stop: Arc<AtomicBool>,
    pending_approvals: Mutex<HashMap<String, PendingApproval>>,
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
    req.headers()
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.to_string())
}

fn parse_host_and_port(raw: &str) -> Option<(String, Option<u16>)> {
    let s = raw.trim();
    if s.is_empty()
        || s.contains('/')
        || s.contains('\\')
        || s.bytes().any(|b| b.is_ascii_whitespace())
    {
        return None;
    }
    if let Some(rest) = s.strip_prefix('[') {
        let (ip, tail) = rest.split_once(']')?;
        let port = if let Some(p) = tail.strip_prefix(':') {
            Some(p.parse::<u16>().ok()?)
        } else if tail.is_empty() {
            None
        } else {
            return None;
        };
        return Some((ip.to_ascii_lowercase(), port));
    }
    if let Some((h, p)) = s.rsplit_once(':') {
        if !h.contains(':') {
            let port = p.parse::<u16>().ok()?;
            return Some((h.to_ascii_lowercase(), Some(port)));
        }
    }
    Some((s.to_ascii_lowercase(), None))
}

fn is_host_allowed(st: &State, req: &Request) -> bool {
    let Some(raw) = header_value(req, "Host") else {
        return true;
    };
    let Some((host, _)) = parse_host_and_port(&raw) else {
        return false;
    };
    is_loopback(&host)
        || (!st.opts.host.is_empty()
            && st.opts.host != "0.0.0.0"
            && st.opts.host != "::"
            && host.eq_ignore_ascii_case(&st.opts.host))
        || st
            .opts
            .allowed_hosts
            .iter()
            .any(|a| host.eq_ignore_ascii_case(a))
}

fn is_same_origin(st: &State, origin: &str, host_hdr: Option<&str>) -> bool {
    let Some(rest) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return false;
    };
    let Some((orig_host, orig_port)) = parse_host_and_port(rest) else {
        return false;
    };
    let expected_port = if st.opts.port != 0 {
        Some(st.opts.port)
    } else {
        host_hdr.and_then(parse_host_and_port).and_then(|(_, p)| p)
    };
    if let (Some(ep), Some(op)) = (expected_port, orig_port) {
        if ep != op {
            return false;
        }
    } else if let Some(host_str) = host_hdr {
        if let Some((hh, _)) = parse_host_and_port(host_str) {
            if !orig_host.eq_ignore_ascii_case(&hh)
                && !(is_loopback(&orig_host) && is_loopback(&hh))
            {
                return false;
            }
        }
    }
    is_loopback(&orig_host)
        || (!st.opts.host.is_empty()
            && st.opts.host != "0.0.0.0"
            && st.opts.host != "::"
            && orig_host.eq_ignore_ascii_case(&st.opts.host))
        || st
            .opts
            .allowed_hosts
            .iter()
            .any(|a| orig_host.eq_ignore_ascii_case(a))
}

fn is_agent_or_credentialed(st: &State, path: &str) -> bool {
    path.starts_with("/api/agent") || st.opts.token.is_some()
}

fn cors_for_path(st: &State, req: &Request, path: &str) -> Vec<Header> {
    let Some(o) = header_value(req, "Origin") else {
        return Vec::new();
    };
    let host_hdr = header_value(req, "Host");
    let allow_origin = if st.opts.cors_origins.is_empty() {
        is_same_origin(st, &o, host_hdr.as_deref()).then_some(o.as_str())
    } else if st.opts.cors_origins.iter().any(|x| x == &o) {
        Some(o.as_str())
    } else if st.opts.cors_origins.iter().any(|x| x == "*") && !is_agent_or_credentialed(st, path) {
        Some("*")
    } else {
        None
    };
    match allow_origin {
        Some(allowed) => vec![
            header("Access-Control-Allow-Origin", allowed),
            header("Vary", "Origin"),
            header(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type",
            ),
            header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
        ],
        None => Vec::new(),
    }
}

fn send(st: &State, req: Request, status: u16, content_type: &str, body: Vec<u8>) {
    let path = req.url().split('?').next().unwrap_or("/").to_string();
    let cors_headers = cors_for_path(st, &req, &path);
    let mut resp = Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_header(header("Content-Type", content_type))
        .with_header(header("X-Content-Type-Options", "nosniff"));
    for h in cors_headers {
        resp.add_header(h);
    }
    let _ = req.respond(resp);
}

fn send_json(st: &State, req: Request, status: u16, v: &Value) {
    send(
        st,
        req,
        status,
        "application/json",
        serde_json::to_vec(v).unwrap_or_default(),
    );
}

fn error_json(st: &State, req: Request, status: u16, msg: &str) {
    send_json(
        st,
        req,
        status,
        &json!({"error": {"message": msg, "code": status}}),
    );
}

fn authorised(st: &State, req: &Request) -> bool {
    let Some(tok) = &st.opts.token else {
        return true;
    };
    header_value(req, "Authorization")
        .and_then(|v| v.strip_prefix("Bearer ").map(|t| ct_eq(t.trim(), tok)))
        .unwrap_or(false)
}

fn read_body(st: &State, req: &mut Request) -> std::result::Result<Value, (u16, String)> {
    if req.body_length().is_some_and(|n| n > st.opts.max_body) {
        return Err((413, "request body too large".into()));
    }
    let mut buf = Vec::new();
    req.as_reader()
        .take(st.opts.max_body as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|e| (400u16, format!("could not read the body: {e}")))?;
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
    let payload = input
        .trim()
        .split_once("base64,")
        .map(|(_, p)| p)
        .unwrap_or(input.trim());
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
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n"),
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
        Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    ReplyOpts {
        max_new: b["max_tokens"]
            .as_u64()
            .or_else(|| b["max_completion_tokens"].as_u64())
            .map(|x| x as usize),
        temperature: b["temperature"].as_f64(),
        top_p: b["top_p"].as_f64(),
        top_k: b["top_k"].as_u64().map(|x| x as usize),
        repetition_penalty: b["repetition_penalty"].as_f64(),
        min_p: b["min_p"].as_f64(),
        frequency_penalty: b["frequency_penalty"].as_f64(),
        typical_p: b["typical_p"].as_f64(),
        mirostat: b["mirostat"].as_u64().map(|x| x as u8),
        mirostat_tau: b["mirostat_tau"].as_f64(),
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
            .find(|a| {
                a.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("isolation"))
            })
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
        return error_json(
            st,
            req,
            400,
            "messages must contain at least one non-empty user message",
        );
    }
    let _ = st.engine.reload_if_changed();
    apply_request_engine_overrides(&st.engine, &body);
    if st.engine.status()["ready"].as_bool() != Some(true) {
        return error_json(
            st,
            req,
            503,
            "no trained model or Needle engine ready yet: run `dreams chat train`",
        );
    }
    let opts = reply_opts(&body);
    let model_name = body["model"].as_str().unwrap_or("dreams").to_string();
    let id = format!(
        "chatcmpl-{:012x}",
        Rng::from_entropy().next_u64() & 0xFFFF_FFFF_FFFF
    );
    if body["stream"].as_bool() != Some(true) {
        let mut gen = Generator::with_kv_quant(st.engine.kv_quant());
        return match st
            .engine
            .reply(&mut gen, system.as_deref(), &turns, &opts, &mut |_| true)
        {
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
        let send_chunk =
            |v: Value| -> bool { tx.send(format!("data: {v}\n\n").into_bytes()).is_ok() };
        send_chunk(completion_chunk(
            &id,
            &model_name,
            json!({"role": "assistant", "content": ""}),
            Value::Null,
        ));
        let mut gen = Generator::with_kv_quant(engine.kv_quant());
        let r = engine.reply(&mut gen, system.as_deref(), &turns, &opts, &mut |piece| {
            send_chunk(completion_chunk(
                &id,
                &model_name,
                json!({"content": piece}),
                Value::Null,
            ))
        });
        match r {
            Ok(info) => {
                send_chunk(completion_chunk(
                    &id,
                    &model_name,
                    json!({}),
                    json!(info.finish),
                ));
            }
            Err(e) => {
                send_chunk(json!({"error": {"message": format!("{e:#}")}}));
            }
        }
        let _ = tx.send(b"data: [DONE]\n\n".to_vec());
    });
    let mut headers = vec![
        header("Content-Type", "text/event-stream"),
        header("Cache-Control", "no-cache"),
        header("X-Accel-Buffering", "no"),
    ];
    let req_path = req
        .url()
        .split('?')
        .next()
        .unwrap_or("/v1/chat/completions");
    headers.extend(cors_for_path(st, &req, req_path));
    let resp = Response::new(
        StatusCode(200),
        headers,
        ChanReader {
            rx,
            buf: Vec::new(),
            pos: 0,
        },
        None,
        None,
    );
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
    let Some(message) = body["message"].as_str().filter(|m| !m.trim().is_empty()) else {
        return error_json(st, req, 400, "give a non-empty \"message\"");
    };
    let _ = st.engine.reload_if_changed();
    apply_request_engine_overrides(&st.engine, &body);
    if st.engine.status()["ready"].as_bool() != Some(true) {
        return error_json(
            st,
            req,
            503,
            "no trained model yet: run `dreams chat train`",
        );
    }
    let (id, sess) = session_for(st, body["session"].as_str());
    let mut s = sess.lock().unwrap_or_else(|e| e.into_inner());
    if body["reset"].as_bool() == Some(true) {
        s.reset();
    }
    match s.say(&st.engine, message, &reply_opts(&body), &mut |_| true) {
        Ok(info) => send_json(
            st,
            req,
            200,
            &json!({"reply": info.text, "session": id, "finish_reason": info.finish, "usage": {"prompt_tokens": info.prompt_tokens, "completion_tokens": info.completion_tokens}}),
        ),
        Err(e) => error_json(st, req, 500, &format!("{e:#}")),
    }
}

fn api_extract(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(text) = body["text"].as_str().filter(|t| !t.trim().is_empty()) else {
        return error_json(st, req, 400, "give a non-empty \"text\"");
    };
    if !body["schema"].is_object() {
        return error_json(st, req, 400, "give a JSON \"schema\" object");
    }
    let schema = match Schema::compile(&body["schema"]) {
        Ok(s) => s,
        Err(e) => return error_json(st, req, 400, &format!("invalid schema: {e}")),
    };
    let _ = st.engine.reload_if_changed();
    let Some(tpl) = st.engine.template() else {
        return error_json(
            st,
            req,
            503,
            "no trained model yet: run `dreams chat train`",
        );
    };
    let ctx = st.engine.ctx();
    let max_new = body["max_tokens"]
        .as_u64()
        .map(|n| n as usize)
        .unwrap_or(ctx / 2)
        .max(8);
    let sample = SampleParams {
        temperature: body["temperature"].as_f64().unwrap_or(0.2),
        top_k: 0,
        top_p: 1.0,
        rep_penalty: 1.0,
        rep_window: 0,
        ..SampleParams::default()
    };
    let system = "Read the user's text and answer with one JSON value in the requested shape, using only what the text says.";
    let turns = [Msg::new("user", text)];
    let mut cons = SchemaConstraint::new(
        tpl.tok.clone(),
        schema.clone(),
        Some(Ground::from_text(text)),
        tpl.end_id,
    );
    let mut gen = Generator::with_kv_quant(st.engine.kv_quant());
    if let Err(e) = st.engine.reply_constrained(
        &mut gen,
        Some(system),
        &turns,
        &mut cons,
        &sample,
        max_new,
        body["seed"].as_u64(),
    ) {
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
                error_json(
                    st,
                    req,
                    500,
                    &format!(
                        "internal error: the constrained output failed validation: {}",
                        problems.join("; ")
                    ),
                )
            }
        }
        Err(e) => error_json(
            st,
            req,
            500,
            &format!("internal error: the constrained output is not JSON: {e}"),
        ),
    }
}

fn api_agent(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(task) = body["task"].as_str().filter(|t| !t.trim().is_empty()) else {
        return error_json(st, req, 400, "give a non-empty \"task\"");
    };
    let _ = st.engine.reload_if_changed();
    let home = st.engine.layout.workspace.join("agent");
    let allow_prompt = body["allow_prompt"].as_bool().unwrap_or(false);
    let result: Result<Value> = (|| {
        let mem = Arc::new(dreams_agent::memory::Memory::new(&home.join("memory")));
        let mut extra_grants = Vec::new();
        for g in st.engine.cfg.list("server.agent_grants") {
            if let Some(p) = Perm::parse(g.trim()) {
                extra_grants.push(p);
            }
        }
        let mut policy = Policy::with_grants(&extra_grants);
        if allow_prompt {
            let st_ref = st.clone();
            policy.approve = Some(Arc::new(move |tool, args, perm| {
                let id = random_token();
                let (tx, rx) = mpsc::channel();
                {
                    let mut map = st_ref
                        .pending_approvals
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    map.insert(
                        id.clone(),
                        PendingApproval {
                            id: id.clone(),
                            tool: tool.to_string(),
                            perm: perm.to_string(),
                            args: args.clone(),
                            tx,
                        },
                    );
                }
                let ok = rx.recv_timeout(Duration::from_secs(60)).unwrap_or(false);
                let mut map = st_ref
                    .pending_approvals
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                map.remove(&id);
                ok
            }));
        }
        let mut roots = vec![st.engine.layout.workspace.clone()];
        for r in st.engine.cfg.list("server.agent_roots") {
            if !r.trim().is_empty() {
                roots.push(PathBuf::from(r.trim()));
            }
        }
        let ctx = Arc::new(
            ToolContext::new(&st.engine.layout.workspace, mem, policy.clone(), &[])
                .map_err(|e| anyhow!(e))?
                .with_allowed_roots(roots),
        );
        let tools = dreams_agent::all_tools(&ctx);
        let brain: Box<dyn dreams_agent::Brain> = match body["brain"].as_str().unwrap_or("router") {
            "local" => {
                if !st.engine.ready() {
                    bail!("the local brain needs a trained model");
                }
                Box::new(LocalBrain::with_kv_quant(
                    st.engine.clone() as Arc<dyn LocalLm>,
                    st.engine.kv_quant(),
                ))
            }
            _ => Box::new(RouterBrain::new()),
        };
        let agent = Agent::new(
            brain,
            tools,
            policy,
            Some(ctx),
            AgentConfig::default(),
            None,
            Some(home.join("runs")),
        );
        Ok(agent.run(task, &[]).to_json())
    })();
    match result {
        Ok(v) => send_json(st, req, 200, &v),
        Err(e) => error_json(st, req, 500, &format!("{e:#}")),
    }
}

fn api_agent_pending(st: &Arc<State>, req: Request) {
    let map = st
        .pending_approvals
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let items: Vec<Value> = map
        .values()
        .map(|p| json!({"id": p.id, "tool": p.tool, "perm": p.perm, "args": p.args}))
        .collect();
    send_json(st, req, 200, &json!({"pending": items}));
}

fn api_agent_approve(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let Some(id) = body["id"].as_str() else {
        return error_json(st, req, 400, "missing approval \"id\"");
    };
    let allow = body["allow"].as_bool().unwrap_or(false);
    let tx = {
        let mut map = st
            .pending_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.remove(id).map(|p| p.tx)
    };
    if let Some(tx) = tx {
        let _ = tx.send(allow);
        send_json(st, req, 200, &json!({"ok": true, "allow": allow}));
    } else {
        error_json(st, req, 404, "no matching pending approval");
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
    send_json(
        st,
        req,
        200,
        &json!({ "events": events, "running": st.train_running.load(Ordering::Relaxed), "log_path": log_path.display().to_string() }),
    );
}

fn api_vision(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let opts = if body["options"].is_object() {
        body["options"].clone()
    } else {
        json!({})
    };
    let lang = body["language"].as_str();
    let kw = body["keywords"].as_str();
    let res = if let Some(b64) = body["image"]
        .as_str()
        .or_else(|| body["base64"].as_str())
        .filter(|s| !s.trim().is_empty())
    {
        match decode_base64(b64) {
            Ok(bytes) => st
                .engine
                .cactus
                .describe_image_bytes(&bytes, None, &opts, lang, kw),
            Err(e) => return error_json(st, req, 400, &format!("invalid base64 image: {e}")),
        }
    } else if let Some(path) = body["path"].as_str().filter(|s| !s.trim().is_empty()) {
        st.engine
            .cactus
            .describe_image(std::path::Path::new(path), None, &opts, lang, kw)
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
    let res = if let Some(b64) = body["audio"]
        .as_str()
        .or_else(|| body["base64"].as_str())
        .filter(|s| !s.trim().is_empty())
    {
        match decode_base64(b64) {
            Ok(bytes) => st
                .engine
                .cactus
                .transcribe_wav_bytes(&bytes, None, lang, kw, ts),
            Err(e) => return error_json(st, req, 400, &format!("invalid base64 audio: {e}")),
        }
    } else if let Some(path) = body["path"].as_str().filter(|s| !s.trim().is_empty()) {
        st.engine
            .cactus
            .transcribe_wav(std::path::Path::new(path), None, lang, kw, ts)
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
    let tools_str = match &body["tools"] {
        Value::String(s) => s.clone(),
        Value::Array(_) => body["tools"].to_string(),
        _ => "[]".to_string(),
    };
    let max_tokens = body["max_tokens"].as_u64().unwrap_or(256) as usize;
    match st
        .engine
        .cactus
        .complete(system, &tools_str, prompt, None, max_tokens)
    {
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
    match dreams_omnivore::devour(
        &[PathBuf::from(path)],
        ws,
        &b_root,
        dreams_omnivore::DEFAULT_MAX_STORAGE_BYTES,
    ) {
        Ok(rep) => send_json(
            st,
            req,
            200,
            &serde_json::to_value(&rep).unwrap_or_default(),
        ),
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
        reset_lr: body["reset_lr"].as_bool().unwrap_or(false),
        lr_override: body["lr"].as_f64().is_some(),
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
    send_json(
        st,
        req,
        200,
        &json!({ "stopping": true, "running": st.train_running.load(Ordering::Relaxed) }),
    );
}

fn api_grow(st: &Arc<State>, mut req: Request) {
    let body = match read_body(st, &mut req) {
        Ok(b) => b,
        Err((code, msg)) => return error_json(st, req, code, &msg),
    };
    let width = body["width"].as_u64().map(|x| x as usize);
    let layers = body["layers"]
        .as_u64()
        .map(|x| x as usize)
        .unwrap_or(if width.is_some() { 0 } else { 1 });
    let ffn = body["ffn"].as_u64().unwrap_or(0) as usize;
    let heads = body["heads"].as_u64().unwrap_or(0) as usize;
    let experts = body["experts"].as_u64().unwrap_or(0) as usize;
    let top_k = body["top_k"].as_u64().unwrap_or(2) as usize;
    let init = body["init"].as_str().unwrap_or("copy");
    let seed = body["seed"].as_u64().unwrap_or(42);
    match grow_live(
        &st.engine.cfg,
        layers,
        width,
        ffn,
        heads,
        experts,
        top_k,
        init,
        seed,
    ) {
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
            send_json(
                st,
                req,
                200,
                &json!({ "file": path.display().to_string(), "meta": meta, "report": rep }),
            );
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
        if ctx.is_some()
            || rope_theta.is_some()
            || rope_scale_type.is_some()
            || rope_scale_factor.is_some()
        {
            surgery::edit_config(
                &mut model,
                ctx,
                rope_theta,
                rope_scale_type,
                rope_scale_factor,
            )?;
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
        let bits = body["kv_bits"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or_else(|| st.engine.kv_quant().map_or(0, |q| q.key_bits as usize));
        let strat = body["kv_strategy"].as_str().unwrap_or("prod");
        st.engine.set_kv_override(bits, strat);
    }
    send_json(st, req, 200, &st.engine.status());
}

const PAGE: &str = r####"<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dreams.AI Studio</title>
<style>
:root{
  --bg:#0b1120;--bg2:#111827;--panel:#151f32;--panel2:#1b2840;--line:rgba(148,163,184,.18);
  --tint:rgba(148,163,184,.08);--txt:#e2e8f0;--muted:#94a3b8;--acc:#3b82f6;--acc2:#6366f1;
  --ok:#22c55e;--warn:#f59e0b;--bad:#ef4444;--shadow:0 10px 30px rgba(0,0,0,.35);--r:12px
}
html.light{
  --bg:#f1f5f9;--bg2:#e2e8f0;--panel:#ffffff;--panel2:#f8fafc;--line:rgba(15,23,42,.12);
  --tint:rgba(15,23,42,.04);--txt:#0f172a;--muted:#64748b;--shadow:0 8px 24px rgba(15,23,42,.08)
}
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:var(--bg);color:var(--txt);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.app{display:grid;grid-template-columns:280px 1fr;height:100vh;overflow:hidden}
aside.side{background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;padding:14px;gap:12px;overflow-y:auto}
.brand{display:flex;align-items:center;justify-content:space-between;gap:8px}
.brand-title{display:flex;align-items:center;gap:8px;font-weight:700;font-size:16px;letter-spacing:-.01em}
.dot{width:10px;height:10px;border-radius:99px;background:var(--warn);box-shadow:0 0 10px currentColor}
.dot.ok{background:var(--ok);color:var(--ok)}.dot.bad{background:var(--bad);color:var(--bad)}
.icon-btn{border:1px solid var(--line);background:var(--tint);color:var(--txt);border-radius:8px;padding:5px 9px;cursor:pointer;font-size:12px}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;padding:3px 9px;border-radius:999px;border:1px solid var(--line);background:var(--tint);color:var(--muted)}
.pill.ok{border-color:rgba(34,197,94,.45);color:var(--ok)}.pill.warn{border-color:rgba(245,158,11,.45);color:var(--warn)}
.side-card{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:10px 11px;display:flex;flex-direction:column;gap:8px}
.side-label{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600}
.meter-row{display:flex;justify-content:space-between;font-size:12px;gap:6px}
.bar{width:100%;height:7px;background:var(--line);border-radius:99px;overflow:hidden}
.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--acc),var(--acc2));transition:width .25s}
.bar i.warn{background:var(--warn)}.bar i.bad{background:var(--bad)}
.kv-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:11.5px}
.kv-cell{background:var(--tint);border:1px solid var(--line);border-radius:7px;padding:5px 7px}
.kv-cell span{display:block;color:var(--muted);font-size:10.5px}.kv-cell strong{font-size:12px}
.badges{display:flex;flex-wrap:wrap;gap:5px}
nav.tabs{display:flex;flex-direction:column;gap:5px}
nav.tabs button{display:flex;align-items:center;gap:9px;width:100%;text-align:left;padding:9px 11px;border-radius:9px;border:1px solid transparent;background:transparent;color:var(--txt);cursor:pointer;font-weight:600;font-size:13px;transition:.15s}
nav.tabs button:hover{background:var(--tint)}
nav.tabs button.active{background:linear-gradient(135deg,var(--acc),var(--acc2));color:#fff;box-shadow:0 4px 14px rgba(59,130,246,.32)}
main.main{display:flex;flex-direction:column;min-width:0;height:100vh;overflow:hidden}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:10px 18px;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
.topbar-left{display:flex;align-items:center;gap:10px;min-width:0}
#menu-btn{display:none}
.tab{display:none;flex:1;overflow-y:auto;padding:16px 20px;min-height:0}.tab.active{display:flex;flex-direction:column;gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:14px;box-shadow:var(--shadow)}
.card-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px;flex-wrap:wrap}
.card-title{font-weight:700;font-size:14px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start}
.mod-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(135px,1fr));gap:8px;margin-top:8px}
.mod{background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:9px;font-size:12px}
.mod strong{display:block;font-size:12.5px;text-transform:capitalize;margin-bottom:3px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.row input[type=text],.row input[type=number],.row select{min-width:0}
.grow{flex:1;min-width:180px}
textarea,input,select{font:inherit;color:var(--txt);background:var(--panel2);padding:7px 10px;border:1px solid var(--line);border-radius:8px;outline:none}
textarea:focus,input:focus,select:focus{border-color:var(--acc)}
button.btn{font:inherit;padding:7px 13px;cursor:pointer;border-radius:8px;border:1px solid var(--line);background:var(--panel2);color:var(--txt);font-weight:600;font-size:12.5px;transition:.15s}
button.btn:hover{border-color:var(--acc)}
button.btn.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
button.btn.danger{background:var(--bad);color:#fff;border-color:var(--bad)}
button.btn.sm{padding:4px 9px;font-size:11.5px}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{font-size:12px;padding:4px 10px;border-radius:999px;border:1px solid var(--line);background:var(--tint);color:var(--txt);cursor:pointer}
.chip:hover{border-color:var(--acc);color:var(--acc)}
/* Chat */
.chat-shell{display:flex;flex-direction:column;flex:1;min-height:0;gap:10px}
.chat-toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px 12px}
#scroll{flex:1;overflow-y:auto;padding-right:4px;min-height:180px}
#thread{display:flex;flex-direction:column;gap:12px;padding-block:4px}
.empty-state{margin:auto;text-align:center;max-width:520px;padding:28px 16px;color:var(--muted)}
.empty-state h2{color:var(--txt);margin:0 0 6px;font-size:18px}
.msg{white-space:pre-wrap;overflow-wrap:anywhere;padding:11px 14px;border-radius:12px;max-width:86%;box-shadow:0 2px 8px rgba(0,0,0,.12)}
.msg .meta{font-size:11px;color:var(--muted);margin-bottom:4px;font-weight:600}
.user{align-self:flex-end;background:linear-gradient(135deg,rgba(59,130,246,.22),rgba(99,102,241,.22));border:1px solid rgba(59,130,246,.35)}
.ai{align-self:flex-start;background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--acc)}
.err{border-color:var(--bad)!important;color:var(--bad)}
.composer{display:flex;gap:8px;align-items:flex-end;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:8px 10px}
.composer textarea{flex:1;border:none;background:transparent;padding:4px 6px;max-height:150px;resize:none}
.extract-drawer{display:none;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px}
.extract-drawer.open{display:block}
/* Agent */
.step{border-left:3px solid var(--acc);padding:9px 12px;margin:8px 0;background:var(--panel2);border-radius:8px;border:1px solid var(--line);border-left-width:3px}
.step-head{display:flex;justify-content:space-between;font-size:12px;font-weight:700;margin-bottom:4px}
/* Vision */
.cam-wrap{position:relative;width:100%;background:#020617;border-radius:10px;overflow:hidden;border:1px solid var(--line);margin-top:8px;min-height:180px;display:none}
.cam-wrap img,.cam-wrap video{display:block;width:100%;height:auto;max-height:360px;object-fit:contain}
.cam-wrap canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.det-list{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--bg2);padding:10px;border-radius:8px;font-size:12px;margin:6px 0 0;max-height:240px;overflow-y:auto;border:1px solid var(--line)}
/* Table & SVG */
.tbl-wrap{max-height:260px;overflow:auto;border:1px solid var(--line);border-radius:8px;margin-top:8px}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{position:sticky;top:0;background:var(--panel2);color:var(--muted);font-weight:600}
svg.chart{width:100%;height:150px;background:var(--bg2);border:1px solid var(--line);border-radius:8px;display:block}
.toast{position:fixed;right:18px;bottom:18px;background:var(--panel2);border:1px solid var(--acc);color:var(--txt);padding:9px 14px;border-radius:10px;box-shadow:var(--shadow);font-size:12.5px;z-index:99;display:none}
@media(max-width:940px){
  .app{grid-template-columns:1fr}
  aside.side{position:fixed;left:0;top:0;bottom:0;width:280px;z-index:50;transform:translateX(-100%);transition:.2s}
  aside.side.open{transform:translateX(0)}
  #menu-btn{display:inline-flex}
  .grid2{grid-template-columns:1fr}
}
</style></head>
<body>
<div class="app">
  <aside class="side" id="sidebar">
    <div class="brand">
      <div class="brand-title"><span class="dot" id="status-dot"></span>Dreams.AI Studio</div>
      <button class="icon-btn" id="theme-btn" type="button" title="Toggle theme">Theme</button>
    </div>
    <div class="pill" id="status-pill">Connecting…</div>

    <div class="side-card">
      <div class="side-label">Inference Engine</div>
      <select id="backend">
        <option value="auto">Auto (Local + Needle)</option>
        <option value="local">Local (dreams-core)</option>
        <option value="needle">Cactus Needle</option>
      </select>
      <div class="kv-grid" id="model-kpis">
        <div class="kv-cell"><span>Params</span><strong id="k-params">-</strong></div>
        <div class="kv-cell"><span>Val Loss</span><strong id="k-loss">-</strong></div>
        <div class="kv-cell"><span>Context</span><strong id="k-ctx">-</strong></div>
        <div class="kv-cell"><span>KV Cache</span><strong id="k-kv">-</strong></div>
      </div>
    </div>

    <div class="side-card">
      <div class="side-label">System Limits</div>
      <div class="meter-row"><span>RAM</span><span id="ram-txt">-</span></div>
      <div class="bar"><i id="ram-bar" style="width:0%"></i></div>
      <div class="meter-row"><span>Storage Cap (5 GB)</span><span id="disk-txt">- / 5120 MB</span></div>
      <div class="bar"><i id="disk-bar" style="width:0%"></i></div>
      <div class="meter-row"><span>Trainer</span><span id="train-mon">idle</span></div>
    </div>

    <div class="side-card">
      <div class="side-label">Cactus Multimodal</div>
      <div class="badges" id="cx-badges"><span class="pill">Checking…</span></div>
    </div>

    <nav class="tabs" id="nav-tabs">
      <button class="active" data-tab="chat">Chat &amp; Extract</button>
      <button data-tab="agent">Agents &amp; Tools</button>
      <button data-tab="cactus">Vision, Voice &amp; Needle</button>
      <button data-tab="devour">Data, Train &amp; Weights</button>
    </nav>
  </aside>

  <main class="main">
    <div class="topbar">
      <div class="topbar-left">
        <button class="icon-btn" id="menu-btn" type="button">Menu</button>
        <strong id="tab-title">Chat &amp; Structured Extraction</strong>
        <span class="pill" id="active-backend-pill">backend: auto</span>
      </div>
      <div class="row">
        <button id="toggle-extract" class="btn sm" type="button">JSON Extract</button>
        <button id="new" class="btn sm" type="button">New Chat</button>
      </div>
    </div>

    <section id="tab-chat" class="tab active">
      <div class="chat-toolbar">
        <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.7" style="width:62px"></label>
        <label>Max tokens <input id="maxtok" type="number" min="8" value="192" style="width:74px"></label>
        <label>KV Bits
          <select id="kv-bits"><option value="0">Dense f32</option><option value="2">TQ 2-bit</option><option value="4" selected>TQ 4-bit</option><option value="8">TQ 8-bit</option></select>
        </label>
        <label>Strategy
          <select id="kv-strat"><option value="prod" selected>Prod + MSE</option><option value="mse">MSE</option></select>
        </label>
        <button id="apply-kv" class="btn sm" type="button">Apply KV</button>
      </div>

      <div class="extract-drawer" id="extract-drawer">
        <div class="card-head">
          <span class="card-title">Constrained JSON Schema Extractor (<code>/api/extract</code>)</span>
          <div class="chips">
            <button class="chip ex-preset" data-kind="booking" type="button">Booking</button>
            <button class="chip ex-preset" data-kind="contact" type="button">Contact</button>
            <button class="chip ex-preset" data-kind="task" type="button">Task</button>
          </div>
        </div>
        <div class="grid2">
          <div>
            <div class="side-label" style="margin-bottom:4px">Source Text</div>
            <textarea id="ex-text" rows="3" style="width:100%">Booking for Amara for 3 nights in room 204.</textarea>
          </div>
          <div>
            <div class="side-label" style="margin-bottom:4px">JSON Schema</div>
            <textarea id="ex-schema" rows="3" style="width:100%">{"type":"object","properties":{"guest":{"type":"string","grounded":true},"nights":{"type":"integer","minimum":1,"maximum":30}},"required":["guest","nights"]}</textarea>
          </div>
        </div>
        <div class="row" style="margin-top:8px">
          <button id="ex-run" class="btn primary sm" type="button">Extract JSON</button>
          <span class="pill" id="ex-status">Ready</span>
        </div>
        <pre id="ex-out">Result will appear here.</pre>
      </div>

      <div class="chat-shell">
        <div id="scroll">
          <div id="thread">
            <div class="empty-state" id="chat-empty">
              <h2>Pure-Rust Intelligence Studio</h2>
              <p>Chat with the local TurboQuant transformer or Cactus Needle, run unrestricted tools, inspect live camera frames, or train directly within the 5 GB cap.</p>
              <div class="chips" style="justify-content:center;margin-top:10px">
                <button class="chip starter" type="button">Hello! What can you do?</button>
                <button class="chip starter" type="button">Explain TurboQuant KV compression briefly.</button>
                <button class="chip starter" type="button">Write a short Rust hello world snippet.</button>
              </div>
            </div>
          </div>
        </div>
        <form id="form" class="composer">
          <textarea id="box" rows="1" placeholder="Ask Dreams anything… (Enter to send, Shift+Enter for newline)" autofocus></textarea>
          <button id="send" class="btn primary" type="submit">Send</button>
        </form>
      </div>
    </section>

    <section id="tab-agent" class="tab">
      <div class="card">
        <div class="card-head">
          <span class="card-title">Workspace-Scoped Tool-Using Agent</span>
          <span class="pill ok">read · memory · calc (write/net require grant or approval)</span>
        </div>
        <div class="row">
          <select id="ag-brain"><option value="router">Router Brain (deterministic)</option><option value="local">Local Brain (constrained LLM + TQ)</option></select>
          <input id="ag-task" class="grow" type="text" placeholder="Run any task (e.g. calculate 17*23, list files, fetch https://example.com, describe image)…">
          <button id="ag-run" class="btn primary" type="button">Run Agent</button>
        </div>
        <div id="ag-approve-bar" style="display:none;margin-top:8px;padding:8px 10px;border:1px solid var(--warn);border-radius:8px;background:rgba(245,158,11,.1)"></div>
        <div class="chips" style="margin-top:8px">
          <button class="chip ag-ex" type="button">what is 17 * 23?</button>
          <button class="chip ag-ex" type="button">list files</button>
          <button class="chip ag-ex" type="button">what is the current time?</button>
          <button class="chip ag-ex" type="button">fetch https://example.com</button>
          <button class="chip ag-ex" type="button">describe image dreams_workspace/state/test_char.png</button>
        </div>
      </div>
      <div id="ag-out"></div>
    </section>

    <section id="tab-cactus" class="tab">
      <div class="grid2">
        <div class="card">
          <div class="card-head">
            <span class="card-title">Mirage Vision (Live Camera &amp; Image)</span>
            <button id="vis-raw-btn" class="btn sm" type="button">Raw JSON</button>
          </div>
          <div class="row">
            <button id="cam-toggle" class="btn primary sm" type="button">Start Live Camera</button>
            <label style="font-size:12px">Interval ms <input id="cam-ms" type="number" min="300" step="100" value="1200" style="width:74px"></label>
            <input id="vis-file" type="file" accept="image/png,image/bmp,.ppm" style="max-width:210px;font-size:12px">
          </div>
          <div class="row" style="margin-top:8px">
            <input id="vis-path" class="grow" type="text" value="dreams_workspace/state/test_char.png" placeholder="Server image path (PNG/BMP/PPM)…">
            <button id="vis-run" class="btn sm" type="button">Describe</button>
          </div>
          <div class="cam-wrap" id="cam-wrap">
            <video id="cam-video" autoplay playsinline muted></video>
            <img id="vis-preview" style="display:none" alt="Preview">
            <canvas id="vis-overlay"></canvas>
          </div>
          <canvas id="cam-cap" style="display:none"></canvas>
          <div id="vis-summary" style="margin-top:8px;font-size:12.5px">Ready.</div>
          <div class="det-list" id="vis-chips"></div>
          <pre id="vis-out" style="display:none">Ready.</pre>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px">
          <div class="card">
            <div class="card-head">
              <span class="card-title">Whistle Voice STT (Mic, Upload, or Path)</span>
              <button id="mic-btn" class="btn primary sm" type="button">Record Mic</button>
            </div>
            <div class="row">
              <input id="aud-path" class="grow" type="text" value="dreams_workspace/state/test_tone.wav" placeholder="Path to WAV audio file">
              <button id="aud-run" class="btn sm" type="button">Transcribe</button>
            </div>
            <div class="row" style="margin-top:8px">
              <input id="aud-file" type="file" accept=".wav,audio/wav" style="font-size:12px">
              <label style="font-size:12px"><input id="aud-ts" type="checkbox"> Word timestamps</label>
            </div>
            <pre id="aud-out">Ready.</pre>
          </div>

          <div class="card">
            <div class="card-head">
              <span class="card-title">Cactus Needle (Completion &amp; Tool Calling)</span>
              <button id="ndl-tools-toggle" class="btn sm" type="button">Tools JSON</button>
            </div>
            <div class="row">
              <input id="ndl-prompt" class="grow" type="text" placeholder="Ask Cactus Needle a question or tool prompt…">
              <button id="ndl-run" class="btn primary sm" type="button">Run</button>
            </div>
            <textarea id="ndl-tools" rows="3" style="width:100%;margin-top:8px;display:none" placeholder='Optional JSON tools array (leave blank for built-in reply tool)'></textarea>
            <pre id="ndl-out">Ready.</pre>
          </div>
        </div>
      </div>
    </section>

    <section id="tab-devour" class="tab">
      <div class="grid2">
        <div class="card">
          <div class="card-head">
            <span class="card-title">Categorized Dataset Library (Zero Skipping)</span>
            <span class="pill" id="dev-total-pill">-</span>
          </div>
          <div class="row">
            <input id="dev-path" class="grow" type="text" placeholder="File, archive (.tar/.zip/.gz/.parquet), or folder path…">
            <button id="dev-run" class="btn primary sm" type="button">Devour</button>
          </div>
          <div class="mod-grid" id="mod-grid"></div>
          <pre id="dev-out" style="max-height:130px">Ready.</pre>
        </div>

        <div class="card">
          <div class="card-head">
            <span class="card-title">Training &amp; Live Loss Curve</span>
            <span class="pill" id="tr-state-pill">idle</span>
          </div>
          <div class="row">
            <label style="font-size:12px">Steps <input id="tr-steps" type="number" min="1" value="100" style="width:72px"></label>
            <label style="font-size:12px">Min <input id="tr-mins" type="number" step="0.5" min="0" placeholder="auto" style="width:66px"></label>
            <label style="font-size:12px">LR <input id="tr-lr" type="number" step="0.0001" placeholder="auto" style="width:82px"></label>
            <label style="font-size:12px"><input id="tr-fresh" type="checkbox"> Fresh</label>
            <label style="font-size:12px"><input id="tr-reset-lr" type="checkbox"> Reset LR</label>
          </div>
          <div class="row" style="margin-top:8px">
            <button id="tr-start" class="btn primary sm" type="button">Start Training</button>
            <button id="tr-stop" class="btn danger sm" type="button">Graceful Stop</button>
          </div>
          <svg class="chart" id="loss-chart" viewBox="0 0 420 150" preserveAspectRatio="none" style="margin-top:8px"></svg>
          <pre id="tr-logs" style="max-height:130px">Loading…</pre>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <span class="card-title">Net2Net Growth &amp; Live Weight Surgery</span>
          <button id="wt-inspect" class="btn sm" type="button">Inspect Weights</button>
        </div>
        <div class="row">
          <label style="font-size:12px">+Layers <input id="gr-layers" type="number" min="0" value="1" style="width:56px"></label>
          <label style="font-size:12px">Width <input id="gr-width" type="number" min="0" placeholder="auto" style="width:68px"></label>
          <label style="font-size:12px">+FFN <input id="gr-ffn" type="number" min="0" value="0" style="width:64px"></label>
          <label style="font-size:12px">MoE Experts <input id="gr-exp" type="number" min="0" value="0" style="width:64px"></label>
          <button id="gr-run" class="btn sm" type="button">Grow Model</button>
          <span style="width:1px;height:20px;background:var(--line)"></span>
          <input id="wt-pat" type="text" placeholder="Tensor pattern (blank=all)…" style="width:170px">
          <input id="wt-thresh" type="number" step="0.001" min="0" value="0.005" style="width:82px">
          <button id="wt-prune" class="btn sm" type="button">Prune</button>
          <input id="wt-scale" type="number" step="0.05" value="1.0" style="width:72px">
          <button id="wt-scale-btn" class="btn sm" type="button">Scale</button>
          <input id="wt-ctx" type="number" min="16" placeholder="new ctx" style="width:82px">
          <button id="wt-ctx-btn" class="btn sm" type="button">Set Ctx</button>
        </div>
        <div class="tbl-wrap" id="wt-table-wrap" style="display:none">
          <table><thead><tr><th>Tensor</th><th>Len</th><th>RMS</th><th>L2 Norm</th><th>Range</th><th>Sparsity</th></tr></thead><tbody id="wt-tbody"></tbody></table>
        </div>
        <pre id="wt-out" style="max-height:140px">Click "Inspect Weights" to inspect tensor norms and sparsity.</pre>
      </div>
    </section>
  </main>
</div>
<div class="toast" id="toast"></div>

<script>
const _urlTok=new URLSearchParams(location.search).get('token');
if(_urlTok){localStorage.setItem('dreams_token',_urlTok);}
let tok=_urlTok||localStorage.getItem('dreams_token')||'';
const hdr=()=>tok?{'Content-Type':'application/json','Authorization':'Bearer '+tok}:{'Content-Type':'application/json'};
const $=(id)=>document.getElementById(id);
const esc=(s)=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const thread=$('thread'),scroll=$('scroll'),box=$('box'),send=$('send');
const history=[];let ctrl=null,camStream=null,camTimer=null,visBusy=false,micRec=null,lastVis=null;

function toast(msg){const t=$('toast');t.textContent=msg;t.style.display='block';clearTimeout(t._tm);t._tm=setTimeout(()=>t.style.display='none',2800);}
if(localStorage.getItem('dreams_theme')==='light')document.documentElement.classList.add('light');
$('theme-btn').onclick=()=>{document.documentElement.classList.toggle('light');localStorage.setItem('dreams_theme',document.documentElement.classList.contains('light')?'light':'dark');};
$('menu-btn').onclick=()=>$('sidebar').classList.toggle('open');

const TAB_TITLES={chat:'Chat & Structured Extraction',agent:'Agents & Unrestricted Tools',cactus:'Mirage Vision, Whistle Voice & Needle',devour:'Data Library, Training & Weight Lab'};
document.querySelectorAll('#nav-tabs button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('#nav-tabs button').forEach(x=>x.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  b.classList.add('active');$('tab-'+b.dataset.tab).classList.add('active');
  $('tab-title').textContent=TAB_TITLES[b.dataset.tab]||b.textContent;
  $('sidebar').classList.remove('open');
});

function renderLossChart(evs){
  const svg=$('loss-chart');
  const pts=evs.filter(e=>e.event==='step'&&typeof e.loss==='number');
  const valPts=evs.filter(e=>e.event==='eval'&&typeof e.val_loss==='number');
  if(!pts.length&&!valPts.length){svg.innerHTML='<text x="50%" y="50%" text-anchor="middle" fill="#94a3b8" font-size="12">No training steps logged yet</text>';return;}
  const allY=pts.map(p=>p.loss).concat(valPts.map(p=>p.val_loss)).concat(valPts.filter(p=>typeof p.val_ema==='number').map(p=>p.val_ema));
  const minY=Math.min(...allY)*0.96,maxY=Math.max(...allY)*1.04||1;
  const W=420,H=150,pad=16;
  const mapX=(i,n)=>pad+(n<=1?0:(i/(n-1))*(W-2*pad));
  const mapY=(y)=>H-pad-((y-minY)/(maxY-minY||1))*(H-2*pad);
  const path=pts.map((p,i)=>(i?'L':'M')+mapX(i,pts.length).toFixed(1)+','+mapY(p.loss).toFixed(1)).join(' ');
  const emaPath=pts.filter(p=>typeof p.ema==='number').map((p,i,a)=>(i?'L':'M')+mapX(i,a.length).toFixed(1)+','+mapY(p.ema).toFixed(1)).join(' ');
  const valPath=valPts.map((p,i)=>(i?'L':'M')+mapX(i,valPts.length).toFixed(1)+','+mapY(p.val_ema??p.val_loss).toFixed(1)).join(' ');
  const last=pts[pts.length-1];
  const lastVal=valPts[valPts.length-1];
  const lbl=(last?`tr=${last.loss.toFixed(2)} ema=${(last.ema??last.loss).toFixed(2)}`:'')+(lastVal?` · val=${lastVal.val_loss.toFixed(2)}`:'');
  const tunerNote=[...evs].reverse().find(e=>e.tuner_reason||e.tuner_action);
  const noteTxt=tunerNote?` | ${tunerNote.tuner_reason||tunerNote.tuner_action}`:'';
  svg.innerHTML=`<path d="${path}" fill="none" stroke="#3b82f6" stroke-width="1.8" opacity=".8"/>`+
    `<path d="${emaPath}" fill="none" stroke="#22c55e" stroke-width="1.6" stroke-dasharray="4 3"/>`+
    (valPts.length?`<path d="${valPath}" fill="none" stroke="#f59e0b" stroke-width="2"/>`:'')+
    `<text x="10" y="14" fill="#94a3b8" font-size="10.5">${esc(lbl+noteTxt).slice(0,82)}</text>`;
}

async function refresh(){
  try{
    const [s,lg,mt]=await Promise.all([
      fetch('/api/status',{headers:hdr()}).then(r=>r.json()),
      fetch('/api/train/logs',{headers:hdr()}).then(r=>r.json()),
      fetch('/api/metrics',{headers:hdr()}).then(r=>r.json())
    ]);
    if(s.backend && document.activeElement!==$('backend')) $('backend').value=s.backend;
    const dot=$('status-dot'),pill=$('status-pill');
    if(s.ready){
      dot.className='dot ok';
      pill.className='pill ok';
      pill.textContent=s.local_ready?`Ready · ${(s.params/1e6).toFixed(2)}M (${s.active_backend})`:`Needle Active`;
    }else{
      dot.className='dot bad';pill.className='pill warn';pill.textContent='No weights ready';
    }
    $('active-backend-pill').textContent=`backend: ${s.active_backend||'none'}`;
    $('k-params').textContent=s.params?`${(s.params/1e6).toFixed(2)}M`:'-';
    $('k-loss').textContent=typeof s.val_loss==='number'?s.val_loss.toFixed(3):'-';
    $('k-ctx').textContent=s.ctx||'-';
    $('k-kv').textContent=s.kv_cache?(s.kv_cache.mode==='turboquant'?`TQ ${s.kv_cache.key_bits}b (${s.kv_cache.kv_strategy})`:'Dense f32'):'-';

    if(mt.ram){
      const pct=mt.ram.total_mb?Math.round((mt.ram.used_mb/mt.ram.total_mb)*100):0;
      const rb=$('ram-bar');rb.style.width=pct+'%';rb.className=pct>85?'bad':pct>70?'warn':'';
      $('ram-txt').textContent=`${mt.ram.used_mb}/${mt.ram.total_mb} MB`;
    }
    if(mt.disk){
      const pct=Math.min(100,Math.round((mt.disk.used_mb/mt.disk.cap_mb)*100));
      const db=$('disk-bar');db.style.width=pct+'%';db.className=pct>90?'bad':pct>75?'warn':'';
      $('disk-txt').textContent=`${mt.disk.used_mb.toFixed(0)} / ${mt.disk.cap_mb.toFixed(0)} MB`;
    }
    if(mt.devoured){
      let totB=0,totF=0;
      const entries=Object.entries(mt.devoured);
      entries.forEach(([,v])=>{totB+=v.bytes;totF+=v.files;});
      $('dev-total-pill').textContent=`${totF} files · ${(totB/1048576).toFixed(1)} MB`;
      $('mod-grid').innerHTML=entries.map(([k,v])=>{
        const pct=totB?Math.round((v.bytes/totB)*100):0;
        return `<div class="mod"><strong>${esc(k)}</strong>${v.files} files · ${(v.bytes/1048576).toFixed(2)} MB<div class="bar" style="margin-top:5px"><i style="width:${pct}%"></i></div></div>`;
      }).join('');
    }
    const evs=lg.events||[];
    const last=[...evs].reverse().find(e=>e.event==='step'||e.event==='eval'||e.event==='end');
    const trState=lg.running?'RUNNING':'idle';
    $('train-mon').textContent=trState+(last?` · step ${last.step??last.steps??'?'} · loss ${last.loss!==undefined?last.loss.toFixed(3):'-'}`:'');
    $('tr-state-pill').textContent=trState;$('tr-state-pill').className='pill '+(lg.running?'warn':'');
    $('tr-logs').textContent=evs.slice(-14).map(e=>JSON.stringify(e)).join('\n')||'No training logs yet.';
    renderLossChart(evs);
    const cx=s.cactus||{};
    $('cx-badges').innerHTML=[['DLL',cx.native_loaded],['Needle',!!cx.needle_weights],['Mirage',!!cx.mirage_weights],['Whistle',!!cx.whistle_weights]]
      .map(([k,ok])=>`<span class="pill ${ok?'ok':''}">${k}: ${ok?'ok':'off'}</span>`).join('');
  }catch(e){$('status-pill').textContent='Offline: '+e.message;$('status-dot').className='dot bad';}
}

$('apply-kv').onclick=$('backend').onchange=async()=>{
  await fetch('/api/config',{method:'POST',headers:hdr(),body:JSON.stringify({
    backend:$('backend').value,kv_bits:parseInt($('kv-bits').value||'0',10),kv_strategy:$('kv-strat').value
  })});
  toast('Engine / KV settings updated');refresh();
};

function addMsg(role,txt,meta){
  $('chat-empty')?.remove();
  const d=document.createElement('div');d.className='msg '+role;
  const m=document.createElement('div');m.className='meta';m.textContent=meta||(role==='user'?'You':'Dreams');
  const b=document.createElement('div');b.textContent=txt;
  d.append(m,b);thread.append(d);scroll.scrollTop=scroll.scrollHeight;return b;
}

async function ask(override){
  const text=(override??box.value).trim();if(!text)return;if(!override)box.value='';
  history.push({role:'user',content:text});addMsg('user',text,'You');
  const el=addMsg('ai','…','Dreams · thinking');let reply='';ctrl=new AbortController();send.textContent='Stop';
  const t0=performance.now();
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
    el.previousSibling.textContent=`Dreams · ${((performance.now()-t0)/1000).toFixed(2)}s`;
    if(reply)history.push({role:'assistant',content:reply});
  }catch(e){if(e.name!=='AbortError'){el.parentElement.classList.add('err');el.textContent=e.message;history.pop();}}
  finally{ctrl=null;send.textContent='Send';refresh();}
}
$('form').onsubmit=(e)=>{e.preventDefault();if(ctrl)ctrl.abort();else ask();};
box.onkeydown=(e)=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();if(!ctrl)$('form').requestSubmit();}};
document.querySelectorAll('.starter').forEach(b=>b.onclick=()=>ask(b.textContent));
$('new').onclick=()=>{ctrl?.abort();history.length=0;thread.replaceChildren();toast('Started new chat');box.focus();};

$('toggle-extract').onclick=()=>$('extract-drawer').classList.toggle('open');
const EX_PRESETS={
  booking:{t:'Booking for Amara for 3 nights in room 204.',s:'{"type":"object","properties":{"guest":{"type":"string","grounded":true},"nights":{"type":"integer","minimum":1,"maximum":30}},"required":["guest","nights"]}'},
  contact:{t:'Contact Priya Rao at priya@example.org for the Rust team.',s:'{"type":"object","properties":{"name":{"type":"string","grounded":true},"email":{"type":"string","grounded":true}},"required":["name","email"]}'},
  task:{t:'Deploy service v2 with priority high and retries 3.',s:'{"type":"object","properties":{"priority":{"enum":["low","medium","high"]},"retries":{"type":"integer","minimum":0,"maximum":10}},"required":["priority","retries"]}'}
};
document.querySelectorAll('.ex-preset').forEach(b=>b.onclick=()=>{const p=EX_PRESETS[b.dataset.kind];$('ex-text').value=p.t;$('ex-schema').value=p.s;});
$('ex-run').onclick=async()=>{
  $('ex-status').textContent='Extracting…';
  try{
    const schema=JSON.parse($('ex-schema').value);
    const r=await fetch('/api/extract',{method:'POST',headers:hdr(),body:JSON.stringify({text:$('ex-text').value,schema,max_tokens:96})});
    const j=await r.json();if(!r.ok)throw new Error(j.error?.message||JSON.stringify(j));
    $('ex-status').textContent='Valid JSON';$('ex-out').textContent=JSON.stringify(j.data,null,2);
  }catch(e){$('ex-status').textContent='Error';$('ex-out').textContent=e.message;}
};

document.querySelectorAll('.ag-ex').forEach(b=>b.onclick=()=>{$('ag-task').value=b.textContent;});
$('ag-run').onclick=async()=>{
  const out=$('ag-out'),bar=$('ag-approve-bar');out.innerHTML='<div class="card">Running agent…</div>';
  let done=false;
  const poll=setInterval(async()=>{
    if(done)return;
    try{
      const pr=await fetch('/api/agent/pending',{headers:hdr()});
      if(!pr.ok)return;
      const pj=await pr.json();
      const item=(pj.pending||[])[0];
      if(item){
        bar.style.display='block';
        bar.innerHTML=`<strong>Approval needed:</strong> <code>${esc(item.tool)}</code> (${esc(item.perm)}) — <code>${esc(JSON.stringify(item.args))}</code> <button class="btn primary sm" id="ag-ap-yes" type="button">Allow</button> <button class="btn danger sm" id="ag-ap-no" type="button">Deny</button>`;
        $('ag-ap-yes').onclick=async()=>{bar.style.display='none';await fetch('/api/agent/approve',{method:'POST',headers:hdr(),body:JSON.stringify({id:item.id,allow:true})});};
        $('ag-ap-no').onclick=async()=>{bar.style.display='none';await fetch('/api/agent/approve',{method:'POST',headers:hdr(),body:JSON.stringify({id:item.id,allow:false})});};
      }else{bar.style.display='none';}
    }catch(_){}
  },400);
  try{
    const r=await fetch('/api/agent',{method:'POST',headers:hdr(),body:JSON.stringify({task:$('ag-task').value,brain:$('ag-brain').value,allow_prompt:true})});
    const j=await r.json();if(!r.ok)throw new Error(j.error?.message||JSON.stringify(j));
    out.innerHTML=`<div class="card"><div class="card-head"><span class="card-title">Final Answer (${esc(j.status)} · ${esc(j.brain)} · ${j.seconds}s)</span></div><pre>${esc(j.final||'(no final text)')}</pre></div>`+
      (j.steps||[]).map(s=>`<div class="step"><div class="step-head"><span>Step ${s.i} · ${esc(s.kind)} ${esc(s.name||'')}</span><span>${s.seconds}s</span></div><pre>${esc(JSON.stringify(s.args||{}))}\n→ ${esc(s.observation||'')}</pre></div>`).join('');
  }catch(e){out.innerHTML=`<div class="card err">${esc(e.message)}</div>`;}
  finally{done=true;clearInterval(poll);bar.style.display='none';}
};

function normBox(b,W,H){
  let [x1,y1,x2,y2]=b;
  if(x1<=1&&y1<=1&&x2<=1&&y2<=1){return [x1*W,y1*H,(x2>x1?(x2-x1)*W:x2*W),(y2>y1?(y2-y1)*H:y2*H)];}
  if(x2<=1000&&y2<=1000&&x2>x1&&y2>y1){return [(x1/1000)*W,(y1/1000)*H,((x2-x1)/1000)*W,((y2-y1)/1000)*H];}
  if(x2>x1&&y2>y1){return [x1,y1,x2-x1,y2-y1];}
  return [x1,y1,x2,y2];
}

function drawOverlay(res){
  lastVis=res;
  const v=$('cam-video'),img=$('vis-preview'),ov=$('vis-overlay');
  const W=camStream?(v.videoWidth||640):(img.naturalWidth||640);
  const H=camStream?(v.videoHeight||480):(img.naturalHeight||480);
  ov.width=W;ov.height=H;
  const ctx=ov.getContext('2d');ctx.clearRect(0,0,W,H);
  ctx.lineWidth=2;ctx.font='bold 13px system-ui,sans-serif';
  const drawOne=(b,lbl,color,mask)=>{
    const [x,y,w,h]=normBox(b,W,H);
    if(Array.isArray(mask)&&mask.length>=6){
      ctx.beginPath();
      for(let i=0;i+1<mask.length;i+=2){
        const px=(mask[i]<=1000?mask[i]/1000*W:mask[i]),py=(mask[i+1]<=1000?mask[i+1]/1000*H:mask[i+1]);
        i===0?ctx.moveTo(px,py):ctx.lineTo(px,py);
      }
      ctx.closePath();ctx.fillStyle=color+'26';ctx.fill();ctx.strokeStyle=color;ctx.stroke();
    }
    ctx.strokeStyle=color;ctx.fillStyle=color+'1f';ctx.fillRect(x,y,w,h);ctx.strokeRect(x,y,w,h);
    const tw=ctx.measureText(lbl).width+10;
    ctx.fillStyle=color;ctx.fillRect(x,Math.max(0,y-20),tw,20);
    ctx.fillStyle='#000';ctx.fillText(lbl,x+5,Math.max(15,y-5));
  };
  for(const d of (res.objects||res.detections||res.boxes||[])){
    const b=d.bbox||d.box||[d.x||0,d.y||0,d.w||0,d.h||0];
    const lbl=`${d.name||d.label||d.class||'obj'}${d.score!==undefined?' '+Math.round(d.score*100)+'%':''}`;
    drawOne(b,lbl,'#22c55e',d.mask);
  }
  for(const t of (res.text||[])){
    if(t.bbox) drawOne(t.bbox,`OCR: "${t.string||''}"`,'#f59e0b',null);
  }
  const scene=res.scene?Object.entries(res.scene).map(([k,v])=>`${k}: ${v}`).join(', '):'';
  $('vis-summary').innerHTML=`<div><strong>Scene:</strong> ${esc(scene||'—')}</div><div><strong>Reasoning:</strong> ${esc(res.reasoning||res.description||'—')}</div>`;
  const chips=[];
  (res.objects||[]).forEach(o=>chips.push(`<span class="pill ok">${esc(o.name)} (${Math.round((o.score||0)*100)}%)</span>`));
  (res.text||[]).forEach(t=>chips.push(`<span class="pill warn">text: "${esc(t.string)}"</span>`));
  $('vis-chips').innerHTML=chips.join('');
}

$('vis-raw-btn').onclick=()=>{const el=$('vis-out');el.style.display=el.style.display==='none'?'block':'none';};
async function runVisionBody(body){
  $('vis-summary').textContent='Analyzing image…';
  try{
    const r=await fetch('/api/vision',{method:'POST',headers:hdr(),body:JSON.stringify(body)});
    const j=await r.json();$('vis-out').textContent=JSON.stringify(j,null,2);
    if(!r.ok)throw new Error(j.error?.message||JSON.stringify(j));
    drawOverlay(j);
  }catch(e){$('vis-summary').innerHTML=`<span class="err">${esc(e.message)}</span>`;}
}
$('vis-run').onclick=()=>runVisionBody({path:$('vis-path').value});
$('vis-file').onchange=()=>{
  const f=$('vis-file').files?.[0];if(!f)return;
  const rd=new FileReader();
  rd.onload=()=>{
    $('cam-wrap').style.display='block';$('cam-video').style.display='none';
    const img=$('vis-preview');img.style.display='block';
    img.onload=()=>runVisionBody({image:rd.result});
    img.src=rd.result;
  };
  rd.readAsDataURL(f);
};

async function sendCamFrame(){
  if(visBusy||!camStream)return;visBusy=true;
  try{
    const v=$('cam-video'),cap=$('cam-cap');if(!v.videoWidth)return;
    cap.width=Math.min(640,v.videoWidth);cap.height=Math.round(cap.width*(v.videoHeight/v.videoWidth));
    cap.getContext('2d').drawImage(v,0,0,cap.width,cap.height);
    await runVisionBody({image:cap.toDataURL('image/png')});
  }finally{visBusy=false;}
}
$('cam-toggle').onclick=async()=>{
  if(camStream){
    clearInterval(camTimer);camTimer=null;camStream.getTracks().forEach(t=>t.stop());camStream=null;
    $('cam-wrap').style.display='none';$('cam-toggle').textContent='Start Live Camera';return;
  }
  try{
    camStream=await navigator.mediaDevices.getUserMedia({video:true});
    $('vis-preview').style.display='none';$('cam-video').style.display='block';
    $('cam-video').srcObject=camStream;$('cam-wrap').style.display='block';$('cam-toggle').textContent='Stop Live Camera';
    camTimer=setInterval(sendCamFrame,Math.max(300,parseInt($('cam-ms').value||'1200',10)));
  }catch(e){$('vis-summary').innerHTML=`<span class="err">Camera failed: ${esc(e.message)}</span>`;}
};

function encodeWav16k(chunks,inRate){
  const len=chunks.reduce((a,c)=>a+c.length,0),merged=new Float32Array(len);let off=0;
  for(const c of chunks){merged.set(c,off);off+=c.length;}
  const ratio=inRate/16000,outLen=Math.max(1,Math.round(merged.length/ratio));
  const buf=new ArrayBuffer(44+outLen*2),v=new DataView(buf);
  const ws=(o,s)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));};
  ws(0,'RIFF');v.setUint32(4,36+outLen*2,true);ws(8,'WAVEfmt ');v.setUint32(16,16,true);
  v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true);v.setUint32(28,32000,true);
  v.setUint16(32,2,true);v.setUint16(34,16,true);ws(36,'data');v.setUint32(40,outLen*2,true);
  for(let i=0;i<outLen;i++){const s=Math.max(-1,Math.min(1,merged[Math.min(merged.length-1,Math.floor(i*ratio))]));v.setInt16(44+i*2,s<0?s*32768:s*32767,true);}
  return new Blob([buf],{type:'audio/wav'});
}
$('mic-btn').onclick=async()=>{
  if(micRec){micRec.stop();return;}
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:true});
    const ac=new (window.AudioContext||window.webkitAudioContext)();
    const src=ac.createMediaStreamSource(stream),proc=ac.createScriptProcessor(4096,1,1),chunks=[];
    proc.onaudioprocess=(e)=>chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(proc);proc.connect(ac.destination);
    $('mic-btn').textContent='Stop Mic';$('mic-btn').className='btn danger sm';$('aud-out').textContent='Recording… click Stop Mic to transcribe.';
    micRec={stop:()=>{
      proc.disconnect();src.disconnect();stream.getTracks().forEach(t=>t.stop());ac.close();micRec=null;
      $('mic-btn').textContent='Record Mic';$('mic-btn').className='btn primary sm';
      const wav=encodeWav16k(chunks,ac.sampleRate),rd=new FileReader();
      rd.onload=()=>postJson('/api/audio',{audio:rd.result,word_timestamps:$('aud-ts').checked},$('aud-out'));
      rd.readAsDataURL(wav);
    }};
  }catch(e){$('aud-out').textContent='Mic failed: '+e.message;}
};

async function postJson(url,body,el){
  el.textContent='Running…';
  try{const r=await fetch(url,{method:'POST',headers:hdr(),body:JSON.stringify(body)});el.textContent=JSON.stringify(await r.json(),null,2);refresh();}
  catch(e){el.textContent='Error: '+e.message;}
}
$('aud-run').onclick=()=>{
  const ts=$('aud-ts').checked,f=$('aud-file').files?.[0];
  if(f){const rd=new FileReader();rd.onload=()=>postJson('/api/audio',{audio:rd.result,word_timestamps:ts},$('aud-out'));rd.readAsDataURL(f);}
  else{postJson('/api/audio',{path:$('aud-path').value,word_timestamps:ts},$('aud-out'));}
};
$('ndl-tools-toggle').onclick=()=>{const el=$('ndl-tools');el.style.display=el.style.display==='none'?'block':'none';};
$('ndl-run').onclick=()=>postJson('/api/cactus/complete',{prompt:$('ndl-prompt').value,tools:$('ndl-tools').value||'[]'},$('ndl-out'));
$('dev-run').onclick=()=>postJson('/api/devour',{path:$('dev-path').value},$('dev-out'));
$('tr-start').onclick=()=>postJson('/api/train/start',{
  steps:parseInt($('tr-steps').value||'100',10)||null,
  minutes:parseFloat($('tr-mins').value||'')||null,
  lr:parseFloat($('tr-lr').value||'')||null,
  fresh:$('tr-fresh').checked,
  reset_lr:$('tr-reset-lr').checked
},$('tr-logs'));
$('tr-stop').onclick=()=>postJson('/api/train/stop',{},$('tr-logs'));
$('gr-run').onclick=()=>postJson('/api/grow',{
  layers:parseInt($('gr-layers').value||'0',10),width:($('gr-width').value?parseInt($('gr-width').value,10):null),ffn:parseInt($('gr-ffn').value||'0',10),experts:parseInt($('gr-exp').value||'0',10)
},$('wt-out'));
$('wt-inspect').onclick=async()=>{
  const j=await fetch('/api/weights/inspect',{headers:hdr()}).then(r=>r.json());
  if(j.report?.tensors){
    $('wt-table-wrap').style.display='block';
    $('wt-tbody').innerHTML=j.report.tensors.map(t=>`<tr><td><code>${esc(t.name)}</code></td><td>${t.len.toLocaleString()}</td><td>${t.rms.toFixed(4)}</td><td>${t.l2_norm.toFixed(2)}</td><td>[${t.min.toFixed(3)}, ${t.max.toFixed(3)}]</td><td>${(t.sparsity*100).toFixed(2)}%</td></tr>`).join('');
  }
  $('wt-out').textContent=JSON.stringify({file:j.file,total_params:j.report?.total_params,overall_sparsity:j.report?.overall_sparsity,cfg:j.report?.cfg},null,2);
};
$('wt-prune').onclick=()=>postJson('/api/weights/prune',{threshold:parseFloat($('wt-thresh').value||'0.005'),filter:$('wt-pat').value||null},$('wt-out'));
$('wt-scale-btn').onclick=()=>postJson('/api/weights/edit',{pattern:$('wt-pat').value||'wq',scale:parseFloat($('wt-scale').value||'1.0')},$('wt-out'));
$('wt-ctx-btn').onclick=()=>postJson('/api/weights/edit',{ctx:parseInt($('wt-ctx').value||'256',10)},$('wt-out'));

refresh();setInterval(refresh,3500);
</script></body></html>"####;

fn check_post_security(
    st: &State,
    req: &Request,
    path: &str,
) -> std::result::Result<(), (u16, String)> {
    if !matches!(
        req.method(),
        Method::Post | Method::Put | Method::Delete | Method::Patch
    ) {
        return Ok(());
    }
    let ct = header_value(req, "Content-Type").unwrap_or_default();
    if !ct.to_ascii_lowercase().starts_with("application/json") {
        return Err((415, "Content-Type must be application/json".into()));
    }
    if let Some(sfs) = header_value(req, "Sec-Fetch-Site") {
        if sfs.trim().eq_ignore_ascii_case("cross-site") {
            return Err((403, "cross-site request rejected".into()));
        }
    }
    if let Some(origin) = header_value(req, "Origin") {
        let host_hdr = header_value(req, "Host");
        let is_agent_or_cred = is_agent_or_credentialed(st, path);
        let allowed = if st.opts.cors_origins.is_empty() {
            is_same_origin(st, &origin, host_hdr.as_deref())
        } else {
            st.opts.cors_origins.iter().any(|x| x == &origin)
                || (st.opts.cors_origins.iter().any(|x| x == "*") && !is_agent_or_cred)
        };
        if !allowed {
            return Err((403, "cross-origin POST rejected".into()));
        }
    }
    Ok(())
}

fn handle(st: Arc<State>, req: Request) {
    let url = req.url().to_string();
    let path = url.split('?').next().unwrap_or("/").to_string();
    let method = req.method().clone();
    if !is_host_allowed(&st, &req) {
        return error_json(&st, req, 403, "forbidden Host header");
    }
    if method == Method::Options {
        let mut resp = Response::empty(StatusCode(204));
        for h in cors_for_path(&st, &req, &path) {
            resp.add_header(h);
        }
        let _ = req.respond(resp);
        return;
    }
    if path == "/" && method == Method::Get {
        return send(
            &st,
            req,
            200,
            "text/html; charset=utf-8",
            PAGE.as_bytes().to_vec(),
        );
    }
    if path == "/api/health" && method == Method::Get {
        return send_json(&st, req, 200, &json!({"ok": true}));
    }
    if path == "/api/studio/config" && method == Method::Get {
        return send_json(
            &st,
            req,
            200,
            &json!({"studio": "rust", "demo": false, "auth_required": st.opts.token.is_some(), "cactus": st.engine.cactus.status_json()}),
        );
    }
    if !authorised(&st, &req) {
        let mut resp = Response::from_data(
            serde_json::to_vec(
                &json!({"error": {"message": "missing or wrong access token", "code": 401}}),
            )
            .unwrap_or_default(),
        )
        .with_status_code(StatusCode(401));
        resp.add_header(header("Content-Type", "application/json"));
        resp.add_header(header("WWW-Authenticate", "Bearer"));
        for h in cors_for_path(&st, &req, &path) {
            resp.add_header(h);
        }
        let _ = req.respond(resp);
        return;
    }
    if let Err((code, msg)) = check_post_security(&st, &req, &path) {
        return error_json(&st, req, code, &msg);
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
        (Method::Get, "/api/cactus/status") => {
            send_json(&st, req, 200, &st.engine.cactus.status_json())
        }
        (Method::Get, "/v1/models") => send_json(
            &st,
            req,
            200,
            &json!({"object": "list", "data": [{"id": "dreams", "object": "model", "created": now_unix(), "owned_by": "local"}]}),
        ),
        (Method::Post, "/v1/chat/completions") => chat_completions(&st, req),
        (Method::Post, "/api/chat") => api_chat(&st, req),
        (Method::Post, "/api/agent") => api_agent(&st, req),
        (Method::Get, "/api/agent/pending") => api_agent_pending(&st, req),
        (Method::Post, "/api/agent/approve") => api_agent_approve(&st, req),
        (Method::Post, "/api/extract") => api_extract(&st, req),
        (Method::Post, "/api/vision") => api_vision(&st, req),
        (Method::Post, "/api/audio") => api_audio(&st, req),
        (Method::Post, "/api/cactus/complete") => api_cactus_complete(&st, req),
        (Method::Post, "/api/devour") => api_devour(&st, req),
        _ => error_json(&st, req, 404, "no such route"),
    }
}

/// Serve until `stop` is set. A background thread swaps in newly promoted models.
pub fn run(
    server: Server,
    engine: Arc<Engine>,
    opts: ServeOpts,
    stop: Arc<AtomicBool>,
) -> Result<()> {
    let _ = engine.reload_if_changed();
    let train_stop = Arc::new(AtomicBool::new(false));
    let st = Arc::new(State {
        engine: engine.clone(),
        opts,
        sessions: Mutex::new(VecDeque::new()),
        active: AtomicUsize::new(0),
        train_running: Arc::new(AtomicBool::new(false)),
        train_stop: train_stop.clone(),
        pending_approvals: Mutex::new(HashMap::new()),
    });
    {
        let (engine, stop, train_stop) = (engine.clone(), stop.clone(), train_stop.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_secs(2));
                let _ = engine.reload_if_changed();
            }
            train_stop.store(true, Ordering::Relaxed);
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
        assert_eq!(
            turns,
            vec![
                Msg::new("user", "hi\nthere"),
                Msg::new("assistant", "hello"),
                Msg::new("user", "x")
            ]
        );
        assert!(
            ct_eq("abc", "abc") && !ct_eq("abc", "abd") && !ct_eq("abc", "abcd") && !ct_eq("", "a")
        );
        assert!(is_loopback("127.0.0.1") && !is_loopback("0.0.0.0"));
        assert_eq!(
            decode_base64("data:image/png;base64,SGVsbG8=").unwrap(),
            b"Hello"
        );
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
    fn enforces_auth_cors_host_csrf_policy_and_path_scoping() {
        let ws = std::env::temp_dir().join(format!("dreams_serve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        let mut cfg = Config::new(&ws);
        cfg.set("generation.backend", "local");
        let engine = Arc::new(Engine::new(cfg));

        // --no-auth with --lan / non-loopback must be refused
        assert!(options(&engine, Some("0.0.0.0"), Some(0), true, true).is_err());
        // --no-auth on loopback works
        assert!(options(&engine, Some("127.0.0.1"), Some(0), false, true)
            .unwrap()
            .token
            .is_none());

        // Default requires token and persists it into config.json
        let opts = options(&engine, Some("127.0.0.1"), Some(0), false, false).unwrap();
        let tok = opts.token.clone().expect("token generated by default");
        let persisted = Config::load(&ws).unwrap();
        assert_eq!(persisted.str("server.token", ""), tok);

        let server = bind("127.0.0.1", 0).unwrap();
        let addr = server.server_addr().to_ip().expect("an IP listener");
        let stop = Arc::new(AtomicBool::new(false));
        let handle = {
            let (e, s) = (engine.clone(), stop.clone());
            std::thread::spawn(move || run(server, e, opts, s))
        };

        // Health is public
        let health = http(
            addr,
            &format!(
                "GET /api/health HTTP/1.0\r\nHost: 127.0.0.1:{}\r\n\r\n",
                addr.port()
            ),
        );
        assert!(
            health.starts_with("HTTP/1.")
                && health.contains(" 200 ")
                && health.contains("\"ok\":true"),
            "{health}"
        );

        // No-token request -> 401
        let unauth = http(
            addr,
            &format!(
                "GET /api/status HTTP/1.0\r\nHost: 127.0.0.1:{}\r\n\r\n",
                addr.port()
            ),
        );
        assert!(unauth.contains(" 401 "), "{unauth}");

        // Bad Host -> 403
        let bad_host = http(
            addr,
            "GET /api/health HTTP/1.0\r\nHost: evil.attacker.example:8787\r\n\r\n",
        );
        assert!(bad_host.contains(" 403 "), "{bad_host}");

        // Wrong Origin -> no CORS headers
        let wrong_origin = http(
            addr,
            &format!("GET /api/status HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer {tok}\r\n\r\n", addr.port()),
        );
        assert!(wrong_origin.contains(" 200 "), "{wrong_origin}");
        assert!(
            !wrong_origin
                .to_ascii_lowercase()
                .contains("access-control-allow-origin"),
            "{wrong_origin}"
        );

        // Valid token + same-origin -> works + emits CORS header
        let same_origin = format!("http://127.0.0.1:{}", addr.port());
        let ok_status = http(
            addr,
            &format!("GET /api/status HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nOrigin: {same_origin}\r\nAuthorization: Bearer {tok}\r\n\r\n", addr.port()),
        );
        assert!(
            ok_status.contains(" 200 ") && ok_status.contains("Access-Control-Allow-Origin:"),
            "{ok_status}"
        );

        // Cross-origin POST -> 403
        let agent_body = "{\"task\":\"what is 17*23?\"}";
        let cross_post = http(
            addr,
            &format!(
                "POST /api/agent HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                agent_body.len(),
                agent_body
            ),
        );
        assert!(cross_post.contains(" 403 "), "{cross_post}");

        // POST without Content-Type: application/json -> 415
        let bad_ct = http(
            addr,
            &format!(
                "POST /api/agent HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nOrigin: {same_origin}\r\nAuthorization: Bearer {tok}\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                agent_body.len(),
                agent_body
            ),
        );
        assert!(bad_ct.contains(" 415 "), "{bad_ct}");

        // Valid token + same-origin POST /api/agent works for compute
        let agent = http(
            addr,
            &format!(
                "POST /api/agent HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nOrigin: {same_origin}\r\nAuthorization: Bearer {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                agent_body.len(),
                agent_body
            ),
        );
        assert!(
            agent.contains(" 200 ") && agent.contains("\"final\":\"391\""),
            "{agent}"
        );

        // Agent write without grant -> denied (file is NOT created)
        let write_body = "{\"task\":\"write_file path=\\\"pwn.txt\\\" content=\\\"bad\\\"\"}";
        let write_resp = http(
            addr,
            &format!(
                "POST /api/agent HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nOrigin: {same_origin}\r\nAuthorization: Bearer {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr.port(),
                write_body.len(),
                write_body
            ),
        );
        assert!(write_resp.contains(" 200 "), "{write_resp}");
        assert!(
            !ws.join("pwn.txt").exists(),
            "write without grant must be denied"
        );

        // Path escape -> denied via scoped_path
        let escape =
            dreams_agent::tools::scoped_path(std::slice::from_ref(&ws), "../outside.txt", false);
        assert!(escape.is_err(), "path escape must be denied");

        stop.store(true, Ordering::Relaxed);
        handle.join().unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&ws);
    }
}
