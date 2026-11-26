//! A small HTTP server around the engine (blocking I/O, one thread per request, no async runtime).
//!
//! | route                       | what it does                                                                                       |
//! |-----------------------------|----------------------------------------------------------------------------------------------------|
//! | `GET  /api/health`          | `{"ok":true}` (no token needed)                                                                    |
//! | `GET  /api/status`          | the live model: size, step, validation loss                                                        |
//! | `POST /api/chat`            | `{"message":"hi","session":"abc"?}` -> `{"reply":...,"session":...}` (the server keeps the context) |
//! | `POST /api/agent`           | `{"task":"what is 17*23?","brain":"router"|"local"}` -> the full run record (read/memory/compute tools only) |
//! | `GET  /v1/models`           | OpenAI-compatible model list                                                                       |
//! | `POST /v1/chat/completions` | OpenAI-compatible chat completions, including `"stream": true` (server-sent events)                |
//! | `GET  /`                    | a minimal chat page                                                                                |
//!
//! Safe defaults: it listens on 127.0.0.1 only; every route except `/api/health` and `/` needs `Authorization: Bearer <token>` (the token is
//! written to `run/server.json`); binding to another interface refuses to start without a token; request bodies are size-limited; at most 32
//! requests run at once. A model promoted by training is picked up within a couple of seconds without a restart.

use crate::engine::{ChatSession, Engine, ReplyOpts};
use anyhow::{anyhow, bail, Result};
use dreams_agent::{Agent, AgentConfig, LocalBrain, LocalLm, Policy, RouterBrain, ToolContext};
use dreams_core::generate::Generator;
use dreams_core::rng::Rng;
use dreams_core::tokenizer::Msg;
use serde_json::{json, Value};
use std::io::Read;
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

/// Options from the configuration (+ command-line overrides); creates the access token when one is required.
pub fn options(engine: &Engine, host: Option<&str>, port: Option<u16>, lan: bool) -> Result<ServeOpts> {
    let cfg = &engine.cfg;
    let host = host.map(|h| h.to_string()).unwrap_or_else(|| if lan { "0.0.0.0".to_string() } else { cfg.str("server.host", "127.0.0.1") });
    let token = if cfg.bool("server.require_token", true) {
        Some(match cfg.raw("server.token").and_then(|v| v.as_str()) {
            Some(t) if !t.is_empty() => t.to_string(),
            _ => random_token(),
        })
    } else {
        None
    };
    if !is_loopback(&host) && token.is_none() {
        bail!("refusing to listen on {host} without an access token (set server.require_token = true)");
    }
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
    sessions: Mutex<Vec<(String, Arc<Mutex<ChatSession>>)>>,
    active: AtomicUsize,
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
        Some(o) if st.opts.cors_origins.iter().any(|x| x == &o || x == "*") => vec![header("Access-Control-Allow-Origin", &o), header("Vary", "Origin"), header("Access-Control-Allow-Headers", "Authorization, Content-Type"), header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")],
        _ => Vec::new(),
    }
}

fn send(st: &State, req: Request, status: u16, content_type: &str, body: Vec<u8>) {
    let mut resp = Response::from_data(body).with_status_code(StatusCode(status)).with_header(header("Content-Type", content_type)).with_header(header("X-Content-Type-Options", "nosniff"));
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
    if req.body_length().map_or(false, |n| n > st.opts.max_body) {
        return Err((413, "request body too large".into()));
    }
    let mut buf = Vec::new();
    req.as_reader().take(st.opts.max_body as u64 + 1).read_to_end(&mut buf).map_err(|e| (400u16, format!("could not read the body: {e}")))?;
    if buf.len() > st.opts.max_body {
        return Err((413, "request body too large".into()));
    }
    serde_json::from_slice(&buf).map_err(|e| (400, format!("the body is not valid JSON: {e}")))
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
    if st.engine.loaded().is_none() {
        return error_json(st, req, 503, "no trained model yet: run `dreams chat train`");
    }
    let opts = reply_opts(&body);
    let model_name = body["model"].as_str().unwrap_or("dreams").to_string();
    let id = format!("chatcmpl-{:012x}", Rng::from_entropy().next_u64() & 0xFFFF_FFFF_FFFF);
    if body["stream"].as_bool() != Some(true) {
        let mut gen = Generator::new();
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
        let mut gen = Generator::new();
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

fn session_for(st: &State, id: Option<&str>) -> (String, Arc<Mutex<ChatSession>>) {
    let mut all = st.sessions.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(id) = id {
        if let Some((_, s)) = all.iter().find(|(k, _)| k == id) {
            return (id.to_string(), s.clone());
        }
    }
    let new_id = format!("{:012x}", Rng::from_entropy().next_u64() & 0xFFFF_FFFF_FFFF);
    let s = Arc::new(Mutex::new(ChatSession::new(&new_id, &st.engine)));
    all.push((new_id.clone(), s.clone()));
    if all.len() > 64 {
        all.remove(0); // the oldest conversation is forgotten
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
    if st.engine.loaded().is_none() {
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
        let policy = Policy::default(); // read, memory and compute only: a web client can never grant itself more
        let protected = [st.engine.layout.models.clone(), st.engine.layout.data.clone()];
        let ctx = Arc::new(ToolContext::new(&home.join("files"), mem, policy.clone(), &protected).map_err(|e| anyhow!(e))?);
        let tools = dreams_agent::default_tools(&ctx);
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

const PAGE: &str = r#"<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Dreams</title>
<style>body{font:16px system-ui;max-width:42rem;margin:2rem auto;padding:0 1rem}#log div{margin:.6rem 0;white-space:pre-wrap}.u{color:#555}.a{font-weight:500}
form{display:flex;gap:.5rem;position:sticky;bottom:0;background:#fff;padding:.5rem 0}input{flex:1;font:inherit;padding:.5rem}@media(prefers-color-scheme:dark){body,form{background:#111;color:#eee}.u{color:#aaa}}</style>
<h2>Dreams</h2><div id=log></div><form id=f><input id=m autocomplete=off placeholder="Say something" autofocus><button>Send</button></form>
<script>
const tok=new URLSearchParams(location.search).get('token')||'';let session=null;
f.onsubmit=async e=>{e.preventDefault();const t=m.value.trim();if(!t)return;m.value='';
log.insertAdjacentHTML('beforeend','<div class=u></div><div class=a></div>');const u=log.children[log.children.length-2],a=log.lastChild;u.textContent=t;a.textContent='…';
try{const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json',Authorization:'Bearer '+tok},body:JSON.stringify({message:t,session})});
const j=await r.json();if(!r.ok)throw new Error(j.error&&j.error.message||r.status);session=j.session;a.textContent=j.reply;}catch(x){a.textContent='Error: '+x.message}};
</script>"#;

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
    if !authorised(&st, &req) {
        let mut resp = Response::from_data(serde_json::to_vec(&json!({"error": {"message": "missing or wrong access token (Authorization: Bearer <token>; see run/server.json)", "code": 401}})).unwrap_or_default()).with_status_code(StatusCode(401));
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
        (Method::Get, "/v1/models") => send_json(&st, req, 200, &json!({"object": "list", "data": [{"id": "dreams", "object": "model", "created": now_unix(), "owned_by": "local"}]})),
        (Method::Post, "/v1/chat/completions") => chat_completions(&st, req),
        (Method::Post, "/api/chat") => api_chat(&st, req),
        (Method::Post, "/api/agent") => api_agent(&st, req),
        _ => error_json(&st, req, 404, "no such route"),
    }
}

/// Serve until `stop` is set. A background thread swaps in newly promoted models.
pub fn run(server: Server, engine: Arc<Engine>, opts: ServeOpts, stop: Arc<AtomicBool>) -> Result<()> {
    let _ = engine.reload_if_changed();
    let st = Arc::new(State { engine: engine.clone(), opts, sessions: Mutex::new(Vec::new()), active: AtomicUsize::new(0) });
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
    fn message_splitting_and_constant_time_compare() {
        let (sys, turns) = split_messages(&json!([
            {"role": "system", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": "there"}]},
            {"role": "assistant", "content": "hello"}, {"role": "tool", "content": "x"}, {"role": "user", "content": "  "}
        ]));
        assert_eq!(sys.as_deref(), Some("be brief"));
        assert_eq!(turns, vec![Msg::new("user", "hi\nthere"), Msg::new("assistant", "hello"), Msg::new("user", "x")]);
        assert!(ct_eq("abc", "abc") && !ct_eq("abc", "abd") && !ct_eq("abc", "abcd") && !ct_eq("", "a"));
        assert!(is_loopback("127.0.0.1") && !is_loopback("0.0.0.0"));
    }

    fn http(addr: std::net::SocketAddr, request: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(request.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    /// The whole HTTP plumbing without a model: health, auth, validation and the honest 503.
    #[test]
    fn serves_health_enforces_the_token_and_reports_no_model() {
        let ws = std::env::temp_dir().join(format!("dreams_serve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        let engine = Arc::new(Engine::new(Config::new(&ws)));
        let server = bind("127.0.0.1", 0).unwrap();
        let addr = server.server_addr().to_ip().expect("an IP listener");
        let opts = ServeOpts { host: "127.0.0.1".into(), port: addr.port(), token: Some("secret".into()), max_body: 1 << 20, cors_origins: vec![] };
        let stop = Arc::new(AtomicBool::new(false));
        let handle = {
            let (e, s) = (engine.clone(), stop.clone());
            std::thread::spawn(move || run(server, e, opts, s))
        };
        let health = http(addr, "GET /api/health HTTP/1.0\r\n\r\n");
        assert!(health.starts_with("HTTP/1.") && health.contains(" 200 ") && health.contains("\"ok\":true"), "{health}");
        let denied = http(addr, "GET /api/status HTTP/1.0\r\n\r\n");
        assert!(denied.contains(" 401 "), "{denied}");
        let status = http(addr, "GET /api/status HTTP/1.0\r\nAuthorization: Bearer secret\r\n\r\n");
        assert!(status.contains("\"ready\":false"), "{status}");
        let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        let none = http(addr, &format!("POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer secret\r\nContent-Length: {}\r\n\r\n{}", body.len(), body));
        assert!(none.contains(" 503 ") && none.contains("no trained model"), "{none}");
        let bad = http(addr, "POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer secret\r\nContent-Length: 3\r\n\r\n{{{");
        assert!(bad.contains(" 400 "), "{bad}");
        let agent = http(addr, &format!("POST /api/agent HTTP/1.0\r\nAuthorization: Bearer secret\r\nContent-Length: {}\r\n\r\n{}", "{\"task\":\"what is 17*23?\"}".len(), "{\"task\":\"what is 17*23?\"}"));
        assert!(agent.contains(" 200 ") && agent.contains("\"final\":\"391\""), "{agent}");
        stop.store(true, Ordering::Relaxed);
        handle.join().unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&ws);
    }
}
