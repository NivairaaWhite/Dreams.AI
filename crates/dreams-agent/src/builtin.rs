//! The tools an agent has out of the box. Each is small, has a strict argument schema, and says what it needs (its permission).
//!
//! ```text
//! compute   calc(expression)  now()  plan(steps)  ask_user(question)  delegate(task)
//! read      read_file(path,start?,lines?)  list_dir(path?)  grep(text,path?)  search(query,k?)
//! memory    note_add(text,tags?)  note_forget(id)  index(path?)
//! write     write_file(path,content,append?)
//! exec      python(code)
//! net       fetch_url(url)            (only works when the host program supplies a fetcher: this crate contains no network code)
//! ```
//!
//! The argument schemas are byte-for-byte the ones the Python implementation uses (a test compares them), so recorded runs and trained models
//! carry over unchanged.

use crate::calc::{fmt_number, safe_eval};
use crate::memory::{walk_files, Memory};
use crate::tools::{safe_path, Perm, Policy, Tool, ToolError, ToolFn, ToolRegistry};
use crate::util::{now_secs, py_splitlines, py_strip, take_chars};
use dreams_core::fsx;
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub type DelegateFn = Arc<dyn Fn(&str) -> Result<String, ToolError> + Send + Sync>;
pub type AskFn = Arc<dyn Fn(&str) -> String + Send + Sync>;
/// `fetch(url, allowed_hosts)` -> page text. Supplied by the host program; this crate has no network code of its own.
pub type FetchFn = Arc<dyn Fn(&str, &[String]) -> Result<String, String> + Send + Sync>;

pub struct ToolContext {
    /// the agent's folder: file tools cannot leave it
    pub root: PathBuf,
    pub memory: Arc<Memory>,
    pub policy: Policy,
    /// answers a question put to the person; None = nobody is there
    pub ask_user: Option<AskFn>,
    pub fetcher: Option<FetchFn>,
    pub clock: Arc<dyn Fn() -> f64 + Send + Sync>,
    pub python_cmd: String,
    pub python_timeout: f64,
    pub max_read_bytes: u64,
    pub max_write_bytes: usize,
    delegate: Mutex<Option<DelegateFn>>,
    plan: Mutex<Vec<String>>,
}

impl ToolContext {
    /// `protected`: paths the agent must never be able to reach (the running program is always protected). A root that contains or lies inside
    /// one of them is refused: an agent that can write there could rewrite the program that runs it.
    pub fn new(root: &Path, memory: Arc<Memory>, policy: Policy, protected: &[PathBuf]) -> Result<ToolContext, String> {
        std::fs::create_dir_all(root).map_err(|e| format!("cannot create the agent folder {}: {e}", root.display()))?;
        let root = std::fs::canonicalize(root).map_err(|e| format!("cannot resolve the agent folder {}: {e}", root.display()))?;
        let mut prot: Vec<PathBuf> = protected.iter().filter_map(|p| std::fs::canonicalize(p).ok()).collect();
        if let Ok(exe) = std::env::current_exe() {
            if let Ok(real) = std::fs::canonicalize(exe) {
                prot.push(real);
            }
        }
        for p in prot {
            if p.starts_with(&root) || root.starts_with(&p) {
                return Err(format!(
                    "the agent folder {} contains or lies inside a protected path ({}); an agent must never be able to reach the program's own files. Use a home folder somewhere else.",
                    root.display(),
                    p.display()
                ));
            }
        }
        Ok(ToolContext {
            root,
            memory,
            policy,
            ask_user: None,
            fetcher: None,
            clock: Arc::new(now_secs),
            python_cmd: if cfg!(windows) { "python".to_string() } else { "python3".to_string() },
            python_timeout: 20.0,
            max_read_bytes: 1_000_000,
            max_write_bytes: 200_000,
            delegate: Mutex::new(None),
            plan: Mutex::new(Vec::new()),
        })
    }

    /// Called by the agent: lets the `delegate` tool run a sub-agent.
    pub fn set_delegate(&self, f: DelegateFn) {
        *self.delegate.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
    }
}

// ------------------------------------------------------------------------------------------------------------ helpers

fn req_str<'a>(a: &'a Value, k: &str) -> Result<&'a str, ToolError> {
    a.get(k).and_then(|v| v.as_str()).ok_or_else(|| ToolError::new(format!("missing argument '{k}'")))
}

fn text_arg(maxlen: usize, grounded: bool) -> Value {
    if grounded {
        json!({"type": "string", "maxLength": maxlen, "grounded": true})
    } else {
        json!({"type": "string", "maxLength": maxlen})
    }
}

fn read_text_lossy(p: &Path) -> std::io::Result<String> {
    Ok(String::from_utf8_lossy(&std::fs::read(p)?).into_owned())
}

pub fn civil(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    (y, m as u32, d as u32, (rem / 3600) as u32, ((rem % 3600) / 60) as u32, (rem % 60) as u32)
}

fn run_python(cmd: &str, code: &str, timeout: Duration, cwd: &Path) -> std::io::Result<(String, String, Option<i32>, bool)> {
    use std::process::{Command, Stdio};
    let mut c;
    if cfg!(unix) {
        // best-effort resource limits (virtual memory 512 MB, files 8 MB) before exec'ing the interpreter
        c = Command::new("sh");
        c.arg("-c").arg("ulimit -v 524288 2>/dev/null; ulimit -f 16384 2>/dev/null; exec \"$0\" \"$@\"").arg(cmd).args(["-I", "-c", code]);
    } else {
        c = Command::new(cmd);
        c.args(["-I", "-c", code]);
    }
    c.current_dir(cwd).env_clear().env("PYTHONIOENCODING", "utf-8").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for key in ["PATH", "SystemRoot", "SYSTEMROOT", "TEMP", "TMP"] {
        if let Ok(v) = std::env::var(key) {
            c.env(key, v);
        }
    }
    let mut child = c.spawn()?;
    let out = child.stdout.take();
    let err = child.stderr.take();
    let reader = |p: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut v = Vec::new();
            if let Some(mut r) = p {
                let _ = r.read_to_end(&mut v);
            }
            v
        })
    };
    let h1 = reader(out.map(|o| Box::new(o) as Box<dyn Read + Send>));
    let h2 = reader(err.map(|o| Box::new(o) as Box<dyn Read + Send>));
    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait()? {
            Some(s) => break Some(s),
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    timed_out = true;
                    break None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        }
    };
    let so = String::from_utf8_lossy(&h1.join().unwrap_or_default()).into_owned();
    let se = String::from_utf8_lossy(&h2.join().unwrap_or_default()).into_owned();
    Ok((so, se, status.and_then(|s| s.code()), timed_out))
}

fn last_chars(s: &str, n: usize) -> String {
    let v: Vec<char> = s.chars().collect();
    v[v.len().saturating_sub(n)..].iter().collect()
}

fn s(v: impl Into<String>) -> Result<Value, ToolError> {
    Ok(Value::String(v.into()))
}

// ------------------------------------------------------------------------------------------------------------ the tool set

pub fn default_tools(ctx: &Arc<ToolContext>) -> ToolRegistry {
    let mut reg = ToolRegistry::new();
    let mut add = |name: &str, perm: Perm, desc: &str, props: Value, req: Value, f: ToolFn| {
        let schema = json!({"type": "object", "properties": props, "required": req});
        match Tool::new(name, perm, desc, schema, f) {
            Ok(t) => {
                let _ = reg.add(t);
            }
            Err(e) => panic!("built-in tool {name} is invalid: {e}"),
        }
    };

    // ---- compute ----------------------------------------------------------------------------------------------------
    add("calc", Perm::Compute, "evaluate an arithmetic expression exactly (no code runs)", json!({"expression": text_arg(400, false)}), json!(["expression"]), Arc::new(|a| {
        let v = safe_eval(req_str(a, "expression")?)?;
        s(fmt_number(v)?)
    }));

    let c = ctx.clone();
    add("now", Perm::Compute, "the current date and time", json!({}), json!([]), Arc::new(move |_| {
        let t = (c.clock)();
        let (y, mo, d, h, mi, se) = civil(t.floor() as i64);
        s(format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{se:02}+00:00  (UTC {y:04}-{mo:02}-{d:02} {h:02}:{mi:02})"))
    }));

    let c = ctx.clone();
    add("plan", Perm::Compute, "write down the steps you intend to take; they are shown back to you as you go",
        json!({"steps": {"type": "array", "items": text_arg(200, false), "minItems": 1, "maxItems": 8}}), json!(["steps"]), Arc::new(move |a| {
            let steps: Vec<String> = a.get("steps").and_then(|v| v.as_array()).map(|v| v.iter().take(8).map(|x| take_chars(x.as_str().unwrap_or(""), 200)).collect()).unwrap_or_default();
            let text = steps.iter().enumerate().map(|(i, st)| format!("{}. {}", i + 1, st)).collect::<Vec<_>>().join("\n");
            *c.plan.lock().unwrap_or_else(|e| e.into_inner()) = steps;
            s(format!("plan saved:\n{text}"))
        }));

    let c = ctx.clone();
    add("ask_user", Perm::Compute, "ask the person a question and wait for the answer", json!({"question": text_arg(500, false)}), json!(["question"]), Arc::new(move |a| {
        let Some(f) = &c.ask_user else { return Err(ToolError::new("nobody is available to answer; decide yourself or finish with what you have")) };
        s(take_chars(&f(req_str(a, "question")?), 2000))
    }));

    let c = ctx.clone();
    add("delegate", Perm::Compute, "hand a self-contained sub-task to a helper agent and get its answer", json!({"task": text_arg(500, false)}), json!(["task"]), Arc::new(move |a| {
        let f = c.delegate.lock().unwrap_or_else(|e| e.into_inner()).clone();
        match f {
            Some(f) => s(f(req_str(a, "task")?)?),
            None => Err(ToolError::new("delegation is not available here")),
        }
    }));

    // ---- read -------------------------------------------------------------------------------------------------------
    let c = ctx.clone();
    add("read_file", Perm::Read, "read a text file (path relative to the agent folder); long files are read in line ranges",
        json!({"path": text_arg(300, true), "start": {"type": "integer", "minimum": 1}, "lines": {"type": "integer", "minimum": 1, "maximum": 1000}}), json!(["path"]), Arc::new(move |a| {
            let path = req_str(a, "path")?;
            let full = safe_path(&c.root, path, true)?;
            if full.is_dir() {
                return Err(ToolError::new(format!("{path} is a folder; use list_dir")));
            }
            let size = std::fs::metadata(&full).map(|m| m.len()).unwrap_or(0);
            if size > c.max_read_bytes {
                return Err(ToolError::new(format!("{path} is larger than {} bytes; use grep or index + search", c.max_read_bytes)));
            }
            let raw = std::fs::read(&full).map_err(|e| ToolError::new(format!("cannot read {path}: {e}")))?;
            if raw.iter().take(4096).any(|&b| b == 0) {
                return Err(ToolError::new(format!("{path} is a binary file")));
            }
            let text = String::from_utf8_lossy(&raw).into_owned();
            let rows = py_splitlines(&text);
            let n = rows.len() as i64;
            let start = a.get("start").and_then(|v| v.as_i64()).unwrap_or(1);
            let lines = a.get("lines").and_then(|v| v.as_i64()).unwrap_or(120);
            let first = start.max(1);
            let last = n.min(first - 1 + lines.max(1));
            let head = if n > last - first + 1 { format!("[{path}: lines {first}-{last} of {n}]\n") } else { String::new() };
            let lo = ((first - 1).max(0) as usize).min(rows.len());
            let hi = (last.max(0) as usize).min(rows.len()).max(lo);
            s(head + &rows[lo..hi].join("\n"))
        }));

    let c = ctx.clone();
    add("list_dir", Perm::Read, "list the files in a folder of the agent folder", json!({"path": text_arg(300, true)}), json!([]), Arc::new(move |a| {
        let path = a.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let full = safe_path(&c.root, path, true)?;
        if !full.is_dir() {
            return Err(ToolError::new(format!("{path} is not a folder")));
        }
        let mut names: Vec<String> = std::fs::read_dir(&full).map_err(|e| ToolError::new(format!("cannot list {path}: {e}")))?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        let rows: Vec<String> = names
            .iter()
            .take(200)
            .map(|name| {
                let p = full.join(name);
                if p.is_dir() {
                    format!("{name}/")
                } else {
                    format!("{name}  ({} bytes)", std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0))
                }
            })
            .collect();
        s(if rows.is_empty() { "(empty)".to_string() } else { rows.join("\n") })
    }));

    let c = ctx.clone();
    add("grep", Perm::Read, "find lines containing some text (case-insensitive) in the agent folder", json!({"text": text_arg(200, true), "path": text_arg(300, true)}), json!(["text"]), Arc::new(move |a| {
        let path = a.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let top = safe_path(&c.root, path, true)?;
        let needle = req_str(a, "text")?.to_lowercase();
        if needle.is_empty() {
            return Err(ToolError::new("give the text to look for"));
        }
        let mut files = if top.is_file() { vec![top.clone()] } else { walk_files(&top, &c.root) };
        files.sort();
        let mut out: Vec<String> = Vec::new();
        for fp in files.into_iter().take(2000) {
            let Ok(meta) = std::fs::metadata(&fp) else { continue };
            if meta.len() > c.max_read_bytes {
                continue;
            }
            let Ok(raw) = std::fs::read(&fp) else { continue };
            if raw.iter().take(4096).any(|&b| b == 0) {
                continue;
            }
            let rel = fp.strip_prefix(&c.root).unwrap_or(&fp).to_string_lossy().replace('\\', "/");
            for (i, line) in py_splitlines(&String::from_utf8_lossy(&raw)).iter().enumerate() {
                if line.to_lowercase().contains(&needle) {
                    out.push(format!("{rel}:{}: {}", i + 1, take_chars(py_strip(line), 200)));
                    if out.len() >= 30 {
                        return s(out.join("\n") + "\n...(more matches not shown)");
                    }
                }
            }
        }
        s(if out.is_empty() { "no matches".to_string() } else { out.join("\n") })
    }));

    let c = ctx.clone();
    add("search", Perm::Read, "search the notes and indexed documents; returns the best passages with their source",
        json!({"query": text_arg(300, true), "k": {"type": "integer", "minimum": 1, "maximum": 10}}), json!(["query"]), Arc::new(move |a| {
            let k = a.get("k").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
            let hits = c.memory.search(req_str(a, "query")?, k, None);
            if hits.is_empty() {
                return s("no results");
            }
            let parts: Vec<String> = hits.iter().map(|h| format!("[{} {}#{} score {:?}]\n{}", h.kind, h.source, h.id, h.score, take_chars(&h.text, 700))).collect();
            s(parts.join("\n\n"))
        }));

    // ---- memory -----------------------------------------------------------------------------------------------------
    let c = ctx.clone();
    add("note_add", Perm::Memory, "remember a fact for later; `search` finds it again",
        json!({"text": text_arg(2000, true), "tags": {"type": "array", "items": text_arg(40, false), "maxItems": 8}}), json!(["text"]), Arc::new(move |a| {
            let tags: Vec<String> = a.get("tags").and_then(|v| v.as_array()).map(|v| v.iter().filter_map(|x| x.as_str().map(|t| t.to_string())).collect()).unwrap_or_default();
            let id = c.memory.add_note(req_str(a, "text")?, &tags)?;
            s(format!("saved as note #{id}"))
        }));

    let c = ctx.clone();
    add("note_forget", Perm::Memory, "delete one of your notes", json!({"id": {"type": "integer", "minimum": 1}}), json!(["id"]), Arc::new(move |a| {
        let id = a.get("id").and_then(|v| v.as_u64()).ok_or_else(|| ToolError::new("missing argument 'id'"))?;
        s(if c.memory.forget(id)? { format!("forgot note #{id}") } else { format!("no note #{id}") })
    }));

    let c = ctx.clone();
    add("index", Perm::Memory, "add the text files in the agent folder (or one of its sub-folders) to the searchable memory", json!({"path": text_arg(300, true)}), json!([]), Arc::new(move |a| {
        let path = a.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let (files, chunks, total) = c.memory.index_tree(&c.root, path, 2000)?;
        s(format!("indexed {files} file(s), {chunks} new chunk(s); memory now holds {total} chunks"))
    }));

    // ---- write ------------------------------------------------------------------------------------------------------
    let c = ctx.clone();
    add("write_file", Perm::Write, "create or overwrite a text file in the agent folder",
        json!({"path": text_arg(300, true), "content": {"type": "string", "maxLength": 20000}, "append": {"type": "boolean"}}), json!(["path", "content"]), Arc::new(move |a| {
            let path = req_str(a, "path")?;
            let content = req_str(a, "content")?;
            let append = a.get("append").and_then(|v| v.as_bool()).unwrap_or(false);
            let full = safe_path(&c.root, path, false)?;
            if full.is_dir() {
                return Err(ToolError::new(format!("{path} is a folder")));
            }
            if content.len() > c.max_write_bytes {
                return Err(ToolError::new(format!("too large: at most {} bytes per write", c.max_write_bytes)));
            }
            let old = if append && full.exists() { read_text_lossy(&full).unwrap_or_default() } else { String::new() };
            fsx::write_text(&full, &format!("{old}{content}")).map_err(|e| ToolError::new(format!("cannot write {path}: {e}")))?;
            s(format!("wrote {} bytes to {path}{}", content.len(), if append { " (appended)" } else { "" }))
        }));

    // ---- exec -------------------------------------------------------------------------------------------------------
    let c = ctx.clone();
    add("python", Perm::Exec, "run Python 3 in an isolated, time-limited process with no network (print() what you want to see)", json!({"code": text_arg(4000, false)}), json!(["code"]), Arc::new(move |a| {
        let code = req_str(a, "code")?;
        let (so, se, rc, timed_out) = run_python(&c.python_cmd, code, Duration::from_secs_f64(c.python_timeout), &c.root).map_err(|e| ToolError::new(format!("could not start {}: {e}", c.python_cmd)))?;
        let out = py_strip(&so).to_string();
        if timed_out {
            return Err(ToolError::new(format!("timed out after {:.0}s", c.python_timeout) + &if out.is_empty() { String::new() } else { format!("; output so far:\n{}", take_chars(&out, 500)) }));
        }
        if rc != Some(0) {
            return Err(ToolError::new(format!("exit code {}\n{}", rc.map(|x| x.to_string()).unwrap_or_else(|| "?".into()), last_chars(py_strip(&se), 700)) + &if out.is_empty() { String::new() } else { format!("\nstdout:\n{}", take_chars(&out, 300)) }));
        }
        s(if out.is_empty() { "(no output: use print() to see a result)".to_string() } else { take_chars(&out, 3000) })
    }));

    // ---- net --------------------------------------------------------------------------------------------------------
    let c = ctx.clone();
    add("fetch_url", Perm::Net, "read one web page (text only) from a host the person allowed", json!({"url": text_arg(500, true)}), json!(["url"]), Arc::new(move |a| {
        let url = req_str(a, "url")?;
        if c.policy.hosts.is_empty() {
            return Err(ToolError::new("no web hosts are allowed: the person must start the agent with an allowed host list"));
        }
        let Some(f) = &c.fetcher else { return Err(ToolError::new("this build has no web access of its own: the host program must supply a fetcher (the Python `forage` module provides one)")) };
        let text = f(url, &c.policy.hosts).map_err(|e| ToolError::new(format!("not fetched: {e}")))?;
        let more = if text.chars().count() > 2500 { "\n[cut here; ask for a narrower page or index it and use search]" } else { "" };
        s(take_chars(&text, 2500) + more)
    }));

    reg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::result_text;

    /// The text a tool call produces, run through the same size limit the agent applies.
    fn run_tool(reg: &ToolRegistry, name: &str, args: &Value) -> Result<String, ToolError> {
        let t = reg.get(name).ok_or_else(|| ToolError::new(format!("no tool '{name}'")))?;
        Ok(result_text(&(t.func)(args)?, 4000))
    }

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dreams_builtin_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn ctx(name: &str, perms: &[Perm]) -> (Arc<ToolContext>, ToolRegistry, PathBuf) {
        let d = tmpdir(name);
        let mem = Arc::new(Memory::new(&d.join("mem")));
        let c = Arc::new(ToolContext::new(&d.join("files"), mem, Policy::with_grants(perms), &[]).unwrap());
        let reg = default_tools(&c);
        (c, reg, d)
    }

    #[test]
    fn civil_dates() {
        assert_eq!(civil(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil(951_782_400), (2000, 2, 29, 0, 0, 0));
        assert_eq!(civil(1_795_000_000 - 1_795_000_000 % 86400 + 3600 * 5 + 60 * 7 + 9).3, 5);
    }

    #[test]
    fn file_tools_work_and_stay_in_the_folder() {
        let (c, reg, d) = ctx("files", &[Perm::Write]);
        run_tool(&reg, "write_file", &json!({"path": "notes/a.txt", "content": "line one\nline two\nline three"})).unwrap();
        assert_eq!(run_tool(&reg, "read_file", &json!({"path": "notes/a.txt"})).unwrap(), "line one\nline two\nline three");
        assert_eq!(run_tool(&reg, "read_file", &json!({"path": "notes/a.txt", "start": 2, "lines": 1})).unwrap(), "[notes/a.txt: lines 2-2 of 3]\nline two");
        run_tool(&reg, "write_file", &json!({"path": "notes/a.txt", "content": "\nline four", "append": true})).unwrap();
        assert!(run_tool(&reg, "grep", &json!({"text": "LINE FOUR"})).unwrap().contains("notes/a.txt:4: line four"));
        assert!(run_tool(&reg, "list_dir", &json!({})).unwrap().contains("notes/"));
        assert!(run_tool(&reg, "read_file", &json!({"path": "../x"})).unwrap_err().0.contains("leaves"));
        assert!(run_tool(&reg, "read_file", &json!({"path": "/etc/passwd"})).is_err());
        assert!(run_tool(&reg, "write_file", &json!({"path": "../evil", "content": "x"})).is_err());
        assert!(!d.join("evil").exists());
        drop(c);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn notes_search_and_calc() {
        let (_c, reg, d) = ctx("notes", &[]);
        assert_eq!(run_tool(&reg, "calc", &json!({"expression": "17*23"})).unwrap(), "391");
        assert_eq!(run_tool(&reg, "note_add", &json!({"text": "Miso is my cat"})).unwrap(), "saved as note #1");
        assert!(run_tool(&reg, "search", &json!({"query": "cat"})).unwrap().contains("Miso is my cat"));
        assert_eq!(run_tool(&reg, "note_forget", &json!({"id": 1})).unwrap(), "forgot note #1");
        assert_eq!(run_tool(&reg, "search", &json!({"query": "cat"})).unwrap(), "no results");
        assert!(run_tool(&reg, "ask_user", &json!({"question": "hi?"})).is_err());
        assert!(run_tool(&reg, "delegate", &json!({"task": "x"})).is_err());
        assert!(run_tool(&reg, "fetch_url", &json!({"url": "https://example.org"})).unwrap_err().0.contains("no web hosts"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_agent_folder_cannot_contain_the_program() {
        let d = tmpdir("protect");
        let mem = Arc::new(Memory::new(&d.join("mem")));
        let exe = std::env::current_exe().unwrap();
        let root = exe.parent().unwrap().to_path_buf();
        assert!(ToolContext::new(&root, mem, Policy::default(), &[]).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
