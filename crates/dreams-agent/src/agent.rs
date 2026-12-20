//! The agent: ask the brain for a turn, run the tool it chose (if the policy allows), show it the result, repeat until it answers.
//!
//! ```text
//! let result = agent.run("what is 17*23?", &[]);
//! result.final_text  -> Some("391")
//! result.status      -> "done" | "max_steps" | "timeout" | "error" | "loop"
//! result.steps       -> every call, with what it returned, how long it took, and whether it was refused
//! ```
//!
//! Guarantees (each has a test):
//!
//! * the model is only SHOWN the tools the policy can allow (a tool that is not granted, and cannot be approved, is hidden from the prompt and, under
//!   constrained decoding, cannot even be emitted); the runtime check still stands behind that for brains that ignore the prompt;
//! * hard budgets: at most `max_steps` turns and `max_seconds` of wall clock, whatever the brain does;
//! * nothing runs without passing the [`Policy`]; a refusal is an observation (`ERROR: ... not granted`), never a silent success;
//! * arguments are validated against the tool's schema before the tool is called, even when they did not come from constrained decoding;
//! * a tool that fails, panics, hangs for its own timeout, or returns a huge string cannot stop the loop or flood the context (results are cut and say so);
//! * the same call repeated more than `max_repeats` times is refused, and a brain that keeps doing it is stopped (`loop`);
//! * `max_errors` malformed turns in a row stop the run (`error`) instead of burning the budget;
//! * a sub-agent (`delegate`) gets a smaller budget, no `delegate` tool of its own, and the same Policy: it can never do more than its parent.

use crate::brain::Brain;
use crate::builtin::{civil, ToolContext};
use crate::protocol::{observation, parse_turn, render_call, system_prompt, TurnKind};
use crate::tools::{result_text, Policy, ToolError, ToolRegistry};
use dreams_core::rng::Rng;
use dreams_core::tokenizer::Msg;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Step {
    pub i: usize,
    /// exactly what the brain wrote (rewritten into the canonical form when it differed)
    pub raw: String,
    /// "call" | "final" | "invalid" | "refused" | "repeat"
    pub kind: String,
    pub name: String,
    pub args: Value,
    pub observation: String,
    pub ok: bool,
    pub seconds: f64,
    /// what the brain actually wrote, when `raw` was rewritten into the canonical form
    pub original: String,
}

#[derive(Clone, Debug)]
pub struct RunResult {
    pub id: String,
    pub task: String,
    pub system: String,
    pub final_text: Option<String>,
    pub status: String,
    pub steps: Vec<Step>,
    pub seconds: f64,
    pub brain: String,
    pub history: Vec<Msg>,
}

fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

impl RunResult {
    pub fn ok(&self) -> bool {
        self.status == "done" && self.final_text.is_some()
    }

    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id, "task": self.task, "system": self.system,
            "history": self.history.iter().map(|m| json!({"role": m.role, "content": m.content})).collect::<Vec<_>>(),
            "final": self.final_text, "status": self.status, "brain": self.brain, "seconds": r3(self.seconds),
            "steps": self.steps.iter().map(|s| json!({
                "i": s.i, "kind": s.kind, "name": s.name, "args": s.args, "raw": s.raw, "original": s.original,
                "observation": s.observation, "ok": s.ok, "seconds": r3(s.seconds),
            })).collect::<Vec<_>>(),
        })
    }
}

/// Tools worth showing the model: granted ones plus approvable ones (network fetcher is always available).
pub fn visible_tools(tools: &ToolRegistry, policy: &Policy) -> ToolRegistry {
    let keep: Vec<String> = tools
        .iter()
        .filter(|t| policy.grant.contains(&t.perm) || policy.approve.is_some())
        .map(|t| t.name.clone())
        .collect();
    tools.subset(&keep).unwrap_or_default()
}

#[derive(Clone, Debug)]
pub struct AgentConfig {
    pub max_steps: usize,
    pub max_seconds: f64,
    pub obs_chars: usize,
    pub max_errors: usize,
    pub max_repeats: usize,
    pub system_extra: String,
    pub verbose_prompt: bool,
    pub max_depth: usize,
}

impl Default for AgentConfig {
    fn default() -> Self {
        AgentConfig {
            max_steps: 32,
            max_seconds: 300.0,
            obs_chars: 4096,
            max_errors: 5,
            max_repeats: 4,
            system_extra: String::new(),
            verbose_prompt: false,
            max_depth: 2,
        }
    }
}

pub type EventFn = Arc<dyn Fn(&Value) + Send + Sync>;

struct Inner {
    brain: Arc<Mutex<Box<dyn Brain>>>,
    policy: Policy,
    all_tools: ToolRegistry,
    tools: ToolRegistry,
    ctx: Option<Arc<ToolContext>>,
    cfg: AgentConfig,
    on_event: Option<EventFn>,
    run_dir: Option<PathBuf>,
    depth: usize,
}

#[derive(Clone)]
pub struct Agent {
    inner: Arc<Inner>,
}

fn sort_value(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for k in keys {
                out.insert(k.clone(), sort_value(&m[k]));
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(sort_value).collect()),
        other => other.clone(),
    }
}

impl Agent {
    pub fn new(
        brain: Box<dyn Brain>,
        tools: ToolRegistry,
        policy: Policy,
        ctx: Option<Arc<ToolContext>>,
        cfg: AgentConfig,
        on_event: Option<EventFn>,
        run_dir: Option<PathBuf>,
    ) -> Agent {
        let visible = visible_tools(&tools, &policy);
        let inner = Arc::new(Inner {
            brain: Arc::new(Mutex::new(brain)),
            policy,
            all_tools: tools,
            tools: visible,
            ctx,
            cfg,
            on_event,
            run_dir,
            depth: 0,
        });
        if let Some(c) = &inner.ctx {
            // the `delegate` tool calls back into a child of THIS agent (weak: no reference cycle through the context)
            let weak = Arc::downgrade(&inner);
            c.set_delegate(Arc::new(move |task: &str| match weak.upgrade() {
                Some(a) => a.delegate(task),
                None => Err(ToolError::new("the agent is gone")),
            }));
        }
        Agent { inner }
    }

    pub fn tools(&self) -> &ToolRegistry {
        &self.inner.tools
    }

    pub fn run(&self, task: &str, history: &[Msg]) -> RunResult {
        self.inner.run(task, history)
    }
}

impl Inner {
    fn delegate(&self, task: &str) -> Result<String, ToolError> {
        if self.depth >= self.cfg.max_depth {
            return Err(ToolError::new("a helper agent cannot delegate further"));
        }
        let tools = self.all_tools.without(&["delegate"]);
        let child = Inner {
            brain: self.brain.clone(),
            policy: self.policy.clone(),
            tools: visible_tools(&tools, &self.policy),
            all_tools: tools,
            ctx: self.ctx.clone(),
            cfg: AgentConfig {
                max_steps: 2usize.max(self.cfg.max_steps / 2),
                max_seconds: 5f64.max(self.cfg.max_seconds / 2.0),
                ..self.cfg.clone()
            },
            on_event: self.on_event.clone(),
            run_dir: None,
            depth: self.depth + 1,
        };
        let r = child.run(task, &[]);
        if !r.ok() {
            return Err(ToolError::new(format!(
                "the helper could not finish ({})",
                r.status
            )));
        }
        Ok(r.final_text.unwrap_or_default())
    }

    fn emit(&self, ev: Value) {
        if let Some(f) = &self.on_event {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&ev)));
            // a broken listener must not break the run
        }
    }

    fn run(&self, task: &str, history: &[Msg]) -> RunResult {
        let task = crate::util::py_strip(task).to_string();
        let system = system_prompt(&self.tools, &self.cfg.system_extra, self.cfg.verbose_prompt);
        let hist: Vec<Msg> = history
            .iter()
            .filter(|m| (m.role == "user" || m.role == "assistant") && !m.content.is_empty())
            .cloned()
            .collect();
        let mut turns: Vec<Msg> = hist.clone();
        turns.push(Msg::new("user", &task));
        let pinned = turns.len(); // the task (and any earlier conversation) must never be trimmed away
        let t0 = Instant::now();
        let mut steps: Vec<Step> = Vec::new();
        let (mut final_text, mut status) = (None, "max_steps".to_string());
        let (mut bad_in_a_row, mut loop_breaks) = (0usize, 0usize);
        let mut seen: HashMap<String, usize> = HashMap::new();
        let brain_name = self.brain.lock().unwrap_or_else(|e| e.into_inner()).name();
        self.emit(json!({"type": "start", "task": task, "depth": self.depth}));
        for i in 1..=self.cfg.max_steps {
            if t0.elapsed().as_secs_f64() > self.cfg.max_seconds {
                status = "timeout".into();
                break;
            }
            let ts = Instant::now();
            let raw = {
                let mut b = self.brain.lock().unwrap_or_else(|e| e.into_inner());
                b.next(&system, &turns, &self.tools, pinned) // (the lock is released before any tool runs, so a sub-agent can use the same brain)
            };
            let mut raw = match raw {
                Ok(r) => r,
                Err(e) => {
                    steps.push(Step {
                        i,
                        raw: String::new(),
                        kind: "invalid".into(),
                        name: String::new(),
                        args: json!({}),
                        observation: format!("the brain failed: {e}"),
                        ok: false,
                        seconds: ts.elapsed().as_secs_f64(),
                        original: String::new(),
                    });
                    status = "error".into();
                    break;
                }
            };
            let turn = parse_turn(&raw, &self.tools);
            let mut step = Step {
                i,
                raw: raw.clone(),
                kind: match turn.kind {
                    TurnKind::Call => "call",
                    TurnKind::Final => "final",
                    TurnKind::Invalid => "invalid",
                }
                .into(),
                name: turn.name.clone(),
                args: turn.args.clone(),
                observation: String::new(),
                ok: true,
                seconds: 0.0,
                original: String::new(),
            };
            if turn.kind == TurnKind::Final {
                step.observation = turn.text.clone();
                step.seconds = ts.elapsed().as_secs_f64();
                steps.push(step);
                self.emit(json!({"type": "final", "step": i, "text": turn.text}));
                final_text = Some(turn.text);
                status = "done".into();
                break;
            }
            if turn.kind == TurnKind::Invalid {
                bad_in_a_row += 1;
                step.ok = false;
                step.observation = turn.error.clone();
            } else {
                bad_in_a_row = 0;
                if let Ok(canon) = render_call(&self.tools, &turn.name, &turn.args) {
                    if canon != crate::util::py_strip(&raw) {
                        // keep ONE format in the history (and in what gets learned from it)
                        step.original = raw.clone();
                        step.raw = canon.clone();
                        raw = canon;
                    }
                }
                self.act(&mut step, &turn.name, &turn.args, &mut seen);
                if step.kind == "repeat" {
                    loop_breaks += 1;
                }
            }
            step.seconds = ts.elapsed().as_secs_f64();
            let obs_short: String = step.observation.chars().take(200).collect();
            self.emit(json!({"type": "step", "step": i, "kind": step.kind, "name": step.name, "ok": step.ok, "observation": obs_short}));
            let assistant = if turn.kind != TurnKind::Invalid {
                raw.clone()
            } else {
                raw.chars().take(300).collect()
            };
            turns.push(Msg::new("assistant", &assistant));
            turns.push(Msg::new(
                "user",
                &observation(&step.observation, step.ok, self.cfg.obs_chars),
            ));
            steps.push(step);
            if bad_in_a_row >= self.cfg.max_errors {
                status = "error".into();
                break;
            }
            if loop_breaks >= 2 {
                status = "loop".into();
                break;
            }
        }
        let res = RunResult {
            id: new_id(),
            task,
            system,
            final_text,
            status: status.clone(),
            steps,
            seconds: t0.elapsed().as_secs_f64(),
            brain: brain_name,
            history: hist,
        };
        self.log(&res);
        self.emit(json!({"type": "end", "status": status}));
        res
    }

    fn act(&self, step: &mut Step, name: &str, args: &Value, seen: &mut HashMap<String, usize>) {
        let Some(tool) = self.tools.get(name) else {
            step.kind = "refused".into();
            step.ok = false;
            step.observation = format!("refused: no such tool {name}");
            return;
        };
        let key = format!(
            "{}{}",
            name,
            serde_json::to_string(&sort_value(args)).unwrap_or_default()
        );
        let count = seen.entry(key).or_insert(0);
        *count += 1;
        if *count > self.cfg.max_repeats {
            step.kind = "repeat".into();
            step.ok = false;
            step.observation = format!("you already made this exact call {} times with the same result; try something different or give FINAL: answer", *count - 1);
            return;
        }
        let (allowed, why) = self.policy.decide(tool, args);
        if !allowed {
            step.kind = "refused".into();
            step.ok = false;
            step.observation = format!("refused: {why}");
            return;
        }
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (tool.func)(args))) {
            Ok(Ok(v)) => step.observation = result_text(&v, 4000),
            Ok(Err(e)) => {
                step.ok = false;
                step.observation = e.0;
            }
            Err(_) => {
                // tools are untrusted-ish code: any failure is an observation
                step.ok = false;
                step.observation = format!("{name} failed: it crashed");
            }
        }
    }

    fn log(&self, res: &RunResult) {
        let Some(dir) = &self.run_dir else { return };
        if self.depth > 0 {
            return;
        }
        let (y, mo, d, h, mi, s) = civil(crate::util::now_secs().floor() as i64);
        let path = dir.join(format!(
            "{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}-{}.json",
            res.id
        ));
        let _ = dreams_core::fsx::write_json(&path, &res.to_json(), true); // a full disk must not break the answer
    }
}

fn new_id() -> String {
    let mut rng = Rng::from_entropy();
    format!("{:012x}", rng.next_u64() & 0xFFFF_FFFF_FFFF)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::{RouterBrain, ScriptedBrain};
    use crate::builtin::default_tools;
    use crate::memory::Memory;

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dreams_agent_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn make(
        name: &str,
        brain: Box<dyn Brain>,
        policy: Policy,
        cfg: AgentConfig,
    ) -> (Agent, PathBuf) {
        let d = tmpdir(name);
        let mem = Arc::new(Memory::new(&d.join("mem")));
        let ctx = Arc::new(
            ToolContext::new(&d.join("files"), mem, policy.clone(), &[] as &[PathBuf]).unwrap(),
        );
        let tools = default_tools(&ctx);
        let agent = Agent::new(
            brain,
            tools,
            policy,
            Some(ctx),
            cfg,
            None,
            Some(d.join("runs")),
        );
        (agent, d)
    }

    fn call(name: &str, args: Value) -> String {
        format!("{}", json!({"tool": name, "args": args}))
    }

    #[test]
    fn router_answers_arithmetic_end_to_end() {
        let (a, d) = make(
            "router",
            Box::new(RouterBrain::new()),
            Policy::default(),
            AgentConfig::default(),
        );
        let r = a.run("what is 17*23?", &[]);
        assert!(r.ok(), "{:?}", r.status);
        assert_eq!(r.final_text.as_deref(), Some("391"));
        assert_eq!(r.steps.iter().filter(|s| s.kind == "call").count(), 1);
        assert!(
            std::fs::read_dir(d.join("runs")).unwrap().count() == 1,
            "the run is recorded"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn ungranted_tools_are_hidden_and_refused_even_if_a_brain_ignores_the_prompt() {
        let brain = ScriptedBrain::new(vec![
            call("write_file", json!({"path": "x.txt", "content": "hi"})),
            "FINAL: gave up".to_string(),
        ]);
        let (a, d) = make(
            "refuse",
            Box::new(brain),
            Policy::with_grants(&[]),
            AgentConfig::default(),
        );
        assert!(
            a.tools().get("write_file").is_none(),
            "an ungranted tool must not even be shown"
        );
        let r = a.run("write something", &[]);
        assert_eq!(r.steps[0].kind, "invalid"); // not in the visible registry, so it does not even parse as a call
        assert!(!d.join("files/x.txt").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn approval_callback_decides_per_call() {
        let mut pol = Policy::with_grants(&[]);
        pol.approve = Some(Arc::new(|name, _, _| name == "write_file"));
        let brain = ScriptedBrain::new(vec![
            call("write_file", json!({"path": "ok.txt", "content": "hi"})),
            "FINAL: done".to_string(),
        ]);
        let (a, d) = make("approve", Box::new(brain), pol, AgentConfig::default());
        let r = a.run("write it", &[]);
        assert!(r.ok());
        assert_eq!(
            std::fs::read_to_string(d.join("files/ok.txt")).unwrap(),
            "hi"
        );
        let mut deny = Policy::with_grants(&[]);
        deny.approve = Some(Arc::new(|_, _, _| false));
        let brain = ScriptedBrain::new(vec![
            call("write_file", json!({"path": "no.txt", "content": "hi"})),
            "FINAL: ok".to_string(),
        ]);
        let (a2, d2) = make("deny", Box::new(brain), deny, AgentConfig::default());
        let r2 = a2.run("write it", &[]);
        assert_eq!(r2.steps[0].kind, "refused");
        assert!(r2.steps[0].observation.contains("declined"));
        assert!(!d2.join("files/no.txt").exists());
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&d2);
    }

    #[test]
    fn budgets_repeats_and_malformed_turns_are_bounded() {
        // a brain that never answers: stopped by max_steps
        let spin: Vec<String> = (0..20)
            .map(|i| call("calc", json!({"expression": format!("{i}+1")})))
            .collect();
        let (a, d) = make(
            "steps",
            Box::new(ScriptedBrain::new(spin)),
            Policy::default(),
            AgentConfig {
                max_steps: 3,
                ..AgentConfig::default()
            },
        );
        let r = a.run("loop", &[]);
        assert_eq!((r.status.as_str(), r.steps.len()), ("max_steps", 3));
        // the same call again and again: refused, then the run stops with `loop`
        let same: Vec<String> = (0..10)
            .map(|_| call("calc", json!({"expression": "1+1"})))
            .collect();
        let (a2, d2) = make(
            "repeat",
            Box::new(ScriptedBrain::new(same)),
            Policy::default(),
            AgentConfig {
                max_steps: 10,
                max_repeats: 2,
                ..AgentConfig::default()
            },
        );
        let r2 = a2.run("loop", &[]);
        assert_eq!(r2.status, "loop");
        assert!(r2.steps.iter().any(|s| s.kind == "repeat"));
        // garbage five times in a row
        let (a3, d3) = make(
            "garbage",
            Box::new(ScriptedBrain::new(vec!["blah"; 10])),
            Policy::default(),
            AgentConfig::default(),
        );
        assert_eq!(a3.run("x", &[]).status, "error");
        // a brain that fails
        let (a4, d4) = make(
            "fail",
            Box::new(ScriptedBrain::new(Vec::<String>::new())),
            Policy::default(),
            AgentConfig::default(),
        );
        let r4 = a4.run("x", &[]);
        assert_eq!(r4.status, "error");
        assert!(r4.steps[0].observation.contains("the brain failed"));
        for d in [d, d2, d3, d4] {
            let _ = std::fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn arguments_are_validated_and_tool_errors_become_observations() {
        let brain = ScriptedBrain::new(vec![
            call("read_file", json!({"path": "missing.txt"})),
            "{\"tool\":\"read_file\",\"args\":{\"path\":\"a\",\"lines\":99999}}".to_string(),
            "FINAL: ok".to_string(),
        ]);
        let (a, d) = make(
            "validate",
            Box::new(brain),
            Policy::default(),
            AgentConfig::default(),
        );
        let r = a.run("read", &[]);
        assert!(!r.steps[0].ok && r.steps[0].observation.contains("no such file"));
        assert_eq!(r.steps[1].kind, "invalid");
        assert!(r.steps[1].observation.contains("above 1000"));
        assert!(r.ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_helper_agent_is_smaller_and_cannot_delegate_further() {
        let brain = ScriptedBrain::new(vec![
            call("delegate", json!({"task": "what is 2+2?"})),
            "FINAL: 4".to_string(),
            "FINAL: parent saw a helper answer".to_string(),
        ]);
        let (a, d) = make(
            "delegate",
            Box::new(brain),
            Policy::default(),
            AgentConfig::default(),
        );
        let r = a.run("ask a helper", &[]);
        assert!(
            r.ok(),
            "{:?} {:?}",
            r.status,
            r.steps.iter().map(|s| &s.observation).collect::<Vec<_>>()
        );
        assert_eq!(r.steps[0].observation, "4");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn visible_tools_follow_the_policy() {
        let d = tmpdir("visible");
        let mem = Arc::new(Memory::new(&d.join("mem")));
        let ctx = Arc::new(
            ToolContext::new(&d.join("files"), mem, Policy::default(), &[] as &[PathBuf]).unwrap(),
        );
        let all = default_tools(&ctx);
        let default_names = visible_tools(&all, &Policy::default()).names();
        assert!(
            default_names.contains(&"calc".to_string())
                && default_names.contains(&"fetch_url".to_string())
                && default_names.contains(&"write_file".to_string())
                && !default_names.contains(&"python".to_string())
        );
        let limited = visible_tools(&all, &Policy::with_grants(&[])).names();
        assert!(
            limited.contains(&"calc".to_string())
                && !limited.contains(&"fetch_url".to_string())
                && !limited.contains(&"write_file".to_string())
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}
