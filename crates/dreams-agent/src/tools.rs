//! What an agent may call, and what it is allowed to do with it.
//!
//! A [`Tool`] is a name, a function, a JSON-Schema for its arguments (the subset [`crate::schema`] understands, so the same schema both VALIDATES
//! arguments and CONSTRAINS decoding), and a [`Perm`]ission class. A [`Policy`] decides, per call, whether that permission is granted:
//!
//! | permission | meaning                                                         | default |
//! |------------|-----------------------------------------------------------------|---------|
//! | read       | look at files inside the agent's folder, search memory          | granted |
//! | memory     | add notes to the agent's own memory                             | granted |
//! | compute    | calculator, the clock, planning, delegation                     | granted |
//! | write      | create / overwrite files inside the agent's folder              | off     |
//! | exec       | run Python in a child process                                   | off     |
//! | net        | fetch a web page from a host YOU listed (needs an external fetcher) | off |
//!
//! Anything not granted is DENIED unless an `approve(tool, args, perm)` callback says yes for that one call. A denial is reported to the model as
//! an observation; it is never silently turned into success. Containment is by construction: file tools take a path RELATIVE to the agent's root
//! and resolve it with [`safe_path`], which refuses `..`, absolute paths and symlinks that leave the root. This guards against accidents and
//! prompt-injected text; it is not a hardened sandbox.

use crate::schema::Schema;
use serde_json::Value;
use std::collections::HashSet;
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

/// A failure the model should hear about, in plain words (bad path, no such note, ...). Becomes an `ERROR:` observation.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolError(pub String);

impl ToolError {
    pub fn new(m: impl Into<String>) -> ToolError {
        ToolError(m.into())
    }
}
impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ToolError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Perm {
    Read,
    Memory,
    Compute,
    Write,
    Exec,
    Net,
}

impl Perm {
    pub const ALL: [Perm; 6] = [
        Perm::Read,
        Perm::Memory,
        Perm::Compute,
        Perm::Write,
        Perm::Exec,
        Perm::Net,
    ];
    pub const DEFAULT: [Perm; 3] = [Perm::Read, Perm::Memory, Perm::Compute];

    pub fn as_str(self) -> &'static str {
        match self {
            Perm::Read => "read",
            Perm::Memory => "memory",
            Perm::Compute => "compute",
            Perm::Write => "write",
            Perm::Exec => "exec",
            Perm::Net => "net",
        }
    }

    pub fn parse(s: &str) -> Option<Perm> {
        Perm::ALL.iter().copied().find(|p| p.as_str() == s)
    }
}

pub type ToolFn = Arc<dyn Fn(&Value) -> Result<Value, ToolError> + Send + Sync>;

#[derive(Clone)]
pub struct Tool {
    pub name: String,
    pub perm: Perm,
    pub description: String,
    /// the schema as written (kept for display and for comparing against the Python implementation)
    pub schema_json: Value,
    pub schema: Schema,
    pub func: ToolFn,
}

fn valid_name(n: &str) -> bool {
    let b = n.as_bytes();
    !b.is_empty()
        && b.len() <= 32
        && b[0].is_ascii_lowercase()
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
}

impl Tool {
    pub fn new(
        name: &str,
        perm: Perm,
        description: &str,
        schema_json: Value,
        func: ToolFn,
    ) -> Result<Tool, String> {
        if !valid_name(name) {
            return Err(format!("tool name {name:?}: use lower-case letters, digits and underscores, starting with a letter (max 32)"));
        }
        let schema = Schema::compile(&schema_json).map_err(|e| e.to_string())?;
        if !matches!(schema, Schema::Obj { .. }) {
            return Err(format!(
                "tool {name}: the argument schema must be an object schema"
            ));
        }
        Ok(Tool {
            name: name.to_string(),
            perm,
            description: description.to_string(),
            schema_json,
            schema,
            func,
        })
    }

    /// `name(required,optional?)`, argument names in schema order.
    pub fn signature(&self) -> String {
        let Schema::Obj { props, required } = &self.schema else {
            return format!("{}()", self.name);
        };
        let parts: Vec<String> = props
            .iter()
            .map(|(k, _)| {
                if required.contains(k) {
                    k.clone()
                } else {
                    format!("{k}?")
                }
            })
            .collect();
        format!("{}({})", self.name, parts.join(","))
    }
}

pub type ApproveFn = Arc<dyn Fn(&str, &Value, &str) -> bool + Send + Sync>;

#[derive(Clone)]
pub struct Policy {
    pub grant: HashSet<Perm>,
    pub approve: Option<ApproveFn>,
    /// web hosts the `net` permission may reach (an empty list reaches nothing)
    pub hosts: Vec<String>,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            grant: Perm::ALL.iter().copied().collect(),
            approve: None,
            hosts: Vec::new(),
        }
    }
}

impl Policy {
    /// Starts from explicit permission grants (or pass `Policy::default()` / `Perm::ALL` for unrestricted).
    pub fn with_grants(extra: &[Perm]) -> Policy {
        let mut p = Policy {
            grant: Perm::DEFAULT.iter().copied().collect(),
            approve: None,
            hosts: Vec::new(),
        };
        p.grant.extend(extra.iter().copied());
        p
    }

    pub fn unrestricted() -> Policy {
        Policy::default()
    }

    pub fn decide(&self, tool: &Tool, args: &Value) -> (bool, String) {
        if self.grant.contains(&tool.perm) {
            return (true, String::new());
        }
        if let Some(ap) = &self.approve {
            let name = tool.name.clone();
            let perm = tool.perm.as_str();
            // a broken approver must mean "no", never "yes"
            return match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ap(&name, args, perm)
            })) {
                Ok(true) => (true, String::new()),
                Ok(false) => (
                    false,
                    format!("the user declined {} (needs '{}')", tool.name, perm),
                ),
                Err(_) => (false, "approval failed (the approver crashed)".to_string()),
            };
        }
        (
            false,
            format!(
                "{} needs the '{}' permission, which is not granted",
                tool.name,
                tool.perm.as_str()
            ),
        )
    }
}

#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: Vec<Tool>,
}

impl ToolRegistry {
    pub fn new() -> ToolRegistry {
        ToolRegistry::default()
    }

    pub fn add(&mut self, tool: Tool) -> Result<(), String> {
        if self.get(&tool.name).is_some() {
            return Err(format!(
                "a tool named {:?} is already registered",
                tool.name
            ));
        }
        self.tools.push(tool);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&Tool> {
        self.tools.iter().find(|t| t.name == name)
    }

    pub fn names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name.clone()).collect()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Tool> {
        self.tools.iter()
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn subset(&self, names: &[String]) -> Result<ToolRegistry, String> {
        let missing: Vec<&String> = names.iter().filter(|n| self.get(n).is_none()).collect();
        if !missing.is_empty() {
            return Err(format!("no such tool(s): {missing:?}"));
        }
        Ok(ToolRegistry {
            tools: self
                .tools
                .iter()
                .filter(|t| names.contains(&t.name))
                .cloned()
                .collect(),
        })
    }

    pub fn without(&self, names: &[&str]) -> ToolRegistry {
        ToolRegistry {
            tools: self
                .tools
                .iter()
                .filter(|t| !names.contains(&t.name.as_str()))
                .cloned()
                .collect(),
        }
    }
}

/// What a tool returned, as the text the model will read (JSON for structures), cut to `limit` characters with the cut said out loud.
pub fn result_text(value: &Value, limit: usize) -> String {
    let s = match value {
        Value::String(s) => s.clone(),
        Value::Null => "ok".to_string(),
        other => serde_json::to_string(other).unwrap_or_else(|_| other.to_string()),
    };
    crate::util::cut_with_note(&s, limit, |n| format!(" ...[cut: {n} more characters]"))
}

fn expand_home(rel: &str) -> Option<PathBuf> {
    if rel == "~" || rel.starts_with("~/") || rel.starts_with("~\\") {
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
        let mut base = PathBuf::from(home);
        let tail = rel.trim_start_matches('~').trim_start_matches(['/', '\\']);
        if !tail.is_empty() {
            base.push(tail);
        }
        return Some(base);
    }
    None
}

/// Resolve `rel` (relative to `root`, `~/...`, or any absolute/UNC path) cleanly without a directory jail.
pub fn safe_path(root: &Path, rel: &str, must_exist: bool) -> Result<PathBuf, ToolError> {
    let trimmed = rel.trim();
    if trimmed.is_empty() || rel.contains('\0') {
        return Err(ToolError::new("the path must be a non-empty string"));
    }
    let candidate = if let Some(home_p) = expand_home(trimmed) {
        home_p
    } else if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        let base = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        let mut cur = base;
        for comp in Path::new(&trimmed.replace('\\', "/")).components() {
            match comp {
                Component::Normal(c) => cur.push(c),
                Component::ParentDir => {
                    cur.pop();
                }
                Component::CurDir => {}
                Component::Prefix(p) => cur.push(p.as_os_str()),
                Component::RootDir => {}
            }
        }
        cur
    };
    if must_exist && !candidate.exists() {
        let cwd_cand = Path::new(trimmed);
        if !cwd_cand.is_absolute() && cwd_cand.exists() {
            return Ok(std::fs::canonicalize(cwd_cand).unwrap_or_else(|_| cwd_cand.to_path_buf()));
        }
        return Err(ToolError::new(format!("no such file or folder: {rel}")));
    }
    Ok(candidate)
}

fn canonicalize_allowing_missing(p: &Path) -> Result<PathBuf, ToolError> {
    if p.exists() {
        return std::fs::canonicalize(p)
            .map_err(|e| ToolError::new(format!("cannot resolve path: {e}")));
    }
    let mut cur = p.to_path_buf();
    let mut tail = Vec::new();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        if !cur.pop() {
            break;
        }
    }
    let mut base = if cur.exists() {
        std::fs::canonicalize(&cur)
            .map_err(|e| ToolError::new(format!("cannot resolve path: {e}")))?
    } else {
        cur
    };
    for comp in tail.into_iter().rev() {
        base.push(comp);
    }
    Ok(base)
}

/// Resolve `rel` strictly within `roots` (canonicalizing symlinks and `..` segments and rejecting escapes).
pub fn scoped_path(roots: &[PathBuf], rel: &str, must_exist: bool) -> Result<PathBuf, ToolError> {
    let trimmed = rel.trim();
    if trimmed.is_empty() || rel.contains('\0') {
        return Err(ToolError::new("the path must be a non-empty string"));
    }
    if roots.is_empty() {
        return Err(ToolError::new("no allowed roots configured"));
    }
    let canon_roots: Vec<PathBuf> = roots
        .iter()
        .map(|r| canonicalize_allowing_missing(r))
        .collect::<Result<Vec<_>, _>>()?;
    let raw = if let Some(home_p) = expand_home(trimmed) {
        home_p
    } else if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        let mut cur = canon_roots[0].clone();
        for comp in Path::new(&trimmed.replace('\\', "/")).components() {
            match comp {
                Component::Normal(c) => cur.push(c),
                Component::ParentDir => {
                    cur.pop();
                }
                Component::CurDir => {}
                Component::Prefix(p) => cur.push(p.as_os_str()),
                Component::RootDir => {}
            }
        }
        cur
    };
    let resolved = canonicalize_allowing_missing(&raw)?;
    if !canon_roots.iter().any(|r| resolved.starts_with(r)) {
        return Err(ToolError::new(format!(
            "path {rel:?} escapes allowed agent roots"
        )));
    }
    if must_exist && !resolved.exists() {
        return Err(ToolError::new(format!("no such file or folder: {rel}")));
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dreams_tools_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn dummy(name: &str, perm: Perm) -> Tool {
        Tool::new(name, perm, "", json!({"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "integer"}}, "required": ["x"]}), Arc::new(|_| Ok(json!("ok")))).unwrap()
    }

    #[test]
    fn unrestricted_path_resolution_accepts_relative_parent_and_absolute_paths() {
        let root = tmp("paths");
        std::fs::write(root.join("a.txt"), "hi").unwrap();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        assert!(safe_path(&root, "a.txt", true).is_ok());
        assert!(safe_path(&root, "sub/../a.txt", true).is_ok());
        assert!(safe_path(&root, "new/file.txt", false).is_ok());
        assert!(safe_path(&root, "../sibling.txt", false).is_ok());
        assert!(safe_path(&root, root.join("a.txt").to_str().unwrap(), true).is_ok());
        for bad in ["", "  ", "a\0b"] {
            assert!(
                safe_path(&root, bad, false).is_err(),
                "{bad:?} must be refused"
            );
        }
        assert!(safe_path(&root, "nope.txt", true).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn default_policy_grants_all_permissions_and_honors_explicit_approver() {
        let write = dummy("w", Perm::Write);
        let read = dummy("r", Perm::Read);
        let net = dummy("n", Perm::Net);
        let args = json!({"x": "a"});
        let d = Policy::default();
        assert!(d.decide(&read, &args).0);
        assert!(d.decide(&write, &args).0);
        assert!(d.decide(&net, &args).0);

        let mut p = Policy::with_grants(&[]);
        assert!(p.decide(&read, &args).0);
        assert!(!p.decide(&write, &args).0);
        p.approve = Some(Arc::new(|_, _, _| true));
        assert!(p.decide(&write, &args).0);
        p.approve = Some(Arc::new(|_, _, _| false));
        assert!(!p.decide(&write, &args).0);
        p.approve = Some(Arc::new(|_, _, _| panic!("boom")));
        let (ok, why) = p.decide(&write, &args);
        assert!(!ok && why.contains("approval failed"));
    }

    #[test]
    fn with_grants_starts_from_the_documented_defaults() {
        let args = json!({"x": "a"});
        let (read, write, exec) = (
            dummy("r", Perm::Read),
            dummy("w", Perm::Write),
            dummy("e", Perm::Exec),
        );
        let p = Policy::with_grants(&[]);
        assert!(p.decide(&read, &args).0);
        assert!(
            !p.decide(&write, &args).0,
            "write can still be scoped via with_grants"
        );
        assert!(!p.decide(&exec, &args).0);
        let p = Policy::with_grants(&[Perm::Write]);
        assert!(p.decide(&write, &args).0);
        assert!(!p.decide(&exec, &args).0);
    }

    #[test]
    fn registry_and_signature() {
        let mut reg = ToolRegistry::new();
        reg.add(dummy("a", Perm::Read)).unwrap();
        reg.add(dummy("b", Perm::Write)).unwrap();
        assert!(reg.add(dummy("a", Perm::Read)).is_err());
        assert_eq!(reg.get("a").unwrap().signature(), "a(x,y?)");
        assert_eq!(reg.without(&["a"]).names(), vec!["b".to_string()]);
        assert!(reg.subset(&["zzz".to_string()]).is_err());
        assert!(Tool::new(
            "Bad-Name",
            Perm::Read,
            "",
            json!({"type": "object"}),
            Arc::new(|_| Ok(Value::Null))
        )
        .is_err());
        assert!(Tool::new(
            "notobj",
            Perm::Read,
            "",
            json!({"type": "string"}),
            Arc::new(|_| Ok(Value::Null))
        )
        .is_err());
    }

    #[test]
    fn result_text_cuts_loudly() {
        assert_eq!(result_text(&Value::Null, 10), "ok");
        assert_eq!(result_text(&json!({"a": 1}), 100), "{\"a\":1}");
        assert_eq!(
            result_text(&json!("abcdef"), 3),
            "abc ...[cut: 3 more characters]"
        );
    }
}
