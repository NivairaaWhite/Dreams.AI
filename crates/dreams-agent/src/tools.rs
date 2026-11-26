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
    pub const ALL: [Perm; 6] = [Perm::Read, Perm::Memory, Perm::Compute, Perm::Write, Perm::Exec, Perm::Net];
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
    !b.is_empty() && b.len() <= 32 && b[0].is_ascii_lowercase() && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
}

impl Tool {
    pub fn new(name: &str, perm: Perm, description: &str, schema_json: Value, func: ToolFn) -> Result<Tool, String> {
        if !valid_name(name) {
            return Err(format!("tool name {name:?}: use lower-case letters, digits and underscores, starting with a letter (max 32)"));
        }
        let schema = Schema::compile(&schema_json).map_err(|e| e.to_string())?;
        if !matches!(schema, Schema::Obj { .. }) {
            return Err(format!("tool {name}: the argument schema must be an object schema"));
        }
        Ok(Tool { name: name.to_string(), perm, description: description.to_string(), schema_json, schema, func })
    }

    /// `name(required,optional?)`, argument names in schema order.
    pub fn signature(&self) -> String {
        let Schema::Obj { props, required } = &self.schema else { return format!("{}()", self.name) };
        let parts: Vec<String> = props.iter().map(|(k, _)| if required.contains(k) { k.clone() } else { format!("{k}?") }).collect();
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
        Policy { grant: Perm::DEFAULT.iter().copied().collect(), approve: None, hosts: Vec::new() }
    }
}

impl Policy {
    pub fn with_grants(extra: &[Perm]) -> Policy {
        let mut p = Policy::default();
        p.grant.extend(extra.iter().copied());
        p
    }

    pub fn decide(&self, tool: &Tool, args: &Value) -> (bool, String) {
        if self.grant.contains(&tool.perm) {
            return (true, String::new());
        }
        if let Some(ap) = &self.approve {
            let name = tool.name.clone();
            let perm = tool.perm.as_str();
            // a broken approver must mean "no", never "yes"
            return match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ap(&name, args, perm))) {
                Ok(true) => (true, String::new()),
                Ok(false) => (false, format!("the user declined {} (needs '{}')", tool.name, perm)),
                Err(_) => (false, "approval failed (the approver crashed)".to_string()),
            };
        }
        (false, format!("{} needs the '{}' permission, which is not granted", tool.name, tool.perm.as_str()))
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
            return Err(format!("a tool named {:?} is already registered", tool.name));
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
        Ok(ToolRegistry { tools: self.tools.iter().filter(|t| names.contains(&t.name)).cloned().collect() })
    }

    pub fn without(&self, names: &[&str]) -> ToolRegistry {
        ToolRegistry { tools: self.tools.iter().filter(|t| !names.contains(&t.name.as_str())).cloned().collect() }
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

fn looks_absolute(rel: &str) -> bool {
    let b = rel.as_bytes();
    Path::new(rel).is_absolute() || rel.starts_with('/') || rel.starts_with('~') || rel.starts_with("\\\\") || (b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/'))
}

/// Resolve `rel` inside `root`. Refuses absolute paths, `..` that climbs out, NUL bytes and symlinks that lead outside (a dangling symlink
/// is refused too: writing through it could create a file outside).
pub fn safe_path(root: &Path, rel: &str, must_exist: bool) -> Result<PathBuf, ToolError> {
    if rel.trim().is_empty() || rel.contains('\0') {
        return Err(ToolError::new("the path must be a non-empty string"));
    }
    if looks_absolute(rel) {
        return Err(ToolError::new("only paths inside the agent's folder are allowed (give a relative path)"));
    }
    let escape = || ToolError::new("that path leaves the agent's folder");
    let root_real = std::fs::canonicalize(root).map_err(|e| ToolError::new(format!("the agent folder is not usable: {e}")))?;
    let mut cur = root_real.clone();
    for comp in Path::new(&rel.replace('\\', "/")).components() {
        match comp {
            Component::Normal(c) => {
                cur.push(c);
                match std::fs::canonicalize(&cur) {
                    Ok(real) => cur = real,
                    Err(_) => {
                        if std::fs::symlink_metadata(&cur).map(|m| m.file_type().is_symlink()).unwrap_or(false) {
                            return Err(escape());
                        }
                    }
                }
            }
            Component::ParentDir => {
                cur.pop();
            }
            Component::CurDir => {}
            _ => return Err(ToolError::new("only paths inside the agent's folder are allowed (give a relative path)")),
        }
        if !cur.starts_with(&root_real) {
            return Err(escape());
        }
    }
    if must_exist && !cur.exists() {
        return Err(ToolError::new(format!("no such file or folder: {rel}")));
    }
    Ok(cur)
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
    fn path_escapes_are_refused() {
        let root = tmp("paths");
        std::fs::write(root.join("a.txt"), "hi").unwrap();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        assert!(safe_path(&root, "a.txt", true).is_ok());
        assert!(safe_path(&root, "sub/../a.txt", true).is_ok());
        assert!(safe_path(&root, "new/file.txt", false).is_ok());
        for bad in ["../x", "sub/../../x", "/etc/passwd", "C:\\Windows", "~/x", "\\\\server\\share", "", "  ", "a\0b"] {
            assert!(safe_path(&root, bad, false).is_err(), "{bad:?} must be refused");
        }
        assert!(safe_path(&root, "nope.txt", true).is_err());
        #[cfg(unix)]
        {
            let outside = tmp("outside");
            std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
            assert!(safe_path(&root, "link/secret.txt", false).is_err(), "a symlink out of the root must not be followed");
            std::os::unix::fs::symlink(root.join("gone"), root.join("dangling")).unwrap();
            assert!(safe_path(&root, "dangling", false).is_err());
            let _ = std::fs::remove_dir_all(&outside);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn policy_is_deny_by_default_and_a_crashing_approver_means_no() {
        let write = dummy("w", Perm::Write);
        let read = dummy("r", Perm::Read);
        let args = json!({"x": "a"});
        let mut p = Policy::default();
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
    fn registry_and_signature() {
        let mut reg = ToolRegistry::new();
        reg.add(dummy("a", Perm::Read)).unwrap();
        reg.add(dummy("b", Perm::Write)).unwrap();
        assert!(reg.add(dummy("a", Perm::Read)).is_err());
        assert_eq!(reg.get("a").unwrap().signature(), "a(x,y?)");
        assert_eq!(reg.without(&["a"]).names(), vec!["b".to_string()]);
        assert!(reg.subset(&["zzz".to_string()]).is_err());
        assert!(Tool::new("Bad-Name", Perm::Read, "", json!({"type": "object"}), Arc::new(|_| Ok(Value::Null))).is_err());
        assert!(Tool::new("notobj", Perm::Read, "", json!({"type": "string"}), Arc::new(|_| Ok(Value::Null))).is_err());
    }

    #[test]
    fn result_text_cuts_loudly() {
        assert_eq!(result_text(&Value::Null, 10), "ok");
        assert_eq!(result_text(&json!({"a": 1}), 100), "{\"a\":1}");
        assert_eq!(result_text(&json!("abcdef"), 3), "abc ...[cut: 3 more characters]");
    }
}
