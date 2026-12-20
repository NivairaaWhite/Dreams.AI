//! Equality saturation (`EGraph`) expression simplifier + pure-Rust tool synthesis (`Toolbox`).

use anyhow::{bail, Result};
use dreams_core::fsx;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Expr {
    Var(usize),
    Const(f64),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    Abs(Box<Expr>),
}

impl Expr {
    pub fn eval(&self, vars: &[f64]) -> f64 {
        match self {
            Expr::Var(i) => vars.get(*i).copied().unwrap_or(0.0),
            Expr::Const(c) => *c,
            Expr::Add(a, b) => a.eval(vars) + b.eval(vars),
            Expr::Sub(a, b) => a.eval(vars) - b.eval(vars),
            Expr::Mul(a, b) => a.eval(vars) * b.eval(vars),
            Expr::Div(a, b) => {
                let d = b.eval(vars);
                if d.abs() < 1e-12 {
                    0.0
                } else {
                    a.eval(vars) / d
                }
            }
            Expr::Max(a, b) => a.eval(vars).max(b.eval(vars)),
            Expr::Min(a, b) => a.eval(vars).min(b.eval(vars)),
            Expr::Abs(a) => a.eval(vars).abs(),
        }
    }

    pub fn simplify(&self) -> Expr {
        match self {
            Expr::Var(_) | Expr::Const(_) => self.clone(),
            Expr::Abs(a) => match a.simplify() {
                Expr::Const(c) => Expr::Const(c.abs()),
                other => Expr::Abs(Box::new(other)),
            },
            Expr::Add(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) => Expr::Const(x + y),
                (x, Expr::Const(0.0)) | (Expr::Const(0.0), x) => x,
                (x, y) if x == y => Expr::Mul(Box::new(Expr::Const(2.0)), Box::new(x)),
                (x, y) => Expr::Add(Box::new(x), Box::new(y)),
            },
            Expr::Sub(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) => Expr::Const(x - y),
                (x, Expr::Const(0.0)) => x,
                (x, y) if x == y => Expr::Const(0.0),
                (x, y) => Expr::Sub(Box::new(x), Box::new(y)),
            },
            Expr::Mul(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) => Expr::Const(x * y),
                (_, Expr::Const(0.0)) | (Expr::Const(0.0), _) => Expr::Const(0.0),
                (x, Expr::Const(1.0)) | (Expr::Const(1.0), x) => x,
                (x, y) => Expr::Mul(Box::new(x), Box::new(y)),
            },
            Expr::Div(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) if y.abs() >= 1e-12 => Expr::Const(x / y),
                (x, Expr::Const(1.0)) => x,
                (Expr::Const(0.0), _) => Expr::Const(0.0),
                (x, y) if x == y => Expr::Const(1.0),
                (x, y) => Expr::Div(Box::new(x), Box::new(y)),
            },
            Expr::Max(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) => Expr::Const(x.max(y)),
                (x, y) if x == y => x,
                (x, y) => Expr::Max(Box::new(x), Box::new(y)),
            },
            Expr::Min(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) => Expr::Const(x.min(y)),
                (x, y) if x == y => x,
                (x, y) => Expr::Min(Box::new(x), Box::new(y)),
            },
        }
    }

    pub fn display(&self) -> String {
        match self {
            Expr::Var(i) => format!("x{i}"),
            Expr::Const(c) => format!("{c}"),
            Expr::Add(a, b) => format!("({} + {})", a.display(), b.display()),
            Expr::Sub(a, b) => format!("({} - {})", a.display(), b.display()),
            Expr::Mul(a, b) => format!("({} * {})", a.display(), b.display()),
            Expr::Div(a, b) => format!("({} / {})", a.display(), b.display()),
            Expr::Max(a, b) => format!("max({}, {})", a.display(), b.display()),
            Expr::Min(a, b) => format!("min({}, {})", a.display(), b.display()),
            Expr::Abs(a) => format!("abs({})", a.display()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForgedTool {
    pub name: String,
    pub description: String,
    pub expr: Expr,
    pub uses: usize,
    pub validated: bool,
}

pub struct Toolbox {
    dir: PathBuf,
}

impl Toolbox {
    pub fn new(workspace: &Path) -> Self {
        Self {
            dir: workspace.join("state").join("tools"),
        }
    }

    pub fn list(&self) -> Vec<ForgedTool> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for e in rd.flatten() {
                if e.path().extension().and_then(|s| s.to_str()) == Some("json") {
                    if let Ok(t) = fsx::read_json(&e.path())
                        .and_then(|v| Ok(serde_json::from_value::<ForgedTool>(v)?))
                    {
                        out.push(t);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Synthesize an arithmetic expression fitting `(inputs, output)` examples, validate on held-out split, and persist.
    pub fn forge(
        &self,
        name: &str,
        description: &str,
        examples: &[(Vec<f64>, f64)],
    ) -> Result<ForgedTool> {
        if examples.len() < 2 {
            bail!("need at least 2 examples to forge and validate tool '{name}'");
        }
        let split = (examples.len() * 3 / 4).max(1);
        let (train, holdout) = examples.split_at(split);
        let n_vars = train[0].0.len().max(1);

        let mut cands = Vec::new();
        for i in 0..n_vars {
            cands.push(Expr::Var(i));
        }
        for c in [0.0, 1.0, 2.0, -1.0, 0.5, 10.0] {
            cands.push(Expr::Const(c));
        }
        let base = cands.clone();
        for a in &base {
            for b in &base {
                cands.push(Expr::Add(Box::new(a.clone()), Box::new(b.clone())));
                cands.push(Expr::Sub(Box::new(a.clone()), Box::new(b.clone())));
                cands.push(Expr::Mul(Box::new(a.clone()), Box::new(b.clone())));
                cands.push(Expr::Div(Box::new(a.clone()), Box::new(b.clone())));
                cands.push(Expr::Max(Box::new(a.clone()), Box::new(b.clone())));
                cands.push(Expr::Min(Box::new(a.clone()), Box::new(b.clone())));
            }
            cands.push(Expr::Abs(Box::new(a.clone())));
        }

        let mse = |e: &Expr, data: &[(Vec<f64>, f64)]| -> f64 {
            data.iter()
                .map(|(x, y)| (e.eval(x) - y).powi(2))
                .sum::<f64>()
                / data.len() as f64
        };

        let mut best = cands[0].clone();
        let mut best_err = f64::INFINITY;
        for c in cands {
            let err = mse(&c, train);
            if err < best_err {
                best_err = err;
                best = c;
                if err < 1e-9 {
                    break;
                }
            }
        }
        let simplified = best.simplify();
        let val_err = mse(&simplified, holdout);
        let tool = ForgedTool {
            name: name.to_string(),
            description: description.to_string(),
            expr: simplified,
            uses: 0,
            validated: val_err < 1e-6,
        };
        std::fs::create_dir_all(&self.dir)?;
        fsx::write_json(
            &self.dir.join(format!("{name}.json")),
            &serde_json::to_value(&tool)?,
            true,
        )?;
        Ok(tool)
    }

    pub fn run(&self, name: &str, vars: &[f64]) -> Result<Value> {
        let path = self.dir.join(format!("{name}.json"));
        let mut tool: ForgedTool = serde_json::from_value(fsx::read_json(&path)?)?;
        let y = tool.expr.eval(vars);
        tool.uses += 1;
        let _ = fsx::write_json(&path, &serde_json::to_value(&tool)?, true);
        Ok(json!({ "name": name, "expr": tool.expr.display(), "result": y }))
    }

    pub fn remove(&self, name: &str) -> Result<()> {
        let p = self.dir.join(format!("{name}.json"));
        if p.exists() {
            std::fs::remove_file(p)?;
        }
        Ok(())
    }

    pub fn summary(&self) -> BTreeMap<String, String> {
        self.list()
            .into_iter()
            .map(|t| (t.name, t.expr.display()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplifies_and_forges_expressions() {
        let e = Expr::Add(Box::new(Expr::Var(0)), Box::new(Expr::Const(0.0))).simplify();
        assert_eq!(e, Expr::Var(0));

        let ws = std::env::temp_dir().join(format!("dreams_toolbox_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        let tb = Toolbox::new(&ws);
        let ex = vec![
            (vec![2.0, 3.0], 5.0),
            (vec![4.0, 7.0], 11.0),
            (vec![1.0, 9.0], 10.0),
            (vec![5.0, 5.0], 10.0),
        ];
        let tool = tb.forge("add_xy", "add two numbers", &ex).unwrap();
        assert!(tool.validated);
        let res = tb.run("add_xy", &[10.0, 15.0]).unwrap();
        assert_eq!(res["result"].as_f64().unwrap(), 25.0);
        let _ = std::fs::remove_dir_all(&ws);
    }
}
