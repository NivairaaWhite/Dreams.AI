//! A safe calculator: arithmetic only. Numbers, `+ - * / // % **`, parentheses, a few math functions and constants. Nothing else can run.
//!
//! Semantics follow Python's (the original used `ast`): `/` is always a float, `//` and `%` floor, `**` binds tighter than a unary minus on its
//! left (`-2**2 = -4`) and is right-associative, `round(2.5) = 2` (banker's rounding), results print with up to 12 significant digits.
//! Integers are exact up to 128 bits (about 1.7e38); beyond that the calculator says so instead of silently losing digits (the Python original
//! used arbitrary precision). Error wording for exotic non-arithmetic input may differ from Python's.

use crate::tools::ToolError;

pub const MAX_DIGITS: usize = 300;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Num {
    I(i128),
    F(f64),
}

impl Num {
    fn f(self) -> f64 {
        match self {
            Num::I(i) => i as f64,
            Num::F(f) => f,
        }
    }
}

const ONLY_ARITH: &str = "only arithmetic is allowed (numbers, + - * / // % **, parentheses, sqrt sin cos tan log exp abs round min max floor ceil)";

fn too_big() -> ToolError {
    ToolError::new("the result is too large for exact integer arithmetic (this build keeps integers within 128 bits)")
}
fn cannot(msg: &str) -> ToolError {
    ToolError::new(format!("cannot compute that: {msg}"))
}
fn div0() -> ToolError {
    ToolError::new("division by zero")
}

// ------------------------------------------------------------------------------------------------------------ lexer

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(Num),
    Name(String),
    Str,
    Op(&'static str),
    LParen,
    RParen,
    Comma,
}

enum PErr {
    Syntax,
    Tool(ToolError),
}

fn lex(s: &str) -> Result<Vec<Tok>, PErr> {
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < cs.len() {
        let c = cs[i];
        if c == ' ' || c == '\t' {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && i + 1 < cs.len() && cs[i + 1].is_ascii_digit())
        {
            let start = i;
            let mut is_float = false;
            let mut text = String::new();
            while i < cs.len()
                && (cs[i].is_ascii_digit()
                    || (cs[i] == '_'
                        && i > start
                        && i + 1 < cs.len()
                        && cs[i + 1].is_ascii_digit()))
            {
                if cs[i] != '_' {
                    text.push(cs[i]);
                }
                i += 1;
            }
            if i < cs.len() && cs[i] == '.' {
                is_float = true;
                text.push('.');
                i += 1;
                while i < cs.len()
                    && (cs[i].is_ascii_digit()
                        || (cs[i] == '_' && i + 1 < cs.len() && cs[i + 1].is_ascii_digit()))
                {
                    if cs[i] != '_' {
                        text.push(cs[i]);
                    }
                    i += 1;
                }
            }
            if i < cs.len() && (cs[i] == 'e' || cs[i] == 'E') {
                let mut j = i + 1;
                if j < cs.len() && (cs[j] == '+' || cs[j] == '-') {
                    j += 1;
                }
                if j < cs.len() && cs[j].is_ascii_digit() {
                    is_float = true;
                    text.extend(&cs[i..j]);
                    while j < cs.len() && cs[j].is_ascii_digit() {
                        text.push(cs[j]);
                        j += 1;
                    }
                    i = j;
                }
            }
            if is_float {
                let v: f64 = text.parse().map_err(|_| PErr::Syntax)?;
                out.push(Tok::Num(Num::F(v)));
            } else {
                if text.len() > 1 && text.starts_with('0') && text.chars().any(|d| d != '0') {
                    return Err(PErr::Syntax); // Python refuses leading zeros in decimal integers
                }
                match text.parse::<i128>() {
                    Ok(v) => out.push(Tok::Num(Num::I(v))),
                    Err(_) => return Err(PErr::Tool(too_big())),
                }
            }
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < cs.len() && (cs[i].is_alphanumeric() || cs[i] == '_') {
                i += 1;
            }
            out.push(Tok::Name(cs[start..i].iter().collect()));
        } else if c == '"' || c == '\'' {
            let q = c;
            i += 1;
            let mut closed = false;
            while i < cs.len() {
                if cs[i] == '\\' {
                    i += 2;
                    continue;
                }
                if cs[i] == q {
                    closed = true;
                    i += 1;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(PErr::Syntax);
            }
            out.push(Tok::Str);
        } else {
            match c {
                '+' => out.push(Tok::Op("+")),
                '-' => out.push(Tok::Op("-")),
                '*' => {
                    if i + 1 < cs.len() && cs[i + 1] == '*' {
                        out.push(Tok::Op("**"));
                        i += 1;
                    } else {
                        out.push(Tok::Op("*"));
                    }
                }
                '/' => {
                    if i + 1 < cs.len() && cs[i + 1] == '/' {
                        out.push(Tok::Op("//"));
                        i += 1;
                    } else {
                        out.push(Tok::Op("/"));
                    }
                }
                '%' => out.push(Tok::Op("%")),
                '(' => out.push(Tok::LParen),
                ')' => out.push(Tok::RParen),
                ',' => out.push(Tok::Comma),
                _ => return Err(PErr::Syntax),
            }
            i += 1;
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------------ parser

#[derive(Debug)]
enum Node {
    Lit(Num),
    Other,
    Name(String),
    Bin(&'static str, Box<Node>, Box<Node>),
    Neg(Box<Node>),
    Pos(Box<Node>),
    Call(String, Vec<Node>),
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        self.pos += 1;
        t
    }

    fn expr(&mut self) -> Result<Node, PErr> {
        let mut l = self.term()?;
        while let Some(Tok::Op(op)) = self.peek().cloned() {
            if op == "+" || op == "-" {
                self.pos += 1;
                let r = self.term()?;
                l = Node::Bin(op, Box::new(l), Box::new(r));
            } else {
                break;
            }
        }
        Ok(l)
    }

    fn term(&mut self) -> Result<Node, PErr> {
        let mut l = self.factor()?;
        while let Some(Tok::Op(op)) = self.peek().cloned() {
            if matches!(op, "*" | "/" | "//" | "%") {
                self.pos += 1;
                let r = self.factor()?;
                l = Node::Bin(op, Box::new(l), Box::new(r));
            } else {
                break;
            }
        }
        Ok(l)
    }

    fn factor(&mut self) -> Result<Node, PErr> {
        match self.peek() {
            Some(Tok::Op("-")) => {
                self.pos += 1;
                Ok(Node::Neg(Box::new(self.factor()?)))
            }
            Some(Tok::Op("+")) => {
                self.pos += 1;
                Ok(Node::Pos(Box::new(self.factor()?)))
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<Node, PErr> {
        let base = self.atom()?;
        if let Some(Tok::Op("**")) = self.peek() {
            self.pos += 1;
            let exp = self.factor()?; // the exponent may carry its own sign: 2**-1
            return Ok(Node::Bin("**", Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<Node, PErr> {
        match self.next() {
            Some(Tok::Num(n)) => Ok(Node::Lit(n)),
            Some(Tok::Str) => Ok(Node::Other),
            Some(Tok::Name(name)) => {
                if let Some(Tok::LParen) = self.peek() {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if let Some(Tok::RParen) = self.peek() {
                        self.pos += 1;
                        return Ok(Node::Call(name, args));
                    }
                    loop {
                        args.push(self.expr()?);
                        match self.next() {
                            Some(Tok::Comma) => {
                                if let Some(Tok::RParen) = self.peek() {
                                    self.pos += 1;
                                    break;
                                }
                            }
                            Some(Tok::RParen) => break,
                            _ => return Err(PErr::Syntax),
                        }
                    }
                    Ok(Node::Call(name, args))
                } else {
                    Ok(Node::Name(name))
                }
            }
            Some(Tok::LParen) => {
                let e = self.expr()?;
                match self.next() {
                    Some(Tok::RParen) => Ok(e),
                    _ => Err(PErr::Syntax),
                }
            }
            _ => Err(PErr::Syntax),
        }
    }
}

// ------------------------------------------------------------------------------------------------------------ evaluation

fn ev(n: &Node, depth: usize) -> Result<Num, ToolError> {
    if depth > 40 {
        return Err(ToolError::new("expression nested too deeply"));
    }
    match n {
        Node::Lit(v) => Ok(*v),
        Node::Name(name) => match name.as_str() {
            "pi" => Ok(Num::F(std::f64::consts::PI)),
            "e" => Ok(Num::F(std::f64::consts::E)),
            "tau" => Ok(Num::F(std::f64::consts::TAU)),
            _ => Err(ToolError::new(ONLY_ARITH)),
        },
        Node::Other => Err(ToolError::new(ONLY_ARITH)),
        Node::Neg(x) => match ev(x, depth + 1)? {
            Num::I(i) => i.checked_neg().map(Num::I).ok_or_else(too_big),
            Num::F(f) => Ok(Num::F(-f)),
        },
        Node::Pos(x) => ev(x, depth + 1),
        Node::Bin(op, l, r) => {
            let a = ev(l, depth + 1)?;
            let b = ev(r, depth + 1)?;
            if *op == "**" {
                let (fa, fb) = (a.f(), b.f());
                if fb.abs() > 10000.0
                    || (fa.abs() > 1.0 && fb > 0.0 && fb * fa.abs().log10() > MAX_DIGITS as f64)
                {
                    return Err(ToolError::new("that power is too large to compute"));
                }
            }
            binop(op, a, b)
        }
        Node::Call(name, args) => {
            if !FUNCS.contains(&name.as_str()) {
                return Err(ToolError::new(ONLY_ARITH));
            }
            let vals: Result<Vec<Num>, ToolError> = args.iter().map(|a| ev(a, depth + 1)).collect();
            let vals = vals?;
            if name == "factorial" && (vals.is_empty() || vals[0].f() > 400.0) {
                return Err(ToolError::new("factorial argument too large"));
            }
            call(name, &vals)
        }
    }
}

fn floor_div_i(a: i128, b: i128) -> Result<i128, ToolError> {
    if b == 0 {
        return Err(div0());
    }
    let q = a.checked_div(b).ok_or_else(too_big)?;
    Ok(if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    })
}

fn mod_i(a: i128, b: i128) -> Result<i128, ToolError> {
    if b == 0 {
        return Err(div0());
    }
    let r = a.checked_rem(b).ok_or_else(too_big)?;
    Ok(if r != 0 && ((r < 0) != (b < 0)) {
        r + b
    } else {
        r
    })
}

fn binop(op: &str, a: Num, b: Num) -> Result<Num, ToolError> {
    use Num::*;
    match (op, a, b) {
        ("+", I(x), I(y)) => x.checked_add(y).map(I).ok_or_else(too_big),
        ("-", I(x), I(y)) => x.checked_sub(y).map(I).ok_or_else(too_big),
        ("*", I(x), I(y)) => x.checked_mul(y).map(I).ok_or_else(too_big),
        ("+", _, _) => Ok(F(a.f() + b.f())),
        ("-", _, _) => Ok(F(a.f() - b.f())),
        ("*", _, _) => Ok(F(a.f() * b.f())),
        ("/", _, _) => {
            if b.f() == 0.0 {
                return Err(div0());
            }
            Ok(F(a.f() / b.f()))
        }
        ("//", I(x), I(y)) => floor_div_i(x, y).map(I),
        ("//", _, _) => {
            if b.f() == 0.0 {
                return Err(div0());
            }
            Ok(F((a.f() / b.f()).floor()))
        }
        ("%", I(x), I(y)) => mod_i(x, y).map(I),
        ("%", _, _) => {
            let (x, y) = (a.f(), b.f());
            if y == 0.0 {
                return Err(div0());
            }
            let r = x % y;
            Ok(F(if r != 0.0 && ((r < 0.0) != (y < 0.0)) {
                r + y
            } else {
                r
            }))
        }
        ("**", I(x), I(y)) if y >= 0 => x.checked_pow(y as u32).map(I).ok_or_else(too_big),
        ("**", _, _) => {
            let (x, y) = (a.f(), b.f());
            if x == 0.0 && y < 0.0 {
                return Err(div0());
            }
            let r = x.powf(y);
            if r.is_nan() && !x.is_nan() && !y.is_nan() {
                return Err(cannot("the result is not a real number"));
            }
            if r.is_infinite() && x.is_finite() && y.is_finite() {
                return Err(cannot("(34, 'Numerical result out of range')"));
            }
            Ok(F(r))
        }
        _ => Err(ToolError::new(ONLY_ARITH)),
    }
}

const FUNCS: [&str; 21] = [
    "sqrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "log",
    "log10",
    "log2",
    "exp",
    "abs",
    "round",
    "min",
    "max",
    "floor",
    "ceil",
    "gcd",
    "factorial",
    "degrees",
    "radians",
];

fn f_to_int(x: f64) -> Result<Num, ToolError> {
    if x.is_nan() {
        return Err(cannot("cannot convert float NaN to integer"));
    }
    if x.is_infinite() {
        return Err(cannot("cannot convert float infinity to integer"));
    }
    if x.abs() >= 1.0e38 {
        return Err(too_big());
    }
    Ok(Num::I(x as i128))
}

fn as_int(n: Num) -> Result<i128, ToolError> {
    match n {
        Num::I(i) => Ok(i),
        Num::F(_) => Err(cannot("'float' object cannot be interpreted as an integer")),
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn round_to(x: f64, nd: i128) -> f64 {
    if nd >= 0 {
        let s = format!("{:.*}", nd.min(340) as usize, x); // exact decimal expansion, ties to even: what Python's round() does
        s.parse().unwrap_or(x)
    } else {
        let p = 10f64.powi((-nd).min(300) as i32);
        (x / p).round_ties_even() * p
    }
}

fn call(name: &str, args: &[Num]) -> Result<Num, ToolError> {
    use Num::*;
    let one = |args: &[Num]| -> Result<f64, ToolError> {
        if args.len() != 1 {
            return Err(cannot(&format!(
                "{name}() takes exactly one argument ({} given)",
                args.len()
            )));
        }
        Ok(args[0].f())
    };
    let domain = || cannot("math domain error");
    match name {
        "sqrt" => {
            let x = one(args)?;
            if x < 0.0 {
                return Err(domain());
            }
            Ok(F(x.sqrt()))
        }
        "sin" | "cos" | "tan" => {
            let x = one(args)?;
            if x.is_infinite() {
                return Err(domain());
            }
            Ok(F(match name {
                "sin" => x.sin(),
                "cos" => x.cos(),
                _ => x.tan(),
            }))
        }
        "asin" | "acos" => {
            let x = one(args)?;
            if !(-1.0..=1.0).contains(&x) {
                return Err(domain());
            }
            Ok(F(if name == "asin" { x.asin() } else { x.acos() }))
        }
        "atan" => Ok(F(one(args)?.atan())),
        "log" => {
            if args.len() == 2 {
                let (x, b) = (args[0].f(), args[1].f());
                if x <= 0.0 || b <= 0.0 {
                    return Err(domain());
                }
                if b == 1.0 {
                    return Err(div0());
                }
                return Ok(F(x.ln() / b.ln()));
            }
            let x = one(args)?;
            if x <= 0.0 {
                return Err(domain());
            }
            Ok(F(x.ln()))
        }
        "log10" | "log2" => {
            let x = one(args)?;
            if x <= 0.0 {
                return Err(domain());
            }
            Ok(F(if name == "log10" { x.log10() } else { x.log2() }))
        }
        "exp" => {
            let x = one(args)?;
            let r = x.exp();
            if r.is_infinite() && x.is_finite() {
                return Err(cannot("math range error"));
            }
            Ok(F(r))
        }
        "abs" => {
            if args.len() != 1 {
                return Err(cannot(&format!(
                    "abs() takes exactly one argument ({} given)",
                    args.len()
                )));
            }
            match args[0] {
                I(i) => i.checked_abs().map(I).ok_or_else(too_big),
                F(f) => Ok(F(f.abs())),
            }
        }
        "round" => match args {
            [x] => match *x {
                I(i) => Ok(I(i)),
                F(f) => f_to_int(f.round_ties_even()),
            },
            [x, nd] => {
                let nd = as_int(*nd)?;
                match *x {
                    I(i) if nd >= 0 => Ok(I(i)),
                    I(i) => {
                        let p = 10i128
                            .checked_pow((-nd).min(38) as u32)
                            .ok_or_else(too_big)?;
                        let q = i.div_euclid(p);
                        let r = i.rem_euclid(p);
                        let up = r * 2 > p || (r * 2 == p && q % 2 != 0);
                        Ok(I((q + if up { 1 } else { 0 }) * p))
                    }
                    F(f) => Ok(F(round_to(f, nd))),
                }
            }
            _ => Err(cannot(&format!(
                "round() takes at most 2 arguments ({} given)",
                args.len()
            ))),
        },
        "min" | "max" => {
            if args.is_empty() {
                return Err(cannot(&format!(
                    "{name} expected at least 1 argument, got 0"
                )));
            }
            if args.len() == 1 {
                return Err(cannot(&format!(
                    "'{}' object is not iterable",
                    if matches!(args[0], I(_)) {
                        "int"
                    } else {
                        "float"
                    }
                )));
            }
            let mut best = args[0];
            for &a in &args[1..] {
                if (name == "min" && a.f() < best.f()) || (name == "max" && a.f() > best.f()) {
                    best = a;
                }
            }
            Ok(best)
        }
        "floor" | "ceil" => {
            if args.len() != 1 {
                return Err(cannot(&format!(
                    "{name}() takes exactly one argument ({} given)",
                    args.len()
                )));
            }
            match args[0] {
                I(i) => Ok(I(i)),
                F(f) => f_to_int(if name == "floor" { f.floor() } else { f.ceil() }),
            }
        }
        "gcd" => {
            let mut g = 0i128;
            for &a in args {
                g = gcd(g, as_int(a)?);
            }
            Ok(I(g))
        }
        "factorial" => {
            let n = as_int(args[0])?;
            if n < 0 {
                return Err(cannot("factorial() not defined for negative values"));
            }
            let mut acc: i128 = 1;
            for k in 2..=n {
                acc = acc.checked_mul(k).ok_or_else(too_big)?;
            }
            Ok(I(acc))
        }
        "degrees" => Ok(F(one(args)?.to_degrees())),
        "radians" => Ok(F(one(args)?.to_radians())),
        _ => Err(ToolError::new(ONLY_ARITH)),
    }
}

/// Evaluate arithmetic only. See the module docs for the exact dialect.
pub fn safe_eval(expr: &str) -> Result<Num, ToolError> {
    let trimmed = crate::util::py_strip(expr);
    if trimmed.is_empty() {
        return Err(ToolError::new(
            "give an arithmetic expression, e.g. 12*(3+4)",
        ));
    }
    let e = trimmed
        .replace('^', "**")
        .replace('×', "*")
        .replace('÷', "/")
        .replace('−', "-");
    if e.chars().count() > 400 {
        return Err(ToolError::new("expression too long"));
    }
    let syntax = || {
        ToolError::new(format!(
            "not an arithmetic expression: {}",
            py_repr(&crate::util::take_chars(&e, 80))
        ))
    };
    let toks = match lex(&e) {
        Ok(t) => t,
        Err(PErr::Syntax) => return Err(syntax()),
        Err(PErr::Tool(t)) => return Err(t),
    };
    if toks.is_empty() {
        return Err(syntax());
    }
    let mut p = Parser { toks, pos: 0 };
    let tree = match p.expr() {
        Ok(t) => t,
        Err(PErr::Syntax) => return Err(syntax()),
        Err(PErr::Tool(t)) => return Err(t),
    };
    if p.pos < p.toks.len() {
        return Err(syntax());
    }
    ev(&tree, 1)
}

/// Python's `repr` of a str (single quotes unless the text has a single quote and no double quote).
fn py_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// C's `%.{prec}g`.
pub fn format_g(v: f64, prec: usize) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let e = format!("{:.*e}", prec - 1, v);
    let (mant, exp) = e.split_once('e').unwrap_or((e.as_str(), "0"));
    let x: i32 = exp.parse().unwrap_or(0);
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if x < -4 || x >= prec as i32 {
        format!(
            "{}e{}{:02}",
            strip(mant),
            if x < 0 { '-' } else { '+' },
            x.abs()
        )
    } else {
        let decimals = (prec as i32 - 1 - x).max(0) as usize;
        strip(&format!("{:.*}", decimals, v))
    }
}

/// How a result is shown: integers exactly, floats with up to 12 significant digits (and as integers when they are whole and below 1e15).
pub fn fmt_number(v: Num) -> Result<String, ToolError> {
    match v {
        Num::I(i) => {
            let s = i.to_string();
            if s.len() > MAX_DIGITS {
                return Err(ToolError::new("the result has too many digits"));
            }
            Ok(s)
        }
        Num::F(f) => {
            if f.is_nan() || f.is_infinite() {
                return Err(ToolError::new("the result is not a finite number"));
            }
            if f == f.trunc() && f.abs() < 1e15 {
                return Ok(format!("{}", f as i64));
            }
            Ok(format_g(f, 12))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(e: &str) -> String {
        match safe_eval(e).and_then(fmt_number) {
            Ok(s) => s,
            Err(e) => format!("ERR {}", e.0),
        }
    }

    #[test]
    fn python_semantics() {
        assert_eq!(run("17*23"), "391");
        assert_eq!(run("-7//2"), "-4");
        assert_eq!(run("-7%3"), "2");
        assert_eq!(run("7%-3"), "-2");
        assert_eq!(run("-2**2"), "-4");
        assert_eq!(run("2**3**2"), "512");
        assert_eq!(run("2**-1"), "0.5");
        assert_eq!(run("round(2.5)"), "2");
        assert_eq!(run("round(3.5)"), "4");
        assert_eq!(run("round(2.675, 2)"), "2.67");
        assert_eq!(run("1/3"), "0.333333333333");
        assert_eq!(run("0.1+0.2"), "0.3");
        assert_eq!(run("1e20"), "1e+20");
        assert_eq!(run("1e-7"), "1e-07");
        assert_eq!(run("10**15+0.5"), "1e+15");
        assert_eq!(run("-0.0"), "0");
        assert_eq!(run("3 × 4"), "12");
        assert!(run("1/0").contains("division by zero"));
        assert!(run("1+").starts_with("ERR not an arithmetic expression: '1+'"));
        assert!(run("__import__('os')").contains("only arithmetic"));
        assert!(run("2**100000").contains("too large"));
    }

    #[test]
    fn g_format() {
        assert_eq!(format_g(2.5, 12), "2.5");
        assert_eq!(format_g(123456.789, 12), "123456.789");
        assert_eq!(format_g(0.000123, 12), "0.000123");
        assert_eq!(format_g(1e100, 12), "1e+100");
    }
}
