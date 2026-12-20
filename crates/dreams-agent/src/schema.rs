//! JSON-Schema-guided PREFIX checking: the engine behind constrained decoding.
//!
//! A language model samples one token at a time. To guarantee that what it writes is a well-formed tool call, the sampler asks, for each
//! candidate token, "if I append this, can the text still become a valid value of the schema?". [`check`] answers exactly that:
//!
//! * `Invalid`   no continuation can make `data` a value of the schema
//! * `Partial`   `data` is a proper prefix of some valid value
//! * `Complete`  `data` is a whole valid value
//!
//! It works on BYTES (the tokenizer is byte-level, so a token can be half a UTF-8 character) and re-parses the whole prefix each time: simple,
//! obviously correct, and cheap next to a transformer forward pass (prefixes are a few hundred bytes).
//!
//! The accepted language is deliberately CANONICAL, because a fixed format is also the easiest thing for a small model to learn: compact JSON
//! (no whitespace outside strings); object keys in the order the schema lists them (an optional key may be skipped, a required one may not,
//! no extra keys); integers without fraction or exponent; numbers bounded to 20 characters and 2 exponent digits.
//!
//! The schema is compiled ONCE into the typed [`Schema`] enum, so an unsupported keyword is rejected up front ([`Schema::compile`]) instead
//! of being silently mis-handled at decode time. Supported: `type` (string, integer, number, boolean, null, object, array), `enum` (strings),
//! `anyOf`, `properties`, `required`, `items`, `minLength`/`maxLength`, `minItems`/`maxItems`, integer `minimum`/`maximum` (enforced while
//! decoding; for floats only checked afterwards by [`validate`]), and `grounded` (a string must be a substring of the text given to
//! [`check`]: copy-from-the-request decoding).
//!
//! This guarantees FORM, not sense: a model forced to write `{"tool":"calc","args":{"expression":...}}` can still write a meaningless expression.

use serde_json::Value;
use std::collections::HashSet;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Invalid,
    Partial,
    Complete,
}

/// internal: value finished / ran out of data / finished AND may still grow (a number)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    D,
    P,
    E,
}

struct Bad;
type Res = Result<(St, usize), Bad>;

pub const MAX_NUMBER_CHARS: usize = 20;
pub const MAX_EXP_DIGITS: usize = 2;
const SUPPORTED: [&str; 16] = [
    "type",
    "enum",
    "anyOf",
    "properties",
    "required",
    "items",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "description",
    "default",
    "title",
    "grounded",
];
const TYPES: [&str; 7] = [
    "string", "integer", "number", "boolean", "null", "object", "array",
];

#[derive(Debug, Clone, PartialEq)]
pub struct SchemaError(pub String);

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for SchemaError {}

/// A numeric bound exactly as the schema wrote it (kept for error messages) and as a float.
#[derive(Clone, Debug, PartialEq)]
pub struct Bound {
    pub v: f64,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Schema {
    Str {
        min_len: usize,
        max_len: Option<usize>,
        grounded: bool,
    },
    Int {
        min: Option<Bound>,
        max: Option<Bound>,
    },
    Num {
        min: Option<Bound>,
        max: Option<Bound>,
    },
    Bool,
    Null,
    Enum(Vec<String>),
    Any(Vec<Schema>),
    Obj {
        props: Vec<(String, Schema)>,
        required: Vec<String>,
    },
    Arr {
        items: Box<Schema>,
        min: usize,
        max: Option<usize>,
    },
}

fn err<T>(m: String) -> Result<T, SchemaError> {
    Err(SchemaError(m))
}

fn as_count(v: &Value) -> Option<usize> {
    v.as_u64()
        .map(|x| x as usize)
        .or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f as usize))
}

fn bound(v: Option<&Value>) -> Option<Bound> {
    let v = v?;
    let f = v.as_f64()?;
    Some(Bound {
        v: f,
        text: match v {
            Value::Number(n) => n.to_string(),
            _ => f.to_string(),
        },
    })
}

impl Schema {
    /// Validate that `v` only uses the supported subset and build the typed schema. The error names the offending path.
    pub fn compile(v: &Value) -> Result<Schema, SchemaError> {
        Schema::compile_at(v, "$")
    }

    fn compile_at(v: &Value, path: &str) -> Result<Schema, SchemaError> {
        let obj = match v.as_object() {
            Some(o) => o,
            None => return err(format!("{path}: a schema must be an object")),
        };
        let mut extra: Vec<&str> = obj
            .keys()
            .map(|k| k.as_str())
            .filter(|k| !SUPPORTED.contains(k))
            .collect();
        extra.sort_unstable();
        if !extra.is_empty() {
            let mut ok: Vec<&str> = SUPPORTED
                .iter()
                .copied()
                .filter(|k| !matches!(*k, "description" | "default" | "title"))
                .collect();
            ok.sort_unstable();
            return err(format!(
                "{path}: unsupported keyword(s) {extra:?}; supported: {ok:?}"
            ));
        }
        if let Some(any) = obj.get("anyOf") {
            let alts = match any.as_array() {
                Some(a) if !a.is_empty() => a,
                _ => return err(format!("{path}.anyOf: needs a non-empty list")),
            };
            let mut out = Vec::new();
            for (i, a) in alts.iter().enumerate() {
                out.push(Schema::compile_at(a, &format!("{path}.anyOf[{i}]"))?);
            }
            return Ok(Schema::Any(out));
        }
        if let Some(en) = obj.get("enum") {
            let vals = match en.as_array() {
                Some(a) if !a.is_empty() => a,
                _ => return err(format!("{path}.enum: needs a non-empty list")),
            };
            let mut out = Vec::new();
            for x in vals {
                match x.as_str() {
                    Some(s) => out.push(s.to_string()), // a quoted string is self-delimiting; a bare 2 next to an integer type is ambiguous (2 or 21?)
                    None => return err(format!("{path}.enum: only string values are supported")),
                }
            }
            return Ok(Schema::Enum(out));
        }
        let t = obj
            .get("type")
            .and_then(|x| x.as_str())
            .filter(|t| TYPES.contains(t));
        let Some(t) = t else {
            return err(format!(
                "{path}: 'type' must be one of {TYPES:?} (got {})",
                obj.get("type")
                    .map(|x| x.to_string())
                    .unwrap_or_else(|| "nothing".into())
            ));
        };
        let min_len = obj.get("minLength").and_then(as_count).unwrap_or(0);
        if obj
            .get("grounded")
            .and_then(|g| g.as_bool())
            .unwrap_or(false)
            && (t != "string" || min_len > 1)
        {
            return err(format!("{path}: 'grounded' applies to strings with minLength <= 1 (a longer minimum can leave nothing to copy)"));
        }
        if t == "integer" {
            let lo = obj
                .get("minimum")
                .and_then(|x| x.as_f64())
                .unwrap_or(-1e15)
                .ceil();
            let hi = obj
                .get("maximum")
                .and_then(|x| x.as_f64())
                .unwrap_or(1e15)
                .floor();
            if lo > hi {
                return err(format!(
                    "{path}: minimum is greater than maximum: no integer can satisfy it"
                ));
            }
        }
        for (lo, hi) in [("minLength", "maxLength"), ("minItems", "maxItems")] {
            let a = obj.get(lo).and_then(|x| x.as_f64()).unwrap_or(0.0);
            let b = obj
                .get(hi)
                .and_then(|x| x.as_f64())
                .unwrap_or(f64::INFINITY);
            if a > b {
                return err(format!(
                    "{path}: {lo} is greater than {hi}: no value can satisfy it"
                ));
            }
        }
        Ok(match t {
            "string" => Schema::Str {
                min_len,
                max_len: obj.get("maxLength").and_then(as_count),
                grounded: obj
                    .get("grounded")
                    .and_then(|g| g.as_bool())
                    .unwrap_or(false),
            },
            "integer" => Schema::Int {
                min: bound(obj.get("minimum")),
                max: bound(obj.get("maximum")),
            },
            "number" => Schema::Num {
                min: bound(obj.get("minimum")),
                max: bound(obj.get("maximum")),
            },
            "boolean" => Schema::Bool,
            "null" => Schema::Null,
            "object" => {
                let mut props = Vec::new();
                match obj.get("properties") {
                    None => {}
                    Some(p) => {
                        let Some(pm) = p.as_object() else {
                            return err(format!("{path}.properties: must be an object"));
                        };
                        for (k, sv) in pm {
                            props
                                .push((k.clone(), Schema::compile_at(sv, &format!("{path}.{k}"))?));
                        }
                    }
                }
                let required: Vec<String> = obj
                    .get("required")
                    .and_then(|r| r.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let unknown: Vec<&String> = required
                    .iter()
                    .filter(|r| !props.iter().any(|(k, _)| k == *r))
                    .collect();
                if !unknown.is_empty() {
                    return err(format!(
                        "{path}.required names unknown properties {unknown:?}"
                    ));
                }
                Schema::Obj { props, required }
            }
            _ => {
                let items = match obj.get("items") {
                    Some(i) => Schema::compile_at(i, &format!("{path}[]"))?,
                    None => Schema::Str {
                        min_len: 0,
                        max_len: None,
                        grounded: false,
                    },
                };
                Schema::Arr {
                    items: Box::new(items),
                    min: obj.get("minItems").and_then(as_count).unwrap_or(0),
                    max: obj.get("maxItems").and_then(as_count),
                }
            }
        })
    }
}

// ------------------------------------------------------------------------------------------------------------ grounding

/// `text` as it appears INSIDE a JSON string (escaped exactly as the grammar expects a model to write it), plus the byte offsets where a
/// CHARACTER starts. A copied span must start and end on those offsets: the bytes `nli` occur in the escaped form of "line" + newline +
/// "line" (`\n` then `li`), but starting in the middle of an escape is not copying a span of the text.
#[derive(Clone, Debug, Default)]
pub struct Ground {
    pub raw: Vec<u8>,
    starts: HashSet<usize>,
    ends: HashSet<usize>,
}

impl Ground {
    pub fn from_escaped(raw: Vec<u8>) -> Ground {
        let mut starts = HashSet::new();
        let mut i = 0;
        while i < raw.len() {
            starts.insert(i);
            let c = raw[i];
            if c == 0x5C {
                i += if i + 1 < raw.len() && raw[i + 1] == 0x75 {
                    6
                } else {
                    2
                };
            } else if c < 0x80 {
                i += 1;
            } else {
                i += if c < 0xE0 {
                    2
                } else if c < 0xF0 {
                    3
                } else {
                    4
                };
            }
        }
        let mut ends = starts.clone();
        ends.insert(raw.len());
        Ground { raw, starts, ends }
    }

    pub fn from_text(text: &str) -> Ground {
        let quoted = serde_json::to_string(text).unwrap_or_default();
        let inner = if quoted.len() >= 2 {
            &quoted[1..quoted.len() - 1]
        } else {
            ""
        };
        Ground::from_escaped(inner.as_bytes().to_vec())
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Does `body` occur in the ground starting on a character boundary (and, once the string is closed, ending on one)?
    fn is_span(&self, body: &[u8], closed: bool) -> bool {
        if body.is_empty() {
            return true;
        }
        if body.len() > self.raw.len() {
            return false;
        }
        for pos in 0..=self.raw.len() - body.len() {
            if &self.raw[pos..pos + body.len()] == body
                && self.starts.contains(&pos)
                && (!closed || self.ends.contains(&(pos + body.len())))
            {
                return true;
            }
        }
        false
    }
}

// ------------------------------------------------------------------------------------------------------------ prefix checking

/// INVALID / PARTIAL / COMPLETE for `data` against `schema`. `ground` is the text that strings marked `grounded` must be a substring of;
/// with no ground (None or empty) such strings are ordinary strings.
pub fn check(schema: &Schema, data: &[u8], ground: Option<&Ground>) -> Status {
    let g = ground.filter(|g| !g.is_empty());
    match val(schema, data, 0, g) {
        Err(Bad) => Status::Invalid,
        Ok((St::D, i)) => {
            if i == data.len() {
                Status::Complete
            } else {
                Status::Invalid
            }
        }
        Ok((St::E, _)) => Status::Complete,
        Ok((St::P, _)) => Status::Partial,
    }
}

fn enc(s: &str) -> Vec<u8> {
    serde_json::to_string(s).unwrap_or_default().into_bytes()
}

fn lit(cands: &[Vec<u8>], b: &[u8], i: usize) -> Res {
    let rem = &b[i.min(b.len())..];
    for c in cands {
        if rem.starts_with(c) {
            return Ok((St::D, i + c.len()));
        }
    }
    for c in cands {
        if c.starts_with(rem) {
            return Ok((St::P, b.len()));
        }
    }
    Err(Bad)
}

fn string(
    min_len: usize,
    max_len: Option<usize>,
    grounded: bool,
    b: &[u8],
    i0: usize,
    ground: Option<&Ground>,
) -> Res {
    let n = b.len();
    let mut i = i0;
    if i >= n {
        return Ok((St::P, n));
    }
    if b[i] != 0x22 {
        return Err(Bad);
    }
    i += 1;
    let g = if grounded { ground } else { None };
    let body0 = i;
    let mut count = 0usize;
    let mut need = 0u8;
    let (mut lo, mut hi) = (0x80u8, 0xBFu8); // the range the NEXT continuation byte must fall in (narrower right after some lead bytes)
    loop {
        if i >= n {
            if let Some(g) = g {
                if !g.is_span(&b[body0..i], false) {
                    return Err(Bad); // monotone: a span's every prefix is a span, so checking at the end is enough
                }
            }
            return Ok((St::P, n));
        }
        let c = b[i];
        if need > 0 {
            if c < lo || c > hi {
                return Err(Bad);
            }
            need -= 1;
            lo = 0x80;
            hi = 0xBF;
            i += 1;
            continue;
        }
        if c == 0x22 {
            if count < min_len {
                return Err(Bad);
            }
            if let Some(g) = g {
                if !g.is_span(&b[body0..i], true) {
                    return Err(Bad);
                }
            }
            return Ok((St::D, i + 1));
        }
        if c == 0x5C {
            // backslash escape: one character, counted from the moment it begins (else a string at its limit could START an escape
            // it can never finish: a dead end)
            count += 1;
            if max_len.is_some_and(|m| count > m) {
                return Err(Bad);
            }
            if i + 1 >= n {
                if let Some(g) = g {
                    if !g.is_span(&b[body0..i + 1], false) {
                        return Err(Bad);
                    }
                }
                return Ok((St::P, n));
            }
            let e = b[i + 1];
            if b"\"\\/bfnrt".contains(&e) {
                i += 2;
            } else if e == 0x75 {
                let hexd = &b[i + 2..(i + 6).min(n)];
                if hexd.iter().any(|h| !h.is_ascii_hexdigit()) {
                    return Err(Bad);
                }
                if hexd.len() < 4 {
                    if let Some(g) = g {
                        if !g.is_span(&b[body0..], false) {
                            return Err(Bad);
                        }
                    }
                    return Ok((St::P, n));
                }
                i += 6;
            } else {
                return Err(Bad);
            }
            continue;
        } else if c < 0x20 {
            return Err(Bad);
        } else if c < 0x80 {
            i += 1;
            count += 1;
        } else {
            // exact UTF-8 (RFC 3629): no overlong forms, no surrogates, nothing above U+10FFFF
            if (0xC2..=0xDF).contains(&c) {
                need = 1;
            } else if c == 0xE0 {
                need = 2;
                lo = 0xA0;
            } else if c == 0xED {
                need = 2;
                hi = 0x9F;
            } else if (0xE1..=0xEF).contains(&c) {
                need = 2;
            } else if c == 0xF0 {
                need = 3;
                lo = 0x90;
            } else if c == 0xF4 {
                need = 3;
                hi = 0x8F;
            } else if (0xF1..=0xF3).contains(&c) {
                need = 3;
            } else {
                return Err(Bad);
            }
            i += 1;
            count += 1;
        }
        if max_len.is_some_and(|m| count > m) {
            return Err(Bad);
        }
    }
}

fn digits(b: &[u8], mut j: usize) -> usize {
    while j < b.len() && b[j].is_ascii_digit() {
        j += 1;
    }
    j
}

fn p10(k: usize) -> i128 {
    10i128.pow(k as u32)
}

/// For the integer text typed so far: (can it still become an integer within [lo, hi]?, is it one already?).
fn int_reach(txt: &str, lo: Option<i128>, hi: Option<i128>) -> (bool, bool) {
    if txt.is_empty() {
        return (true, false); // nothing typed yet: some integer in [lo, hi] always exists (minimum <= maximum is checked up front)
    }
    let neg = txt.starts_with('-');
    let digs = if neg { &txt[1..] } else { txt };
    let room = MAX_NUMBER_CHARS.saturating_sub(txt.len());
    let lo = lo.unwrap_or(-p10(37));
    let hi = hi.unwrap_or(p10(37));
    let now = !digs.is_empty() && txt.parse::<i128>().is_ok_and(|v| lo <= v && v <= hi);
    if digs.is_empty() {
        // just "-": any negative integer (or -0) that fits in the character budget
        for k in 1..=room {
            let a = lo.max(-(p10(k) - 1));
            let z = hi.min(if k > 1 { -p10(k - 1) } else { 0 });
            if a <= z {
                return (true, false);
            }
        }
        return (false, false);
    }
    if digs == "0" {
        return (now, now); // "0" and "-0" cannot be extended
    }
    let d: i128 = digs.parse().unwrap_or(0);
    for k in 0..=room {
        let a = d * p10(k);
        let z = d * p10(k) + p10(k) - 1;
        let (a, z) = if neg { (-z, -a) } else { (a, z) };
        if lo.max(a) <= hi.min(z) {
            return (true, now);
        }
    }
    (false, now)
}

fn number(b: &[u8], i: usize, integer: bool, lo: Option<i128>, hi: Option<i128>) -> Res {
    let (mut st, j) = number0(b, i, integer)?;
    if j - i > MAX_NUMBER_CHARS || (st == St::P && j - i >= MAX_NUMBER_CHARS && j > i) {
        return Err(Bad); // too long, or unfinished with no room left for the digit it still needs
    }
    if integer && (lo.is_some() || hi.is_some()) {
        // bounds are enforced WHILE decoding: a prefix is allowed only if it can still land in range
        let txt = std::str::from_utf8(&b[i..j]).map_err(|_| Bad)?;
        let (can, now) = int_reach(txt, lo, hi);
        if st == St::D && !now {
            return Err(Bad);
        }
        if st != St::D && !can {
            return Err(Bad);
        }
        if st == St::E && !now {
            st = St::P; // in range only after more digits: not complete yet
        }
    }
    Ok((st, j))
}

fn number0(b: &[u8], i: usize, integer: bool) -> Res {
    let n = b.len();
    let mut j = i;
    if j >= n {
        return Ok((St::P, n));
    }
    if b[j] == 0x2D {
        j += 1;
        if j >= n {
            return Ok((St::P, n));
        }
    }
    if b[j] == 0x30 {
        j += 1;
    } else if (0x31..=0x39).contains(&b[j]) {
        j = digits(b, j);
    } else {
        return Err(Bad);
    }
    if j >= n {
        return Ok((St::E, n)); // finished, but more digits may follow: a container cannot tell yet
    }
    if integer {
        if matches!(b[j], b'.' | b'e' | b'E') {
            return Err(Bad);
        }
        return Ok((St::D, j));
    }
    if b[j] == 0x2E {
        j += 1;
        if j >= n {
            return Ok((St::P, n));
        }
        if !b[j].is_ascii_digit() {
            return Err(Bad);
        }
        j = digits(b, j);
        if j >= n {
            return Ok((St::E, n));
        }
    }
    if matches!(b[j], b'e' | b'E') {
        j += 1;
        if j >= n {
            return Ok((St::P, n));
        }
        if matches!(b[j], b'+' | b'-') {
            j += 1;
            if j >= n {
                return Ok((St::P, n));
            }
        }
        if !b[j].is_ascii_digit() {
            return Err(Bad);
        }
        let k = digits(b, j);
        if k - j > MAX_EXP_DIGITS {
            return Err(Bad);
        }
        j = k;
        if j >= n {
            return Ok((St::E, n));
        }
    }
    Ok((St::D, j))
}

fn object(
    props: &[(String, Schema)],
    required: &[String],
    b: &[u8],
    i0: usize,
    g: Option<&Ground>,
) -> Res {
    let n = b.len();
    let mut i = i0;
    if i >= n {
        return Ok((St::P, n));
    }
    if b[i] != 0x7B {
        return Err(Bad);
    }
    i += 1;
    let is_req: Vec<bool> = props.iter().map(|(k, _)| required.contains(k)).collect();
    let mut idx: isize = -1;
    let mut first = true;
    loop {
        let from = (idx + 1) as usize;
        let nxt_req = (from..props.len()).find(|&k| is_req[k]);
        if i >= n {
            return Ok((St::P, n));
        }
        let c = b[i];
        if c == 0x7D {
            if nxt_req.is_some() {
                return Err(Bad); // a required key is still missing
            }
            return Ok((St::D, i + 1));
        }
        if !first {
            if c != 0x2C {
                return Err(Bad);
            }
            i += 1;
        }
        let last: isize = match nxt_req {
            Some(k) => k as isize,
            None => props.len() as isize - 1,
        };
        // optional keys may be skipped up to and including the next required one
        if last < idx + 1 {
            return Err(Bad); // (checked BEFORE running out of data: a trailing comma with no key left is a dead end)
        }
        if i >= n {
            return Ok((St::P, n));
        }
        let rem = &b[i..];
        let mut hit: Option<(usize, usize)> = None;
        let mut partial = false;
        for (k, prop) in props
            .iter()
            .enumerate()
            .take(last as usize + 1)
            .skip((idx + 1) as usize)
        {
            let mut l = enc(&prop.0);
            l.push(b':');
            if rem.starts_with(&l) {
                hit = Some((k, l.len()));
                break;
            }
            if l.starts_with(rem) {
                partial = true;
            }
        }
        let Some((k, len)) = hit else {
            return if partial { Ok((St::P, n)) } else { Err(Bad) };
        };
        i += len;
        idx = k as isize;
        first = false;
        let (st, ni) = val(&props[k].1, b, i, g)?;
        i = ni;
        if st != St::D {
            return Ok((St::P, n));
        }
    }
}

fn array(
    items: &Schema,
    min: usize,
    max: Option<usize>,
    b: &[u8],
    i0: usize,
    g: Option<&Ground>,
) -> Res {
    let n = b.len();
    let mut i = i0;
    if i >= n {
        return Ok((St::P, n));
    }
    if b[i] != 0x5B {
        return Err(Bad);
    }
    i += 1;
    let mut count = 0usize;
    loop {
        if i >= n {
            return Ok((St::P, n));
        }
        let c = b[i];
        if c == 0x5D {
            if count < min {
                return Err(Bad);
            }
            return Ok((St::D, i + 1));
        }
        if count > 0 {
            if c != 0x2C {
                return Err(Bad);
            }
            i += 1;
        }
        if max.is_some_and(|m| count >= m) {
            return Err(Bad); // (before running out of data, for the same reason)
        }
        if i >= n {
            return Ok((St::P, n));
        }
        let (st, ni) = val(items, b, i, g)?;
        i = ni;
        count += 1;
        if st != St::D {
            return Ok((St::P, n));
        }
    }
}

fn val(s: &Schema, b: &[u8], i: usize, g: Option<&Ground>) -> Res {
    match s {
        Schema::Any(alts) => {
            let results: Vec<(St, usize)> =
                alts.iter().filter_map(|a| val(a, b, i, g).ok()).collect();
            if results.is_empty() {
                return Err(Bad);
            }
            for &(st, j) in &results {
                if st == St::D {
                    return Ok((St::D, j));
                }
            }
            if results.iter().any(|&(st, _)| st == St::E) {
                return Ok((St::E, b.len()));
            }
            Ok((St::P, b.len()))
        }
        Schema::Enum(vals) => lit(&vals.iter().map(|v| enc(v)).collect::<Vec<_>>(), b, i),
        Schema::Str {
            min_len,
            max_len,
            grounded,
        } => string(*min_len, *max_len, *grounded, b, i, g),
        Schema::Int { min, max } => number(
            b,
            i,
            true,
            min.as_ref().map(|x| x.v.ceil() as i128),
            max.as_ref().map(|x| x.v.floor() as i128),
        ),
        Schema::Num { .. } => number(b, i, false, None, None),
        Schema::Bool => lit(&[b"true".to_vec(), b"false".to_vec()], b, i),
        Schema::Null => lit(&[b"null".to_vec()], b, i),
        Schema::Obj { props, required } => object(props, required, b, i, g),
        Schema::Arr { items, min, max } => array(items, *min, *max, b, i, g),
    }
}

// ------------------------------------------------------------------------------------------------------------ whole-value validation

fn py_str_list(items: &[String]) -> String {
    let parts: Vec<String> = items
        .iter()
        .map(|s| format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")))
        .collect();
    format!("[{}]", parts.join(", "))
}

fn is_int(v: &Value) -> bool {
    // serde_json stores "-0" and integers wider than u64/i64 (the decoder allows up to MAX_NUMBER_CHARS digits) as floats, so an
    // integer-valued finite float is still an integer, as in JSON Schema and in Python's json (which reads both as int).
    matches!(v, Value::Number(n) if n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.is_finite() && f.fract() == 0.0))
}

/// Errors (empty = valid) of a parsed JSON value against `schema`. Used for arguments that did not come from constrained decoding.
pub fn validate(schema: &Schema, value: &Value, path: &str) -> Vec<String> {
    match schema {
        Schema::Any(alts) => {
            let trials: Vec<Vec<String>> = alts.iter().map(|a| validate(a, value, path)).collect();
            if trials.iter().any(|t| t.is_empty()) {
                return Vec::new();
            }
            let joined: String = trials
                .iter()
                .filter_map(|t| t.first().cloned())
                .collect::<Vec<_>>()
                .join("; ");
            let cut: String = joined.chars().take(200).collect();
            vec![format!(
                "{path}: matches none of the allowed shapes ({cut})"
            )]
        }
        Schema::Enum(vals) => match value.as_str() {
            Some(s) if vals.iter().any(|v| v == s) => Vec::new(),
            _ => vec![format!("{path}: must be one of {}", py_str_list(vals))],
        },
        Schema::Str {
            min_len, max_len, ..
        } => {
            let Some(s) = value.as_str() else {
                return vec![format!("{path}: expected a string")];
            };
            let mut out = Vec::new();
            let n = s.chars().count();
            if *min_len > 0 && n < *min_len {
                out.push(format!("{path}: shorter than {min_len}"));
            }
            if let Some(m) = max_len {
                if n > *m {
                    out.push(format!("{path}: longer than {m}"));
                }
            }
            out
        }
        Schema::Int { min, max } | Schema::Num { min, max } => {
            let integer = matches!(schema, Schema::Int { .. });
            let ok = if integer {
                is_int(value)
            } else {
                matches!(value, Value::Number(n) if n.as_f64().is_some_and(|f| f.is_finite()))
            };
            if !ok {
                return vec![format!(
                    "{path}: expected {}",
                    if integer { "an integer" } else { "a number" }
                )];
            }
            let x = value.as_f64().unwrap_or(0.0);
            let mut out = Vec::new();
            if let Some(m) = min {
                if x < m.v {
                    out.push(format!("{path}: below {}", m.text));
                }
            }
            if let Some(m) = max {
                if x > m.v {
                    out.push(format!("{path}: above {}", m.text));
                }
            }
            out
        }
        Schema::Bool => {
            if value.is_boolean() {
                Vec::new()
            } else {
                vec![format!("{path}: expected true or false")]
            }
        }
        Schema::Null => {
            if value.is_null() {
                Vec::new()
            } else {
                vec![format!("{path}: expected null")]
            }
        }
        Schema::Obj { props, required } => {
            let Some(o) = value.as_object() else {
                return vec![format!("{path}: expected an object")];
            };
            let mut out = Vec::new();
            for k in required {
                if !o.contains_key(k) {
                    out.push(format!("{path}: missing required '{k}'"));
                }
            }
            for (k, v) in o {
                match props.iter().find(|(name, _)| name == k) {
                    None => {
                        let allowed: Vec<&str> = props.iter().map(|(n, _)| n.as_str()).collect();
                        out.push(format!(
                            "{path}: unknown key '{k}' (allowed: {})",
                            if allowed.is_empty() {
                                "none".to_string()
                            } else {
                                allowed.join(", ")
                            }
                        ));
                    }
                    Some((_, s)) => out.extend(validate(s, v, &format!("{path}.{k}"))),
                }
            }
            out
        }
        Schema::Arr { items, min, max } => {
            let Some(a) = value.as_array() else {
                return vec![format!("{path}: expected a list")];
            };
            let mut out = Vec::new();
            if *min > 0 && a.len() < *min {
                out.push(format!("{path}: fewer than {min} items"));
            }
            if let Some(m) = max {
                if a.len() > *m {
                    out.push(format!("{path}: more than {m} items"));
                }
            }
            for (j, v) in a.iter().enumerate() {
                out.extend(validate(items, v, &format!("{path}[{j}]")));
            }
            out
        }
    }
}

// ------------------------------------------------------------------------------------------------------------ canonical rendering

/// Render `value` in the canonical form [`check`] accepts: compact, object keys in schema order. Errors for a value the schema rejects.
pub fn dumps(schema: &Schema, value: &Value) -> Result<String, String> {
    let errs = validate(schema, value, "$");
    if !errs.is_empty() {
        return Err(errs.join("; "));
    }
    Ok(dump(schema, value))
}

fn dump(schema: &Schema, value: &Value) -> String {
    match schema {
        Schema::Any(alts) => {
            for a in alts {
                if validate(a, value, "$").is_empty() {
                    return dump(a, value);
                }
            }
            serde_json::to_string(value).unwrap_or_default()
        }
        Schema::Obj { props, .. } => {
            let Some(o) = value.as_object() else {
                return serde_json::to_string(value).unwrap_or_default();
            };
            let parts: Vec<String> = props
                .iter()
                .filter_map(|(k, s)| {
                    o.get(k).map(|v| {
                        format!(
                            "{}:{}",
                            serde_json::to_string(k).unwrap_or_default(),
                            dump(s, v)
                        )
                    })
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        Schema::Arr { items, .. } => {
            let Some(a) = value.as_array() else {
                return serde_json::to_string(value).unwrap_or_default();
            };
            format!(
                "[{}]",
                a.iter()
                    .map(|v| dump(items, v))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
        _ => serde_json::to_string(value).unwrap_or_default(),
    }
}

/// A random valid value (for tests and for synthesising demonstrations).
pub fn example(schema: &Schema, rng: &mut dreams_core::rng::Rng, depth: usize) -> Value {
    match schema {
        Schema::Any(alts) => example(&alts[rng.below(alts.len())], rng, depth + 1),
        Schema::Enum(vals) => Value::String(vals[rng.below(vals.len())].clone()),
        Schema::Str {
            min_len, max_len, ..
        } => {
            let lo = *min_len;
            let hi = max_len.unwrap_or(12).min(12).max(lo);
            let pool: Vec<char> = "abcdefghij klmnop 0123 \"\\é/\n".chars().collect();
            let len = lo + rng.below(hi - lo + 1);
            Value::String((0..len).map(|_| pool[rng.below(pool.len())]).collect())
        }
        Schema::Int { min, max } => {
            let lo = min.as_ref().map(|b| b.v.ceil() as i64).unwrap_or(-50);
            let hi = max.as_ref().map(|b| b.v.floor() as i64).unwrap_or(50);
            Value::from(lo + rng.below((hi - lo + 1) as usize) as i64)
        }
        Schema::Num { min, max } => {
            let lo = min.as_ref().map(|b| b.v).unwrap_or(-50.0);
            let hi = max.as_ref().map(|b| b.v).unwrap_or(50.0);
            let x = ((lo + rng.f64() * (hi - lo)) * 1000.0).round() / 1000.0;
            serde_json::Number::from_f64(x)
                .map(Value::Number)
                .unwrap_or(Value::from(0))
        }
        Schema::Bool => Value::Bool(rng.f64() < 0.5),
        Schema::Null => Value::Null,
        Schema::Obj { props, required } => {
            let mut m = serde_json::Map::new();
            for (k, s) in props {
                if required.contains(k) || (depth < 3 && rng.f64() < 0.5) {
                    m.insert(k.clone(), example(s, rng, depth + 1));
                }
            }
            Value::Object(m)
        }
        Schema::Arr { items, min, max } => {
            let lo = *min;
            let hi = max.unwrap_or(3).min(3).max(lo);
            Value::Array(
                (0..lo + rng.below(hi - lo + 1))
                    .map(|_| example(items, rng, depth + 1))
                    .collect(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dreams_core::rng::Rng;
    use serde_json::json;

    fn compile(v: Value) -> Schema {
        Schema::compile(&v).unwrap()
    }

    #[test]
    fn rejects_unsupported_schemas_up_front() {
        assert!(Schema::compile(&json!({"type": "string", "pattern": "x"})).is_err());
        assert!(Schema::compile(&json!({"type": "integer", "minimum": 5, "maximum": 2})).is_err());
        assert!(Schema::compile(&json!({"enum": [1, 2]})).is_err());
        assert!(
            Schema::compile(&json!({"type": "object", "properties": {}, "required": ["x"]}))
                .is_err()
        );
        assert!(
            Schema::compile(&json!({"type": "string", "grounded": true, "minLength": 3})).is_err()
        );
        assert!(Schema::compile(&json!({"type": "wat"})).is_err());
    }

    #[test]
    fn statuses_for_simple_values() {
        let s = compile(json!({"type": "integer", "minimum": 3, "maximum": 250}));
        assert_eq!(check(&s, b"", None), Status::Partial);
        assert_eq!(check(&s, b"25", None), Status::Complete);
        assert_eq!(check(&s, b"250", None), Status::Complete);
        assert_eq!(check(&s, b"251", None), Status::Invalid);
        assert_eq!(check(&s, b"2", None), Status::Partial);
        assert_eq!(check(&s, b"1.5", None), Status::Invalid);
        let o = compile(
            json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}, "required": ["a"]}),
        );
        assert_eq!(check(&o, br#"{"a":1}"#, None), Status::Complete);
        assert_eq!(check(&o, br#"{"a":1,"b":"x"}"#, None), Status::Complete);
        assert_eq!(check(&o, br#"{"b":"x"}"#, None), Status::Invalid);
        assert_eq!(check(&o, br#"{"a":1,"#, None), Status::Partial);
        assert_eq!(check(&o, br#"{"a":1,}"#, None), Status::Invalid);
        assert_eq!(check(&o, br#"{"a":1} "#, None), Status::Invalid);
    }

    #[test]
    fn grounded_strings_must_be_copied_from_the_request() {
        let s = compile(json!({"type": "string", "grounded": true}));
        let g = Ground::from_text("read notes/todo.txt please");
        assert_eq!(
            check(&s, br#""notes/todo.txt""#, Some(&g)),
            Status::Complete
        );
        assert_eq!(check(&s, br#""notes/to"#, Some(&g)), Status::Partial);
        assert_eq!(check(&s, br#""notes/xx"#, Some(&g)), Status::Invalid);
        assert_eq!(check(&s, br#""anything""#, None), Status::Complete);
    }

    #[test]
    fn utf8_is_checked_exactly() {
        let s = compile(json!({"type": "string"}));
        assert_eq!(check(&s, "\"é\"".as_bytes(), None), Status::Complete);
        assert_eq!(check(&s, &[b'"', 0xC3], None), Status::Partial);
        assert_eq!(check(&s, &[b'"', 0xC0, 0x80], None), Status::Invalid); // overlong
        assert_eq!(check(&s, &[b'"', 0xED, 0xA0], None), Status::Invalid); // surrogate
        assert_eq!(check(&s, &[b'"', 0xF4, 0x90], None), Status::Invalid); // above U+10FFFF
    }

    /// For random schemas' random valid values: the canonical rendering is COMPLETE, and no strict prefix of it is INVALID.
    #[test]
    fn every_valid_value_is_accepted_and_its_prefixes_are_never_dead() {
        let schemas = [
            json!({"type": "object", "properties": {"expression": {"type": "string", "minLength": 1}}, "required": ["expression"]}),
            json!({"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer", "minimum": 1}, "lines": {"type": "integer", "minimum": 1, "maximum": 400}}, "required": ["path"]}),
            json!({"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 9}, "minItems": 1, "maxItems": 3}),
            json!({"anyOf": [{"type": "null"}, {"type": "boolean"}, {"enum": ["alpha", "beta"]}, {"type": "number"}]}),
            json!({"type": "object", "properties": {"steps": {"type": "array", "items": {"type": "string", "maxLength": 8}, "minItems": 1, "maxItems": 3}, "flag": {"type": "boolean"}}, "required": ["steps"]}),
        ];
        let mut rng = Rng::new(9);
        for sj in &schemas {
            let s = compile(sj.clone());
            for _ in 0..60 {
                let v = example(&s, &mut rng, 0);
                let text = dumps(&s, &v)
                    .unwrap_or_else(|e| panic!("example rejected by its own schema: {e} ({v})"));
                let bytes = text.as_bytes();
                assert_eq!(check(&s, bytes, None), Status::Complete, "{text}");
                for k in 0..bytes.len() {
                    assert_ne!(
                        check(&s, &bytes[..k], None),
                        Status::Invalid,
                        "prefix {k} of {text}"
                    );
                }
            }
        }
    }

    #[test]
    fn validate_reports_problems() {
        let s = compile(
            json!({"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer", "minimum": 1, "maximum": 400}}, "required": ["path"]}),
        );
        assert!(validate(&s, &json!({"path": "a", "lines": 5}), "$").is_empty());
        assert_eq!(
            validate(&s, &json!({}), "$"),
            vec!["$: missing required 'path'".to_string()]
        );
        assert_eq!(
            validate(&s, &json!({"path": "a", "lines": 5000}), "$"),
            vec!["$.lines: above 400".to_string()]
        );
        assert_eq!(
            validate(&s, &json!({"path": "a", "x": 1}), "$"),
            vec!["$: unknown key 'x' (allowed: path, lines)".to_string()]
        );
    }

    #[test]
    fn validate_accepts_integers_that_serde_reads_as_floats() {
        // "-0" and integers wider than u64 come back from serde_json as floats; the decoder can produce both for an unbounded integer
        let s = compile(json!({"type": "integer"}));
        for text in ["-0", "99999999999999999999", "-99999999999999999999", "3"] {
            let v: Value = serde_json::from_str(text).unwrap();
            assert!(validate(&s, &v, "$").is_empty(), "{text}");
        }
        assert_eq!(
            validate(&s, &json!(1.5), "$"),
            vec!["$: expected an integer".to_string()]
        );
        assert_eq!(
            validate(&s, &json!("3"), "$"),
            vec!["$: expected an integer".to_string()]
        );
    }
}
