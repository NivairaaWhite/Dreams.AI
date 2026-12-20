//! Grammar-constrained decoding for agent turns.
//!
//! [`TurnGrammar`] is the language of one turn (see [`crate::protocol`]): a canonical tool call for one of the registered tools with arguments that
//! fit its schema, or `FINAL:` followed by free text. [`ByteConstraint`] adapts it to the decoder in `dreams_core::generate`: for every token the model
//! proposes, `viable(id)` says whether appending that token's bytes keeps the output inside the grammar, and the END token is only allowed once the
//! output is complete.
//!
//! Effect: whatever the weights are (untrained, badly trained, well trained), the output is a parseable tool call with a real tool name and arguments
//! of the right types, or a FINAL answer. That is a property of the DECODER, not of the model, and it is tested without any trained model. It does not
//! make the model's choices sensible.

use crate::protocol::{call_schema, FINAL};
use crate::schema::{check, Ground, Schema, Status};
use crate::tools::ToolRegistry;
use crate::util::py_strip;
use dreams_core::generate::Constraint;
use dreams_core::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::sync::Arc;

pub struct TurnGrammar {
    call: Option<Schema>,
    allow_final: bool,
    /// text that `grounded` arguments must be copied from
    ground: Option<Ground>,
}

impl TurnGrammar {
    pub fn new(
        reg: &ToolRegistry,
        allow_final: bool,
        allow_calls: bool,
        ground: Option<Ground>,
    ) -> Result<TurnGrammar, String> {
        let alts: Vec<Schema> = if allow_calls {
            reg.iter()
                .map(|t| call_schema(&t.name, &t.schema))
                .collect()
        } else {
            Vec::new()
        };
        let call = if alts.is_empty() {
            None
        } else {
            Some(Schema::Any(alts))
        };
        if call.is_none() && !allow_final {
            return Err(
                "a grammar that allows neither a tool call nor FINAL has no sentences".to_string(),
            );
        }
        Ok(TurnGrammar {
            call,
            allow_final,
            ground,
        })
    }

    pub fn status(&self, data: &[u8]) -> Status {
        if data.is_empty() {
            return Status::Partial;
        }
        if data[0] == b'{' {
            return match &self.call {
                Some(s) => check(s, data, self.ground.as_ref()),
                None => Status::Invalid,
            };
        }
        if !self.allow_final {
            return Status::Invalid;
        }
        let f = FINAL.as_bytes();
        if data.len() <= f.len() {
            return if f.starts_with(data) {
                Status::Partial
            } else {
                Status::Invalid
            };
        }
        if !data.starts_with(f) {
            return Status::Invalid;
        }
        let has_text = data[f.len()..]
            .iter()
            .any(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c));
        if has_text {
            Status::Complete
        } else {
            Status::Partial
        }
    }
}

/// Implements the `viable(id)` / `accept(id)` interface the generator expects, over a byte-level tokenizer with per-state token caching.
pub struct ByteConstraint {
    tok: Arc<Tokenizer>,
    grammar: TurnGrammar,
    end_id: u32,
    buf: Vec<u8>,
    bytes: HashMap<u32, Vec<u8>>,
    viable_cache: HashMap<u32, bool>,
}

impl ByteConstraint {
    pub fn new(tok: Arc<Tokenizer>, grammar: TurnGrammar, end_id: u32) -> ByteConstraint {
        ByteConstraint {
            tok,
            grammar,
            end_id,
            buf: Vec::new(),
            bytes: HashMap::new(),
            viable_cache: HashMap::new(),
        }
    }

    fn token_bytes(&mut self, id: u32) -> Vec<u8> {
        if let Some(b) = self.bytes.get(&id) {
            return b.clone();
        }
        let b = self.tok.token_bytes(id).to_vec();
        self.bytes.insert(id, b.clone());
        b
    }

    pub fn text(&self) -> String {
        py_strip(&String::from_utf8_lossy(&self.buf)).to_string()
    }
}

impl Constraint for ByteConstraint {
    fn viable(&mut self, id: u32) -> bool {
        if let Some(&cached) = self.viable_cache.get(&id) {
            return cached;
        }
        let ok = if id == self.end_id {
            self.grammar.status(&self.buf) == Status::Complete
        } else {
            let b = self.token_bytes(id);
            if b.is_empty() {
                false
            } else {
                let mut cand = Vec::with_capacity(self.buf.len() + b.len());
                cand.extend_from_slice(&self.buf);
                cand.extend_from_slice(&b);
                self.grammar.status(&cand) != Status::Invalid
            }
        };
        self.viable_cache.insert(id, ok);
        ok
    }

    fn accept(&mut self, id: u32) {
        if id != self.end_id {
            let b = self.token_bytes(id);
            self.buf.extend_from_slice(&b);
        }
        self.viable_cache.clear();
    }
}

/// Constrains generation to exactly ONE JSON value that fits an arbitrary schema (what `POST /api/extract` uses). Same canonical language as
/// the agent's tool arguments: compact JSON, keys in schema order. Strings marked `grounded` can only be copied out of `ground`. The END token
/// is viable only once the value is complete, so a reply that ends normally always parses and validates.
pub struct SchemaConstraint {
    tok: Arc<Tokenizer>,
    schema: Schema,
    ground: Option<Ground>,
    end_id: u32,
    buf: Vec<u8>,
    bytes: HashMap<u32, Vec<u8>>,
    viable_cache: HashMap<u32, bool>,
}

impl SchemaConstraint {
    pub fn new(
        tok: Arc<Tokenizer>,
        schema: Schema,
        ground: Option<Ground>,
        end_id: u32,
    ) -> SchemaConstraint {
        SchemaConstraint {
            tok,
            schema,
            ground,
            end_id,
            buf: Vec::new(),
            bytes: HashMap::new(),
            viable_cache: HashMap::new(),
        }
    }

    fn token_bytes(&mut self, id: u32) -> Vec<u8> {
        if let Some(b) = self.bytes.get(&id) {
            return b.clone();
        }
        let b = self.tok.token_bytes(id).to_vec();
        self.bytes.insert(id, b.clone());
        b
    }

    /// Is what has been generated so far a finished value? False when generation stopped early (for example at the token limit).
    pub fn complete(&self) -> bool {
        check(&self.schema, &self.buf, self.ground.as_ref()) == Status::Complete
    }

    pub fn text(&self) -> String {
        py_strip(&String::from_utf8_lossy(&self.buf)).to_string()
    }
}

impl Constraint for SchemaConstraint {
    fn viable(&mut self, id: u32) -> bool {
        if let Some(&cached) = self.viable_cache.get(&id) {
            return cached;
        }
        let ok = if id == self.end_id {
            self.complete()
        } else {
            let b = self.token_bytes(id);
            if b.is_empty() {
                false
            } else {
                let mut cand = Vec::with_capacity(self.buf.len() + b.len());
                cand.extend_from_slice(&self.buf);
                cand.extend_from_slice(&b);
                check(&self.schema, &cand, self.ground.as_ref()) != Status::Invalid
            }
        };
        self.viable_cache.insert(id, ok);
        ok
    }

    fn accept(&mut self, id: u32) {
        if id != self.end_id {
            let b = self.token_bytes(id);
            self.buf.extend_from_slice(&b);
        }
        self.viable_cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A byte-level tokenizer with one special token (id 0 = END): the id of byte `b` is `b + 1`.
    fn tok() -> Arc<Tokenizer> {
        Arc::new(Tokenizer::new(Vec::new(), vec!["<end>".to_string()], 64).unwrap())
    }

    fn feed(c: &mut SchemaConstraint, text: &str) {
        for b in text.bytes() {
            let id = b as u32 + 1;
            assert!(
                c.viable(id),
                "byte {:?} should be allowed after {:?}",
                b as char,
                c.text()
            );
            c.accept(id);
        }
    }

    #[test]
    fn schema_constraint_allows_exactly_the_schemas_language_and_ends_only_when_complete() {
        let schema = Schema::compile(
            &json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}),
        )
        .unwrap();
        let mut c = SchemaConstraint::new(tok(), schema, None, 0);
        assert!(
            !c.viable(0),
            "nothing has been written, so END is not allowed"
        );
        assert!(
            !c.viable(b'x' as u32 + 1),
            "a value must start with the schema's opening brace"
        );
        assert!(
            !c.viable(b' ' as u32 + 1),
            "the canonical form has no whitespace"
        );
        feed(&mut c, "{\"a\":4");
        assert!(
            !c.complete() && !c.viable(0),
            "the object is not closed yet"
        );
        feed(&mut c, "2}");
        assert!(c.complete() && c.viable(0), "closed: END is allowed");
        assert!(
            !c.viable(b'}' as u32 + 1),
            "nothing may follow a complete object"
        );
        assert_eq!(c.text(), "{\"a\":42}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&c.text()).unwrap(),
            json!({"a": 42})
        );
    }

    #[test]
    fn schema_constraint_grounded_strings_can_only_be_copied_from_the_text() {
        let schema = Schema::compile(&json!({"type": "object", "properties": {"who": {"type": "string", "grounded": true}}, "required": ["who"]})).unwrap();
        let mut c = SchemaConstraint::new(
            tok(),
            schema,
            Some(Ground::from_text("Booking for Amara Okafor")),
            0,
        );
        feed(&mut c, "{\"who\":\"Amara");
        assert!(
            !c.viable(b'Z' as u32 + 1),
            "'AmaraZ' does not occur in the text"
        );
        feed(&mut c, " Okafor\"}");
        assert!(c.complete());
    }
}
