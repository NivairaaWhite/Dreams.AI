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
    pub fn new(reg: &ToolRegistry, allow_final: bool, allow_calls: bool, ground: Option<Ground>) -> Result<TurnGrammar, String> {
        let alts: Vec<Schema> = if allow_calls { reg.iter().map(|t| call_schema(&t.name, &t.schema)).collect() } else { Vec::new() };
        let call = if alts.is_empty() { None } else { Some(Schema::Any(alts)) };
        if call.is_none() && !allow_final {
            return Err("a grammar that allows neither a tool call nor FINAL has no sentences".to_string());
        }
        Ok(TurnGrammar { call, allow_final, ground })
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
            return if f.starts_with(data) { Status::Partial } else { Status::Invalid };
        }
        if !data.starts_with(f) {
            return Status::Invalid;
        }
        let has_text = data[f.len()..].iter().any(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c));
        if has_text {
            Status::Complete
        } else {
            Status::Partial
        }
    }
}

/// Implements the `viable(id)` / `accept(id)` interface the generator expects, over a byte-level tokenizer.
pub struct ByteConstraint {
    tok: Arc<Tokenizer>,
    grammar: TurnGrammar,
    end_id: u32,
    buf: Vec<u8>,
    bytes: HashMap<u32, Vec<u8>>,
}

impl ByteConstraint {
    pub fn new(tok: Arc<Tokenizer>, grammar: TurnGrammar, end_id: u32) -> ByteConstraint {
        ByteConstraint { tok, grammar, end_id, buf: Vec::new(), bytes: HashMap::new() }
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
        if id == self.end_id {
            return self.grammar.status(&self.buf) == Status::Complete;
        }
        let b = self.token_bytes(id);
        if b.is_empty() {
            return false; // special tokens have no bytes and are never viable
        }
        let mut cand = self.buf.clone();
        cand.extend_from_slice(&b);
        self.grammar.status(&cand) != Status::Invalid
    }

    fn accept(&mut self, id: u32) {
        if id != self.end_id {
            let b = self.token_bytes(id);
            self.buf.extend_from_slice(&b);
        }
    }
}
