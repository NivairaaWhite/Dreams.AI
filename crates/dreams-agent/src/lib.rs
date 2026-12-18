//! dreams-agent: tools, permissions and a bounded agent loop around a small local language model.
//!
//! * [`schema`]      JSON-Schema subset compiled once into a typed enum; prefix checker for constrained decoding; validation; canonical rendering
//! * [`protocol`]    what one agent turn looks like on the wire, and the lenient parser for it
//! * [`constraint`]  the turn grammar and its adapter to `dreams_core::generate::Constraint`
//! * [`tools`]       `Tool`, `Perm`, `Policy` (deny by default), `safe_path`
//! * [`builtin`]     the default tools and their `ToolContext`
//! * [`calc`]        the arithmetic-only calculator
//! * [`memory`]     BM25 retrieval over notes and indexed documents
//! * [`brain`]       local-model, router and scripted brains
//! * [`agent`]       the loop, with hard budgets
//!
//! Nothing in this crate talks to the network or to a hosted model; the `fetch_url` tool only works if the host program supplies a fetcher.

pub mod agent;
pub mod brain;
pub mod builtin;
pub mod calc;
pub mod constraint;
pub mod memory;
pub mod protocol;
pub mod schema;
pub mod tools;
pub mod util;

pub use agent::{Agent, AgentConfig, RunResult, Step};
pub use brain::{Brain, LocalBrain, LocalLm, RouterBrain, ScriptedBrain};
pub use builtin::{all_tools, default_tools, register_cactus_tools, ToolContext};
pub use schema::{Ground, Schema, Status};
pub use tools::{Perm, Policy, Tool, ToolError, ToolRegistry};
