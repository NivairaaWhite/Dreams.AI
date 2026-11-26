//! dreams-chat: everything between "a folder of data" and "a model you can talk to".
//!
//! * [`config`]   `config.json` (nested JSON, dotted keys, `"auto"` = derive it)
//! * [`layout`]   the workspace folders and the live-model pointer
//! * [`records`]  datasets in the common chat/instruction/text shapes -> training records
//! * [`pack`]     token windows -> packed rows -> batches (documents never see each other)
//! * [`train`]    the trainer: tokenizer, model sizing, AdamW, held-out evaluation, promotion gate
//! * [`engine`]   the live model: hot reload, streaming replies, chat sessions; implements `dreams_agent::LocalLm`
//! * [`serve`]    an HTTP server with an OpenAI-compatible endpoint

pub mod config;
pub mod engine;
pub mod layout;
pub mod pack;
pub mod records;
pub mod serve;
pub mod train;

pub use config::Config;
pub use engine::{ChatSession, Engine, ReplyOpts};
pub use layout::Layout;
