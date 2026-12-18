//! dreams-omnivore: pure-Rust ingestion, archive salvage, deduplication, and tabular task builder.

pub mod archives;
pub mod devour;
pub mod sniff;
pub mod tables;
pub mod universal;

pub use devour::{devour, dir_bytes, DigestReport, DEFAULT_MAX_STORAGE_BYTES};
