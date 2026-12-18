//! dreams-core: the numeric heart of Dreams.
//!
//! * [`tensor`]    f32 matmul kernels (rayon-parallel), RMSNorm, RoPE helpers
//! * [`model`]     a Llama-style decoder-only transformer (RMSNorm, RoPE, SwiGLU, optional mixture of experts)
//!                 with a hand-written, gradient-checked backward pass
//! * [`optim`]     AdamW with global-norm clipping and a cosine schedule, exact state save/restore
//! * [`tokenizer`] byte-level BPE trained from scratch, plus the chat template and loss masks
//! * [`generate`]  KV-cache decoding, sampling, and the constraint hook used for grammar-constrained decoding
//! * [`turboquant`] optional KV-cache compression: keys and values in 1 to 8 bits per number instead of `f32`
//! * [`npz`]       reads and writes the `.npz` checkpoints the Python implementation produces
//! * [`rng`], [`fsx`]  a small PRNG and atomic file writes
//!
//! No dependency here talks to the network or to a hosted model.

pub mod fsx;
pub mod generate;
pub mod grow;
pub mod model;
pub mod npz;
pub mod optim;
pub mod preference;
pub mod rng;
pub mod surgery;
pub mod tensor;
pub mod tokenizer;
pub mod turboquant;
