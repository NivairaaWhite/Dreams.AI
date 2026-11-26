# Dreams, in Rust

Train a small language model **on your own data**, talk to it, and give it tools, all on your own machine, with no network calls and no hosted models.
This is the Rust rebuild of the Python/NumPy Dreams 6.6 agent release: the engine, the agent layer, the trainer, the server and the command line.

> **Status:** this code was written in a sandbox that had no Rust toolchain and no network, so CI (`.github/workflows/ci.yml`) is the first compiler it
> meets. What was verified without one, and how, is listed under [Verification](#verification). If a build or test fails, the compiler output is all
> that is needed to fix it.

## What is where

| crate | what it is | lines |
|---|---|---|
| `dreams-core` | f32 tensor kernels (rayon), a Llama-style transformer (RMSNorm, RoPE, SwiGLU, optional mixture of experts) with a **hand-written backward pass**, AdamW + cosine schedule, byte-level BPE (train/encode/decode/stream), chat template and loss masks, KV-cache generation, sampler and constraint hook, `.npz` checkpoint I/O | ~3.4k |
| `dreams-agent` | typed JSON-Schema subset + incremental prefix checker (**grammar-constrained decoding**), tools with deny-by-default permissions, `safe_path`, safe calculator, BM25 memory, router / scripted / local brains, the agent loop with hard budgets | ~4.3k |
| `dreams-chat` | `config.json`, workspace layout, dataset ingestion (OpenAI / ShareGPT / Alpaca / plain text), row packing, the trainer with a **promotion gate**, hot-reloading engine, OpenAI-compatible HTTP server | ~1.9k |
| `dreams` | the CLI | ~0.4k |

## Quick start

```sh
cargo build --release
Z="target/release/dreams -w my_workspace"

$Z chat init                      # creates my_workspace/{data,models,...} and a starter config.json
cp my_data/*.jsonl my_workspace/data/
$Z chat train --minutes 10        # tokenizer + model sized from your data; promotes the result only if it beats the live model
$Z chat talk                      # chat with it
$Z chat serve                     # http://127.0.0.1:8787, OpenAI-compatible, token in my_workspace/run/server.json

$Z agent run "what is 17*23?"                 # the agent, router brain (works with no model at all)
$Z agent run "read notes.txt" --brain local   # your trained model, forced to emit well-formed tool calls
$Z agent run "save 'hi' to a.txt" --approve   # asks before each call that needs a permission
$Z agent tools                                # what exists and what each needs
```

Accepted data (anywhere under `data/`): `.jsonl`/`.json` rows shaped like `{"messages":[...]}`, `{"conversations":[{"from","value"}]}`,
`{"instruction","input","output"}`, `{"prompt","completion"}`, `{"question","answer"}` or `{"text"}`; and text-like files (`.txt .md .py .rs ...`).
Anything unreadable is skipped and reported, never fatal.

## What "modernised" means here

* **Typed schemas.** A tool's JSON-Schema is compiled once into a `Schema` enum; an unsupported keyword is rejected up front instead of being misread at decode time.
* **Safety by construction.** `safe_path` canonicalises component by component and refuses `..`, absolute paths, symlinks (even dangling ones) that leave the agent's folder; the agent's folder may not contain the running program; a crashing approval callback means *no*; tool panics become observations; access tokens are compared in constant time; the server binds to localhost unless you ask, and refuses to bind elsewhere without a token.
* **Atomic persistence.** Every write is temp file + rename; a crash mid-save cannot leave a half-written checkpoint.
* **Real parallelism.** The matmuls, attention, RMSNorm and the cross-entropy head run on all cores with rayon (the NumPy version was bounded by BLAS threading and the GIL for everything else). One static binary, no Python needed to run it.
* **Same decoder guarantee, same formats.** Constrained decoding still guarantees every agent turn parses, and checkpoints, `tokenizer.json`, `config.json`, `current.json` and `chunks.jsonl` are the formats the Python implementation reads and writes, so the two can share a workspace.

Not benchmarked: I could not run it, so there are **no speed numbers** here. The kernels are plain safe Rust written for auto-vectorisation (no BLAS, no GPU).

## What stays in Python, and why

Rust owns the parts that are numeric, long-running or security-relevant. These stay in the original Python tree because their job *is* rewriting or executing Python
source, or they are research code with no hot path:

`selfmod/` (rewrites and tests its own Python source), `forge/` (neuroevolution and tool synthesis in Python), `evolved/`, `forage/` (web access), `voice/` (DSP), `omnivore/`, `stream/`, `kernels/` (a C/CUDA JIT for NumPy; pointless once the engine is native), and the evaluation/bootstrap/ratings tooling around agent traces. They keep working against the same workspace files. Details and the full module map: [`MIGRATION.md`](MIGRATION.md).

Not ported inside the parts that moved: preference training (DPO), GPU, the config autoscaler's finer heuristics (`derive_model_config` is a simpler data-proportional rule), float64/float16 models (f32 only; other dtypes are converted on load), compressed `.npz` (`savez_compressed`; re-save with `savez`).

## Verification

Everything below was actually run; none of it needs a Rust compiler.

| check | what it proves | how |
|---|---|---|
| `tools/pretok_mirror.py` | the hand-written pre-tokenizer (the original used a regex with look-ahead) has the same control flow as the original regex | fuzzed against the **original regex**, 200,000 random strings |
| `tools/npz_mirror.py` | the `.npz` reader/writer byte layout | reads real NumPy-written checkpoints; NumPy reads what the same algorithm writes |
| `tools/backward_mirror.py` | the forward **and backward** math as written in `model.rs` (RoPE, RMSNorm, SwiGLU, attention, tied/untied head, top-k MoE routing + balance loss) | NumPy transliteration step by step; every parameter's gradient and the loss match the original Python to ~1e-6 on three model configurations |
| `tools/logic_mirror.py` | AdamW + cosine schedule; chat-template windowing; BPE trainer incl. tie-breaking | matched the original's outputs exactly (140 merges identical) |
| `tools/check_rust_syntax.py` | balanced delimiters and strings in every Rust file | static; a quick pre-check that needs no compiler (CI runs it too) |

What the first `cargo test --workspace --release` will add (these tests exist but have **not been run**):

* `crates/dreams-core/tests/golden.rs` and `crates/dreams-agent/tests/golden.rs` assert the Rust code reproduces the **original Python's** outputs stored in `fixtures/`: tokenizer ids and merges, chat-template windows, forward logits and every gradient for a tied, an untied and a mixture-of-experts model, AdamW steps, 441 raw-schema grammar statuses, 1,784 turn-grammar statuses, argument-validation messages, calculator results, router decisions, BM25 search results, chunking, and byte-for-byte tool schemas.
* unit tests inside each module, including finite-difference gradient checks, an end-to-end tiny training run that must learn and then **refuse to promote a sabotaged second run**, and an HTTP round trip (health, auth, validation, the agent endpoint).

Regenerate the fixtures (only to extend the cases) with the original package on `PYTHONPATH`: `PYTHONPATH=/path/to/dreams python tools/gen_golden.py --out fixtures`.

```sh
sh scripts/verify.sh        # all of the above, then cargo build + cargo test
```

## Known deviations from the Python implementation

* **Calculator integers are exact up to 128 bits** (about 1.7e38), where Python used arbitrary precision; beyond that it says so. Error *wording* for exotic non-arithmetic input can differ (the class of failure is the same and tested).
* **Pre-tokenizer character classes** come from Rust's `char` methods; they agree with Python's for letters, digits, punctuation and whitespace in common scripts but can split differently around combining marks and superscript digits. Round trips stay exact; only where a split lands can differ.
* **Random streams differ** (own xoshiro256** vs NumPy's PCG64), so a fresh model initialised from a seed is not bit-identical to the Python one. Trained checkpoints are interchangeable.
* **`now` reports UTC** (no timezone database in `std`). **`python`** runs `python3 -I` in a child process with a timeout, a cleared environment and best-effort `ulimit` memory/file-size caps on Unix; it has no network isolation, so keep `exec` off unless you trust the task (it is off by default). **`fetch_url`** only works when the host program supplies a fetcher; the crate has no network code.
* The agent folder guard protects the running executable (and any paths you pass), not a Python source tree it cannot see.
