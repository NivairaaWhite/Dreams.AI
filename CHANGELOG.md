# Changelog

## 7.0.0 - unified Dreams repository

Merges the Rust engine (`dreams.zip`), the TurboQuant and agent-permission patches, Studio, and Zero White (v6.5, renamed Dreams) into one repository.

**Added**
- `python/dreams_py`: Zero White's autonomy and research layer under the Dreams name (`devour`, `organism`, `selfmod`, `forge`, `evolved`, `forage`, `voice`, `stream`, `substrate`, NumPy/CuPy chat trainer); `python/zerowhite` import alias.
- One command line: `dreams <cmd>` hands every Python command to `python -m dreams_py` (`crates/dreams/src/bridge.rs`); `dreams py ...` forces the Python version.
- `devour` writes the repaired prose and chat-shaped JSON into `<workspace>/data/devoured/` for the trainer (`--feed`, `--no-feed`, `--settle`).
- Training: run checkpoints with automatic resume, `--preset/--ctx/--batch-tokens/--lr/--eval-every/--save-every-*`, tokens/s + progress + ETA in the log, `--fresh` keeps backups of the old tokenizer and live weights.
- `POST /api/extract` (schema-constrained decoding) and `SchemaConstraint`; TurboQuant KV cache (`generation.kv_bits`, `/api/status` `kv_cache`).
- Tests: Rust-vs-Python parity on shared fixtures, interruption/resume, schema constraint, bridge helpers, devour feed, compat aliases; `studio/scripts/contract.mjs`; `scripts/e2e.sh`.

**Fixed**
- `tokenizer.json`: Rust required `dreams-bpe`, Python wrote `zerowhite-bpe`: neither could read the other's. Both now write `dreams-bpe` and read both.
- Python rejected a `config.json` containing the Rust-only keys (`generation.kv_bits`, ...): they are in its schema now. The `ZW_*` override prefix gained a `DREAMS_*` twin.
- `val_loss` (Rust) vs `val_nll` (Python) in checkpoint metadata: each engine now shows the other's.
- JSON Lines files: one bad line no longer discards the whole file; a UTF-8 byte-order mark no longer breaks JSON.
- `dreams chat serve` left a stale `run/server.json` behind; Studio read the token once, so a server restart broke it. Both fixed.
- The SDK's `extract()` / `complete()` / `run()` called a route the Rust server did not have.
- `tests/run_all.py` ran a hard-coded list of test files and would have skipped new ones.
