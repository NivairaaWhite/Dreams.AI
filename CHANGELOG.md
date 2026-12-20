# Changelog

## 7.1.0 - Phase 1: Security, Pure-Rust TurboQuant & Cross-Platform CI
- **Server Security (`dreams chat serve`)**:
  - Require access-token auth by default (generated on first start, persisted in `<workspace>/config.json`, printed with `?token=...` on startup). `--no-auth` is allowed only on loopback and refused with `--lan` / non-loopback hosts.
  - Strict CORS: same-origin only when `server.cors_origins` is empty; `"*"` never allowed on `/api/agent*` or token-authenticated endpoints.
  - `Host`-header validation to defeat DNS rebinding (`403 Forbidden` on disallowed hosts).
  - Cross-site POST protection: require `Content-Type: application/json`, reject `Sec-Fetch-Site: cross-site`, and validate `Origin`.
  - Default HTTP `/api/agent` policy restricted to `read` + `memory` + `compute`; `write`/`net` require `server.agent_grants` or Studio UI interactive approval (`/api/agent/pending`, `/api/agent/approve`). CLI `dreams agent run` supports `--grant all`.
  - Workspace-scoped path canonicalization (`scoped_path`) for HTTP agent file tools with configurable `server.agent_roots`.
- **Toolchain & Pure-Rust Dependencies**:
  - Bumped `rust-version` to `1.87` in `Cargo.toml`.
  - Replaced external `turboquant` crate (`ort` / `ort-sys` / `openssl-sys`) with pure-Rust `Codec`-backed `CrateTqStore` in `dreams-core`, preserving `fixtures/turboquant_golden.json` bit-for-bit.
- **CI & Documentation**:
  - Added 3-OS CI matrix (`ubuntu-latest`, `windows-latest`, `macos-latest`) with `rustfmt --check`, `clippy -D warnings`, release tests, and cargo caching.
  - Added `SECURITY.md` and updated `README.md` with cross-platform PowerShell and bash commands.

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
