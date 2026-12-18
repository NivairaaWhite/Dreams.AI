# One workspace, two engines

The Rust engine (`dreams`) and the Python half (`dreams_py`) share **only files** in the workspace folder. Nothing else is needed for them to cooperate:
`dreams devour` (Python) feeds `data/`, `dreams chat train` (Rust, or Python on a GPU) trains, `dreams chat serve` (Rust) serves, Studio (TypeScript) talks to the server.

```
<workspace>/
  config.json                    settings (JSON; // comments allowed). Python also reads .jsonc/.toml/.yaml. Keys: python/docs/CONFIG.md
  data/                          what to learn from; devour writes data/devoured/
  models/
    tokenizer.json               {"format": "dreams-bpe", "version": 1, "pretokenizer": "gpt2-like-v1", specials, merges, ...}
    weights/<kind>-<time>-s<step>.npz     p.<param> float32 arrays + __meta__ (uint8 JSON: {"config": {...}, "meta": {...}})
    current.json                 {"file": "<weights name>", "step", "val_loss"/"val_nll", "params", ...}: the promoted model
    run_checkpoint*.npz          a run in progress (Rust)       train_state.npz   optimizer of the last run (engine-specific)
  run/server.json                {"host", "port", "token", "pid"} while `dreams chat serve` runs (removed on exit)
  state/                         Python-only caches (token shards, manifest, ...)
```

## What each side reads and writes

| file | Rust | Python | verified by |
|---|---|---|---|
| `tokenizer.json` | writes `dreams-bpe`, reads that and the legacy `zerowhite-bpe` | the same | `test_rust_parity` (reference file loads, same ids, same trained merges); `tokenizer.rs` + `test_compat` (legacy tag) |
| `weights/*.npz` | reads/writes `p.*` + `__meta__` | the same | fixtures (3 shapes) reproduce loss, gradients, logits in Python; a Python-**trained** model has exactly Rust's `layout()` names and shapes (`test_rust_parity`) |
| `current.json` | writes `file, step, val_loss, val_nll, kind, params` | writes `file, step, val_nll, ...` | both read `file`; status shows either `val_loss` or `val_nll` |
| `config.json` | reads the keys in `python/docs/CONFIG.md` it uses, ignores the rest | knows every key Rust reads (the TurboQuant, preset and checkpoint keys were added) | `test_compat`; 54 of 60 keys were already shared |
| `data/` | reads all of it | reads all of it | `records.rs` and Python `corpus` accept the same shapes; `devour --feed` writes what both accept |
| optimizer state | `train_state.npz` keys `opt.*` | its own `train_state.npz` | **not shared**: switching engines re-warms Adam; never an error |

**One-line rule for edits:** change a format on one side and the parity tests on the other side fail (`python/tests/test_rust_parity.py`, `crates/*/tests/golden.rs`, both against `fixtures/`).

## The server contract (Rust `serve.rs` <-> `studio/`)

| route | auth | request | reply |
|---|---|---|---|
| `GET /api/health` | none | | `{"ok": true}` |
| `GET /api/status` | bearer | | `{ready, weights, params, vocab, d_model, n_layer, n_head, n_kv_head, ctx, step, val_loss, kv_cache: {mode, key_bits, value_bits, key_mode, bytes_per_session}}` or `{ready: false, message}` |
| `POST /v1/chat/completions` | bearer | OpenAI shape; `max_tokens`, `temperature`, `top_p`, `stream` | JSON, or SSE: a role chunk, content chunks, one chunk with `finish_reason` `stop` or `length`, `data: [DONE]`; a mid-stream failure is a `{"error": {"message"}}` chunk |
| `POST /api/chat` | bearer | `{message, session?, reset?, ...}` | `{reply, session, finish_reason, usage}` |
| `POST /api/agent` | bearer | `{task, brain: "router"\|"local"}` | the run record `{id, task, system, history, final, status, brain, seconds, steps[]}`; read/memory/compute tools only |
| `POST /api/extract` | bearer | `{text, schema, max_tokens?, temperature?, seed?}` | `{data}`; always valid for the schema. 400 bad input or schema, 422 ran out of tokens, 503 no model |
| anything else | | | JSON 404 `{"error": {"message", "code"}}` |

The bearer token is in `run/server.json`. Studio's CLI re-reads that file on **every** request, so restarting the server (new random token) does not break an open page.
`/api/vision` and `/api/audio`, which the SDK can call, exist only in builds with those modules; here the SDK reports "this Dreams server does not have that route".
`studio/scripts/contract.mjs` checks all of the above against a live server; `scripts/e2e.sh` runs it after training a real (tiny) model.
