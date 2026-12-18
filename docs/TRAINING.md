# Training

`dreams chat train` turns whatever is in `<workspace>/data/` into a tokenizer and a model, trains it, and **promotes the result only if it beats the model that
is live**. The same workspace can be trained by the Python trainer instead (`dreams py chat train`, optionally on a GPU); both write the same files
([`INTEROP.md`](INTEROP.md)).

## The pipeline, step by step

1. **Ingest** (`records.rs`): every file under `data/` (recursively; hidden files and anything matching `data.ignore` skipped) becomes records:
   chat messages, instruction/answer pairs, or text split into chunks of `data.text_chunk_chars` (4000). JSON Lines is read leniently (a bad line costs
   that line; the loss is reported), a byte-order mark is ignored, binary and unreadable files are skipped and listed. Exact duplicates are dropped
   (`data.dedupe`). A fixed fraction (`data.val_fraction`, 2%, at least `data.val_min_docs`) is held out *by hash of the content*, so a document is
   in the same split on every run.
2. **Tokenizer**: byte-level BPE trained once on the data (`tokenizer.vocab_size`, derived from the amount of data unless set) and then kept in
   `models/tokenizer.json`. Later runs reuse it so a model and its tokenizer always belong together. `--fresh` retrains it and keeps the old one as
   `tokenizer.json.bak-<timestamp>`.
3. **Pack**: records become windows of `model.ctx` tokens with loss masks (only assistant tokens are trained on for chat data); short windows are packed into rows with document boundaries
   respected by the attention mask and position ids.
4. **Model**: continues the live model if there is one; otherwise a new one is shaped by `model.preset` or, with none, derived from the amount of data
   (about 1 non-embedding parameter per 20 training tokens, between 0.2M and `model.max_params`). Any `model.*` value you set wins over the preset.
5. **Optimise**: AdamW (`train.weight_decay` 0.1, betas 0.9/0.95) with linear warm-up (`train.warmup_steps` 20) and a cosine decay to `train.min_lr_ratio` (0.1) of the
   peak, gradient clipping at `train.grad_clip` (1.0), and a guard that skips a step with a non-finite gradient (and stops after `train.max_skipped_steps`).
   The peak learning rate is `train.lr`, or by default `3e-3 * sqrt(256 / d_model)` clamped to 3e-4..6e-3. **When continuing a live model the rate is
   halved** (`train.continual.lr_scale`), including an explicit `--lr`.
6. **Validate and checkpoint** while training (below), then **gate** at the end: the result and the live model are both scored on the same held-out rows;
   the new one is promoted (`models/current.json` is rewritten atomically) only if its loss is no worse.

## Presets

| `model.preset` | d_model | layers | heads | ctx | non-embedding parameters |
|---|---|---|---|---|---|
| `tiny` | 128 | 4 | 4 | 256 | about 0.8 M |
| `small` | 256 | 6 | 8 | 512 | about 4.7 M |
| `medium` | 512 | 8 | 16 | 1024 | about 25 M |
| `large` | 768 | 12 | 12 | 1024 | about 85 M |

A preset only shapes a **new** model. When a live model exists, training continues it (shape fixed) and the log says so; `--fresh` starts over with the preset.
Pick the size to match your data: a model much larger than about `tokens / 20` parameters mostly memorises. (The parameter counts are computed from the layer shapes, not measured.)

## Flags and the config keys behind them

| flag | config key | default |
|---|---|---|
| `--minutes M` | `train.budget_minutes` | 30 when neither flag is given |
| `--steps N` | | none; `--steps` alone has no time limit, and with both flags the run ends at whichever comes first |
| `--preset P` | `model.preset` | `auto` |
| `--ctx N` | `model.ctx` | 256 for a new model, or the live model's |
| `--batch-tokens N` | `train.batch_tokens` | `tokens / 8` clamped to `4*ctx .. 32768` |
| `--lr X` | `train.lr` | derived from `d_model` (above) |
| `--eval-every N` | `train.eval_every` | 50 steps |
| `--save-every-minutes M` | `train.save_every_minutes` | 5 (0 = only at the end) |
| `--save-every-steps N` | `train.save_every_steps` | 0 (off) |
| `--fresh` | | continue the live model |
| | `train.log_every` / `train.keep_checkpoints` / `train.seed` / `train.dropout` | 10 / 3 / 0 / 0.0 |

`--set key=value` sets any other key for one run. `config.json` accepts `//` and `/* */` comments and a leading byte-order mark.

## Checkpoints and resuming

Every `train.save_every_minutes` (and/or `train.save_every_steps`) the trainer writes **`models/run_checkpoint.npz`** (weights, in the ordinary checkpoint format) and
**`models/run_checkpoint_opt.npz`** (AdamW moments), each atomically. They record the step, tokens seen, time used and the tokenizer fingerprint.

* **Crash, `kill -9`, power loss, lost connection:** run the same command again. It prints `resuming an interrupted run at step N` and continues with the
  same schedule position; the time budget counts the time already used. If the two files are from different steps (a crash between the two writes) the weights are
  used and the optimizer restarts its averages; the log says so.
* **Ctrl-C** is not a crash: it ends the run cleanly, evaluates, gates, saves, and deletes the run checkpoint.
* A checkpoint from a different tokenizer, or an unreadable one, is ignored with a warning. `--fresh` deletes it.
* Finished-run checkpoints are `models/weights/train-<time>-s<step>.npz` (the newest `train.keep_checkpoints` are kept; the live one never pruned). `--fresh` also copies the live
  weights to `backup-<time>.npz`, which pruning never touches.

## The log

Console and `models/train.log` (JSON Lines) carry the same events: `start` (parameters, shape, batch, learning rate, tokens), `step` (loss, EMA, lr, gradient norm,
tokens, **tokens_per_s**, **progress**, **eta_s**, seconds), `eval` (validation loss), `checkpoint`, `resume`, `warning`, `skipped` (unreadable file), and `end`
(final train/validation loss, the live model's validation loss on the same rows, the promotion decision and why).

## Evaluating

`dreams chat eval [--json]` scores the **live** model on the held-out split of `data/` (the same documents every run holds out) with no training: held-out loss and
perplexity, and the same measure on a sample of training rows (a large gap means overfitting). Run it after adding data to see whether the model has learned it, or to compare a
new run with the previous one (the trainer already does the second automatically: the `end` event holds both losses and the promotion decision). `dreams chat status` shows the
live model's recorded validation loss and `GET /api/status` serves it.

## GPU

The Rust engine runs on the CPU (all cores). For an NVIDIA GPU, train with the Python trainer on the same workspace, then serve with Rust:

```sh
pip install cupy-cuda12x                       # match your CUDA version
dreams py chat gpu                             # proves THIS machine's GPU gives the same loss/gradients/AdamW steps as the CPU, and reports the speed-up
dreams py chat train --set compute.backend=gpu --minutes 120
dreams chat serve                              # loads the checkpoint the GPU run wrote, no conversion
```

`compute.backend` is `cpu`, `gpu` (fails with an explanation if CuPy or a device is missing) or `auto` (the default: a GPU if there is a working one).
`compute.vram_fraction`, `compute.max_micro_tokens` and `compute.max_params` bound what it plans for. What carries over between engines is the
model, the tokenizer and the promotion pointer; **optimizer state does not** (each engine keeps its own), so the first steps after switching engines re-warm Adam.
The Python trainer has features the Rust one does not (preference training, online learning from feedback, model growth: see `python/docs/CHAT.md`).
This path has been verified on CPU only (the Python trainer's output was checked against Rust's checkpoint layout; the GPU kernels were not run here).

## TurboQuant (serving)

`generation.kv_bits` (1..8; 0 = off) compresses the attention cache of every conversation: keys and values live as small integers instead of `f32`, which
matters for long contexts and many sessions. `generation.kv_key_bits` / `kv_value_bits` set them separately, `kv_key_mode` is `mse` or `prod`.
`GET /api/status` shows `kv_cache: {mode, key_bits, value_bits, key_mode, bytes_per_session}`. The agent's own local brain does not use it. Details and the measurements: [`turboquant.md`](turboquant.md).
