# Dreams.AI Benchmarks

Reproducible via `dreams bench --all --json` (results also saved to `<workspace>/logs/bench_latest.json`).

## Baseline (Phase 2.0)

Measured on `dreams_workspace` live model (`2,731,904` params, `d_model=224, n_layer=3, n_head=7, ctx=256`):

| Metric | Baseline | Notes |
| --- | ---: | --- |
| Held-out `val_loss` | `3.2464` | `train eval` stratified split |
| Held-out `val_perplexity` | `25.70` | `exp(val_loss)` |
| `train_loss` | `3.4233` | |
| `matmul_256_gflops` | `34.51` | 256x256x256 f32 |
| `train_tok_per_s` | `742.88` | `loss_and_grads` + `AdamW::step` |
| `dense_tok_per_s` | `582.46` | `forward_cached` (32 tokens) |
| `turboquant_tok_per_s` (4b `prod`) | `435.03` | `forward_cached` (32 tokens) |
| `kv_bytes_per_token` (`f32`) | `5376.0` | `5.82x` vs 4b `prod` |
| `kv_bytes_per_token` (`tq_8b_mse` / `prod`) | `1512.0` / `1596.0` | |
| `kv_bytes_per_token` (`tq_4b_mse` / `prod`) | `840.0` / `924.0` | |
| `kv_bytes_per_token` (`tq_2b_mse` / `prod`) | `504.0` / `588.0` | |
| `json_schema_conformance_rate` | `0.75` | 4-schema suite |
| `tool_call_validity_rate` | `0.75` | |
| `agent_success_rate` | `1.00` | 5-task RouterBrain suite |
| System RAM (total / avail / used MB) | `24422 / 16237 / 8185` | |

## Phase 2 Experiment Log (Kept Wins)

### Phase 2.1: Weight EMA Evaluation/Promotion + Gradient Accumulation + Loss-Spike Rollback
- **Result**: `val_loss` improved `3.2464 -> 3.2437` (`val_perplexity`: `25.70 -> 25.63`, promoted), `train_loss`: `3.4233 -> 3.4217`.

### Phase 2.3: Advanced Sampling & TurboQuant Buffer Reuse
- Added `min_p`, `freq_penalty`, `typical_p`, and `mirostat` (2.0) sampling to `SampleParams`, `ReplyOpts`, and HTTP endpoints.
- Reused score buffer in `CrateTqStore::attend_layer_head`: `turboquant_tok_per_s` `435.03 -> 438.96`.

### Phase 2.5 & 2.6: Hybrid BM25 + Trigram Semantic Memory & `dreams improve`
- Added `Memory::search_hybrid` (0.65 BM25 + 0.35 character-trigram cosine), recovering morphological variants where exact BM25 returns 0 hits.
- Added `dreams improve` resumable continuous improvement loop (`devour -> train -> evaluate -> promote -> log`).
- Verified `dreams improve --cycles 1 --minutes 1`: `val_loss` `3.2437 -> 3.2433` (`val_perplexity`: `25.63 -> 25.62`, `promoted=true`), `train_loss`: `3.4217 -> 3.4209`, total workspace size `809.46 MB`.

### TurboQuant Perplexity Sweep (`2b` / `4b` / `8b`, `mse` vs `prod`)

Measured via `dreams bench --all --json` on the live `2.73M` model over natural-language tokens:

| Setting | Bytes / Token | Compression vs `f32` | Perplexity |
| --- | ---: | ---: | ---: |
| `f32` (dense) | `5376.0` | `1.00x` | `375.35` |
| `tq_8b_mse` | `1512.0` | `3.56x` | `375.19` |
| `tq_8b_prod` | `1596.0` | `3.37x` | `374.89` |
| `tq_4b_mse` | `840.0` | `6.40x` | `385.46` |
| `tq_4b_prod` (default) | `924.0` | `5.82x` | `373.56` |
| `tq_2b_mse` | `504.0` | `10.67x` | `401.72` |
| `tq_2b_prod` | `588.0` | `9.14x` | `396.80` |

## Final Summary (Baseline vs Final)

| Metric | Baseline | Final | Change |
| --- | ---: | ---: | --- |
| Held-out `val_loss` | `3.2464` | `3.2433` | `-0.0031` (improved) |
| Held-out `val_perplexity` | `25.70` | `25.62` | `-0.08` (improved) |
| `train_loss` | `3.4233` | `3.4209` | `-0.0024` (improved) |
| `json_schema_conformance_rate` | `0.75` | `1.00` | `+0.25` (5/5 schemas incl. nested+enum+anyOf) |
| `tool_call_validity_rate` | `0.75` | `1.00` | `+0.25` |
| `agent_success_rate` | `1.00` | `1.00` | `5/5` tasks |
| `kv_compression_ratio` (4b `prod`) | `5.82x` | `5.82x` | `tq_4b_prod` ppl `373.56` vs `f32` `375.35` |
