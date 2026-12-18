# TurboQuant KV-cache compression

A conversation's keys and values are kept for the whole context window, as `f32`. This stores them in 1 to 8 bits per number
instead, using the TurboQuant recipe (Zandieh et al., 2025): a random rotation makes every coordinate of a unit vector look alike,
so one small Lloyd-Max codebook fits all of them, and the vector's length is stored separately.

It is **off by default**. Turn it on in `<workspace>/config.json` (or with `--set generation.kv_bits=4`):

```json
{ "generation": { "kv_bits": 4 } }
```

| key | meaning |
|---|---|
| `generation.kv_bits` | bits per key and value number, 1..8; `0` or absent keeps the `f32` cache |
| `generation.kv_key_bits`, `generation.kv_value_bits` | set keys and values apart (they override `kv_bits`) |
| `generation.kv_key_mode` | `"mse"` (default) or `"prod"` (see below) |
| `generation.kv_seed` | seed of the rotations, default 42 |

`GET /api/status` then reports `n_kv_head` and a `kv_cache` object (`mode`, bits, `bytes_per_session`). It applies to chat sessions and
`/v1/chat/completions`; extraction, vision, audio and the agent keep the `f32` cache.

## What it costs and saves

Per cached token, per head, at `head_dim = 64` (every stored norm included):

| setting | key | value | total | vs f32 (512 B) |
|---|---|---|---|---|
| keys 4 bit, values 4 bit | 36 B | 36 B | 72 B | 7.1x |
| keys 6 bit, values 4 bit | 52 B | 36 B | 88 B | 5.8x |
| keys 3 bit, values 3 bit | 28 B | 28 B | 56 B | 9.1x |

Dreams allocates the full window per conversation, so this is per session. A 6-layer, 6-head, 512-token model holds 9.0 MiB per
session as `f32` and 1.3 MiB at 4/4 bits. A 12-layer, 8-kv-head, 4096-token model: 192 MiB against 27 MiB, which is the difference
between 20 sessions fitting in 540 MiB or needing 3.75 GiB. (Computed from the layout, not measured on a machine.)

## What it does to quality

Measured by `python tools/tq_ref.py experiments` on **synthetic** keys and values (`docs/experiments.txt`): 512 tokens, `d = 64`,
a few high-energy channels as in real key caches. Cosine similarity of the attention output to the exact one, mean of 40 queries:

| setting | A: random queries (harsh) | B: peaked attention | bytes/token/head |
|---|---|---|---|
| int8 per token (baseline) | 0.9998 | 0.9999 | 132 |
| int4 per token (baseline) | 0.933 | 0.985 | 68 |
| turboquant keys 6, values 4 (mse) | 0.993 | 0.994 | 88 |
| turboquant keys 4, values 4 (mse) | 0.969 | 0.987 | 72 |
| turboquant keys 4, values 4 (prod) | 0.917 | 0.963 | 76 |
| turboquant keys 3, values 3 (mse) | 0.887 | 0.959 | 56 |

What this says, and does not say:

* Distortion matches the paper (0.361, 0.116, 0.034, 0.009 at 1 to 4 bits; theory 0.36, 0.117, 0.030, 0.009).
* At about 7x, TurboQuant keys-4/values-4 beat per-token int4 on the harsh data and matched or beat it on peaked attention. How
  large the margin is depends on the random draw, so take the ordering as the finding and the gaps as rough. It is a good trade, not a
  free one, and below about 4 bits quality drops quickly on this data.
* **Keys carry the error; values are cheap** (compressing only the values: 0.995 to 0.996 at 4 bits, 0.982 to 0.984 at 3).
* **`mse` keys beat `prod` keys at every bit width**, so `mse` is the default. `prod` is the paper's inner-product-unbiased variant
  (regression slope 0.996 against 0.889 for 2-bit `mse`, which shrinks scores by about 1 - D), but its extra variance is amplified by the
  softmax. It is there because the reference implementation offers it and because unbiasedness may matter for your use.
* These numbers are from random Gaussian data, not from a trained Dreams model. **Check a setting on your own model before relying
  on it**: compare replies with the cache on and off.

## How it works in the engine

`crates/dreams-core/src/turboquant.rs`, used by `KvCache::new_quantized` in `generate.rs`.

* Keys and values are encoded when a token is first processed, as the fixed-size byte records described at the top of the module.
* Attention never decompresses. The query is rotated once, then `<q, key>` is a table lookup per coordinate; the weighted sum of
  values is accumulated in the rotated space and rotated back once. Cost per cached token is O(d), not O(d^2).
* One codec (two rotations, the codebooks) serves every layer and head. The rotations only have to be independent of the data.
* Encoding runs in `f64`, so the chosen levels match the reference exactly; scoring runs in `f32`.
* Not benchmarked: unpacking bits and looking up levels costs more per key than an `f32` dot product, so expect attention over
  the cache to be somewhat slower in exchange for the memory.
* The codebooks are computed once per process, the first time a conversation needs them: a few milliseconds up to 4 bits, a fraction of a
  second at 6, about two seconds at 8 (measured in JavaScript; the Rust should be no slower). Above 5 bits Lloyd's iteration stops at
  its 4000-step cap, identically in Rust, Python and TypeScript, so the three still agree; the levels are very slightly unconverged, which
  is far below the quantization error itself.

## Why three languages

| task | language | why |
|---|---|---|
| the engine: encode, store, attend | **Rust** | it is where the model runs; one static binary, no new dependency, parallel with rayon |
| the oracle: codebooks, fixtures, experiments | **Python + NumPy** | the numerical ground truth, runnable anywhere; the repo already verifies its kernels this way (`tools/*_mirror.py`) |
| the JavaScript SDK (`Codec` in `studio/sdk/turboquant.ts`) | **TypeScript** | use the same codec from Node or a page; byte-compatible with the Rust |

All three use Dreams' own PRNG (ported bit for bit), so a seed gives the same rotation, codebooks and bytes in each. The Python writes
`fixtures/turboquant_golden.json`; the Rust tests and the TypeScript tests both check it.

## Verifying

```
python tools/tq_ref.py selftest          # codebooks vs the exact closed form and the published table, shortcuts vs slow path, bias
cargo test -p dreams-core turboquant     # byte-exact records, codebooks, rotations, scores and attention against the fixture
cargo test -p dreams-core compressed     # a whole model with a compressed cache against the f32 one
```

**The Rust in this change was written without a compiler available and has not been built.** The same algorithm in TypeScript
reproduces the Python fixtures byte for byte, and the one new piece of bit-level logic in the Rust (the accumulator bit reader) was
checked against the oracle by emulation. `cargo test` is the first real test; expect to fix a typo or two if it finds any.
