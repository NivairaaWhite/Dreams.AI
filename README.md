# Dreams.AI (Pure Rust)

Train a language model **on your own data**, devour **any file format** (texts, JSON/JSONL, CSV/TSV, nested archives, 3D assets, photos, videos, audio, documents, or unknown binaries), tune parameters live as it trains, run a permissioned tool-using agent, and use **Cactus** voice, vision, and text completion — all in **one pure-Rust workspace** with zero Python/Node runtime requirements and zero artificial size presets or hardware-spec gates.

## Folder Organization (`D:\Isolation\Dreams.AI\`)

| Path | Contents |
|---|---|
| `crates/` | All 7 pure-Rust crates (`dreams`, `dreams-core`, `dreams-agent`, `dreams-cactus`, `dreams-omnivore`, `dreams-forge`, `dreams-chat`) |
| `cactus/` | Cactus native runtime (`libcactus.dll`) and weights (`whistle.cact`, `mirage.cact`, `needle3.cact`) |
| `dreams_workspace/` | Default workspace used automatically by `dreams.exe` (no `-w` flag required) |
| `dreams_workspace/models/` | Trained model weights (`weights/*.npz`), `current.json`, `tokenizer.json`, and `train_state.npz` |
| `dreams_workspace/data/` | **Ready-to-train datasets** (categorized `devoured/{conversations,code,text,images,audio,video,3d,other}/`) |
| `dreams_workspace/cache/` | Persistent tokenized corpus shards (`cache/shards/`) |
| `dreams_workspace/inbox/` | **Drop raw archives & multimedia here**, then run `dreams devour dreams_workspace\inbox` |
| `dreams_workspace/state/` | Tabular tasks, episodic memory, HTML reports, and deduplication library |
| `dreams_workspace/logs/` | Live training & auto-tuner telemetry (`train.jsonl`) |
| `docs/` & `fixtures/` | Architecture docs and test fixtures |

## Where to Put New Training Data & Run Training

1. **Direct clean data** (any format — zero skipping):
   Place files inside `dreams_workspace\data\` and run:
   ```powershell
   .\target\release\dreams.exe chat train --minutes 30
   ```
2. **Compressed archives, Parquet datasets, 3D assets, photos, videos, audio, DOCX/ODT, or unknown binaries**:
   Pass any folder/archive directly to `devour`, sorting cleanly into `data/devoured/<category>/`:
   ```powershell
   .\target\release\dreams.exe devour D:\Isolation\datasets
   .\target\release\dreams.exe chat train --minutes 30
   ```

## Quick Commands (Default Workspace: `dreams_workspace`)

```sh
cargo build --workspace --release
D="target/release/dreams"

$D chat train --minutes 30            # trains on dreams_workspace/data/; clean Ctrl-C graceful shutdown
$D chat eval                          # evaluate live model on held-out split
$D chat talk                          # interactive terminal chat
$D chat serve                         # auth-free Rust Studio UI at http://127.0.0.1:8787
$D bench                              # benchmark matmul, TurboQuant (0.1.1) KV cache, and tok/s
$D dpo pairs.jsonl                    # Direct Preference Optimization on chosen/rejected pairs
$D weights inspect                    # inspect tensor stats, norms, and sparsity
$D weights prune --threshold 0.005    # magnitude prune & promote checkpoint
$D weights edit --ctx 512 --rope-scale ntk --rope-factor 2.0
$D weights grow --layers 1            # Net2Net function-preserving growth
$D agent run "what is 17*23?"         # unrestricted pure-Rust agent with HTTP/HTTPS & Cactus tools
$D vision path/to/image.png           # Cactus Mirage image description / OCR / bounding boxes
$D voice path/to/audio.wav            # Cactus Whistle speech-to-text
$D cactus status                      # inspect loaded libcactus library & .cact weights
$D monitor                            # live training metrics, tuner actions, and storage usage
$D doctor                             # workspace, model, storage budget, and Cactus status check
```

## Rust Studio UI (`dreams chat serve`)

Opens directly at `http://127.0.0.1:8787` (no access token required by default, `--lan` allowed) with four tabs:
- **Chat**: Streaming SSE `/v1/chat/completions`, unified Local + Cactus Needle backend selector, TurboQuant `kv_bits` (`2`/`4`/`8`) & `kv_strategy` (`prod`/`mse`) controls
- **Agents & Tools**: Unrestricted pure-Rust `POST /api/agent` runner (`router` or `local` brain) with step-by-step tool cards
- **Live Vision & Voice**: Live browser webcam (`getUserMedia`) streaming PNG frames to `POST /api/vision` with transparent `<canvas>` bounding-box overlay, plus Whistle WAV transcription & Needle completion
- **Devour, Train & Weights**: Live RAM & 5 GB disk meters, categorized 8-modality dataset breakdown, Start / Graceful-Stop training, Net2Net `grow`, and Weight Surgery controls

## Verification

```sh
cargo test --workspace --release
```
