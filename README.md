# Dreams.AI (100% Pure Rust, Zero Python / Zero Runtime Dependencies)

Pure-Rust workspace for training, growing (Net2Net width + depth), quantizing, evaluating, and serving transformer language models and tool-using agents — including **TurboQuant** KV-cache compression, **Cactus** multimodal integration, **Omnivore** universal data ingestion, **Forge** evolutionary search, and an embedded **Studio UI**.

- **Zero runtime dependencies:** Pure Rust crates only (`ort`, `ort-sys`, and `openssl-sys` are not used).
- **Unrestricted scaling:** No hardcoded RAM, memory, disk-cap, or model-size limits in the codebase (optional per-workspace limits live in `config.json`).

---

## 1. Prerequisites & Build (Windows, Linux, macOS)

Requires **Rust >= 1.87** (`rust-version = "1.87"` in `Cargo.toml`).

**PowerShell:**
```powershell
rustc --version
cargo build --workspace --release
# Optional GPU feature flag:
cargo build --workspace --release --features gpu
```

**Bash / Zsh:**
```sh
rustc --version
cargo build --workspace --release
# Optional GPU feature flag:
cargo build --workspace --release --features gpu
```

---

## 2. Fresh Workspace Setup & Data Ingestion

All workspace state lives under `dreams_workspace/` (override with `-w <dir>` or `DREAMS_WORKSPACE`). Raw files ingested with `devour` are deduplicated and categorized under `dreams_workspace/data/devoured/` (`conversations/`, `code/`, `text/`, `images/`, `audio/`, `video/`, `3d/`, `other/`).

**PowerShell:**
```powershell
.\target\release\dreams.exe chat init
.\target\release\dreams.exe devour path\to\data_or_archive
```

**Bash / Zsh:**
```sh
./target/release/dreams chat init
./target/release/dreams chat devour path/to/data_or_archive
```
*(Both `dreams devour <path>` and `dreams chat devour <path>` work identically.)*

---

## 3. Training from Scratch, Resuming, Continuous Improvement & DPO

### Train from Scratch
Without explicit shape flags, `dreams chat train` sizes the model automatically from your corpus and available RAM. To set exact dimensions and training hyperparameters:

**PowerShell:**
```powershell
.\target\release\dreams.exe --set model.d_model=224 --set model.n_layer=3 --set model.n_head=7 --set train.grad_accum=2 chat train --ctx 256 --batch-tokens 2048 --lr 0.0015 --minutes 10
```

**Bash / Zsh:**
```sh
./target/release/dreams --set model.d_model=224 --set model.n_layer=3 --set model.n_head=7 --set train.grad_accum=2 chat train --ctx 256 --batch-tokens 2048 --lr 0.0015 --minutes 10
```

### Resume Training (Same or Different Machine)
Copy `dreams_workspace/` to the new machine and run `chat train` again — it automatically loads `models/current.json`, restores `train_state.npz` Adam moments, and preserves the learning-rate schedule:

**PowerShell:**
```powershell
.\target\release\dreams.exe chat train --minutes 15
# Optional: reset LR schedule back to peak on continuation:
.\target\release\dreams.exe chat train --minutes 15 --reset-lr
```

**Bash / Zsh:**
```sh
./target/release/dreams chat train --minutes 15
# Optional: reset LR schedule back to peak on continuation:
./target/release/dreams chat train --minutes 15 --reset-lr
```

### Continuous Self-Improvement (`dreams improve`)
Repeats `devour -> train -> eval -> promote only if better -> log` (resumable, Ctrl-C safe):

**PowerShell:**
```powershell
.\target\release\dreams.exe improve --source path\to\new_data --minutes 5 --cycles 3
```

**Bash / Zsh:**
```sh
./target/release/dreams improve --source path/to/new_data --minutes 5 --cycles 3
```

### Direct Preference Optimization (`dreams dpo`)

**PowerShell:**
```powershell
.\target\release\dreams.exe dpo path\to\pairs.jsonl --beta 0.1 --lr 0.0001 --steps 40
```

**Bash / Zsh:**
```sh
./target/release/dreams dpo path/to/pairs.jsonl --beta 0.1 --lr 0.0001 --steps 40
```

---

## 4. Growing & Editing the Model (Width & Depth Net2Net)

Grow depth (`--layers`), width (`--width <new_d_model>`), FFN (`--ffn`), or MoE experts (`--experts`) without losing learned behavior. `train_state.npz` Adam `m`/`v` buffers are automatically resized so `chat train` resumes seamlessly.

**PowerShell:**
```powershell
.\target\release\dreams.exe weights inspect
.\target\release\dreams.exe weights grow --layers 1 --width 256
.\target\release\dreams.exe weights edit --ctx 512 --rope-theta 10000
.\target\release\dreams.exe weights prune --threshold 0.005
```

**Bash / Zsh:**
```sh
./target/release/dreams weights inspect
./target/release/dreams weights grow --layers 1 --width 256
./target/release/dreams weights edit --ctx 512 --rope-theta 10000
./target/release/dreams weights prune --threshold 0.005
```

---

## 5. Evaluation, Benchmarking & Diagnostics

**PowerShell:**
```powershell
.\target\release\dreams.exe chat eval --json
.\target\release\dreams.exe bench --all --json
.\target\release\dreams.exe monitor
.\target\release\dreams.exe doctor
```

**Bash / Zsh:**
```sh
./target/release/dreams chat eval --json
./target/release/dreams bench --all --json
./target/release/dreams monitor
./target/release/dreams doctor
```

---

## 6. Chat, Studio UI, Agents, Vision & Voice

### Interactive Chat & Studio Server
`dreams chat serve` generates a random access token on first start, persists it to `dreams_workspace/config.json` (`server.token`), and prints the authenticated `?token=...` URL.

**PowerShell:**
```powershell
.\target\release\dreams.exe chat talk
.\target\release\dreams.exe chat serve --port 8787
# Loopback only without auth:
.\target\release\dreams.exe chat serve --no-auth --port 8787
# LAN exposure (always requires token auth):
.\target\release\dreams.exe chat serve --lan --port 8787
```

**Bash / Zsh:**
```sh
./target/release/dreams chat talk
./target/release/dreams chat serve --port 8787
# Loopback only without auth:
./target/release/dreams chat serve --no-auth --port 8787
# LAN exposure (always requires token auth):
./target/release/dreams chat serve --lan --port 8787
```

### Tool-Using Agent (`read`, `memory`, `compute` by default; `--grant all` for `write`/`net`/`exec`)

**PowerShell:**
```powershell
.\target\release\dreams.exe agent run "what is 17 * 23?"
.\target\release\dreams.exe agent run --grant all "your task"
```

**Bash / Zsh:**
```sh
./target/release/dreams agent run "what is 17 * 23?"
./target/release/dreams agent run --grant all "your task"
```

### Cactus Multimodal (Needle, Mirage Vision, Whistle Voice)

**PowerShell:**
```powershell
.\target\release\dreams.exe cactus status
.\target\release\dreams.exe vision path\to\image.png
.\target\release\dreams.exe voice path\to\audio.wav
```

**Bash / Zsh:**
```sh
./target/release/dreams cactus status
./target/release/dreams vision path/to/image.png
./target/release/dreams voice path/to/audio.wav
```

---

## 7. Verification

**PowerShell / Bash:**
```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
```
