#!/usr/bin/env sh
# Everything that can be checked, in order of cost. Run from the repository root.
set -e
echo "== 1. algorithm-level checks against the original Python (need numpy only)"
python3 tools/pretok_mirror.py
python3 tools/npz_mirror.py
python3 tools/backward_mirror.py
[ -n "$DREAMS_ORIGINAL" ] && PYTHONPATH="$DREAMS_ORIGINAL" python3 tools/logic_mirror.py   # needs the original Python tree: DREAMS_ORIGINAL=/path/to/dreams
echo "== 2. structural check of the Rust sources (no compiler needed)"
python3 tools/check_rust_syntax.py crates
echo "== 3. the real thing"
cargo build --workspace --release
cargo test --workspace --release
