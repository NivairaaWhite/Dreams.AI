# Pure-Rust Workspace Status

All 7 crates under `crates/` build and pass `cargo test --workspace --release`:
- `dreams-core` (40 unit tests + 8 golden tests)
- `dreams-agent` (37 unit tests + 8 golden tests)
- `dreams-chat` (15 unit tests)
- `dreams-forge` (6 unit tests)
- `dreams-cactus` (3 unit tests; verified live with `libcactus.dll`, `whistle.cact`, `mirage.cact`, `needle3.cact`)
- `dreams-omnivore` (2 unit tests: nested archive deduplication + universal 3D/image/binary digestion)
- `dreams` CLI binary (`target/release/dreams`)

See `README.md` for commands, Cactus weight wiring, and Rust Studio UI routes.
