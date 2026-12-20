# Architecture & Migration Notes

Dreams.AI has been unified into a pure-Rust Cargo workspace (`crates/`).

## Completed Rust Unification
- **Removed legacy runtimes**: Removed `python/`, `studio/` (TypeScript/Node), `tools/*.py`, `scripts/*.sh`, and `crates/dreams/src/bridge.rs`.
- **Ported subsystems**:
  - `omnivore` / `devour` -> `crates/dreams-omnivore` (plus universal 3D/photo/video/audio/binary digestor & `"turns"` dialogue normalization)
  - `forge`, `selfmod`, `evolved`, `stream`, `forage`, `organism`, `doctor`, `report` -> `crates/dreams-forge`
  - `grow` & `preference` (DPO) -> `crates/dreams-core`
  - `studio` web UI & proxy -> embedded in `crates/dreams-chat::serve` (upgraded with Chat, Agents & Tools, Cactus Voice & Vision, and Devour & Metrics tabs)
  - `voice`, `vision`, `needle` -> wired to Cactus via `crates/dreams-cactus` (`libcactus.dll`, `whistle.cact`, `mirage.cact`, `needle3.cact`)
- **Removed artificial gates**: Removed `tiny`/`small`/`medium`/`large` preset restrictions, upper parameter/layer/vocab/batch caps, and hardware/device-spec checks; only explicit workspace storage budgets (such as 5 GiB in `D:\Isolation`) are enforced.
