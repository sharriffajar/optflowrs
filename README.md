# optflowrs

**Pure-Rust & wgpu Optical Flow & Frame Interpolation (minterpolate)**

Pure-Rust optical flow and bidirectional motion-compensated frame interpolation engine replacing slow CPU-bound FFmpeg `minterpolate` workflows.

- **FFmpeg Map Target:** `flt-optflow` (`libavfilter/vf_minterpolate.c, motion_estimation.c`)
- **Target SONAME:** `liboptflowrs.so.0`
- **Design Doc:** [docs/designs/optflowrs_pure_rust_engine.md](docs/designs/optflowrs_pure_rust_engine.md)
- **Roadmap:** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Locked ABI Symbols:** [docs/abi_symbols_lock.txt](docs/abi_symbols_lock.txt)
- **License:** Dual-licensed under MIT or Apache-2.0.

## Workspace Structure

- **`crates/optflowrs`**: Public safe Rust facade crate (`#![forbid(unsafe_code)]`).
- **`crates/optflowrs-core`**: Pure-Rust core engine (`#![forbid(unsafe_code)]`, zero external crates). Includes:
  - Hierarchical 2x pyramid block matching with SAD/SATD cost and LDSP/SDSP diamond search.
  - Bidirectional motion-compensated frame interpolation (MCI) with occlusion/confidence blending and exact linear blend fallback.
  - Scene-change detection (SCD) combining normalized SAD delta and 32-bin histogram L1 distance.
  - GPU-ready compute dispatch descriptors (`plan_dispatch`) for future `wgpu` shader execution.
- **`crates/optflowrs-capi`**: C ABI layer (`cdylib` + `rlib`, SONAME `liboptflowrs.so.0`). All `unsafe` code is isolated here with `catch_unwind` and null-pointer guards.
- **`crates/optflowrs-diff-test`**: Synthetic moving-object and panning benchmark harness comparing MCI vs linear blend vs FFmpeg `minterpolate=mi_mode=mci`.
- **`crates/optflowrs-web`** & **`web/`**: Zero-dependency `wasm32-unknown-unknown` motion-vector and slow-mo interpolation visualizer.

## Exported C ABI Symbols

- `optflowrs_version`
- `optflowrs_context_create`
- `optflowrs_context_free`
- `optflowrs_estimate_mv_u8`
- `optflowrs_interpolate_u8`
- `optflowrs_scene_score_u8`

## Quick Start

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p optflowrs-diff-test
```

## Build Shared Library & WASM Studio

```bash
cargo build --release -p optflowrs-capi
cargo build --release --target wasm32-unknown-unknown -p optflowrs-web
cp target/wasm32-unknown-unknown/release/optflowrs_web.wasm web/optflowrs_web.wasm
```
