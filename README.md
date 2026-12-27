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

## Real Corpus & Optimization Results (v0.1.0)

Measured via `cargo run --release -p optflowrs-diff-test` (320x180 midpoint `t = 0.5` interpolation vs exact ground truth):

| Clip | Linear Blend | `optflowrs` MCI | FFmpeg `minterpolate` | Gain vs Blend | Delta vs FFmpeg |
| --- | ---: | ---: | ---: | ---: | ---: |
| `syn_pan` | 27.02 dB | 45.14 dB | 38.07 dB | +18.13 dB | +7.08 dB |
| `syn_fast_pan` | 20.83 dB | 32.51 dB | 17.03 dB | +11.68 dB | +15.47 dB |
| `syn_zoom` | 27.17 dB | 39.29 dB | 36.36 dB | +12.11 dB | +2.92 dB |
| `syn_occlusion` | 29.90 dB | 46.31 dB | 44.21 dB | +16.41 dB | +2.10 dB |
| `lavfi_mandelbrot` | 32.48 dB | 32.34 dB | 32.48 dB | -0.14 dB | -0.14 dB |
| `lavfi_testsrc2` | 27.05 dB | 28.70 dB | 28.72 dB | +1.65 dB | -0.02 dB |
| `lavfi_life` | 8.37 dB | 7.77 dB | 6.63 dB | -0.61 dB | +1.14 dB |
| `real_t1s` (`rustren-showreel.mp4`) | 49.15 dB | 49.20 dB | 49.15 dB | +0.05 dB | +0.05 dB |
| `real_t3s` (`rustren-showreel.mp4`) | 57.73 dB | 57.38 dB | 57.73 dB | -0.35 dB | -0.35 dB |
| `real_t6s` (`rustren-showreel.mp4`) | 45.55 dB | 52.14 dB | 46.60 dB | +6.59 dB | +5.55 dB |
| `real_t9s` (`rustren-showreel.mp4`) | 46.11 dB | 50.56 dB | 47.15 dB | +4.44 dB | +3.41 dB |

Pure-Rust optimization pass (zero-allocation ping-pong pyramid buffers, early-exit row-slice SAD, `chunks_exact(2)` 2x downsampling, block-level MV loading + interior bilinear fast path), preserving bit-exact PSNR and SCD accuracy:

| Resolution | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| 360p (640x360) | 25.01 FPS (39.99 ms) | 57.45 FPS (17.41 ms) | 2.30x |
| 720p (1280x720) | 6.84 FPS (146.28 ms) | 16.15 FPS (61.90 ms) | 2.36x |
