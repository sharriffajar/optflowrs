# optflowrs

**Pure-Rust & wgpu Optical Flow & Frame Interpolation (minterpolate)**

Pure-Rust and wgpu optical flow and motion-compensated frame interpolation engine replacing slow CPU-bound FFmpeg minterpolate workflows.

- **FFmpeg Map Target:** `flt-optflow` (`libavfilter/vf_minterpolate.c, motion_estimation.c`)
- **Target SONAME:** `liboptflowrs.so.0`
- **Design Doc:** [docs/designs/optflowrs_pure_rust_engine.md](docs/designs/optflowrs_pure_rust_engine.md)
- **Roadmap:** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Locked ABI Symbols:** [docs/abi_symbols_lock.txt](docs/abi_symbols_lock.txt)
- **License:** Dual-licensed under MIT or Apache-2.0.

## Workspace Structure

- **`crates/optflowrs`**: Public facade crate (`#![forbid(unsafe_code)]`).
- **`crates/optflowrs-core`**: Pure-Rust core engine (`#![forbid(unsafe_code)]`).
- **`crates/optflowrs-capi`**: C ABI layer (`cdylib` + `rlib`, target SONAME `liboptflowrs.so.0`). All `unsafe` code is isolated here with `catch_unwind` and null-pointer guards.
- **`crates/optflowrs-diff-test`**: Dev-only differential parity and benchmark harness.

## Quick Check

```bash
cargo test --workspace
```
