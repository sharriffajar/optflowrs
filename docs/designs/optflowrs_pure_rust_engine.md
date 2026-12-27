# Design: optflowrs

## 1. Objective

Pure-Rust and wgpu optical flow and motion-compensated frame interpolation engine replacing slow CPU-bound FFmpeg minterpolate workflows.

Target surface: `libavfilter/vf_minterpolate.c, motion_estimation.c` (FFmpeg map node `flt-optflow`).

## 2. What It Eliminates

Single-threaded CPU bottlenecks in minterpolate ME/MCI pipelines.

## 3. Architecture

4-crate workspace matching NVM Lab drop-in conventions:

1. `optflowrs-core`: pure-Rust engine with `#![forbid(unsafe_code)]`.
2. `optflowrs`: idiomatic safe Rust facade crate.
3. `optflowrs-capi`: quarantined C ABI layer exporting locked `liboptflowrs.so.0` symbols with `catch_unwind`.
4. `optflowrs-diff-test`: differential parity & throughput benchmark runner against system reference binaries/libraries.

## 4. Verification Criteria

- Unit tests green across all crates.
- Zero `unsafe` outside `optflowrs-capi`.
- Differential parity verified against system FFmpeg / C library.
- Clean `DT_NEEDED` without unnecessary C++ or OpenMP runtime libraries.
