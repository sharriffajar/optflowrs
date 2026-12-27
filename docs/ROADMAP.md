# optflowrs Roadmap

Target FFmpeg node: `flt-optflow` (`libavfilter/vf_minterpolate.c, motion_estimation.c`).
Goal: Single-threaded CPU bottlenecks in minterpolate ME/MCI pipelines.

## Phases

- [x] **Phase 0:** Hierarchical pyramid block matching (SAD/SATD, diamond search)
- [x] **Phase 1:** Bidirectional motion-compensated interpolation (MCI) with occlusion mask
- [x] **Phase 2:** Scene-change detection (SCD) fallback and artifact blending
- [x] **Phase 3a:** GPU-ready `wgpu` dispatch descriptors + zero-dependency WASM motion-vector & slow-mo visualizer
- [x] **Phase 3b (CPU Perf):** Real corpus validation (`rustren-showreel.mp4`, `lavfi` sources, synthetic zoom/fast-pan/occlusion) + pure-Rust optimization pass (360p 25.01 -> 57.45 FPS, 720p 6.84 -> 16.15 FPS)
- [ ] **Phase 3c:** `wgpu` WGSL compute shader backend
- [ ] **Release v0.1.0:** Differential parity green, WASM studio demo built, showcase page published on `nvm.web.id/optflowrs/`.
