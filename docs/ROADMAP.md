# optflowrs Roadmap

Target FFmpeg node: `flt-optflow` (`libavfilter/vf_minterpolate.c, motion_estimation.c`).
Goal: Single-threaded CPU bottlenecks in minterpolate ME/MCI pipelines.

## Phases

- [ ] **Phase 0:** Hierarchical pyramid block matching (SAD/SATD, EPZS/diamond search)
- [ ] **Phase 1:** Bidirectional motion-compensated interpolation (MCI) with occlusion mask
- [ ] **Phase 2:** Scene-change detection (SCD) fallback and artifact blending
- [ ] **Phase 3:** wgpu compute shaders + WASM motion-vector & slow-mo visualizer
- [ ] **Release v0.1.0:** Differential parity green, WASM studio demo built, showcase page published on `nvm.web.id/optflowrs/`.
