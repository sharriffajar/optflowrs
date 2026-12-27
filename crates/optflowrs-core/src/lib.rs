//! Core pure-Rust engine for `optflowrs`.
//! Targets FFmpeg surface: `libavfilter/vf_minterpolate.c, motion_estimation.c`.

#![forbid(unsafe_code)]

pub mod error;
pub mod frame;
pub mod gpu;
pub mod mci;
pub mod me;
pub mod metrics;
pub mod pyramid;
pub mod scd;

pub use error::{Error, Result};
pub use frame::{validate_plane, PlaneU8};
pub use gpu::{
    plan_dispatch, ComputeWorkgroupSize, GpuBackend, MciDispatchDesc, MotionEstDispatchDesc,
    OptflowDispatchPlan, PyramidStageDesc,
};
pub use mci::{
    interpolate_frame_u8, InterpolateStats, MciConfig, MciMode, OptflowContext, ScdFallback,
};
pub use me::{
    block_cost, block_sad, block_satd, estimate_motion_field, CostMetric, MeConfig, MotionField,
    MotionVector,
};
pub use metrics::{copy_plane_u8, linear_blend_u8, mse_u8, psnr_u8};
pub use pyramid::{downsample_2x, Pyramid, PyramidLevel};
pub use scd::{compute_scene_score, ScdConfig, ScdResult};

/// Crate version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// FFmpeg rewrite map node ID.
pub const MAP_ID: &str = "flt-optflow";

#[cfg(test)]
mod tests {
    use super::*;

    fn make_textured_pattern(width: usize, height: usize, ox: isize, oy: isize) -> Vec<u8> {
        let mut out = vec![0u8; width * height];
        for y in 0..height {
            for x in 0..width {
                let wx = (x as isize - ox) as f32;
                let wy = (y as isize - oy) as f32;
                let v = 128.0
                    + 55.0 * (wx * 0.11).sin()
                    + 45.0 * (wy * 0.13).cos()
                    + 25.0 * ((wx + wy) * 0.07).sin();
                out[y * width + x] = v.clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    #[test]
    fn metadata_present() {
        assert!(!VERSION.is_empty());
        assert_eq!(MAP_ID, "flt-optflow");
    }

    #[test]
    fn motion_estimation_recovers_translation() {
        let (w, h) = (128, 96);
        let prev = make_textured_pattern(w, h, 0, 0);
        let curr = make_textured_pattern(w, h, 4, 2);

        let p = PlaneU8::new(&prev, w, h, w).unwrap();
        let c = PlaneU8::new(&curr, w, h, w).unwrap();
        let field = estimate_motion_field(p, c, MeConfig::default()).unwrap();

        // Check interior blocks match the (+4, +2) shift accurately.
        let mut exact = 0usize;
        let mut total = 0usize;
        for by in 1..field.rows - 1 {
            for bx in 1..field.cols - 1 {
                let mv = field.get(bx, by);
                if (mv.dx - 4).abs() <= 1 && (mv.dy - 2).abs() <= 1 {
                    exact += 1;
                }
                total += 1;
            }
        }
        assert!(exact * 100 / total >= 90, "exact={exact}/{total}");
    }

    #[test]
    fn satd_metric_runs_and_matches_translation() {
        let (w, h) = (96, 64);
        let prev = make_textured_pattern(w, h, 0, 0);
        let curr = make_textured_pattern(w, h, 2, -2);
        let p = PlaneU8::new(&prev, w, h, w).unwrap();
        let c = PlaneU8::new(&curr, w, h, w).unwrap();
        let cfg = MeConfig {
            cost_metric: CostMetric::Satd,
            ..MeConfig::default()
        };
        let field = estimate_motion_field(p, c, cfg).unwrap();
        let mid = field.get(field.cols / 2, field.rows / 2);
        assert!((mid.dx - 2).abs() <= 1 && (mid.dy + 2).abs() <= 1, "got {mid:?}");
    }

    #[test]
    fn mci_beats_linear_blend_on_translation() {
        let (w, h) = (160, 96);
        let prev = make_textured_pattern(w, h, 0, 0);
        let gt = make_textured_pattern(w, h, 3, 2);
        let curr = make_textured_pattern(w, h, 6, 4);

        let p = PlaneU8::new(&prev, w, h, w).unwrap();
        let g = PlaneU8::new(&gt, w, h, w).unwrap();
        let c = PlaneU8::new(&curr, w, h, w).unwrap();

        let mut blend = vec![0u8; w * h];
        let mut mci = vec![0u8; w * h];

        linear_blend_u8(p, c, 0.5, &mut blend, w);
        let stats = interpolate_frame_u8(p, c, 0.5, MciConfig::default(), &mut mci, w).unwrap();

        let psnr_blend = psnr_u8(PlaneU8::new(&blend, w, h, w).unwrap(), g);
        let psnr_mci = psnr_u8(PlaneU8::new(&mci, w, h, w).unwrap(), g);
        assert!(!stats.used_scd_fallback);
        assert!(
            psnr_mci > psnr_blend + 8.0,
            "mci={psnr_mci:.2} dB, blend={psnr_blend:.2} dB"
        );
    }

    #[test]
    fn scd_detects_hard_cut_and_prevents_ghosting() {
        let (w, h) = (128, 96);
        let dark = vec![16u8; w * h];
        let bright = vec![240u8; w * h];

        let p = PlaneU8::new(&dark, w, h, w).unwrap();
        let c = PlaneU8::new(&bright, w, h, w).unwrap();
        let scd = compute_scene_score(p, c, ScdConfig::default()).unwrap();
        assert!(scd.is_scene_change, "expected cut, got {scd:?}");

        let mut out = vec![0u8; w * h];
        let stats = interpolate_frame_u8(p, c, 0.25, MciConfig::default(), &mut out, w).unwrap();
        assert!(stats.used_scd_fallback);
        assert!(out.iter().all(|&v| v == 16));

        let stats = interpolate_frame_u8(p, c, 0.75, MciConfig::default(), &mut out, w).unwrap();
        assert!(stats.used_scd_fallback);
        assert!(out.iter().all(|&v| v == 240));
    }

    #[test]
    fn gpu_dispatch_plan_is_valid() {
        let plan = plan_dispatch(1280, 720, 8, 3, 4, true, 0.5, 28);
        assert_eq!(plan.pyramid_stages.len(), 2);
        assert_eq!(plan.motion_stages.len(), 3);
        assert_eq!(plan.mci_stage.workgroups, [80, 45, 1]);
    }
}
