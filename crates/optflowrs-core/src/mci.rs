//! Bidirectional motion-compensated frame interpolation (MCI) with occlusion blending.

use crate::error::{Error, Result};
use crate::frame::{validate_plane, PlaneU8};
use crate::me::{estimate_motion_with_pyramids, MeConfig, MotionField};
use crate::metrics::{copy_plane_u8, linear_blend_u8};
use crate::pyramid::Pyramid;
use crate::scd::{compute_scene_score, ScdConfig, ScdResult};

/// Interpolation strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MciMode {
    /// Exact temporal linear blend `(1 - t) * prev + t * curr`.
    LinearBlend,
    /// Bidirectional motion-compensated interpolation with occlusion handling.
    #[default]
    Mci,
}

/// Fallback behavior when a scene change is detected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScdFallback {
    /// Pick nearest frame (`prev` for `t < 0.5`, else `curr`) to prevent ghosting across cuts.
    #[default]
    Nearest,
    /// Blend linearly across the cut.
    LinearBlend,
}

/// Configuration for motion-compensated frame interpolation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MciConfig {
    /// Motion estimation configuration.
    pub me: MeConfig,
    /// Scene-change detection configuration.
    pub scd: ScdConfig,
    /// Interpolation mode (`Mci` or `LinearBlend`).
    pub mode: MciMode,
    /// Fallback used when `scd.is_scene_change` is true.
    pub scd_fallback: ScdFallback,
    /// Photometric consistency residual threshold (in `[0, 255]`) for occlusion blending.
    pub occlusion_threshold: f32,
}

impl Default for MciConfig {
    fn default() -> Self {
        Self {
            me: MeConfig::default(),
            scd: ScdConfig::default(),
            mode: MciMode::Mci,
            scd_fallback: ScdFallback::Nearest,
            occlusion_threshold: 28.0,
        }
    }
}

/// Diagnostic summary returned from an interpolation call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterpolateStats {
    /// Scene-change detection result for the frame pair.
    pub scd: ScdResult,
    /// Whether scene-change fallback was triggered.
    pub used_scd_fallback: bool,
    /// Fraction of pixels blended toward linear blend due to occlusion/low confidence.
    pub occluded_ratio: f32,
}

/// Reusable scratch state for zero-steady-state-allocation optical flow & MCI.
#[derive(Clone, Debug, Default)]
pub struct OptflowContext {
    pub(crate) prev_pyr: Pyramid,
    pub(crate) curr_pyr: Pyramid,
    pub(crate) mv_fwd: MotionField,
    pub(crate) mv_bwd: MotionField,
    pub(crate) scratch_mv: MotionField,
}

impl OptflowContext {
    /// Creates a new reusable optical flow context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Estimates the forward motion field (`prev -> curr`) reusing internal buffers.
    pub fn estimate_motion(
        &mut self,
        prev: PlaneU8<'_>,
        curr: PlaneU8<'_>,
        config: MeConfig,
    ) -> Result<&MotionField> {
        config.validate()?;
        if prev.width != curr.width || prev.height != curr.height {
            return Err(Error::InvalidDimensions {
                width: curr.width,
                height: curr.height,
                stride: curr.stride,
            });
        }
        self.prev_pyr.rebuild(prev, config.pyramid_levels);
        self.curr_pyr.rebuild(curr, config.pyramid_levels);
        estimate_motion_with_pyramids(
            &self.prev_pyr,
            &self.curr_pyr,
            config,
            &mut self.mv_fwd,
            &mut self.scratch_mv,
        );
        Ok(&self.mv_fwd)
    }

    /// Interpolates an intermediate frame at phase `t` in `[0.0, 1.0]`.
    pub fn interpolate_u8(
        &mut self,
        prev: PlaneU8<'_>,
        curr: PlaneU8<'_>,
        t: f32,
        config: MciConfig,
        out: &mut [u8],
        out_stride: usize,
    ) -> Result<InterpolateStats> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(Error::InvalidPhase);
        }
        if prev.width != curr.width || prev.height != curr.height {
            return Err(Error::InvalidDimensions {
                width: curr.width,
                height: curr.height,
                stride: curr.stride,
            });
        }
        validate_plane(out.len(), prev.width, prev.height, out_stride)?;
        config.me.validate()?;

        let scd = compute_scene_score(prev, curr, config.scd)?;

        if t <= 0.0 {
            copy_plane_u8(prev, out, out_stride);
            return Ok(InterpolateStats {
                scd,
                used_scd_fallback: false,
                occluded_ratio: 0.0,
            });
        }
        if t >= 1.0 {
            copy_plane_u8(curr, out, out_stride);
            return Ok(InterpolateStats {
                scd,
                used_scd_fallback: false,
                occluded_ratio: 0.0,
            });
        }

        if config.mode == MciMode::LinearBlend {
            linear_blend_u8(prev, curr, t, out, out_stride);
            return Ok(InterpolateStats {
                scd,
                used_scd_fallback: false,
                occluded_ratio: 0.0,
            });
        }

        if scd.is_scene_change {
            match config.scd_fallback {
                ScdFallback::Nearest => {
                    if t < 0.5 {
                        copy_plane_u8(prev, out, out_stride);
                    } else {
                        copy_plane_u8(curr, out, out_stride);
                    }
                }
                ScdFallback::LinearBlend => {
                    linear_blend_u8(prev, curr, t, out, out_stride);
                }
            }
            return Ok(InterpolateStats {
                scd,
                used_scd_fallback: true,
                occluded_ratio: 0.0,
            });
        }

        self.prev_pyr.rebuild(prev, config.me.pyramid_levels);
        self.curr_pyr.rebuild(curr, config.me.pyramid_levels);

        estimate_motion_with_pyramids(
            &self.prev_pyr,
            &self.curr_pyr,
            config.me,
            &mut self.mv_fwd,
            &mut self.scratch_mv,
        );
        estimate_motion_with_pyramids(
            &self.curr_pyr,
            &self.prev_pyr,
            config.me,
            &mut self.mv_bwd,
            &mut self.scratch_mv,
        );

        let occ_ratio = synthesize_bidirectional(
            prev,
            curr,
            &self.mv_fwd,
            &self.mv_bwd,
            t,
            config.occlusion_threshold,
            out,
            out_stride,
        );

        Ok(InterpolateStats {
            scd,
            used_scd_fallback: false,
            occluded_ratio: occ_ratio,
        })
    }

    /// Returns the most recently estimated forward motion field.
    pub fn last_forward_field(&self) -> &MotionField {
        &self.mv_fwd
    }

    /// Returns the most recently estimated backward motion field.
    pub fn last_backward_field(&self) -> &MotionField {
        &self.mv_bwd
    }
}

/// Synthesizes an intermediate frame using bidirectional warped candidate selection
/// and smooth occlusion blending toward linear blend when photometric consistency is low.
#[allow(clippy::too_many_arguments)]
fn synthesize_bidirectional(
    prev: PlaneU8<'_>,
    curr: PlaneU8<'_>,
    mv_fwd: &MotionField,
    mv_bwd: &MotionField,
    t: f32,
    occlusion_threshold: f32,
    out: &mut [u8],
    out_stride: usize,
) -> f32 {
    let w_curr = t;
    let w_prev = 1.0 - t;
    let occ_thresh = occlusion_threshold.max(1.0);
    let occ_range = (occ_thresh * 2.0).max(1.0);
    let mut occluded_pixels: u64 = 0;

    for y in 0..prev.height {
        let fy = y as f32;
        let prow = &prev.data[y * prev.stride..y * prev.stride + prev.width];
        let crow = &curr.data[y * curr.stride..y * curr.stride + curr.width];
        let orow = &mut out[y * out_stride..y * out_stride + prev.width];

        for x in 0..prev.width {
            let fx = x as f32;
            let fmv = mv_fwd.vector_at_pixel(x, y);
            let bmv = mv_bwd.vector_at_pixel(x, y);

            // Candidate 1: forward MV (prev -> curr).
            let fdx = fmv.dx as f32;
            let fdy = fmv.dy as f32;
            let pf_prev = prev.sample_bilinear(fx - w_curr * fdx, fy - w_curr * fdy);
            let pf_curr = curr.sample_bilinear(fx + w_prev * fdx, fy + w_prev * fdy);
            let err_f = (pf_prev - pf_curr).abs();
            let val_f = w_prev * pf_prev + w_curr * pf_curr;

            // Candidate 2: backward MV (curr -> prev).
            let bdx = bmv.dx as f32;
            let bdy = bmv.dy as f32;
            let pb_prev = prev.sample_bilinear(fx + w_curr * bdx, fy + w_curr * bdy);
            let pb_curr = curr.sample_bilinear(fx - w_prev * bdx, fy - w_prev * bdy);
            let err_b = (pb_prev - pb_curr).abs();
            let val_b = w_prev * pb_prev + w_curr * pb_curr;

            // Choose the more photometrically consistent candidate; average smoothly when close.
            let (mc_val, best_err) = if (err_f - err_b).abs() < 4.0 {
                (0.5 * (val_f + val_b), 0.5 * (err_f + err_b))
            } else if err_f < err_b {
                (val_f, err_f)
            } else {
                (val_b, err_b)
            };

            let final_val = if best_err > occ_thresh {
                occluded_pixels += 1;
                let blend_alpha = ((best_err - occ_thresh) / occ_range).clamp(0.0, 1.0);
                let lin = w_prev * prow[x] as f32 + w_curr * crow[x] as f32;
                mc_val + (lin - mc_val) * blend_alpha
            } else {
                mc_val
            };

            orow[x] = (final_val + 0.5).clamp(0.0, 255.0) as u8;
        }
    }

    let total = (prev.width * prev.height) as f32;
    if total > 0.0 {
        occluded_pixels as f32 / total
    } else {
        0.0
    }
}

/// One-shot convenience wrapper around [`OptflowContext::interpolate_u8`].
pub fn interpolate_frame_u8(
    prev: PlaneU8<'_>,
    curr: PlaneU8<'_>,
    t: f32,
    config: MciConfig,
    out: &mut [u8],
    out_stride: usize,
) -> Result<InterpolateStats> {
    let mut ctx = OptflowContext::new();
    ctx.interpolate_u8(prev, curr, t, config, out, out_stride)
}
