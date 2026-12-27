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
    pub(crate) scratch_a: MotionField,
    pub(crate) scratch_b: MotionField,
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
            &mut self.scratch_a,
            &mut self.scratch_b,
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
            &mut self.scratch_a,
            &mut self.scratch_b,
        );
        estimate_motion_with_pyramids(
            &self.curr_pyr,
            &self.prev_pyr,
            config.me,
            &mut self.mv_bwd,
            &mut self.scratch_a,
            &mut self.scratch_b,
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
///
/// Iterates block-by-block so motion vectors are loaded once per block with zero per-pixel
/// integer divisions, and uses fast interior bilinear sampling when warped coordinates
/// are strictly inside the frame.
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
    let inv_occ_range = 1.0 / occ_range;
    let mut occluded_pixels: u64 = 0;

    let bs = mv_fwd.block_size;
    let cols = mv_fwd.cols;
    let rows = mv_fwd.rows;
    let width = prev.width;
    let height = prev.height;
    let max_in_x = width.saturating_sub(1) as f32;
    let max_in_y = height.saturating_sub(1) as f32;

    for by in 0..rows {
        let y0 = by * bs;
        let y1 = (y0 + bs).min(height);
        let mv_row_off = by * cols;

        for bx in 0..cols {
            let x0 = bx * bs;
            let x1 = (x0 + bs).min(width);
            let fmv = mv_fwd.vectors[mv_row_off + bx];
            let bmv = mv_bwd.vectors[mv_row_off + bx];

            let fdx = fmv.dx as f32;
            let fdy = fmv.dy as f32;
            let bdx = bmv.dx as f32;
            let bdy = bmv.dy as f32;

            let fp_ox = -w_curr * fdx;
            let fp_oy = -w_curr * fdy;
            let fc_ox = w_prev * fdx;
            let fc_oy = w_prev * fdy;

            let bp_ox = w_curr * bdx;
            let bp_oy = w_curr * bdy;
            let bc_ox = -w_prev * bdx;
            let bc_oy = -w_prev * bdy;

            let fx0 = x0 as f32;
            let fx1 = (x1 - 1) as f32;
            let fy0 = y0 as f32;
            let fy1 = (y1 - 1) as f32;

            let block_interior = fx0 + fp_ox >= 0.0
                && fx1 + fp_ox < max_in_x
                && fy0 + fp_oy >= 0.0
                && fy1 + fp_oy < max_in_y
                && fx0 + fc_ox >= 0.0
                && fx1 + fc_ox < max_in_x
                && fy0 + fc_oy >= 0.0
                && fy1 + fc_oy < max_in_y
                && fx0 + bp_ox >= 0.0
                && fx1 + bp_ox < max_in_x
                && fy0 + bp_oy >= 0.0
                && fy1 + bp_oy < max_in_y
                && fx0 + bc_ox >= 0.0
                && fx1 + bc_ox < max_in_x
                && fy0 + bc_oy >= 0.0
                && fy1 + bc_oy < max_in_y;

            if block_interior {
                for y in y0..y1 {
                    let fy = y as f32;
                    let prow = &prev.data[y * prev.stride + x0..y * prev.stride + x1];
                    let crow = &curr.data[y * curr.stride + x0..y * curr.stride + x1];
                    let orow = &mut out[y * out_stride + x0..y * out_stride + x1];

                    for i in 0..(x1 - x0) {
                        let fx = (x0 + i) as f32;
                        let pf_prev = prev.sample_bilinear_interior(fx + fp_ox, fy + fp_oy);
                        let pf_curr = curr.sample_bilinear_interior(fx + fc_ox, fy + fc_oy);
                        let err_f = (pf_prev - pf_curr).abs();
                        let val_f = w_prev * pf_prev + w_curr * pf_curr;

                        let pb_prev = prev.sample_bilinear_interior(fx + bp_ox, fy + bp_oy);
                        let pb_curr = curr.sample_bilinear_interior(fx + bc_ox, fy + bc_oy);
                        let err_b = (pb_prev - pb_curr).abs();
                        let val_b = w_prev * pb_prev + w_curr * pb_curr;

                        let (mc_val, best_err) = if (err_f - err_b).abs() < 4.0 {
                            (0.5 * (val_f + val_b), 0.5 * (err_f + err_b))
                        } else if err_f < err_b {
                            (val_f, err_f)
                        } else {
                            (val_b, err_b)
                        };

                        let final_val = if best_err > occ_thresh {
                            occluded_pixels += 1;
                            let blend_alpha = ((best_err - occ_thresh) * inv_occ_range).clamp(0.0, 1.0);
                            let lin = w_prev * prow[i] as f32 + w_curr * crow[i] as f32;
                            mc_val + (lin - mc_val) * blend_alpha
                        } else {
                            mc_val
                        };

                        orow[i] = (final_val + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            } else {
                for y in y0..y1 {
                    let fy = y as f32;
                    let prow = &prev.data[y * prev.stride + x0..y * prev.stride + x1];
                    let crow = &curr.data[y * curr.stride + x0..y * curr.stride + x1];
                    let orow = &mut out[y * out_stride + x0..y * out_stride + x1];

                    for i in 0..(x1 - x0) {
                        let fx = (x0 + i) as f32;
                        let pf_prev = prev.sample_bilinear(fx + fp_ox, fy + fp_oy);
                        let pf_curr = curr.sample_bilinear(fx + fc_ox, fy + fc_oy);
                        let err_f = (pf_prev - pf_curr).abs();
                        let val_f = w_prev * pf_prev + w_curr * pf_curr;

                        let pb_prev = prev.sample_bilinear(fx + bp_ox, fy + bp_oy);
                        let pb_curr = curr.sample_bilinear(fx + bc_ox, fy + bc_oy);
                        let err_b = (pb_prev - pb_curr).abs();
                        let val_b = w_prev * pb_prev + w_curr * pb_curr;

                        let (mc_val, best_err) = if (err_f - err_b).abs() < 4.0 {
                            (0.5 * (val_f + val_b), 0.5 * (err_f + err_b))
                        } else if err_f < err_b {
                            (val_f, err_f)
                        } else {
                            (val_b, err_b)
                        };

                        let final_val = if best_err > occ_thresh {
                            occluded_pixels += 1;
                            let blend_alpha = ((best_err - occ_thresh) * inv_occ_range).clamp(0.0, 1.0);
                            let lin = w_prev * prow[i] as f32 + w_curr * crow[i] as f32;
                            mc_val + (lin - mc_val) * blend_alpha
                        } else {
                            mc_val
                        };

                        orow[i] = (final_val + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    let total = (width * height) as f32;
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
