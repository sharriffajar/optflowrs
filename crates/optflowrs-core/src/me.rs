//! Hierarchical pyramid block matching with SAD/SATD cost and diamond search.

use crate::error::{Error, Result};
use crate::frame::PlaneU8;
use crate::pyramid::Pyramid;

/// Block matching error metric.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CostMetric {
    /// Sum of absolute differences (fastest, strong default).
    #[default]
    Sad,
    /// Sum of absolute transformed differences (4x4 Hadamard transform).
    Satd,
}

/// Configuration for hierarchical motion estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeConfig {
    /// Macroblock size in pixels (4, 8, or 16).
    pub block_size: usize,
    /// Maximum number of 2x pyramid levels.
    pub pyramid_levels: usize,
    /// Initial coarse search radius (in pixels at the coarsest pyramid level).
    pub search_radius: i16,
    /// Maximum diamond search iterations per level.
    pub diamond_iters: usize,
    /// Error metric used to score candidate motion vectors.
    pub cost_metric: CostMetric,
}

impl Default for MeConfig {
    fn default() -> Self {
        Self {
            block_size: 8,
            pyramid_levels: 3,
            search_radius: 4,
            diamond_iters: 8,
            cost_metric: CostMetric::Sad,
        }
    }
}

impl MeConfig {
    /// Validates configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.block_size, 4 | 8 | 16) {
            return Err(Error::InvalidParameter {
                name: "block_size",
                message: "must be 4, 8, or 16",
            });
        }
        if self.pyramid_levels == 0 || self.pyramid_levels > 8 {
            return Err(Error::InvalidParameter {
                name: "pyramid_levels",
                message: "must be in 1..=8",
            });
        }
        if self.search_radius < 0 || self.search_radius > 64 {
            return Err(Error::InvalidParameter {
                name: "search_radius",
                message: "must be in 0..=64",
            });
        }
        Ok(())
    }
}

/// Per-block motion vector in full-pixel units (`dst = src + (dx, dy)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MotionVector {
    /// Horizontal displacement in pixels.
    pub dx: i16,
    /// Vertical displacement in pixels.
    pub dy: i16,
    /// Block matching cost (SAD or SATD) at the selected vector.
    pub cost: u32,
}

/// Grid of block motion vectors covering a frame.
#[derive(Clone, Debug, Default)]
pub struct MotionField {
    pub width: usize,
    pub height: usize,
    pub block_size: usize,
    pub cols: usize,
    pub rows: usize,
    pub vectors: Vec<MotionVector>,
}

impl MotionField {
    /// Returns the motion vector for block `(bx, by)`.
    #[inline]
    pub fn get(&self, bx: usize, by: usize) -> MotionVector {
        self.vectors[by * self.cols + bx]
    }

    /// Returns the motion vector covering pixel `(x, y)`.
    #[inline]
    pub fn vector_at_pixel(&self, x: usize, y: usize) -> MotionVector {
        let bx = (x / self.block_size).min(self.cols - 1);
        let by = (y / self.block_size).min(self.rows - 1);
        self.vectors[by * self.cols + bx]
    }

    /// Prepares the field for the given dimensions, reusing allocation.
    pub fn resize(&mut self, width: usize, height: usize, block_size: usize) {
        let cols = width.div_ceil(block_size);
        let rows = height.div_ceil(block_size);
        self.width = width;
        self.height = height;
        self.block_size = block_size;
        self.cols = cols;
        self.rows = rows;
        self.vectors.clear();
        self.vectors.resize(cols * rows, MotionVector::default());
    }
}

/// Large Diamond Search Pattern (LDSP) 8-point offsets.
const LDSP: [(i16, i16); 8] = [
    (0, -2),
    (1, -1),
    (2, 0),
    (1, 1),
    (0, 2),
    (-1, 1),
    (-2, 0),
    (-1, -1),
];

/// Small Diamond Search Pattern (SDSP) 4-point offsets.
const SDSP: [(i16, i16); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

/// Estimates motion vectors from `src` to `ref_frame` using coarse-to-fine pyramid diamond search.
pub fn estimate_motion_field(
    src: PlaneU8<'_>,
    ref_frame: PlaneU8<'_>,
    config: MeConfig,
) -> Result<MotionField> {
    config.validate()?;
    if src.width != ref_frame.width || src.height != ref_frame.height {
        return Err(Error::InvalidDimensions {
            width: ref_frame.width,
            height: ref_frame.height,
            stride: ref_frame.stride,
        });
    }
    let src_pyr = Pyramid::build(src, config.pyramid_levels);
    let ref_pyr = Pyramid::build(ref_frame, config.pyramid_levels);
    let mut field = MotionField::default();
    let mut coarse = MotionField::default();
    let mut prev_coarse = MotionField::default();
    estimate_motion_with_pyramids(
        &src_pyr,
        &ref_pyr,
        config,
        &mut field,
        &mut coarse,
        &mut prev_coarse,
    );
    Ok(field)
}

/// Estimates motion using prebuilt pyramids and reusable buffers (zero steady-state allocations).
pub fn estimate_motion_with_pyramids(
    src_pyr: &Pyramid,
    ref_pyr: &Pyramid,
    config: MeConfig,
    out_field: &mut MotionField,
    scratch_a: &mut MotionField,
    scratch_b: &mut MotionField,
) {
    let levels = src_pyr.len().min(ref_pyr.len());
    let bs = config.block_size;
    let max_mv = (config.search_radius.max(4) * (1i16 << levels.saturating_sub(1).min(4))).min(128);
    let mut cur_is_a = true;

    for lvl in (0..levels).rev() {
        let src_lvl = src_pyr.levels[lvl].as_plane();
        let ref_lvl = ref_pyr.levels[lvl].as_plane();
        let is_coarsest = lvl == levels - 1;
        let is_finest = lvl == 0;

        let (prev_field, target): (&MotionField, &mut MotionField) = if is_finest {
            let pf = if cur_is_a {
                &*scratch_b
            } else {
                &*scratch_a
            };
            (pf, out_field)
        } else if cur_is_a {
            (&*scratch_b, scratch_a)
        } else {
            (&*scratch_a, scratch_b)
        };

        let cols = src_lvl.width.div_ceil(bs);
        let rows = src_lvl.height.div_ceil(bs);
        let lvl_max_mv = if is_coarsest {
            config.search_radius.max(4)
        } else {
            max_mv
        };

        target.resize(src_lvl.width, src_lvl.height, bs);
        let prev_cols = prev_field.cols;
        let prev_rows = prev_field.rows;

        for by in 0..rows {
            let py = by * bs;
            let bh = bs.min(src_lvl.height - py);
            for bx in 0..cols {
                let px = bx * bs;
                let bw = bs.min(src_lvl.width - px);

                let mut best_dx: i16 = 0;
                let mut best_dy: i16 = 0;
                let mut best_cost = block_cost_limit(
                    src_lvl,
                    ref_lvl,
                    px,
                    py,
                    bw,
                    bh,
                    0,
                    0,
                    config.cost_metric,
                    u32::MAX,
                );

                // Coarse-to-fine predictor.
                if !is_coarsest && prev_cols > 0 && prev_rows > 0 {
                    let cbx = (bx / 2).min(prev_cols - 1);
                    let cby = (by / 2).min(prev_rows - 1);
                    let coarse_mv = prev_field.vectors[cby * prev_cols + cbx];
                    let pdx = coarse_mv.dx.saturating_mul(2).clamp(-lvl_max_mv, lvl_max_mv);
                    let pdy = coarse_mv.dy.saturating_mul(2).clamp(-lvl_max_mv, lvl_max_mv);
                    if pdx != best_dx || pdy != best_dy {
                        let c = block_cost_limit(
                            src_lvl,
                            ref_lvl,
                            px,
                            py,
                            bw,
                            bh,
                            pdx,
                            pdy,
                            config.cost_metric,
                            best_cost,
                        );
                        if c < best_cost {
                            best_cost = c;
                            best_dx = pdx;
                            best_dy = pdy;
                        }
                    }
                }

                // Spatial predictors (left and top neighbors).
                if bx > 0 {
                    let left = target.vectors[by * cols + (bx - 1)];
                    if left.dx != best_dx || left.dy != best_dy {
                        let c = block_cost_limit(
                            src_lvl,
                            ref_lvl,
                            px,
                            py,
                            bw,
                            bh,
                            left.dx,
                            left.dy,
                            config.cost_metric,
                            best_cost,
                        );
                        if c < best_cost {
                            best_cost = c;
                            best_dx = left.dx;
                            best_dy = left.dy;
                        }
                    }
                }
                if by > 0 {
                    let top = target.vectors[(by - 1) * cols + bx];
                    if top.dx != best_dx || top.dy != best_dy {
                        let c = block_cost_limit(
                            src_lvl,
                            ref_lvl,
                            px,
                            py,
                            bw,
                            bh,
                            top.dx,
                            top.dy,
                            config.cost_metric,
                            best_cost,
                        );
                        if c < best_cost {
                            best_cost = c;
                            best_dx = top.dx;
                            best_dy = top.dy;
                        }
                    }
                }

                // Coarse grid search at coarsest level.
                if is_coarsest && best_cost > 0 && config.search_radius > 0 {
                    let r = config.search_radius;
                    let step = if r > 4 { 2 } else { 1 };
                    let mut oy = -r;
                    while oy <= r {
                        let mut ox = -r;
                        while ox <= r {
                            if ox != best_dx || oy != best_dy {
                                let c = block_cost_limit(
                                    src_lvl,
                                    ref_lvl,
                                    px,
                                    py,
                                    bw,
                                    bh,
                                    ox,
                                    oy,
                                    config.cost_metric,
                                    best_cost,
                                );
                                if c < best_cost {
                                    best_cost = c;
                                    best_dx = ox;
                                    best_dy = oy;
                                }
                            }
                            ox += step;
                        }
                        oy += step;
                    }
                }

                // Large Diamond Search Pattern (LDSP).
                for _ in 0..config.diamond_iters {
                    if best_cost == 0 {
                        break;
                    }
                    let cx = best_dx;
                    let cy = best_dy;
                    let mut improved = false;
                    for &(ox, oy) in &LDSP {
                        let ndx = (cx + ox).clamp(-lvl_max_mv, lvl_max_mv);
                        let ndy = (cy + oy).clamp(-lvl_max_mv, lvl_max_mv);
                        if ndx == best_dx && ndy == best_dy {
                            continue;
                        }
                        let c = block_cost_limit(
                            src_lvl,
                            ref_lvl,
                            px,
                            py,
                            bw,
                            bh,
                            ndx,
                            ndy,
                            config.cost_metric,
                            best_cost,
                        );
                        if c < best_cost {
                            best_cost = c;
                            best_dx = ndx;
                            best_dy = ndy;
                            improved = true;
                        }
                    }
                    if !improved {
                        break;
                    }
                }

                // Small Diamond Search Pattern (SDSP) refinement.
                if best_cost > 0 {
                    let cx = best_dx;
                    let cy = best_dy;
                    for &(ox, oy) in &SDSP {
                        let ndx = (cx + ox).clamp(-lvl_max_mv, lvl_max_mv);
                        let ndy = (cy + oy).clamp(-lvl_max_mv, lvl_max_mv);
                        let c = block_cost_limit(
                            src_lvl,
                            ref_lvl,
                            px,
                            py,
                            bw,
                            bh,
                            ndx,
                            ndy,
                            config.cost_metric,
                            best_cost,
                        );
                        if c < best_cost {
                            best_cost = c;
                            best_dx = ndx;
                            best_dy = ndy;
                        }
                    }
                }

                target.vectors[by * cols + bx] = MotionVector {
                    dx: best_dx,
                    dy: best_dy,
                    cost: best_cost,
                };
            }
        }

        if !is_finest {
            cur_is_a = !cur_is_a;
        }
    }
}

/// Computes block matching cost (SAD or SATD) with optional early exit against `limit`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn block_cost_limit(
    src: PlaneU8<'_>,
    ref_frame: PlaneU8<'_>,
    px: usize,
    py: usize,
    bw: usize,
    bh: usize,
    dx: i16,
    dy: i16,
    metric: CostMetric,
    limit: u32,
) -> u32 {
    match metric {
        CostMetric::Sad => block_sad_limit(src, ref_frame, px, py, bw, bh, dx, dy, limit),
        CostMetric::Satd => block_satd(src, ref_frame, px, py, bw, bh, dx, dy),
    }
}

/// Computes block matching cost (SAD or SATD) for a block anchored at `(px, py)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn block_cost(
    src: PlaneU8<'_>,
    ref_frame: PlaneU8<'_>,
    px: usize,
    py: usize,
    bw: usize,
    bh: usize,
    dx: i16,
    dy: i16,
    metric: CostMetric,
) -> u32 {
    block_cost_limit(src, ref_frame, px, py, bw, bh, dx, dy, metric, u32::MAX)
}

/// Sum of absolute differences (SAD) with row-level early exit and auto-vectorizable slices.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn block_sad_limit(
    src: PlaneU8<'_>,
    ref_frame: PlaneU8<'_>,
    px: usize,
    py: usize,
    bw: usize,
    bh: usize,
    dx: i16,
    dy: i16,
    limit: u32,
) -> u32 {
    let rx_start = px as isize + dx as isize;
    let ry_start = py as isize + dy as isize;
    let rx_end = rx_start + bw as isize;
    let ry_end = ry_start + bh as isize;
    let in_bounds = rx_start >= 0
        && ry_start >= 0
        && rx_end <= ref_frame.width as isize
        && ry_end <= ref_frame.height as isize;

    let mut sad: u32 = 0;
    if in_bounds {
        let rxs = rx_start as usize;
        let rys = ry_start as usize;
        for y in 0..bh {
            let s_off = (py + y) * src.stride + px;
            let r_off = (rys + y) * ref_frame.stride + rxs;
            let srow = &src.data[s_off..s_off + bw];
            let rrow = &ref_frame.data[r_off..r_off + bw];
            for (&sv, &rv) in srow.iter().zip(rrow.iter()) {
                sad += sv.abs_diff(rv) as u32;
            }
            if sad >= limit {
                return u32::MAX;
            }
        }
    } else {
        for y in 0..bh {
            let s_off = (py + y) * src.stride + px;
            let srow = &src.data[s_off..s_off + bw];
            let ry = ry_start + y as isize;
            for (x, &sv) in srow.iter().enumerate() {
                let rv = ref_frame.get_clamped(rx_start + x as isize, ry);
                sad += sv.abs_diff(rv) as u32;
            }
            if sad >= limit {
                return u32::MAX;
            }
        }
    }
    sad
}

/// Sum of absolute differences (SAD) for an arbitrary block size.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn block_sad(
    src: PlaneU8<'_>,
    ref_frame: PlaneU8<'_>,
    px: usize,
    py: usize,
    bw: usize,
    bh: usize,
    dx: i16,
    dy: i16,
) -> u32 {
    block_sad_limit(src, ref_frame, px, py, bw, bh, dx, dy, u32::MAX)
}

/// 4x4 Hadamard-based Sum of Absolute Transformed Differences (SATD).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn block_satd(
    src: PlaneU8<'_>,
    ref_frame: PlaneU8<'_>,
    px: usize,
    py: usize,
    bw: usize,
    bh: usize,
    dx: i16,
    dy: i16,
) -> u32 {
    if bw < 4 || bh < 4 {
        return block_sad(src, ref_frame, px, py, bw, bh, dx, dy);
    }
    let mut total: u32 = 0;
    let mut by = 0;
    while by + 4 <= bh {
        let mut bx = 0;
        while bx + 4 <= bw {
            let mut diff = [[0i32; 4]; 4];
            for (y, row) in diff.iter_mut().enumerate() {
                for (x, cell) in row.iter_mut().enumerate() {
                    let s = src.data[(py + by + y) * src.stride + (px + bx + x)] as i32;
                    let r = ref_frame.get_clamped(
                        px as isize + bx as isize + x as isize + dx as isize,
                        py as isize + by as isize + y as isize + dy as isize,
                    ) as i32;
                    *cell = s - r;
                }
            }
            total += satd_4x4(diff);
            bx += 4;
        }
        by += 4;
    }
    total
}

/// Fast integer 4x4 Hadamard transform returning sum of absolute coefficients.
#[inline]
fn satd_4x4(mut m: [[i32; 4]; 4]) -> u32 {
    for row in &mut m {
        let s0 = row[0] + row[3];
        let s1 = row[1] + row[2];
        let d0 = row[0] - row[3];
        let d1 = row[1] - row[2];
        row[0] = s0 + s1;
        row[1] = d0 + d1;
        row[2] = s0 - s1;
        row[3] = d0 - d1;
    }
    let mut sum: u32 = 0;
    for x in 0..4 {
        let s0 = m[0][x] + m[3][x];
        let s1 = m[1][x] + m[2][x];
        let d0 = m[0][x] - m[3][x];
        let d1 = m[1][x] - m[2][x];
        sum += (s0 + s1).unsigned_abs();
        sum += (d0 + d1).unsigned_abs();
        sum += (s0 - s1).unsigned_abs();
        sum += (d0 - d1).unsigned_abs();
    }
    sum >> 1
}
