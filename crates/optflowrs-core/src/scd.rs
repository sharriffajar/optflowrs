//! Scene-change detection (SCD) combining normalized SAD delta and histogram L1 distance.

use crate::error::Result;
use crate::frame::PlaneU8;

/// Number of histogram bins used for scene-change scoring.
const HIST_BINS: usize = 32;

/// Configuration for scene-change detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScdConfig {
    /// Score threshold in `[0.0, 1.0]` above which a frame pair is flagged as a scene cut.
    pub threshold: f32,
    /// Weight applied to the normalized mean absolute difference (MAD) component.
    pub sad_weight: f32,
    /// Weight applied to the luma histogram L1 distance component.
    pub hist_weight: f32,
}

impl Default for ScdConfig {
    fn default() -> Self {
        Self {
            threshold: 0.35,
            sad_weight: 0.6,
            hist_weight: 0.4,
        }
    }
}

/// Output metrics of a scene-change comparison between two frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScdResult {
    /// Combined scene-change score in `[0.0, 1.0]`.
    pub score: f32,
    /// Normalized mean absolute difference in `[0.0, 1.0]`.
    pub sad_delta: f32,
    /// Normalized luma histogram L1 distance in `[0.0, 1.0]`.
    pub hist_delta: f32,
    /// Whether `score >= threshold`.
    pub is_scene_change: bool,
}

/// Computes the scene-change score between `prev` and `curr` luma planes.
pub fn compute_scene_score(
    prev: PlaneU8<'_>,
    curr: PlaneU8<'_>,
    config: ScdConfig,
) -> Result<ScdResult> {
    if prev.width != curr.width || prev.height != curr.height {
        return Err(crate::error::Error::InvalidDimensions {
            width: curr.width,
            height: curr.height,
            stride: curr.stride,
        });
    }

    let mut hist_prev = [0u64; HIST_BINS];
    let mut hist_curr = [0u64; HIST_BINS];
    let mut sad_sum: u64 = 0;

    // Subsample step keeps SCD fast even at 4K while preserving global distribution.
    let step_x = (prev.width / 160).max(1);
    let step_y = (prev.height / 90).max(1);
    let mut samples: u64 = 0;

    let mut y = 0;
    while y < prev.height {
        let prow = &prev.data[y * prev.stride..y * prev.stride + prev.width];
        let crow = &curr.data[y * curr.stride..y * curr.stride + curr.width];
        let mut x = 0;
        while x < prev.width {
            let p = prow[x];
            let c = crow[x];
            sad_sum += p.abs_diff(c) as u64;
            hist_prev[(p >> 3) as usize] += 1;
            hist_curr[(c >> 3) as usize] += 1;
            samples += 1;
            x += step_x;
        }
        y += step_y;
    }

    let sad_delta = if samples > 0 {
        (sad_sum as f32 / (samples as f32 * 255.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut hist_l1: u64 = 0;
    for i in 0..HIST_BINS {
        hist_l1 += hist_prev[i].abs_diff(hist_curr[i]);
    }
    let hist_delta = if samples > 0 {
        (hist_l1 as f32 / (2.0 * samples as f32)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let weight_sum = (config.sad_weight + config.hist_weight).max(1e-6);
    let score = ((config.sad_weight * sad_delta + config.hist_weight * hist_delta) / weight_sum)
        .clamp(0.0, 1.0);

    Ok(ScdResult {
        score,
        sad_delta,
        hist_delta,
        is_scene_change: score >= config.threshold,
    })
}
