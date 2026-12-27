//! Quality metrics and linear blending helpers.

use crate::frame::PlaneU8;

/// Computes exact linear blend `out = (1 - t) * prev + t * curr` for a luma plane.
pub fn linear_blend_u8(
    prev: PlaneU8<'_>,
    curr: PlaneU8<'_>,
    t: f32,
    out: &mut [u8],
    out_stride: usize,
) {
    let w_curr = t.clamp(0.0, 1.0);
    let w_prev = 1.0 - w_curr;
    for y in 0..prev.height {
        let prow = &prev.data[y * prev.stride..y * prev.stride + prev.width];
        let crow = &curr.data[y * curr.stride..y * curr.stride + curr.width];
        let orow = &mut out[y * out_stride..y * out_stride + prev.width];
        for x in 0..prev.width {
            let v = prow[x] as f32 * w_prev + crow[x] as f32 * w_curr;
            orow[x] = (v + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
}

/// Copies a luma plane to an output buffer.
pub fn copy_plane_u8(src: PlaneU8<'_>, out: &mut [u8], out_stride: usize) {
    for y in 0..src.height {
        let srow = &src.data[y * src.stride..y * src.stride + src.width];
        let orow = &mut out[y * out_stride..y * out_stride + src.width];
        orow.copy_from_slice(srow);
    }
}

/// Mean squared error between two 8-bit luma planes.
pub fn mse_u8(a: PlaneU8<'_>, b: PlaneU8<'_>) -> f64 {
    debug_assert_eq!(a.width, b.width);
    debug_assert_eq!(a.height, b.height);
    let mut sum_sq: u64 = 0;
    for y in 0..a.height {
        let arow = &a.data[y * a.stride..y * a.stride + a.width];
        let brow = &b.data[y * b.stride..y * b.stride + b.width];
        for x in 0..a.width {
            let d = arow[x] as i64 - brow[x] as i64;
            sum_sq += (d * d) as u64;
        }
    }
    let count = (a.width * a.height) as f64;
    if count == 0.0 {
        0.0
    } else {
        sum_sq as f64 / count
    }
}

/// Peak signal-to-noise ratio (dB) between two 8-bit luma planes.
/// Returns `f64::INFINITY` if the planes are identical.
pub fn psnr_u8(a: PlaneU8<'_>, b: PlaneU8<'_>) -> f64 {
    let mse = mse_u8(a, b);
    if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    }
}
