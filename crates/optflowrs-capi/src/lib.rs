//! Quarantined C ABI layer for `optflowrs` (target SONAME `liboptflowrs.so.0`).
//! All `unsafe` code is isolated here with `catch_unwind` and null-pointer guards.

use std::ffi::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use optflowrs_core::{
    compute_scene_score, CostMetric, MciConfig, MciMode, MeConfig, MotionVector, OptflowContext,
    PlaneU8, ScdConfig, ScdFallback,
};

/// Status code: success.
pub const OPTFLOWRS_OK: c_int = 0;
/// Status code: null pointer passed.
pub const OPTFLOWRS_ERR_NULL: c_int = -1;
/// Status code: invalid dimensions, stride, or parameter.
pub const OPTFLOWRS_ERR_INVALID_ARG: c_int = -2;
/// Status code: caller-provided buffer is too small.
pub const OPTFLOWRS_ERR_BUFFER_TOO_SMALL: c_int = -3;
/// Status code: unexpected Rust panic caught at FFI boundary.
pub const OPTFLOWRS_ERR_PANIC: c_int = -99;

static VERSION_C: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Opaque reusable optical flow context handle.
pub struct OptflowHandle {
    ctx: OptflowContext,
}

/// C-compatible motion vector layout (`dx`, `dy` in full-pixel units).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptflowMvC {
    pub dx: i16,
    pub dy: i16,
    pub cost: u32,
}

impl From<MotionVector> for OptflowMvC {
    #[inline]
    fn from(v: MotionVector) -> Self {
        Self {
            dx: v.dx,
            dy: v.dy,
            cost: v.cost,
        }
    }
}

/// Returns the crate version as a null-terminated C string.
#[no_mangle]
pub extern "C" fn optflowrs_version() -> *const c_char {
    VERSION_C.as_ptr().cast()
}

/// Allocates and returns a reusable `OptflowHandle`.
/// Returns null on panic. Caller must release with [`optflowrs_context_free`].
#[no_mangle]
pub extern "C" fn optflowrs_context_create() -> *mut OptflowHandle {
    match catch_unwind(|| Box::into_raw(Box::new(OptflowHandle { ctx: OptflowContext::new() }))) {
        Ok(ptr) => ptr,
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees a handle previously returned by [`optflowrs_context_create`].
/// Passing a null pointer is a safe no-op.
///
/// # Safety
/// `handle` must be either null or a valid pointer returned by `optflowrs_context_create`
/// that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn optflowrs_context_free(handle: *mut OptflowHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(handle));
    }));
}

fn plane_len(width: usize, height: usize, stride: usize) -> Option<usize> {
    if width == 0 || height == 0 || stride < width {
        return None;
    }
    (height - 1).checked_mul(stride)?.checked_add(width)
}

/// Estimates forward block motion vectors (`prev -> curr`) into `out_mvs`.
///
/// - `block_size`: `4`, `8`, or `16` (0 uses default `8`).
/// - `pyramid_levels`: `1..=8` (0 uses default `3`).
/// - `use_satd`: `0` for SAD, non-zero for 4x4 Hadamard SATD.
/// - `out_mvs_cap`: capacity in elements (`OptflowMvC`), must be `>= ceil(w/bs) * ceil(h/bs)`.
///
/// # Safety
/// All non-null pointers must reference valid memory for their stated sizes/strides.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn optflowrs_estimate_mv_u8(
    handle: *mut OptflowHandle,
    prev: *const u8,
    curr: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    block_size: usize,
    pyramid_levels: usize,
    use_satd: c_int,
    out_mvs: *mut OptflowMvC,
    out_mvs_cap: usize,
    out_cols: *mut usize,
    out_rows: *mut usize,
) -> c_int {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || prev.is_null() || curr.is_null() || out_mvs.is_null() {
            return OPTFLOWRS_ERR_NULL;
        }
        let Some(len) = plane_len(width, height, stride) else {
            return OPTFLOWRS_ERR_INVALID_ARG;
        };

        let bs = if block_size == 0 { 8 } else { block_size };
        let levels = if pyramid_levels == 0 {
            3
        } else {
            pyramid_levels
        };
        let cfg = MeConfig {
            block_size: bs,
            pyramid_levels: levels,
            cost_metric: if use_satd != 0 {
                CostMetric::Satd
            } else {
                CostMetric::Sad
            },
            ..MeConfig::default()
        };
        if cfg.validate().is_err() {
            return OPTFLOWRS_ERR_INVALID_ARG;
        }

        let cols = width.div_ceil(bs);
        let rows = height.div_ceil(bs);
        let needed = match cols.checked_mul(rows) {
            Some(n) => n,
            None => return OPTFLOWRS_ERR_INVALID_ARG,
        };
        if out_mvs_cap < needed {
            return OPTFLOWRS_ERR_BUFFER_TOO_SMALL;
        }

        let h = unsafe { &mut *handle };
        let prev_slice = unsafe { slice::from_raw_parts(prev, len) };
        let curr_slice = unsafe { slice::from_raw_parts(curr, len) };
        let p = match PlaneU8::new(prev_slice, width, height, stride) {
            Ok(p) => p,
            Err(_) => return OPTFLOWRS_ERR_INVALID_ARG,
        };
        let c = match PlaneU8::new(curr_slice, width, height, stride) {
            Ok(c) => c,
            Err(_) => return OPTFLOWRS_ERR_INVALID_ARG,
        };

        let field = match h.ctx.estimate_motion(p, c, cfg) {
            Ok(f) => f,
            Err(_) => return OPTFLOWRS_ERR_INVALID_ARG,
        };

        let dst = unsafe { slice::from_raw_parts_mut(out_mvs, needed) };
        for (d, s) in dst.iter_mut().zip(field.vectors.iter()) {
            *d = (*s).into();
        }
        if !out_cols.is_null() {
            unsafe { *out_cols = field.cols };
        }
        if !out_rows.is_null() {
            unsafe { *out_rows = field.rows };
        }
        OPTFLOWRS_OK
    }));

    result.unwrap_or(OPTFLOWRS_ERR_PANIC)
}

/// Interpolates an intermediate 8-bit luma frame at phase `t` in `[0.0, 1.0]`.
///
/// - `mode`: `0` = bidirectional MCI with occlusion blending, `1` = exact linear blend.
/// - `block_size`: `4`, `8`, or `16` (0 uses default `8`).
/// - `scd_threshold`: `<= 0.0` uses default `0.35`.
/// - `out_scene_changed`: optional pointer receiving `1` if SCD fallback triggered, else `0`.
///
/// # Safety
/// All non-null pointers must reference valid memory for their stated sizes/strides.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn optflowrs_interpolate_u8(
    handle: *mut OptflowHandle,
    prev: *const u8,
    curr: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    t: f32,
    mode: c_int,
    block_size: usize,
    scd_threshold: f32,
    out: *mut u8,
    out_stride: usize,
    out_scene_changed: *mut c_int,
) -> c_int {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || prev.is_null() || curr.is_null() || out.is_null() {
            return OPTFLOWRS_ERR_NULL;
        }
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return OPTFLOWRS_ERR_INVALID_ARG;
        }
        let Some(in_len) = plane_len(width, height, stride) else {
            return OPTFLOWRS_ERR_INVALID_ARG;
        };
        let Some(out_len) = plane_len(width, height, out_stride) else {
            return OPTFLOWRS_ERR_INVALID_ARG;
        };

        let bs = if block_size == 0 { 8 } else { block_size };
        let thresh = if scd_threshold > 0.0 && scd_threshold.is_finite() {
            scd_threshold.clamp(0.0, 1.0)
        } else {
            ScdConfig::default().threshold
        };
        let mci_mode = match mode {
            0 => MciMode::Mci,
            1 => MciMode::LinearBlend,
            _ => return OPTFLOWRS_ERR_INVALID_ARG,
        };
        let cfg = MciConfig {
            me: MeConfig {
                block_size: bs,
                ..MeConfig::default()
            },
            scd: ScdConfig {
                threshold: thresh,
                ..ScdConfig::default()
            },
            mode: mci_mode,
            scd_fallback: ScdFallback::Nearest,
            ..MciConfig::default()
        };
        if cfg.me.validate().is_err() {
            return OPTFLOWRS_ERR_INVALID_ARG;
        }

        let h = unsafe { &mut *handle };
        let prev_slice = unsafe { slice::from_raw_parts(prev, in_len) };
        let curr_slice = unsafe { slice::from_raw_parts(curr, in_len) };
        let out_slice = unsafe { slice::from_raw_parts_mut(out, out_len) };
        let p = match PlaneU8::new(prev_slice, width, height, stride) {
            Ok(p) => p,
            Err(_) => return OPTFLOWRS_ERR_INVALID_ARG,
        };
        let c = match PlaneU8::new(curr_slice, width, height, stride) {
            Ok(c) => c,
            Err(_) => return OPTFLOWRS_ERR_INVALID_ARG,
        };

        match h.ctx.interpolate_u8(p, c, t, cfg, out_slice, out_stride) {
            Ok(stats) => {
                if !out_scene_changed.is_null() {
                    unsafe {
                        *out_scene_changed = c_int::from(stats.used_scd_fallback);
                    }
                }
                OPTFLOWRS_OK
            }
            Err(_) => OPTFLOWRS_ERR_INVALID_ARG,
        }
    }));

    result.unwrap_or(OPTFLOWRS_ERR_PANIC)
}

/// Computes the combined scene-change score (`[0.0, 1.0]`) between `prev` and `curr`.
///
/// # Safety
/// All non-null pointers must reference valid memory for their stated sizes/strides.
#[no_mangle]
pub unsafe extern "C" fn optflowrs_scene_score_u8(
    prev: *const u8,
    curr: *const u8,
    width: usize,
    height: usize,
    stride: usize,
    out_score: *mut f32,
) -> c_int {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if prev.is_null() || curr.is_null() || out_score.is_null() {
            return OPTFLOWRS_ERR_NULL;
        }
        let Some(len) = plane_len(width, height, stride) else {
            return OPTFLOWRS_ERR_INVALID_ARG;
        };
        let prev_slice = unsafe { slice::from_raw_parts(prev, len) };
        let curr_slice = unsafe { slice::from_raw_parts(curr, len) };
        let p = match PlaneU8::new(prev_slice, width, height, stride) {
            Ok(p) => p,
            Err(_) => return OPTFLOWRS_ERR_INVALID_ARG,
        };
        let c = match PlaneU8::new(curr_slice, width, height, stride) {
            Ok(c) => c,
            Err(_) => return OPTFLOWRS_ERR_INVALID_ARG,
        };
        match compute_scene_score(p, c, ScdConfig::default()) {
            Ok(res) => {
                unsafe { *out_score = res.score };
                OPTFLOWRS_OK
            }
            Err(_) => OPTFLOWRS_ERR_INVALID_ARG,
        }
    }));

    result.unwrap_or(OPTFLOWRS_ERR_PANIC)
}
