use std::ffi::CStr;
use std::ptr;

use optflowrs::{
    optflowrs_context_create, optflowrs_context_free, optflowrs_estimate_mv_u8,
    optflowrs_interpolate_u8, optflowrs_scene_score_u8, optflowrs_version, OptflowMvC,
    OPTFLOWRS_ERR_BUFFER_TOO_SMALL, OPTFLOWRS_ERR_INVALID_ARG, OPTFLOWRS_ERR_NULL, OPTFLOWRS_OK,
};

fn pattern(w: usize, h: usize, ox: isize, oy: isize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let wx = (x as isize - ox) as f32;
            let wy = (y as isize - oy) as f32;
            let v = 128.0 + 60.0 * (wx * 0.12).sin() + 45.0 * (wy * 0.14).cos();
            out[y * w + x] = v.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[test]
fn version_is_non_empty() {
    let ptr = optflowrs_version();
    assert!(!ptr.is_null());
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
    assert!(!s.is_empty());
}

#[test]
fn context_free_null_is_safe() {
    unsafe { optflowrs_context_free(ptr::null_mut()) };
}

#[test]
fn null_pointer_and_invalid_arg_guards() {
    let handle = optflowrs_context_create();
    assert!(!handle.is_null());

    let buf = vec![0u8; 64 * 64];
    let mut out = vec![0u8; 64 * 64];
    let mut mvs = vec![OptflowMvC::default(); 64];
    let mut score = 0.0_f32;
    let mut cols = 0usize;
    let mut rows = 0usize;
    let mut scd = 0;

    unsafe {
        // Null checks.
        assert_eq!(
            optflowrs_estimate_mv_u8(
                ptr::null_mut(),
                buf.as_ptr(),
                buf.as_ptr(),
                64,
                64,
                64,
                8,
                3,
                0,
                mvs.as_mut_ptr(),
                mvs.len(),
                &mut cols,
                &mut rows,
            ),
            OPTFLOWRS_ERR_NULL
        );
        assert_eq!(
            optflowrs_interpolate_u8(
                handle,
                ptr::null(),
                buf.as_ptr(),
                64,
                64,
                64,
                0.5,
                0,
                8,
                0.0,
                out.as_mut_ptr(),
                64,
                &mut scd,
            ),
            OPTFLOWRS_ERR_NULL
        );
        assert_eq!(
            optflowrs_scene_score_u8(buf.as_ptr(), ptr::null(), 64, 64, 64, &mut score),
            OPTFLOWRS_ERR_NULL
        );

        // Invalid dimensions / stride / phase / block_size / mode.
        assert_eq!(
            optflowrs_scene_score_u8(buf.as_ptr(), buf.as_ptr(), 0, 64, 64, &mut score),
            OPTFLOWRS_ERR_INVALID_ARG
        );
        assert_eq!(
            optflowrs_scene_score_u8(buf.as_ptr(), buf.as_ptr(), 64, 64, 32, &mut score),
            OPTFLOWRS_ERR_INVALID_ARG
        );
        assert_eq!(
            optflowrs_interpolate_u8(
                handle,
                buf.as_ptr(),
                buf.as_ptr(),
                64,
                64,
                64,
                f32::NAN,
                0,
                8,
                0.0,
                out.as_mut_ptr(),
                64,
                &mut scd,
            ),
            OPTFLOWRS_ERR_INVALID_ARG
        );
        assert_eq!(
            optflowrs_interpolate_u8(
                handle,
                buf.as_ptr(),
                buf.as_ptr(),
                64,
                64,
                64,
                1.5,
                0,
                8,
                0.0,
                out.as_mut_ptr(),
                64,
                &mut scd,
            ),
            OPTFLOWRS_ERR_INVALID_ARG
        );
        assert_eq!(
            optflowrs_interpolate_u8(
                handle,
                buf.as_ptr(),
                buf.as_ptr(),
                64,
                64,
                64,
                0.5,
                99,
                8,
                0.0,
                out.as_mut_ptr(),
                64,
                &mut scd,
            ),
            OPTFLOWRS_ERR_INVALID_ARG
        );
        assert_eq!(
            optflowrs_estimate_mv_u8(
                handle,
                buf.as_ptr(),
                buf.as_ptr(),
                64,
                64,
                64,
                7,
                3,
                0,
                mvs.as_mut_ptr(),
                mvs.len(),
                &mut cols,
                &mut rows,
            ),
            OPTFLOWRS_ERR_INVALID_ARG
        );

        // Buffer too small for MV grid (64x64 with bs=8 needs 64 entries).
        assert_eq!(
            optflowrs_estimate_mv_u8(
                handle,
                buf.as_ptr(),
                buf.as_ptr(),
                64,
                64,
                64,
                8,
                3,
                0,
                mvs.as_mut_ptr(),
                10,
                &mut cols,
                &mut rows,
            ),
            OPTFLOWRS_ERR_BUFFER_TOO_SMALL
        );

        optflowrs_context_free(handle);
    }
}

#[test]
fn valid_roundtrip_mv_mci_and_scene_score() {
    let (w, h) = (96, 64);
    let prev = pattern(w, h, 0, 0);
    let curr = pattern(w, h, 4, 2);
    let dark = vec![10u8; w * h];
    let bright = vec![245u8; w * h];

    let handle = optflowrs_context_create();
    assert!(!handle.is_null());

    let mut mvs = vec![OptflowMvC::default(); (w / 8) * (h / 8)];
    let mut cols = 0usize;
    let mut rows = 0usize;
    let mut out = vec![0u8; w * h];
    let mut scd_flag = 0;
    let mut smooth_score = 0.0_f32;
    let mut cut_score = 0.0_f32;

    unsafe {
        assert_eq!(
            optflowrs_estimate_mv_u8(
                handle,
                prev.as_ptr(),
                curr.as_ptr(),
                w,
                h,
                w,
                8,
                3,
                0,
                mvs.as_mut_ptr(),
                mvs.len(),
                &mut cols,
                &mut rows,
            ),
            OPTFLOWRS_OK
        );
        assert_eq!(cols, w / 8);
        assert_eq!(rows, h / 8);

        assert_eq!(
            optflowrs_interpolate_u8(
                handle,
                prev.as_ptr(),
                curr.as_ptr(),
                w,
                h,
                w,
                0.5,
                0,
                8,
                0.0,
                out.as_mut_ptr(),
                w,
                &mut scd_flag,
            ),
            OPTFLOWRS_OK
        );
        assert_eq!(scd_flag, 0);

        assert_eq!(
            optflowrs_scene_score_u8(prev.as_ptr(), curr.as_ptr(), w, h, w, &mut smooth_score),
            OPTFLOWRS_OK
        );
        assert_eq!(
            optflowrs_scene_score_u8(dark.as_ptr(), bright.as_ptr(), w, h, w, &mut cut_score),
            OPTFLOWRS_OK
        );
        assert!(cut_score > smooth_score + 0.5, "cut={cut_score}, smooth={smooth_score}");

        optflowrs_context_free(handle);
    }
}
