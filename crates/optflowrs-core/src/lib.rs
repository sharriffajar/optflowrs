//! Core pure-Rust engine for `optflowrs`.
//! Targets FFmpeg surface: `libavfilter/vf_minterpolate.c, motion_estimation.c`.

#![forbid(unsafe_code)]

/// Crate version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// FFmpeg rewrite map node ID.
pub const MAP_ID: &str = "flt-optflow";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_present() {
        assert!(!VERSION.is_empty());
        assert_eq!(MAP_ID, "flt-optflow");
    }
}
