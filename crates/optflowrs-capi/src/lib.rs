//! Quarantined C ABI layer for `optflowrs` (target SONAME `liboptflowrs.so.0`).

use std::ffi::c_char;

static VERSION_C: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Returns the crate version as a null-terminated C string.
#[no_mangle]
pub extern "C" fn optflowrs_version() -> *const c_char {
    VERSION_C.as_ptr().cast()
}
