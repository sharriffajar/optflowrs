//! Error types for `optflowrs-core`.

use std::fmt;

/// Error returned by optical flow and interpolation operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Width or height is zero or stride is smaller than width.
    InvalidDimensions {
        width: usize,
        height: usize,
        stride: usize,
    },
    /// Input or output buffer is smaller than required for the given frame layout.
    BufferTooSmall { expected: usize, actual: usize },
    /// A configuration parameter is out of its supported range.
    InvalidParameter {
        name: &'static str,
        message: &'static str,
    },
    /// Interpolation phase `t` is not finite or outside `[0.0, 1.0]`.
    InvalidPhase,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidDimensions {
                width,
                height,
                stride,
            } => write!(
                f,
                "invalid frame dimensions: width={width}, height={height}, stride={stride}"
            ),
            Error::BufferTooSmall { expected, actual } => {
                write!(f, "buffer too small: expected at least {expected} bytes, got {actual}")
            }
            Error::InvalidParameter { name, message } => {
                write!(f, "invalid parameter `{name}`: {message}")
            }
            Error::InvalidPhase => write!(f, "interpolation phase t must be finite and in [0.0, 1.0]"),
        }
    }
}

impl std::error::Error for Error {}

/// Convenience result alias for `optflowrs-core`.
pub type Result<T> = std::result::Result<T, Error>;
