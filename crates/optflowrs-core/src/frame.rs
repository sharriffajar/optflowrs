//! Frame buffer views, validation, and bilinear sampling utilities.

use crate::error::{Error, Result};

/// Immutable view of a single 8-bit luma plane.
#[derive(Clone, Copy, Debug)]
pub struct PlaneU8<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

impl<'a> PlaneU8<'a> {
    /// Validates and constructs an immutable plane view.
    pub fn new(data: &'a [u8], width: usize, height: usize, stride: usize) -> Result<Self> {
        validate_plane(data.len(), width, height, stride)?;
        Ok(Self {
            data,
            width,
            height,
            stride,
        })
    }

    /// Reads a pixel at `(x, y)` with edge clamping.
    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize) -> u8 {
        let cx = x.clamp(0, self.width as isize - 1) as usize;
        let cy = y.clamp(0, self.height as isize - 1) as usize;
        self.data[cy * self.stride + cx]
    }

    /// Samples a pixel at fractional coordinates `(x, y)` using bilinear interpolation.
    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32) -> f32 {
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;
        let cx = x.clamp(0.0, max_x);
        let cy = y.clamp(0.0, max_y);

        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);

        let fx = cx - x0 as f32;
        let fy = cy - y0 as f32;

        let row0 = y0 * self.stride;
        let row1 = y1 * self.stride;

        let p00 = self.data[row0 + x0] as f32;
        let p10 = self.data[row0 + x1] as f32;
        let p01 = self.data[row1 + x0] as f32;
        let p11 = self.data[row1 + x1] as f32;

        let top = p00 + (p10 - p00) * fx;
        let bot = p01 + (p11 - p01) * fx;
        top + (bot - top) * fy
    }

    /// Fast bilinear sample when `(x, y)` is known to lie in `[0, width - 1) x [0, height - 1)`.
    #[inline]
    pub fn sample_bilinear_interior(&self, x: f32, y: f32) -> f32 {
        let x0 = x as usize;
        let y0 = y as usize;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;

        let row0 = &self.data[y0 * self.stride + x0..y0 * self.stride + x0 + 2];
        let row1 = &self.data[(y0 + 1) * self.stride + x0..(y0 + 1) * self.stride + x0 + 2];

        let p00 = row0[0] as f32;
        let p10 = row0[1] as f32;
        let p01 = row1[0] as f32;
        let p11 = row1[1] as f32;

        let top = p00 + (p10 - p00) * fx;
        let bot = p01 + (p11 - p01) * fx;
        top + (bot - top) * fy
    }
}

/// Validates plane dimensions and required byte length.
pub fn validate_plane(len: usize, width: usize, height: usize, stride: usize) -> Result<()> {
    if width == 0 || height == 0 || stride < width {
        return Err(Error::InvalidDimensions {
            width,
            height,
            stride,
        });
    }
    let required = (height - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(width))
        .ok_or(Error::InvalidDimensions {
            width,
            height,
            stride,
        })?;
    if len < required {
        return Err(Error::BufferTooSmall {
            expected: required,
            actual: len,
        });
    }
    Ok(())
}
