//! Multi-scale 2x box-downsampled image pyramid.

use crate::frame::PlaneU8;

/// One level of a grayscale image pyramid.
#[derive(Clone, Debug)]
pub struct PyramidLevel {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl PyramidLevel {
    /// Returns a `PlaneU8` view over this pyramid level.
    #[inline]
    pub fn as_plane(&self) -> PlaneU8<'_> {
        PlaneU8 {
            data: &self.data,
            width: self.width,
            height: self.height,
            stride: self.width,
        }
    }
}

/// Hierarchical image pyramid ordered from finest (`level 0`) to coarsest.
#[derive(Clone, Debug, Default)]
pub struct Pyramid {
    pub levels: Vec<PyramidLevel>,
}

impl Pyramid {
    /// Builds a pyramid with up to `max_levels` levels from `src`.
    /// Stops early if the next level would fall below 8 pixels on either axis.
    pub fn build(src: PlaneU8<'_>, max_levels: usize) -> Self {
        let mut pyramid = Self::default();
        pyramid.rebuild(src, max_levels);
        pyramid
    }

    /// Rebuilds the pyramid in place, reusing existing allocations where possible.
    pub fn rebuild(&mut self, src: PlaneU8<'_>, max_levels: usize) {
        let target_levels = max_levels.max(1);
        if self.levels.is_empty() {
            self.levels.push(PyramidLevel {
                width: src.width,
                height: src.height,
                data: Vec::new(),
            });
        }
        let l0 = &mut self.levels[0];
        l0.width = src.width;
        l0.height = src.height;
        l0.data.resize(src.width * src.height, 0);
        for y in 0..src.height {
            let srow = &src.data[y * src.stride..y * src.stride + src.width];
            let drow = &mut l0.data[y * src.width..(y + 1) * src.width];
            drow.copy_from_slice(srow);
        }

        let mut count = 1;
        while count < target_levels {
            let prev_w = self.levels[count - 1].width;
            let prev_h = self.levels[count - 1].height;
            let next_w = prev_w.div_ceil(2);
            let next_h = prev_h.div_ceil(2);
            if next_w < 8 || next_h < 8 {
                break;
            }
            if count == self.levels.len() {
                self.levels.push(PyramidLevel {
                    width: next_w,
                    height: next_h,
                    data: vec![0u8; next_w * next_h],
                });
            } else {
                let lvl = &mut self.levels[count];
                lvl.width = next_w;
                lvl.height = next_h;
                lvl.data.resize(next_w * next_h, 0);
            }

            let (left, right) = self.levels.split_at_mut(count);
            let prev = &left[count - 1];
            let dst = &mut right[0];
            downsample_2x(&prev.data, prev.width, prev.height, &mut dst.data, dst.width, dst.height);
            count += 1;
        }
        self.levels.truncate(count);
    }

    /// Number of levels in the pyramid.
    #[inline]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Returns `true` if the pyramid has no levels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }
}

/// 2x box downsample with edge clamping for odd dimensions.
pub fn downsample_2x(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) {
    let full_pairs = src_w / 2;
    let has_odd_w = src_w & 1 != 0;

    for y in 0..dst_h {
        let sy0 = y * 2;
        let sy1 = (sy0 + 1).min(src_h - 1);
        let row0 = &src[sy0 * src_w..sy0 * src_w + src_w];
        let row1 = &src[sy1 * src_w..sy1 * src_w + src_w];
        let out_row = &mut dst[y * dst_w..y * dst_w + dst_w];

        let r0_pairs = row0.chunks_exact(2);
        let r1_pairs = row1.chunks_exact(2);
        for ((p0, p1), out) in r0_pairs.zip(r1_pairs).zip(out_row.iter_mut()) {
            let sum = p0[0] as u32 + p0[1] as u32 + p1[0] as u32 + p1[1] as u32;
            *out = ((sum + 2) >> 2) as u8;
        }
        if has_odd_w && full_pairs < dst_w {
            let sx = src_w - 1;
            let sum = (row0[sx] as u32 + row1[sx] as u32) * 2;
            out_row[full_pairs] = ((sum + 2) >> 2) as u8;
        }
    }
}
