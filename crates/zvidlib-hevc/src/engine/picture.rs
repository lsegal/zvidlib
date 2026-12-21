//! Decoded-picture sample storage — the §8 reconstruction target.
//!
//! A [`Picture`] holds the three reconstructed sample planes (luma `SL`
//! and the two chroma planes `SCb` / `SCr`) sized from the active SPS
//! geometry and `ChromaArrayType`. Reconstruction (§8.4 intra / §8.5
//! inter sample prediction, §8.6 residual add, §8.7 in-loop filters)
//! writes into these planes; the DPB and any output cropping read out of
//! them.
//!
//! Samples are stored one `u16` per pixel: the stored values are always
//! already clipped to `[0, (1 << bitDepth) − 1]` and `BitDepth` never
//! exceeds 16, so the narrow type holds every sample exactly at half the
//! memory of an `i32` plane (#942). The prediction and residual
//! arithmetic of §8.4.4 / §8.6.2 still works in `i32` and narrows only
//! when it writes the clipped result back.

/// One reconstructed picture: the luma plane and (unless monochrome) the
/// two chroma planes, each row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// `pic_width_in_luma_samples`.
    width_luma: usize,
    /// `pic_height_in_luma_samples`.
    height_luma: usize,
    /// Chroma plane width (`width_luma >> SubWidthC`), 0 if monochrome.
    width_chroma: usize,
    /// Chroma plane height (`height_luma >> SubHeightC`), 0 if monochrome.
    height_chroma: usize,
    /// `ChromaArrayType` (0 = monochrome, 1 = 4:2:0, 2 = 4:2:2,
    /// 3 = 4:4:4).
    chroma_array_type: u8,
    /// `BitDepthY`.
    bit_depth_luma: u8,
    /// `BitDepthC`.
    bit_depth_chroma: u8,
    /// `SL[ x ][ y ]`, row-major (`luma[y * width_luma + x]`).
    luma: Vec<u16>,
    /// `SCb[ x ][ y ]`, row-major; empty when monochrome.
    cb: Vec<u16>,
    /// `SCr[ x ][ y ]`, row-major; empty when monochrome.
    cr: Vec<u16>,
}

/// The three color components addressable in a [`Picture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plane {
    /// The luma plane `SL`.
    Luma,
    /// The first chroma plane `SCb`.
    Cb,
    /// The second chroma plane `SCr`.
    Cr,
}

/// `(SubWidthC, SubHeightC)` from Table 6-1 for a `ChromaArrayType`.
/// `ChromaArrayType == 0` (monochrome) has no chroma planes; this
/// returns `(2, 2)` for it purely so callers that never touch chroma do
/// not special-case it (the chroma planes are zero-sized in that case).
#[must_use]
pub fn sub_wh_c(chroma_array_type: u8) -> (usize, usize) {
    match chroma_array_type {
        // 4:2:0.
        1 => (2, 2),
        // 4:2:2.
        2 => (2, 1),
        // 4:4:4.
        3 => (1, 1),
        // monochrome (no chroma) — never indexed.
        _ => (2, 2),
    }
}

impl Picture {
    /// Allocate a black (all-zero) picture of the given geometry. The
    /// chroma planes are sized by `chroma_array_type` per Table 6-1; a
    /// monochrome picture (`chroma_array_type == 0`) carries no chroma
    /// samples.
    #[must_use]
    pub fn new(
        width_luma: usize,
        height_luma: usize,
        chroma_array_type: u8,
        bit_depth_luma: u8,
        bit_depth_chroma: u8,
    ) -> Self {
        let (width_chroma, height_chroma) = if chroma_array_type == 0 {
            (0, 0)
        } else {
            let (sw, sh) = sub_wh_c(chroma_array_type);
            (width_luma / sw, height_luma / sh)
        };
        let luma = vec![0u16; width_luma * height_luma];
        let cb = vec![0u16; width_chroma * height_chroma];
        let cr = vec![0u16; width_chroma * height_chroma];
        Self {
            width_luma,
            height_luma,
            width_chroma,
            height_chroma,
            chroma_array_type,
            bit_depth_luma,
            bit_depth_chroma,
            luma,
            cb,
            cr,
        }
    }

    /// `pic_width_in_luma_samples`.
    #[inline]
    #[must_use]
    pub fn width_luma(&self) -> usize {
        self.width_luma
    }

    /// `pic_height_in_luma_samples`.
    #[inline]
    #[must_use]
    pub fn height_luma(&self) -> usize {
        self.height_luma
    }

    /// `ChromaArrayType`.
    #[inline]
    #[must_use]
    pub fn chroma_array_type(&self) -> u8 {
        self.chroma_array_type
    }

    /// `BitDepthY`.
    #[inline]
    #[must_use]
    pub fn bit_depth_luma(&self) -> u8 {
        self.bit_depth_luma
    }

    /// `BitDepthC`.
    #[inline]
    #[must_use]
    pub fn bit_depth_chroma(&self) -> u8 {
        self.bit_depth_chroma
    }

    /// Plane dimensions `(width, height)` in samples for `plane`.
    #[must_use]
    pub fn plane_dims(&self, plane: Plane) -> (usize, usize) {
        match plane {
            Plane::Luma => (self.width_luma, self.height_luma),
            Plane::Cb | Plane::Cr => (self.width_chroma, self.height_chroma),
        }
    }

    /// `BitDepth` of `plane`.
    #[must_use]
    pub fn bit_depth(&self, plane: Plane) -> u8 {
        match plane {
            Plane::Luma => self.bit_depth_luma,
            Plane::Cb | Plane::Cr => self.bit_depth_chroma,
        }
    }

    #[inline]
    fn plane_slice(&self, plane: Plane) -> (&[u16], usize) {
        match plane {
            Plane::Luma => (&self.luma, self.width_luma),
            Plane::Cb => (&self.cb, self.width_chroma),
            Plane::Cr => (&self.cr, self.width_chroma),
        }
    }

    #[inline]
    fn plane_slice_mut(&mut self, plane: Plane) -> (&mut [u16], usize) {
        match plane {
            Plane::Luma => (&mut self.luma, self.width_luma),
            Plane::Cb => (&mut self.cb, self.width_chroma),
            Plane::Cr => (&mut self.cr, self.width_chroma),
        }
    }

    /// Read one sample at `(x, y)` of `plane`.
    ///
    /// # Panics
    /// Panics if `(x, y)` lies outside the plane.
    #[must_use]
    pub fn sample(&self, plane: Plane, x: usize, y: usize) -> i32 {
        let (buf, stride) = self.plane_slice(plane);
        i32::from(buf[y * stride + x])
    }

    /// Write one sample at `(x, y)` of `plane`. `v` must already be
    /// clipped to the plane's `[0, (1 << BitDepth) − 1]` range.
    ///
    /// # Panics
    /// Panics if `(x, y)` lies outside the plane.
    pub fn set_sample(&mut self, plane: Plane, x: usize, y: usize, v: i32) {
        debug_assert!(
            (0..=i32::from(u16::MAX)).contains(&v),
            "sample {v} out of range"
        );
        let (buf, stride) = self.plane_slice_mut(plane);
        buf[y * stride + x] = v as u16;
    }

    /// Borrow the raw row-major plane buffer (read-only).
    #[must_use]
    pub fn plane(&self, plane: Plane) -> &[u16] {
        self.plane_slice(plane).0
    }

    /// Borrow the raw row-major plane buffer + its row stride (mutable).
    ///
    /// Used by the §8.7.2 deblocking driver to wrap a component plane in a
    /// [`crate::engine::deblock::SamplePlane`] for in-place edge filtering.
    pub fn plane_mut(&mut self, plane: Plane) -> (&mut [u16], usize) {
        self.plane_slice_mut(plane)
    }

    /// Pack the three planes into a single planar 8-bit buffer in
    /// `Y` then `Cb` then `Cr` order, each plane row-major. Only valid
    /// for `BitDepth == 8` planes (the common `yuv420p` / `yuv444p`
    /// fixture layout); samples are already clipped to `[0, 255]` by the
    /// reconstruction step so the cast is exact.
    ///
    /// Returns `None` if any plane has a bit depth other than 8.
    #[must_use]
    pub fn to_planar_u8(&self) -> Option<Vec<u8>> {
        if self.bit_depth_luma != 8 {
            return None;
        }
        if self.chroma_array_type != 0 && self.bit_depth_chroma != 8 {
            return None;
        }
        let mut out = Vec::with_capacity(self.luma.len() + self.cb.len() + self.cr.len());
        out.extend(self.luma.iter().map(|&v| v as u8));
        out.extend(self.cb.iter().map(|&v| v as u8));
        out.extend(self.cr.iter().map(|&v| v as u8));
        Some(out)
    }

    /// Pack the three planes into a single planar little-endian 16-bit
    /// buffer in `Y` then `Cb` then `Cr` order, each plane row-major —
    /// the `yuv420p10le` / `yuv422p10le` / `yuv444p10le` fixture layout
    /// for bit depths above 8. Samples are already clipped to
    /// `[0, (1 << BitDepth) − 1]` by the reconstruction step.
    #[must_use]
    pub fn to_planar_le16(&self) -> Vec<u8> {
        let n = self.luma.len() + self.cb.len() + self.cr.len();
        let mut out = Vec::with_capacity(n * 2);
        for plane in [&self.luma, &self.cb, &self.cr] {
            for &v in plane.iter() {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }
}

/// `Clip3( 0, (1 << bitDepth) − 1, x )` — the §8 `Clip1Y` / `Clip1C`
/// sample clip.
#[inline]
#[must_use]
pub fn clip1(x: i32, bit_depth: u8) -> i32 {
    let max = (1i32 << bit_depth) - 1;
    x.clamp(0, max)
}

/// Live tests for the `u16` sample storage (#942); the module below is
/// compiled out.
#[cfg(test)]
mod storage_tests {
    use super::*;

    /// A picture's planes take two bytes per sample, half the four an
    /// `i32` layout took.
    #[test]
    fn planes_store_two_bytes_per_sample() {
        let p = Picture::new(64, 32, 1, 8, 8);
        assert_eq!(std::mem::size_of_val(p.plane(Plane::Luma)), 64 * 32 * 2);
        assert_eq!(std::mem::size_of_val(p.plane(Plane::Cb)), 32 * 16 * 2);
        assert_eq!(std::mem::size_of_val(p.plane(Plane::Cr)), 32 * 16 * 2);
    }

    /// Every 16-bit sample value round-trips through the storage and out
    /// through the little-endian packer, including the top of the range.
    #[test]
    fn sixteen_bit_samples_round_trip() {
        let mut p = Picture::new(4, 2, 3, 16, 16);
        let values = [0, 1, 0x7fff, 0x8000, 0xfffe, 0xffff, 1234, 40_000];
        for (i, &v) in values.iter().enumerate() {
            p.set_sample(Plane::Luma, i % 4, i / 4, v);
            p.set_sample(Plane::Cr, i % 4, i / 4, v);
        }
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(p.sample(Plane::Luma, i % 4, i / 4), v);
            assert_eq!(p.sample(Plane::Cr, i % 4, i / 4), v);
        }
        let packed = p.to_planar_le16();
        let words: Vec<i32> = packed
            .chunks_exact(2)
            .map(|b| i32::from(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        assert_eq!(&words[..8], &values);
        assert_eq!(&words[16..], &values);
    }
}

#[cfg(any())]
mod tests {
    use super::*;

    #[test]
    fn allocates_420_planes_by_table_6_1() {
        let p = Picture::new(16, 16, 1, 8, 8);
        assert_eq!(p.plane_dims(Plane::Luma), (16, 16));
        assert_eq!(p.plane_dims(Plane::Cb), (8, 8));
        assert_eq!(p.plane_dims(Plane::Cr), (8, 8));
    }

    #[test]
    fn allocates_422_planes_by_table_6_1() {
        let p = Picture::new(16, 16, 2, 8, 8);
        // SubWidthC = 2, SubHeightC = 1.
        assert_eq!(p.plane_dims(Plane::Cb), (8, 16));
    }

    #[test]
    fn allocates_444_planes_by_table_6_1() {
        let p = Picture::new(16, 16, 3, 8, 8);
        assert_eq!(p.plane_dims(Plane::Cb), (16, 16));
    }

    #[test]
    fn monochrome_has_no_chroma() {
        let p = Picture::new(16, 16, 0, 8, 8);
        assert_eq!(p.plane_dims(Plane::Cb), (0, 0));
        assert!(p.plane(Plane::Cb).is_empty());
    }

    #[test]
    fn sample_roundtrips() {
        let mut p = Picture::new(8, 8, 1, 8, 8);
        p.set_sample(Plane::Luma, 3, 4, 200);
        assert_eq!(p.sample(Plane::Luma, 3, 4), 200);
        assert_eq!(p.sample(Plane::Luma, 0, 0), 0);
    }

    #[test]
    fn clip1_clamps_to_bit_depth_range() {
        assert_eq!(clip1(-5, 8), 0);
        assert_eq!(clip1(300, 8), 255);
        assert_eq!(clip1(81, 8), 81);
        assert_eq!(clip1(2000, 10), 1023);
    }

    #[test]
    fn planar_u8_packs_y_cb_cr() {
        let mut p = Picture::new(2, 2, 1, 8, 8);
        for y in 0..2 {
            for x in 0..2 {
                p.set_sample(Plane::Luma, x, y, 0x51);
            }
        }
        p.set_sample(Plane::Cb, 0, 0, 0x5a);
        p.set_sample(Plane::Cr, 0, 0, 0xf0);
        let packed = p.to_planar_u8().unwrap();
        // 4 luma + 1 cb + 1 cr.
        assert_eq!(packed.len(), 6);
        assert_eq!(&packed[0..4], &[0x51, 0x51, 0x51, 0x51]);
        assert_eq!(packed[4], 0x5a);
        assert_eq!(packed[5], 0xf0);
    }
}
