//! An MSB-first bit reader over one AC-3 sync frame.

use crate::{Error, ErrorKind, Result};

pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    /// Reads `count` bits, at most 32, as an unsigned integer.
    pub(crate) fn read(&mut self, count: u32) -> Result<u32> {
        debug_assert!(count <= 32);
        let end = self.position + count as usize;
        if end > self.data.len() * 8 {
            return Err(Error::new(
                ErrorKind::Codec,
                "AC-3 frame ends before its audio blocks do",
            ));
        }
        let mut value = 0_u32;
        for bit in self.position..end {
            let byte = self.data[bit >> 3];
            value = (value << 1) | u32::from((byte >> (7 - (bit & 7))) & 1);
        }
        self.position = end;
        Ok(value)
    }

    pub(crate) fn flag(&mut self) -> Result<bool> {
        Ok(self.read(1)? == 1)
    }

    /// Reads `count` bits as a two's-complement signed integer.
    pub(crate) fn read_signed(&mut self, count: u32) -> Result<i32> {
        let value = self.read(count)?;
        let shift = 32 - count;
        Ok(((value << shift) as i32) >> shift)
    }

    pub(crate) fn skip(&mut self, count: usize) -> Result<()> {
        let end = self.position + count;
        if end > self.data.len() * 8 {
            return Err(Error::new(
                ErrorKind::Codec,
                "AC-3 frame ends before its audio blocks do",
            ));
        }
        self.position = end;
        Ok(())
    }
}
