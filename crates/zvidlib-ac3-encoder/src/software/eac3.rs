//! The E-AC-3 sync frame headers (ETSI TS 102 366 Annex E sections E.1.2.2
//! and E.1.2.3): `bsi` and `audfrm`.
//!
//! The encoder writes plain E-AC-3: per-block exponent strategies, block
//! switching, and the frame's one SNR offset in `audfrm`; the default bit
//! allocation parameters and fast gain; and no coupling, spectral extension,
//! adaptive hybrid transform, transient pre-noise processing, delta bit
//! allocation or metadata.

use super::bits::BitWriter;
use super::exponents::REUSE;
use super::frame::Layout;

/// The `bsid` of E-AC-3.
pub(crate) const BSID: u8 = 16;
/// `dialnorm` 31: -31 dBFS, no dialogue normalization gain.
const DIALNORM: u32 = 31;

/// What one E-AC-3 sync frame's headers describe.
pub(crate) struct Frame<'a> {
    pub(crate) layout: &'a Layout,
    pub(crate) fscod: u8,
    pub(crate) blocks: usize,
    /// The frame's length in 16-bit words.
    pub(crate) words: usize,
    /// A dependent substream's channel map (Table E.1.4), or `None` for the
    /// independent substream.
    pub(crate) dependent: Option<u16>,
}

impl Frame<'_> {
    fn independent(&self) -> bool {
        self.dependent.is_none()
    }

    /// `syncinfo` and `bsi`.
    pub(crate) fn write_bsi(&self, w: &mut BitWriter) {
        w.put(16, 0x0b77);
        w.put(2, u32::from(!self.independent())); // strmtyp
        w.put(3, 0); // substreamid
        w.put(11, self.words as u32 - 1); // frmsiz
        w.put(2, u32::from(self.fscod));
        w.put(2, blocks_code(self.blocks)); // numblkscod
        w.put(3, u32::from(self.layout.acmod));
        w.flag(self.layout.lfe);
        w.put(5, u32::from(BSID));
        w.put(5, DIALNORM);
        w.flag(false); // compre
        if let Some(map) = self.dependent {
            w.flag(true); // chanmape
            w.put(16, u32::from(map));
        }
        w.flag(false); // mixmdate
        w.flag(false); // infomdate
        if self.independent() && self.blocks != 6 {
            w.flag(true); // convsync
        }
        w.flag(false); // addbsie
    }

    /// `audfrm`, with each coded channel's exponent strategy per block, in
    /// coding order with the LFE channel last, and SNR offset code `snr`.
    pub(crate) fn write_audio_frame(&self, w: &mut BitWriter, strategies: &[[u8; 6]], snr: u32) {
        if self.blocks == 6 {
            w.flag(true); // expstre: per-block strategies
            w.flag(false); // ahte
        }
        w.put(2, 0); // snroffststr: one SNR offset for the frame
        w.flag(false); // transproce
        w.flag(true); // blkswe
        w.flag(false); // dithflage: dither every channel
        w.flag(false); // bamode: default bit allocation parameters
        w.flag(false); // frmfgaincode: default fast gain
        w.flag(false); // dbaflde
        w.flag(false); // skipflde
        w.flag(false); // spxattene
        if self.layout.acmod > 1 {
            for block in 0..self.blocks {
                if block > 0 {
                    w.flag(false); // cplstre
                } else {
                    w.flag(false); // cplinu
                }
            }
        }
        let full_bandwidth = self.layout.full_bandwidth();
        for block in 0..self.blocks {
            for channel in &strategies[..full_bandwidth] {
                w.put(2, u32::from(channel[block])); // chexpstr
            }
        }
        if self.layout.lfe {
            for &strategy in &strategies[full_bandwidth][..self.blocks] {
                w.flag(strategy != REUSE); // lfeexpstr
            }
        }
        if self.independent() {
            if self.blocks == 6 {
                w.put(5 * full_bandwidth as u32, 0); // convexpstr
            } else {
                w.flag(false); // convexpstre
            }
        }
        w.put(6, snr >> 4); // frmcsnroffst
        w.put(4, snr & 15); // frmfsnroffst
        if self.blocks > 1 {
            w.flag(false); // blkstrtinfoe
        }
    }
}

/// The `numblkscod` of a frame of `blocks` audio blocks.
pub(crate) fn blocks_code(blocks: usize) -> u32 {
    match blocks {
        1 => 0,
        2 => 1,
        3 => 2,
        _ => 3,
    }
}
