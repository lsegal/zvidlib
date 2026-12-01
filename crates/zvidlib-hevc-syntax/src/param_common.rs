//! Syntax logic shared by the SPS, PPS and slice-header parsers.
//!
//! The SPS and PPS carry structurally identical extension-flag blocks
//! (§7.3.2.2.1 / §7.3.2.3.1), and the PPS and slice header signal the
//! deblocking `beta` / `tC` offsets the same way (§7.3.2.3.1 / §7.3.6.1).

use crate::bitreader::{BitReader, BitReaderError};

/// The four extension-present flags plus `*_extension_4bits` of an SPS or
/// PPS, in bit-stream order (range, multilayer, 3D, SCC).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExtensionPresence {
    pub(crate) range: bool,
    pub(crate) multilayer: bool,
    pub(crate) three_d: bool,
    pub(crate) scc: bool,
    pub(crate) extension_4bits: u8,
}

impl ExtensionPresence {
    /// True when at least one extension flag is set or `extension_4bits`
    /// is non-zero, i.e. when at least one extension body follows.
    pub(crate) fn has_body(self) -> bool {
        self.range || self.multilayer || self.three_d || self.scc || self.extension_4bits != 0
    }

    /// True when the SCC body can be decoded in place: it is signaled
    /// and no still-opaque multilayer / 3D body precedes it.
    pub(crate) fn scc_decodable_in_place(self) -> bool {
        self.scc && !self.multilayer && !self.three_d
    }

    /// True when an extension body still follows the (range + optionally
    /// SCC) bodies decoded in place — a multilayer / 3D body, the
    /// `*_extension_data_flag` while-loop, or an SCC body whose
    /// multilayer / 3D predecessor kept it opaque.
    pub(crate) fn has_opaque_body_after_decoded(self) -> bool {
        if self.multilayer || self.three_d {
            // The first un-decoded body is the multilayer / 3D one;
            // everything from there (incl. any SCC body) is opaque.
            return true;
        }
        // No multilayer / 3D body: SCC (if present) was decoded in
        // place, so only the extension-data while-loop may remain.
        self.extension_4bits != 0
    }
}

/// Reads the `beta_offset_div2` / `tc_offset_div2` pair (`se(v)`, each
/// range-checked to −6..=6) that follows a deblocking `disabled_flag`.
///
/// When `disabled_flag` is set the offsets are not signaled and are
/// inferred to 0. `fields` names the beta and tC syntax elements for
/// `out_of_range`, which builds the caller's range error.
pub(crate) fn read_deblocking_offsets<E: From<BitReaderError>>(
    br: &mut BitReader<'_>,
    disabled_flag: bool,
    fields: [&'static str; 2],
    out_of_range: fn(&'static str, i64) -> E,
) -> Result<(i8, i8), E> {
    if disabled_flag {
        return Ok((0, 0));
    }
    let mut offsets = [0i8; 2];
    for (offset, field) in offsets.iter_mut().zip(fields) {
        let v = br.se()?;
        if !(-6..=6).contains(&v) {
            return Err(out_of_range(field, v as i64));
        }
        *offset = v as i8;
    }
    Ok((offsets[0], offsets[1]))
}
