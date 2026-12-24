//! MPEG audio frame-header parsing over every header word. The Xing, Info
//! and LAME-tag parsing behind it is reached through the demuxers, on the
//! `mp3_lame_info_*` fixtures and their mutations in [`crate::mutate`].

use crate::Case;
use zvidlib::Mp3FrameHeader;

pub fn cases() -> Vec<Case> {
    vec![Case::new("mp3/every-frame-header", &[], |meter| {
        for fields in 0..=u16::MAX {
            // The sync word, then every version, layer, protection,
            // bitrate, sample rate, padding, private and channel mode.
            let header = (0xffe0_0000 | u32::from(fields) << 5).to_be_bytes();
            meter.measure("mp3/every-frame-header", header.len(), || {
                for cut in 0..=header.len() {
                    let _ = Mp3FrameHeader::parse(&header[..cut]);
                }
            });
        }
    })]
}
