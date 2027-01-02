//! The MPEG-2 transport stream `DOVI_video_stream_descriptor` parser.

#![no_main]

use libfuzzer_sys::fuzz_target;
use zvidlib::dolby_vision::DolbyVisionDescriptor;

fuzz_target!(|data: &[u8]| {
    if let Ok(descriptor) = DolbyVisionDescriptor::parse(data) {
        // A descriptor never reads past its declared length.
        assert!(2 + usize::from(data[1]) <= data.len());
        let _ = descriptor.config().profile_kind();
    }
});
