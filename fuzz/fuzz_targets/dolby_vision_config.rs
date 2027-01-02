//! The Dolby Vision decoder configuration record parser, on its own and
//! wrapped as a `dvcC`/`dvvC`/`dvwC` box.

#![no_main]

use libfuzzer_sys::fuzz_target;
use zvidlib::dolby_vision::DolbyVisionConfig;

fuzz_target!(|data: &[u8]| {
    if let Ok(config) = DolbyVisionConfig::parse(data) {
        // Every parsed record names a profile.
        let _ = config.profile_kind().to_string();
    }
    let _ = DolbyVisionConfig::from_box(data);
});
