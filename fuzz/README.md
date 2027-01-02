# Fuzz targets

[cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) targets for zvidlib's
parsers of untrusted input. This package is not a member of the repository's
workspace, so `cargo build` and `cargo test` at the root never build it.

| Target | Parser |
| --- | --- |
| `dolby_vision_rpu` | The Dolby Vision RPU parsers and writers (HEVC NAL 62, AV1 T.35, #977). Needs `--features rpu`, which links the root crate and so, on Linux, ALSA (`libasound2-dev`) |
| `dolby_vision_config` | `DolbyVisionConfig::parse` and `DolbyVisionConfig::from_box` (`dvcC`/`dvvC`/`dvwC`, #976) |
| `dovi_descriptor` | `DolbyVisionDescriptor::parse` (MPEG-TS DOVI descriptor, #976) |

Run one with the nightly toolchain:

```sh
cargo install cargo-fuzz
cd fuzz
cargo +nightly fuzz run dolby_vision_config -- -max_total_time=60
```

An input a target finds that panics or allocates without bound belongs in
`tests/resource_bounds/corpus/` too, so the resource-bound matrix keeps it
fixed; see `tests/resource_bounds/corpus/README.md`.
