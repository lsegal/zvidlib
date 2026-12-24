# Resource-bound corpus

Malformed media that once made, or was built to make, a demuxer or decoder
allocate far more than its input's size. `tests/resource_bounds.rs` runs every
file here through every container entry point, as it is and as a seed for its
mutation pass, and fails if any breaks the bound (#949).

- `mp4-948-*`: the #948 patterns. Flags-0 `trun` boxes that each declare the
  per-track sample limit, in one `traf` or across `moof`s, and fixed-size
  `stsz` tables in one track and across 64.
- `webm-*`: element and laced-block sizes at the element limit over truncated
  payloads, and blocks of 256 one-byte fixed-laced frames.

Add a file here whenever a mutation, a fuzzer or a report finds an input that
breaks a bound, so it stays fixed.
