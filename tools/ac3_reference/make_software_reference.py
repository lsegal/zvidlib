#!/usr/bin/env python3
"""Writes the pure-Rust AC-3 and E-AC-3 decoders' FFmpeg reference windows.

`tools/ac3_reference/make_reference.py` writes the reference the
AudioToolbox backend's test uses, from FFmpeg's ordinary decode; this one
writes the crate's, `tests/software_ac3_decoder.rs`'s and
`tests/software_eac3_decoder.rs`'s.

For each AC-3 and E-AC-3 fixture, in the order its test lists them, FFmpeg decodes the
whole stream, and three 512-frame windows of the decode are written as
interleaved little-endian f32: the first window, one starting at half the
length plus 333 frames, and the last full window.

FFmpeg decodes with consistent noise generation (`-cons_noisegen 1`), which
seeds each frame's dither from the frame's own bytes. zvidlib's decoder
seeds its dither the same way, so its output matches FFmpeg's to within
float rounding wherever a decode starts.

FFmpeg is only the offline reference here; it is not a build, test or runtime
dependency. Decode each fixture with FFmpeg into a scratch directory, then run
this from the repository root with that directory:

    mkdir -p /tmp/ac3_reference
    for fixture in crates/zvidlib-ac3-decoder/tests/fixtures/*.ac3 \\
        crates/zvidlib-ac3-decoder/tests/fixtures/*.eac3; do
      ffmpeg -v error -cons_noisegen 1 -i "$fixture" -f f32le \\
        "/tmp/ac3_reference/$(basename "${fixture%.*}").f32"
    done
    for fixture in crates/zvidlib-container/tests/fixtures/dolby/ac3_* \\
        crates/zvidlib-container/tests/fixtures/dolby/eac3_5.1_48k.m* \\
        crates/zvidlib-ac3-decoder/tests/fixtures/eac3_7_1_48k.m*; do
      name=$(basename "${fixture%.*}")_${fixture##*.}
      ffmpeg -v error -cons_noisegen 1 -i "$fixture" -f f32le \\
        "/tmp/ac3_reference/$name.f32"
    done
    python3 tools/ac3_reference/make_software_reference.py /tmp/ac3_reference

FFmpeg trims the MP4 and Matroska fixtures from #806 as their containers
say, which is the presentation timeline zvidlib's `AudioSampleReader`
returns. The raw `.ac3` and `.eac3` fixtures are not trimmed.

The E-AC-3 fixtures and their windows are from #883. FFmpeg's E-AC-3
encoder wrote two, `-fflags +bitexact -flags:a +bitexact` added to its
commands below; the rest come from the crate's test-only stream writer,
`src/eac3_writer.rs`, as `tests/fixtures/README.md` describes. The
seeded dither reads a whole packet, and FFmpeg's parser makes each raw
E-AC-3 independent frame and the dependent frames after it one packet, so
the crate's test decodes the raw fixtures in packets of the same frames.

    D=crates/zvidlib-ac3-decoder/tests/fixtures
    ffmpeg -f lavfi -i "anoisesrc=d=0.3:c=pink:r=48000:a=0.3:seed=7" \\
      -f lavfi -i "sine=frequency=440:duration=0.3:sample_rate=48000" \\
      -filter_complex "[0][1]amerge=inputs=2" \\
      -c:a eac3 -b:a 192k $D/eac3_stereo_48k.eac3
    ffmpeg -f lavfi -i "anoisesrc=d=0.3:c=pink:r=48000:a=0.3:seed=11" \\
      -af "pan=5.1(side)|FL=c0|FR=0.5*c0|FC=0.3*c0|LFE=0.8*c0|SL=0.2*c0|SR=-0.4*c0" \\
      -c:a eac3 -b:a 384k $D/eac3_5_1_48k.eac3
    for ext in mp4 mkv; do
      ffmpeg -i $D/eac3_7_1_48k.eac3 -c copy -map_metadata -1 \\
        -fflags +bitexact -flags:a +bitexact $D/eac3_7_1_48k.$ext
    done

The raw AC-3 fixtures themselves are FFmpeg's AC-3 encoder's output:

    D=crates/zvidlib-ac3-decoder/tests/fixtures
    ffmpeg -f lavfi -i "sine=frequency=1000:duration=0.2:sample_rate=32000" \\
      -c:a ac3 -b:a 64k $D/ac3_mono_32k.ac3
    ffmpeg -f lavfi -i "anoisesrc=d=0.2:c=pink:r=48000:a=0.3:seed=7" \\
      -f lavfi -i "sine=frequency=440:duration=0.2:sample_rate=48000" \\
      -filter_complex "[0][1]amerge=inputs=2" \\
      -c:a ac3 -b:a 192k -channel_coupling 1 $D/ac3_stereo_coupled_48k.ac3
    ffmpeg -f lavfi -i "anoisesrc=d=0.2:c=pink:r=44100:a=0.3:seed=9" \\
      -af "pan=FL+FR+LFE+BC|FL=c0|FR=-0.6*c0|LFE=0.8*c0|BC=0.3*c0" \\
      -c:a ac3 -b:a 192k $D/ac3_2_1_lfe_44k.ac3
    ffmpeg -f lavfi -i "anoisesrc=d=0.2:c=pink:r=48000:a=0.3:seed=11" \\
      -af "pan=5.1(side)|FL=c0|FR=0.5*c0|FC=0.3*c0|LFE=0.8*c0|SL=0.2*c0|SR=-0.4*c0" \\
      -c:a ac3 -b:a 384k $D/ac3_5_1_48k.ac3

FFmpeg's encoder never switches a block to the 256-point transform and cannot
write dual mono (1+1, `acmod` 0), so those two fixtures come from Aften 0.0.8
(https://aften.sourceforge.net/, LGPL-2.1), built from its source with
`aften-dual-mono-dynrng2.patch` beside this script applied. The patch gives
each dual-mono program its own dynamic range gain, which stock Aften copies
from the first program to the second, and adds the build fix Homebrew applies
for non-x86 hosts. Aften's threaded encoder hangs on macOS, so it runs with
one thread:

    tar xf aften-0.0.8.tar.bz2
    patch -d aften-0.0.8 -p1 < tools/ac3_reference/aften-dual-mono-dynrng2.patch
    cmake -S aften-0.0.8 -B aften-build -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    make -C aften-build aften_exe
    AFTEN="aften-build/aften -threads 1"
    ffmpeg -f lavfi -i "anoisesrc=d=0.25:c=white:r=48000:a=0.02:seed=5" \\
      -f lavfi -i "aevalsrc=exprs='if(lt(mod(t\\,0.06)\\,0.03)\\,(random(0)-0.5)*1.6*exp(-mod(t\\,0.06)*120)*gte(mod(t\\,0.06)\\,0.01)\\,0)|0.6*sin(2*PI*660*t)*gte(mod(t+0.02\\,0.07)\\,0.035)':s=48000:d=0.25" \\
      -filter_complex "[0]asplit[n1][n2];[1]channelsplit[a][b];[a][n1]amix=inputs=2:normalize=0[l];[b][n2]amix=inputs=2:normalize=0[r];[l][r]join=inputs=2:channel_layout=stereo" \\
      -c:a pcm_s16le /tmp/blksw.wav
    $AFTEN -s 1 -b 192 /tmp/blksw.wav $D/ac3_stereo_blksw_48k.ac3
    ffmpeg -f lavfi -i "anoisesrc=d=0.25:c=pink:r=44100:a=0.4:seed=13" \\
      -f lavfi -i "sine=frequency=330:duration=0.25:sample_rate=44100" \\
      -filter_complex "[1]volume=0.05[q];[0][q]amerge=inputs=2" \\
      -c:a pcm_s16le /tmp/dual.wav
    $AFTEN -acmod 0 -dynrng 0 -b 128 /tmp/dual.wav $D/ac3_dual_mono_44k.ac3

The noise bed under the block-switching fixture's bursts matters: Aften's
transient detector never switches a block whose preceding half is
near-silent.
"""

import os
import struct
import sys

# (output, [(fixture, channels)]), each fixture list in its test's order.
GROUPS = [
    (
        "crates/zvidlib-ac3-decoder/tests/fixtures/ac3_reference.bin",
        [
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_mono_32k.ac3", 1),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_stereo_coupled_48k.ac3", 2),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_2_1_lfe_44k.ac3", 4),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_5_1_48k.ac3", 6),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_stereo_blksw_48k.ac3", 2),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_dual_mono_44k.ac3", 2),
        ],
    ),
    (
        "crates/zvidlib-ac3-decoder/tests/fixtures/eac3_reference.bin",
        [
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_stereo_48k.eac3", 2),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_5_1_48k.eac3", 6),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_aht_stereo_48k.eac3", 2),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_spx_5_1_48k.eac3", 6),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_7_1_48k.eac3", 8),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_mono_1blk_44k.eac3", 1),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_2_1_lfe_3blk_32k.eac3", 4),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_dual_mono_2blk_48k.eac3", 2),
        ],
    ),
    (
        "tests/fixtures/codec/eac3_software_reference.bin",
        [
            ("crates/zvidlib-container/tests/fixtures/dolby/eac3_5.1_48k.mp4", 6),
            ("crates/zvidlib-container/tests/fixtures/dolby/eac3_5.1_48k.mkv", 6),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_7_1_48k.mp4", 8),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/eac3_7_1_48k.mkv", 8),
        ],
    ),
    (
        "tests/fixtures/codec/ac3_software_reference.bin",
        [
            ("crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mp4", 2),
            ("crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mkv", 2),
            ("crates/zvidlib-container/tests/fixtures/dolby/ac3_5.1_44k.mp4", 6),
            ("crates/zvidlib-container/tests/fixtures/dolby/ac3_5.1_44k.mkv", 6),
        ],
    ),
]
WINDOW = 512


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: make_software_reference.py DECODED_DIRECTORY")
    for output, fixtures in GROUPS:
        out = bytearray()
        for path, channels in fixtures:
            stem, extension = os.path.splitext(os.path.basename(path))
            raw = extension in (".ac3", ".eac3")
            name = stem if raw else f"{stem}_{extension[1:]}"
            pcm = open(os.path.join(sys.argv[1], name + ".f32"), "rb").read()
            samples = struct.unpack(f"<{len(pcm) // 4}f", pcm)
            length = len(samples) // channels
            for start in (0, length // 2 + 333, length - WINDOW):
                window = samples[start * channels : (start + WINDOW) * channels]
                out += struct.pack(f"<{len(window)}f", *window)
            print(f"{path}: length {length}")
        open(output, "wb").write(out)


if __name__ == "__main__":
    main()
