#!/bin/sh
# Builds the C reference encoders the Vorbis encoder port is checked against,
# into target/vorbis-ref/.
#
#   VORBIS=path/to/libvorbis-1.3.7 OGG=path/to/libogg-1.3.5 \
#     sh tools/vorbis_encoder/build_ref.sh
#
#   ref_enc.exe        unmodified libvorbis 1.3.7 + libogg 1.3.5 as gcc builds it
#                          on this host. On Windows (_WIN32) libvorbis' os.h replaces
#                          rint(x) by floor((x)+0.5f) (round-half-up).
#   ref_enc_posix.exe  the same sources with two minimal patches that make the
#                          Windows/mingw build behave like libvorbis on LP64 POSIX
#                          systems (Linux, macOS, BSD), which is what the Rust port
#                          reproduces (see crates/zvidlib-vorbis-encoder/src/vorbis_encoder/os.rs):
#                          1. os.h: the Windows-only `#define rint(x) (floor((x)+0.5f))`
#                             is removed, so rint() is C99 rint (round-half-even);
#                          2. scales.h: toBARK's `(n)*(n)` is evaluated in 64 bits
#                             (`(long long)(n)*(n)`), as with LP64 `long`; with the
#                             32-bit Windows `long` it overflows for sample rates above
#                             ~92.7 kHz.
#
# Flags: -O2, no -ffast-math, no -march (x86-64 SSE2 baseline, no FMA contraction).
set -e
TOOLS=$(cd "$(dirname "$0")" && pwd)
HERE=$(cd "$TOOLS/../.." && pwd)
: "${VORBIS:?set VORBIS to an unpacked libvorbis-1.3.7 source release}"
: "${OGG:?set OGG to an unpacked libogg-1.3.5 source release}"
OUT=$HERE/target/vorbis-ref
mkdir -p "$OUT/posix_lib" "$OUT/include/ogg"
# libogg's configure normally writes this; the build needs nothing but the
# fixed-width typedefs.
cat > "$OUT/include/ogg/config_types.h" <<'EOF'
#ifndef __CONFIG_TYPES_H__
#define __CONFIG_TYPES_H__
#include <stdint.h>
typedef int16_t ogg_int16_t;
typedef uint16_t ogg_uint16_t;
typedef int32_t ogg_int32_t;
typedef uint32_t ogg_uint32_t;
typedef int64_t ogg_int64_t;
typedef uint64_t ogg_uint64_t;
#endif
EOF
# cc_ref OUTPUT MAIN LIBDIR SOURCES...: compiles one reference binary against
# libogg and the libvorbis headers, with LIBDIR as the libvorbis lib/ include
# path. Source lists travel as positional parameters so paths stay quoted.
cc_ref() {
  out=$1 main=$2 libdir=$3
  shift 3
  gcc -O2 -std=gnu99 -w \
    -I"$OUT/include" -I"$OGG/include" -I"$VORBIS/include" -I"$libdir" \
    -o "$out" "$main" "$@" "$OGG/src/bitwise.c" "$OGG/src/framing.c" -lm
  echo "built $out"
}

set --
for f in "$VORBIS"/lib/*.c; do
  case "$(basename "$f")" in
    psytune.c|barkmel.c|tone.c|vorbisfile.c) ;;
    *) set -- "$@" "$f" ;;
  esac
done
cc_ref "$OUT/ref_enc.exe" "$TOOLS/ref_enc.c" "$VORBIS/lib" "$@"

# POSIX-rint variant: copy lib/ (including modes/ and books/) and patch os.h.
rm -rf "$OUT/posix_lib"
cp -r "$VORBIS/lib" "$OUT/posix_lib"
sed -i 's|^#  define rint(x)   (floor((x)+0.5f))$|/* rint define removed by build_ref.sh */|' "$OUT/posix_lib/os.h"
grep -q "rint define removed" "$OUT/posix_lib/os.h" || { echo "os.h patch failed"; exit 1; }
sed -i 's|atan((n)\*(n)\*1.85e-8f)|atan((long long)(n)*(n)*1.85e-8f)|' "$OUT/posix_lib/scales.h"
grep -q "atan((long long)(n)\*(n)\*1.85e-8f)" "$OUT/posix_lib/scales.h" || { echo "scales.h patch failed"; exit 1; }
# Swap each libvorbis source for its posix_lib copy. The for list is expanded
# before the loop runs, so appending and then shifting the originals is safe.
n=$#
for f in "$@"; do set -- "$@" "$OUT/posix_lib/$(basename "$f")"; done
shift "$n"
cc_ref "$OUT/ref_enc_posix.exe" "$TOOLS/ref_enc.c" "$OUT/posix_lib" "$@"

# bitrate -> quality reference table (used to build the unit-test fixture in
# crates/zvidlib-vorbis-encoder/src/vorbis_encoder/test_fixtures.rs)
n=$#
for f in "$@"; do
  case "$(basename "$f")" in vorbisenc.c) ;; *) set -- "$@" "$f" ;; esac
done
shift "$n"
cc_ref "$OUT/ref_bitrate.exe" "$TOOLS/ref_bitrate.c" "$OUT/posix_lib" "$@"
