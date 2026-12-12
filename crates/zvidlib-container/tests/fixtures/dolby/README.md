# AC-3 and E-AC-3 fixtures

`tests/ac3_demux.rs` and the `mp4_demux` unit tests demux these (#806).
zvidlib has no AC-3 or E-AC-3 decoder, so they check the demuxed codec,
channels, sample rate, configuration and packets only. Each is half a second
of a 440 Hz tone, made offline with FFmpeg, which is not a build, test or
runtime dependency:

```sh
gen() {
  ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=$1:duration=0.5" \
    -af "aformat=channel_layouts=$2" -c:a $3 -b:a $4 \
    -map_metadata -1 -fflags +bitexact -flags:a +bitexact $5
}
gen 48000 stereo ac3 96k ac3_stereo_48k.mp4
gen 48000 stereo ac3 96k ac3_stereo_48k.mkv
gen 44100 5.1 ac3 192k ac3_5.1_44k.mp4
gen 44100 5.1 ac3 192k ac3_5.1_44k.mkv
gen 48000 5.1 eac3 192k eac3_5.1_48k.mp4
gen 48000 5.1 eac3 192k eac3_5.1_48k.mkv
```

The MP4s carry `ac-3` and `ec-3` sample entries with `dac3` and `dec3` boxes;
the Matroska files carry `A_AC3` and `A_EAC3` tracks with no `CodecPrivate`,
whose configuration is read from the first sync frames.

`eac3_5.1_48k_cued.mkv` adds a 32x32 VP8 track with a key frame every two
frames, and `Cues`, so `WebmCuedIndex` indexes it span by span:

```sh
ffmpeg -f lavfi -i "color=c=gray:s=32x32:r=8:d=1" \
  -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=1" \
  -af "aformat=channel_layouts=5.1" -c:v libvpx -g 2 -b:v 20k \
  -c:a eac3 -b:a 192k -cluster_time_limit 250 \
  -map_metadata -1 -fflags +bitexact -flags +bitexact eac3_5.1_48k_cued.mkv
```
