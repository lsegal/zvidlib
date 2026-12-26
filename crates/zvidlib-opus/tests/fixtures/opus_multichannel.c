/*
 * Writes the Opus channel mapping family 2, 3 and 255 fixtures: an Ogg Opus
 * file encoded by libopus and libopus's own decode of it, as interleaved
 * 16-bit little-endian PCM with the pre-skip removed and the end trimmed to
 * the encoded length. See README.md for how they were built.
 *
 *   cc -O2 opus_multichannel.c $(pkg-config --cflags --libs opus) -o gen
 *   ./gen <family 2|3|255> <channels> <frames> <out.ogg> <out.s16>
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <opus.h>
#include <opus_multistream.h>
#include <opus_projection.h>

#define RATE 48000
#define FRAME 960
#define MAX_PACKET 65536

static uint32_t crc_table[256];

static void crc_init(void) {
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t r = i << 24;
    for (int j = 0; j < 8; j++) r = (r & 0x80000000u) ? (r << 1) ^ 0x04c11db7u : r << 1;
    crc_table[i] = r;
  }
}

static uint32_t page_sequence;

/* Writes one packet as its own Ogg page. */
static void write_page(FILE *out, const unsigned char *data, size_t length, int64_t granule,
                       int flags) {
  unsigned char header[27 + 255];
  size_t segments = length / 255 + 1;
  if (segments > 255) {
    fprintf(stderr, "packet too long for one page\n");
    exit(1);
  }
  memcpy(header, "OggS", 4);
  header[4] = 0;
  header[5] = (unsigned char)flags;
  for (int i = 0; i < 8; i++) header[6 + i] = (unsigned char)((uint64_t)granule >> (8 * i));
  uint32_t serial = 0x7a766964;
  for (int i = 0; i < 4; i++) header[14 + i] = (unsigned char)(serial >> (8 * i));
  for (int i = 0; i < 4; i++) header[18 + i] = (unsigned char)(page_sequence >> (8 * i));
  memset(header + 22, 0, 4);
  header[26] = (unsigned char)segments;
  for (size_t i = 0; i < segments; i++)
    header[27 + i] = (unsigned char)(i + 1 < segments ? 255 : length % 255);
  size_t header_length = 27 + segments;
  uint32_t crc = 0;
  for (size_t i = 0; i < header_length; i++)
    crc = (crc << 8) ^ crc_table[((crc >> 24) ^ header[i]) & 0xff];
  for (size_t i = 0; i < length; i++)
    crc = (crc << 8) ^ crc_table[((crc >> 24) ^ data[i]) & 0xff];
  for (int i = 0; i < 4; i++) header[22 + i] = (unsigned char)(crc >> (8 * i));
  fwrite(header, 1, header_length, out);
  fwrite(data, 1, length, out);
  page_sequence++;
}

/* A different tone pair and a little noise in every channel, so a decoder
 * that swaps or mixes channels wrongly is caught. */
static float signal_at(int channel, int frame) {
  double t = (double)frame / RATE;
  double a = 220.0 * (1.0 + 0.37 * channel);
  double b = 1250.0 + 310.0 * channel;
  static uint32_t seed = 12345;
  seed = seed * 1664525u + 1013904223u;
  double noise = ((double)(seed >> 8) / (1 << 24) - 0.5) * 0.02;
  return (float)(0.25 * sin(2 * M_PI * a * t) + 0.1 * sin(2 * M_PI * b * t + channel) + noise);
}

static void check(int error, const char *what) {
  if (error != OPUS_OK) {
    fprintf(stderr, "%s: %s\n", what, opus_strerror(error));
    exit(1);
  }
}

int main(int argc, char **argv) {
  if (argc != 6) {
    fprintf(stderr, "usage: %s family channels frames out.ogg out.s16\n", argv[0]);
    return 2;
  }
  int family = atoi(argv[1]);
  int channels = atoi(argv[2]);
  int frames = atoi(argv[3]);
  crc_init();

  int streams = 0, coupled = 0, error = OPUS_OK;
  unsigned char mapping[255];
  unsigned char *matrix = NULL;
  opus_int32 matrix_size = 0, matrix_gain = 0, lookahead = 0;
  OpusMSEncoder *ms_encoder = NULL;
  OpusProjectionEncoder *projection_encoder = NULL;
  if (family == 2) {
    ms_encoder = opus_multistream_surround_encoder_create(RATE, channels, 2, &streams, &coupled,
                                                          mapping, OPUS_APPLICATION_AUDIO, &error);
    check(error, "surround encoder");
    opus_multistream_encoder_ctl(ms_encoder, OPUS_GET_LOOKAHEAD(&lookahead));
  } else if (family == 3) {
    projection_encoder = opus_projection_ambisonics_encoder_create(
        RATE, channels, 3, &streams, &coupled, OPUS_APPLICATION_AUDIO, &error);
    check(error, "projection encoder");
    opus_projection_encoder_ctl(projection_encoder, OPUS_GET_LOOKAHEAD(&lookahead));
    opus_projection_encoder_ctl(projection_encoder,
                                OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE(&matrix_size));
    opus_projection_encoder_ctl(projection_encoder,
                                OPUS_PROJECTION_GET_DEMIXING_MATRIX_GAIN(&matrix_gain));
    matrix = malloc((size_t)matrix_size);
    check(opus_projection_encoder_ctl(projection_encoder,
                                      OPUS_PROJECTION_GET_DEMIXING_MATRIX(matrix, matrix_size)),
          "demixing matrix");
  } else if (family == 255) {
    /* One coupled pair and the rest mono streams, with the output channels
     * in a different order from the streams'. */
    coupled = 1;
    streams = channels - 1;
    for (int i = 0; i < channels; i++) mapping[i] = (unsigned char)((i + 1) % channels);
    ms_encoder = opus_multistream_encoder_create(RATE, channels, streams, coupled, mapping,
                                                 OPUS_APPLICATION_AUDIO, &error);
    check(error, "multistream encoder");
    opus_multistream_encoder_ctl(ms_encoder, OPUS_GET_LOOKAHEAD(&lookahead));
  } else {
    fprintf(stderr, "family must be 2, 3 or 255\n");
    return 2;
  }

  FILE *ogg = fopen(argv[4], "wb");
  if (!ogg) return 1;
  unsigned char head[21 + 255 * 255 * 2];
  size_t head_length = 0;
  memcpy(head, "OpusHead", 8);
  head[8] = 1;
  head[9] = (unsigned char)channels;
  head[10] = (unsigned char)(lookahead & 0xff);
  head[11] = (unsigned char)(lookahead >> 8);
  head[12] = (unsigned char)(RATE & 0xff);
  head[13] = (unsigned char)((RATE >> 8) & 0xff);
  head[14] = (unsigned char)((RATE >> 16) & 0xff);
  head[15] = 0;
  head[16] = (unsigned char)(matrix_gain & 0xff);
  head[17] = (unsigned char)((matrix_gain >> 8) & 0xff);
  head[18] = (unsigned char)family;
  head[19] = (unsigned char)streams;
  head[20] = (unsigned char)coupled;
  if (family == 3) {
    memcpy(head + 21, matrix, (size_t)matrix_size);
    head_length = 21 + (size_t)matrix_size;
  } else {
    memcpy(head + 21, mapping, (size_t)channels);
    head_length = 21 + (size_t)channels;
  }
  write_page(ogg, head, head_length, 0, 0x02);
  static const unsigned char tags[] = "OpusTags\x07\0\0\0zvidlib\0\0\0\0";
  write_page(ogg, tags, sizeof tags - 1, 0, 0);

  OpusMSDecoder *ms_decoder = NULL;
  OpusProjectionDecoder *projection_decoder = NULL;
  if (family == 3) {
    projection_decoder = opus_projection_decoder_create(RATE, channels, streams, coupled, matrix,
                                                        matrix_size, &error);
    check(error, "projection decoder");
    opus_projection_decoder_ctl(projection_decoder, OPUS_SET_GAIN(matrix_gain));
  } else {
    ms_decoder = opus_multistream_decoder_create(RATE, channels, streams, coupled, mapping, &error);
    check(error, "multistream decoder");
  }

  int total = lookahead + frames;
  int encoded = 0, input = 0, kept = 0;
  float *pcm = calloc((size_t)FRAME * channels, sizeof *pcm);
  float *decoded = calloc((size_t)FRAME * channels, sizeof *decoded);
  int16_t *reference = calloc((size_t)frames * channels, sizeof *reference);
  unsigned char packet[MAX_PACKET];
  while (encoded < total) {
    for (int i = 0; i < FRAME; i++, input++)
      for (int c = 0; c < channels; c++)
        pcm[i * channels + c] = input < frames ? signal_at(c, input) : 0.0f;
    int length = family == 3 ? opus_projection_encode_float(projection_encoder, pcm, FRAME, packet,
                                                            MAX_PACKET)
                             : opus_multistream_encode_float(ms_encoder, pcm, FRAME, packet,
                                                             MAX_PACKET);
    if (length < 0) check(length, "encode");
    encoded += FRAME;
    int last = encoded >= total;
    write_page(ogg, packet, (size_t)length, last ? total : encoded, last ? 0x04 : 0);
    int produced = family == 3 ? opus_projection_decode_float(projection_decoder, packet, length,
                                                              decoded, FRAME, 0)
                               : opus_multistream_decode_float(ms_decoder, packet, length,
                                                               decoded, FRAME, 0);
    if (produced < 0) check(produced, "decode");
    for (int i = 0; i < produced; i++) {
      int position = encoded - FRAME + i - lookahead;
      if (position < 0 || position >= frames) continue;
      for (int c = 0; c < channels; c++) {
        float v = roundf(decoded[i * channels + c] * 32768.0f);
        reference[position * channels + c] =
            (int16_t)(v > 32767.0f ? 32767.0f : v < -32768.0f ? -32768.0f : v);
      }
      kept++;
    }
  }
  fclose(ogg);
  FILE *s16 = fopen(argv[5], "wb");
  if (!s16) return 1;
  for (size_t i = 0; i < (size_t)frames * channels; i++) {
    unsigned char bytes[2] = {(unsigned char)(reference[i] & 0xff),
                              (unsigned char)((uint16_t)reference[i] >> 8)};
    fwrite(bytes, 1, 2, s16);
  }
  fclose(s16);
  fprintf(stderr, "family %d, %d channels: %d streams, %d coupled, pre-skip %d, gain %d, %d frames\n",
          family, channels, streams, coupled, lookahead, matrix_gain, kept);
  return 0;
}
