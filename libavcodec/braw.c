/*
 * Blackmagic RAW codec
 *
 * Copyright (c) 2019 Paul B Mahol
 * Copyright (c) 2025 Lynne
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * Blackmagic RAW decoder: bitstream versions 1 to 5.
 */

#include "config_components.h"

#include <stdatomic.h>
#include <string.h>

#include "libavutil/attributes.h"
#include "libavutil/common.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/mem.h"
#include "libavutil/mem_internal.h"
#include "libavutil/opt.h"
#include "libavutil/refstruct.h"
#include "libavutil/thread.h"
#include "libavutil/time.h"

#include "avcodec.h"
#include "braw.h"
#include "codec_internal.h"
#include "decode.h"
#include "vlc.h"
#include "hwaccel_internal.h"
#include "hwconfig.h"
#include "mathops.h"
#include "thread.h"

/* The inner loops have a second version for AVX2, chosen at run time; the
 * results are the same to the bit. BMI2 is for the bit reader's shifts. */
#if ARCH_X86_64 && defined(__GNUC__)
#include <immintrin.h>
#include "libavutil/cpu.h"
#define BRAW_AVX2 1
#define TARGET_AVX2 __attribute__((target("avx2,bmi2")))
#else
#define BRAW_AVX2 0
#endif

#define BRAW_HEADER_SIZE 0x1200

enum {
    BRAW_OUTPUT_PICTURE,    ///< 16-bit RGB
    BRAW_OUTPUT_FLOAT,      ///< 32-bit float RGB, not clipped
    BRAW_OUTPUT_PLANES,     ///< the coded planes, no colour processing
    BRAW_OUTPUT_NB,
};

#define BRAW_KEEP (-1000)       ///< option value: what the clip says

typedef struct BRAWTile {
    int tx, ty;                 ///< tile column and row
    int x, y, w, h;             ///< position and size in luma samples
    const uint8_t *data[4];     ///< one stream per partition
    int size[4];
} BRAWTile;

typedef struct BRAWContext {
    BRAWShared sh;              ///< must be first

    /* options */
    int output;
    int noise;
    int deblocking;
    char *gamma_name, *gamut_name;
    int gamut_compression;
    int kelvin, tint, iso;
    float exposure;
    float contrast, saturation, midpoint, highlights, shadows, black_level, white_level;
    int video_black_level;

    /* the picture */
    BRAWClip clip;
    int gamma, gamut;           ///< the options above, resolved; -1 for the clip's own
    AVFrame *out;

    /* frame header */
    int version;
    int qscale;
    int ntw, nth;               ///< tiles across and down
    int coded_w, coded_h;
    int tile_h;
    int nparts;                 ///< streams per tile that carry data
    int nparts_read;            ///< how many of them are read (fewer at half size)
    int table_mode;
    int lowres;                 ///< 1: half size (the option, where the clip allows it)
    uint8_t deblock[4][2];      ///< edge filter weights (neighbours, centre) by strength
    uint64_t seed[2];

    int32_t quant_luma[64];
    int32_t quant_chroma[32];
    const uint8_t *scan_luma, *scan_chroma;
    const uint8_t *part_luma, *part_chroma;

    const uint8_t *noise_luma_byte, *noise_chroma_byte;
    int noise_luma_draws, noise_chroma_draws;
    int noise_luma_amp[64];
    int noise_chroma_amp[32];
    int avx2;                   ///< the processor has AVX2 and BMI2
    int noise_avx2;             ///< noise_fill_avx2() can be used: the amplitudes fit 16 bits
    DECLARE_ALIGNED(32, int16_t, noise_luma_amp16)[64];
    DECLARE_ALIGNED(32, int16_t, noise_chroma_amp16)[32];
    /* the byte tables as shuffles: for each 16 random bytes, where they go */
    DECLARE_ALIGNED(32, uint8_t, noise_luma_shuf)[4][64];
    DECLARE_ALIGNED(32, uint8_t, noise_chroma_shuf)[32];

    BRAWTile *tiles;
    unsigned tiles_size;
    struct BRAWRange *ranges;   ///< per tile, for a hardware back end
    unsigned ranges_size;

    const uint8_t *bmdf;        ///< per-frame metadata records of the current packet
    int bmdf_size;

    /* decoded picture: a 12-bit plane and two signed half-size planes */
    uint16_t *y;                ///< where this frame's planes are: our own memory or a hardware back end's
    int16_t *c[2];
    uint16_t *own_y;
    int16_t *own_c[2];
    uint8_t *mbflags;           ///< edge filter strengths, one byte per macroblock
    unsigned y_size, c_size[2], mbflags_size;
    enum AVPixelFormat sw_fmt;  ///< the output format in ordinary memory
    int fmt_w, fmt_h;           ///< the size the output format was last negotiated for
    int render_err;             ///< what a colour job failed with
    BRAWScratch *scratch;       ///< the colour stage's working memory, per thread
    int nb_scratch;
    ptrdiff_t y_stride, c_stride;
    int mb_w, mb_h, mb_stride;

    atomic_int tile_error;
} BRAWContext;

static const uint16_t dc_codes[16] = {
    0x0, 0x2, 0x3, 0x4, 0x5, 0x6, 0x1C, 0x1D, 0x3E, 0xFF4, 0xFF5, 0xFF7, 0xFED, 0x1E, 0xFFE, 0x1FFE,
};
static const uint8_t dc_bits[16] = {
    2, 3, 3, 3, 3, 3, 5, 5, 6, 12, 12, 12, 12, 5, 12, 13,
};

static const uint32_t ac_codes[194] = {
    0x000000, 0x000001, 0x000004, 0x00000B, 0x00000C, 0x00000A,
    0x00001A, 0x00001B, 0x00001C, 0x00003A, 0x00003B, 0x000078,
    0x000079, 0x00007A, 0x00007B, 0x0000F8, 0x0000F9, 0x0000FA,
    0x0001F6, 0x0001F7, 0x0001F8, 0x0001F9, 0x0001FA, 0x0003F6,
    0x0003F7, 0x0003F8, 0x0003F9, 0x0003FA, 0x0007F8, 0x0007F9,
    0x000FED, 0x000FF4, 0x000FF5, 0x000FF7, 0x000FEC, 0x000FF6,
    0x001FDC, 0x001FDD, 0x001FDE, 0x001FDF, 0x007FC0, 0x00FF84,
    0x00FF85, 0x00FF86, 0x00FF87, 0x00FF88, 0x00FF89, 0x00FF8A,
    0x00FF8B, 0x00FF8C, 0x00FF8D, 0x00FF8E, 0x00FF8F, 0x00FF90,
    0x00FF91, 0x00FF92, 0x00FF93, 0x00FF94, 0x00FF95, 0x00FF96,
    0x00FF97, 0x00FF98, 0x00FF99, 0x00FF9A, 0x00FF9B, 0x00FF9C,
    0x00FF9D, 0x00FF9E, 0x00FF9F, 0x00FFA0, 0x00FFA1, 0x00FFA2,
    0x00FFA3, 0x00FFA4, 0x00FFA5, 0x00FFA6, 0x00FFA7, 0x00FFA8,
    0x00FFA9, 0x00FFAA, 0x00FFAB, 0x00FFAC, 0x00FFAE, 0x00FFAF,
    0x00FFB0, 0x00FFB1, 0x00FFB2, 0x00FFB3, 0x00FFB4, 0x00FFB6,
    0x00FFB7, 0x00FFB8, 0x00FFB9, 0x00FFBA, 0x00FFBB, 0x00FFBC,
    0x00FFBE, 0x00FFBF, 0x00FFC0, 0x00FFC1, 0x00FFC2, 0x00FFC3,
    0x00FFC4, 0x00FFC5, 0x00FFC7, 0x00FFC8, 0x00FFC9, 0x00FFCA,
    0x00FFCB, 0x00FFCC, 0x00FFCD, 0x00FFCE, 0x00FFD0, 0x00FFD1,
    0x00FFD2, 0x00FFD3, 0x00FFD4, 0x00FFD5, 0x00FFD6, 0x00FFD7,
    0x00FFD9, 0x00FFDA, 0x00FFDB, 0x00FFDC, 0x00FFDD, 0x00FFDE,
    0x00FFDF, 0x00FFE0, 0x00FFE2, 0x00FFE3, 0x00FFE4, 0x00FFE5,
    0x00FFE6, 0x00FFE7, 0x00FFE8, 0x00FFE9, 0x00FFEB, 0x00FFEC,
    0x00FFED, 0x00FFEE, 0x00FFEF, 0x00FFF0, 0x00FFF1, 0x00FFF2,
    0x00FFF3, 0x00FFF5, 0x00FFF6, 0x00FFF7, 0x00FFF8, 0x00FFF9,
    0x00FFFA, 0x00FFFB, 0x00FFFC, 0x00FFFD, 0x03FEB5, 0x03FEB6,
    0x03FEB7, 0x03FED5, 0x03FED6, 0x03FED7, 0x03FEF5, 0x03FEF6,
    0x03FEF7, 0x03FF19, 0x03FEB4, 0x03FF1A, 0x03FF1B, 0x03FED4,
    0x03FF3D, 0x03FF3E, 0x03FEF4, 0x03FF3F, 0x03FF61, 0x03FF18,
    0x03FF62, 0x03FF63, 0x03FF3C, 0x03FF85, 0x03FF86, 0x03FF60,
    0x03FF87, 0x03FFA9, 0x03FF84, 0x03FFAA, 0x03FFAB, 0x03FFA8,
    0x03FFD1, 0x03FFD2, 0x03FFD0, 0x03FFD3, 0x03FFF9, 0x03FFF8,
    0x03FFFA, 0x03FFFB,
};
static const uint8_t ac_bits[194] = {
    2, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 9, 9, 9, 9, 9, 10, 10,
    10, 10, 10, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 15, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
};

#define DC_VLC_BITS 9
#define AC_VLC_BITS 9
static VLCElem dc_vlc[544];
static VLCElem ac_vlc[1052];
/* An AC symbol whose code and value together are AC_LUT_BITS at most, by the
 * next bits: length, then how far it moves on (64: the block ends), then the
 * value, in the top half. 0: longer than that, read it in two steps. */
#define AC_LUT_BITS 12
static uint32_t ac_lut[1 << AC_LUT_BITS];

static const int16_t dcval_tab[2][16] = {
  {    -1,     -3,     -7,    -15,
      -31,    -63,   -127,   -255,
     -511,  -1023,  -2047,  -4095,
    -8191, -16383, -32767,      0 },
  {     1,      2,      4,      8,
       16,     32,     64,    128,
      256,    512,   1024,   2048,
     4096,   8192,  16384,      0 },
};

static const uint8_t dc_table[16][3] = {
    {  0, 0, 15 }, {  0, 1,  0 }, {  1, 1,  1 }, {  2, 1,  2 },
    {  3, 1,  3 }, {  4, 1,  4 }, {  5, 1,  5 }, {  6, 1,  6 },
    {  7, 1,  7 }, {  8, 1,  8 }, {  9, 1,  9 }, { 10, 1, 10 },
    { 11, 1, 11 }, { 12, 1, 12 }, { 13, 1, 13 }, { 14, 1, 14 },
};

static const uint8_t ac_table[194][2] = {
    { 0, 1 }, { 0, 2 }, { 0, 3 }, { 0, 4 }, { 1, 1 }, { 255, 0 },
    { 0, 5 }, { 1, 2 }, { 2, 1 }, { 3, 1 }, { 4, 1 }, { 0, 6 },
    { 1, 3 }, { 5, 1 }, { 6, 1 }, { 0, 7 }, { 2, 2 }, { 7, 1 },
    { 1, 4 }, { 3, 2 }, { 8, 1 }, { 9, 1 }, { 10, 1 }, { 0, 8 },
    { 2, 3 }, { 4, 2 }, { 11, 1 }, { 12, 1 }, { 13, 1 }, { 15, 0 },
    { 0, 12 },{ 0, 9 }, { 0, 10 }, { 0, 11 }, { 1, 5 }, { 6, 2 },
    { 2, 4 }, { 3, 3 }, { 5, 2 }, { 7, 2 }, { 8, 2 }, { 1, 6 },
    { 1, 7 }, { 1, 8 }, { 1, 9 }, { 1, 10 }, { 2, 5 }, { 2, 6 },
    { 2, 7 }, { 2, 8 }, { 2, 9 }, { 2, 10 }, { 3, 4 }, { 3, 5 },
    { 3, 6 }, { 3, 7 }, { 3, 8 }, { 3, 9 }, { 3, 10 }, { 4, 3 },
    { 4, 4 }, { 4, 5 }, { 4, 6 }, { 4, 7 }, { 4, 8 }, { 4, 9 },
    { 4, 10 }, { 5, 3 }, { 5, 4 }, { 5, 5 }, { 5, 6 }, { 5, 7 },
    { 5, 8 }, { 5, 9 }, { 5, 10 }, { 6, 3 }, { 6, 4 }, { 6, 5 },
    { 6, 6 }, { 6, 7 }, { 6, 8 }, { 6, 9 }, { 7, 3 }, { 7, 4 },
    { 7, 5 }, { 7, 6 }, { 7, 7 }, { 7, 8 }, { 7, 9 }, { 8, 3 },
    { 8, 4 }, { 8, 5 }, { 8, 6 }, { 8, 7 }, { 8, 8 }, { 8, 9 },
    { 9, 2 }, { 9, 3 }, { 9, 4 }, { 9, 5 }, { 9, 6 }, { 9, 7 },
    { 9, 8 }, { 9, 9 }, { 10, 2 }, { 10, 3 }, { 10, 4 }, { 10, 5 },
    { 10, 6 }, { 10, 7 }, { 10, 8 }, { 10, 9 }, { 11, 2 }, { 11, 3 },
    { 11, 4 }, { 11, 5 }, { 11, 6 }, { 11, 7 }, { 11, 8 }, { 11, 9 },
    { 12, 2 }, { 12, 3 }, { 12, 4 }, { 12, 5 }, { 12, 6 }, { 12, 7 },
    { 12, 8 }, { 12, 9 }, { 13, 2 }, { 13, 3 }, { 13, 4 }, { 13, 5 },
    { 13, 6 }, { 13, 7 }, { 13, 8 }, { 13, 9 }, { 14, 1 }, { 14, 2 },
    { 14, 3 }, { 14, 4 }, { 14, 5 }, { 14, 6 }, { 14, 7 }, { 14, 8 },
    { 14, 9 }, { 15, 1 }, { 15, 2 }, { 15, 3 }, { 15, 4 }, { 15, 5 },
    { 15, 6 }, { 15, 7 }, { 15, 8 }, { 15, 9 }, { 1, 11 }, { 1, 12 },
    { 2, 11 }, { 2, 12 }, { 3, 11 }, { 3, 12 }, { 4, 11 }, { 4, 12 },
    { 5, 11 }, { 5, 12 }, { 6, 10 }, { 6, 11 }, { 6, 12 }, { 7, 10 },
    { 7, 11 }, { 7, 12 }, { 8, 10 }, { 8, 11 }, { 8, 12 }, { 9, 10 },
    { 9, 11 }, { 9, 12 }, { 10, 10 }, { 10, 11 }, { 10, 12 }, { 11, 10 },
    { 11, 11 }, { 11, 12 }, { 12, 10 }, { 12, 11 }, { 12, 12 }, { 13, 10 },
    { 13, 11 }, { 13, 12 }, { 14, 10 }, { 14, 11 }, { 14, 12 }, { 15, 10 },
    { 15, 11 }, { 15, 12 },
};

/* chroma scan of versions 1 and 2 (8 wide, 4 tall) */
static const uint8_t scan_chroma_v1[32] = {
     0,  1,  2,  3,  8,  9, 16, 17, 10, 11,  4,  5,  6,  7, 12, 13,
    18, 19, 24, 25, 26, 27, 20, 21, 14, 15, 22, 23, 28, 29, 30, 31,
};

/* coefficient order of versions 3 to 5 */
static const uint8_t scan_luma_v3[64] = {
      0,   1,   8,   9,  16,   2,   3,  10,  17,  24,  25,  18,  11,  19,  26,  27,
     32,   4,   5,  12,  33,  40,  48,  41,  34,  20,  13,   6,   7,  14,  21,  28,
     35,  42,  49,  56,  57,  50,  43,  36,  29,  22,  15,  23,  30,  37,  44,  51,
     58,  59,  52,  45,  38,  31,  39,  46,  53,  60,  61,  54,  47,  55,  62,  63,
};
/* URSA Cine 12K: a block has 8 by 6 coefficients; the two empty rows come last */
static const uint8_t scan_luma_12k[64] = {
      0,   1,   8,   9,  16,   2,   3,  10,  17,  24,  25,  18,  11,  19,  26,  27,
     32,   4,   5,  12,  33,  40,  41,  34,  20,  13,   6,   7,  14,  21,  28,  35,
     42,  43,  36,  29,  22,  15,  23,  30,  37,  44,  45,  38,  31,  39,  46,  47,
     48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,
};
static const uint8_t scan_chroma_v3[32] = {
      0,   1,   2,   3,   8,   9,  10,  11,  16,  17,   4,   5,   6,   7,  12,  13,
     18,  19,  24,  25,  26,  27,  20,  21,  14,  15,  22,  23,  28,  29,  30,  31,
};

/* noise reconstruction: which random byte feeds a coefficient, and the
 * amplitude multiplier (0: the coefficient gets no noise) */
static const uint8_t noise_luma_byte_v3[64] = {
      0,  12,  24,  16,  32,  44,  56,  49,   1,  13,  25,   9,  33,  45,  57,  50,
      2,  14,  26,  10,  34,  46,  58,  51,   3,  15,  27,  11,  35,  47,  59,  52,
      4,   0,  28,  40,  36,  18,  60,  63,   5,  17,  29,  41,  37,  19,  61,   0,
      6,  20,  30,  42,  38,  48,  62,   0,   7,  21,  31,  43,  39,   0,   0,   0,
};
static const uint8_t noise_luma_mul_v3[64] = {
      0,   2,   2,   2,   2,   2,   1,   1,   2,   2,   2,   2,   2,   2,   1,   1,
      2,   2,   2,   2,   2,   2,   1,   1,   2,   2,   2,   2,   2,   2,   1,   1,
      2,   2,   2,   2,   2,   2,   1,   1,   2,   2,   2,   2,   2,   2,   1,   0,
      1,   1,   1,   1,   1,   1,   1,   0,   1,   1,   1,   1,   1,   0,   0,   0,
};
static const uint8_t noise_chroma_byte_v3[32] = {
      0,   3,   8,  10,   6,   7,   0,   0,   1,   4,   9,  11,   0,   0,   0,   0,
      2,   5,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
};
static const uint8_t noise_chroma_mul_v3[32] = {
      0,   1,   1,   1,   1,   1,   0,   0,   1,   1,   1,   1,   0,   0,   0,   0,
      1,   1,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
};
static const uint8_t noise_luma_byte_v1[64] = {
      0,   0,   8,  16,  24,   6,   0,   0,  31,   1,   9,  17,  25,  14,   0,   0,
     23,   2,  10,  18,  26,   7,   0,   0,  29,   3,  11,  19,  27,  15,   0,   0,
     22,   4,  12,  20,  28,   0,   0,   0,  30,   5,  13,  21,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
};
static const uint8_t noise_luma_mul_v1[64] = {
      0,   2,   2,   2,   1,   1,   0,   0,   2,   2,   2,   2,   1,   1,   0,   0,
      2,   2,   2,   2,   1,   1,   0,   0,   2,   2,   2,   1,   1,   1,   0,   0,
      1,   1,   1,   1,   1,   0,   0,   0,   1,   1,   1,   1,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
};
static const uint8_t noise_chroma_byte_v1[32] = {
      0,   4,   2,   6,   0,   0,   0,   0,   1,   5,   3,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
};
static const uint8_t noise_chroma_mul_v1[32] = {
      0,   1,   1,   1,   0,   0,   0,   0,   1,   1,   1,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
};

/* Quantiser tables built into the decoder (versions 3 to 5), picked by
 * header byte 0x24. Only table 0 has been seen in real files. */
static const uint8_t quant_luma_builtin[4][64] = {
    {
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
    },
    {
       38,  34,  33,  46,  64,  64,  64,  64,
       38,  38,  42,  52,  64,  64,  64,  64,
       42,  40,  46,  64,  64,  64,  64,  84,
       42,  48,  62,  64,  64,  64,  84,  84,
       50,  62,  64,  64,  64,  84,  84,  84,
       64,  64,  64,  64,  84,  84,  84,  84,
       64,  64,  64,  84,  84,  84,  84,  84,
       64,  64,  84,  84,  84,  84,  84,  84,
    },
    {
       50,  45,  41,  66,  98,  98,  98,  98,
       50,  50,  57,  78,  98,  98,  98,  98,
       57,  53,  66,  98,  98,  98,  98, 132,
       57,  70,  91,  98,  98,  98, 132, 132,
       73,  91,  98,  98,  98, 132, 132, 132,
       98,  98,  98,  98, 132, 132, 132, 132,
       98,  98,  98, 132, 132, 132, 132, 132,
       98,  98, 132, 132, 132, 132, 132, 132,
    },
    {
       80,  72,  66, 106, 158, 158, 158, 158,
       80,  80,  92, 126, 158, 158, 158, 158,
       92,  86, 106, 158, 158, 158, 158, 212,
       92, 112, 146, 158, 158, 158, 212, 212,
      118, 146, 158, 158, 158, 212, 212, 212,
      158, 158, 158, 158, 212, 212, 212, 212,
      158, 158, 158, 212, 212, 212, 212, 212,
      158, 158, 212, 212, 212, 212, 212, 212,
    },
};
static const uint8_t quant_chroma_builtin[4][32] = {
    {
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
       33,  33,  33,  33,  33,  33,  33,  33,
    },
    {
       36,  33,  36,  44,  50,  68,  80,  80,
       36,  36,  38,  50,  70,  80,  80,  80,
       38,  38,  52,  72,  80,  80,  80,  80,
       44,  54,  74,  80,  80,  80,  80,  80,
    },
    {
       45,  47,  55,  65,  77, 102, 125, 125,
       50,  52,  60,  80, 105, 125, 125, 125,
       55,  47,  65, 107, 125, 125, 125, 125,
       70,  67, 112, 125, 125, 125, 125, 125,
    },
    {
       72,  76,  88, 104, 124, 164, 200, 200,
       80,  84,  96, 128, 168, 200, 200, 200,
       88,  76, 104, 172, 200, 200, 200, 200,
      112, 108, 180, 200, 200, 200, 200, 200,
    },
};

/* which partition the next AC symbol is read from, by scan position */
static uint8_t part_luma[64], part_chroma[32], part_none[64];
static uint8_t part_luma3[64], part_chroma3[32];
/* random byte -> noise step */
static int8_t noise_step[256];

static av_cold void braw_static_init(void)
{
    VLC_INIT_STATIC_TABLE(dc_vlc, DC_VLC_BITS, FF_ARRAY_ELEMS(dc_bits), dc_bits, 1, 1, dc_codes, 2, 2, 0);
    VLC_INIT_STATIC_TABLE(ac_vlc, AC_VLC_BITS, FF_ARRAY_ELEMS(ac_bits), ac_bits, 1, 1, ac_codes, 4, 4, 0);

    for (int i = 0; i < FF_ARRAY_ELEMS(ac_bits); i++) {
        const int skip = ac_table[i][0], len = ac_table[i][1], nb = ac_bits[i] + len;

        if (nb > AC_LUT_BITS)
            continue;
        for (int j = 0; j < 1 << len; j++) {
            const int v = !len ? 0 : j < (1 << (len - 1)) ? j - ((1 << len) - 1) : j;
            const uint32_t e = (uint32_t)v << 16 | (skip == 255 ? 64 : skip + 1) << 8 | nb;
            const int first = (ac_codes[i] << len | j) << (AC_LUT_BITS - nb);

            for (int k = 0; k < 1 << (AC_LUT_BITS - nb); k++)
                ac_lut[first + k] = e;
        }
    }

    for (int i = 0; i < 64; i++)
        part_luma[i]   = i < 3 ? 0 : i < 15 ? 1 : i < 31 ? 2 : 3;
    for (int i = 0; i < 32; i++)
        part_chroma[i] = i < 1 ? 0 : i <  7 ? 1 : i < 15 ? 2 : 3;
    /* three streams: 3 after the last coefficient says that nothing follows it */
    for (int i = 0; i < 64; i++)
        part_luma3[i]   = i < 3 ? 0 : i < 15 ? 1 : i < 63 ? 2 : 3;
    for (int i = 0; i < 32; i++)
        part_chroma3[i] = i < 1 ? 0 : i <  7 ? 1 : i < 31 ? 2 : 3;

    for (int r = 0; r < 256; r++) {
        int a = r & 63;
        if (a > 57) a -= 57;
        if (a > 45) a -= 45;
        if (a > 26) a -= 27;
        noise_step[r] = r >= 128 ? -a : a;
    }
}

/* xoroshiro128+, rotations 55/14/36 */
static av_always_inline uint64_t prng_next(uint64_t s[2])
{
    uint64_t s0 = s[0], s1 = s[1], r = s0 + s1;
    s1 ^= s0;
    s[0] = ((s0 << 55) | (s0 >> 9)) ^ s1 ^ (s1 << 14);
    s[1] = (s1 << 36) | (s1 >> 28);
    return r;
}

static av_always_inline void prng_bytes(uint64_t s[2], uint8_t *dst, int draws)
{
    for (int i = 0; i < draws; i++)
        AV_WL64(dst + 8 * i, prng_next(s));
}

/**
 * Coefficients the encoder quantised to zero are replaced by pseudo-random
 * values; the reference decoder does this and its output cannot be matched
 * without it. Fills all four blocks of a macroblock.
 */
static av_always_inline void noise_fill(const BRAWContext *s, uint64_t prng[2],
                                        int16_t blk[4][64])
{
    uint8_t rb[64];

    for (int b = 0; b < 2; b++) {
        prng_bytes(prng, rb, s->noise_luma_draws);
        for (int i = 0; i < 64; i++)
            blk[b][i] = (noise_step[rb[s->noise_luma_byte[i]]] * s->noise_luma_amp[i] + 0x4000) >> 15;
    }
    prng_bytes(prng, rb, s->noise_chroma_draws);
    for (int b = 0; b < 2; b++) {
        const uint8_t *r = rb + b * s->noise_chroma_draws * 4;
        for (int i = 0; i < 32; i++)
            blk[2 + b][i] = (noise_step[r[s->noise_chroma_byte[i]]] * s->noise_chroma_amp[i] + 0x4000) >> 15;
    }
}

#if BRAW_AVX2
static av_cold void noise_init_avx2(BRAWContext *s)
{
    s->noise_avx2 = s->avx2;
    for (int i = 0; i < 64; i++) {
        s->noise_avx2 &= s->noise_luma_amp[i] <= INT16_MAX;
        s->noise_luma_amp16[i] = s->noise_luma_amp[i];
        for (int k = 0; k < 4; k++)
            s->noise_luma_shuf[k][i] = s->noise_luma_byte[i] >> 4 == k ? s->noise_luma_byte[i] & 15 : 0x80;
    }
    for (int i = 0; i < 32; i++) {
        s->noise_avx2 &= s->noise_chroma_amp[i] <= INT16_MAX && s->noise_chroma_byte[i] < 16;
        s->noise_chroma_amp16[i] = s->noise_chroma_amp[i];
        s->noise_chroma_shuf[i]  = s->noise_chroma_byte[i];
    }
}

/* noise_step[] of 32 random bytes */
TARGET_AVX2
static av_always_inline __m256i noise_steps(__m256i r)
{
    __m256i a = _mm256_and_si256(r, _mm256_set1_epi8(63));

#define LESS(over, by) \
    a = _mm256_sub_epi8(a, _mm256_and_si256(_mm256_cmpgt_epi8(a, _mm256_set1_epi8(over)), _mm256_set1_epi8(by)))
    LESS(57, 57);
    LESS(45, 45);
    LESS(26, 27);
#undef LESS
    /* (where r is 0, a is as well) */
    return _mm256_sign_epi8(a, r);
}

/* (step * amp + 0x4000) >> 15 is what vpmulhrsw does */
#define NOISE_STORE(dst, steps, amp) do {                                                           \
    const __m256i lo_ = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(steps));                        \
    const __m256i hi_ = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(steps, 1));                   \
    _mm256_store_si256((__m256i *)(dst),                                                            \
                       _mm256_mulhrs_epi16(lo_, _mm256_load_si256((const __m256i *)(amp))));        \
    _mm256_store_si256((__m256i *)((dst) + 16),                                                     \
                       _mm256_mulhrs_epi16(hi_, _mm256_load_si256((const __m256i *)((amp) + 16)))); \
} while (0)

TARGET_AVX2
static void noise_fill_avx2(const BRAWContext *s, uint64_t prng[2], int16_t blk[4][64])
{
    LOCAL_ALIGNED_32(uint8_t, rb, [64]);

    /* fewer bytes than this are drawn for versions 1 and 2, and no table points past them */
    _mm256_store_si256((__m256i *)rb,        _mm256_setzero_si256());
    _mm256_store_si256((__m256i *)(rb + 32), _mm256_setzero_si256());
    for (int b = 0; b < 2; b++) {
        __m256i a0, a1, src[4];

        prng_bytes(prng, rb, s->noise_luma_draws);
        a0 = noise_steps(_mm256_load_si256((const __m256i *)rb));
        a1 = noise_steps(_mm256_load_si256((const __m256i *)(rb + 32)));
        src[0] = _mm256_permute2x128_si256(a0, a0, 0x00);
        src[1] = _mm256_permute2x128_si256(a0, a0, 0x11);
        src[2] = _mm256_permute2x128_si256(a1, a1, 0x00);
        src[3] = _mm256_permute2x128_si256(a1, a1, 0x11);
        for (int i = 0; i < 64; i += 32) {
#define FROM(k) _mm256_shuffle_epi8(src[k], _mm256_load_si256((const __m256i *)(s->noise_luma_shuf[k] + i)))
            const __m256i v = _mm256_or_si256(_mm256_or_si256(FROM(0), FROM(1)), _mm256_or_si256(FROM(2), FROM(3)));
#undef FROM
            NOISE_STORE(blk[b] + i, v, s->noise_luma_amp16 + i);
        }
    }
    prng_bytes(prng, rb, s->noise_chroma_draws);
    for (int b = 0; b < 2; b++) {
        const __m128i r = _mm_loadu_si128((const __m128i *)(rb + b * s->noise_chroma_draws * 4));
        const __m256i v = _mm256_shuffle_epi8(noise_steps(_mm256_broadcastsi128_si256(r)),
                                              _mm256_load_si256((const __m256i *)s->noise_chroma_shuf));

        NOISE_STORE(blk[2 + b], v, s->noise_chroma_amp16);
    }
}
#undef NOISE_STORE
#endif

/*
 * The bit reader. A symbol is at most 30 bits (a code of 18 and a value of
 * 12), so one refill to 56 bits or more covers any of them, and the reader's
 * state stays in registers for a run of symbols.
 */
typedef struct BitReader {
    uint64_t buf;                   ///< the bits to come, from the top
    int bits;                       ///< how many of them are valid
    const uint8_t *ptr;             ///< the first byte that is not all in buf
    const uint8_t *limit;           ///< 8 bytes past the end of the data
} BitReader;

/* The data must have 16 bytes that can be read after it; a packet's padding is that. */
static av_always_inline void br_init(BitReader *b, const uint8_t *data, int size)
{
    b->buf   = 0;
    b->bits  = 0;
    b->ptr   = data;
    b->limit = data + size + 8;
}

/* past the end the reader stays where it is, and br_left() turns negative */
#define BR_REFILL(buf, bits, ptr, limit) do {       \
        buf  |= AV_RB64(ptr) >> bits;               \
        ptr  += (63 - bits) >> 3;                   \
        bits |= 56;                                 \
        ptr   = FFMIN(ptr, limit);                  \
    } while (0)
#define BR_SKIP(buf, bits, n) do { buf <<= (n); bits -= (n); } while (0)

static av_always_inline int br_left(const BitReader *b)
{
    return 8 * (int)(b->limit - 8 - b->ptr) + b->bits;
}

static av_always_inline int br_byte(BitReader *b)
{
    int v;

    BR_REFILL(b->buf, b->bits, b->ptr, b->limit);
    v = b->buf >> 56;
    BR_SKIP(b->buf, b->bits, 8);
    return v;
}

/* get_vlc2() of depth 2 on the top of buf; *nb: the code's length */
static av_always_inline int br_vlc(uint64_t buf, const VLCElem *table, int bits, int *nb)
{
    unsigned idx = buf >> (64 - bits);
    int sym = table[idx].sym, n = table[idx].len;

    if (n < 0) {
        idx  = (unsigned)((buf << bits) >> (64 + n)) + sym;
        sym  = table[idx].sym;
        n    = table[idx].len + bits;
    }
    *nb = n;
    return sym;
}

/**
 * One block's coefficients, into blk, or when list is given, appended to it
 * as a hardware back end takes them (see BRAWShared.coef); values that do
 * not fit a record go to esc, of which there are *nesc.
 * quant is in scan order.
 * @return the number of coefficients read, negative on error
 */
static av_always_inline int decode_block(BitReader *br, int *prev_dc, int16_t *blk,
                                         uint16_t *list, uint16_t *esc, int *nesc,
                                         const int32_t *quant,
                                         const uint8_t *scan, const uint8_t *part, int ncoef,
                                         int nparts)
{
    uint64_t buf = br[0].buf;
    int bits = br[0].bits;
    const uint8_t *ptr = br[0].ptr, *limit = br[0].limit;
    int i, nb, len, sgn, val, pos = 0, cur = 0, n = 0, c;

    BR_REFILL(buf, bits, ptr, limit);
    i = br_vlc(buf, dc_vlc, DC_VLC_BITS, &nb);
    if (i < 0)
        return AVERROR_INVALIDDATA;
    BR_SKIP(buf, bits, nb);
    sgn = 0;
    if (dc_table[i][1]) {
        sgn = buf >> 63;
        BR_SKIP(buf, bits, 1);
    }
    len = dc_table[i][0];
    val = (len ? buf >> (64 - len) : 0) + *prev_dc + dcval_tab[sgn][dc_table[i][2]];
    BR_SKIP(buf, bits, len);
    *prev_dc = val;
    c = av_clip_int16(((int64_t)val * quant[0] + 0x8000) >> 16);
    if (list)
        list[n] = c;
    else
        blk[0] = c;
    n++;

    for (;;) {
        int next;

        /* the symbols that come from one stream */
        do {
            uint32_t e;
            int run, v;

            BR_REFILL(buf, bits, ptr, limit);
            e  = ac_lut[buf >> (64 - AC_LUT_BITS)];
            nb = e & 255;
            if (nb) {
                /* code and value in one */
                run = (e >> 8) & 255;
                v   = (int32_t)e >> 16;
                BR_SKIP(buf, bits, nb);
            } else {
                i = br_vlc(buf, ac_vlc, AC_VLC_BITS, &nb);
                if (i < 0)
                    return AVERROR_INVALIDDATA;
                BR_SKIP(buf, bits, nb);
                run = ac_table[i][0] == 255 ? 64 : ac_table[i][0] + 1;
                len = ac_table[i][1];
                v   = 0;
                if (len) {
                    v = buf >> (64 - len);
                    BR_SKIP(buf, bits, len);
                    if (v < (1 << (len - 1)))
                        v -= (1 << len) - 1;
                }
            }
            pos += run;
            if (pos >= ncoef) {
                next = nparts;
                break;
            }
            if (v) {
                if (!list) {
                    blk[scan[pos]] = av_clip_int16(((int64_t)v * quant[pos] + 0x8000) >> 16);
                } else if ((unsigned)(v + 256) < 512) {
                    list[n] = scan[pos] << 10 | (v + 256);
                } else {
                    list[n] = scan[pos] << 10 | 512 | *nesc;
                    esc[(*nesc)++] = v;
                }
                n++;
            }
            next = part[pos];
        } while (next == cur);

        br[cur].buf  = buf;
        br[cur].bits = bits;
        br[cur].ptr  = ptr;
        if (next >= nparts)
            break;
        cur   = next;
        buf   = br[cur].buf;
        bits  = br[cur].bits;
        ptr   = br[cur].ptr;
        limit = br[cur].limit;
    }
    return n;
}

#define C1 1.4142135623730951f
#define C2 1.0823922002923942f
#define C3 2.6131259297527532f
#define C4 1.8477590650225735f

static const float aan_scale[8] = {
    0.353553390593274f, 0.490392640201615f, 0.461939766255643f, 0.415734806151273f,
    0.353553390593274f, 0.277785116509801f, 0.191341716182545f, 0.097545161008064f,
};
static const float chroma_scale[4] = {
    0.5f, 0.3826834323650898f, 0.5f, 0.9238795325112867f,
};

/* 8-point float AAN inverse DCT; the order of operations matters for a bit-exact result */
#define IDCT8(v0, v1, v2, v3, v4, v5, v6, v7, o) do {                     \
    const float a = v5 - v3, b = v1 + v7, c = v1 - v7, d = v5 + v3;     \
    const float e = v2 - v6, f = v2 + v6;                               \
    const float g = b - d, h = b + d, i_ = a + c, j = e * C1;           \
    const float k = i_ * C4 - a * C3, l = g * C1, m = c * C2 - i_ * C4; \
    const float n = v0 + v4, o_ = v0 - v4, p = j - f, q = k - h;        \
    const float r = l - q, s_ = n + f, t = o_ + p, u = o_ - p;          \
    const float w = n - f, z = -m - r;                                  \
    o[0] = s_ + h; o[1] = t + q; o[2] = u + r; o[3] = w + z;            \
    o[4] = w - z;  o[5] = u - r; o[6] = t - q; o[7] = s_ - h;           \
} while (0)

static void idct_luma(uint16_t *dst, ptrdiff_t stride, const int16_t *blk,
                      const BRAWScale *sc)
{
    const float *sv = sc->luma_v, *sh = sc->luma_h;
    float t[8][8], o[8];

    for (int u = 0; u < 8; u++) {
        IDCT8(blk[u]      * sv[0], blk[u +  8] * sv[1],
              blk[u + 16] * sv[2], blk[u + 24] * sv[3],
              blk[u + 32] * sv[4], blk[u + 40] * sv[5],
              blk[u + 48] * sv[6], blk[u + 56] * sv[7], o);
        for (int y = 0; y < 8; y++)
            t[y][u] = o[y];
    }
    for (int y = 0; y < 8; y++) {
        IDCT8(t[y][0] * sh[0], t[y][1] * sh[1],
              t[y][2] * sh[2], t[y][3] * sh[3],
              t[y][4] * sh[4], t[y][5] * sh[5],
              t[y][6] * sh[6], t[y][7] * sh[7], o);
        for (int x = 0; x < 8; x++)
            dst[x] = av_clipf(o[x] + 2048.5f, 0.0f, 4095.0f);
        dst += stride;
    }
}

static void idct_chroma(int16_t *dst, ptrdiff_t stride, const int16_t *blk,
                        const BRAWScale *sc)
{
    const float *sv = sc->chroma_v, *sh = sc->chroma_h;
    float t[4][8], o[8];

    for (int u = 0; u < 8; u++) {
        const float v0 = blk[u]      * sv[0], v1 = blk[u +  8] * sv[1];
        const float v2 = blk[u + 16] * sv[2], v3 = blk[u + 24] * sv[3];
        const float a = v0 + v2, b = v0 - v2, c = v1 + v3, d = v1 - v3;
        const float e = 0.707106781186548f * d, g = c + e;
        t[0][u] = a + g;
        t[1][u] = b + e;
        t[2][u] = b - e;
        t[3][u] = a - g;
    }
    for (int y = 0; y < 4; y++) {
        IDCT8(t[y][0] * sh[0], t[y][1] * sh[1],
              t[y][2] * sh[2], t[y][3] * sh[3],
              t[y][4] * sh[4], t[y][5] * sh[5],
              t[y][6] * sh[6], t[y][7] * sh[7], o);
        for (int x = 0; x < 8; x++)
            dst[x] = lrintf(roundf(av_clipf(o[x], -2048.0f, 2047.0f)));
        dst += stride;
    }
}

/*
 * Half size (lowres 1). A block's lowest 4x4 frequencies (4x2 for chroma)
 * become 4x4 (4x2) samples. The matrices are what the full transform makes
 * of each of those frequencies alone, two neighbouring outputs averaged: the
 * same scale and phase as the full picture, without its top frequencies.
 */
static void half_matrices(BRAWScale *sc)
{
    for (int k = 0; k < 4; k++) {
        float v[8] = { 0 }, o[8];

        v[k] = sc->luma_v[k];
        IDCT8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], o);
        for (int n = 0; n < 4; n++)
            sc->half_lv[n][k] = (o[2 * n] + o[2 * n + 1]) * 0.5f;
        v[k] = sc->luma_h[k];
        IDCT8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], o);
        for (int n = 0; n < 4; n++)
            sc->half_lh[n][k] = (o[2 * n] + o[2 * n + 1]) * 0.5f;
        v[k] = sc->chroma_h[k];
        IDCT8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], o);
        for (int n = 0; n < 4; n++)
            sc->half_ch[n][k] = (o[2 * n] + o[2 * n + 1]) * 0.5f;
    }
    for (int k = 0; k < 2; k++) {
        /* idct_chroma()'s 4 points, of frequency k alone */
        const float v0 = k == 0 ? sc->chroma_v[0] : 0, v1 = k == 1 ? sc->chroma_v[1] : 0;
        const float a = v0, b = v0, c = v1, e = 0.707106781186548f * v1, g = c + e;
        const float t[4] = { a + g, b + e, b - e, a - g };

        for (int n = 0; n < 2; n++)
            sc->half_cv[n][k] = (t[2 * n] + t[2 * n + 1]) * 0.5f;
    }
}

static void idct_luma_half(uint16_t *dst, ptrdiff_t stride, const int16_t *blk,
                           const BRAWScale *sc)
{
    float t[4][4];

    for (int u = 0; u < 4; u++)
        for (int y = 0; y < 4; y++)
            t[y][u] = blk[u] * sc->half_lv[y][0] + blk[u + 8] * sc->half_lv[y][1] +
                      blk[u + 16] * sc->half_lv[y][2] + blk[u + 24] * sc->half_lv[y][3];
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            const float o = t[y][0] * sc->half_lh[x][0] + t[y][1] * sc->half_lh[x][1] +
                            t[y][2] * sc->half_lh[x][2] + t[y][3] * sc->half_lh[x][3];
            dst[x] = av_clipf(o + 2048.5f, 0.0f, 4095.0f);
        }
        dst += stride;
    }
}

static void idct_chroma_half(int16_t *dst, ptrdiff_t stride, const int16_t *blk,
                             const BRAWScale *sc)
{
    float t[2][4];

    for (int u = 0; u < 4; u++)
        for (int y = 0; y < 2; y++)
            t[y][u] = blk[u] * sc->half_cv[y][0] + blk[u + 8] * sc->half_cv[y][1];
    for (int y = 0; y < 2; y++) {
        for (int x = 0; x < 4; x++) {
            const float o = t[y][0] * sc->half_ch[x][0] + t[y][1] * sc->half_ch[x][1] +
                            t[y][2] * sc->half_ch[x][2] + t[y][3] * sc->half_ch[x][3];
            dst[x] = lrintf(roundf(av_clipf(o, -2048.0f, 2047.0f)));
        }
        dst += stride;
    }
}

#if BRAW_AVX2
/* IDCT8() on vectors, in place */
#define IDCT8V(v) do {                                                                      \
    const __m256 a = SUB(v[5], v[3]), b = ADD(v[1], v[7]), c = SUB(v[1], v[7]);             \
    const __m256 d = ADD(v[5], v[3]), e = SUB(v[2], v[6]), f = ADD(v[2], v[6]);             \
    const __m256 g = SUB(b, d), h = ADD(b, d), i_ = ADD(a, c), j = MUL(e, C1);              \
    const __m256 k = SUB(MUL(i_, C4), MUL(a, C3)), l = MUL(g, C1);                          \
    const __m256 m = SUB(MUL(c, C2), MUL(i_, C4));                                          \
    const __m256 n = ADD(v[0], v[4]), o_ = SUB(v[0], v[4]), p = SUB(j, f), q = SUB(k, h);   \
    const __m256 r = SUB(l, q), s_ = ADD(n, f), t_ = ADD(o_, p), u = SUB(o_, p);            \
    const __m256 w = SUB(n, f), z = SUB(_mm256_xor_ps(m, _mm256_set1_ps(-0.0f)), r);        \
    v[0] = ADD(s_, h); v[1] = ADD(t_, q); v[2] = ADD(u, r); v[3] = ADD(w, z);               \
    v[4] = SUB(w, z);  v[5] = SUB(u, r);  v[6] = SUB(t_, q); v[7] = SUB(s_, h);             \
} while (0)
#define ADD(a, b) _mm256_add_ps(a, b)
#define SUB(a, b) _mm256_sub_ps(a, b)
#define MUL(a, b) _mm256_mul_ps(a, _mm256_set1_ps(b))

/* rows of coefficients as floats: eight of one block, or four each of two */
#define ROW8(p) _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_load_si128((const __m128i *)(p))))

TARGET_AVX2
static av_always_inline void transpose8(__m256 v[8])
{
    __m256 a[8], b[8];

    for (int i = 0; i < 4; i++) {
        a[2 * i]     = _mm256_unpacklo_ps(v[2 * i], v[2 * i + 1]);
        a[2 * i + 1] = _mm256_unpackhi_ps(v[2 * i], v[2 * i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        b[i]     = _mm256_shuffle_ps(a[i],     a[i + 2], 0x44);
        b[i + 1] = _mm256_shuffle_ps(a[i],     a[i + 2], 0xee);
        b[i + 2] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0x44);
        b[i + 3] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0xee);
    }
    for (int i = 0; i < 4; i++) {
        v[i]     = _mm256_permute2f128_ps(b[i], b[i + 4], 0x20);
        v[i + 4] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x31);
    }
}

/* Eight columns of 32-bit integers, each half of one of them four samples,
 * to 16-bit rows: r[y] has row y in its low and row y + 4 in its high half. */
TARGET_AVX2
static av_always_inline void columns_to_rows(__m256i r[4], const __m256i c[8])
{
    /* (the values fit, so nothing is saturated) */
    const __m256i p0 = _mm256_packs_epi32(c[0], c[4]), p1 = _mm256_packs_epi32(c[1], c[5]);
    const __m256i p2 = _mm256_packs_epi32(c[2], c[6]), p3 = _mm256_packs_epi32(c[3], c[7]);
    /* 0: columns 0 and 1 of the first four samples, then 4 and 5 */
    const __m256i a0 = _mm256_unpacklo_epi16(p0, p1), a1 = _mm256_unpackhi_epi16(p0, p1);
    const __m256i a2 = _mm256_unpacklo_epi16(p2, p3), a3 = _mm256_unpackhi_epi16(p2, p3);
    const __m256i b0 = _mm256_unpacklo_epi32(a0, a2), b1 = _mm256_unpackhi_epi32(a0, a2);
    const __m256i b2 = _mm256_unpacklo_epi32(a1, a3), b3 = _mm256_unpackhi_epi32(a1, a3);

    r[0] = _mm256_unpacklo_epi64(b0, b2);
    r[1] = _mm256_unpackhi_epi64(b0, b2);
    r[2] = _mm256_unpacklo_epi64(b1, b3);
    r[3] = _mm256_unpackhi_epi64(b1, b3);
}

TARGET_AVX2
static void idct_luma_avx2(uint16_t *dst, ptrdiff_t stride, const int16_t *blk,
                           const BRAWScale *sc)
{
    const __m256 half = _mm256_set1_ps(2048.5f), zero = _mm256_setzero_ps(), top = _mm256_set1_ps(4095.0f);
    __m256 v[8];
    __m256i c[8], r[4];

    for (int i = 0; i < 8; i++)
        v[i] = MUL(ROW8(blk + 8 * i), sc->luma_v[i]);
    IDCT8V(v);
    transpose8(v);
    for (int i = 0; i < 8; i++)
        v[i] = MUL(v[i], sc->luma_h[i]);
    IDCT8V(v);
    for (int i = 0; i < 8; i++)
        c[i] = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(ADD(v[i], half), zero), top));
    columns_to_rows(r, c);
    for (int y = 0; y < 4; y++) {
        _mm_storeu_si128((__m128i *)(dst + y * stride),       _mm256_castsi256_si128(r[y]));
        _mm_storeu_si128((__m128i *)(dst + (y + 4) * stride), _mm256_extracti128_si256(r[y], 1));
    }
}

/* both chroma blocks of a macroblock */
TARGET_AVX2
static void idct_chroma_avx2(int16_t *dst0, int16_t *dst1, ptrdiff_t stride,
                             const int16_t *blk0, const int16_t *blk1,
                             const BRAWScale *sc)
{
    /* Rounding to the nearest, halves away from zero, is adding the largest
     * float below a half and cutting the fraction off. */
    const __m256 sign = _mm256_set1_ps(-0.0f), below_half = _mm256_set1_ps(0x1.fffffep-2f);
    const __m256 lo = _mm256_set1_ps(-2048.0f), hi = _mm256_set1_ps(2047.0f);
    __m256 v[8], t[2][4];
    __m256i c[8], r[4];

    for (int n = 0; n < 2; n++) {
        const int16_t *const blk = n ? blk1 : blk0;
        const __m256 v0 = MUL(ROW8(blk),      sc->chroma_v[0]), v1 = MUL(ROW8(blk +  8), sc->chroma_v[1]);
        const __m256 v2 = MUL(ROW8(blk + 16), sc->chroma_v[2]), v3 = MUL(ROW8(blk + 24), sc->chroma_v[3]);
        const __m256 a = ADD(v0, v2), b = SUB(v0, v2), s = ADD(v1, v3), d = SUB(v1, v3);
        const __m256 e = MUL(d, 0.707106781186548f), g = ADD(s, e);

        t[n][0] = ADD(a, g);
        t[n][1] = ADD(b, e);
        t[n][2] = SUB(b, e);
        t[n][3] = SUB(a, g);
    }
    for (int i = 0; i < 4; i++) {
        v[i]     = t[0][i];
        v[i + 4] = t[1][i];
    }
    transpose8(v);
    for (int i = 0; i < 8; i++)
        v[i] = MUL(v[i], sc->chroma_h[i]);
    IDCT8V(v);
    for (int i = 0; i < 8; i++) {
        const __m256 x = _mm256_min_ps(_mm256_max_ps(v[i], lo), hi);
        c[i] = _mm256_cvttps_epi32(ADD(x, _mm256_or_ps(_mm256_and_ps(x, sign), below_half)));
    }
    columns_to_rows(r, c);
    for (int y = 0; y < 4; y++) {
        _mm_storeu_si128((__m128i *)(dst0 + y * stride), _mm256_castsi256_si128(r[y]));
        _mm_storeu_si128((__m128i *)(dst1 + y * stride), _mm256_extracti128_si256(r[y], 1));
    }
}
#undef ADD
#undef SUB
#undef MUL
#undef ROW8

/* a[0] * f[0] + ... + a[3] * f[3], added in that order */
#define SUM4(P, a, f) P##_add_ps(P##_add_ps(P##_add_ps(P##_mul_ps((a)[0], P##_set1_ps((f)[0])),   \
                                                       P##_mul_ps((a)[1], P##_set1_ps((f)[1]))),  \
                                            P##_mul_ps((a)[2], P##_set1_ps((f)[2]))),             \
                                 P##_mul_ps((a)[3], P##_set1_ps((f)[3])))

/* idct_luma_half() of both luma blocks of a macroblock, one in each half of the vectors */
TARGET_AVX2
static void idct_luma_half_avx2(uint16_t *dst, ptrdiff_t stride, const int16_t *blk0, const int16_t *blk1,
                                const BRAWScale *sc)
{
    const __m256 half = _mm256_set1_ps(2048.5f), zero = _mm256_setzero_ps(), top = _mm256_set1_ps(4095.0f);
    __m256 a[4], t[4], l0, l1, h0, h1;
    __m256i c[4], p, q, lo, hi;

    for (int k = 0; k < 4; k++)
        a[k] = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                   _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(blk0 + 8 * k)),
                                      _mm_loadl_epi64((const __m128i *)(blk1 + 8 * k)))));
    for (int y = 0; y < 4; y++)
        t[y] = SUM4(_mm256, a, sc->half_lv[y]);
    l0   = _mm256_unpacklo_ps(t[0], t[1]);
    h0   = _mm256_unpackhi_ps(t[0], t[1]);
    l1   = _mm256_unpacklo_ps(t[2], t[3]);
    h1   = _mm256_unpackhi_ps(t[2], t[3]);
    a[0] = _mm256_shuffle_ps(l0, l1, 0x44);
    a[1] = _mm256_shuffle_ps(l0, l1, 0xee);
    a[2] = _mm256_shuffle_ps(h0, h1, 0x44);
    a[3] = _mm256_shuffle_ps(h0, h1, 0xee);
    for (int x = 0; x < 4; x++) {
        const __m256 o = _mm256_add_ps(SUM4(_mm256, a, sc->half_lh[x]), half);
        c[x] = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(o, zero), top));
    }
    /* columns of four to rows, within each half */
    p  = _mm256_packs_epi32(c[0], c[2]);
    q  = _mm256_packs_epi32(c[1], c[3]);
    lo = _mm256_unpacklo_epi16(p, q);       /* columns 0 and 1 of rows 0 to 3 */
    hi = _mm256_unpackhi_epi16(p, q);       /* columns 2 and 3 */
    p  = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(lo, hi), 0xd8);     /* rows 0 and 1 */
    q  = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(lo, hi), 0xd8);     /* rows 2 and 3 */
    _mm_storeu_si128((__m128i *)dst,                _mm256_castsi256_si128(p));
    _mm_storeu_si128((__m128i *)(dst + stride),     _mm256_extracti128_si256(p, 1));
    _mm_storeu_si128((__m128i *)(dst + 2 * stride), _mm256_castsi256_si128(q));
    _mm_storeu_si128((__m128i *)(dst + 3 * stride), _mm256_extracti128_si256(q, 1));
}

/* idct_chroma_half() of both chroma blocks */
TARGET_AVX2
static void idct_chroma_half_avx2(int16_t *dst0, int16_t *dst1, ptrdiff_t stride,
                                  const int16_t *blk0, const int16_t *blk1, const BRAWScale *sc)
{
    const __m128 sign = _mm_set1_ps(-0.0f), below_half = _mm_set1_ps(0x1.fffffep-2f);   /* as in idct_chroma_avx2() */
    __m128 t[4], o[4];
    __m128i r0, r1;

#define ROW4(p) _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(p))))
    for (int n = 0; n < 2; n++) {
        const int16_t *const blk = n ? blk1 : blk0;
        const __m128 a = ROW4(blk), b = ROW4(blk + 8);

        for (int y = 0; y < 2; y++)
            t[2 * n + y] = _mm_add_ps(_mm_mul_ps(a, _mm_set1_ps(sc->half_cv[y][0])),
                                      _mm_mul_ps(b, _mm_set1_ps(sc->half_cv[y][1])));
    }
#undef ROW4
    _MM_TRANSPOSE4_PS(t[0], t[1], t[2], t[3]);
    for (int x = 0; x < 4; x++) {
        const __m128 v = _mm_min_ps(_mm_max_ps(SUM4(_mm, t, sc->half_ch[x]), _mm_set1_ps(-2048.0f)),
                                    _mm_set1_ps(2047.0f));
        o[x] = _mm_add_ps(v, _mm_or_ps(_mm_and_ps(v, sign), below_half));
    }
    _MM_TRANSPOSE4_PS(o[0], o[1], o[2], o[3]);
    r0 = _mm_packs_epi32(_mm_cvttps_epi32(o[0]), _mm_cvttps_epi32(o[1]));
    r1 = _mm_packs_epi32(_mm_cvttps_epi32(o[2]), _mm_cvttps_epi32(o[3]));
    _mm_storel_epi64((__m128i *)dst0,            r0);
    _mm_storel_epi64((__m128i *)(dst0 + stride), _mm_unpackhi_epi64(r0, r0));
    _mm_storel_epi64((__m128i *)dst1,            r1);
    _mm_storel_epi64((__m128i *)(dst1 + stride), _mm_unpackhi_epi64(r1, r1));
}
#undef SUM4
#endif

static av_always_inline int decode_tile_rows(AVCodecContext *avctx, int n, int hw, int avx2)
{
    BRAWContext *s = avctx->priv_data;
    const BRAWTile *tile = &s->tiles[n];
    const int mbw = tile->w >> 4, mbh = tile->h >> 3;
    const int draws = 2 * s->noise_luma_draws + s->noise_chroma_draws;
    const ptrdiff_t ys = s->y_stride, cs = s->c_stride;
    LOCAL_ALIGNED_32(int16_t, blk, [4], [64]);
    BitReader gb[4];
    int32_t ql[64], qc[32];
    uint64_t prng[2];
    int prev_dc[3] = { 0 };
    uint16_t *y = NULL;
    int16_t *c0 = NULL, *c1 = NULL;
    uint32_t *const list = hw ? s->sh.coef + s->ranges[n].src : NULL, *out = list;
    int mb = (tile->y >> 3) * s->mb_stride + (tile->x >> 4);
    int ret, my = 0, mx = 0;

    for (int p = 0; p < s->nparts_read; p++) {
        if (!tile->data[p]) {
            ret = AVERROR_INVALIDDATA;
            goto fail;
        }
        br_init(&gb[p], tile->data[p], tile->size[p]);
    }
    for (int i = 0; i < 64; i++)
        ql[i] = s->quant_luma[s->scan_luma[i]];
    for (int i = 0; i < 32; i++)
        qc[i] = s->quant_chroma[s->scan_chroma[i]];

    prng[0] = s->seed[0];
    prng[1] = s->seed[1] ^ (((tile->tx << 5) | tile->ty) * UINT64_C(0x0001000100010001));
    prng_next(prng);

    if (!hw) {
        const int lr = s->lowres;

        y  = s->y    + (tile->y >> lr) * ys + (tile->x >> lr);
        c0 = s->c[0] + (tile->y >> (lr + 1)) * cs + (tile->x >> (lr + 1));
        c1 = s->c[1] + (tile->y >> (lr + 1)) * cs + (tile->x >> (lr + 1));
    }

    for (my = 0; my < mbh; my++) {
        uint8_t *fl = (hw ? s->sh.flags : s->mbflags) + mb;

        for (mx = 0; mx < mbw; mx++) {
            int n0, n1, n2, n3;

            if (hw) {
                /* a hardware back end is handed the coefficients as a list */
                uint32_t *const rec = out;
                uint16_t *const w = (uint16_t *)(rec + 1);
                uint16_t esc[192];
                int nesc = 0, nw;

                if (s->noise) {
                    s->sh.state[2 * (mb + mx)]     = prng[0];
                    s->sh.state[2 * (mb + mx) + 1] = prng[1];
                    for (int i = 0; i < draws; i++)
                        prng_next(prng);
                }
                if ((n0 = ret = decode_block(gb, &prev_dc[0], NULL, w,                esc, &nesc, ql, s->scan_luma,   s->part_luma,   64, s->nparts_read)) < 0 ||
                    (n1 = ret = decode_block(gb, &prev_dc[0], NULL, w + n0,           esc, &nesc, ql, s->scan_luma,   s->part_luma,   64, s->nparts_read)) < 0 ||
                    (n2 = ret = decode_block(gb, &prev_dc[1], NULL, w + n0 + n1,      esc, &nesc, qc, s->scan_chroma, s->part_chroma, 32, s->nparts_read)) < 0 ||
                    (n3 = ret = decode_block(gb, &prev_dc[2], NULL, w + n0 + n1 + n2, esc, &nesc, qc, s->scan_chroma, s->part_chroma, 32, s->nparts_read)) < 0)
                    goto fail;
                fl[mx] = br_byte(&gb[0]);
                if (br_left(&gb[0]) < 0) {
                    ret = AVERROR_INVALIDDATA;
                    goto fail;
                }
                rec[0] = n0 | n1 << 8 | n2 << 16 | (unsigned)n3 << 24;
                s->sh.mb_off[mb + mx] = rec - list;
                nw = n0 + n1 + n2 + n3;
                for (int i = 0; i < nesc; i++)
                    w[nw + i] = esc[i];
                nw += nesc;
                if (nw & 1)
                    w[nw] = 0;
                out = rec + 1 + ((nw + 1) >> 1);
                continue;
            }

#if BRAW_AVX2
            if (avx2 && s->noise && s->noise_avx2)
                noise_fill_avx2(s, prng, blk);
            else
#endif
            if (s->noise)
                noise_fill(s, prng, blk);
            else
                memset(blk, 0, 4 * 64 * sizeof(int16_t));

            if ((ret = decode_block(gb, &prev_dc[0], blk[0], NULL, NULL, NULL, ql, s->scan_luma,   s->part_luma,   64, s->nparts_read)) < 0 ||
                (ret = decode_block(gb, &prev_dc[0], blk[1], NULL, NULL, NULL, ql, s->scan_luma,   s->part_luma,   64, s->nparts_read)) < 0 ||
                (ret = decode_block(gb, &prev_dc[1], blk[2], NULL, NULL, NULL, qc, s->scan_chroma, s->part_chroma, 32, s->nparts_read)) < 0 ||
                (ret = decode_block(gb, &prev_dc[2], blk[3], NULL, NULL, NULL, qc, s->scan_chroma, s->part_chroma, 32, s->nparts_read)) < 0)
                goto fail;
            fl[mx] = br_byte(&gb[0]);
            if (br_left(&gb[0]) < 0) {
                ret = AVERROR_INVALIDDATA;
                goto fail;
            }
#if BRAW_AVX2
            if (avx2 && s->lowres) {
                idct_luma_half_avx2(y + mx * 8, ys, blk[0], blk[1], &s->sh.scale);
                idct_chroma_half_avx2(c0 + mx * 4, c1 + mx * 4, cs, blk[2], blk[3], &s->sh.scale);
            } else
#endif
            if (s->lowres) {
                idct_luma_half(y + mx * 8,     ys, blk[0], &s->sh.scale);
                idct_luma_half(y + mx * 8 + 4, ys, blk[1], &s->sh.scale);
                idct_chroma_half(c0 + mx * 4, cs, blk[2], &s->sh.scale);
                idct_chroma_half(c1 + mx * 4, cs, blk[3], &s->sh.scale);
#if BRAW_AVX2
            } else if (avx2) {
                idct_luma_avx2(y + mx * 16,     ys, blk[0], &s->sh.scale);
                idct_luma_avx2(y + mx * 16 + 8, ys, blk[1], &s->sh.scale);
                idct_chroma_avx2(c0 + mx * 8, c1 + mx * 8, cs, blk[2], blk[3], &s->sh.scale);
#endif
            } else {
                idct_luma(y + mx * 16,     ys, blk[0], &s->sh.scale);
                idct_luma(y + mx * 16 + 8, ys, blk[1], &s->sh.scale);
                idct_chroma(c0 + mx * 8, cs, blk[2], &s->sh.scale);
                idct_chroma(c1 + mx * 8, cs, blk[3], &s->sh.scale);
            }
        }
        mb += s->mb_stride;
        if (!hw) {
            y  += (8 >> s->lowres) * ys;
            c0 += (4 >> s->lowres) * cs;
            c1 += (4 >> s->lowres) * cs;
        }
    }
    ret = 0;
    for (int p = 0; p < s->nparts_read; p++)
        if (br_left(&gb[p]) < 0)
            ret = AVERROR_INVALIDDATA;
    if (hw)
        s->ranges[n].size = out - list;
    if (!ret)
        return 0;
    my = mbh;

fail:
    if (hw) {
        /* the macroblocks that were not read all get one record that holds nothing */
        *out = 0;
        for (; my < mbh; my++, mx = 0, mb += s->mb_stride)
            for (; mx < mbw; mx++) {
                s->sh.mb_off[mb + mx] = out - list;
                s->sh.flags[mb + mx]  = 0;
                s->sh.state[2 * (mb + mx)] = s->sh.state[2 * (mb + mx) + 1] = 0;
            }
        s->ranges[n].size = out + 1 - list;
    }
    av_log(avctx, AV_LOG_ERROR, "damaged tile %d,%d\n", tile->tx, tile->ty);
    atomic_store(&s->tile_error, 1);
    return ret;
}

#if BRAW_AVX2
TARGET_AVX2
static int decode_tile_avx2(AVCodecContext *avctx, int n)
{
    return decode_tile_rows(avctx, n, 0, 1);
}

TARGET_AVX2
static int decode_tile_hw_avx2(AVCodecContext *avctx, int n)
{
    return decode_tile_rows(avctx, n, 1, 1);
}
#endif

static int decode_tile(AVCodecContext *avctx, void *arg, int jobnr, int threadnr)
{
#if BRAW_AVX2
    if (((const BRAWContext *)avctx->priv_data)->avx2)
        return decode_tile_avx2(avctx, jobnr);
#endif
    return decode_tile_rows(avctx, jobnr, 0, 0);
}

static int decode_tile_hw(AVCodecContext *avctx, void *arg, int jobnr, int threadnr)
{
#if BRAW_AVX2
    if (((const BRAWContext *)avctx->priv_data)->avx2)
        return decode_tile_hw_avx2(avctx, jobnr);
#endif
    return decode_tile_rows(avctx, jobnr, 1, 0);
}

#if BRAW_AVX2
/* Two samples on each side of an edge, a b | c d, eight times; b and c are
 * filtered. The weights add up to 16 at most (see parse_frame_header()) and
 * samples have 12 bits, so the sums fit 16 bits. SSE2, which x86-64 always has. */
static av_always_inline void smooth_edge(__m128i a, __m128i *b, __m128i *c, __m128i d, __m128i wx, __m128i wy)
{
    const __m128i b0 = *b, c0 = *c;

    *b = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(_mm_add_epi16(a, c0), wx), _mm_mullo_epi16(b0, wy)), 4);
    *c = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(_mm_add_epi16(b0, d), wx), _mm_mullo_epi16(c0, wy)), 4);
}
#endif

/*
 * Smoothing of block edges. Each macroblock carries four 2-bit strengths
 * (its top edge, left and right half; the edge between its two luma blocks;
 * its right edge); a strength picks one of four weight pairs from the header.
 */
static int deblock_h_edges(AVCodecContext *avctx, void *arg, int jobnr, int threadnr)
{
    BRAWContext *s = avctx->priv_data;
    const ptrdiff_t stride = s->y_stride;
    const uint8_t *fl = s->mbflags + (jobnr + 1) * s->mb_stride;
    uint16_t *r7 = s->y + (jobnr * 8 + 7) * stride;

    for (int mx = 0; mx < s->mb_w; mx++) {
        for (int half = 0; half < 2; half++) {
            const int st = (fl[mx] >> (half ? 2 : 6)) & 3;
            const int wx = s->deblock[st][0], wy = s->deblock[st][1];
            uint16_t *p = r7 + mx * 16 + half * 8;

            if (!wx && wy == 16)
                continue;
#if BRAW_AVX2
            {
                __m128i b = _mm_loadu_si128((const __m128i *)p);
                __m128i c = _mm_loadu_si128((const __m128i *)(p + stride));

                smooth_edge(_mm_loadu_si128((const __m128i *)(p - stride)), &b, &c,
                            _mm_loadu_si128((const __m128i *)(p + 2 * stride)),
                            _mm_set1_epi16(wx), _mm_set1_epi16(wy));
                _mm_storeu_si128((__m128i *)p, b);
                _mm_storeu_si128((__m128i *)(p + stride), c);
            }
#else
            for (int x = 0; x < 8; x++) {
                const int a = p[x - stride], b = p[x], c = p[x + stride], d = p[x + 2 * stride];
                p[x]          = ((a + c) * wx + b * wy) >> 4;
                p[x + stride] = ((b + d) * wx + c * wy) >> 4;
            }
#endif
        }
    }
    return 0;
}

static int deblock_v_edges(AVCodecContext *avctx, void *arg, int jobnr, int threadnr)
{
    BRAWContext *s = avctx->priv_data;
    const ptrdiff_t stride = s->y_stride;
    const uint8_t *fl = s->mbflags + jobnr * s->mb_stride;
    uint16_t *row = s->y + jobnr * 8 * stride;

    for (int mx = 0; mx < s->mb_w - 1; mx++) {
        for (int edge = 0; edge < 2; edge++) {
            const int st = (fl[mx] >> (edge ? 0 : 4)) & 3;
            const int wx = s->deblock[st][0], wy = s->deblock[st][1];
            uint16_t *p = row + mx * 16 + 6 + edge * 8;

            if (!wx && wy == 16)
                continue;
#if BRAW_AVX2
            {
#define PAIR(y) _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i *)(p + (y) * stride)), \
                                   _mm_loadl_epi64((const __m128i *)(p + ((y) + 2) * stride)))
                /* columns a b c d of rows 0 2, 1 3, 4 6, 5 7, and so on to whole columns */
                const __m128i r02 = PAIR(0), r13 = PAIR(1), r46 = PAIR(4), r57 = PAIR(5);
#undef PAIR
                const __m128i ab0 = _mm_unpacklo_epi16(r02, r13), cd0 = _mm_unpackhi_epi16(r02, r13);
                const __m128i ab1 = _mm_unpacklo_epi16(r46, r57), cd1 = _mm_unpackhi_epi16(r46, r57);
                __m128i b = _mm_unpackhi_epi64(ab0, ab1), c = _mm_unpacklo_epi64(cd0, cd1), lo, hi;

                smooth_edge(_mm_unpacklo_epi64(ab0, ab1), &b, &c, _mm_unpackhi_epi64(cd0, cd1),
                            _mm_set1_epi16(wx), _mm_set1_epi16(wy));
                lo = _mm_unpacklo_epi16(b, c);
                hi = _mm_unpackhi_epi16(b, c);
                for (int y = 0; y < 4; y++) {
                    AV_WN32(p + 1 + y * stride,       _mm_cvtsi128_si32(lo));
                    AV_WN32(p + 1 + (y + 4) * stride, _mm_cvtsi128_si32(hi));
                    lo = _mm_srli_si128(lo, 4);
                    hi = _mm_srli_si128(hi, 4);
                }
            }
#else
            for (int y = 0; y < 8; y++, p += stride) {
                const int a = p[0], b = p[1], c = p[2], d = p[3];
                p[1] = ((a + c) * wx + b * wy) >> 4;
                p[2] = ((b + d) * wx + c * wy) >> 4;
            }
#endif
        }
    }
    return 0;
}

static int parse_frame_header(AVCodecContext *avctx, const uint8_t *buf, int size)
{
    BRAWContext *s = avctx->priv_data;
    int ql[64], qc[32];
    int flags, table_mode, lscale, cscale, lmax, cmax, nstreams, x, amp;
    unsigned prev;

    if (size < BRAW_HEADER_SIZE || AV_RB32(buf) != MKBETAG('b', 'r', 'a', 'w'))
        return AVERROR_INVALIDDATA;
    if (AV_RB32(buf + 4) > size)
        return AVERROR_INVALIDDATA;
    size = AV_RB32(buf + 4);

    s->version = buf[8];
    s->qscale  = buf[9];
    s->ntw     = buf[10];
    s->nth     = buf[11];
    s->coded_w = AV_RB16(buf + 12);
    s->coded_h = AV_RB16(buf + 14);
    s->tile_h  = AV_RB16(buf + 16);
    flags      = AV_RB16(buf + 18);

    if (s->version < 1 || s->version > 5) {
        avpriv_request_sample(avctx, "Bitstream version %d", s->version);
        return AVERROR_PATCHWELCOME;
    }
    if (s->version <= 2) {
        if (flags & 0x0318)
            return AVERROR_INVALIDDATA;
        s->nparts  = 1;
        table_mode = 0;
    } else {
        s->nparts  = 4 - ((flags >> 8) & 3);
        table_mode = ((flags >> 3) & 3) + 1;
    }
    /* Known: 8x8 blocks in four streams, and (URSA Cine 12K recording below
     * the sensor's resolution) the same blocks in three, without a code
     * after a block's last coefficient. Mode 2, 12x12 blocks, is not. */
    if (!(table_mode == 0 && s->nparts == 1) && !(table_mode == 1 && s->nparts == 4) &&
        !(table_mode == 3 && s->nparts == 3)) {
        avpriv_request_sample(avctx, "Block type %d with %d partitions", table_mode, s->nparts);
        return AVERROR_PATCHWELCOME;
    }
    if (table_mode == 3) {
        /* The header measures the sensor's grid, on which a macroblock is
         * 24 by 6; coded, it is 16 by 8 like any other. */
        if (s->coded_w % 24 || s->coded_h % 6 || s->tile_h % 6)
            return AVERROR_INVALIDDATA;
        s->coded_w = s->coded_w / 24 * 16;
        s->coded_h = s->coded_h / 6 * 8;
        s->tile_h  = s->tile_h  / 6 * 8;
    }

    if (!s->ntw || !s->nth || s->ntw > 32 || !s->tile_h || (s->tile_h & 7) ||
        !s->coded_w || !s->coded_h || (s->coded_w & 15) || (s->coded_h & 7) ||
        (s->nth - 1) * s->tile_h >= s->coded_h || s->nth * s->tile_h < s->coded_h)
        return AVERROR_INVALIDDATA;
    nstreams = s->ntw * s->nth * (table_mode ? 4 : 1);
    if (nstreams > 1024)
        return AVERROR_INVALIDDATA;

    for (int i = 0; i < 4; i++) {
        s->deblock[i][0] = buf[0x14 + 2 * i];
        s->deblock[i][1] = buf[0x15 + 2 * i];
        if (2 * s->deblock[i][0] + s->deblock[i][1] > 16)
            return AVERROR_INVALIDDATA;
    }
    s->seed[0] = AV_RB64(buf + 0x11f0);
    s->seed[1] = AV_RB64(buf + 0x11f8);

    /* tiles */
    av_fast_malloc(&s->tiles, &s->tiles_size, s->ntw * s->nth * sizeof(*s->tiles));
    if (!s->tiles)
        return AVERROR(ENOMEM);
    x = 0;
    prev = BRAW_HEADER_SIZE;
    for (int tx = 0; tx < s->ntw; tx++) {
        int w = AV_RB16(buf + 0x40 + 2 * tx);

        if (table_mode == 3) {
            if (w % 24)
                return AVERROR_INVALIDDATA;
            w = w / 24 * 16;
        }
        if (!w || (w & 15) || x + w > s->coded_w)
            return AVERROR_INVALIDDATA;
        for (int ty = 0; ty < s->nth; ty++) {
            BRAWTile *t = &s->tiles[tx * s->nth + ty];

            t->tx = tx;
            t->ty = ty;
            t->x  = x;
            t->y  = ty * s->tile_h;
            t->w  = w;
            t->h  = FFMIN(s->tile_h, s->coded_h - t->y);
        }
        x += w;
    }
    if (x != s->coded_w)
        return AVERROR_INVALIDDATA;
    /* streams are stored in table order; one ends where the next begins */
    for (int i = 0; i < nstreams; i++) {
        const unsigned off  = AV_RB32(buf + 0x80 + 4 * i);
        const unsigned next = i + 1 < nstreams ? AV_RB32(buf + 0x84 + 4 * i) : size;
        const int per_tile  = table_mode ? 4 : 1;
        const int tx = i / (per_tile * s->nth), p = i / s->nth % per_tile, ty = i % s->nth;
        BRAWTile *t = &s->tiles[tx * s->nth + ty];

        if (off < prev || next < off || next > size)
            return AVERROR_INVALIDDATA;
        prev = off;
        t->data[p] = buf + off;
        t->size[p] = next - off;
    }

    /* quantisers */
    lscale = s->qscale + 4;
    cscale = FFMAX(4, (s->qscale + 5) >> 1);
    if (table_mode) {
        const int li = FFMAX((buf[0x24] & 7) - 1, 0), ci = FFMAX(((buf[0x24] >> 4) & 7) - 1, 0);

        if (li > 3 || ci > 3)
            return AVERROR_INVALIDDATA;
        if (li || ci)
            avpriv_report_missing_feature(avctx, "Verified decoding with built-in quantiser table %d/%d", li, ci);
        for (int i = 0; i < 64; i++)
            ql[i] = quant_luma_builtin[li][i];
        for (int i = 0; i < 32; i++)
            qc[i] = quant_chroma_builtin[ci][i];
        if (table_mode == 3) {
            /* flat 35, and nothing in the two rows a block does not have */
            for (int i = 0; i < 64; i++)
                ql[i] = i < 48 ? 35 : 0;
            for (int i = 0; i < 32; i++)
                qc[i] = 35;
        }
        lmax = AV_RB16(buf + 0x20);
        cmax = AV_RB16(buf + 0x22);
    } else {
        for (int i = 0; i < 64; i++)
            ql[i] = AV_RB16(buf + 0x1080 + 2 * i);
        for (int i = 0; i < 32; i++)
            qc[i] = AV_RB16(buf + 0x1100 + 2 * i);
        lmax = s->version == 1 ? 65535 : AV_RB16(buf + 0x20);
        cmax = s->version == 1 ?   256 : AV_RB16(buf + 0x22);
    }
    for (int i = 0; i < 64; i++)
        s->quant_luma[i] = FFMIN((int64_t)ql[i] * lscale * 2048, INT32_MAX);
    for (int i = 0; i < 32; i++)
        s->quant_chroma[i] = FFMIN((int64_t)qc[i] * cscale * 2048, INT32_MAX);
    s->quant_luma[0]   = FFMIN(s->quant_luma[0],   lmax * 2048);
    s->quant_luma[1]   = FFMIN(s->quant_luma[1],   lmax * 2048);
    s->quant_luma[8]   = FFMIN(s->quant_luma[8],   lmax * 2048);
    s->quant_chroma[0] = FFMIN(s->quant_chroma[0], cmax * 2048);

    /* What the transform's inputs are multiplied by. A 12K block is 12 by 6
     * samples on the sensor's grid (chroma too), of which the stream keeps 8
     * by 6 (8 by 4) coefficients; made into 8 by 8 (8 by 4) samples they
     * need the square root of the change in size, and the reference tapers
     * the two highest luma frequencies each way. */
    for (int i = 0; i < 8; i++) {
        s->sh.scale.luma_v[i]   = aan_scale[i];
        s->sh.scale.luma_h[i]   = aan_scale[i];
        s->sh.scale.chroma_h[i] = aan_scale[i];
        if (i < 4)
            s->sh.scale.chroma_v[i] = chroma_scale[i];
    }
    if (table_mode == 3) {
        /* in double and then rounded, which is how the reference's tables come out to the bit */
        static const double aan[8] = {
            0.353553390593274, 0.490392640201615, 0.461939766255643, 0.415734806151273,
            0.353553390593274, 0.277785116509801, 0.191341716182545, 0.097545161008064,
        };
        static const double taper[8] = { 1, 1, 1, 1, 1, 1, 0.875, 0.625 };
        const double lo = sqrt(2.0 / 3.0), hi = sqrt(4.0 / 3.0);

        for (int i = 0; i < 8; i++) {
            s->sh.scale.luma_v[i]   = aan[i] * hi * taper[i];
            s->sh.scale.luma_h[i]   = aan[i] * lo * taper[i];
            s->sh.scale.chroma_h[i] = aan[i] * lo;
            if (i < 4)
                s->sh.scale.chroma_v[i] = chroma_scale[i] * 0.8164965809277260f;
        }
    }

    /* scans and noise layout */
    if (table_mode) {
        s->scan_luma   = table_mode == 3 ? scan_luma_12k : scan_luma_v3;
        s->scan_chroma = scan_chroma_v3;
        s->part_luma   = s->nparts == 3 ? part_luma3   : part_luma;
        s->part_chroma = s->nparts == 3 ? part_chroma3 : part_chroma;
        s->noise_luma_byte    = noise_luma_byte_v3;
        s->noise_chroma_byte  = noise_chroma_byte_v3;
        s->noise_luma_draws   = 8;
        s->noise_chroma_draws = 4;
    } else {
        s->scan_luma   = ff_zigzag_direct;
        s->scan_chroma = scan_chroma_v1;
        s->part_luma   = part_none;
        s->part_chroma = part_none;
        s->noise_luma_byte    = noise_luma_byte_v1;
        s->noise_chroma_byte  = noise_chroma_byte_v1;
        s->noise_luma_draws   = 4;
        s->noise_chroma_draws = 2;
    }
    amp = (int)(AV_RB16(buf + 0x1c) * 0.00390625f * 86.05042266845703f);
    for (int i = 0; i < 64; i++)
        s->noise_luma_amp[i] = 32 * amp * (table_mode ? noise_luma_mul_v3 : noise_luma_mul_v1)[i];
    amp = (int)(AV_RB16(buf + 0x1e) * 0.00390625f * 172.10084533691406f);
    for (int i = 0; i < 32; i++)
        s->noise_chroma_amp[i] = 16 * amp * (table_mode ? noise_chroma_mul_v3 : noise_chroma_mul_v1)[i];

#if BRAW_AVX2
    noise_init_avx2(s);
#endif

    /* Half size: a luma block's lowest 4x4 frequencies are scan positions
     * 0..15 and a chroma block's lowest 4x2 positions 0..7, and with four
     * partitions every one of them is read from the first two (part_luma,
     * part_chroma), so the other two are not read at all. Versions
     * 1 and 2 have one stream and are read whole. The 12K's block mode is
     * not done at half size. */
    s->table_mode  = table_mode;
    s->lowres      = avctx->lowres > 0 && table_mode != 3 && s->output != BRAW_OUTPUT_PLANES;
    s->nparts_read = s->lowres && s->nparts == 4 ? 2 : s->nparts;
    if (s->lowres)
        half_matrices(&s->sh.scale);

    return 0;
}

static int alloc_planes(BRAWContext *s, int own)
{
    const int mb_w = s->coded_w >> 4, mb_h = s->coded_h >> 3;
    const int pw = s->coded_w >> s->lowres, ph = s->coded_h >> s->lowres;

    s->mb_w      = mb_w;
    s->mb_h      = mb_h;
    s->mb_stride = mb_w;
    s->y_stride  = pw;
    s->c_stride  = pw >> 1;
    s->sh.mb_w   = mb_w;
    s->sh.mb_h   = mb_h;

    av_fast_malloc(&s->mbflags, &s->mbflags_size, mb_w * mb_h);
    if (!s->mbflags)
        return AVERROR(ENOMEM);
    s->sh.planes = (BRAWPlanes) { .y_stride = s->y_stride, .c_stride = s->c_stride,
                                  .w = pw, .h = ph };
    if (!own)
        return 0;

    av_fast_malloc(&s->own_y,    &s->y_size,    (size_t)pw * ph * sizeof(*s->y));
    av_fast_malloc(&s->own_c[0], &s->c_size[0], (size_t)s->c_stride * (ph >> 1) * sizeof(*s->c[0]));
    av_fast_malloc(&s->own_c[1], &s->c_size[1], (size_t)s->c_stride * (ph >> 1) * sizeof(*s->c[1]));
    if (!s->own_y || !s->own_c[0] || !s->own_c[1])
        return AVERROR(ENOMEM);
    s->sh.planes.y    = s->own_y;
    s->sh.planes.c[0] = s->own_c[0];
    s->sh.planes.c[1] = s->own_c[1];
    return 0;
}

static void output_planes(const BRAWContext *s, AVFrame *f)
{
    for (int y = 0; y < s->coded_h; y++)
        memcpy(f->data[0] + y * f->linesize[0], s->y + y * s->y_stride, s->coded_w * 2);
    for (int p = 0; p < 2; p++)
        for (int y = 0; y < s->coded_h >> 1; y++) {
            const int16_t *src = s->c[p] + y * s->c_stride;
            uint16_t *dst = (uint16_t *)(f->data[1 + p] + y * f->linesize[1 + p]);
            for (int x = 0; x < s->coded_w >> 1; x++)
                dst[x] = src[x] + 2048;
        }
}

/* Rows of the picture per job. The 12K colour step reads 9 rows around its
 * own and has to make them first, so its jobs are larger. */
#define RENDER_ROWS(s) ((s)->sh.color.rgbw ? 64 : 16)

static int render_rows(AVCodecContext *avctx, void *arg, int jobnr, int threadnr)
{
    BRAWContext *s = avctx->priv_data;
    const int rows = RENDER_ROWS(s);
    int y0 = jobnr * rows, y1 = FFMIN(y0 + rows, s->out->height);
    int ret = ff_braw_color_rows(&s->sh.color, &s->sh.planes, s->out,
                                 s->clip.crop_x >> s->lowres, s->clip.crop_y >> s->lowres,
                                 y0, y1, s->output == BRAW_OUTPUT_FLOAT, &s->scratch[threadnr]);

    if (ret < 0)
        s->render_err = ret;    /* any of them will do */
    return ret;
}

/** An anamorphic clip is handed out as recorded, with the shape of its pixels. */
static void pixel_shape(AVCodecContext *avctx)
{
    const BRAWContext *s = avctx->priv_data;
    const BRAWClip *c = &s->clip;

    if (s->output != BRAW_OUTPUT_PLANES &&
        c->anamorphic_enable && c->anamorphic > 1 && c->anamorphic <= 4)
        avctx->sample_aspect_ratio = av_d2q(c->anamorphic, 100);
}

/** The picture's size and position inside the coded planes. */
static int picture_window(AVCodecContext *avctx)
{
    BRAWContext *s = avctx->priv_data;
    BRAWClip *c = &s->clip;

    if (c->crop_w <= 0 || c->crop_h <= 0 || c->crop_x < 0 || c->crop_y < 0 ||
        c->crop_x + c->crop_w > s->coded_w || c->crop_y + c->crop_h > s->coded_h) {
        c->crop_x = c->crop_y = 0;
        c->crop_w = s->coded_w;
        c->crop_h = s->coded_h;
    }
    /* (at half size the crop's origin is even on every camera seen) */
    if (avctx->width  != AV_CEIL_RSHIFT(c->crop_w, s->lowres) ||
        avctx->height != AV_CEIL_RSHIFT(c->crop_h, s->lowres)) {
        int ret = ff_set_dimensions(avctx, c->crop_w, c->crop_h);
        if (ret < 0)
            return ret;
        /* the lowres option asks for half size; a clip that cannot give it
         * (the 12K's block mode) comes out whole */
        avctx->width  = AV_CEIL_RSHIFT(c->crop_w, s->lowres);
        avctx->height = AV_CEIL_RSHIFT(c->crop_h, s->lowres);
    }
    avctx->coded_width  = s->coded_w;
    avctx->coded_height = s->coded_h;
    pixel_shape(avctx);

    /* let the caller pick a hardware back end, once per picture size */
    if (s->fmt_w != s->coded_w || s->fmt_h != s->coded_h) {
        const enum AVPixelFormat fmts[] = {
#if CONFIG_BRAW_VULKAN_HWACCEL
            AV_PIX_FMT_VULKAN,
#endif
            s->sw_fmt,
            AV_PIX_FMT_NONE,
        };
        int ret = ff_get_format(avctx, fmts);
        if (ret < 0)
            return ret;
        avctx->pix_fmt = ret;
        s->fmt_w = s->coded_w;
        s->fmt_h = s->coded_h;
    }
    return 0;
}

static int braw_decode_frame(AVCodecContext *avctx, AVFrame *f, int *got_frame,
                             AVPacket *avpkt)
{
    BRAWContext *s = avctx->priv_data;
    const uint8_t *buf = avpkt->data;
    int size = avpkt->size, ret;
    int64_t t[3];

    s->bmdf      = NULL;
    s->bmdf_size = 0;

    /* a packet is a 'bmdf' metadata box followed by the 'braw' picture box */
    while (size >= 8 && AV_RL32(buf + 4) != MKTAG('b', 'r', 'a', 'w') &&
           AV_RL32(buf) != MKTAG('b', 'r', 'a', 'w')) {
        const unsigned box = AV_RB32(buf);

        if (box < 8 || box > size)
            return AVERROR_INVALIDDATA;
        if (AV_RL32(buf + 4) == MKTAG('b', 'm', 'd', 'f')) {
            s->bmdf      = buf + 8;
            s->bmdf_size = box - 8;
        }
        buf  += box;
        size -= box;
    }
    if (size < 8)
        return AVERROR_INVALIDDATA;
    if (AV_RL32(buf) != MKTAG('b', 'r', 'a', 'w')) {    /* size, then tag */
        buf  += 4;
        size -= 4;
    }

    ret = parse_frame_header(avctx, buf, size);
    if (ret < 0)
        return ret;

    if (s->output == BRAW_OUTPUT_PLANES) {
        if (avctx->width != s->coded_w || avctx->height != s->coded_h) {
            ret = ff_set_dimensions(avctx, s->coded_w, s->coded_h);
            if (ret < 0)
                return ret;
            avctx->width  = s->coded_w;
            avctx->height = s->coded_h;
        }
    } else {
        BRAWFrameMeta meta;

        ff_braw_parse_frame_meta(s->bmdf, s->bmdf_size, &meta);
        meta.version = s->version;
        if (s->clip.sidecar_set & BRAW_SET_KELVIN)
            meta.kelvin = s->clip.sidecar.kelvin;
        if (s->clip.sidecar_set & BRAW_SET_TINT)
            meta.tint = s->clip.sidecar.tint;
        if (s->clip.sidecar_set & BRAW_SET_ISO)
            meta.iso = s->clip.sidecar.iso;
        if (s->clip.sidecar_set & BRAW_SET_EXPOSURE)
            meta.exposure = s->clip.sidecar.exposure;
        if (s->clip.sidecar_set & BRAW_SET_ANALOG_GAIN)
            meta.analog_gain = s->clip.sidecar.analog_gain;
        if (s->kelvin != BRAW_KEEP)
            meta.kelvin = s->kelvin;
        if (s->tint != BRAW_KEEP)
            meta.tint = s->tint;
        if (s->iso != BRAW_KEEP)
            meta.iso = s->iso;
        if (s->exposure != BRAW_KEEP)
            meta.exposure = s->exposure;
        ret = ff_braw_color_setup(avctx, &s->sh.color, &s->clip, &meta, s->gamma, s->gamut,
                                  s->gamut_compression);
        if (ret < 0)
            return ret;
        if (s->lowres) {
            /* half size: a chroma sample per 2x2 luma samples, both planes
             * centred on the cell, so each pixel takes its cell's sample */
            s->sh.color.phase[0] = s->sh.color.phase[1] = 0;
            memset(s->sh.color.nb_luma,   0, sizeof(s->sh.color.nb_luma));
            memset(s->sh.color.nb_chroma, 0, sizeof(s->sh.color.nb_chroma));
        }
        ret = picture_window(avctx);
        if (ret < 0)
            return ret;
    }

    ret = ff_thread_get_buffer(avctx, f, 0);
    if (ret < 0)
        return ret;

    ret = alloc_planes(s, !avctx->hwaccel);
    if (ret < 0)
        return ret;
    if (avctx->hwaccel) {
        s->sh.frame  = f;
        s->sh.crop_x = s->clip.crop_x >> s->lowres;
        s->sh.crop_y = s->clip.crop_y >> s->lowres;
        s->sh.lowres = s->lowres;
        s->sh.flt    = s->output == BRAW_OUTPUT_FLOAT;
        s->sh.fill_noise        = s->noise;
        s->sh.quant_luma        = s->quant_luma;
        s->sh.quant_chroma      = s->quant_chroma;
        s->sh.luma_draws        = s->noise_luma_draws;
        s->sh.chroma_draws      = s->noise_chroma_draws;
        s->sh.noise_step        = noise_step;
        s->sh.noise_luma_byte   = s->noise_luma_byte;
        s->sh.noise_chroma_byte = s->noise_chroma_byte;
        s->sh.noise_luma_amp    = s->noise_luma_amp;
        s->sh.noise_chroma_amp  = s->noise_chroma_amp;
        s->sh.deblocking        = s->deblocking && !s->lowres;
        memcpy(s->sh.deblock, s->deblock, sizeof(s->sh.deblock));
        av_refstruct_unref(&s->sh.hwaccel_picture_private);
        ret = ff_hwaccel_frame_priv_alloc(avctx, &s->sh.hwaccel_picture_private);
        if (ret < 0)
            return ret;
        av_fast_malloc(&s->ranges, &s->ranges_size, s->ntw * s->nth * sizeof(*s->ranges));
        if (!s->ranges)
            return AVERROR(ENOMEM);
        for (int i = 0, mbs = 0; i < s->ntw * s->nth; i++) {
            /* (a damaged tile ends with one more word) */
            s->ranges[i] = (struct BRAWRange) { .src = mbs * 193 + i };
            mbs += (s->tiles[i].w >> 4) * (s->tiles[i].h >> 3);
        }
        s->sh.ranges    = s->ranges;
        s->sh.nb_ranges = s->ntw * s->nth;
        ret = ffhwaccel(avctx->hwaccel)->start_frame(avctx, NULL, NULL, 0);
        if (ret < 0)
            return ret;
    }
    s->y    = s->sh.planes.y;
    s->c[0] = s->sh.planes.c[0];
    s->c[1] = s->sh.planes.c[1];

    atomic_store(&s->tile_error, 0);
    t[0] = av_gettime_relative();
    avctx->execute2(avctx, avctx->hwaccel ? decode_tile_hw : decode_tile, NULL, NULL, s->ntw * s->nth);
    t[1] = av_gettime_relative();
    if (atomic_load(&s->tile_error) && (avctx->err_recognition & AV_EF_EXPLODE))
        return AVERROR_INVALIDDATA;

    if (s->deblocking && !s->lowres && !avctx->hwaccel) {
        avctx->execute2(avctx, deblock_h_edges, NULL, NULL, s->mb_h - 1);
        avctx->execute2(avctx, deblock_v_edges, NULL, NULL, s->mb_h);
    }
    t[2] = av_gettime_relative();

    if (s->output == BRAW_OUTPUT_PLANES) {
        output_planes(s, f);
    } else if (avctx->hwaccel) {
        /* close the gaps between the tiles' coefficient records */
        s->sh.coef_words = 0;
        for (int i = 0; i < s->sh.nb_ranges; i++) {
            const BRAWTile *tile = &s->tiles[i];
            uint32_t *off = s->sh.mb_off + (tile->y >> 3) * s->mb_stride + (tile->x >> 4);

            s->ranges[i].dst  = s->sh.coef_words;
            s->sh.coef_words += s->ranges[i].size;
            for (int my = 0; my < tile->h >> 3; my++, off += s->mb_stride)
                for (int mx = 0; mx < tile->w >> 4; mx++)
                    off[mx] += s->ranges[i].dst;
        }
        ret = ffhwaccel(avctx->hwaccel)->end_frame(avctx);
        av_refstruct_unref(&s->sh.hwaccel_picture_private);
        s->sh.frame = NULL;
        if (ret < 0)
            return ret;
        f->color_range     = AVCOL_RANGE_JPEG;
        f->colorspace      = AVCOL_SPC_RGB;
        f->color_trc       = s->sh.color.trc;
        f->color_primaries = s->sh.color.primaries;
    } else {
        s->out = f;
        if (s->nb_scratch < avctx->thread_count) {
            BRAWScratch *sc = av_realloc_array(s->scratch, FFMAX(avctx->thread_count, 1), sizeof(*sc));
            if (!sc)
                return AVERROR(ENOMEM);
            memset(sc + s->nb_scratch, 0, (FFMAX(avctx->thread_count, 1) - s->nb_scratch) * sizeof(*sc));
            s->scratch    = sc;
            s->nb_scratch = FFMAX(avctx->thread_count, 1);
        }
        s->render_err = 0;
        avctx->execute2(avctx, render_rows, NULL, NULL, (f->height + RENDER_ROWS(s) - 1) / RENDER_ROWS(s));
        s->out = NULL;
        if (s->render_err < 0)
            return s->render_err;
        f->color_range     = AVCOL_RANGE_JPEG;
        f->colorspace      = AVCOL_SPC_RGB;
        f->color_trc       = s->sh.color.trc;
        f->color_primaries = s->sh.color.primaries;
    }
    av_log(avctx, AV_LOG_DEBUG, "time: tiles %d x %d in %.1f ms, edge filter %.1f ms, picture %.1f ms\n",
           s->ntw, s->nth, (t[1] - t[0]) / 1000.0, (t[2] - t[1]) / 1000.0, (av_gettime_relative() - t[2]) / 1000.0);

    f->pict_type = AV_PICTURE_TYPE_I;
    f->flags    |= AV_FRAME_FLAG_KEY;
    *got_frame   = 1;

    return avpkt->size;
}

static av_cold int braw_decode_init(AVCodecContext *avctx)
{
    BRAWContext *s = avctx->priv_data;
    static AVOnce init_once = AV_ONCE_INIT;

    if (ff_thread_once(&init_once, braw_static_init))
        return AVERROR_UNKNOWN;

    atomic_init(&s->tile_error, 0);
#if BRAW_AVX2
    s->avx2 = (av_get_cpu_flags() & (AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_BMI2)) ==
              (AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_BMI2);
#endif

    ff_braw_parse_extradata(avctx, avctx->extradata, avctx->extradata_size, &s->clip);
    s->gamma = s->gamut = -1;
#define OVERRIDE(opt, field) if (s->opt != BRAW_KEEP) s->clip.field = s->opt
    OVERRIDE(contrast,          contrast);
    OVERRIDE(saturation,        saturation);
    OVERRIDE(midpoint,          midpoint);
    OVERRIDE(highlights,        highlights);
    OVERRIDE(shadows,           shadows);
    OVERRIDE(black_level,       black_level);
    OVERRIDE(white_level,       white_level);
    OVERRIDE(video_black_level, video_black_level);
    if (s->gamma_name && (s->gamma = ff_braw_find_gamma(s->gamma_name)) < 0) {
        av_log(avctx, AV_LOG_ERROR, "Unknown gamma \"%s\"\n", s->gamma_name);
        return AVERROR(EINVAL);
    }
    if (s->gamut_name && (s->gamut = ff_braw_find_gamut(s->gamut_name)) < 0) {
        av_log(avctx, AV_LOG_ERROR, "Unknown gamut \"%s\"\n", s->gamut_name);
        return AVERROR(EINVAL);
    }

    switch (s->output) {
    case BRAW_OUTPUT_PLANES: avctx->pix_fmt = AV_PIX_FMT_YUV420P12; break;
    case BRAW_OUTPUT_FLOAT:  avctx->pix_fmt = AV_PIX_FMT_GBRPF32;   break;
    default:                 avctx->pix_fmt = AV_PIX_FMT_GBRP16;    break;
    }
    s->sw_fmt = avctx->pix_fmt;
    if (s->output != BRAW_OUTPUT_PLANES) {
        s->sh.color.table = av_malloc_array(BRAW_TABLE_SIZE, sizeof(*s->sh.color.table));
        if (!s->sh.color.table)
            return AVERROR(ENOMEM);
        avctx->color_range = AVCOL_RANGE_JPEG;
        avctx->colorspace  = AVCOL_SPC_RGB;
        pixel_shape(avctx);
        if (s->clip.crop_w > 0 && s->clip.crop_h > 0)
            return ff_set_dimensions(avctx, s->clip.crop_w, s->clip.crop_h);
    }

    return 0;
}

static av_cold int braw_decode_close(AVCodecContext *avctx)
{
    BRAWContext *s = avctx->priv_data;

    av_freep(&s->tiles);
    av_freep(&s->ranges);
    av_freep(&s->own_y);
    av_freep(&s->own_c[0]);
    av_freep(&s->own_c[1]);
    av_refstruct_unref(&s->sh.hwaccel_picture_private);
    av_freep(&s->mbflags);
    av_freep(&s->sh.color.table);
    for (int i = 0; i < s->nb_scratch; i++)
        av_freep(&s->scratch[i].buf);
    av_freep(&s->scratch);

    return 0;
}

#define OFFSET(x) offsetof(BRAWContext, x)
#define VD AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM
static const AVOption braw_options[] = {
    { "output", "what the decoder hands out", OFFSET(output), AV_OPT_TYPE_INT, { .i64 = BRAW_OUTPUT_PICTURE }, 0, BRAW_OUTPUT_NB - 1, VD, .unit = "output" },
    { "picture", "the developed picture, 16-bit RGB", 0, AV_OPT_TYPE_CONST, { .i64 = BRAW_OUTPUT_PICTURE }, 0, 0, VD, .unit = "output" },
    { "float", "the developed picture, 32-bit float RGB, values outside 0..1 kept", 0, AV_OPT_TYPE_CONST, { .i64 = BRAW_OUTPUT_FLOAT }, 0, 0, VD, .unit = "output" },
    { "planes", "the coded planes before any colour processing (for testing)", 0, AV_OPT_TYPE_CONST, { .i64 = BRAW_OUTPUT_PLANES }, 0, 0, VD, .unit = "output" },
    { "noise", "reconstruct the sensor noise the encoder removed, as the reference decoder does", OFFSET(noise), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, VD },
    { "deblock", "smooth block edges as signalled in the bitstream", OFFSET(deblocking), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, VD },
    { "gamma", "output curve, by its name in Blackmagic's software (default: the clip's own)", OFFSET(gamma_name), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, VD },
    { "gamut", "output gamut, by its name in Blackmagic's software (default: the clip's own)", OFFSET(gamut_name), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, VD },
    { "gamut_compression", "gamut compression (-1: as the clip says)", OFFSET(gamut_compression), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 1, VD },
    { "kelvin", "white balance colour temperature (default: as shot)", OFFSET(kelvin), AV_OPT_TYPE_INT, { .i64 = BRAW_KEEP }, BRAW_KEEP, 50000, VD },
    { "tint", "white balance tint (default: as shot)", OFFSET(tint), AV_OPT_TYPE_INT, { .i64 = BRAW_KEEP }, BRAW_KEEP, 150, VD },
    { "iso", "ISO (default: as shot)", OFFSET(iso), AV_OPT_TYPE_INT, { .i64 = BRAW_KEEP }, BRAW_KEEP, 1000000, VD },
    { "exposure", "exposure adjustment in stops (default: as shot)", OFFSET(exposure), AV_OPT_TYPE_FLOAT, { .dbl = BRAW_KEEP }, BRAW_KEEP, 5, VD },
#define TONE(name, field, help, max)     { name, help " (gamma Blackmagic Design Custom; default: the clip's own)", OFFSET(field), AV_OPT_TYPE_FLOAT, { .dbl = BRAW_KEEP }, BRAW_KEEP, max, VD }
    TONE("contrast",    contrast,    "tone curve contrast",    2),
    TONE("saturation",  saturation,  "saturation",             4),
    TONE("midpoint",    midpoint,    "tone curve midpoint",    1),
    TONE("highlights",  highlights,  "tone curve highlights",  2),
    TONE("shadows",     shadows,     "tone curve shadows",     2),
    TONE("black_level", black_level, "tone curve black level", 1),
    TONE("white_level", white_level, "tone curve white level", 2),
    { "video_black_level", "video black level (gamma Blackmagic Design Custom; default: the clip's own)", OFFSET(video_black_level), AV_OPT_TYPE_INT, { .i64 = BRAW_KEEP }, BRAW_KEEP, 1, VD },
    { NULL },
};

static const AVClass braw_class = {
    .class_name = "braw",
    .item_name  = av_default_item_name,
    .option     = braw_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_braw_decoder = {
    .p.name           = "braw",
    .p.max_lowres     = 1,
    CODEC_LONG_NAME("Blackmagic RAW"),
    .p.type           = AVMEDIA_TYPE_VIDEO,
    .p.id             = AV_CODEC_ID_BRAW,
    .p.priv_class     = &braw_class,
    .priv_data_size   = sizeof(BRAWContext),
    .init             = braw_decode_init,
    .close            = braw_decode_close,
    FF_CODEC_DECODE_CB(braw_decode_frame),
    /* no frame threading: a frame here is hundreds of megabytes, and working
     * on several at once was measured at half the speed of slice threading */
    .p.capabilities   = AV_CODEC_CAP_DR1 |
                        AV_CODEC_CAP_SLICE_THREADS,
    .caps_internal    = FF_CODEC_CAP_INIT_CLEANUP,
    .hw_configs       = (const AVCodecHWConfigInternal *const []) {
#if CONFIG_BRAW_VULKAN_HWACCEL
        HWACCEL_VULKAN(braw),
#endif
        NULL
    },
};
