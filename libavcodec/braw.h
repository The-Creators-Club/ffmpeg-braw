/*
 * Blackmagic RAW decoder: shared declarations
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

#ifndef AVCODEC_BRAW_H
#define AVCODEC_BRAW_H

#include <stddef.h>
#include <stdint.h>

#include "libavutil/frame.h"

#include "avcodec.h"

enum BRAWGamma {
    BRAW_GAMMA_FILM,
    BRAW_GAMMA_VIDEO,
    BRAW_GAMMA_EXTENDED_VIDEO,
    BRAW_GAMMA_CUSTOM,
    BRAW_GAMMA_LINEAR,
    BRAW_GAMMA_HLG,
    BRAW_GAMMA_PQ,
    BRAW_GAMMA_REC709,
    BRAW_GAMMA_ACESCCT,
    BRAW_GAMMA_VLOG,
    BRAW_GAMMA_SLOG3,
    BRAW_GAMMA_NLOG,
    BRAW_GAMMA_CLOG2,
    BRAW_GAMMA_LOGC3,
    BRAW_GAMMA_DAVINCI,
    BRAW_GAMMA_LLOG,
    BRAW_GAMMA_LOGC4,
    BRAW_GAMMA_NB
};

#define BRAW_TABLE_SIZE 32768

/** Per-frame settings (the packet's 'bmdf' records), 0 = not stated. */
typedef struct BRAWFrameMeta {
    int kelvin, tint, iso;
    float exposure, analog_gain;
    int version;                ///< bitstream version (from the picture header)
} BRAWFrameMeta;

#define BRAW_SET_KELVIN      1
#define BRAW_SET_TINT        2
#define BRAW_SET_ISO         4
#define BRAW_SET_EXPOSURE    8
#define BRAW_SET_ANALOG_GAIN 16

/** What the clip's own metadata says (the movie's 'meta' atom, a sidecar file). */
typedef struct BRAWClip {
    int valid;
    uint32_t camera;            ///< FNV-1a of camera_type
    int variant;                ///< the sample description's 'ctrn'
    int gamma;                  ///< enum BRAWGamma, -1 unknown
    int gamut;                  ///< index into braw_gamuts, -1 unknown
    int gen;                    ///< colour science generation
    int crop_x, crop_y, crop_w, crop_h;
    float contrast, saturation, midpoint, highlights, shadows;
    float black_level, white_level;
    int video_black_level;
    int gamut_compression;      ///< -1 not stated
    float analog_gain;          ///< 0 not stated
    int anamorphic_enable;      ///< shot through an anamorphic lens: pixels are wider than high
    float anamorphic;           ///< by this much
    BRAWFrameMeta sidecar;      ///< per-frame settings a sidecar file overrides,
    int sidecar_set;            ///< and which of them (BRAW_SET_*)
} BRAWClip;

/** Everything the per-pixel colour stage needs, derived from the above. */
typedef struct BRAWColor {
    /* the settings the derived values belong to */
    BRAWFrameMeta meta;
    int gamma, gamut, gen, gamut_compression;
    int ready;

    float lin_slope, lin_offset;    ///< 12-bit code to linear sensor value
    float lin_a, lin_b, lin_c, lin_thr;
    float luma_floor, noise;
    int   directed;                 ///< versions 1 and 2: chroma follows the luma between two neighbours
    int   rgbw;                     ///< URSA Cine 12K sensors: their own reconstruction, in linear light
    float grey[2];                  ///< rgbw: a grey's chroma per unit of luma
    float rgbw_luma[4096];          ///< rgbw: a luma value made linear,
    float rgbw_under[4096];         ///<       the same above black (at least the noise),
    float rgbw_chroma[4096];        ///<       a chroma value (+ 2048) made linear
    float gain[3], offset[3];       ///< white balance around the black level
    float black, max;
    float m[2][6];                  ///< camera to gamut; the same after desaturation
    int   compress;
    float gc[6];
    float scale;
    int   saturate;
    float sat;
    int   phase[2];                 ///< where the two chroma planes sit in a 2x2 cell
    int   trc, primaries;           ///< what the output is, as AVColorTransferCharacteristic and
                                    ///< AVColorPrimaries, where FFmpeg has a name for it
    int8_t nb_luma[2][4][4][2];     ///< per chroma plane and pixel phase: 4 neighbours (x, y)
    int8_t nb_chroma[2][4][4][2];
    float *table;                   ///< BRAW_TABLE_SIZE entries: 15-bit linear to output
} BRAWColor;

/** The decoded sensor picture a frame is rendered from. */
typedef struct BRAWPlanes {
    uint16_t *y;
    int16_t *c[2];
    ptrdiff_t y_stride, c_stride;   ///< in samples
    int w, h;                       ///< luma size
} BRAWPlanes;

/* what the inverse transform multiplies its inputs by, per frequency */
typedef struct BRAWScale {
    float luma_v[8], luma_h[8];
    float chroma_v[4], chroma_h[8];
    /* half size (lowres 1): the low frequencies straight to half as many
     * samples, [output sample][frequency]. Made from the scales above by the
     * full transform (each pair of its outputs averaged), so both sizes agree. */
    float half_lv[4][4], half_lh[4][4];
    float half_cv[2][2], half_ch[4][4];
} BRAWScale;

/**
 * What a hardware back end needs from the decoder. The decoder's private
 * context starts with this.
 */
typedef struct BRAWShared {
    const AVClass *class;
    AVFrame *frame;                 ///< the frame being decoded
    void *hwaccel_picture_private;
    BRAWColor color;                ///< the current frame's colour parameters
    BRAWPlanes planes;              ///< the sensor planes: their size, and without a back end, where they are
    BRAWScale scale;                ///< the current frame's transform scales
    int crop_x, crop_y;             ///< the picture's position in the planes
    int lowres;                     ///< 1: the planes, and the picture, are half size
    int mb_w, mb_h;                 ///< macroblocks across and down (16x8 coded luma samples
                                    ///< each, whatever the planes' size)
    int flt;                        ///< float output

    /* A back end makes the planes itself. Its start_frame() says where the
     * decoder puts what it needs for that, per macroblock (16x8 coded luma
     * samples, mb_w of them in a row): */
    uint64_t *state;                ///< the noise generator's state before the macroblock (2 words)
    uint8_t  *flags;                ///< the edge filter strengths
    uint32_t *mb_off;               ///< where its record starts in the packed coefficient words
    /* The coded coefficients, as a record per macroblock: a 32-bit word
     * holding four counts (bits 0-7 and 8-15 the two luma blocks, 16-23 and
     * 24-31 the two chroma blocks), then that many 16-bit words, block
     * after block. A block's first is its DC value, ready to use. The
     * others are AC coefficients as they are coded, to be multiplied by
     * quant_luma / quant_chroma (16.16, by position, rounded, clipped to
     * 16 bits): position in the block << 10, and in the low bits the
     * value + 256, or 512 + the number of the wide value that holds it.
     * The macroblock's wide values (16 bits, signed) follow its last
     * coefficient, and zeros up to a whole 32-bit word.
     * Room for 193 32-bit words per macroblock and one more per tile.
     * Tiles are decoded side by side, so each writes the stretch that
     * begins at its ranges[].src; packed, the stretches follow one another
     * without gaps (ranges[].dst, coef_words in all). */
    uint32_t *coef;
    struct BRAWRange {
        uint32_t src, dst, size;    ///< in words
    } *ranges;
    int nb_ranges;
    uint32_t coef_words;

    /* ... and the decoder says how to finish the job: */
    const int32_t *quant_luma, *quant_chroma;               ///< [64], [32]
    int fill_noise;                 ///< uncoded coefficients get noise
    int luma_draws, chroma_draws;   ///< generator outputs used per luma block / per chroma block pair
    const int8_t  *noise_step;      ///< [256]
    const uint8_t *noise_luma_byte, *noise_chroma_byte;     ///< [64], [32]
    const int     *noise_luma_amp,  *noise_chroma_amp;      ///< [64], [32]
    int deblocking;                 ///< the edge filter is wanted
    uint8_t deblock[4][2];          ///< its weights (neighbours, centre) by strength
} BRAWShared;


int ff_braw_parse_extradata(void *logctx, const uint8_t *data, int size, BRAWClip *clip);
void ff_braw_parse_frame_meta(const uint8_t *bmdf, int size, BRAWFrameMeta *meta);

/**
 * Derive the colour parameters for one frame.
 * @return 0, or a negative error code when the camera or a setting is not supported
 */
int ff_braw_color_setup(void *logctx, BRAWColor *col, const BRAWClip *clip,
                        const BRAWFrameMeta *meta, int gamma, int gamut,
                        int gamut_compression);

/** Working memory of one thread of the colour stage, kept between calls. */
typedef struct BRAWScratch {
    float *buf;
    unsigned size;
} BRAWScratch;

/**
 * Render rows [y0, y1) of the output picture (planar G, B, R).
 * @param flt write 32-bit float instead of 16-bit integer
 * @param sc  the calling thread's working memory (starts out zeroed, freed by the caller)
 * @return 0, or AVERROR(ENOMEM)
 */
int ff_braw_color_rows(const BRAWColor *col, const BRAWPlanes *pl, AVFrame *frame,
                       int crop_x, int crop_y, int y0, int y1, int flt, BRAWScratch *sc);

int ff_braw_find_gamma(const char *name);
int ff_braw_find_gamut(const char *name);

#endif /* AVCODEC_BRAW_H */
