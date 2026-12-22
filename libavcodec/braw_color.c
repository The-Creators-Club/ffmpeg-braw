/*
 * Blackmagic RAW decoder: from the decoded sensor planes to a picture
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
 * The colour stage: the clip's and the frame's metadata plus the camera's
 * calibration give white balance gains, a matrix into the output gamut and
 * a one-dimensional output curve; the picture is then made pixel by pixel
 * from the luma plane and the two half-size chroma planes.
 */

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"

#include "libavutil/avstring.h"
#include "libavutil/common.h"
#include "libavutil/cpu.h"
#include "libavutil/internal.h"
#include "libavutil/intfloat.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/log.h"
#include "libavutil/macros.h"
#include "libavutil/mem.h"

#include "braw.h"
#include "braw_cameras.h"

/* The colour stage is built twice, the second time for AVX2, along with a
 * few loops written out for it. */
#if ARCH_X86_64 && defined(__GNUC__) && !defined(__AVX2__)
#include <immintrin.h>
#define BRAW_AVX2 1
#define TARGET_AVX2 __attribute__((target("avx2")))
#else
#define BRAW_AVX2 0
#endif

/* The per-pixel loops select between values, one of which holds a division;
 * gcc only turns that into vector code if it may compute the division where
 * its result is not used, which it does not do while it thinks a floating
 * point exception could be observed. Results are the same either way. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-trapping-math")
#endif

static const char *const gamma_names[BRAW_GAMMA_NB] = {
    [BRAW_GAMMA_FILM]           = "Blackmagic Design Film",
    [BRAW_GAMMA_VIDEO]          = "Blackmagic Design Video",
    [BRAW_GAMMA_EXTENDED_VIDEO] = "Blackmagic Design Extended Video",
    [BRAW_GAMMA_CUSTOM]         = "Blackmagic Design Custom",
    [BRAW_GAMMA_LINEAR]         = "Linear",
    [BRAW_GAMMA_HLG]            = "Rec.2100 Hybrid Log Gamma",
    [BRAW_GAMMA_PQ]             = "Rec.2100 ST2084 (PQ)",
    [BRAW_GAMMA_REC709]         = "Rec.709",
    [BRAW_GAMMA_ACESCCT]        = "ACEScct",
    [BRAW_GAMMA_VLOG]           = "V-Log",
    [BRAW_GAMMA_SLOG3]          = "S-Log3",
    [BRAW_GAMMA_NLOG]           = "N-Log",
    [BRAW_GAMMA_CLOG2]          = "Canon Log2",
    [BRAW_GAMMA_LOGC3]          = "ARRI LogC3",
    [BRAW_GAMMA_DAVINCI]        = "DaVinci Intermediate",
    [BRAW_GAMMA_LLOG]           = "L-Log",
    [BRAW_GAMMA_LOGC4]          = "ARRI LogC4",
};

int ff_braw_find_gamma(const char *name)
{
    for (int i = 0; i < BRAW_GAMMA_NB; i++)
        if (!av_strcasecmp(name, gamma_names[i]))
            return i;
    return -1;
}

int ff_braw_find_gamut(const char *name)
{
    for (int i = 0; i < FF_ARRAY_ELEMS(braw_gamuts); i++)
        if (!av_strcasecmp(name, braw_gamuts[i].name))
            return i;
    return -1;
}

/* ---- metadata ---------------------------------------------------------- */

static uint32_t fnv1a(const uint8_t *s, int len)
{
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len && s[i]; i++)
        h = (h ^ s[i]) * 0x01000193;
    return h;
}

static int key_is(const uint8_t *key, int len, const char *name)
{
    return len == strlen(name) && !memcmp(key, name, len);
}

static float value_float(const uint8_t *v, int len, int type)
{
    if (type == 23 && len >= 4)
        return av_int2float(AV_RB32(v));
    if (len == 1)
        return v[0];
    if (len == 2)
        return type == 21 || type == 66 ? (int16_t)AV_RB16(v) : AV_RB16(v);
    if (len == 4)
        return type == 21 || type == 67 ? (int32_t)AV_RB32(v) : AV_RB32(v);
    return 0;
}

/** One clip setting, by its metadata name; str and f are the value both ways. */
static void clip_set(BRAWClip *clip, const uint8_t *key, int klen, const char *str, float f)
{
    if (key_is(key, klen, "viewing_gamma")) {
        clip->gamma = ff_braw_find_gamma(str);
    } else if (key_is(key, klen, "viewing_gamut")) {
        clip->gamut = ff_braw_find_gamut(str);
    } else if (key_is(key, klen, "viewing_bmdgen")) {
        clip->gen = f;
    } else if (key_is(key, klen, "tone_curve_contrast")) {
        clip->contrast = f;
    } else if (key_is(key, klen, "tone_curve_saturation")) {
        clip->saturation = f;
    } else if (key_is(key, klen, "tone_curve_midpoint")) {
        clip->midpoint = f;
    } else if (key_is(key, klen, "tone_curve_highlights")) {
        clip->highlights = f;
    } else if (key_is(key, klen, "tone_curve_shadows")) {
        clip->shadows = f;
    } else if (key_is(key, klen, "tone_curve_black_level")) {
        clip->black_level = f;
    } else if (key_is(key, klen, "tone_curve_white_level")) {
        clip->white_level = f;
    } else if (key_is(key, klen, "tone_curve_video_black_level")) {
        clip->video_black_level = f;
    } else if (key_is(key, klen, "gamut_compression_enable")) {
        clip->gamut_compression = f != 0;
    } else if (key_is(key, klen, "analog_gain")) {
        clip->analog_gain = f;
    } else if (key_is(key, klen, "anamorphic_enable")) {
        clip->anamorphic_enable = f != 0;
    } else if (key_is(key, klen, "anamorphic")) {
        clip->anamorphic = strtod(str, NULL);       /* "1.8x" */
    }
}

static void clip_item(BRAWClip *clip, const uint8_t *key, int klen,
                      const uint8_t *v, int len, int type)
{
    char str[64];

    memcpy(str, v, FFMIN(len, sizeof(str) - 1));
    str[FFMIN(len, sizeof(str) - 1)] = 0;

    if (key_is(key, klen, "camera_type")) {
        clip->camera = fnv1a(v, len);
    } else if (key_is(key, klen, "crop_origin") && len >= 8) {
        clip->crop_x = lrintf(av_int2float(AV_RB32(v)));
        clip->crop_y = lrintf(av_int2float(AV_RB32(v + 4)));
    } else if (key_is(key, klen, "crop_size") && len >= 8) {
        clip->crop_w = lrintf(av_int2float(AV_RB32(v)));
        clip->crop_h = lrintf(av_int2float(AV_RB32(v + 4)));
    } else {
        clip_set(clip, key, klen, str, value_float(v, len, type));
    }
}

/**
 * A sidecar file: a JSON object whose members are clip settings under their
 * metadata names. Settings that can change during a clip are objects that
 * map a timecode to a value; the first one is used for the whole clip.
 */
static void parse_sidecar(void *logctx, BRAWClip *clip, const uint8_t *p, int size)
{
    const uint8_t *end = p + size;
    int depth = 0, several = 0;
    const uint8_t *key = NULL;
    int klen = 0, taken = 0;

    while (p < end) {
        const uint8_t *v;
        char str[64];
        int len, quoted;

        if (*p == '{') {
            depth++;
            taken = 0;
        } else if (*p == '}') {
            depth--;
        }
        if (*p != '"') {
            p++;
            continue;
        }
        /* a member name, then its value */
        v = ++p;
        while (p < end && *p != '"')
            p++;
        len = p - v;
        for (p++; p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n'); p++);
        if (p >= end || *p != ':')
            continue;
        for (p++; p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n'); p++);
        if (p >= end)
            break;
        if (depth == 1) {
            key  = v;
            klen = len;
            if (*p == '{')
                continue;           /* its members come next, one level down */
        } else if (depth != 2 || !key) {
            continue;
        } else if (taken++) {
            several = 1;
            continue;
        }
        quoted = *p == '"';
        v = p += quoted;
        while (p < end && (quoted ? *p != '"' : *p != ',' && *p != '}' && *p > ' '))
            p++;
        len = FFMIN(p - v, sizeof(str) - 1);
        memcpy(str, v, len);
        str[len] = 0;
        p += quoted && p < end;

        if (depth == 2) {
            const float f = strtod(str, NULL);

            if (key_is(key, klen, "white_balance_kelvin")) {
                clip->sidecar.kelvin = f;
                clip->sidecar_set   |= BRAW_SET_KELVIN;
            } else if (key_is(key, klen, "white_balance_tint")) {
                clip->sidecar.tint = f;
                clip->sidecar_set |= BRAW_SET_TINT;
            } else if (key_is(key, klen, "iso")) {
                clip->sidecar.iso = f;
                clip->sidecar_set |= BRAW_SET_ISO;
            } else if (key_is(key, klen, "exposure")) {
                clip->sidecar.exposure = f;
                clip->sidecar_set     |= BRAW_SET_EXPOSURE;
            } else if (key_is(key, klen, "analog_gain")) {
                clip->sidecar.analog_gain = f;
                clip->sidecar_set        |= BRAW_SET_ANALOG_GAIN;
            }
        } else {
            clip_set(clip, key, klen, str, strtod(str, NULL));
        }
    }
    if (several)
        av_log(logctx, AV_LOG_WARNING, "The sidecar file changes settings during the clip; "
               "only the first value of each is used\n");
}

static void parse_meta(BRAWClip *clip, const uint8_t *p, int size)
{
    const uint8_t *keys = NULL, *ilst = NULL;
    int keys_size = 0, ilst_size = 0, nb_keys;

    /* QuickTime's 'meta' has no version field, ISO's has one */
    if (size >= 12 && AV_RL32(p + 8) == MKTAG('h','d','l','r')) {
        p    += 4;
        size -= 4;
    }
    while (size >= 8) {
        uint32_t len = AV_RB32(p);
        if (len < 8 || len > size)
            break;
        if (AV_RL32(p + 4) == MKTAG('k','e','y','s')) {
            keys      = p + 8;
            keys_size = len - 8;
        } else if (AV_RL32(p + 4) == MKTAG('i','l','s','t')) {
            ilst      = p + 8;
            ilst_size = len - 8;
        }
        p    += len;
        size -= len;
    }
    if (!keys || !ilst || keys_size < 8)
        return;
    nb_keys = AV_RB32(keys + 4);

    while (ilst_size >= 8) {
        uint32_t len = AV_RB32(ilst), index = AV_RB32(ilst + 4);
        const uint8_t *k = keys + 8, *d = ilst + 8;
        int kleft = keys_size - 8, klen = 0;

        if (len < 8 || len > ilst_size)
            break;
        /* the item's key, by its one-based index */
        for (int i = 1; i <= FFMIN(index, nb_keys) && kleft >= 8; i++) {
            uint32_t kl = AV_RB32(k);
            if (kl < 8 || kl > kleft)
                break;
            if (i == index) {
                klen = kl - 8;
                break;
            }
            k     += kl;
            kleft -= kl;
        }
        if (klen && len >= 24 && AV_RL32(d + 4) == MKTAG('d','a','t','a')) {
            uint32_t dlen = AV_RB32(d);
            if (dlen >= 16 && dlen <= len - 8)
                clip_item(clip, k + 8, klen, d + 16, dlen - 16, AV_RB32(d + 8) & 0xffffff);
        }
        ilst      += len;
        ilst_size -= len;
    }
}

int ff_braw_parse_extradata(void *logctx, const uint8_t *data, int size, BRAWClip *clip)
{
    memset(clip, 0, sizeof(*clip));
    clip->gamma = clip->gamut = clip->gamut_compression = -1;
    clip->contrast = clip->saturation = clip->highlights = clip->shadows = 1;
    clip->white_level = 1;
    clip->midpoint    = 0.5f;
    clip->variant     = 1;

    while (size >= 8) {
        uint32_t len = AV_RB32(data);
        if (len < 8 || len > size)
            break;
        if (AV_RL32(data + 4) == MKTAG('c','t','r','n') && len >= 12)
            clip->variant = AV_RB32(data + 8);
        else if (AV_RL32(data + 4) == MKTAG('m','e','t','a'))
            parse_meta(clip, data + 8, len - 8);
        else if (AV_RL32(data + 4) == MKTAG('s','d','c','r'))
            parse_sidecar(logctx, clip, data + 8, len - 8);     /* after 'meta': it overrides */
        data += len;
        size -= len;
    }
    clip->valid = clip->camera != 0;
    if (!clip->valid)
        av_log(logctx, AV_LOG_WARNING, "No clip metadata: the camera model is unknown\n");
    return 0;
}

void ff_braw_parse_frame_meta(const uint8_t *p, int size, BRAWFrameMeta *meta)
{
    memset(meta, 0, sizeof(*meta));
    while (size >= 8) {
        uint32_t len = AV_RB32(p), tag = AV_RL32(p + 4);
        const uint8_t *v = p + 8;
        int n = len - 8;

        if (len < 8 || len > size)
            break;
        if (tag == MKTAG('w','k','e','l') && n >= 2)
            meta->kelvin = n >= 4 ? AV_RB32(v) : AV_RB16(v);
        else if (tag == MKTAG('w','t','i','n') && n >= 2)
            meta->tint = (int16_t)AV_RB16(v);
        else if (tag == MKTAG('i','s','o','e') && n >= 2)
            meta->iso = n >= 4 ? AV_RB32(v) : AV_RB16(v);
        else if (tag == MKTAG('e','x','p','o') && n >= 4)
            meta->exposure = av_int2float(AV_RB32(v));
        else if (tag == MKTAG('a','g','p','f') && n >= 4)
            meta->analog_gain = av_int2float(AV_RB32(v));
        p    += len;
        size -= len;
    }
}

/* ---- small matrix helpers ---------------------------------------------- */

static void mul33(double out[9], const double a[9], const double b[9])
{
    double t[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            t[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    memcpy(out, t, sizeof(t));
}

static int inv33(double out[9], const double m[9])
{
    double c[9] = {
        m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
        m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
        m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3],
    };
    double det = m[0] * c[0] + m[1] * c[3] + m[2] * c[6];

    if (fabs(det) < 1e-12)
        return -1;
    for (int i = 0; i < 9; i++)
        out[i] = c[i] / det;
    return 0;
}

static void xy_to_xyz(double xyz[3], double x, double y)
{
    if (x + y > 0.999999) {
        double s = 0.999999 / (x + y);
        x *= s;
        y *= s;
    }
    xyz[0] = x / y;
    xyz[1] = 1;
    xyz[2] = (1 - x - y) / y;
}

/* ---- white point ------------------------------------------------------- */

/* Robertson's isotemperature lines: reciprocal megakelvin, u, v, slope */
static const double robertson[31][4] = {
    {   0, 0.18006, 0.26352,  -0.24341 }, {  10, 0.18066, 0.26589,  -0.25479 },
    {  20, 0.18133, 0.26846,  -0.26876 }, {  30, 0.18208, 0.27119,  -0.28539 },
    {  40, 0.18293, 0.27407,  -0.30470 }, {  50, 0.18388, 0.27709,  -0.32675 },
    {  60, 0.18494, 0.28021,  -0.35156 }, {  70, 0.18611, 0.28342,  -0.37915 },
    {  80, 0.18740, 0.28668,  -0.40955 }, {  90, 0.18880, 0.28997,  -0.44278 },
    { 100, 0.19032, 0.29326,  -0.47888 }, { 125, 0.19462, 0.30141,  -0.58204 },
    { 150, 0.19962, 0.30921,  -0.70471 }, { 175, 0.20525, 0.31647,  -0.84901 },
    { 200, 0.21142, 0.32312,  -1.0182  }, { 225, 0.21807, 0.32909,  -1.2168  },
    { 250, 0.22511, 0.33439,  -1.4512  }, { 275, 0.23247, 0.33904,  -1.7298  },
    { 300, 0.24010, 0.34308,  -2.0637  }, { 325, 0.24792, 0.34655,  -2.4681  },
    { 350, 0.25591, 0.34951,  -2.9641  }, { 375, 0.26400, 0.35200,  -3.5814  },
    { 400, 0.27218, 0.35407,  -4.3633  }, { 425, 0.28039, 0.35577,  -5.3762  },
    { 450, 0.28863, 0.35714,  -6.7262  }, { 475, 0.29685, 0.35823,  -8.5955  },
    { 500, 0.30505, 0.35907, -11.324   }, { 525, 0.31320, 0.35968, -15.628   },
    { 550, 0.32129, 0.36011, -23.325   }, { 575, 0.32931, 0.36038, -40.770   },
    { 600, 0.33724, 0.36051, -116.45   },
};

/** Chromaticity of a white balance setting: kelvin along the Planckian
 *  locus, tint across it (the model the DNG specification uses). */
static void white_xy(double *x, double *y, double kelvin, double tint)
{
    double r = 1e6 / kelvin, offset = tint / -3000.0;

    for (int i = 1; i < 31; i++) {
        if (r < robertson[i][0] || i == 30) {
            const double *a = robertson[i - 1], *b = robertson[i];
            double f  = (b[0] - r) / (b[0] - a[0]);
            double u  = a[1] * f + b[1] * (1 - f);
            double v  = a[2] * f + b[2] * (1 - f);
            double l1 = sqrt(1 + a[3] * a[3]), l2 = sqrt(1 + b[3] * b[3]);
            double uu = f / l1 + (1 - f) / l2;
            double vv = a[3] / l1 * f + b[3] / l2 * (1 - f);
            double l3 = sqrt(uu * uu + vv * vv);

            u += uu / l3 * offset;
            v += vv / l3 * offset;
            *x = 1.5 * u / (u - 4 * v + 2);
            *y = v / (u - 4 * v + 2);
            return;
        }
    }
}

/** Weight of the cooler calibration illuminant at a colour temperature. */
static double illuminant_weight(const BRAWScience *sci, const uint16_t k[2], double kelvin)
{
    double ka = k[0], kd = k[1];

    kelvin = av_clipd(kelvin, ka, kd);
    if (kd == ka)
        return 1;
    if (!(sci->interp & 0xfd))
        return (1e6 / kelvin - 1e6 / ka) / (1e6 / kd - 1e6 / ka);
    return (kelvin - ka) / (kd - ka);
}

/* ---- parameters -------------------------------------------------------- */

#define D65_X 0.312716991
#define D65_Y 0.329031199

static const BRAWCamera *find_camera(uint32_t hash, int variant)
{
    const BRAWCamera *first = NULL;

    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < FF_ARRAY_ELEMS(braw_cameras); i++) {
            if (braw_cameras[i].hash != hash)
                continue;
            if (braw_cameras[i].variant == variant)
                return &braw_cameras[i];
            if (!first)
                first = &braw_cameras[i];
        }
        if (first)
            return first;
        /* a model that shares another one's calibration */
        for (int i = 0; i < FF_ARRAY_ELEMS(braw_camera_aliases); i++)
            if (braw_camera_aliases[i][0] == hash) {
                hash = braw_camera_aliases[i][1];
                break;
            }
    }
    return NULL;
}

static void chroma_layout(BRAWColor *col, int pattern)
{
    /* the photosite of a 2x2 cell (x | y << 1) each chroma plane is sampled at */
    static const uint8_t site[3][2] = { { 0, 0 }, { 1, 2 }, { 3, 0 } };

    memset(col->nb_luma,   0, sizeof(col->nb_luma));
    memset(col->nb_chroma, 0, sizeof(col->nb_chroma));
    for (int k = 0; k < 2; k++) {
        int s = site[pattern][k];

        col->phase[k] = s;
        if (!pattern)
            continue;
        for (int ph = 0; ph < 4; ph++) {
            int dx = (ph ^ s) & 1, dy = ((ph ^ s) >> 1) & 1;
            for (int n = 0; n < 4; n++) {
                /* the nearest samples of this plane: 4 diagonal ones, or the
                 * 2 beside or above and below (taken twice) */
                int ox = dx ? (n & 1 ? -1 : 1) : 0;
                int oy = dy ? (dx ? ((n == 1 || n == 2) ? 1 : -1) : (n & 1 ? -1 : 1)) : 0;

                col->nb_luma[k][ph][n][0]   = ox;
                col->nb_luma[k][ph][n][1]   = oy;
                col->nb_chroma[k][ph][n][0] = (((ph & 1) + ox) >> 1);
                col->nb_chroma[k][ph][n][1] = (((ph >> 1) + oy) >> 1);
            }
        }
    }
}

/* ---- output curves ------------------------------------------------------ */

/** Generation 5 Film. alt: the form Custom uses when its video black level is set. */
static float curve_film(float x, int alt)
{
    if (alt)
        return x < 0.005f ? x * 15.9923038f
                          : 0.0865899920f * logf(x + 0.000414479116f) + 0.531846881f;
    return x < 0.005f ? x * 8.28360558f + 0.0924657534f
                      : 0.0869287625f * logf(x + 0.00549407257f) + 0.530013323f;
}

static float curve_rec709(float x)
{
    return x < 0.018f ? x * 4.5f : 1.099f * powf(x, 0.45f) - 0.099f;
}

static float curve_video5(float x)
{
    float l;

    if (x < 0.127279222f)
        return curve_rec709(x);
    if (x < 1.44f)
        return logf(x) * 0.195592001f + 0.738836765f;
    if (x >= 11.52f)
        return logf(x - 9.54922009f) * 0.00267686672f + 0.988183916f;
    l = logf(x);
    return l * l * l * 0.00884996913f - l * l * 0.0805532709f + l * 0.250808179f + 0.728984177f;
}

/* The curves of other makers, as their makers publish them; x is scene
 * linear with mid grey at 0.18. */

static float curve_hlg(float x)
{
    x *= 1.0f / 12;
    if (x < 0)
        return -sqrtf(-3 * x);
    if (x < 1.0f / 12)
        return sqrtf(3 * x);
    return 0.17883277f * logf(12 * x - 0.28466892f) + 0.55991073f;
}

static float curve_pq(float x)
{
    /* a display-referred curve: scene light goes through the reference
     * camera curve and display gamma first (the BT.2100 OOTF), 1.0 = 100 nits */
    const float gain = powf((powf(100, 1 / 2.4f) + 0.099f) / 1.099f, 1 / 0.45f);
    const float knee = powf(0.099f / 1.099f / 0.55f, 1 / 0.45f) / gain;
    const float slope = powf(gain, 0.45f) * 1.099f * 0.45f * powf(knee, -0.55f);
    float s = 1, y;

    x *= 0.01f;
    x  = x <= knee ? x * slope : 1.099f * powf(x * gain, 0.45f) - 0.099f;
    if (x < 0) {
        x = -x;
        s = -1;
    }
    y = powf(powf(x, 2.4f) / 100, 0.159301758f);
    y = powf((y * 18.8515625f + 0.8359375f) / (y * 18.6875f + 1), 78.84375f);
    return s * FFMIN(y, 1.0f);
}

static float curve_acescct(float x)
{
    return x > 0.0078125f ? (log2f(x) + 9.72f) / 17.52f : x * 10.5402374f + 0.072905533f;
}

static float curve_vlog(float x)
{
    return x >= 0.01f ? log10f(x + 0.00873f) * 0.241514f + 0.598206f : x * 5.6f + 0.125f;
}

static float curve_slog3(float x)
{
    return x >= 0.01125f ? (log10f((x + 0.01f) / 0.19f) * 261.5f + 420) / 1023
                         : (x * (171.2102946929f - 95) / 0.01125f + 95) / 1023;
}

static float curve_nlog(float x)
{
    return x < 0.328f ? 650 * cbrtf(x + 0.0075f) / 1023 : (150 * logf(x) + 619) / 1023;
}

static float curve_clog2(float x)
{
    return x < 0 ? -0.24136077f * log10f(1 - 87.099375f * x) + 0.092864125f
                 :  0.24136077f * log10f(87.099375f * x + 1) + 0.092864125f;
}

static float curve_logc3(float x)
{
    return x > 0.010591f ? 0.24719f * log10f(5.555556f * x + 0.052272f) + 0.385537f
                         : 5.367655f * x + 0.092809f;
}

static float curve_logc4(float x)
{
    const float a = (262144 - 16) / 117.45f, b = (1023 - 95) / 1023.0f, c = 95 / 1023.0f;
    const float s = 7 * M_LN2 * exp2f(7 - 14 * c / b) / (a * b);
    const float t = (exp2f(14 * (-c / b) + 6) - 64) / a;

    return x >= t ? (log2f(a * x + 64) - 6) / 14 * b + c : (x - t) / s;
}

static float curve_davinci(float x)
{
    return x > 0.00262409f ? (log2f(x + 0.0075f) + 7) * 0.07329248f : x * 10.44426855f;
}

static float curve_llog(float x)
{
    return x <= 0.006f ? 8 * x + 0.09f : 0.27f * log10f(1.3f * x + 0.0115f) + 0.6f;
}

/* ---- tone curve (Extended Video, Custom) -------------------------------- */

/* The curve runs from a black point A to a white point B through a pivot M.
 * Around M it is a straight line whose slope is the contrast; the line ends
 * at S below and H above the pivot (how far out is what "shadows" and
 * "highlights" set), and from each end a cubic Bezier arc rounds the way to
 * A and to B. */

#define TONE_SIZE 1024
#define TONE_EPS  1e-6f

typedef struct ToneCurve {
    float slope;
    float arc[2][4][2];     ///< shadow and highlight arcs: 4 Bezier points (x, y)
    float corner[2][2];     ///< where each arc's two tangents meet
    float lut[TONE_SIZE];
} ToneCurve;

/** Where the perpendicular through the middle of p-q meets the contrast line. */
static void tone_corner(float out[2], const float p[2], const float q[2], int p_is_end,
                        const float m[2], float slope)
{
    const float *lo = p_is_end ? p : q, *hi = p_is_end ? q : p;     /* lo is left of hi */
    const float *end = p;
    float k = 1;

    if (hi[0] - lo[0] > TONE_EPS) {
        k = (hi[1] - lo[1]) / (hi[0] - lo[0]);
        if (!(k > TONE_EPS)) {
            out[0] = end[0];
            out[1] = end[1];
            return;
        }
    }
    out[0] = ((((hi[1] - lo[1]) * 0.5f + lo[1]) - m[1]) -
              ((hi[0] - lo[0]) * 0.5f + lo[0]) * (-1.0f / k) + m[0] * slope) / (slope - -1.0f / k);
    out[1] = (out[0] - m[0]) * slope + m[1];
}

static void tone_lerp(float out[2], const float a[2], const float b[2], float t)
{
    out[0] = (b[0] - a[0]) * t + a[0];
    out[1] = (b[1] - a[1]) * t + a[1];
}

/** y of a Bezier arc at a given x: Newton's method on its parameter. */
static float tone_arc(const float p[4][2], float x, float *t)
{
    const float a = ((p[1][0] * 3 - p[0][0]) - p[2][0] * 3) + p[3][0];
    const float b = (p[0][0] * 3 - p[1][0] * 6) + p[2][0] * 3;
    const float c = p[1][0] * 3 - p[0][0] * 3;
    float u = *t, v;

    for (int i = 0; i < 1000; i++) {
        float f  = a * u * u * u + b * u * u + c * u + (p[0][0] - x);
        float fd = a * 3 * u * u + b * 2 * u + c;
        float next;

        if (fabsf(fd) <= TONE_EPS || !(fabsf(f) >= TONE_EPS))
            break;
        next = u - f / fd;
        u    = av_clipf(next, u - 0.1f, u + 0.1f);
    }
    *t = u;
    v  = 1 - u;
    return p[1][1] * u * 3 * v * v + p[0][1] * v * v * v + p[2][1] * u * 3 * u * v + p[3][1] * u * u * u;
}

/**
 * @param q black level, white level, pivot position, midpoint, contrast,
 *          shadows, highlights, roundness of the shadow arc, of the highlight arc
 */
static void tone_init(ToneCurve *tc, const float q[9])
{
    const float step = 1.0f / (TONE_SIZE - 1);
    float black = av_clipf(q[0], -1, 1), floor = q[0] < 0 ? 0 : q[0];
    float white = q[1] > 2 ? 2 : FFMAX(q[1], floor);
    float A[2] = { 0, black }, B[2] = { 1, white };
    float M[2] = { av_clipf(q[2], 0, 1), (white - black) * av_clipf(q[3], 0, 1) + black };
    float contrast = av_clipf(q[4], 0.002f, 1.998f);
    float sh = av_clipf(q[5], 0.002f, 2), hl = av_clipf(q[6], 0, 1.998f);
    float r0 = av_clipf(q[7], 0, 1), r1 = av_clipf(q[8], 0, 1);
    float m = contrast > 1 ? 1 / (2 - contrast) : contrast;
    float S[2], H[2], w, x, y, d0, d1, t, prev, last, inv;
    int n0, n1;

    tc->slope = m;

    /* the ends of the straight part, on the contrast line */
    w = 1 - sh / 2;
    if (M[0] - A[0] <= TONE_EPS || m <= (M[1] - A[1]) / (M[0] - A[0])) {
        S[0] = w * (A[0] - M[0]) + M[0];
        S[1] = w * m * (A[0] - M[0]) + M[1];
    } else {
        S[0] = w * (1 / m) * (A[1] - M[1]) + M[0];
        S[1] = w * (A[1] - M[1]) + M[1];
    }
    w = hl / 2;
    if (B[0] - M[0] <= TONE_EPS || m <= (B[1] - M[1]) / (B[0] - M[0])) {
        H[0] = (B[0] - M[0]) * w + M[0];
        H[1] = w * m * (B[0] - M[0]) + M[1];
    } else {
        H[0] = w * (1 / m) * (B[1] - M[1]) + M[0];
        H[1] = (B[1] - M[1]) * w + M[1];
    }

    /* the black end moves in if the line would pass it too closely */
    x  = (A[1] - M[1]) / m + M[0];
    y  = (A[0] - M[0]) * m + M[1];
    d0 = sqrtf((S[1] - A[1]) * (S[1] - A[1]) + (S[0] - x) * (S[0] - x));
    d1 = sqrtf((S[1] - y) * (S[1] - y) + (S[0] - A[0]) * (S[0] - A[0]));
    A[0] = FFMAX(A[0], x - d0);
    A[1] = FFMAX(A[1], y - d1);
    tone_corner(tc->corner[0], A, S, 1, M, m);
    memcpy(tc->arc[0][0], A, sizeof(A));
    tone_lerp(tc->arc[0][1], A, tc->corner[0], r0);
    tone_lerp(tc->arc[0][2], S, tc->corner[0], r0);
    memcpy(tc->arc[0][3], S, sizeof(S));

    /* and so does the white end */
    x  = (B[1] - M[1]) / m + M[0];
    y  = (1 - M[0]) * m + M[1];
    d0 = sqrtf((B[1] - H[1]) * (B[1] - H[1]) + (x - H[0]) * (x - H[0]));
    d1 = sqrtf((y - H[1]) * (y - H[1]) + (1 - H[0]) * (1 - H[0]));
    B[0] = FFMIN(B[0], x + d0);
    B[1] = FFMIN(B[1], y + d1);
    tone_corner(tc->corner[1], B, H, 0, M, m);
    memcpy(tc->arc[1][0], H, sizeof(H));
    tone_lerp(tc->arc[1][1], H, tc->corner[1], r1);
    tone_lerp(tc->arc[1][2], B, tc->corner[1], r1);
    memcpy(tc->arc[1][3], B, sizeof(B));

    /* sample it */
    n0  = av_clip((int)(S[0] / step), 0, TONE_SIZE - 1);
    n1  = av_clip((int)(H[0] / step), n0, TONE_SIZE - 1);
    inv = 1 / (S[0] - A[0] > TONE_EPS ? S[0] - A[0] : step);
    tc->lut[0] = A[1];
    prev = -step * inv;
    t = last = 0;
    for (int i = 1; i <= n0; i++) {
        x = i * step;
        if (A[0] <= x) {
            t = t * 2 - prev;           /* start from where the last two samples point */
            tc->lut[i] = tone_arc(tc->arc[0], x, &t);
            prev = last;
            last = t;
        } else {
            prev = -((x + step) - A[0]) * inv;
            tc->lut[i] = A[1];
        }
    }
    for (int i = n0 + 1; i <= n1; i++)
        tc->lut[i] = (i * step - S[0]) * m + S[1];
    prev = B[0] - H[0] > TONE_EPS ? -((n1 + 1) * step - H[0]) / (B[0] - H[0]) : 0;
    t = last = 0;
    for (int i = n1 + 1; i < TONE_SIZE; i++) {
        x = i * step;
        if (x <= B[0]) {
            t = t * 2 - prev;
            tc->lut[i] = tone_arc(tc->arc[1], x, &t);
            prev = last;
            last = t;
        } else {
            tc->lut[i] = B[1];
        }
    }
}

static float tone_apply(const ToneCurve *tc, float x)
{
    const float *lut = tc->lut;

    if (x >= 1) {       /* past either end: straight on, at the arc's end slope */
        float d = 1 - tc->corner[1][0];
        return (x - 1) * (d > TONE_EPS ? (lut[TONE_SIZE - 1] - tc->corner[1][1]) / d : 0) + lut[TONE_SIZE - 1];
    } else if (x < 0) {
        float d = tc->corner[0][0];
        return x * (d > TONE_EPS ? (tc->corner[0][1] - lut[0]) / d : 0) + lut[0];
    } else {
        float f = x * (TONE_SIZE - 1);
        int i = (int)f, j = FFMIN(i + 1, TONE_SIZE - 1);
        return (lut[j] - lut[i]) * (f - floorf(f)) + lut[i];
    }
}

static int build_table(void *logctx, BRAWColor *col, const BRAWScience *sci, const BRAWClip *clip,
                       int gamma, float scale, float exposure)
{
    const float e = exp2f(exposure);
    ToneCurve *tc = NULL;
    int alt = 0;

    if (sci->gen < 5 && gamma <= BRAW_GAMMA_CUSTOM) {
        avpriv_report_missing_feature(logctx, "Generation 4 colour science with the gamma \"%s\"", gamma_names[gamma]);
        return AVERROR_PATCHWELCOME;
    }
    if (gamma == BRAW_GAMMA_EXTENDED_VIDEO || gamma == BRAW_GAMMA_CUSTOM) {
        const float *p = sci->tone;
        const float preset[9] = { p[0], p[1], 0.383561641f, 0.409007728f, p[2], p[3], p[4], p[5], p[6] };
        const float custom[9] = { clip->black_level, clip->white_level, 0.383561641f, clip->midpoint,
                                  clip->contrast, clip->shadows, clip->highlights, p[5], p[6] };

        tc = av_malloc(sizeof(*tc));
        if (!tc)
            return AVERROR(ENOMEM);
        tone_init(tc, gamma == BRAW_GAMMA_CUSTOM ? custom : preset);
        alt = gamma == BRAW_GAMMA_CUSTOM && clip->video_black_level;
    }

    for (int i = 0; i < BRAW_TABLE_SIZE; i++) {
        float x = ((float)i - (float)sci->black) * e * scale;

        switch (gamma) {
        case BRAW_GAMMA_FILM:           x = curve_film(x, 0);                       break;
        case BRAW_GAMMA_VIDEO:          x = curve_video5(x);                        break;
        case BRAW_GAMMA_EXTENDED_VIDEO:
        case BRAW_GAMMA_CUSTOM:         x = tone_apply(tc, curve_film(x, alt));     break;
        case BRAW_GAMMA_LINEAR:                                                     break;
        case BRAW_GAMMA_HLG:            x = curve_hlg(x);                           break;
        case BRAW_GAMMA_PQ:             x = curve_pq(x);                            break;
        case BRAW_GAMMA_REC709:         x = curve_rec709(x);                        break;
        case BRAW_GAMMA_ACESCCT:        x = curve_acescct(x);                       break;
        case BRAW_GAMMA_VLOG:           x = curve_vlog(x);                          break;
        case BRAW_GAMMA_SLOG3:          x = curve_slog3(x);                         break;
        case BRAW_GAMMA_NLOG:           x = curve_nlog(x);                          break;
        case BRAW_GAMMA_CLOG2:          x = curve_clog2(x);                         break;
        case BRAW_GAMMA_LOGC3:          x = curve_logc3(x);                         break;
        case BRAW_GAMMA_DAVINCI:        x = curve_davinci(x);                       break;
        case BRAW_GAMMA_LLOG:           x = curve_llog(x);                          break;
        case BRAW_GAMMA_LOGC4:          x = curve_logc4(x);                         break;
        }
        col->table[i] = x;
    }
    av_free(tc);
    return 0;
}

int ff_braw_color_setup(void *logctx, BRAWColor *col, const BRAWClip *clip,
                        const BRAWFrameMeta *meta, int gamma, int gamut,
                        int gamut_compression)
{
    const BRAWCamera *cam;
    const BRAWScience *sci;
    const BRAWLin *lin;
    const BRAWISO *row = NULL;
    double xyz[3], cm[9], fm[9], rgb2xyz[9], xyz2rgb[9], m[9], wx, wy, w, n[3], g[3], gmin;
    float again, dgain, sat;
    int step = 0, kelvin, iso, gen, ret, pattern;
    const float *xy;

    if (gamma < 0)
        gamma = clip->gamma;
    if (gamut < 0)
        gamut = clip->gamut;
    if (gamut_compression < 0)
        gamut_compression = clip->gamut_compression;
    gen = clip->gen ? clip->gen : 5;

    if (col->ready && !memcmp(&col->meta, meta, sizeof(*meta)) && col->gamma == gamma &&
        col->gamut == gamut && col->gen == gen && col->gamut_compression == gamut_compression)
        return 0;
    col->ready = 0;

    if (!clip->valid || !(cam = find_camera(clip->camera, clip->variant))) {
        av_log(logctx, AV_LOG_ERROR, "No calibration for this camera model (%08"PRIx32")\n", clip->camera);
        return AVERROR_PATCHWELCOME;
    }
    if (gamma < 0 || gamut < 0) {
        av_log(logctx, AV_LOG_ERROR, "The clip's gamma or gamut is unknown; set the gamma and gamut options\n");
        return AVERROR_PATCHWELCOME;
    }
    sci = &braw_sciences[cam->science[gen >= 5]];
    pattern = cam->pattern;
    if (pattern > 3 || sci->gain_kind > 1 || sci->fwd_kind != 1) {
        avpriv_report_missing_feature(logctx, "This sensor layout or calibration kind (%d, %d, %d)",
                                      cam->pattern, sci->gain_kind, sci->fwd_kind);
        return AVERROR_PATCHWELCOME;
    }
    if (gen >= 5 && gamma == BRAW_GAMMA_VIDEO && !strcmp(braw_gamuts[gamut].name, "Blackmagic Design"))
        gamut = ff_braw_find_gamut("Rec.709");

    /* tell players what they are getting where there is a standard name for
     * it; Blackmagic's two video gammas are made for a Rec.709 display */
    {
        static const struct { const char *name; int pri; } pri[] = {
            { "Rec.709",        AVCOL_PRI_BT709    }, { "Rec.2020",   AVCOL_PRI_BT2020   },
            { "DCI-P3 D65",     AVCOL_PRI_SMPTE432 }, { "V-Gamut",    AVCOL_PRI_V_GAMUT  },
            { "DCI-P3 Theater", AVCOL_PRI_SMPTE431 },
        };

        col->primaries = AVCOL_PRI_UNSPECIFIED;
        for (int i = 0; i < FF_ARRAY_ELEMS(pri); i++)
            if (!strcmp(braw_gamuts[gamut].name, pri[i].name))
                col->primaries = pri[i].pri;
        col->trc = gamma == BRAW_GAMMA_PQ     ? AVCOL_TRC_SMPTE2084    :
                   gamma == BRAW_GAMMA_HLG    ? AVCOL_TRC_ARIB_STD_B67 :
                   gamma == BRAW_GAMMA_LINEAR ? AVCOL_TRC_LINEAR       :
                   gamma == BRAW_GAMMA_VLOG   ? AVCOL_TRC_V_LOG        :
                   gamma == BRAW_GAMMA_REC709 ||
                   ((gamma == BRAW_GAMMA_VIDEO || gamma == BRAW_GAMMA_EXTENDED_VIDEO) &&
                    col->primaries == AVCOL_PRI_BT709) ? AVCOL_TRC_BT709 : AVCOL_TRC_UNSPECIFIED;
    }

    /* ISO and analog gain: which linearisation set, which digital gain */
    iso = meta->iso ? meta->iso : cam->base_iso;
    again = meta->analog_gain > 0 ? meta->analog_gain : clip->analog_gain;
    for (int i = 0; i < cam->nb_iso; i++) {
        const BRAWISO *r = &braw_iso[cam->iso + i];
        if (!row || FFABS((int)r->iso - iso) < FFABS((int)row->iso - iso) ||
            (r->iso == row->iso && again > 0 &&
             fabsf(r->analog_gain - again) < fabsf(row->analog_gain - again)))
            row = r;
    }
    if (!row)
        return AVERROR_BUG;
    if (row->iso != iso)
        av_log(logctx, AV_LOG_WARNING, "ISO %d is not in the camera's table, using %"PRIu32"\n", iso, row->iso);
    /* The table's gains are true thirds of a stop; the reference takes the
     * ISO's number as it is written (ISO 125 is 1.25 times ISO 100), counted
     * from the camera's lowest ISO. */
    {
        const BRAWISO *low = &braw_iso[cam->iso];

        dgain = low->iso && row->analog_gain > 0 ?
                low->analog_gain * low->digital_gain * ((float)iso / low->iso) / row->analog_gain :
                row->digital_gain;
    }
    if (again <= 0)
        again = row->analog_gain;
    for (int i = 1; i < cam->nb_gains; i++)
        if (fabsf(braw_f32[cam->gains + i] - again) < fabsf(braw_f32[cam->gains + step] - again))
            step = i;
    step = FFMIN(step, sci->nb_lin - 1);
    lin  = &braw_lin[sci->lin + step];

    col->lin_slope  = lin->slope;
    col->lin_offset = lin->offset;
    col->lin_a      = lin->a;
    col->lin_b      = lin->b;
    col->lin_c      = lin->c;
    col->lin_thr    = lin->thr;
    col->luma_floor = lin->thr;
    col->noise      = braw_u16[sci->noise + step];
    col->max        = lin->max;
    col->black      = FFMIN(sci->black * 2, 65535);
    col->scale      = 0.5f;
    col->directed   = meta->version && meta->version <= 2;

    /* white balance */
    kelvin = meta->kelvin ? meta->kelvin : 5600;
    white_xy(&wx, &wy, kelvin, meta->tint);
    xy_to_xyz(xyz, wx, wy);
    if (sci->gain_kind == 1) {
        w = illuminant_weight(sci, sci->k_gain, kelvin);
        for (int i = 0; i < 9; i++)
            cm[i] = w * sci->cm[1][i] + (1 - w) * sci->cm[0][i];
        for (int i = 0; i < 3; i++)
            n[i] = cm[3 * i] * xyz[0] + cm[3 * i + 1] * xyz[1] + cm[3 * i + 2] * xyz[2];
        for (int i = 0; i < 3; i++)
            g[i] = n[1] / n[i];
        gmin = FFMIN3(g[0], g[1], g[2]);
        for (int i = 0; i < 3; i++)
            g[i] = g[i] / gmin * sci->gain;
    } else {
        g[0] = g[1] = g[2] = 1;
    }
    for (int i = 0; i < 3; i++) {
        col->gain[i]   = g[i];
        col->offset[i] = col->black * (1 - col->gain[i]);
    }

    /* camera to the output gamut */
    w = illuminant_weight(sci, sci->k_fwd, kelvin);
    for (int i = 0; i < 9; i++)
        fm[i] = w * sci->fm[1][i] + (1 - w) * sci->fm[0][i];
    xy = braw_gamuts[gamut].xy;
    if (xy[6] != (float)D65_X && xy[7] != (float)D65_Y) {
        /* another white: adapt from D65 (CAT02) */
        static const double cat02[9] = {  0.7328, 0.4296, -0.1624,
                                         -0.7036, 1.6975,  0.0061,
                                          0.0030, 0.0136,  0.9834 };
        double src[3], dst[3], inv[9], a[9] = { 0 };

        xy_to_xyz(src, xy[6], xy[7]);
        xy_to_xyz(dst, D65_X, D65_Y);
        for (int i = 0; i < 3; i++)
            a[4 * i] = (cat02[3 * i] * src[0] + cat02[3 * i + 1] * src[1] + cat02[3 * i + 2] * src[2]) /
                       (cat02[3 * i] * dst[0] + cat02[3 * i + 1] * dst[1] + cat02[3 * i + 2] * dst[2]);
        inv33(inv, cat02);
        mul33(a, a, cat02);
        mul33(a, inv, a);
        mul33(fm, a, fm);
    }
    if (!strncmp(braw_gamuts[gamut].name, "CIE 1931 XYZ", 12)) {
        memcpy(m, fm, sizeof(m));
    } else {
        double p[9], pinv[9], s[3], wht[3];

        for (int i = 0; i < 3; i++) {
            double px = xy[2 * i], py = xy[2 * i + 1];   /* may lie outside the locus */
            p[i]     = px / py;
            p[3 + i] = 1;
            p[6 + i] = (1 - px - py) / py;
        }
        wht[0] = xy[6] / xy[7];
        wht[1] = 1;
        wht[2] = (1 - xy[6] - xy[7]) / xy[7];
        if (inv33(pinv, p) < 0)
            return AVERROR_BUG;
        for (int i = 0; i < 3; i++)
            s[i] = pinv[3 * i] * wht[0] + pinv[3 * i + 1] * wht[1] + pinv[3 * i + 2] * wht[2];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                rgb2xyz[3 * i + j] = p[3 * i + j] * s[j];
        if (inv33(xyz2rgb, rgb2xyz) < 0)
            return AVERROR_BUG;
        mul33(m, xyz2rgb, fm);
    }

    /* gamut compression blends towards a desaturated copy of the matrix */
    col->compress = sci->desat_k && (gamut_compression > 0 || (gamut_compression < 0 && gen >= 5));
    for (int k = 0; k < 2; k++) {
        double t[9], mm[9], s = k ? sci->desat_s : 1;

        for (int i = 0; i < 9; i++)
            t[i] = (i % 4 == 0 ? s : 0) + (1 - s) / 3;
        mul33(mm, t, m);
        for (int i = 0; i < 3; i++) {
            col->m[k][2 * i]     = mm[3 * i];
            col->m[k][2 * i + 1] = mm[3 * i + 1];
        }
    }
    if (col->compress) {
        float t = sci->desat_t, s = sci->desat_s, slope = (s - t) / (1 - t);

        col->gc[0] = 1.0f / (3 * sci->desat_k);
        col->gc[1] = 0;
        col->gc[2] = slope;
        col->gc[3] = t * (1 - slope);
        col->gc[4] = 1 / (1 - s);
        col->gc[5] = t;
    }

    /* Blackmagic's video curves come with a saturation of their own */
    sat = gamma == BRAW_GAMMA_CUSTOM ? clip->saturation :
          gamma == BRAW_GAMMA_VIDEO || gamma == BRAW_GAMMA_EXTENDED_VIDEO ? sci->sat[gamma] : 1;
    col->saturate = sat != 1;
    col->sat      = (1 - sat) / 3;

    col->rgbw = pattern == 3;
    if (col->rgbw) {
        /* what a grey has in the chroma planes for each unit of luma */
        const float ir = 1.0f / col->gain[0], ig = 1.0f / col->gain[1], ib = 1.0f / col->gain[2];
        const float l = (ir + ig + ib) / 3.0f;

        col->grey[0] = (ib - ig) * 0.5f / l;
        col->grey[1] = (ir - ig) * 0.5f / l;
        /* every luma and chroma value made linear, once */
        for (int i = 0; i < 4096; i++) {
            const float y = i >= col->lin_thr ? ((float)i * i) * col->lin_a + (i * col->lin_b + col->lin_c)
                                              : i * col->lin_slope + col->lin_offset;
            const int   c = i - 2048;
            const float v = fabsf(c * 4.0f) + col->lin_thr;

            col->rgbw_luma[i]   = y;
            col->rgbw_under[i]  = FFMAX(col->noise, y - col->black);
            col->rgbw_chroma[i] = ((v * v) * col->lin_a + (v * col->lin_b + col->lin_c) - col->black) *
                                  (c < 0 ? -0.5f : 0.5f);
        }
        pattern = 0;
    }
    chroma_layout(col, pattern);

    ret = build_table(logctx, col, sci, clip, gamma, sci->step * dgain, meta->exposure);
    if (ret < 0)
        return ret;

    av_log(logctx, AV_LOG_DEBUG, "colour: kelvin %d tint %d iso %d gain %g %g %g offset %g %g %g black %g max %g "
           "lin %g %g %g %g %g thr %g noise %g m %g %g %g %g %g %g m2 %g %g %g %g %g %g gc %d %g %g %g %g %g "
           "sat %g table %g %g %g %g\n", kelvin, meta->tint, iso, col->gain[0], col->gain[1], col->gain[2],
           col->offset[0], col->offset[1], col->offset[2], col->black, col->max, col->lin_slope, col->lin_offset,
           col->lin_a, col->lin_b, col->lin_c, col->lin_thr, col->noise, col->m[0][0], col->m[0][1], col->m[0][2],
           col->m[0][3], col->m[0][4], col->m[0][5], col->m[1][0], col->m[1][1], col->m[1][2], col->m[1][3],
           col->m[1][4], col->m[1][5], col->compress, col->gc[0], col->gc[2], col->gc[3], col->gc[4], col->gc[5],
           col->sat, col->table[0], col->table[256], col->table[4096], col->table[32767]);

    col->meta  = *meta;
    col->gamma = gamma;
    col->gamut = gamut;
    col->gen   = gen;
    col->gamut_compression = gamut_compression;
    col->ready = 1;
    return 0;
}

/* ---- pixels ------------------------------------------------------------ */

/** Versions 1 and 2: between two opposite neighbours, lean towards the one
 *  whose luma this pixel's is nearer to; less so where the picture is flat. */
static av_always_inline float directed(const BRAWColor *col, float yv, float y0, float y1,
                                       float c0, float c1)
{
    float d = y0 - y1;
    float t = d ? av_clipf((yv - y1) / d, 0.0f, 1.0f) : 0.0f;

    t = 0.5f + (t - 0.5f) * av_clipf(fabsf(d) / col->noise, 0.0f, 1.0f);
    return c1 + (c0 - c1) * t;
}

/** One chroma value at a luma position: the plane's own sample where it
 *  has one, else its nearest samples weighted by luma. Any position. */
static av_always_inline float chroma_at(const BRAWColor *col, const BRAWPlanes *pl, int k,
                                        int x, int y, int ph, float luma)
{
    const int16_t *c = pl->c[k];
    float ny[4], nc[4];

    if (ph == col->phase[k])
        return c[(y >> 1) * pl->c_stride + (x >> 1)];
    for (int n = 0; n < 4; n++) {
        int lx = av_clip(x + col->nb_luma[k][ph][n][0], 0, pl->w - 1);
        int ly = av_clip(y + col->nb_luma[k][ph][n][1], 0, pl->h - 1);
        int cx = av_clip((x >> 1) + col->nb_chroma[k][ph][n][0], 0, (pl->w >> 1) - 1);
        int cy = av_clip((y >> 1) + col->nb_chroma[k][ph][n][1], 0, (pl->h >> 1) - 1);

        ny[n] = pl->y[ly * pl->y_stride + lx];
        nc[n] = c[cy * pl->c_stride + cx];
    }
    if (col->directed)
        return (directed(col, pl->y[y * pl->y_stride + x], ny[0], ny[1], nc[0], nc[1]) +
                directed(col, pl->y[y * pl->y_stride + x], ny[2], ny[3], nc[2], nc[3])) * 0.5f;
    for (int n = 0; n < 4; n++)
        ny[n] = FFMAX(ny[n] - col->luma_floor, col->noise);
    return luma * (nc[0] + nc[1] + nc[2] + nc[3]) / (ny[0] + ny[1] + ny[2] + ny[3]);
}

/**
 * One plane's chroma for n pixels of a row, away from the picture's edges.
 * @param l   the row's luma at the first pixel
 * @param lw  the same as weights (floored)
 */
static av_always_inline void chroma_row(const BRAWColor *col, const BRAWPlanes *pl, int k,
                                        int x0, int y, int n, const uint16_t *l,
                                        const float *lw, float *out)
{
    const ptrdiff_t ls = pl->y_stride, cs = pl->c_stride;
    const int sx = col->phase[k] & 1, sy = col->phase[k] >> 1;
    const int16_t *c  = pl->c[k] + (y >> 1) * cs;
    const int16_t *cu = c + ((y & 1) - 1) * cs;       /* the chroma row of the luma row above */
    const int16_t *cd = c + (y & 1) * cs;             /* and below */
    const float fl = col->luma_floor, nz = col->noise;
    const int vert = (y & 1) != sy;

#define W(v) FFMAX((float)(v) - fl, nz)
    /* pixels in the plane's own columns */
    for (int i = (x0 ^ sx) & 1; i < n; i += 2) {
        const int cx = (x0 + i) >> 1;

        if (!vert)
            out[i] = c[cx];
        else if (col->directed)
            out[i] = directed(col, l[i], l[i + ls], l[i - ls], cd[cx], cu[cx]);
        else
            out[i] = lw[i] * (float)(cd[cx] + cu[cx]) / (W(l[i + ls]) + W(l[i - ls]));
    }
    /* and in the columns between */
    for (int i = !((x0 ^ sx) & 1); i < n; i += 2) {
        const int x = x0 + i;
        const int cl = (x >> 1) + (x & 1) - 1, cr = (x >> 1) + (x & 1);

        if (!vert) {
            if (col->directed)
                out[i] = directed(col, l[i], l[i + 1], l[i - 1], c[cr], c[cl]);
            else
                out[i] = lw[i] * (float)(c[cr] + c[cl]) / (lw[i + 1] + lw[i - 1]);
        } else if (col->directed) {
            out[i] = (directed(col, l[i], l[i - ls + 1], l[i + ls - 1], cu[cr], cd[cl]) +
                      directed(col, l[i], l[i + ls + 1], l[i - ls - 1], cd[cr], cu[cl])) * 0.5f;
        } else {
            out[i] = lw[i] * (float)(cu[cr] + cd[cl] + cd[cr] + cu[cl]) /
                     (W(l[i - ls + 1]) + W(l[i + ls - 1]) + W(l[i + ls + 1]) + W(l[i - ls - 1]));
        }
    }
#undef W
}

#define CHUNK 256

/* A plane's chroma samples repeated under both luma columns of each: e[i]
 * is the sample of the chroma column that pixel x0 + i belongs to, for
 * i = -1 .. n. buf holds n + 4 values. */
static av_always_inline const float *expand_chroma(float *buf, const int16_t *c, int x0, int n)
{
    const int base = (x0 - 1) & ~1, pairs = (x0 + n - base) / 2 + 1;

    c += base >> 1;
    for (int j = 0; j < pairs; j++)
        buf[2 * j] = buf[2 * j + 1] = c[j];
    return buf + (x0 - base);
}

/* The same for luma, as weights. */
static av_always_inline void luma_weights(float *w, const uint16_t *l, int n, float fl, float nz)
{
    for (int i = -1; i <= n; i++)
        w[i] = FFMAX((float)l[i] - fl, nz);
}

#if BRAW_AVX2
/* The output curve for as many of n values as fill whole vectors; returns
 * how many. The two table entries a value lies between are read as one. */
TARGET_AVX2
static int curve_avx2(const float *table, const int *idx, const float *frac, float *dst, int n)
{
    int i;

    for (i = 0; i + 8 <= n; i += 8) {
#define PAIR(j) _mm_castpd_ps(_mm_load_sd((const double *)(table + idx[i + (j)])))
        const __m128 p01 = _mm_movelh_ps(PAIR(0), PAIR(1)), p23 = _mm_movelh_ps(PAIR(2), PAIR(3));
        const __m128 p45 = _mm_movelh_ps(PAIR(4), PAIR(5)), p67 = _mm_movelh_ps(PAIR(6), PAIR(7));
#undef PAIR
        const __m256 lo = _mm256_insertf128_ps(_mm256_castps128_ps256(p01), p45, 1);
        const __m256 hi = _mm256_insertf128_ps(_mm256_castps128_ps256(p23), p67, 1);
        const __m256 a  = _mm256_shuffle_ps(lo, hi, 0x88), b = _mm256_shuffle_ps(lo, hi, 0xdd);

        _mm256_storeu_ps(dst + i, _mm256_add_ps(a, _mm256_mul_ps(_mm256_sub_ps(b, a),
                                                                 _mm256_loadu_ps(frac + i))));
    }
    return i;
}

/* A picture row's values into the frame, past the cache: the frame is larger
 * than any cache, and an ordinary store would first read the memory it is
 * about to overwrite. dst must be aligned to 32 bytes. Returns how many are done. */
TARGET_AVX2
static int store_avx2(uint8_t *dst, const float *src, int n, int flt)
{
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f), top = _mm256_set1_ps(65535.0f);
    int i;

    if (flt) {
        for (i = 0; i + 8 <= n; i += 8)
            _mm256_stream_ps((float *)dst + i, _mm256_loadu_ps(src + i));
        return i;
    }
#define LEVEL(o) _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(src + (o)), zero), one), top))
    for (i = 0; i + 16 <= n; i += 16) {
        const __m256i v = _mm256_packus_epi32(LEVEL(i), LEVEL(i + 8));
        _mm256_stream_si256((__m256i *)(dst + 2 * i), _mm256_permute4x64_epi64(v, 0xd8));
    }
#undef LEVEL
    return i;
}
#endif

/**
 * Rows of the picture. Each row goes through in chunks, and each step of
 * the work is a plain loop over a chunk, so that the compiler can vectorise
 * it; the results are the same whether it does or not.
 */
/* Linear camera RGB to the picture: gamut, curve, saturation, and into the frame. */
static av_always_inline void develop_chunk(const BRAWColor *col, float *r, float *g, float *b, int n,
                                           AVFrame *frame, int ox, int oy, int flt, int avx2)
{
    static const uint8_t plane[3] = { 2, 0, 1 };    /* R, G, B in a GBR frame */
    /* Copies, not pointers into col: the compiler cannot tell that r, g and b
     * are not in there, and a value that has to be read again under a
     * condition keeps the loop below from being vectorised. */
    const float m[6]  = { col->m[0][0], col->m[0][1], col->m[0][2], col->m[0][3], col->m[0][4], col->m[0][5] };
    const float md[6] = { col->m[1][0], col->m[1][1], col->m[1][2], col->m[1][3], col->m[1][4], col->m[1][5] };
    const float gc0 = col->gc[0], gc1 = col->gc[1], gc2 = col->gc[2];
    const float gc3 = col->gc[3], gc4 = col->gc[4], gc5 = col->gc[5];
    const int compress = col->compress;
    const float scale = col->scale, sat = col->sat, black = col->black;
    const float *const table = col->table;
    float frac[3][CHUNK];
    int idx[3][CHUNK];

    /* to the output gamut, and where in the curve's table each value is */
    for (int i = 0; i < n; i++) {
        const float p = r[i] - b[i], q = g[i] - b[i];
        float a0 = m[0] * p + m[1] * q + b[i];
        float a1 = m[2] * p + m[3] * q + b[i];
        float a2 = m[4] * p + m[5] * q + b[i];

        if (compress) {
            /* pull strongly saturated colours towards the desaturated matrix */
            const float b0 = md[0] * p + md[1] * q + b[i];
            const float b1 = md[2] * p + md[3] * q + b[i];
            const float b2 = md[4] * p + md[5] * q + b[i];
            const float d0 = a0 - black, d1 = a1 - black, d2 = a2 - black;
            const float sum = FFMAX(d0 + d1 + d2, 0.0001f);
            const float f   = av_clipf(sum * gc0 + gc1, 0.0f, 1.0f);
            const float lo  = FFMIN3(d0, d1, d2), hi = FFMAX3(d0, d1, d2);
            const float s   = ((hi + sum - 4.0f * lo) / sum) * 0.5f;
            const float t   = s > gc5 ? s * gc2 + gc3 : s;
            float k = s > 0.0f ? t / s : 1.0f;

            k   = 1.0f + (k - 1.0f) * f;
            k   = (1.0f - k) * gc4;
            a0 += (b0 - a0) * k;
            a1 += (b1 - a1) * k;
            a2 += (b2 - a2) * k;
        }
        a0 = av_clipf(a0 * scale, 0.0f, 32766.0f);
        a1 = av_clipf(a1 * scale, 0.0f, 32766.0f);
        a2 = av_clipf(a2 * scale, 0.0f, 32766.0f);
        idx[0][i]  = (int)a0;
        idx[1][i]  = (int)a1;
        idx[2][i]  = (int)a2;
        frac[0][i] = a0 - idx[0][i];
        frac[1][i] = a1 - idx[1][i];
        frac[2][i] = a2 - idx[2][i];
    }

    /* through the output curve */
    for (int p = 0; p < 3; p++) {
        float *const d = p == 0 ? r : p == 1 ? g : b;
        int i = 0;

#if BRAW_AVX2
        if (avx2)
            i = curve_avx2(table, idx[p], frac[p], d, n);
#endif
        for (; i < n; i++) {
            const float *const e = table + idx[p][i];
            d[i] = e[0] + (e[1] - e[0]) * frac[p][i];
        }
    }
    if (col->saturate) {
        for (int i = 0; i < n; i++) {
            const float p = r[i] - b[i], q = g[i] - r[i], s = b[i] - g[i];

            r[i] += (q - p) * sat;
            g[i] += (s - q) * sat;
            b[i] += (p - s) * sat;
        }
    }

    for (int p = 0; p < 3; p++) {
        const float *src = p == 0 ? r : p == 1 ? g : b;
        uint8_t *dst = frame->data[plane[p]] + oy * frame->linesize[plane[p]] +
                       ox * (flt ? sizeof(float) : sizeof(uint16_t));
        int i = 0;

#if BRAW_AVX2
        if (avx2 && !((uintptr_t)dst & 31))
            i = store_avx2(dst, src, n, flt);
#endif
        if (flt) {
            memcpy(dst + i * sizeof(float), src + i, (n - i) * sizeof(float));
        } else {
            uint16_t *d = (uint16_t *)dst;
            for (; i < n; i++)
                d[i] = (int)(av_clipf(src[i], 0.0f, 1.0f) * 65535.0f);
        }
    }
}

static av_always_inline void color_rows(const BRAWColor *col, const BRAWPlanes *pl, AVFrame *frame,
                                        int crop_x, int crop_y, int y0, int y1, int flt, int avx2)
{
    const ptrdiff_t ls = pl->y_stride, cs = pl->c_stride;
    const float fl = col->luma_floor, nz = col->noise, top = col->max;
    const float thr = col->lin_thr, ls1 = col->lin_slope, lo1 = col->lin_offset;
    const float la = col->lin_a, lb = col->lin_b, lc = col->lin_c;
    const float g0 = col->gain[0], g1 = col->gain[1], g2 = col->gain[2];
    const float o0 = col->offset[0], o1 = col->offset[1], o2 = col->offset[2];
    const int w = frame->width;
    /* the fast path reads one sample around each pixel */
    const int inside_x = crop_x >= 2 && crop_x + w <= pl->w - 2 && !(pl->w & 1);

    /* both chroma planes sampled at the first photosite of a cell (see chroma_layout()) */
    const int same_site = !col->phase[0] && !col->phase[1] && crop_x >= 0 && crop_x + w <= pl->w;

    for (int oy = y0; oy < y1; oy++) {
        const int y = crop_y + oy;
        const int one_site = same_site && y >= 0 && y < pl->h;
        const int inside = inside_x && y >= 2 && y < pl->h - 2 && col->phase[0] != col->phase[1];

        for (int ox = 0; ox < w; ox += CHUNK) {
            const int n = FFMIN(CHUNK, w - ox), x0 = crop_x + ox;
            const uint16_t *l = pl->y + y * ls + x0;
            float c[2][CHUNK], r[CHUNK], g[CHUNK], b[CHUNK];

            /* chroma at every pixel */
            if (inside && !col->directed) {
                float lwb[3][CHUNK + 2], eb[3][CHUNK + 4];
                const float *lw = lwb[0] + 1, *lu = lwb[1] + 1, *ld = lwb[2] + 1;

                luma_weights(lwb[0] + 1, l,      n, fl, nz);
                luma_weights(lwb[1] + 1, l - ls, n, fl, nz);
                luma_weights(lwb[2] + 1, l + ls, n, fl, nz);
                for (int k = 0; k < 2; k++) {
                    const int16_t *row = pl->c[k] + (y >> 1) * cs;
                    const int par = (x0 ^ col->phase[k]) & 1;   /* of the columns between the plane's own */
                    float *out = c[k];

                    if ((y & 1) == col->phase[k] >> 1) {
                        const float *e = expand_chroma(eb[0], row, x0, n);

                        for (int i = 0; i < n; i++) {
                            const float mid = lw[i] * (e[i + 1] + e[i - 1]) / (lw[i + 1] + lw[i - 1]);
                            out[i] = (i ^ par) & 1 ? mid : e[i];
                        }
                    } else {
                        const float *eu = expand_chroma(eb[1], row + ((y & 1) - 1) * cs, x0, n);
                        const float *ed = expand_chroma(eb[2], row + (y & 1) * cs,       x0, n);

                        for (int i = 0; i < n; i++) {
                            const float own = lw[i] * (ed[i] + eu[i]) / (ld[i] + lu[i]);
                            const float mid = lw[i] * (eu[i + 1] + ed[i - 1] + ed[i + 1] + eu[i - 1]) /
                                              (lu[i + 1] + ld[i - 1] + ld[i + 1] + lu[i - 1]);
                            out[i] = (i ^ par) & 1 ? mid : own;
                        }
                    }
                }
            } else if (one_site) {
                /* half size: every pixel has the chroma of its own 2x2 cell.
                 * What chroma_at() makes of that, rounding included. */
                float lw[CHUNK];

                for (int i = 0; i < n; i++)
                    lw[i] = FFMAX((float)l[i] - fl, nz);
                for (int k = 0; k < 2; k++) {
                    const int16_t *row = pl->c[k] + (y >> 1) * cs + (x0 >> 1);
                    const int odd = x0 & 1, pairs = (n + odd + 1) >> 1;
                    const int weighted = !col->directed;
                    float e[CHUNK + 2];
                    float *out = c[k];

                    for (int j = 0; j < pairs; j++)
                        e[2 * j] = e[2 * j + 1] = row[j];
                    for (int i = 0; i < n; i++) {
                        const float v   = e[i + odd];
                        const float mid = lw[i] * (v * 4.0f) / (lw[i] + lw[i] + lw[i] + lw[i]);
                        out[i] = weighted && (((i ^ odd) | y) & 1) ? mid : v;
                    }
                }
            } else if (inside) {
                float lw[CHUNK + 2];

                luma_weights(lw + 1, l, n, fl, nz);
                chroma_row(col, pl, 0, x0, y, n, l, lw + 1, c[0]);
                chroma_row(col, pl, 1, x0, y, n, l, lw + 1, c[1]);
            } else {
                for (int i = 0; i < n; i++) {
                    const int x = x0 + i, ph = (x & 1) | ((y & 1) << 1);
                    const float luma = FFMAX((float)l[i] - fl, nz);

                    c[0][i] = chroma_at(col, pl, 0, x, y, ph, luma);
                    c[1][i] = chroma_at(col, pl, 1, x, y, ph, luma);
                }
            }

            /* to linear sensor values, white balanced */
            for (int i = 0; i < n; i++) {
                const float yv = l[i], t = yv + c[0][i] * -0.5f;
                float v0 = av_clipf(t + c[1][i] *  1.5f,             0.0f, 4095.0f);
                float v1 = av_clipf(t + c[1][i] * -0.5f,             0.0f, 4095.0f);
                float v2 = av_clipf((yv + c[0][i] * 1.5f) + c[1][i] * -0.5f, 0.0f, 4095.0f);

                v0 = v0 < thr ? v0 * ls1 + lo1 : (v0 * v0) * la + (v0 * lb + lc);
                v1 = v1 < thr ? v1 * ls1 + lo1 : (v1 * v1) * la + (v1 * lb + lc);
                v2 = v2 < thr ? v2 * ls1 + lo1 : (v2 * v2) * la + (v2 * lb + lc);
                r[i] = av_clipf(v0 * g0 + o0, 0.0f, top);
                g[i] = av_clipf(v1 * g1 + o1, 0.0f, top);
                b[i] = av_clipf(v2 * g2 + o2, 0.0f, top);
            }

            develop_chunk(col, r, g, b, n, frame, ox, oy, flt, avx2);
        }
    }
}

#if BRAW_AVX2
TARGET_AVX2
static void color_rows_avx2(const BRAWColor *col, const BRAWPlanes *pl, AVFrame *frame,
                            int crop_x, int crop_y, int y0, int y1, int flt)
{
    color_rows(col, pl, frame, crop_x, crop_y, y0, y1, flt, 1);
    _mm_sfence();
}
#endif

/*
 * URSA Cine 12K sensors (RGBW). Two steps, as in the reference:
 *
 * 1. Every pixel to linear camera RGB. Luma and chroma are made linear
 *    first; chroma comes from the four chroma samples around the pixel,
 *    each weighted by its distance and divided by the luma under it; near
 *    black it is pulled towards grey. The result is kept as the square root
 *    of its distance from black, as Rec.709 luma and colour differences.
 * 2. On that picture: chroma is averaged over 25 points up to 9 pixels away
 *    where the luma is alike and the area is flat, and luma is sharpened.
 *    Then back to linear RGB and on as for any camera.
 *
 * The numbers of step 2 are the ones Blackmagic's decoder uses at full
 * size; they are the same at every ISO.
 */
#define RGBW_REACH 9
/* Step 2 looks at 19 rows of step 1's result. Only those are kept, and of
 * them only a strip of the picture's width at a time, so that they stay in
 * the processor's own cache; whole rows for a whole job are 8 MB a thread,
 * and with many threads all of them wait for memory. */
#define RGBW_ROWS  (2 * RGBW_REACH + 1)
#define RGBW_STRIP 1024                     /* a multiple of CHUNK */
#define RGBW_PAD   (2 * RGBW_REACH + 2)     /* room on each side of a strip */

/* step 1's inputs for one row of chroma samples: the luma under each
 * sample, and both chroma values made linear */
static av_always_inline void rgbw_sites(const BRAWColor *col, const BRAWPlanes *pl, int cy, int sx, int ns,
                                        float *u, float *a, float *b)
{
    const int cyc = av_clip(cy, 0, (pl->h >> 1) - 1), cmax = (pl->w >> 1) - 1;
    const uint16_t *l0 = pl->y + (ptrdiff_t)(2 * cyc) * pl->y_stride, *l1 = l0 + pl->y_stride;
    const int16_t *c0 = pl->c[0] + (ptrdiff_t)cyc * pl->c_stride;
    const int16_t *c1 = pl->c[1] + (ptrdiff_t)cyc * pl->c_stride;
    const float *W = col->rgbw_under, *C = col->rgbw_chroma;

    for (int i = 0; i < ns; i++) {
        const int cx = av_clip(sx + i, 0, cmax);

        u[i] = 0.41666666f  * W[l1[2 * cx]     & 4095] + 0.083333336f * W[l1[2 * cx + 1] & 4095] +
               0.083333336f * W[l0[2 * cx + 1] & 4095] + 0.41666666f  * W[l0[2 * cx]     & 4095];
        a[i] = C[(c0[cx] + 2048) & 4095];
        b[i] = C[(c1[cx] + 2048) & 4095];
    }
}

/* step 1 for every second pixel of a row: from the chroma samples' values
 * (rows above, 0, and below, 1, the pixel) and the pixel's luma */
static av_always_inline void rgbw_pixels(const BRAWColor *col, const float *wt, int cnt,
                                         const float *restrict pu0, const float *restrict pa0,
                                         const float *restrict pb0, const float *restrict pu1,
                                         const float *restrict pa1, const float *restrict pb1,
                                         const float *restrict yp,  const float *restrict lp,
                                         float *restrict ty, float *restrict tb, float *restrict tr)
{
    const float w0 = wt[0], w1 = wt[1], w2 = wt[2], w3 = wt[3];
    const float black = col->black, top = col->max, inz = 1.0f / col->noise;
    const float g0 = col->gain[0], g1 = col->gain[1], g2 = col->gain[2];
    const float o0 = col->offset[0], o1 = col->offset[1], o2 = col->offset[2];
    const float grey0 = col->grey[0], grey1 = col->grey[1];

    for (int j = 0; j < cnt; j++) {
        const float den = w0 * pu1[j] + w1 * pu1[j + 1] + w2 * pu0[j + 1] + w3 * pu0[j];
        const float n0  = w0 * pa1[j] + w1 * pa1[j + 1] + w2 * pa0[j + 1] + w3 * pa0[j];
        const float n1  = w0 * pb1[j] + w1 * pb1[j + 1] + w2 * pb0[j + 1] + w3 * pb0[j];
        const float yv = yp[j], t = yv - black;
        /* towards grey in the last steps above black */
        const float k = av_clipf(0.5f + -0.5f * av_clipf(t * inz, 0.0f, 1.0f), 0.0f, 1.0f);
        float a = lp[j] * (n0 / den), b = lp[j] * (n1 / den), r, g, bl;

        a += (t * grey0 - a) * k;
        b += (t * grey1 - b) * k;
        r  = av_clipf((yv + a * (-2.0f / 3.0f)) + b * ( 4.0f / 3.0f), 0.0f, 65535.0f);
        g  = av_clipf((yv + a * (-2.0f / 3.0f)) + b * (-2.0f / 3.0f), 0.0f, 65535.0f);
        bl = av_clipf((yv + a * ( 4.0f / 3.0f)) + b * (-2.0f / 3.0f), 0.0f, 65535.0f);
        r  = av_clipf(r  * g0 + o0, 0.0f, top) - black;
        g  = av_clipf(g  * g1 + o1, 0.0f, top) - black;
        bl = av_clipf(bl * g2 + o2, 0.0f, top) - black;
        r  = sqrtf(fabsf(r))  * (r  < 0.0f ? -128.0f : 128.0f);
        g  = sqrtf(fabsf(g))  * (g  < 0.0f ? -128.0f : 128.0f);
        bl = sqrtf(fabsf(bl)) * (bl < 0.0f ? -128.0f : 128.0f);
        ty[j] = (r *  0.2126f) + (g *  0.7152f) + (bl *  0.0722f);
        tb[j] = (r * -0.1146f) + (g * -0.3854f) + (bl *  0.5f);
        tr[j] = (r *  0.5f)    + (g * -0.4542f) + (bl * -0.0458f);
    }
}

/* step 1 for one row of the picture */
static av_always_inline void rgbw_row(const BRAWColor *col, const BRAWPlanes *pl, float *const dst[3],
                                      int crop_x, int y, int w, float *scratch, int *have, int *flip)
{
    /* by pixel phase, the weights of the chroma samples below left, below
     * right, above right, above left of the pixel */
    static const float weight[4][4] = {
        { 0.0625f,        0.6875f,       0.22916667f,   0.020833334f },
        { 0.4375f,        0.3125f,       0.104166664f,  0.14583333f  },
        { 0.020833334f,   0.22916667f,   0.6875f,       0.0625f      },
        { 0.14583333f,    0.104166664f,  0.3125f,       0.4375f      },
    };
    const int ns = (w >> 1) + 4, half = (w >> 1) + 1;
    const int sbase = (crop_x >> 1) - 1, cy = (y >> 1) - 1 + (y & 1);
    /* the two rows of chroma samples: an odd row and the even one after it
     * have both in common, the next pair one */
    const int both = *have != cy - 1 && *have != cy;
    const int turn = (*flip ^= *have == cy - 1);
    float *const u0 = scratch + 3 * ns * turn, *const a0 = u0 + ns, *const b0 = a0 + ns;
    float *const u1 = scratch + 3 * ns * !turn, *const a1 = u1 + ns, *const b1 = a1 + ns;
    float *const yp = scratch + 6 * ns, *const lp = yp + half;
    float *const out = lp + half;               /* by phase: luma and the two chroma values */
    const uint16_t *const l = pl->y + (ptrdiff_t)y * pl->y_stride;

    if (both)
        rgbw_sites(col, pl, cy,     sbase, ns, u0, a0, b0);
    if (*have != cy)
        rgbw_sites(col, pl, cy + 1, sbase, ns, u1, a1, b1);
    *have = cy;

    for (int p = 0; p < 2; p++) {
        const int first = crop_x + ((crop_x ^ p) & 1);
        const int cnt = (crop_x + w - first + 1) >> 1;
        const int so = (first >> 1) - 1 + p - sbase;
        const float *const wt = weight[p | (y & 1) << 1];

        for (int j = 0; j < cnt; j++) {
            const int v = l[first + 2 * j] & 4095;
            yp[j] = col->rgbw_luma[v];
            lp[j] = col->rgbw_under[v];
        }
        rgbw_pixels(col, wt, cnt, u0 + so, a0 + so, b0 + so, u1 + so, a1 + so, b1 + so,
                    yp, lp, out + 3 * p * half, out + (3 * p + 1) * half, out + (3 * p + 2) * half);
    }
    for (int k = 0; k < 3; k++) {
        const float *restrict const e = out + (3 *  (crop_x & 1) + k) * half;
        const float *restrict const o = out + (3 * !(crop_x & 1) + k) * half;
        float *restrict const d = dst[k];

        for (int j = 0; j < w >> 1; j++) {
            d[2 * j]     = e[j];
            d[2 * j + 1] = o[j];
        }
        if (w & 1)
            d[w - 1] = e[w >> 1];
    }
    /* step 2 reads past the picture's sides: the edge again */
    for (int p = 0; p < 3; p++)
        for (int k = 1; k <= RGBW_REACH; k++) {
            dst[p][-k]        = dst[p][0];
            dst[p][w - 1 + k] = dst[p][w - 1];
        }
}

/* The inner loops of step 2, one point of the surroundings at a time. */

/* chroma where the luma is like the pixel's own, and the sum of everything */
static av_always_inline void rgbw_gather(const float *restrict t0, const float *restrict t1,
                                         const float *restrict t2, const float *restrict c0,
                                         float *restrict ws, float *restrict s0, float *restrict s1,
                                         float *restrict m0, float *restrict m1, float *restrict m2, int n)
{
    const float alike = 0.00122074f;

    for (int i = 0; i < n; i++) {
        const float wt = av_clipf(1.0f - fabsf(t0[i] - c0[i]) * alike, 0.0f, 1.0f);

        ws[i] += wt;
        s0[i] += t1[i] * wt;
        s1[i] += t2[i] * wt;
        m0[i] += t0[i];
        m1[i] += t1[i];
        m2[i] += t2[i];
    }
}

/* how far everything is from its average */
static av_always_inline void rgbw_spread(const float *restrict t0, const float *restrict t1,
                                         const float *restrict t2, const float *restrict m0,
                                         const float *restrict m1, const float *restrict m2,
                                         float *restrict d0, float *restrict d1, float *restrict d2, int n)
{
    for (int i = 0; i < n; i++) {
        d0[i] += fabsf(t0[i] - m0[i]);
        d1[i] += fabsf(t1[i] - m1[i]);
        d2[i] += fabsf(t2[i] - m2[i]);
    }
}

static av_always_inline void rgbw_blur(const float *restrict t0, float *restrict low, float k, int n)
{
    for (int i = 0; i < n; i++)
        low[i] += t0[i] * k;
}

#if BRAW_AVX2
/* What rgbw_gather() and rgbw_spread() add up over the 25 points, one vector
 * of pixels at a time, so that the sums stay in registers. The additions
 * are the same ones in the same order. t: the five rows of each plane.
 * Returns how many of the n pixels are done. */
TARGET_AVX2
static int rgbw_around_avx2(const float *const t[3][5], const float *c0,
                            float *ws, float *s0, float *s1, float *d0, float *d1, float *d2, int n)
{
    const __m256 sign = _mm256_set1_ps(-0.0f), one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    const __m256 alike = _mm256_set1_ps(0.00122074f), count = _mm256_set1_ps(25.0f);
    int i;

#define POINTS(P) P(-RGBW_REACH) P(-4) P(0) P(4) P(RGBW_REACH)
    for (i = 0; i + 8 <= n; i += 8) {
        const __m256 c = _mm256_loadu_ps(c0 + i);
        __m256 w = zero, a = zero, b = zero, m0 = zero, m1 = zero, m2 = zero;
        __m256 e0 = zero, e1 = zero, e2 = zero;

        for (int y = 0; y < 5; y++) {
            const float *const p0 = t[0][y] + i, *const p1 = t[1][y] + i, *const p2 = t[2][y] + i;
#define GATHER(dx) {                                                                            \
            const __m256 v0 = _mm256_loadu_ps(p0 + (dx)), v1 = _mm256_loadu_ps(p1 + (dx));      \
            const __m256 v2 = _mm256_loadu_ps(p2 + (dx));                                       \
            const __m256 far = _mm256_mul_ps(_mm256_andnot_ps(sign, _mm256_sub_ps(v0, c)), alike); \
            const __m256 wt = _mm256_max_ps(_mm256_sub_ps(one, far), zero);                     \
            w  = _mm256_add_ps(w,  wt);                                                         \
            a  = _mm256_add_ps(a,  _mm256_mul_ps(v1, wt));                                      \
            b  = _mm256_add_ps(b,  _mm256_mul_ps(v2, wt));                                      \
            m0 = _mm256_add_ps(m0, v0);                                                         \
            m1 = _mm256_add_ps(m1, v1);                                                         \
            m2 = _mm256_add_ps(m2, v2);                                                         \
            }
            POINTS(GATHER)
        }
        _mm256_storeu_ps(ws + i, w);
        _mm256_storeu_ps(s0 + i, a);
        _mm256_storeu_ps(s1 + i, b);
        m0 = _mm256_div_ps(m0, count);
        m1 = _mm256_div_ps(m1, count);
        m2 = _mm256_div_ps(m2, count);
        for (int y = 0; y < 5; y++) {
            const float *const p0 = t[0][y] + i, *const p1 = t[1][y] + i, *const p2 = t[2][y] + i;
#define FROM(p, dx, m) _mm256_andnot_ps(sign, _mm256_sub_ps(_mm256_loadu_ps((p) + (dx)), m))
#define SPREAD(dx)                                      \
            e0 = _mm256_add_ps(e0, FROM(p0, dx, m0));   \
            e1 = _mm256_add_ps(e1, FROM(p1, dx, m1));   \
            e2 = _mm256_add_ps(e2, FROM(p2, dx, m2));
            POINTS(SPREAD)
        }
        _mm256_storeu_ps(d0 + i, e0);
        _mm256_storeu_ps(d1 + i, e1);
        _mm256_storeu_ps(d2 + i, e2);
    }
#undef SPREAD
#undef FROM
#undef GATHER
#undef POINTS
    return i;
}

/* rgbw_blur() over its 25 points, in the same way */
TARGET_AVX2
static int rgbw_blur_avx2(const float *const t[5], const float k[5][5], float *low, int n)
{
    int i;

    for (i = 0; i + 32 <= n; i += 32) {
        __m256 v0 = _mm256_setzero_ps(), v1 = v0, v2 = v0, v3 = v0;

        for (int y = 0; y < 5; y++) {
            for (int x = 0; x < 5; x++) {
                const float *const p = t[y] + i + x - 2;
                const __m256 f = _mm256_set1_ps(k[y][x]);

                v0 = _mm256_add_ps(v0, _mm256_mul_ps(_mm256_loadu_ps(p),      f));
                v1 = _mm256_add_ps(v1, _mm256_mul_ps(_mm256_loadu_ps(p +  8), f));
                v2 = _mm256_add_ps(v2, _mm256_mul_ps(_mm256_loadu_ps(p + 16), f));
                v3 = _mm256_add_ps(v3, _mm256_mul_ps(_mm256_loadu_ps(p + 24), f));
            }
        }
        _mm256_storeu_ps(low + i,      v0);
        _mm256_storeu_ps(low + i +  8, v1);
        _mm256_storeu_ps(low + i + 16, v2);
        _mm256_storeu_ps(low + i + 24, v3);
    }
    return i;
}
#endif

static av_always_inline int color_rows_rgbw(const BRAWColor *col, const BRAWPlanes *pl, AVFrame *frame,
                                            int crop_x, int crop_y, int y0, int y1, int flt,
                                            BRAWScratch *sc, int avx2)
{
    static const int8_t reach[5] = { -RGBW_REACH, -4, 0, 4, RGBW_REACH };
    /* a 5x5 Gaussian of sigma 0.4 */
    static const float blur[5][5] = {
        { 1.17348e-11f,  1.383522e-07f, 3.148882e-06f, 1.383522e-07f, 1.17348e-11f  },
        { 1.383522e-07f, 0.001631161f,  0.03712504f,   0.001631161f,  1.383522e-07f },
        { 3.148882e-06f, 0.03712504f,   0.8449617f,    0.03712504f,   3.148882e-06f },
        { 1.383522e-07f, 0.001631161f,  0.03712504f,   0.001631161f,  1.383522e-07f },
        { 1.17348e-11f,  1.383522e-07f, 3.148882e-06f, 1.383522e-07f, 1.17348e-11f  },
    };
    const float unit = 1.0f / 32767.0f, sq = (1.0f / 128.0f) * (1.0f / 128.0f);
    const float sharp = 34.84444f, sharp_lo = 10.97643f, sharp_hi = -8.0f, sharp_hi_at = 2.0f;
    const float black = col->black;
    const int w = frame->width, h = frame->height;
    const ptrdiff_t stride = FFALIGN(RGBW_STRIP + 2 * RGBW_PAD, 16);
    const size_t rows = RGBW_ROWS * 3 * stride;
    const int half = (RGBW_STRIP + 2 * RGBW_PAD) / 2 + 4;
    float *buf, *scratch;

    /* kept from one job to the next */
    av_fast_malloc(&sc->buf, &sc->size, (rows + (6 + 8) * half) * sizeof(*buf));
    if (!sc->buf)
        return AVERROR(ENOMEM);
    buf     = sc->buf;
    scratch = buf + rows;
/* plane p of row y, at the strip's first pixel */
#define ROW(y, p) (buf + ((size_t)(av_clip(y, 0, h - 1) % RGBW_ROWS) * 3 + (p)) * stride + RGBW_PAD)
    for (int sx = 0; sx < w; sx += RGBW_STRIP) {
        const int ex = FFMIN(sx + RGBW_STRIP, w);
        /* step 1 goes as far to the sides as step 2 reads (and starts at an even distance) */
        const int lx = FFMAX(sx - RGBW_REACH - 1, 0), rx = FFMIN(ex + RGBW_REACH, w);
        int have = INT_MIN, flip = 0, next = FFMAX(y0 - RGBW_REACH, 0);

        for (int oy = y0; oy < y1; oy++) {
            for (; next <= FFMIN(oy + RGBW_REACH, h - 1); next++) {
                float *const dst[3] = { ROW(next, 0) + lx - sx, ROW(next, 1) + lx - sx, ROW(next, 2) + lx - sx };
                rgbw_row(col, pl, dst, crop_x + lx, crop_y + next, rx - lx, scratch, &have, &flip);
            }
            for (int ox = sx; ox < ex; ox += CHUNK) {
                const int n = FFMIN(CHUNK, ex - ox), bx = ox - sx;
                const float *const c0 = ROW(oy, 0) + bx, *const c1 = ROW(oy, 1) + bx, *const c2 = ROW(oy, 2) + bx;
                float ws[CHUNK] = { 0 }, s0[CHUNK] = { 0 }, s1[CHUNK] = { 0 }, low[CHUNK] = { 0 };
                float m0[CHUNK] = { 0 }, m1[CHUNK] = { 0 }, m2[CHUNK] = { 0 };
                float d0[CHUNK] = { 0 }, d1[CHUNK] = { 0 }, d2[CHUNK] = { 0 };
                float r[CHUNK], g[CHUNK], b[CHUNK];
                int done = 0;

#if BRAW_AVX2
                if (avx2) {
                    const float *t[3][5];

                    for (int p = 0; p < 3; p++)
                        for (int j = 0; j < 5; j++)
                            t[p][j] = ROW(oy + reach[j], p) + bx;
                    done = rgbw_around_avx2(t, c0, ws, s0, s1, d0, d1, d2, n);
                }
#endif
                /* 25 points around: chroma where the luma is alike, and the average of all */
                for (int j = 0; j < 25 && done < n; j++) {
                    const int ty = oy + reach[j / 5], tx = bx + done + reach[j % 5];
                    const float *const t0 = ROW(ty, 0) + tx, *const t1 = ROW(ty, 1) + tx, *const t2 = ROW(ty, 2) + tx;

                    rgbw_gather(t0, t1, t2, c0 + done, ws + done, s0 + done, s1 + done,
                                m0 + done, m1 + done, m2 + done, n - done);
                }
                for (int i = 0; i < n; i++) {
                    m0[i] /= 25.0f;
                    m1[i] /= 25.0f;
                    m2[i] /= 25.0f;
                }
                /* how far the points are from their average: how flat it is here */
                for (int j = 0; j < 25 && done < n; j++) {
                    const int ty = oy + reach[j / 5], tx = bx + done + reach[j % 5];
                    const float *const t0 = ROW(ty, 0) + tx, *const t1 = ROW(ty, 1) + tx, *const t2 = ROW(ty, 2) + tx;

                    rgbw_spread(t0, t1, t2, m0 + done, m1 + done, m2 + done,
                                d0 + done, d1 + done, d2 + done, n - done);
                }
                /* the luma, blurred */
                done = 0;
#if BRAW_AVX2
                if (avx2) {
                    const float *t[5];

                    for (int j = 0; j < 5; j++)
                        t[j] = ROW(oy + j - 2, 0) + bx;
                    done = rgbw_blur_avx2(t, blur, low, n);
                }
#endif
                for (int dy = -2; dy <= 2 && done < n; dy++) {
                    for (int dx = -2; dx <= 2; dx++) {
                        rgbw_blur(ROW(oy + dy, 0) + bx + done + dx, low + done, blur[dy + 2][dx + 2], n - done);
                    }
                }
                for (int i = 0; i < n; i++) {
                    /* the flatter, the more of the averaged chroma */
                    float k = av_clipf(d0[i] * unit + d1[i] * unit + d2[i] * unit, 0.0f, 1.0f) * 1.2f;
                    /* unsharp mask on the luma, held back in the shadows and near the top */
                    const float level = c0[i] * unit;
                    const float amount = sharp * av_clipf(level * sharp_lo, 0.0f, 1.0f) *
                                         av_clipf(level * sharp_hi + sharp_hi_at, 0.0f, 1.0f);
                    const float yv = c0[i] + amount * (c0[i] - low[i]);
                    float cb, cr, v0, v1, v2;

                    k  = 1.0f - av_clipf(k, 0.0f, 1.0f);
                    cb = c1[i] + (s0[i] / ws[i] - c1[i]) * k;
                    cr = c2[i] + (s1[i] / ws[i] - c2[i]) * k;
                    v0 = yv + (cr * 1.5748f);
                    v1 = yv + (cb * -0.1873f) + (cr * -0.4681f);
                    v2 = yv + (cb * 1.8556f);
                    r[i] = (v0 * v0) * (v0 < 0.0f ? -sq : sq) + black;
                    g[i] = (v1 * v1) * (v1 < 0.0f ? -sq : sq) + black;
                    b[i] = (v2 * v2) * (v2 < 0.0f ? -sq : sq) + black;
                }
                develop_chunk(col, r, g, b, n, frame, ox, oy, flt, avx2);
            }
        }
    }
#undef ROW
    return 0;
}

/* GCC at -O3 merges the loops over the 25 points four at a time ("unroll and
 * jam"), which leaves the inner loop with more streams than the processor
 * has registers and makes all of step 2 half as fast. */
#if defined(__GNUC__) && !defined(__clang__)
#define BRAW_NO_JAM __attribute__((optimize("no-loop-unroll-and-jam")))
#else
#define BRAW_NO_JAM
#endif

BRAW_NO_JAM
static int color_rows_rgbw_c(const BRAWColor *col, const BRAWPlanes *pl, AVFrame *frame,
                             int crop_x, int crop_y, int y0, int y1, int flt, BRAWScratch *sc)
{
    return color_rows_rgbw(col, pl, frame, crop_x, crop_y, y0, y1, flt, sc, 0);
}

#if BRAW_AVX2
BRAW_NO_JAM TARGET_AVX2
static int color_rows_rgbw_avx2(const BRAWColor *col, const BRAWPlanes *pl, AVFrame *frame,
                                int crop_x, int crop_y, int y0, int y1, int flt, BRAWScratch *sc)
{
    const int ret = color_rows_rgbw(col, pl, frame, crop_x, crop_y, y0, y1, flt, sc, 1);

    _mm_sfence();
    return ret;
}
#endif

int ff_braw_color_rows(const BRAWColor *col, const BRAWPlanes *pl, AVFrame *frame,
                       int crop_x, int crop_y, int y0, int y1, int flt, BRAWScratch *sc)
{
    if (col->rgbw) {
#if BRAW_AVX2
        if (av_get_cpu_flags() & AV_CPU_FLAG_AVX2)
            return color_rows_rgbw_avx2(col, pl, frame, crop_x, crop_y, y0, y1, flt, sc);
#endif
        return color_rows_rgbw_c(col, pl, frame, crop_x, crop_y, y0, y1, flt, sc);
    }
#if BRAW_AVX2
    if (av_get_cpu_flags() & AV_CPU_FLAG_AVX2) {
        color_rows_avx2(col, pl, frame, crop_x, crop_y, y0, y1, flt);
        return 0;
    }
#endif
    color_rows(col, pl, frame, crop_x, crop_y, y0, y1, flt, 0);
    return 0;
}
