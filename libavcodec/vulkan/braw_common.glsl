/*
 * Blackmagic RAW decoder: what its shaders share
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

#ifndef BRAW_COMMON_GLSL
#define BRAW_COMMON_GLSL

#include "common.glsl"

/* Everything about the frame; ColorParams in vulkan_braw.c is the same
 * block. One buffer ("data") holds it, the tables and what the CPU decoded;
 * a second one ("planes") the sensor planes the shaders make of that. */
struct Params {
    float lin_slope, lin_offset, lin_a, lin_b, lin_c, lin_thr;
    float luma_floor, noise;
    float gain[3], offset[3];
    float black, top;
    float m[6], md[6];
    float gc[6];
    float scale, sat;
    int   directed, compress, saturate, flt, interp;
    int   phase[2];
    int   w, h, y_stride, c_stride;     /* the coded planes, in samples */
    int   crop_x, crop_y, out_w, out_h;
    int   mb_w, mb_h;                   /* macroblocks (16x8 luma samples) */
    int   fill_noise, luma_draws, chroma_draws;
    int   deblock[8];                   /* edge filter weights: side, centre by strength */
    /* in bytes from the start of the data buffer */
    uint  off_table, off_noise, off_state, off_flags, off_mboff, off_coef;
    /* in bytes from the start of the planes buffer */
    uint  off_y, off_c[2];
    /* what the inverse transform multiplies its inputs by, per frequency */
    float luma_v[8], luma_h[8], chroma_v[4], chroma_h[8];
    /* 12K (RGBW) sensors: a grey's chroma per unit of luma */
    float grey[2];
    /* half size: [output sample * 4 + frequency], chroma vertical [n * 2 + k]
     * (BRAWScale.half_* in braw.h) */
    float half_lv[16], half_lh[16], half_cv[4], half_ch[16];
};

layout (buffer_reference, buffer_reference_align = 4, scalar) readonly buffer ParamsBuf {
    Params p;
};
layout (buffer_reference, buffer_reference_align = 4, scalar) readonly buffer TableBuf {
    float v[];
};
layout (buffer_reference, buffer_reference_align = 4, scalar) readonly buffer NoiseBuf {
    int step[256];
    int luma_byte[64], luma_amp[64];
    int chroma_byte[32], chroma_amp[32];
    int quant_luma[64], quant_chroma[32];
};
layout (buffer_reference, buffer_reference_align = 8, scalar) readonly buffer StateBuf {
    uint64_t v[];
};
layout (buffer_reference, buffer_reference_align = 1, scalar) readonly buffer FlagsBuf {
    uint8_t v[];
};
layout (buffer_reference, buffer_reference_align = 4, scalar) readonly buffer WordBuf {
    uint v[];
};
layout (buffer_reference, buffer_reference_align = 2, scalar) readonly buffer ShortBuf {
    uint16_t v[];
};
layout (buffer_reference, buffer_reference_align = 2, scalar) buffer LumaBuf {
    uint16_t v[];
};
layout (buffer_reference, buffer_reference_align = 2, scalar) buffer ChromaBuf {
    int16_t v[];
};
/* the 12K colour passes' picture in between: 3 floats a pixel, a band of rows */
layout (buffer_reference, buffer_reference_align = 4, scalar) buffer MidBuf {
    float v[];
};

layout (push_constant, scalar) uniform pushConstants {
    ParamsBuf data;
    uint64_t  planes;
    uint64_t  mid;
    int       pass;
    /* 12K colour passes: the rows of the picture mid holds, and the ones to make */
    int       band_y, band_rows, out_y, out_rows;
};

#endif /* BRAW_COMMON_GLSL */
