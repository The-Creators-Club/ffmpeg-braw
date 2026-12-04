/*
 * Blackmagic RAW decoder: coefficients to sensor planes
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

#pragma shader_stage(compute)
#extension GL_GOOGLE_include_directive : require

#include "braw_common.glsl"

/* A work group makes four macroblocks side by side; a macroblock is two 8x8
 * luma blocks and a 8x4 block of each chroma plane. Eight invocations share
 * a block, each with one of its columns, then one of its rows, so that all
 * of a pass is straight-line arithmetic on eight values. The arithmetic is
 * idct_luma() and idct_chroma() of braw.c operation for operation
 * ("precise" keeps the compiler from fusing or reordering any of it), so
 * the planes come out the same as on the CPU. */
#define MB_ID  (gl_LocalInvocationID.x >> 3)
#define K      int(gl_LocalInvocationID.x & 7)
#define BLOCK  int(gl_LocalInvocationID.y)

shared float    blk[4][4][64];
shared uint64_t rnd[4][20];

#define C1 1.4142135623730951
#define C2 1.0823922002923942
#define C3 2.6131259297527532
#define C4 1.8477590650225735

void idct8(inout float v[8])
{
    precise float a = v[5] - v[3], b = v[1] + v[7], c = v[1] - v[7], d = v[5] + v[3];
    precise float e = v[2] - v[6], f = v[2] + v[6];
    precise float g = b - d, h = b + d, i = a + c;
    precise float j0 = e * C1;
    precise float k0 = i * C4, k1 = a * C3;
    precise float k = k0 - k1;
    precise float l = g * C1;
    precise float m0 = c * C2;
    precise float m = m0 - k0;
    precise float n = v[0] + v[4], o = v[0] - v[4], p = j0 - f, q = k - h;
    precise float r = l - q, s = n + f, t = o + p, u = o - p;
    precise float w = n - f, z = -m - r;

    v[0] = s + h; v[1] = t + q; v[2] = u + r; v[3] = w + z;
    v[4] = w - z; v[5] = u - r; v[6] = t - q; v[7] = s - h;
}

float round_away(float v)
{
    const float t = trunc(v);
    return abs(v - t) >= 0.5 ? t + sign(v) : t;
}

void main(void)
{
    const ivec2 mb = ivec2(gl_WorkGroupID.x * 4 + MB_ID, gl_WorkGroupID.y);
    const bool  on = mb.x < data.p.mb_w && mb.y < data.p.mb_h;
    const bool  chroma = BLOCK >= 2;
    const uint64_t base = uint64_t(data);
    const int idx = mb.y * data.p.mb_w + mb.x;
    const bool noise = on && data.p.fill_noise != 0;
    float v[8];

    /* the generator's outputs for the macroblock: one after the other */
    if (noise && gl_LocalInvocationID.y == 0 && K == 0) {
        StateBuf st = StateBuf(base + data.p.off_state);
        uint64_t s0 = st.v[2 * idx], s1 = st.v[2 * idx + 1];
        const int n = 2 * data.p.luma_draws + data.p.chroma_draws;

        for (int i = 0; i < n; i++) {
            /* xoroshiro128+ with the format's rotations */
            rnd[MB_ID][i] = s0 + s1;
            s1 ^= s0;
            s0  = ((s0 << 55) | (s0 >> 9)) ^ s1 ^ (s1 << 14);
            s1  = (s1 << 36) | (s1 >> 28);
        }
    }
    barrier();

    /* a row of the block as it is where nothing is coded: noise, or nothing */
    if (on && (!chroma || K < 4)) {
        if (noise) {
            NoiseBuf nz = NoiseBuf(base + data.p.off_noise);
            const int first = chroma ? 2 * data.p.luma_draws : BLOCK * data.p.luma_draws;
            const int shift = chroma ? (BLOCK - 2) * data.p.chroma_draws * 4 : 0;

            [[unroll]]
            for (int x = 0; x < 8; x++) {
                const int i    = K * 8 + x;
                const int byte = chroma ? nz.chroma_byte[i] + shift : nz.luma_byte[i];
                const int amp  = chroma ? nz.chroma_amp[i] : nz.luma_amp[i];
                const int b    = int(rnd[MB_ID][first + (byte >> 3)] >> ((byte & 7) * 8)) & 255;

                blk[MB_ID][BLOCK][i] = float((nz.step[b] * amp + 0x4000) >> 15);
            }
        } else {
            [[unroll]]
            for (int x = 0; x < 8; x++)
                blk[MB_ID][BLOCK][K * 8 + x] = 0.0;
        }
    }
    barrier();

    /* the coded coefficients, shared out between the eight (the record's
     * layout is at BRAWShared.coef in braw.h) */
    if (on) {
        NoiseBuf nz = NoiseBuf(base + data.p.off_noise);
        ShortBuf cf = ShortBuf(base + data.p.off_coef);
        const uint rec = WordBuf(base + data.p.off_mboff).v[idx];
        const uint counts = WordBuf(base + data.p.off_coef).v[rec];
        const uint n = (counts >> (8 * BLOCK)) & 255;
        const uint mask = chroma ? 31 : 63;
        const uint at = 2 * rec + 2 + ((counts & ((1u << (8 * BLOCK)) - 1)) * 0x01010101u >> 24);
        const uint wide = 2 * rec + 2 + (counts * 0x01010101u >> 24);

        for (uint j = K; j < n; j += 8) {
            const uint e = cf.v[at + j];

            if (j == 0) {
                blk[MB_ID][BLOCK][0] = float(int(e << 16) >> 16);
            } else {
                const uint pos = (e >> 10) & mask;
                const int  v   = (e & 512) != 0 ? int(uint(cf.v[wide + (e & 511)]) << 16) >> 16 : int(e & 511) - 256;
                const int  q   = chroma ? nz.quant_chroma[pos] : nz.quant_luma[pos];

                /* (v * q + 0x8000) >> 16 in 32 bits */
                blk[MB_ID][BLOCK][pos] = float(clamp(v * (q >> 16) + ((v * (q & 0xffff) + 0x8000) >> 16), -32768, 32767));
            }
        }
    }
    barrier();

    /* down the columns */
    if (on) {
        if (!chroma) {
            [[unroll]]
            for (int j = 0; j < 8; j++) {
                precise float t = blk[MB_ID][BLOCK][K + 8 * j] * data.p.luma_v[j];
                v[j] = t;
            }
            idct8(v);
            [[unroll]]
            for (int j = 0; j < 8; j++)
                blk[MB_ID][BLOCK][K + 8 * j] = v[j];
        } else {
            /* 4 points */
            precise float v0 = blk[MB_ID][BLOCK][K] * data.p.chroma_v[0];
            precise float v1 = blk[MB_ID][BLOCK][K + 8] * data.p.chroma_v[1];
            precise float v2 = blk[MB_ID][BLOCK][K + 16] * data.p.chroma_v[2];
            precise float v3 = blk[MB_ID][BLOCK][K + 24] * data.p.chroma_v[3];
            precise float a = v0 + v2, bb = v0 - v2, c = v1 + v3, d = v1 - v3;
            precise float e = 0.707106781186548 * d;
            precise float g = c + e;
            precise float t0 = a + g, t1 = bb + e, t2 = bb - e, t3 = a - g;

            blk[MB_ID][BLOCK][K]      = t0;
            blk[MB_ID][BLOCK][K + 8]  = t1;
            blk[MB_ID][BLOCK][K + 16] = t2;
            blk[MB_ID][BLOCK][K + 24] = t3;
        }
    }
    barrier();

    /* along the rows, and out */
    if (!on || (chroma && K >= 4))
        return;

    [[unroll]]
    for (int j = 0; j < 8; j++) {
        precise float t = blk[MB_ID][BLOCK][K * 8 + j] * (chroma ? data.p.chroma_h[j] : data.p.luma_h[j]);
        v[j] = t;
    }
    idct8(v);

    if (!chroma) {
        LumaBuf yb = LumaBuf(planes + data.p.off_y);
        const int o = (mb.y * 8 + K) * data.p.y_stride + mb.x * 16 + BLOCK * 8;

        [[unroll]]
        for (int x = 0; x < 8; x++) {
            precise float t = v[x] + 2048.5;
            yb.v[o + x] = uint16_t(clamp(t, 0.0, 4095.0));
        }
    } else {
        ChromaBuf cb = ChromaBuf(planes + data.p.off_c[BLOCK - 2]);
        const int o = (mb.y * 4 + K) * data.p.c_stride + mb.x * 8;

        [[unroll]]
        for (int x = 0; x < 8; x++)
            cb.v[o + x] = int16_t(round_away(clamp(v[x], -2048.0, 2047.0)));
    }
}
