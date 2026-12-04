/*
 * Blackmagic RAW decoder: coefficients to half-size sensor planes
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

/* lowres 1. One invocation makes one macroblock: of each 8x8 luma block the
 * lowest 4x4 frequencies become 4x4 samples, of each 8x4 chroma block the
 * lowest 4x2 become 4x2, by the matrices idct_luma_half() and
 * idct_chroma_half() of braw.c use. Noise and coefficients are placed as in
 * braw_idct.comp, the frequencies above those simply left out. */

void main(void)
{
    const ivec2 mb = ivec2(gl_GlobalInvocationID.xy);

    if (mb.x >= data.p.mb_w || mb.y >= data.p.mb_h)
        return;

    const uint64_t base = uint64_t(data);
    const int idx = mb.y * data.p.mb_w + mb.x;
    NoiseBuf nz = NoiseBuf(base + data.p.off_noise);
    float lc[2][16];    /* luma: [block][row * 4 + column] of the frequencies */
    float cc[2][8];     /* chroma: [plane][row * 4 + column] */

    /* where nothing is coded: noise, or nothing */
    if (data.p.fill_noise != 0) {
        StateBuf st = StateBuf(base + data.p.off_state);
        uint64_t s0 = st.v[2 * idx], s1 = st.v[2 * idx + 1];
        uint64_t rnd[20];
        const int n = 2 * data.p.luma_draws + data.p.chroma_draws;

        for (int i = 0; i < n; i++) {
            /* xoroshiro128+ with the format's rotations */
            rnd[i] = s0 + s1;
            s1 ^= s0;
            s0  = ((s0 << 55) | (s0 >> 9)) ^ s1 ^ (s1 << 14);
            s1  = (s1 << 36) | (s1 >> 28);
        }
        for (int b = 0; b < 2; b++)
            for (int j = 0; j < 16; j++) {
                const int i    = (j >> 2) * 8 + (j & 3);
                const int byte = nz.luma_byte[i];
                const int r    = int(rnd[b * data.p.luma_draws + (byte >> 3)] >> ((byte & 7) * 8)) & 255;

                lc[b][j] = float((nz.step[r] * nz.luma_amp[i] + 0x4000) >> 15);
            }
        for (int b = 0; b < 2; b++)
            for (int j = 0; j < 8; j++) {
                const int i    = (j >> 2) * 8 + (j & 3);
                const int byte = nz.chroma_byte[i] + b * data.p.chroma_draws * 4;
                const int r    = int(rnd[2 * data.p.luma_draws + (byte >> 3)] >> ((byte & 7) * 8)) & 255;

                cc[b][j] = float((nz.step[r] * nz.chroma_amp[i] + 0x4000) >> 15);
            }
    } else {
        for (int j = 0; j < 16; j++)
            lc[0][j] = lc[1][j] = 0.0;
        for (int j = 0; j < 8; j++)
            cc[0][j] = cc[1][j] = 0.0;
    }

    /* the coded coefficients that fall in the low corner (the record's
     * layout is at BRAWShared.coef in braw.h) */
    {
        ShortBuf cf = ShortBuf(base + data.p.off_coef);
        const uint rec = WordBuf(base + data.p.off_mboff).v[idx];
        const uint counts = WordBuf(base + data.p.off_coef).v[rec];
        const uint wide = 2 * rec + 2 + (counts * 0x01010101u >> 24);
        uint at = 2 * rec + 2;

        for (int b = 0; b < 4; b++) {
            const bool chroma = b >= 2;
            const uint n = (counts >> (8 * b)) & 255;

            for (uint j = 0; j < n; j++) {
                const uint e = cf.v[at + j];
                uint pos;
                float val;

                if (j == 0) {
                    pos = 0;
                    val = float(int(e << 16) >> 16);
                } else {
                    pos = (e >> 10) & (chroma ? 31u : 63u);
                    if ((pos & 7) >= 4 || (pos >> 3) >= (chroma ? 2u : 4u))
                        continue;
                    const int v = (e & 512) != 0 ? int(uint(cf.v[wide + (e & 511)]) << 16) >> 16
                                                 : int(e & 511) - 256;
                    const int q = chroma ? nz.quant_chroma[pos] : nz.quant_luma[pos];

                    /* (v * q + 0x8000) >> 16 in 32 bits */
                    val = float(clamp(v * (q >> 16) + ((v * (q & 0xffff) + 0x8000) >> 16), -32768, 32767));
                }
                const int k = int((pos >> 3) * 4 + (pos & 7));

                if (chroma)
                    cc[b - 2][k] = val;
                else
                    lc[b][k] = val;
            }
            at += n;
        }
    }

    /* to samples: down the columns, then along the rows */
    LumaBuf yb = LumaBuf(planes + data.p.off_y);
    for (int b = 0; b < 2; b++) {
        float t[16];

        for (int u = 0; u < 4; u++)
            for (int y = 0; y < 4; y++)
                t[y * 4 + u] = lc[b][u]      * data.p.half_lv[y * 4]     +
                               lc[b][u + 4]  * data.p.half_lv[y * 4 + 1] +
                               lc[b][u + 8]  * data.p.half_lv[y * 4 + 2] +
                               lc[b][u + 12] * data.p.half_lv[y * 4 + 3];
        for (int y = 0; y < 4; y++) {
            const int o = (mb.y * 4 + y) * data.p.y_stride + mb.x * 8 + b * 4;

            for (int x = 0; x < 4; x++) {
                const float v = t[y * 4]     * data.p.half_lh[x * 4]     +
                                t[y * 4 + 1] * data.p.half_lh[x * 4 + 1] +
                                t[y * 4 + 2] * data.p.half_lh[x * 4 + 2] +
                                t[y * 4 + 3] * data.p.half_lh[x * 4 + 3];

                yb.v[o + x] = uint16_t(clamp(v + 2048.5, 0.0, 4095.0));
            }
        }
    }
    for (int b = 0; b < 2; b++) {
        ChromaBuf cb = ChromaBuf(planes + data.p.off_c[b]);
        float t[8];

        for (int u = 0; u < 4; u++)
            for (int y = 0; y < 2; y++)
                t[y * 4 + u] = cc[b][u] * data.p.half_cv[y * 2] + cc[b][u + 4] * data.p.half_cv[y * 2 + 1];
        for (int y = 0; y < 2; y++) {
            const int o = (mb.y * 2 + y) * data.p.c_stride + mb.x * 4;

            for (int x = 0; x < 4; x++) {
                const float v = t[y * 4]     * data.p.half_ch[x * 4]     +
                                t[y * 4 + 1] * data.p.half_ch[x * 4 + 1] +
                                t[y * 4 + 2] * data.p.half_ch[x * 4 + 2] +
                                t[y * 4 + 3] * data.p.half_ch[x * 4 + 3];
                const float c = clamp(v, -2048.0, 2047.0);

                cb.v[o + x] = int16_t(c >= 0.0 ? floor(c + 0.5) : ceil(c - 0.5));
            }
        }
    }
}
