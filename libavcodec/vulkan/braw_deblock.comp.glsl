/*
 * Blackmagic RAW decoder: smoothing of block edges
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

/* deblock_h_edges() and deblock_v_edges() of braw.c. Pass 0 does the edges
 * between rows of macroblocks, pass 1, which must see its result, the
 * upright ones: one invocation per sample position along an edge. Each
 * reads the two samples either side and rewrites the inner two. */
void main(void)
{
    const ivec2 g = ivec2(gl_GlobalInvocationID.xy);
    const int mb_w = data.p.mb_w, mb_h = data.p.mb_h, ys = data.p.y_stride;
    FlagsBuf fl = FlagsBuf(uint64_t(data) + data.p.off_flags);
    LumaBuf  yb = LumaBuf(planes + data.p.off_y);
    int st, o, step;

    if (pass == 0) {
        const int mx = g.x >> 4, hf = (g.x >> 3) & 1;

        if (mx >= mb_w || g.y >= mb_h - 1)
            return;
        st   = (int(fl.v[(g.y + 1) * mb_w + mx]) >> (hf != 0 ? 2 : 6)) & 3;
        o    = (g.y * 8 + 6) * ys + g.x;
        step = ys;
    } else {
        const int mx = g.x >> 1, edge = g.x & 1;

        if (mx >= mb_w - 1 || g.y >= mb_h * 8)
            return;
        st   = (int(fl.v[(g.y >> 3) * mb_w + mx]) >> (edge != 0 ? 0 : 4)) & 3;
        o    = g.y * ys + mx * 16 + 6 + edge * 8;
        step = 1;
    }

    const int wx = data.p.deblock[st * 2], wy = data.p.deblock[st * 2 + 1];
    if (wx == 0 && wy == 16)
        return;

    const int a = int(yb.v[o]), b = int(yb.v[o + step]);
    const int c = int(yb.v[o + 2 * step]), d = int(yb.v[o + 3 * step]);

    yb.v[o + step]     = uint16_t(((a + c) * wx + b * wy) >> 4);
    yb.v[o + 2 * step] = uint16_t(((b + d) * wx + c * wy) >> 4);
}
