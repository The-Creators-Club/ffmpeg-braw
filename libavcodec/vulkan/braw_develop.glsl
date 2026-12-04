/*
 * Blackmagic RAW decoder: sensor planes to the picture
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

#ifndef BRAW_DEVELOP_GLSL
#define BRAW_DEVELOP_GLSL

/* The end of the colour stage, which every sensor pattern shares. */
layout (set = 0, binding = 0) uniform writeonly image2D dst[];

float linear(float v)
{
    return v < data.p.lin_thr ? v * data.p.lin_slope + data.p.lin_offset
                              : (v * v) * data.p.lin_a + (v * data.p.lin_b + data.p.lin_c);
}

float curve(TableBuf t, float v)
{
    const float a = clamp(v * data.p.scale, 0.0, 32766.0);
    const int   i = int(a);

    return t.v[i] + (t.v[i + 1] - t.v[i]) * (a - float(i));
}

/* linear camera RGB to the picture: gamut, curve, saturation, and out */
void develop(TableBuf tb, ivec2 pos, float r, float g, float b)
{
    /* to the output gamut */
    const float p = r - b, q = g - b;
    float a0 = data.p.m[0] * p + data.p.m[1] * q + b;
    float a1 = data.p.m[2] * p + data.p.m[3] * q + b;
    float a2 = data.p.m[4] * p + data.p.m[5] * q + b;

    if (data.p.compress != 0) {
        /* pull strongly saturated colours towards the desaturated matrix */
        const float b0 = data.p.md[0] * p + data.p.md[1] * q + b;
        const float b1 = data.p.md[2] * p + data.p.md[3] * q + b;
        const float b2 = data.p.md[4] * p + data.p.md[5] * q + b;
        const float d0 = a0 - data.p.black, d1 = a1 - data.p.black, d2 = a2 - data.p.black;
        const float sum = max(d0 + d1 + d2, 0.0001);
        const float f   = clamp(sum * data.p.gc[0] + data.p.gc[1], 0.0, 1.0);
        const float lo  = min(d0, min(d1, d2)), hi = max(d0, max(d1, d2));
        const float s   = ((hi + sum - 4.0 * lo) / sum) * 0.5;
        const float u   = s > data.p.gc[5] ? s * data.p.gc[2] + data.p.gc[3] : s;
        float k = s > 0.0 ? u / s : 1.0;

        k   = 1.0 + (k - 1.0) * f;
        k   = (1.0 - k) * data.p.gc[4];
        a0 += (b0 - a0) * k;
        a1 += (b1 - a1) * k;
        a2 += (b2 - a2) * k;
    }

    /* through the output curve */
    r = curve(tb, a0);
    g = curve(tb, a1);
    b = curve(tb, a2);

    if (data.p.saturate != 0) {
        const float u = r - b, v = g - r, s = b - g;

        r += (v - u) * data.p.sat;
        g += (s - v) * data.p.sat;
        b += (u - s) * data.p.sat;
    }

    if (data.p.flt == 0) {
        /* 16-bit output truncates, as Blackmagic's does */
        r = floor(clamp(r, 0.0, 1.0) * 65535.0) / 65535.0;
        g = floor(clamp(g, 0.0, 1.0) * 65535.0) / 65535.0;
        b = floor(clamp(b, 0.0, 1.0) * 65535.0) / 65535.0;
    }

    imageStore(dst[0], pos, vec4(g));
    imageStore(dst[1], pos, vec4(b));
    imageStore(dst[2], pos, vec4(r));
}

#endif /* BRAW_DEVELOP_GLSL */
