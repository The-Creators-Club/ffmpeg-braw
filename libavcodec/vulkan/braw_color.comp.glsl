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

#pragma shader_stage(compute)
#extension GL_GOOGLE_include_directive : require

#include "braw_common.glsl"
#include "braw_develop.glsl"

/* The same steps, in the same order, as color_rows() in braw_color.c.
 *
 * One invocation makes the four pixels of a 2x2 cell of the sensor's
 * pattern. What a pixel needs depends on its place in the cell, so taken a
 * cell at a time every invocation runs the same instructions (no branch
 * depends on the invocation), which is what a GPU is quick at. */
float lean(float noise, float yv, float y0, float y1, float c0, float c1)
{
    float d = y0 - y1;
    float t = d != 0.0 ? clamp((yv - y1) / d, 0.0, 1.0) : 0.0;

    t = 0.5 + (t - 0.5) * clamp(abs(d) / noise, 0.0, 1.0);
    return c1 + (c0 - c1) * t;
}

/* One chroma value at a luma position: the plane's own sample where it has
 * one, else its nearest samples weighted by luma. */
float chroma_at(LumaBuf yb, ChromaBuf cb, int site, int x, int y, int ph, float yv, float luma)
{
    const int w = data.p.w, h = data.p.h, ys = data.p.y_stride, cs = data.p.c_stride;
    const int d  = ph ^ site;
    const int dx = data.p.interp != 0 ? d & 1 : 0;
    const int dy = data.p.interp != 0 ? d >> 1 : 0;
    /* the plane's nearest samples: the 4 diagonal ones, the 2 beside or
     * above and below, or (both planes on one site) the 1 of the cell */
    const int nb = (dx & dy) != 0 ? 4 : (dx | dy) != 0 ? 2 : 1;
    float ny[4], nc[4];

    if (d == 0)
        return float(cb.v[(y >> 1) * cs + (x >> 1)]);

    for (int n = 0; n < nb; n++) {
        const int ox = dx != 0 ? ((n & 1) != 0 ? -1 : 1) : 0;
        const int oy = dy != 0 ? (dx != 0 ? ((n == 1 || n == 2) ? 1 : -1)
                                          : ((n & 1) != 0 ? -1 : 1)) : 0;
        const int lx = clamp(x + ox, 0, w - 1);
        const int ly = clamp(y + oy, 0, h - 1);
        const int cx = clamp((x >> 1) + (((ph & 1) + ox) >> 1), 0, (w >> 1) - 1);
        const int cy = clamp((y >> 1) + (((ph >> 1) + oy) >> 1), 0, (h >> 1) - 1);

        ny[n] = float(yb.v[ly * ys + lx]);
        nc[n] = float(cb.v[cy * cs + cx]);
    }
    /* the CPU takes them as four whatever their number */
    if (nb == 1) {
        ny[1] = ny[0];
        nc[1] = nc[0];
    }
    if (nb <= 2) {
        ny[2] = ny[0]; ny[3] = ny[1];
        nc[2] = nc[0]; nc[3] = nc[1];
    }

    if (data.p.directed != 0)
        return (lean(data.p.noise, yv, ny[0], ny[1], nc[0], nc[1]) +
                lean(data.p.noise, yv, ny[2], ny[3], nc[2], nc[3])) * 0.5;

    for (int n = 0; n < 4; n++)
        ny[n] = max(ny[n] - data.p.luma_floor, data.p.noise);
    return luma * (nc[0] + nc[1] + nc[2] + nc[3]) / (ny[0] + ny[1] + ny[2] + ny[3]);
}

/* the pixel at x, y of the planes, which is place ph of its cell */
void pixel(LumaBuf yb, ChromaBuf cb0, ChromaBuf cb1, TableBuf tb, int x, int y, int ph)
{
    const ivec2 pos = ivec2(x - data.p.crop_x, y - data.p.crop_y);

    if (pos.x < 0 || pos.y < 0 || pos.x >= data.p.out_w || pos.y >= data.p.out_h)
        return;

    const float yv   = float(yb.v[y * data.p.y_stride + x]);
    const float luma = max(yv - data.p.luma_floor, data.p.noise);
    const float c0 = chroma_at(yb, cb0, data.p.phase[0], x, y, ph, yv, luma);
    const float c1 = chroma_at(yb, cb1, data.p.phase[1], x, y, ph, yv, luma);

    /* to linear sensor values, white balanced */
    const float t = yv + c0 * -0.5;
    float r = clamp(t + c1 *  1.5,                0.0, 4095.0);
    float g = clamp(t + c1 * -0.5,                0.0, 4095.0);
    float b = clamp((yv + c0 * 1.5) + c1 * -0.5,  0.0, 4095.0);

    r = clamp(linear(r) * data.p.gain[0] + data.p.offset[0], 0.0, data.p.top);
    g = clamp(linear(g) * data.p.gain[1] + data.p.offset[1], 0.0, data.p.top);
    b = clamp(linear(b) * data.p.gain[2] + data.p.offset[2], 0.0, data.p.top);

    develop(tb, pos, r, g, b);
}

void main(void)
{
    const int x = ((data.p.crop_x >> 1) + int(gl_GlobalInvocationID.x)) * 2;
    const int y = ((data.p.crop_y >> 1) + int(gl_GlobalInvocationID.y)) * 2;

    if (x >= data.p.crop_x + data.p.out_w || y >= data.p.crop_y + data.p.out_h)
        return;

    const uint64_t base = uint64_t(data);
    LumaBuf   yb  = LumaBuf(planes + data.p.off_y);
    ChromaBuf cb0 = ChromaBuf(planes + data.p.off_c[0]);
    ChromaBuf cb1 = ChromaBuf(planes + data.p.off_c[1]);
    TableBuf  tb  = TableBuf(base + data.p.off_table);

    pixel(yb, cb0, cb1, tb, x,     y,     0);
    pixel(yb, cb0, cb1, tb, x + 1, y,     1);
    pixel(yb, cb0, cb1, tb, x,     y + 1, 2);
    pixel(yb, cb0, cb1, tb, x + 1, y + 1, 3);
}
