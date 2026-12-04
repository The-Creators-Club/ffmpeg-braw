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

/*
 * URSA Cine 12K sensors (RGBW): color_rows_rgbw() of braw_color.c in two
 * passes over a band of the picture. Pass 1 makes every pixel of the band,
 * and 9 rows around it, into the square root picture ("mid"); pass 2 reads
 * 50 points of that around each pixel.
 *
 * A work group is GROUP x GROUP pixels. What its pixels read overlaps almost
 * entirely, so the group first fetches all of it once into shared memory:
 * the chroma samples under and around it in pass 1, its pixels of mid and
 * REACH more on every side in pass 2. The larger the group, the less of
 * that is fetched twice, and fetching is what the passes' time goes to.
 */
#define LOCAL ivec2(gl_LocalInvocationID.xy)
#define INDEX int(gl_LocalInvocationIndex)
#define GROUP 8
#define SITES (GROUP / 2 + 2)
#define REACH 9
#define WIN   (GROUP + 2 * REACH)

/* pass 1 keeps its chroma samples in the same memory, three values each as well */
shared float win[WIN * WIN * 3];
#define site_u(i) win[(i) * 3]
#define site_a(i) win[(i) * 3 + 1]
#define site_b(i) win[(i) * 3 + 2]

float under_luma(uint v)
{
    return max(data.p.noise, linear(float(v)) - data.p.black);
}

float linear_chroma(int c)
{
    const float v = abs(float(c) * 4.0) + data.p.lin_thr;
    const float l = (v * v) * data.p.lin_a + (v * data.p.lin_b + data.p.lin_c);

    return (l - data.p.black) * (c < 0 ? -0.5 : 0.5);
}

float root(float v)
{
    return sqrt(abs(v)) * (v < 0.0 ? -128.0 : 128.0);
}

float square(float v)
{
    return (v * v) * (v < 0.0 ? -1.0 / 16384.0 : 1.0 / 16384.0) + data.p.black;
}

/* pass 1. The group starts on the first pixel of a 2x2 cell of the planes. */
ivec2 first_origin()
{
    return ivec2((data.p.crop_x & ~1) + int(gl_WorkGroupID.x) * GROUP,
                 ((data.p.crop_y + band_y) & ~1) + int(gl_WorkGroupID.y) * GROUP);
}

/* a chroma sample the group's pixels take theirs from: the luma under it,
 * and both chroma values, linear */
void first_fetch(LumaBuf yb, ChromaBuf cb0, ChromaBuf cb1)
{
    const ivec2 org = first_origin();
    const int ys = data.p.y_stride, cs = data.p.c_stride;
    const int cx = clamp((org.x >> 1) - 1 + INDEX % SITES, 0, (data.p.w >> 1) - 1);
    const int cy = clamp((org.y >> 1) - 1 + INDEX / SITES, 0, (data.p.h >> 1) - 1);
    const int o  = 2 * cy * ys + 2 * cx;

    site_u(INDEX) = 0.41666666  * under_luma(yb.v[o + ys]) + 0.083333336 * under_luma(yb.v[o + ys + 1]) +
                    0.083333336 * under_luma(yb.v[o + 1])  + 0.41666666  * under_luma(yb.v[o]);
    site_a(INDEX) = linear_chroma(cb0.v[cy * cs + cx]);
    site_b(INDEX) = linear_chroma(cb1.v[cy * cs + cx]);
}

void first_pixel(LumaBuf yb, MidBuf mid)
{
    /* by pixel phase, the weights of the chroma samples below left, below
     * right, above right, above left of the pixel */
    const vec4 weight[4] = vec4[4](
        vec4(0.0625,       0.6875,      0.22916667,  0.020833334),
        vec4(0.4375,       0.3125,      0.104166664, 0.14583333),
        vec4(0.020833334,  0.22916667,  0.6875,      0.0625),
        vec4(0.14583333,   0.104166664, 0.3125,      0.4375));
    const ivec2 at  = first_origin() + LOCAL;
    const ivec2 pos = at - ivec2(data.p.crop_x, data.p.crop_y);
    const int row = pos.y - band_y;

    if (pos.x < 0 || pos.x >= data.p.out_w || row < 0 || row >= band_rows)
        return;

    const int px = at.x & 1, py = at.y & 1;
    const int al = ((LOCAL.y >> 1) + py) * SITES + (LOCAL.x >> 1) + px, bl = al + SITES;
    const vec4 w = weight[py * 2 + px];
    const float den = w.x * site_u(bl) + w.y * site_u(bl + 1) + w.z * site_u(al + 1) + w.w * site_u(al);
    const float n0  = w.x * site_a(bl) + w.y * site_a(bl + 1) + w.z * site_a(al + 1) + w.w * site_a(al);
    const float n1  = w.x * site_b(bl) + w.y * site_b(bl + 1) + w.z * site_b(al + 1) + w.w * site_b(al);
    const float yv  = linear(float(yb.v[at.y * data.p.y_stride + at.x])), t = yv - data.p.black;
    const float lw  = max(data.p.noise, t);
    /* towards grey in the last steps above black */
    const float k   = clamp(0.5 - 0.5 * clamp(t / data.p.noise, 0.0, 1.0), 0.0, 1.0);
    float c0 = lw * (n0 / den), c1 = lw * (n1 / den);

    c0 += (t * data.p.grey[0] - c0) * k;
    c1 += (t * data.p.grey[1] - c1) * k;

    float r = clamp((yv + c0 * (-2.0 / 3.0)) + c1 * ( 4.0 / 3.0), 0.0, 65535.0);
    float g = clamp((yv + c0 * (-2.0 / 3.0)) + c1 * (-2.0 / 3.0), 0.0, 65535.0);
    float b = clamp((yv + c0 * ( 4.0 / 3.0)) + c1 * (-2.0 / 3.0), 0.0, 65535.0);

    r = root(clamp(r * data.p.gain[0] + data.p.offset[0], 0.0, data.p.top) - data.p.black);
    g = root(clamp(g * data.p.gain[1] + data.p.offset[1], 0.0, data.p.top) - data.p.black);
    b = root(clamp(b * data.p.gain[2] + data.p.offset[2], 0.0, data.p.top) - data.p.black);

    const int o = (row * data.p.out_w + pos.x) * 3;
    mid.v[o]     = (r *  0.2126) + (g *  0.7152) + (b *  0.0722);
    mid.v[o + 1] = (r * -0.1146) + (g * -0.3854) + (b *  0.5);
    mid.v[o + 2] = (r *  0.5)    + (g * -0.4542) + (b * -0.0458);
}

/* pass 2: the group's pixels and REACH around them; the picture's edge repeats */
void second_fetch(MidBuf mid)
{
    const ivec2 org = ivec2(gl_WorkGroupID.xy) * GROUP + ivec2(-REACH, out_y - REACH);
    const int last = min(out_y + out_rows + REACH, data.p.out_h) - 1;

    for (int i = INDEX; i < WIN * WIN; i += GROUP * GROUP) {
        const int x = clamp(org.x + i % WIN, 0, data.p.out_w - 1);
        const int y = clamp(org.y + i / WIN, 0, last);
        const int o = ((y - band_y) * data.p.out_w + x) * 3;

        win[i * 3]     = mid.v[o];
        win[i * 3 + 1] = mid.v[o + 1];
        win[i * 3 + 2] = mid.v[o + 2];
    }
}

vec3 win_at(int i)
{
    return vec3(win[i * 3], win[i * 3 + 1], win[i * 3 + 2]);
}

void second_pixel(TableBuf tb)
{
    const int reach[5] = int[5](-9, -4, 0, 4, 9);
    /* a 5x5 Gaussian of sigma 0.4, by squared distance */
    const float blur[9] = float[9](0.8449617, 0.03712504, 0.001631161, 0.0, 3.148882e-06,
                                   1.383522e-07, 0.0, 0.0, 1.17348e-11);
    const float unit = 1.0 / 32767.0;
    const ivec2 pos = ivec2(gl_GlobalInvocationID.x, out_y + int(gl_GlobalInvocationID.y));

    if (pos.x >= data.p.out_w || int(gl_GlobalInvocationID.y) >= out_rows)
        return;

    const int at = (LOCAL.y + REACH) * WIN + LOCAL.x + REACH;
    const vec3 c = win_at(at);
    vec3 mean = vec3(0.0), dev = vec3(0.0);
    float ws = 0.0, low = 0.0;
    vec2 sum = vec2(0.0);

    /* chroma where the luma is alike, and how flat the surroundings are */
    for (int j = 0; j < 25; j++) {
        const vec3 t = win_at(at + reach[j / 5] * WIN + reach[j % 5]);
        const float wt = clamp(1.0 - abs(t.x - c.x) * 0.00122074, 0.0, 1.0);

        ws   += wt;
        sum  += t.yz * wt;
        mean += t;
    }
    mean /= 25.0;
    for (int j = 0; j < 25; j++)
        dev += abs(win_at(at + reach[j / 5] * WIN + reach[j % 5]) - mean);

    float k = clamp(dev.x * unit + dev.y * unit + dev.z * unit, 0.0, 1.0) * 1.2;
    k = 1.0 - clamp(k, 0.0, 1.0);
    const vec2 cc = c.yz + (sum / ws - c.yz) * k;

    /* unsharp mask on the luma, held back in the shadows and near the top */
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++)
            low += win[(at + dy * WIN + dx) * 3] * blur[dx * dx + dy * dy];

    const float level  = c.x * unit;
    const float amount = 34.84444 * clamp(level * 10.97643, 0.0, 1.0) * clamp(level * -8.0 + 2.0, 0.0, 1.0);
    const float yv = c.x + amount * (c.x - low);

    develop(tb, pos,
            square(yv + (cc.y * 1.5748)),
            square(yv + (cc.x * -0.1873) + (cc.y * -0.4681)),
            square(yv + (cc.x * 1.8556)));
}

void main(void)
{
    if (pass == 1) {
        if (INDEX < SITES * SITES)
            first_fetch(LumaBuf(planes + data.p.off_y), ChromaBuf(planes + data.p.off_c[0]),
                        ChromaBuf(planes + data.p.off_c[1]));
    } else {
        second_fetch(MidBuf(mid));
    }
    barrier();

    if (pass == 1)
        first_pixel(LumaBuf(planes + data.p.off_y), MidBuf(mid));
    else
        second_pixel(TableBuf(uint64_t(data) + data.p.off_table));
}
