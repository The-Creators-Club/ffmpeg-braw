/*
 * Blackmagic RAW decoder: Vulkan back end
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
 * The CPU does the part that cannot be split up, reading the coefficients
 * out of the bitstream, and writes them into memory the GPU is fed from.
 * The GPU does the rest: inverse transform, edge filter, and the conversion
 * of the sensor planes to the picture, which stays there.
 */

#include "vulkan_decode.h"
#include "hwaccel_internal.h"

#include "braw.h"
#include "libavutil/mem.h"

extern const unsigned char ff_braw_idct_comp_spv_data[];
extern const unsigned int ff_braw_idct_comp_spv_len;
extern const unsigned char ff_braw_deblock_comp_spv_data[];
extern const unsigned int ff_braw_deblock_comp_spv_len;
extern const unsigned char ff_braw_color_comp_spv_data[];
extern const unsigned int ff_braw_color_comp_spv_len;
extern const unsigned char ff_braw_rgbw_comp_spv_data[];
extern const unsigned int ff_braw_rgbw_comp_spv_len;
extern const unsigned char ff_braw_idct_half_comp_spv_data[];
extern const unsigned int ff_braw_idct_half_comp_spv_len;

const FFVulkanDecodeDescriptor ff_vk_dec_braw_desc = {
    .codec_id         = AV_CODEC_ID_BRAW,
    .queue_flags      = VK_QUEUE_COMPUTE_BIT,
};

/* Params in vulkan/braw_common.glsl */
typedef struct ColorParams {
    float lin_slope, lin_offset, lin_a, lin_b, lin_c, lin_thr;
    float luma_floor, noise;
    float gain[3], offset[3];
    float black, top;
    float m[6], md[6];
    float gc[6];
    float scale, sat;
    int32_t directed, compress, saturate, flt, interp;
    int32_t phase[2];
    int32_t w, h, y_stride, c_stride;
    int32_t crop_x, crop_y, out_w, out_h;
    int32_t mb_w, mb_h;
    int32_t fill_noise, luma_draws, chroma_draws;
    int32_t deblock[8];
    uint32_t off_table, off_noise, off_state, off_flags, off_mboff, off_coef;
    uint32_t off_y, off_c[2];
    float luma_v[8], luma_h[8], chroma_v[4], chroma_h[8];
    float grey[2];
    float half_lv[16], half_lh[16], half_cv[4], half_ch[16];
} ColorParams;

/* NoiseBuf there */
typedef struct NoiseTables {
    int32_t step[256];
    int32_t luma_byte[64], luma_amp[64];
    int32_t chroma_byte[32], chroma_amp[32];
    int32_t quant_luma[64], quant_chroma[32];
} NoiseTables;

typedef struct PushData {
    VkDeviceAddress data;
    VkDeviceAddress planes;
    VkDeviceAddress mid;
    int32_t pass;
    int32_t band_y, band_rows, out_y, out_rows;
} PushData;

/* The 12K colour passes work on the picture a band of rows at a time, so
 * that the picture in between is tens of megabytes and not half a gigabyte.
 * The second pass reads RGBW_REACH rows around its own. */
#define RGBW_BAND  256
#define RGBW_REACH 9

/* the data buffer: parameters, noise tables, output curve, then per macroblock
 * the noise generator's state, the edge filter flags and where its
 * coefficients are, then the coefficient records (see BRAWShared) */
#define NOISE_OFFSET  1024
#define TABLE_OFFSET  4096
#define STATE_OFFSET  (TABLE_OFFSET + BRAW_TABLE_SIZE * sizeof(float))

typedef struct BRAWVulkanDecodePicture {
    FFVulkanDecodePicture vp;

    FFVkBuffer *host_buf;       ///< the data buffer as the CPU writes it
    FFVkBuffer *dev_buf;        ///< its copy in GPU memory
    FFVkBuffer *planes_buf;     ///< the sensor planes, made and used on the GPU
    FFVkBuffer *mid_buf;        ///< 12K: a band of the picture between the two colour passes
    uint32_t off_flags, off_mboff, off_coef, off_c[2];
} BRAWVulkanDecodePicture;

typedef struct BRAWVulkanDecodeContext {
    FFVulkanShader idct;
    FFVulkanShader deblock;
    FFVulkanShader color;
    FFVulkanShader rgbw;
    FFVulkanShader idct_half;

    AVRefStructPool *host_pool;
    AVRefStructPool *dev_pool;
    AVRefStructPool *planes_pool;
    AVRefStructPool *mid_pool;

    VkBufferCopy *regions;
    unsigned regions_size;
} BRAWVulkanDecodeContext;

static int vk_braw_start_frame(AVCodecContext          *avctx,
                               av_unused const AVBufferRef *buffer_ref,
                               av_unused const uint8_t *buffer,
                               av_unused uint32_t       size)
{
    int err;
    FFVulkanDecodeContext *dec = avctx->internal->hwaccel_priv_data;
    FFVulkanDecodeShared *ctx = dec->shared_ctx;
    BRAWVulkanDecodeContext *bv = ctx->sd_ctx;
    BRAWShared *sh = avctx->priv_data;
    BRAWVulkanDecodePicture *pp = sh->hwaccel_picture_private;
    const BRAWPlanes *pl = &sh->planes;

    const size_t nb_mb  = (size_t)sh->mb_w * sh->mb_h;
    const size_t y_size = FFALIGN((size_t)pl->y_stride * pl->h * sizeof(uint16_t), 64);
    const size_t c_size = FFALIGN((size_t)pl->c_stride * (pl->h >> 1) * sizeof(int16_t), 64);

    pp->off_flags = STATE_OFFSET + nb_mb * 2 * sizeof(uint64_t);
    pp->off_mboff = FFALIGN(pp->off_flags + nb_mb, 4);
    pp->off_coef  = FFALIGN(pp->off_mboff + nb_mb * sizeof(uint32_t), 64);
    pp->off_c[0]  = y_size;
    pp->off_c[1]  = y_size + c_size;

    err = ff_vk_get_pooled_buffer(&ctx->s, &bv->host_pool, &pp->host_buf,
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                  NULL, pp->off_coef +
                                  (nb_mb * 193 + sh->nb_ranges) * sizeof(uint32_t),
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (err < 0)
        return err;

    err = ff_vk_get_pooled_buffer(&ctx->s, &bv->planes_pool, &pp->planes_buf,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                  NULL, y_size + 2 * c_size,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (err < 0)
        return err;

    sh->state  = (uint64_t *)(pp->host_buf->mapped_mem + STATE_OFFSET);
    sh->flags  = pp->host_buf->mapped_mem + pp->off_flags;
    sh->mb_off = (uint32_t *)(pp->host_buf->mapped_mem + pp->off_mboff);
    sh->coef   = (uint32_t *)(pp->host_buf->mapped_mem + pp->off_coef);

    return 0;
}

static int vk_braw_decode_slice(av_unused AVCodecContext *avctx,
                                av_unused const uint8_t  *data,
                                av_unused uint32_t        size)
{
    return 0;
}

static void fill_params(uint8_t *buf, const BRAWShared *sh,
                        const BRAWVulkanDecodePicture *pp)
{
    const BRAWColor *col = &sh->color;
    const BRAWPlanes *pl = &sh->planes;
    ColorParams *p  = (ColorParams *)buf;
    NoiseTables *nz = (NoiseTables *)(buf + NOISE_OFFSET);

    *p = (ColorParams) {
        .lin_slope = col->lin_slope, .lin_offset = col->lin_offset,
        .lin_a = col->lin_a, .lin_b = col->lin_b, .lin_c = col->lin_c,
        .lin_thr = col->lin_thr,
        .luma_floor = col->luma_floor, .noise = col->noise,
        .black = col->black, .top = col->max,
        .scale = col->scale, .sat = col->sat,
        .directed = col->directed, .compress = col->compress,
        .saturate = col->saturate, .flt = sh->flt,
        .interp   = col->phase[0] != col->phase[1],
        .phase    = { col->phase[0], col->phase[1] },
        .w = pl->w, .h = pl->h, .y_stride = pl->y_stride, .c_stride = pl->c_stride,
        .crop_x = sh->crop_x, .crop_y = sh->crop_y,
        .out_w = sh->frame->width, .out_h = sh->frame->height,
        .mb_w = sh->mb_w, .mb_h = sh->mb_h,
        .fill_noise = sh->fill_noise,
        .luma_draws = sh->luma_draws, .chroma_draws = sh->chroma_draws,
        .off_table = TABLE_OFFSET, .off_noise = NOISE_OFFSET,
        .off_state = STATE_OFFSET, .off_flags = pp->off_flags,
        .off_mboff = pp->off_mboff, .off_coef = pp->off_coef,
        .off_y = 0, .off_c = { pp->off_c[0], pp->off_c[1] },
    };
    memcpy(p->gain,   col->gain,   sizeof(p->gain));
    memcpy(p->offset, col->offset, sizeof(p->offset));
    memcpy(p->m,      col->m[0],   sizeof(p->m));
    memcpy(p->md,     col->m[1],   sizeof(p->md));
    memcpy(p->gc,     col->gc,     sizeof(p->gc));
    memcpy(p->luma_v,   sh->scale.luma_v,   sizeof(p->luma_v));
    memcpy(p->luma_h,   sh->scale.luma_h,   sizeof(p->luma_h));
    memcpy(p->chroma_v, sh->scale.chroma_v, sizeof(p->chroma_v));
    memcpy(p->chroma_h, sh->scale.chroma_h, sizeof(p->chroma_h));
    p->grey[0] = col->grey[0];
    p->grey[1] = col->grey[1];
    memcpy(p->half_lv, sh->scale.half_lv, sizeof(p->half_lv));
    memcpy(p->half_lh, sh->scale.half_lh, sizeof(p->half_lh));
    memcpy(p->half_cv, sh->scale.half_cv, sizeof(p->half_cv));
    memcpy(p->half_ch, sh->scale.half_ch, sizeof(p->half_ch));
    for (int i = 0; i < 4; i++) {
        p->deblock[2 * i]     = sh->deblock[i][0];
        p->deblock[2 * i + 1] = sh->deblock[i][1];
    }

    for (int i = 0; i < 256; i++)
        nz->step[i] = sh->noise_step[i];
    for (int i = 0; i < 64; i++) {
        nz->luma_byte[i] = sh->noise_luma_byte[i];
        nz->luma_amp[i]  = sh->noise_luma_amp[i];
    }
    for (int i = 0; i < 32; i++) {
        nz->chroma_byte[i] = sh->noise_chroma_byte[i];
        nz->chroma_amp[i]  = sh->noise_chroma_amp[i];
    }
    memcpy(nz->quant_luma,   sh->quant_luma,   sizeof(nz->quant_luma));
    memcpy(nz->quant_chroma, sh->quant_chroma, sizeof(nz->quant_chroma));
    memcpy(buf + TABLE_OFFSET, col->table, BRAW_TABLE_SIZE * sizeof(float));
}

/* The planes buffer is written by one pass and read by the next. */
static void planes_barrier(FFVulkanFunctions *vk, FFVkExecContext *exec, FFVkBuffer *buf)
{
    vk->CmdPipelineBarrier2(exec->buf, &(VkDependencyInfo) {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pBufferMemoryBarriers = &(VkBufferMemoryBarrier2) {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buf->buf,
            .size   = VK_WHOLE_SIZE,
        },
        .bufferMemoryBarrierCount = 1,
    });
}

static void run_pass(FFVulkanContext *s, FFVkExecContext *exec, FFVulkanShader *shd,
                     const PushData *pd, int w, int h)
{
    ff_vk_exec_bind_shader(s, exec, shd);
    ff_vk_shader_update_push_const(s, exec, shd, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(*pd), pd);
    s->vkfn.CmdDispatch(exec->buf,
                        FFALIGN(w, shd->lg_size[0]) / shd->lg_size[0],
                        FFALIGN(h, shd->lg_size[1]) / shd->lg_size[1], 1);
}

static int vk_braw_end_frame(AVCodecContext *avctx)
{
    int err;
    FFVulkanDecodeContext *dec = avctx->internal->hwaccel_priv_data;
    FFVulkanDecodeShared *ctx = dec->shared_ctx;
    FFVulkanFunctions *vk = &ctx->s.vkfn;
    BRAWVulkanDecodeContext *bv = ctx->sd_ctx;
    BRAWShared *sh = avctx->priv_data;
    BRAWVulkanDecodePicture *pp = sh->hwaccel_picture_private;
    FFVkBuffer *host_buf = pp->host_buf, *dev_buf, *planes_buf = pp->planes_buf, *mid_buf = NULL;
    AVVkFrame *vkf = (AVVkFrame *)sh->frame->data[0];
    const int mb_w = sh->mb_w, mb_h = sh->mb_h;
    PushData pd = { .planes = planes_buf->address };
    int nb_regions = 1;

    VkImageMemoryBarrier2 img_bar[8];
    int nb_img_bar = 0;

    sh->coef   = NULL;
    sh->mb_off = NULL;
    sh->state  = NULL;
    sh->flags  = NULL;

    /* GPU memory for what the CPU decoded: only as much as there is of it
     * (in steps, so that the pool's buffers settle on a size) */
    err = ff_vk_get_pooled_buffer(&ctx->s, &bv->dev_pool, &pp->dev_buf,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                  NULL, FFALIGN(pp->off_coef + (size_t)sh->coef_words *
                                                sizeof(uint32_t), 1 << 23),
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (err < 0)
        return err;
    dev_buf = pp->dev_buf;
    pd.data = dev_buf->address;

    if (sh->color.rgbw) {
        err = ff_vk_get_pooled_buffer(&ctx->s, &bv->mid_pool, &pp->mid_buf,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                      NULL, (size_t)(RGBW_BAND + 2 * RGBW_REACH) *
                                      sh->frame->width * 3 * sizeof(float),
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (err < 0)
            return err;
        mid_buf = pp->mid_buf;
        pd.mid  = mid_buf->address;
    }
    av_log(avctx, AV_LOG_DEBUG, "upload: %zu bytes, %zu of them coefficients\n",
           pp->off_coef + (size_t)sh->coef_words * sizeof(uint32_t),
           (size_t)sh->coef_words * sizeof(uint32_t));

    av_fast_malloc(&bv->regions, &bv->regions_size,
                   (sh->nb_ranges + 1) * sizeof(*bv->regions));
    if (!bv->regions)
        return AVERROR(ENOMEM);
    bv->regions[0] = (VkBufferCopy) { .size = pp->off_coef };
    for (int i = 0; i < sh->nb_ranges; i++)
        if (sh->ranges[i].size)
            bv->regions[nb_regions++] = (VkBufferCopy) {
                .srcOffset = pp->off_coef + (size_t)sh->ranges[i].src * sizeof(uint32_t),
                .dstOffset = pp->off_coef + (size_t)sh->ranges[i].dst * sizeof(uint32_t),
                .size      = (size_t)sh->ranges[i].size * sizeof(uint32_t),
            };

    av_assert0(sizeof(ColorParams) <= NOISE_OFFSET &&
               NOISE_OFFSET + sizeof(NoiseTables) <= TABLE_OFFSET);
    fill_params(host_buf->mapped_mem, sh, pp);
    if (!(host_buf->flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        err = ff_vk_flush_buffer(&ctx->s, host_buf, 0, VK_WHOLE_SIZE, 1);
        if (err < 0)
            return err;
    }

    FFVkExecContext *exec = ff_vk_exec_get(&ctx->s, &ctx->exec_pool);
    err = ff_vk_exec_start(&ctx->s, exec);
    if (err < 0)
        return err;

    RET(ff_vk_exec_add_dep_frame(&ctx->s, exec, sh->frame,
                                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));

    VkImageView views[AV_NUM_DATA_POINTERS];
    RET(ff_vk_create_imageviews(&ctx->s, exec, views, sh->frame,
                                FF_VK_REP_FLOAT));

    /* what the CPU decoded, into GPU memory */
    vk->CmdCopyBuffer(exec->buf, host_buf->buf, dev_buf->buf, nb_regions, bv->regions);

    for (int i = 0; i < 4; i++) {
        vkf->layout[i] = VK_IMAGE_LAYOUT_UNDEFINED;
        vkf->access[i] = VK_ACCESS_2_NONE;
    }
    ff_vk_frame_barrier(&ctx->s, exec, sh->frame, img_bar, &nb_img_bar,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL,
                        VK_QUEUE_FAMILY_IGNORED);

    vk->CmdPipelineBarrier2(exec->buf, &(VkDependencyInfo) {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pImageMemoryBarriers = img_bar,
        .imageMemoryBarrierCount = nb_img_bar,
        .pBufferMemoryBarriers = &(VkBufferMemoryBarrier2) {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = dev_buf->buf,
            .size   = VK_WHOLE_SIZE,
        },
        .bufferMemoryBarrierCount = 1,
    });
    nb_img_bar = 0;

    ff_vk_exec_move_dep_refstruct(&ctx->s, exec, &pp->host_buf);
    ff_vk_exec_move_dep_refstruct(&ctx->s, exec, &pp->dev_buf);
    ff_vk_exec_move_dep_refstruct(&ctx->s, exec, &pp->planes_buf);
    if (pp->mid_buf)
        ff_vk_exec_move_dep_refstruct(&ctx->s, exec, &pp->mid_buf);

    if (sh->lowres) {
        /* coefficients to half-size planes: one invocation per macroblock */
        run_pass(&ctx->s, exec, &bv->idct_half, &pd, mb_w, mb_h);
    } else {
        /* coefficients to planes: 32 invocations per macroblock */
        run_pass(&ctx->s, exec, &bv->idct, &pd, mb_w * 8, mb_h * 4);
    }
    planes_barrier(vk, exec, planes_buf);

    if (sh->deblocking) {
        pd.pass = 0;
        run_pass(&ctx->s, exec, &bv->deblock, &pd, mb_w * 16, mb_h - 1);
        planes_barrier(vk, exec, planes_buf);
        pd.pass = 1;
        run_pass(&ctx->s, exec, &bv->deblock, &pd, (mb_w - 1) * 2, mb_h * 8);
        planes_barrier(vk, exec, planes_buf);
        pd.pass = 0;
    }

    /* planes to the picture */
    FFVulkanShader *const color = sh->color.rgbw ? &bv->rgbw : &bv->color;
    ff_vk_shader_update_img_array(&ctx->s, exec, color,
                                  sh->frame, views,
                                  0, 0,
                                  VK_IMAGE_LAYOUT_GENERAL,
                                  VK_NULL_HANDLE);
    if (sh->color.rgbw) {
        const int w = sh->frame->width, h = sh->frame->height;

        for (int y0 = 0; y0 < h; y0 += RGBW_BAND) {
            const int y1 = FFMIN(y0 + RGBW_BAND, h);
            const int r0 = FFMAX(y0 - RGBW_REACH, 0), r1 = FFMIN(y1 + RGBW_REACH, h);

            pd.band_y    = r0;
            pd.band_rows = r1 - r0;
            pd.out_y     = y0;
            pd.out_rows  = y1 - y0;
            /* the band and the rows around it, from the first pixel of a 2x2 cell */
            pd.pass = 1;
            run_pass(&ctx->s, exec, color, &pd,
                     (sh->crop_x & 1) + w, ((sh->crop_y + r0) & 1) + r1 - r0);
            planes_barrier(vk, exec, mid_buf);
            /* the band's pixels */
            pd.pass = 2;
            run_pass(&ctx->s, exec, color, &pd, w, y1 - y0);
            planes_barrier(vk, exec, mid_buf);
        }
    } else {
        /* a 2x2 cell of the sensor's pattern at a time */
        run_pass(&ctx->s, exec, color, &pd,
                 ((sh->crop_x & 1) + sh->frame->width  + 1) >> 1,
                 ((sh->crop_y & 1) + sh->frame->height + 1) >> 1);
    }

    err = ff_vk_exec_submit(&ctx->s, exec);
    if (err < 0)
        return err;

    return 0;

fail:
    ff_vk_exec_discard(&ctx->s, exec);
    return err;
}

static int init_shader(FFVulkanContext *s, FFVkExecPool *pool, FFVulkanShader *shd,
                       const unsigned char *spv, unsigned int spv_len,
                       int lg_w, int lg_h, int images)
{
    int err;
    const FFVulkanDescriptorSetBinding desc_set[] = {
        { /* dst */
            .type   = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .stages = VK_SHADER_STAGE_COMPUTE_BIT,
            .elems  = 3,
        },
    };

    ff_vk_shader_load(shd, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
                      (uint32_t []) { lg_w, lg_h, 1 }, 0);
    ff_vk_shader_add_push_const(shd, 0, sizeof(PushData),
                                VK_SHADER_STAGE_COMPUTE_BIT);
    if (images)
        ff_vk_shader_add_descriptor_set(s, shd, desc_set, 1, 0);

    RET(ff_vk_shader_link(s, shd, spv, spv_len, "main"));
    RET(ff_vk_shader_register_exec(s, pool, shd));

fail:
    return err;
}

static void vk_decode_braw_uninit(FFVulkanDecodeShared *ctx)
{
    BRAWVulkanDecodeContext *bv = ctx->sd_ctx;

    ff_vk_shader_free(&ctx->s, &bv->idct);
    ff_vk_shader_free(&ctx->s, &bv->deblock);
    ff_vk_shader_free(&ctx->s, &bv->color);
    ff_vk_shader_free(&ctx->s, &bv->rgbw);
    ff_vk_shader_free(&ctx->s, &bv->idct_half);
    av_refstruct_pool_uninit(&bv->host_pool);
    av_refstruct_pool_uninit(&bv->dev_pool);
    av_refstruct_pool_uninit(&bv->planes_pool);
    av_refstruct_pool_uninit(&bv->mid_pool);
    av_freep(&bv->regions);

    av_freep(&bv);
}

static int vk_decode_braw_init(AVCodecContext *avctx)
{
    int err;
    FFVulkanDecodeContext *dec = avctx->internal->hwaccel_priv_data;

    err = ff_vk_decode_init(avctx);
    if (err < 0)
        return err;

    FFVulkanDecodeShared *ctx = dec->shared_ctx;
    BRAWVulkanDecodeContext *bv = ctx->sd_ctx = av_mallocz(sizeof(*bv));
    if (!bv)
        return AVERROR(ENOMEM);

    ctx->sd_ctx_free = &vk_decode_braw_uninit;

    err = init_shader(&ctx->s, &ctx->exec_pool, &bv->idct, ff_braw_idct_comp_spv_data,
                      ff_braw_idct_comp_spv_len, 32, 4, 0);
    if (err < 0)
        return err;
    err = init_shader(&ctx->s, &ctx->exec_pool, &bv->idct_half, ff_braw_idct_half_comp_spv_data,
                      ff_braw_idct_half_comp_spv_len, 64, 1, 0);
    if (err < 0)
        return err;
    err = init_shader(&ctx->s, &ctx->exec_pool, &bv->deblock, ff_braw_deblock_comp_spv_data,
                      ff_braw_deblock_comp_spv_len, 16, 16, 0);
    if (err < 0)
        return err;
    err = init_shader(&ctx->s, &ctx->exec_pool, &bv->color, ff_braw_color_comp_spv_data,
                      ff_braw_color_comp_spv_len, 8, 8, 1);
    if (err < 0)
        return err;
    return init_shader(&ctx->s, &ctx->exec_pool, &bv->rgbw, ff_braw_rgbw_comp_spv_data,
                       ff_braw_rgbw_comp_spv_len, 8, 8, 1);
}

static void vk_braw_free_frame_priv(AVRefStructOpaque _hwctx, void *data)
{
    AVHWDeviceContext *dev_ctx = _hwctx.nc;
    BRAWVulkanDecodePicture *pp = data;

    ff_vk_decode_free_frame(dev_ctx, &pp->vp);

    av_refstruct_unref(&pp->host_buf);
    av_refstruct_unref(&pp->dev_buf);
    av_refstruct_unref(&pp->planes_buf);
    av_refstruct_unref(&pp->mid_buf);
}

const FFHWAccel ff_braw_vulkan_hwaccel = {
    .p.name                = "braw_vulkan",
    .p.type                = AVMEDIA_TYPE_VIDEO,
    .p.id                  = AV_CODEC_ID_BRAW,
    .p.pix_fmt             = AV_PIX_FMT_VULKAN,
    .start_frame           = &vk_braw_start_frame,
    .decode_slice          = &vk_braw_decode_slice,
    .end_frame             = &vk_braw_end_frame,
    .free_frame_priv       = &vk_braw_free_frame_priv,
    .frame_priv_data_size  = sizeof(BRAWVulkanDecodePicture),
    .init                  = &vk_decode_braw_init,
    .update_thread_context = &ff_vk_update_thread_context,
    .uninit                = &ff_vk_decode_uninit,
    .frame_params          = &ff_vk_frame_params,
    .priv_data_size        = sizeof(FFVulkanDecodeContext),
    /* not HWACCEL_CAP_THREAD_SAFE: there is no frame threading, and it would
     * let a frame per thread queue up on the GPU, each with its buffers */
    .caps_internal         = HWACCEL_CAP_ASYNC_SAFE,
};
