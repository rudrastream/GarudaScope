/*
 * Copyright (C) 2026 RudraStream
 * Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
 *
 * This file is part of FFmpeg once it has been added there with add_to_ffmpeg.py.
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
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

/**
 * @file
 * Video encoding complexity with the GarudaScope library. The pictures pass through
 * unchanged; the results go into their metadata and side data.
 */

#include <math.h>

#include <garudascope/garudascope.h>

#include "libavutil/dict.h"
#include "libavutil/fifo.h"
#include "libavutil/frame.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "avfilter.h"
#include "filters.h"
#include "version_major.h"
#include "video.h"

#define QP_FRACTION 16 ///< QP offsets are passed on in steps of 1 / QP_FRACTION
#define QP_UNIT     16 ///< block size of the QP offsets in luma samples

typedef struct GarudaScopeContext {
    const AVClass *class;
    int block;
    float quant_step;
    float coring;
    int full_res;
    int luma_only;
    int siti;
    float encode_qp;
    int transfer;
    int device;
    int gpu;
    int threads;
    int keyframes;
    float qp;

    gscope_context *scope;
    AVFifo *pending;      ///< frames that wait for their result
    int delay;            ///< how many frames may wait
    int width, height;
    int depth;
    float *map;
    float *offsets;

    uint64_t nb_frames, nb_shots;
    double sum_spatial, sum_temporal;
    double max_cll, max_fall;
} GarudaScopeContext;

#define OFFSET(x) offsetof(GarudaScopeContext, x)
#define FLAGS AV_OPT_FLAG_VIDEO_PARAM|AV_OPT_FLAG_FILTERING_PARAM

static const AVOption garudascope_options[] = {
    { "block",      "block size in luma samples: 8, 16, 32 or 64; 0 means 32, or 16 with qp", OFFSET(block), AV_OPT_TYPE_INT, {.i64 = 0}, 0, 64, FLAGS },
    { "quant_step", "quantiser step the estimate refers to",        OFFSET(quant_step), AV_OPT_TYPE_FLOAT, {.dbl = 10}, 0.5, 255, FLAGS },
    { "coring",     "ignore coefficients below this value",         OFFSET(coring),     AV_OPT_TYPE_FLOAT, {.dbl = 0}, 0, 255, FLAGS },
    { "full_res",   "analyse at full instead of half resolution",   OFFSET(full_res),   AV_OPT_TYPE_BOOL, {.i64 = 0}, 0, 1, FLAGS },
    { "luma_only",  "skip the chroma planes",                       OFFSET(luma_only),  AV_OPT_TYPE_BOOL, {.i64 = 0}, 0, 1, FLAGS },
    { "siti",       "also compute SI and TI (ITU-T P.910)",         OFFSET(siti),       AV_OPT_TYPE_BOOL, {.i64 = 0}, 0, 1, FLAGS },
    { "encode_qp",  "estimate bitrate and PSNR of an encode with this QP; 0 is off", OFFSET(encode_qp), AV_OPT_TYPE_FLOAT, {.dbl = 0}, 0, 51, FLAGS },
    { "transfer",   "transfer function; pq and hlg add luminance",  OFFSET(transfer),   AV_OPT_TYPE_INT, {.i64 = -1}, -1, GSCOPE_HLG, FLAGS, .unit = "transfer" },
        { "auto",   "from the video",  0, AV_OPT_TYPE_CONST, {.i64 = -1},         0, 0, FLAGS, .unit = "transfer" },
        { "sdr",    NULL,              0, AV_OPT_TYPE_CONST, {.i64 = GSCOPE_SDR}, 0, 0, FLAGS, .unit = "transfer" },
        { "pq",     NULL,              0, AV_OPT_TYPE_CONST, {.i64 = GSCOPE_PQ},  0, 0, FLAGS, .unit = "transfer" },
        { "hlg",    NULL,              0, AV_OPT_TYPE_CONST, {.i64 = GSCOPE_HLG}, 0, 0, FLAGS, .unit = "transfer" },
    { "device",     "where to analyse; the results are the same",   OFFSET(device),     AV_OPT_TYPE_INT, {.i64 = GSCOPE_DEVICE_CPU}, GSCOPE_DEVICE_CPU, GSCOPE_DEVICE_OPENCL, FLAGS, .unit = "device" },
        { "cpu",    NULL,                              0, AV_OPT_TYPE_CONST, {.i64 = GSCOPE_DEVICE_CPU},  0, 0, FLAGS, .unit = "device" },
        { "opencl", "OpenCL device",                   0, AV_OPT_TYPE_CONST, {.i64 = GSCOPE_DEVICE_OPENCL}, 0, 0, FLAGS, .unit = "device" },
        { "cuda",   "NVIDIA GPU",                      0, AV_OPT_TYPE_CONST, {.i64 = GSCOPE_DEVICE_CUDA}, 0, 0, FLAGS, .unit = "device" },
        { "auto",   "what is probably fastest",        0, AV_OPT_TYPE_CONST, {.i64 = GSCOPE_DEVICE_AUTO}, 0, 0, FLAGS, .unit = "device" },
    { "gpu",        "number of the device",                             OFFSET(gpu),        AV_OPT_TYPE_INT, {.i64 = 0}, 0, 255, FLAGS },
    { "workers",    "analysis threads; 0 follows the filter's thread count", OFFSET(threads), AV_OPT_TYPE_INT, {.i64 = 0}, 0, 256, FLAGS },
    { "keyframes",  "mark the first frame of each shot, and no other, as a key frame", OFFSET(keyframes), AV_OPT_TYPE_BOOL, {.i64 = 0}, 0, 1, FLAGS },
    { "qp",         "strength of QP offsets per block for the encoder; 0 turns them off", OFFSET(qp), AV_OPT_TYPE_FLOAT, {.dbl = 0}, 0, 8, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(garudascope);

static const enum AVPixelFormat pix_fmts[] = {
    AV_PIX_FMT_GRAY8,       AV_PIX_FMT_GRAY10,      AV_PIX_FMT_GRAY12,
    AV_PIX_FMT_YUV420P,     AV_PIX_FMT_YUV422P,     AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUVJ420P,    AV_PIX_FMT_YUVJ422P,    AV_PIX_FMT_YUVJ444P,
    AV_PIX_FMT_YUV420P10,   AV_PIX_FMT_YUV422P10,   AV_PIX_FMT_YUV444P10,
    AV_PIX_FMT_YUV420P12,   AV_PIX_FMT_YUV422P12,   AV_PIX_FMT_YUV444P12,
    AV_PIX_FMT_NV12,        AV_PIX_FMT_NV16,        AV_PIX_FMT_NV24,
    AV_PIX_FMT_P010,        AV_PIX_FMT_P210,        AV_PIX_FMT_P410,
    AV_PIX_FMT_P012,        AV_PIX_FMT_P212,        AV_PIX_FMT_P412,
    AV_PIX_FMT_NONE
};

static int library_error(AVFilterContext *ctx, gscope_status status)
{
    av_log(ctx, AV_LOG_ERROR, "GarudaScope: %s\n", gscope_status_text(status));
    switch (status) {
    case GSCOPE_ERR_ARGUMENT: return AVERROR(EINVAL);
    case GSCOPE_ERR_MEMORY:   return AVERROR(ENOMEM);
    case GSCOPE_ERR_DEVICE:   return AVERROR(ENODEV);
    default:                  return AVERROR_EXTERNAL;
    }
}

static av_cold int init(AVFilterContext *ctx)
{
    GarudaScopeContext *s = ctx->priv;

    if (!s->block)
        s->block = s->qp > 0 ? QP_UNIT : 32;
    if (s->block != 8 && s->block != 16 && s->block != 32 && s->block != 64) {
        av_log(ctx, AV_LOG_ERROR, "The block size must be 8, 16, 32 or 64.\n");
        return AVERROR(EINVAL);
    }
    s->pending = av_fifo_alloc2(8, sizeof(AVFrame *), AV_FIFO_FLAG_AUTO_GROW);
    return s->pending ? 0 : AVERROR(ENOMEM);
}

static void close_scope(GarudaScopeContext *s)
{
    AVFrame *frame;

    gscope_close(s->scope);
    s->scope = NULL;
    while (s->pending && av_fifo_read(s->pending, &frame, 1) >= 0)
        av_frame_free(&frame);
    av_freep(&s->map);
    av_freep(&s->offsets);
}

static av_cold void uninit(AVFilterContext *ctx)
{
    GarudaScopeContext *s = ctx->priv;

    close_scope(s);
    av_fifo_freep2(&s->pending);
    if (s->nb_frames)
        av_log(ctx, AV_LOG_INFO, "frames:%"PRIu64" shots:%"PRIu64" mean spatial:%f mean temporal:%f\n",
               s->nb_frames, s->nb_shots, s->sum_spatial / s->nb_frames, s->sum_temporal / s->nb_frames);
    if (s->transfer == GSCOPE_PQ && s->max_cll > 0)
        av_log(ctx, AV_LOG_INFO, "MaxCLL:%.0f MaxFALL:%.0f nits\n", s->max_cll, s->max_fall);
}

/* Waits for the first frame, because only frames reliably tell range and transfer function. */
static int open_scope(AVFilterContext *ctx, const AVFrame *frame)
{
    GarudaScopeContext *s = ctx->priv;
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(frame->format);
    gscope_status status;
    gscope_config config;

    gscope_config_init(&config);
    config.width           = s->width  = frame->width;
    config.height          = s->height = frame->height;
    config.bit_depth       = s->depth  = desc->comp[0].depth;
    config.chroma          = desc->nb_components < 3 ? GSCOPE_400 :
                             desc->log2_chroma_h     ? GSCOPE_420 :
                             desc->log2_chroma_w     ? GSCOPE_422 : GSCOPE_444;
    config.layout          = av_pix_fmt_count_planes(frame->format) == 2 ? GSCOPE_SEMIPLANAR : GSCOPE_PLANAR;
    config.high_bits       = desc->comp[0].shift > 0;
    config.range           = frame->color_range == AVCOL_RANGE_JPEG ||
                             frame->format == AV_PIX_FMT_YUVJ420P ||
                             frame->format == AV_PIX_FMT_YUVJ422P ||
                             frame->format == AV_PIX_FMT_YUVJ444P ? GSCOPE_RANGE_FULL : GSCOPE_RANGE_LIMITED;
    config.transfer        = s->transfer >= 0                           ? s->transfer :
                             frame->color_trc == AVCOL_TRC_SMPTE2084    ? GSCOPE_PQ :
                             frame->color_trc == AVCOL_TRC_ARIB_STD_B67 ? GSCOPE_HLG : GSCOPE_SDR;
    s->transfer            = config.transfer;
    if (config.transfer != GSCOPE_SDR && frame->colorspace != AVCOL_SPC_BT2020_NCL &&
        frame->colorspace != AVCOL_SPC_UNSPECIFIED)
        av_log(ctx, AV_LOG_WARNING, "The luminance is computed for bt2020nc, but the video has the matrix %s\n",
               av_color_space_name(frame->colorspace));
    config.chroma_position = frame->chroma_location == AVCHROMA_LOC_LEFT ? GSCOPE_CHROMA_LEFT : GSCOPE_CHROMA_TOPLEFT;
    config.block_size      = s->block;
    config.quant_step      = s->quant_step;
    config.coring          = s->coring;
    config.full_resolution = s->full_res;
    config.analyse_chroma  = !s->luma_only;
    config.analyse_siti    = s->siti;
    config.qp              = s->encode_qp > 0 ? FFMAX(s->encode_qp, 1) : 0;
    config.device          = s->device;
    config.device_index    = s->gpu;
    config.threads         = s->threads ? s->threads : FFMIN(ff_filter_get_nb_threads(ctx), 256);
    s->luma_only          |= config.chroma == GSCOPE_400;
    s->delay               = config.threads;

    status = gscope_open(&config, &s->scope);
    if (status != GSCOPE_OK)
        return library_error(ctx, status);
    av_log(ctx, AV_LOG_VERBOSE, "GarudaScope %s, %s, %u threads\n",
           gscope_version(), gscope_backend(s->scope), config.threads);

    if (s->qp > 0) {
        s->map = av_calloc(gscope_block_count(s->scope, NULL, NULL), sizeof(*s->map));
        if (!s->map)
            return AVERROR(ENOMEM);
        s->offsets = av_calloc(gscope_qp_offsets(s->scope, s->map, QP_UNIT, s->qp, NULL), sizeof(*s->offsets));
        if (!s->offsets)
            return AVERROR(ENOMEM);
    }
    return 0;
}

/* Called from a thread of the library. */
static void release_frame(void *user)
{
    AVFrame *frame = user;

    av_frame_free(&frame);
}

/* Starts the analysis of a frame and takes ownership of it. */
static int push_frame(AVFilterContext *ctx, AVFrame *frame)
{
    GarudaScopeContext *s = ctx->priv;
    gscope_picture picture = { { NULL } };
    gscope_status status;
    int ret;

    if (!s->scope && (ret = open_scope(ctx, frame)) < 0)
        goto fail;
    if (frame->width != s->width || frame->height != s->height) {
        av_log(ctx, AV_LOG_ERROR, "The frame size must not change.\n");
        ret = AVERROR(EINVAL);
        goto fail;
    }

    for (int i = 0; i < 3; i++) {
        picture.plane[i]  = frame->data[i];
        picture.stride[i] = frame->linesize[i];
    }
    /* The library reads the samples through its own reference. */
    picture.user    = av_frame_clone(frame);
    picture.release = release_frame;
    if (!picture.user) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }
    if ((ret = av_fifo_write(s->pending, &frame, 1)) < 0) {
        release_frame(picture.user);
        goto fail;
    }
    status = gscope_push(s->scope, &picture);
    if (status != GSCOPE_OK) { /* the frame stays in the queue, which uninit() empties */
        release_frame(picture.user);
        return library_error(ctx, status);
    }
    return 0;

fail:
    av_frame_free(&frame);
    return ret;
}

/* Adds one region per run of blocks with the same offset. Regions that are already there
 * come first in the list, so they keep priority. */
static int add_regions(GarudaScopeContext *s, AVFrame *frame)
{
    const int columns = (s->width + QP_UNIT - 1) / QP_UNIT, rows = (s->height + QP_UNIT - 1) / QP_UNIT;
    const int range = 51 + 6 * (s->depth - 8); /* what encoders take as the full QP range */
    const AVFrameSideData *old = av_frame_get_side_data(frame, AV_FRAME_DATA_REGIONS_OF_INTEREST);
    AVRegionOfInterest *regions;
    AVBufferRef *buffer;
    size_t count = 0;

    if (old && old->size >= sizeof(*regions) &&
        ((const AVRegionOfInterest *)old->data)->self_size == sizeof(*regions))
        count = old->size / sizeof(*regions);
    buffer = av_buffer_alloc((count + columns * (size_t)rows) * sizeof(*regions));
    if (!buffer)
        return AVERROR(ENOMEM);
    regions = (AVRegionOfInterest *)buffer->data;
    if (count)
        memcpy(regions, old->data, count * sizeof(*regions));

    gscope_qp_offsets(s->scope, s->map, QP_UNIT, s->qp, s->offsets);
    for (int y = 0; y < rows; y++) {
        const float *line = s->offsets + y * columns;
        for (int x = 0, end; x < columns; x = end) {
            const int offset = lrintf(line[x] * QP_FRACTION);
            for (end = x + 1; end < columns && lrintf(line[end] * QP_FRACTION) == offset; end++)
                ;
            regions[count++] = (AVRegionOfInterest) {
                .self_size = sizeof(*regions),
                .top       = y * QP_UNIT,
                .bottom    = FFMIN((y + 1) * QP_UNIT, s->height),
                .left      = x * QP_UNIT,
                .right     = FFMIN(end * QP_UNIT, s->width),
                .qoffset   = { av_clip(offset, -range * QP_FRACTION, range * QP_FRACTION), range * QP_FRACTION },
            };
        }
    }

    buffer->size = count * sizeof(*regions);
    av_frame_remove_side_data(frame, AV_FRAME_DATA_REGIONS_OF_INTEREST);
    if (!av_frame_new_side_data_from_buf(frame, AV_FRAME_DATA_REGIONS_OF_INTEREST, buffer)) {
        av_buffer_unref(&buffer);
        return AVERROR(ENOMEM);
    }
    return 0;
}

static int set_value(AVFrame *frame, const char *name, double value)
{
    char key[64], text[32];

    snprintf(key, sizeof(key), "lavfi.garudascope.%s", name);
    snprintf(text, sizeof(text), "%.6g", value);
    return av_dict_set(&frame->metadata, key, text, 0);
}

/* Waits for the oldest result and sends its frame on. */
static int send_frame(AVFilterContext *ctx)
{
    GarudaScopeContext *s = ctx->priv;
    gscope_maps maps = { NULL };
    gscope_metrics m;
    gscope_status status;
    AVFrame *frame;
    int ret;

    maps.spatial = s->map;
    status = gscope_pull(s->scope, 1, &m, &maps);
    if (status != GSCOPE_OK)
        return library_error(ctx, status);
    av_fifo_read(s->pending, &frame, 1);

#define SET(name, value) if ((ret = set_value(frame, name, value)) < 0) goto fail
    SET("spatial",     m.spatial);
    SET("temporal",    m.temporal);
    SET("level",       m.level);
    SET("motion",      m.motion);
    SET("novelty",     m.novelty);
    SET("tone_change", m.tone_change);
    SET("shot_start",  m.shot_start);
    if (!s->luma_only) {
        SET("spatial_u", m.spatial_u);
        SET("spatial_v", m.spatial_v);
        SET("level_u",   m.level_u);
        SET("level_v",   m.level_v);
    }
    if (s->siti) {
        SET("SI", m.SI);
        SET("TI", m.TI);
    }
    if (s->encode_qp > 0) {
        SET("rate", m.rate);
        SET("psnr", m.psnr);
    }
    if (s->transfer != GSCOPE_SDR) {
        SET("avg_nits",    m.avg_nits);
        SET("peak_nits",   m.peak_nits);
        SET("dark_nits",   m.dark_nits);
        SET("bright_nits", m.bright_nits);
        SET("range_stops", m.range_stops);
        if (m.peak_rgb_nits > 0 || !s->luma_only) {
            SET("peak_rgb_nits", m.peak_rgb_nits);
            SET("avg_rgb_nits",  m.avg_rgb_nits);
        }
        s->max_cll  = FFMAX(s->max_cll,  m.peak_rgb_nits);
        s->max_fall = FFMAX(s->max_fall, m.avg_rgb_nits);
    }

    if (s->keyframes) {
        /* The flag serves -force_key_frames source, the type encoders used directly. */
        frame->flags     = m.shot_start ? frame->flags | AV_FRAME_FLAG_KEY : frame->flags & ~AV_FRAME_FLAG_KEY;
        frame->pict_type = m.shot_start ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
    }
    if (s->qp > 0 && (ret = add_regions(s, frame)) < 0)
        goto fail;

    s->nb_frames++;
    s->nb_shots     += m.shot_start;
    s->sum_spatial  += m.spatial;
    s->sum_temporal += m.temporal;
    return ff_filter_frame(ctx->outputs[0], frame);

fail:
    av_frame_free(&frame);
    return ret;
}

static int activate(AVFilterContext *ctx)
{
    AVFilterLink *inlink = ctx->inputs[0], *outlink = ctx->outputs[0];
    GarudaScopeContext *s = ctx->priv;
    AVFrame *frame;
    int64_t pts;
    int ret, status;

    FF_FILTER_FORWARD_STATUS_BACK(outlink, inlink);

    while ((ret = ff_inlink_consume_frame(inlink, &frame)) > 0) {
        if ((ret = push_frame(ctx, frame)) < 0)
            return ret;
        if (av_fifo_can_read(s->pending) > s->delay)
            return send_frame(ctx);
    }
    if (ret < 0)
        return ret;

    if (ff_inlink_acknowledge_status(inlink, &status, &pts)) {
        while (av_fifo_can_read(s->pending))
            if ((ret = send_frame(ctx)) < 0)
                return ret;
        ff_outlink_set_status(outlink, status, pts);
        return 0;
    }

    FF_FILTER_FORWARD_WANTED(outlink, inlink);
    return FFERROR_NOT_READY;
}

static const AVFilterPad garudascope_inputs[] = {
    {
        .name = "default",
        .type = AVMEDIA_TYPE_VIDEO,
    },
};

#define DESCRIPTION "Measure video encoding complexity and find shots with GarudaScope."

#if LIBAVFILTER_VERSION_MAJOR >= 11
const FFFilter ff_vf_garudascope = {
    .p.name        = "garudascope",
    .p.description = NULL_IF_CONFIG_SMALL(DESCRIPTION),
    .p.priv_class  = &garudascope_class,
    .p.flags       = AVFILTER_FLAG_METADATA_ONLY,
#else
const AVFilter ff_vf_garudascope = {
    .name          = "garudascope",
    .description   = NULL_IF_CONFIG_SMALL(DESCRIPTION),
    .priv_class    = &garudascope_class,
    .flags         = AVFILTER_FLAG_METADATA_ONLY,
#endif
    .priv_size     = sizeof(GarudaScopeContext),
    .init          = init,
    .uninit        = uninit,
    .activate      = activate,
    FILTER_PIXFMTS_ARRAY(pix_fmts),
    FILTER_INPUTS(garudascope_inputs),
    FILTER_OUTPUTS(ff_video_default_filterpad),
};
