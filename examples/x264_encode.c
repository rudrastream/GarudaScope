/* GarudaScope - video encoding complexity analysis
 * Copyright (C) 2026 RudraStream
 * Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
 * SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial */
/* GarudaScope as the lookahead of an encoder: x264 gets an IDR picture at every shot and
 * a QP offset for every macroblock. Input is raw 8-bit 4:2:0.
 *
 *   x264_encode <in.yuv> <width> <height> <fps> <crf> <strength> <out.264>
 *
 * strength 0 leaves out the QP offsets. x264 is under the GPL or its own commercial licence. */
#include <garudascope/garudascope.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <x264.h>

static int failed(const char *what)
{
    fprintf(stderr, "x264_encode: %s\n", what);
    return 1;
}

/* Encodes one picture, or with in = NULL one that x264 still holds. Returns 0 on success. */
static int encode(x264_t *encoder, x264_picture_t *in, FILE *out)
{
    x264_picture_t done;
    x264_nal_t *nal;
    int count;
    const int size = x264_encoder_encode(encoder, &nal, &count, in, &done);
    return size < 0 || (size > 0 && fwrite(nal[0].p_payload, 1, (size_t)size, out) != (size_t)size);
}

int main(int argc, char **argv)
{
    if (argc != 8)
        return failed("usage: x264_encode <in.yuv> <width> <height> <fps> <crf> <strength> <out.264>");
    const int width = atoi(argv[2]), height = atoi(argv[3]), fps = atoi(argv[4]);
    const float strength = (float)atof(argv[6]);
    if (width < 16 || height < 16 || width % 2 || height % 2 || fps < 1)
        return failed("bad size or frame rate");
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[7], "wb");
    if (!in || !out)
        return failed("cannot open a file");

    gscope_config config;
    gscope_config_init(&config);
    config.width = (uint32_t)width;
    config.height = (uint32_t)height;
    config.block_size = 16; /* the size of a macroblock */
    config.analyse_chroma = 0;
    gscope_context *scope;
    const gscope_status opened = gscope_open(&config, &scope);
    if (opened != GSCOPE_OK)
        return failed(gscope_status_text(opened));

    x264_param_t param;
    x264_param_default_preset(&param, "medium", NULL);
    param.i_width = width;
    param.i_height = height;
    param.i_fps_num = (uint32_t)fps;
    param.i_fps_den = 1;
    param.i_timebase_num = 1;
    param.i_timebase_den = (uint32_t)fps;
    param.i_log_level = X264_LOG_WARNING;
    param.i_scenecut_threshold = 0; /* GarudaScope finds the shots */
    param.rc.i_rc_method = X264_RC_CRF;
    param.rc.f_rf_constant = (float)atof(argv[5]);
    /* x264 uses offsets from outside only while its own adaptive quantisation is on, so turn
     * that down to almost nothing. */
    param.rc.f_aq_strength = 0.01f;
    x264_t *encoder = x264_encoder_open(&param);
    if (!encoder)
        return failed("x264 did not start");

    const size_t luma = (size_t)width * height, bytes = luma * 3 / 2;
    const size_t blocks = gscope_block_count(scope, NULL, NULL);
    float *map = malloc(blocks * sizeof *map);
    float *offsets = malloc(gscope_qp_offsets(scope, map, 16, strength, NULL) * sizeof *offsets);
    int error = !map || !offsets, more = 1, shots = 0;

    while (!error) {
        if (more) {
            /* metrics.user hands the picture back when its analysis is complete. That makes a
             * lookahead queue of our own unnecessary. */
            uint8_t *samples = malloc(bytes);
            if (!samples)
                break;
            if (fread(samples, 1, bytes, in) != bytes) {
                free(samples);
                more = 0;
            } else {
                gscope_picture picture = {0};
                picture.plane[0] = samples;
                picture.stride[0] = width;
                picture.user = samples;
                error = gscope_push(scope, &picture) != GSCOPE_OK;
            }
        }

        /* Take every result that is ready; at the end of the input, wait for the rest. */
        gscope_metrics m;
        gscope_maps maps = {0};
        maps.spatial = map;
        gscope_status status;
        while (!error && (status = gscope_pull(scope, !more, &m, &maps)) == GSCOPE_OK) {
            uint8_t *samples = m.user;
            x264_picture_t picture;
            x264_picture_init(&picture);
            picture.img.i_csp = X264_CSP_I420;
            picture.img.i_plane = 3;
            picture.img.plane[0] = samples;
            picture.img.plane[1] = samples + luma;
            picture.img.plane[2] = samples + luma * 5 / 4;
            picture.img.i_stride[0] = width;
            picture.img.i_stride[1] = picture.img.i_stride[2] = width / 2;
            picture.i_pts = (int64_t)m.frame;
            if (m.shot_start) {
                picture.i_type = X264_TYPE_IDR;
                ++shots;
            }
            if (strength > 0) {
                gscope_qp_offsets(scope, maps.spatial, 16, strength, offsets);
                picture.prop.quant_offsets = offsets;
            }
            error = encode(encoder, &picture, out); /* x264 copies the picture */
            free(samples);
        }
        if (!error && status < 0)
            error = 1;
        if (!more)
            break;
    }
    while (!error && x264_encoder_delayed_frames(encoder) > 0)
        error = encode(encoder, NULL, out);

    x264_encoder_close(encoder);
    gscope_close(scope);
    free(map);
    free(offsets);
    fclose(in);
    error |= fclose(out) != 0;
    if (error)
        return failed("encoding failed");
    printf("%d shot(s)\n", shots);
    return 0;
}
