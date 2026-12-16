/* GarudaScope - video encoding complexity analysis
 * Copyright (C) 2026 RudraStream
 * Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
 * SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial */
#include "garudascope/garudascope.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    char version[32];
    snprintf(version, sizeof version, "%d.%d.%d", GSCOPE_VERSION_MAJOR, GSCOPE_VERSION_MINOR, GSCOPE_VERSION_PATCH);
    gscope_config config;
    gscope_context *ctx;
    gscope_config_init(&config);
    config.width = config.height = 64;
    config.analyse_chroma = 0;
    if (strcmp(version, gscope_version()) || gscope_open(&config, &ctx) != GSCOPE_OK)
        return 1;
    printf("%s, %s, %s\n", version, gscope_cpu(), gscope_backend(ctx));

    unsigned char *luma = calloc(64, 64);
    gscope_picture picture = {0};
    gscope_metrics metrics;
    picture.plane[0] = luma;
    picture.stride[0] = 64;
    picture.pts = 7;
    const int ok = luma && gscope_push(ctx, &picture) == GSCOPE_OK && gscope_pull(ctx, 1, &metrics, NULL) == GSCOPE_OK
                   && metrics.pts == 7 && metrics.shot_start && gscope_pull(ctx, 1, &metrics, NULL) == GSCOPE_END;
    gscope_close(ctx);
    free(luma);
    return !ok;
}
