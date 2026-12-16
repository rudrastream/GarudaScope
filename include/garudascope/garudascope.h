/* GarudaScope - video encoding complexity analysis
 * Copyright (C) 2026 RudraStream
 * Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
 * SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial */
/* GarudaScope public C API. See docs/api.md and docs/method.md.
 * The layout of these structures stays the same in all 1.x versions; later versions
 * use the reserved members, so initialise structures to zero ("= {0}").          */
#ifndef GARUDASCOPE_H
#define GARUDASCOPE_H

#define GSCOPE_VERSION_MAJOR 1
#define GSCOPE_VERSION_MINOR 0
#define GSCOPE_VERSION_PATCH 0

#include <stddef.h>
#include <stdint.h>

#if defined(GSCOPE_SHARED) && defined(_WIN32)
#  ifdef GSCOPE_BUILDING
#    define GSCOPE_API __declspec(dllexport)
#  else
#    define GSCOPE_API __declspec(dllimport)
#  endif
#elif defined(GSCOPE_SHARED) && defined(__GNUC__)
#  define GSCOPE_API __attribute__((visibility("default")))
#else
#  define GSCOPE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum gscope_status {
    GSCOPE_OK = 0,
    GSCOPE_AGAIN = 1,        /* no result ready yet (non-blocking pull)  */
    GSCOPE_END = 2,          /* every pushed frame has been pulled       */
    GSCOPE_ERR_ARGUMENT = -1,
    GSCOPE_ERR_MEMORY = -2,
    GSCOPE_ERR_INTERNAL = -3,
    GSCOPE_ERR_DEVICE = -4,  /* the requested device is not available        */
    GSCOPE_ERR_SIMD = -5     /* the processor lacks the requested SIMD level */
} gscope_status;

typedef enum gscope_chroma { GSCOPE_400 = 0, GSCOPE_420 = 1, GSCOPE_422 = 2, GSCOPE_444 = 3 } gscope_chroma;
/* SEMIPLANAR: U and V alternate in plane[1], as in NV12, NV16 and P010. */
typedef enum gscope_layout { GSCOPE_PLANAR = 0, GSCOPE_SEMIPLANAR = 1 } gscope_layout;
typedef enum gscope_transfer { GSCOPE_SDR = 0, GSCOPE_PQ = 1, GSCOPE_HLG = 2 } gscope_transfer;
/* AUTO uses a graphics card, through CUDA or OpenCL, when there is one and the analysis has
 * fewer than four processor threads; otherwise the CPU, which is faster then. Results are the
 * same on every device. */
typedef enum gscope_device {
    GSCOPE_DEVICE_CPU = 0,
    GSCOPE_DEVICE_CUDA = 1,
    GSCOPE_DEVICE_AUTO = 2,
    GSCOPE_DEVICE_OPENCL = 3
} gscope_device;
/* AUTO picks the fastest path for the processor. BASELINE is NEON on ARM64 and SSE2 on
 * x86-64. Results are the same on every path. */
typedef enum gscope_simd { GSCOPE_SIMD_AUTO = 0, GSCOPE_SIMD_BASELINE = 1, GSCOPE_SIMD_AVX2 = 2, GSCOPE_SIMD_AVX512 = 3 } gscope_simd;
/* Where the chroma samples of 4:2:0 sit between the rows: on every second row, as in HDR10
 * and BT.2100, or half-way between two rows, as in most other video. */
typedef enum gscope_chroma_position { GSCOPE_CHROMA_TOPLEFT = 0, GSCOPE_CHROMA_LEFT = 1 } gscope_chroma_position;
typedef enum gscope_range { GSCOPE_RANGE_LIMITED = 0, GSCOPE_RANGE_FULL = 1 } gscope_range;

typedef struct gscope_config {
    size_t struct_size;     /* set by gscope_config_init(); do not change            */
    uint32_t width, height; /* luma size, 16..16384                                */
    uint32_t bit_depth;     /* 8, 10 or 12; above 8: 16-bit little-endian samples  */
    gscope_chroma chroma;
    gscope_layout layout;   /* default: planar                                     */
    int high_bits;          /* 1 = samples sit in the upper bits of 16, as in P010 */
    gscope_transfer transfer; /* PQ and HLG enable the luminance metrics             */
    gscope_range range;       /* signal range, used by the luminance metrics         */
    uint32_t block_size;    /* 8, 16, 32 or 64 luma samples                           */
    uint32_t threads;       /* 0 = one per hardware thread, at most 4 with a GPU   */
    float quant_step;       /* reference quantiser step, 8-bit scale; default 10   */
    float coring;           /* soft threshold on coefficients, 8-bit scale; 0 = off*/
    int full_resolution;    /* 0 = analyse at half resolution (fast, default)      */
    int analyse_chroma;
    int analyse_siti;       /* ITU-T P.910 SI and TI                               */
    gscope_device device;   /* default: CPU                                        */
    int device_index;       /* which one, from 0, see gscope_device_name()         */
    gscope_simd simd;       /* default: AUTO                                       */
    gscope_chroma_position chroma_position; /* used by the luminance metrics        */
    float qp;               /* 0 = off, else 1..51: adds the encoder model for this
                             * quantiser (gscope_metrics.rate and .psnr)           */
    uint32_t reserved[14];  /* zero                                                */
} gscope_config;

typedef struct gscope_picture {
    const void *plane[3];
    ptrdiff_t stride[3];    /* bytes; negative for bottom-up pictures              */
    int64_t pts;            /* returned in gscope_metrics, not interpreted         */
    void *user;             /* the same                                            */
    /* NULL: push copies the samples, so the memory can be reused at once.
     * Otherwise the library may read them in place and calls release(user) exactly once
     * when it no longer needs them, from any thread, possibly before push returns. Not
     * called when push fails. It must not call the library.                        */
    void (*release)(void *user);
    void *reserved[4];
} gscope_picture;

typedef struct gscope_metrics {
    uint64_t frame;         /* counts pushed pictures from 0                       */
    int64_t pts;            /* from gscope_picture                                 */
    void *user;
    double spatial;         /* spatial complexity: estimated bits per luma sample,
                             * chroma included, of the full-size picture           */
    double temporal;        /* the same after motion compensation, measured on the
                             * analysis plane                                      */
    double spatial_u, spatial_v; /* of the chroma planes, per chroma sample        */
    double level, level_u, level_v; /* mean sample value, 8-bit scale              */
    double motion;          /* mean motion vector length, luma samples             */
    double novelty;         /* share of the frame not predictable, 0..1            */
    double tone_change;     /* distance between luma histograms, 0..1              */
    int shot_start;         /* 1 when this frame opens a new shot                  */
    double SI, TI;          /* 8-bit scale                                         */
    double avg_nits, peak_nits; /* PQ and HLG only, else 0                         */
    double dark_nits, bright_nits; /* 1st and 99.9th percentile                    */
    double range_stops;     /* log2(bright / dark)                                 */
    double peak_rgb_nits, avg_rgb_nits; /* of the largest of red, green and blue. Their
                             * maxima over a PQ video are MaxCLL and MaxFALL       */
    double rate;            /* with gscope_config.qp: estimated bits per luma sample,
                             * chroma included, else 0                             */
    double psnr;            /* the same for the PSNR of luma in dB, at most 100    */
    double reserved[4];
} gscope_metrics;

/* Optional per-block output. The scores are those of luma on the analysis plane. Each non-NULL array needs gscope_block_count() items,
 * in raster order. Vectors are in luma samples.                                  */
typedef struct gscope_maps {
    float *spatial;
    float *temporal;
    int16_t *mv_x;
    int16_t *mv_y;
    void *reserved[4];
} gscope_maps;

typedef struct gscope_context gscope_context;

GSCOPE_API const char *gscope_version(void);
GSCOPE_API const char *gscope_status_text(gscope_status status);
GSCOPE_API void gscope_config_init(gscope_config *config);
GSCOPE_API gscope_status gscope_open(const gscope_config *config, gscope_context **out);
GSCOPE_API void gscope_close(gscope_context *ctx);
/* Processor, operating system and architecture, for example "Apple M3 (macOS, ARM64)". */
GSCOPE_API const char *gscope_cpu(void);
/* Name of a device for gscope_config.device and device_index, "" when there is none. Valid
 * until the next call from the same thread. */
GSCOPE_API const char *gscope_device_name(gscope_device device, int index);
/* What runs the analysis, for example "CPU, AVX2" or "OpenCL, <GPU name>". */
GSCOPE_API const char *gscope_backend(const gscope_context *ctx);

GSCOPE_API size_t gscope_block_count(const gscope_context *ctx, uint32_t *columns, uint32_t *rows);

/* Pushes the next picture in display order. Blocks while the analysis queue is full.
 * One thread may push while another pulls. */
GSCOPE_API gscope_status gscope_push(gscope_context *ctx, const gscope_picture *picture);

/* Returns results in push order. With wait = 0, returns GSCOPE_AGAIN instead of
 * blocking. GSCOPE_END means that nothing is pending now; more pictures may follow.
 * maps may be NULL.                                                              */
GSCOPE_API gscope_status gscope_pull(gscope_context *ctx, int wait, gscope_metrics *metrics,
                               const gscope_maps *maps);

/* Turns a block map into QP offsets for an encoder's adaptive quantisation: detailed
 * blocks, where errors are hard to see, get a positive offset, smooth blocks a negative
 * one. The mean over the frame is 0.
 *   map       gscope_maps.spatial or .temporal
 *   unit      size of the encoder's blocks in luma samples: 8, 16, 32 or 64
 *   strength  QP steps per doubling of complexity; 1 to 1.5 is a starting point
 *   offsets   one value per unit in raster order, (width + unit - 1) / unit per row;
 *             NULL only counts
 * Returns the number of units, or 0 for invalid arguments.                       */
GSCOPE_API size_t gscope_qp_offsets(const gscope_context *ctx, const float *map, uint32_t unit, float strength,
                                    float *offsets);

#ifdef __cplusplus
}
#endif
#endif
