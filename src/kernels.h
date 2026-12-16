// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Numeric kernels. kernels_body.h is compiled once per instruction set; every
// build gives bit-identical results because lane order is fixed in the source.
#pragma once
#include "cpu.h"
#include "encoder_model.h"
#include "garudascope/garudascope.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace gscope {

// Constants of the rate estimate for one block size, see cost_params().
struct CostParams {
    float gain;    // from the plain DCT of 10-bit samples to multiples of the quantiser step
    float edge;    // the same for coefficients in the first row or column
    float corner;  // the same for DC
    float dead;    // coring threshold in multiples of the step
    float level;   // from a sum of 10-bit samples to the mean in 8-bit scale
};
CostParams cost_params(int n, float step, float coring);

struct Vector {
    int16_t x, y;
};

// Result of the first search pass. `still` blocks take no part in the second.
struct FirstVector {
    Vector v;
    int32_t still;
};

// Geometry of an analysis plane as a function of the input plane.
struct PlaneShape {
    int width, height;   // input samples
    int out_w, out_h;    // analysis samples before padding
    int half;            // 1 = average 2x2
    int shift;           // to 10-bit scale: right if positive, left if negative
};

// Motion search. Planes point at sample (0, 0). Each of the two passes can be divided among
// threads by rows of blocks; the second needs the whole first one.
struct SearchJob {
    const uint16_t *current, *previous;
    ptrdiff_t stride;
    int n, columns, rows; // of the whole frame
    CostParams cost;
    FirstVector *first; // scratch, one per block
    Vector *vectors;    // results, one per block
    float *bits, *level;
};

// Refinement of these vectors to half a sample, by rows of blocks.
struct RefineJob {
    const uint16_t *current, *previous;
    ptrdiff_t stride;
    int n, columns;
    CostParams cost;
    const Vector *vectors;
    const float *whole_bits; // of the search
    Vector *refined;         // in half samples
    float *bits;
};

// Light measurement, see LightMeter.
constexpr int kLightCodes = 65536; // steps of the non-linear signal
// Histogram bins for luminance in nits: 1024 per doubling from 2^-14 to 2^14. Bin 0 holds all below.
constexpr int kLightBins = 28 * 1024 + 1;
constexpr int32_t kLightFirst = (127 - 14) << 23; // 2^-14 as the bits of a float
inline float light_bin_start(int bin)
{
    const int32_t bits = kLightFirst + ((bin - 1) << 13);
    float v;
    std::memcpy(&v, &bits, sizeof v);
    return v;
}
struct LightTables {
    const float *linear;         // kLightCodes values: signal to nits, for HLG to 1000 x scene light
    const float *gain;           // HLG: OOTF at the start of each bin of scene luminance, else null
    float luma, black, neutral;  // index = luma * Y + black + factor * (C + neutral)
    float cr_red, cb_green, cr_green, cb_blue;
    float red, green, blue;      // weights of luminance
};
struct LightRow {
    const float *luma;
    const float *cb[2], *cr[2];  // two rows to mix; null for grey
    float share[2];              // of these rows
};
struct LightSums {
    double luminance, rgb;       // rgb: the largest of red, green and blue
    float peak, peak_rgb;
};

struct Kernels {
    const char *name;
    // One row of the analysis plane, in 10-bit scale. With `b`, averages 2x2 samples
    // of rows a and b; without, converts row a. `shift` < 0 scales up.
    void (*plane_row8)(const uint8_t *a, const uint8_t *b, uint16_t *dst, int n, int shift);
    void (*plane_row16)(const uint16_t *a, const uint16_t *b, uint16_t *dst, int n, int shift);
    // Sum of absolute differences of an n x n block. May stop early once it has
    // reached `limit`; the result is then some number >= limit.
    uint32_t (*mismatch)(const uint16_t *a, ptrdiff_t as, const uint16_t *b, ptrdiff_t bs, int n, uint32_t limit);
    // Estimated bits per sample of a block, or of its difference from `ref` if that is
    // not null. `mean` receives the block mean. DC is counted only for differences.
    // Reads up to 4 samples to the right of 4x4 blocks.
    float (*block_cost)(const uint16_t *src, ptrdiff_t ss, const uint16_t *ref, ptrdiff_t rs, int n,
                        const CostParams &p, float *mean);
    void (*search)(const SearchJob &job, int pass, int from, int to); // pass 0 or 1, rows from..to-1
    // Converts samples to float and scales them.
    void (*to_float8)(const uint8_t *src, float *dst, int n, float scale);
    void (*to_float16)(const uint16_t *src, float *dst, int n, float scale);
    // Adds one row of Sobel magnitudes to sum and sum of squares.
    void (*sobel_row)(const float *up, const float *mid, const float *down, int n, double *sum, double *sq);
    void (*diff_row8)(const uint8_t *a, const uint8_t *b, int n, int64_t *sum, int64_t *sq);
    void (*diff_row16)(const uint16_t *a, const uint16_t *b, int n, int64_t *sum, int64_t *sq);
    // Input in other layouts; n samples of `bytes` bytes, 16-bit ones shifted down.
    void (*split)(const void *pairs, void *u, void *v, int n, int bytes, int shift);
    void (*shift_down)(const void *src, void *dst, int n, int shift);
    // Writes n samples to the even places and their averages between; the last one is repeated.
    void (*double_row)(const float *src, float *dst, int n);
    // Adds one row to `sums` and writes the histogram bin of every sample. Rows and `bins` are
    // rounded up to multiples of 8; `work` has room for two such rows.
    void (*light_row)(const LightRow &row, int n, const LightTables &t, float *work, uint16_t *bins, LightSums &sums);
    void (*refine)(const RefineJob &job, int from, int to);
    void (*model)(const ModelJob &job, int pass, int from, int to); // pass 0 or 1, rows from..to-1
};

extern const Kernels kernels_baseline;
extern const Kernels kernels_avx2, kernels_avx512; // x86-64 only

// The kernels for a setting, or null when this processor or build has none.
const Kernels *find_kernels(gscope_simd simd);

// The n - 1 factors that Dct<n> needs. n is 4, 8, 16, 32 or 64.
const float *dct_factors(int n);

} // namespace gscope
