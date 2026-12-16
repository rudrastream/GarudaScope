// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Forward DCT-II by recursive halving (B. G. Lee, "A new algorithm to compute the
// discrete cosine transform", IEEE Trans. ASSP, 1984). Written once for single
// floats, vectors of lanes, and CUDA threads.
#pragma once

#include "portable.h"

namespace gscope {
inline namespace GSCOPE_ISA {

// Transforms v[0..N) in place to X[k] = sum_n v[n] * cos(pi * (2n + 1) * k / 2N), not
// normalised. `factors` holds 1 / (2 * cos(pi * (2n + 1) / 2N)) for n < N/2, then the
// same for N/2, N/4, ... 2: N - 1 values in all. X[0] only adds, so it is exact for
// integer input.
template <int N>
struct Dct {
    template <class V>
    GSCOPE_HD static void run(V *v, const float *factors)
    {
        constexpr int H = N / 2;
        V sum[H], diff[H];
        for (int n = 0; n < H; ++n) {
            sum[n] = v[n] + v[N - 1 - n];
            diff[n] = (v[n] - v[N - 1 - n]) * factors[n];
        }
        Dct<H>::run(sum, factors + H);
        Dct<H>::run(diff, factors + H);
        for (int k = 0; k + 1 < H; ++k) {
            v[2 * k] = sum[k];
            v[2 * k + 1] = diff[k] + diff[k + 1];
        }
        v[N - 2] = sum[H - 1];
        v[N - 1] = diff[H - 1];
    }
};

template <>
struct Dct<1> {
    template <class V>
    GSCOPE_HD static void run(V *, const float *)
    {
    }
};

} // namespace GSCOPE_ISA
} // namespace gscope
