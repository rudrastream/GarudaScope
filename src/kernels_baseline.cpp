// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#define GSCOPE_KERNELS kernels_baseline
#define GSCOPE_ISA isa_baseline
#include "cpu.h"
#if defined(GSCOPE_ARM64)
#define GSCOPE_KERNELS_LABEL "NEON"
#elif defined(GSCOPE_X86_64)
#define GSCOPE_KERNELS_LABEL "SSE2"
#else
#define GSCOPE_KERNELS_LABEL "generic"
#endif
#include "kernels_body.h"

namespace gscope {

namespace {

struct Factors {
    float n4[3], n8[7], n16[15], n32[31], n64[63];

    static void fill(float *out, int n)
    {
        const double pi = 3.14159265358979323846;
        for (; n > 1; n /= 2)
            for (int i = 0; i < n / 2; ++i)
                *out++ = static_cast<float>(0.5 / std::cos(pi * (2 * i + 1) / (2.0 * n)));
    }
    Factors()
    {
        fill(n4, 4);
        fill(n8, 8);
        fill(n16, 16);
        fill(n32, 32);
        fill(n64, 64);
    }
};

} // namespace

const float *dct_factors(int n)
{
    static const Factors factors;
    switch (n) {
    case 4: return factors.n4;
    case 8: return factors.n8;
    case 16: return factors.n16;
    case 32: return factors.n32;
    default: return factors.n64;
    }
}

CostParams cost_params(int n, float step, float coring)
{
    // An orthonormal 2-D DCT has scale 2/n, and 1/sqrt(2) less per zero frequency.
    // The quarter takes 10-bit samples to 8-bit scale.
    const double gain = 0.25 * 2.0 / n / step;
    return {static_cast<float>(gain), static_cast<float>(gain * std::sqrt(0.5)), static_cast<float>(gain * 0.5),
            coring / step, 0.25f / static_cast<float>(n * n)};
}

const Kernels *find_kernels(gscope_simd simd)
{
    const Kernels *avx2 = nullptr, *avx512 = nullptr;
    bool prefer_avx512 = false;
#if defined(GSCOPE_X86_64) && defined(GSCOPE_X86_KERNELS)
    avx2 = cpu().avx2 ? &kernels_avx2 : nullptr;
    avx512 = cpu().avx512 ? &kernels_avx512 : nullptr;
    prefer_avx512 = cpu().avx512_fast;
#endif
    switch (simd) {
    case GSCOPE_SIMD_AUTO: return prefer_avx512 ? avx512 : avx2 ? avx2 : &kernels_baseline;
    case GSCOPE_SIMD_BASELINE: return &kernels_baseline;
    case GSCOPE_SIMD_AVX2: return avx2;
    case GSCOPE_SIMD_AVX512: return avx512;
    }
    return nullptr;
}

} // namespace gscope
