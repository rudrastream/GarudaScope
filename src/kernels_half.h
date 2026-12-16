// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Prediction between samples. Included by kernels_body.h inside its namespaces.

inline constexpr int half_stride(int n)
{
    return n + 8;
}

// The six-tap filter of H.264 along `d`. The largest sum, 42 * 1023, does not fit 16 bits with sign,
// so 2^14 is taken off and added again after the shift.
template <int COUNT>
inline void half_row(const uint16_t *p, ptrdiff_t d, uint16_t *out)
{
    const uint16_t *const a = p - 2 * d, *const b = p - d, *const e = p + d, *const f = p + 2 * d, *const g = p + 3 * d;
    for (int x = 0; x < COUNT; ++x) {
        const auto inner = static_cast<uint16_t>(4 * (p[x] + e[x]) - (b[x] + f[x]));
        const auto sum = static_cast<int16_t>(static_cast<uint16_t>(5 * inner + a[x] + g[x] + 16 - (1 << 14)));
        const auto v = static_cast<int16_t>((sum >> 5) + (1 << 9));
        const int16_t low = v < 0 ? int16_t{0} : v;
        out[x] = static_cast<uint16_t>(low > 1023 ? int16_t{1023} : low);
    }
}

// Samples half-way between those of an N x N block. Each plane has N + 1 columns and rows that start
// half a sample to the left of, above, or diagonally before the block. Reads up to 10 samples to the
// right of it; the last columns are not used.
template <int N>
struct HalfSamples {
    static constexpr int kStride = half_stride(N), kEdge = N + 1;
    uint16_t plane[3][kEdge * kStride];

    void fill(const uint16_t *ref, ptrdiff_t stride)
    {
        uint16_t rows[(kEdge + 5) * kStride]; // half-way between columns, for rows -3 to kEdge + 1
        for (int y = 0; y < kEdge + 5; ++y)
            half_row<kStride>(ref + (y - 3) * stride - 1, 1, rows + y * kStride);
        std::memcpy(plane[0], rows + 3 * kStride, sizeof plane[0]);
        for (int y = 0; y < kEdge; ++y) {
            half_row<kStride>(ref + (y - 1) * stride, stride, plane[1] + y * kStride);
            half_row<kStride>(rows + (y + 2) * kStride, kStride, plane[2] + y * kStride);
        }
    }
    // Where the prediction for offsets of -1, 0 or 1 half samples starts; not for 0, 0.
    const uint16_t *at(int x, int y) const
    {
        const uint16_t *p = plane[x ? y ? 2 : 0 : 1];
        return p + (y > 0 ? kStride : 0) + (x > 0 ? 1 : 0);
    }
};

template <int N>
uint32_t difference_of(const uint16_t *a, ptrdiff_t as, const uint16_t *b, ptrdiff_t bs, uint32_t limit)
{
    if constexpr (N == 4)
        return mismatch_4(a, as, b, bs);
    else
        return mismatch_n<N>(a, as, b, bs, limit);
}

// Refines the vectors of a search to half a sample and rates what is left of luma.
template <int N>
void refine_n(const RefineJob &job, int from, int to)
{
    constexpr uint32_t kEnough = N * N;      // a quarter of an 8-bit level per sample
    constexpr uint32_t kPenalty = N * N / 4; // less than that is not worth a longer vector
    for (int r = from, i = from * job.columns; r < to; ++r)
        for (int c = 0; c < job.columns; ++c, ++i) {
            const Vector whole = job.vectors[i];
            const uint16_t *src = job.current + r * N * job.stride + c * N;
            const uint16_t *ref = job.previous + (r * N + whole.y) * job.stride + c * N + whole.x;
            job.refined[i] = {static_cast<int16_t>(2 * whole.x), static_cast<int16_t>(2 * whole.y)};
            job.bits[i] = job.whole_bits[i];
            if (job.whole_bits[i] == 0.0f)
                continue;
            uint32_t best = difference_of<N>(src, job.stride, ref, job.stride, kNoLimit);
            if (best <= kEnough)
                continue;
            HalfSamples<N> half;
            half.fill(ref, job.stride);
            const uint16_t *chosen = nullptr;
            for (const Vector &d : kRing) {
                if (best <= kPenalty)
                    break;
                const uint16_t *p = half.at(d.x, d.y);
                const uint32_t cost = kPenalty + difference_of<N>(src, job.stride, p, HalfSamples<N>::kStride, best - kPenalty);
                if (cost < best) {
                    best = cost;
                    chosen = p;
                    job.refined[i] = {static_cast<int16_t>(2 * whole.x + d.x), static_cast<int16_t>(2 * whole.y + d.y)};
                }
            }
            float mean;
            if (chosen)
                job.bits[i] = block_cost_n<N>(src, job.stride, chosen, HalfSamples<N>::kStride, job.cost, dct_factors(N), &mean);
        }
}

void refine(const RefineJob &job, int from, int to)
{
    switch (job.n) {
    case 4: return refine_n<4>(job, from, to);
    case 8: return refine_n<8>(job, from, to);
    case 16: return refine_n<16>(job, from, to);
    case 32: return refine_n<32>(job, from, to);
    default: return refine_n<64>(job, from, to);
    }
}
