// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Included by kernels_baseline.cpp, kernels_avx2.cpp and kernels_avx512.cpp, which define
// GSCOPE_KERNELS (object name) and GSCOPE_KERNELS_LABEL.
#include "block_math.h"
#include "dct.h"
#include "kernels.h"
#include "samples.h"
#include "vec8.h"

#include <cmath>
#include <cstring>
#include <type_traits>

namespace gscope {
namespace {

template <class T>
void plane_row(const T *a, const T *b, uint16_t *dst, int n, int shift)
{
    constexpr int W = WideSamples::kWidth;
    int i = 0;
    if (b) {
        for (; i + W <= n; i += W)
            (WideSamples::pairs(a + 2 * i) + WideSamples::pairs(b + 2 * i)).rounded_shift(shift).store(dst + i);
        const int bias = shift > 0 ? 1 << (shift - 1) : 0;
        for (; i < n; ++i)
            dst[i] = static_cast<uint16_t>((a[2 * i] + a[2 * i + 1] + b[2 * i] + b[2 * i + 1] + bias) >> shift);
    } else if (shift >= 0) {
        for (; i + W <= n; i += W)
            WideSamples::load(a + i).rounded_shift(shift).store(dst + i);
        const int bias = shift > 0 ? 1 << (shift - 1) : 0;
        for (; i < n; ++i)
            dst[i] = static_cast<uint16_t>((a[i] + bias) >> shift);
    } else {
        for (; i < n; ++i)
            dst[i] = static_cast<uint16_t>(a[i] << -shift);
    }
}

// 32 vectors of 10-bit differences fit 16-bit lanes: eight rows, or four rows of the widest
// blocks with the narrowest vectors.
template <int N>
uint32_t mismatch_n(const uint16_t *a, ptrdiff_t as, const uint16_t *b, ptrdiff_t bs, uint32_t limit)
{
    using Lanes = RowSamples<N>;
    constexpr int kRows = N / Lanes::kWidth > 4 ? 4 : 8;
    uint32_t total = 0;
    for (int y = 0; y < N; y += kRows) {
        Lanes acc = Lanes::zero();
        for (int r = 0; r < kRows; ++r, a += as, b += bs)
            for (int x = 0; x < N; x += Lanes::kWidth)
                acc = acc + Lanes::distance(Lanes::load(a + x), Lanes::load(b + x));
        total += static_cast<uint32_t>(acc.sum());
        if (total >= limit)
            break;
    }
    return total;
}

uint32_t mismatch_4(const uint16_t *a, ptrdiff_t as, const uint16_t *b, ptrdiff_t bs)
{
    const Samples8 top = Samples8::distance(Samples8::load_rows(a, a + as), Samples8::load_rows(b, b + bs));
    const Samples8 bottom = Samples8::distance(Samples8::load_rows(a + 2 * as, a + 3 * as), Samples8::load_rows(b + 2 * bs, b + 3 * bs));
    return static_cast<uint32_t>((top + bottom).sum());
}

uint32_t mismatch(const uint16_t *a, ptrdiff_t as, const uint16_t *b, ptrdiff_t bs, int n, uint32_t limit)
{
    switch (n) {
    case 4: return mismatch_4(a, as, b, bs);
    case 8: return mismatch_n<8>(a, as, b, bs, limit);
    case 16: return mismatch_n<16>(a, as, b, bs, limit);
    case 32: return mismatch_n<32>(a, as, b, bs, limit);
    default: return mismatch_n<64>(a, as, b, bs, limit);
    }
}

// log2 for v >= 1. Exact at powers of two, error below 0.001 elsewhere.
template <class V>
V fast_log2(V v)
{
    V e, m;
    v.split(e, m);
    m = m - V::all(1.0f);
    return e + m * (V::all(1.4228654f) + m * (V::all(-0.5820855f) + m * V::all(0.1592201f)));
}

template <int N, class V>
void load_columns(V *v, const uint16_t *src, ptrdiff_t ss, const uint16_t *ref, ptrdiff_t rs)
{
    for (int y = 0; y < N; ++y)
        v[y] = ref ? V::difference(src + y * ss, ref + y * rs) : V::load(src + y * ss);
}

// Rate of a coefficient c at step q: 0.5 * log2(1 + (c / q)^2) bits, here without the
// 0.5. Four factors are multiplied before each logarithm; the largest product is below
// 2^113. `top` scales the first row of coefficients, `gain` the others.
template <int N, class V>
V column_bits(const V *v, V top, V gain, float coring)
{
    const V one = V::all(1.0f), dead = V::all(coring);
    V bits = V::all(0.0f);
    for (int k = 0; k < N; k += 4) {
        V product = one;
        for (int i = k; i < k + 4; ++i) {
            const V a = (v[i].magnitude() * (i ? gain : top) - dead).positive();
            product = product * (one + a * a);
        }
        bits = bits + fast_log2(product);
    }
    return bits;
}

template <int N>
float block_cost_n(const uint16_t *src, ptrdiff_t ss, const uint16_t *ref, ptrdiff_t rs, const CostParams &p, const float *factors,
                   float *mean)
{
    using V = std::conditional_t<(N >= WideVec::kLanes), WideVec, Vec8>;
    constexpr int kLanes = V::kLanes;
    // Scales for the columns that hold horizontal frequency 0.
    const float dc = ref ? p.corner : 0.0f;
    float top0[kLanes], gain0[kLanes], lanes[kLanes], sum = 0.0f;
    V::all(p.edge).store(top0);
    V::all(p.gain).store(gain0);
    top0[0] = dc;
    gain0[0] = p.edge;

    if constexpr (N == 4) {
        V v[4];
        load_columns<4, V>(v, src, ss, ref, rs);
        Dct<4>::run(v, factors);
        transpose4(v);
        Dct<4>::run(v, factors);
        v[0].store(lanes);
        *mean = lanes[0] * p.level;
        column_bits<4, V>(v, V::load(top0), V::load(gain0), p.dead).store(lanes);
        for (int j = 0; j < 4; ++j)
            sum += lanes[j];
    } else {
        float turned[N * N];
        for (int x = 0; x < N; x += kLanes) {
            V v[N];
            load_columns<N, V>(v, src + x, ss, ref ? ref + x : nullptr, rs);
            Dct<N>::run(v, factors);
            for (int k = 0; k < N; k += kLanes)
                store_transposed(v + k, turned + x * N + k, N);
        }
        for (int x = 0; x < N; x += kLanes) {
            V v[N];
            for (int y = 0; y < N; ++y)
                v[y] = V::load(turned + y * N + x);
            Dct<N>::run(v, factors);
            if (x == 0) {
                v[0].store(lanes);
                *mean = lanes[0] * p.level;
                column_bits<N, V>(v, V::load(top0), V::load(gain0), p.dead).store(lanes);
            } else {
                column_bits<N, V>(v, V::all(p.edge), V::all(p.gain), p.dead).store(lanes);
            }
            for (float bits : lanes)
                sum += bits;
        }
    }
    return 0.5f * sum / static_cast<float>(N * N);
}

float block_cost(const uint16_t *src, ptrdiff_t ss, const uint16_t *ref, ptrdiff_t rs, int n, const CostParams &p, float *mean)
{
    switch (n) {
    case 4: return block_cost_n<4>(src, ss, ref, rs, p, dct_factors(n), mean);
    case 8: return block_cost_n<8>(src, ss, ref, rs, p, dct_factors(n), mean);
    case 16: return block_cost_n<16>(src, ss, ref, rs, p, dct_factors(n), mean);
    case 32: return block_cost_n<32>(src, ss, ref, rs, p, dct_factors(n), mean);
    default: return block_cost_n<64>(src, ss, ref, rs, p, dct_factors(n), mean);
    }
}

// ---------------------------------------------------------------------------
// Motion search in two passes. No block waits for another inside a pass, so a GPU
// can run all blocks at once. The rules are in block_math.h.

// ring() as a table.
constexpr Vector kRing[8] = {{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}};
constexpr uint32_t kNoLimit = 0xffffffffu;

template <int N>
struct Candidate {
    uint32_t cost;
    int x, y;

    static uint32_t compare(const uint16_t *src, const uint16_t *ref, ptrdiff_t stride, int x, int y, uint32_t limit)
    {
        const uint16_t *b = ref + y * stride + x;
        if constexpr (N == 4)
            return mismatch_4(src, stride, b, stride);
        else
            return mismatch_n<N>(src, stride, b, stride, limit);
    }

    // Moves to (vx, vy) when that costs less; stops comparing once it cannot.
    void offer(const uint16_t *src, const uint16_t *ref, ptrdiff_t stride, int vx, int vy, uint32_t penalty)
    {
        if (penalty >= cost)
            return;
        const uint32_t total = compare(src, ref, stride, vx, vy, cost - penalty) + penalty;
        if (total < cost) {
            cost = total;
            x = vx;
            y = vy;
        }
    }
};

template <int N>
void search_n(const SearchJob &job, int pass, int from, int to)
{
    const ptrdiff_t stride = job.stride;
    const uint32_t still = kStillPerSample * N * N;
    const float *factors = dct_factors(N);

    for (int r = from, i = from * job.columns; pass == 0 && r < to; ++r)
        for (int c = 0; c < job.columns; ++c, ++i) {
            const uint16_t *src = job.current + r * N * stride + c * N, *ref = job.previous + r * N * stride + c * N;
            Candidate<N> best{Candidate<N>::compare(src, ref, stride, 0, 0, kNoLimit), 0, 0};
            job.bits[i] = best.cost ? 1.0f : 0.0f; // 0 marks a block that has nothing left to code
            const bool moves = best.cost > still;
            for (int step = kFirstStep; moves && step; step >>= 1) {
                const int x = best.x, y = best.y;
                for (const Vector &d : kRing) {
                    const int vx = x + d.x * step, vy = y + d.y * step;
                    if (in_range(vx, vy))
                        best.offer(src, ref, stride, vx, vy, first_penalty(vx, vy));
                }
            }
            job.first[i] = {{static_cast<int16_t>(best.x), static_cast<int16_t>(best.y)}, !moves};
        }

    for (int r = from, i = from * job.columns; pass == 1 && r < to; ++r)
        for (int c = 0; c < job.columns; ++c, ++i) {
            const uint16_t *src = job.current + r * N * stride + c * N, *ref = job.previous + r * N * stride + c * N;
            const FirstVector first = job.first[i];
            Vector v = first.v;
            if (job.bits[i] == 0.0f) {
                job.vectors[i] = v;
                job.level[i] = 0.0f;
                continue;
            }
            if (!first.still) {
                const Neighbours around = neighbours(job.first, c, r, job.columns, job.rows);
                bool differs = false;
                for (int k = 0; k < 4; ++k)
                    differs |= around.present[k] && (around.v[k].x != v.x || around.v[k].y != v.y);
                if (differs) {
                    Candidate<N> best{Candidate<N>::compare(src, ref, stride, v.x, v.y, kNoLimit)
                                          + second_penalty(v.x, v.y, around), v.x, v.y};
                    for (int k = 0; k < 4; ++k) {
                        const Vector w = around.v[k];
                        if (around.present[k] && (w.x != best.x || w.y != best.y))
                            best.offer(src, ref, stride, w.x, w.y, second_penalty(w.x, w.y, around));
                    }
                    if (best.x != v.x || best.y != v.y) {
                        const int x = best.x, y = best.y;
                        for (const Vector &d : kRing)
                            if (in_range(x + d.x, y + d.y))
                                best.offer(src, ref, stride, x + d.x, y + d.y, second_penalty(x + d.x, y + d.y, around));
                    }
                    v = {static_cast<int16_t>(best.x), static_cast<int16_t>(best.y)};
                }
            }
            job.vectors[i] = v;
            job.bits[i] = block_cost_n<N>(src, stride, ref + v.y * stride + v.x, stride, job.cost, factors,
                                          &job.level[i]);
        }
}

void search(const SearchJob &job, int pass, int from, int to)
{
    switch (job.n) {
    case 4: return search_n<4>(job, pass, from, to);
    case 8: return search_n<8>(job, pass, from, to);
    case 16: return search_n<16>(job, pass, from, to);
    case 32: return search_n<32>(job, pass, from, to);
    default: return search_n<64>(job, pass, from, to);
    }
}

template <class T>
void to_float(const T *src, float *dst, int n, float scale)
{
    constexpr int W = WideVec::kLanes;
    const WideVec factor = WideVec::all(scale);
    int i = 0;
    for (; i + W <= n; i += W)
        (WideVec::load(src + i) * factor).store(dst + i);
    for (; i < n; ++i)
        dst[i] = static_cast<float>(src[i]) * scale;
}

// Eight lanes on every target, because the order of the additions shapes the result.
void sobel_row(const float *up, const float *mid, const float *down, int n, double *sum, double *sq)
{
    constexpr int kLanes = Vec8::kLanes;
    Vec8 total = Vec8::all(0.0f), squares = total;
    const auto add = [&](const float *u, const float *m, const float *d) {
        const Vec8 u0 = Vec8::load(u), u2 = Vec8::load(u + 2), d0 = Vec8::load(d), d2 = Vec8::load(d + 2);
        const Vec8 gx = (u2 - u0) + (Vec8::load(m + 2) - Vec8::load(m)) * 2.0f + (d2 - d0);
        const Vec8 gy = (d0 - u0) + (Vec8::load(d + 1) - Vec8::load(u + 1)) * 2.0f + (d2 - u2);
        const Vec8 energy = gx * gx + gy * gy;
        total = total + energy.root();
        squares = squares + energy;
    };
    int x = 0;
    for (; x + kLanes <= n; x += kLanes)
        add(up + x, mid + x, down + x);
    for (; x < n; ++x) {
        const float gx = (up[x + 2] - up[x]) + (mid[x + 2] - mid[x]) * 2.0f + (down[x + 2] - down[x]);
        const float gy = (down[x] - up[x]) + (down[x + 1] - up[x + 1]) * 2.0f + (down[x + 2] - up[x + 2]);
        const float energy = gx * gx + gy * gy;
        *sum += std::sqrt(static_cast<double>(energy));
        *sq += energy;
    }
    float lanes[kLanes];
    total.store(lanes);
    for (float v : lanes)
        *sum += v;
    squares.store(lanes);
    for (float v : lanes)
        *sq += v;
}

template <class T>
void diff_row(const T *a, const T *b, int n, int64_t *sum, int64_t *sq)
{
    constexpr int W = WideSamples::kWidth;
    constexpr int kRun = 128; // samples whose squares of 12-bit differences fit the lanes
    int i = 0;
    while (i + W <= n) {
        WideSamples::Sums sums = WideSamples::no_sums(), squares = sums;
        for (const int end = i + kRun; i + W <= n && i < end; i += W) {
            const WideSamples d = WideSamples::load(a + i) - WideSamples::load(b + i);
            sums = d.add_products(sums, WideSamples::ones());
            squares = d.add_products(squares, d);
        }
        *sum += WideSamples::reduce(sums);
        *sq += static_cast<uint32_t>(WideSamples::reduce(squares));
    }
    for (; i < n; ++i) {
        const int d = static_cast<int>(a[i]) - static_cast<int>(b[i]);
        *sum += d;
        *sq += d * d;
    }
}

// The memory may be unaligned, so 16-bit samples go through memcpy. Compilers turn these
// loops into vector code.
void split(const void *pairs, void *u, void *v, int n, int bytes, int shift)
{
    const auto *in = static_cast<const uint8_t *>(pairs);
    auto *a = static_cast<uint8_t *>(u), *b = static_cast<uint8_t *>(v);
    if (bytes == 1) {
        for (int i = 0; i < n; ++i) {
            a[i] = in[2 * i];
            b[i] = in[2 * i + 1];
        }
        return;
    }
    for (int i = 0; i < n; ++i) {
        uint16_t s[2];
        std::memcpy(s, in + 4 * i, 4);
        s[0] = static_cast<uint16_t>(s[0] >> shift);
        s[1] = static_cast<uint16_t>(s[1] >> shift);
        std::memcpy(a + 2 * i, &s[0], 2);
        std::memcpy(b + 2 * i, &s[1], 2);
    }
}

void shift_down(const void *src, void *dst, int n, int shift)
{
    for (int i = 0; i < n; ++i) {
        uint16_t s;
        std::memcpy(&s, static_cast<const uint8_t *>(src) + 2 * i, 2);
        s = static_cast<uint16_t>(s >> shift);
        std::memcpy(static_cast<uint8_t *>(dst) + 2 * i, &s, 2);
    }
}

void double_row(const float *src, float *dst, int n)
{
    for (int i = 0; i + 1 < n; ++i) {
        dst[2 * i] = src[i];
        dst[2 * i + 1] = 0.5f * (src[i] + src[i + 1]);
    }
    dst[2 * n - 2] = dst[2 * n - 1] = src[n - 1];
}

// The bits of a positive float grow with its value, which makes a logarithmic scale.
inline int32_t light_bits(float v)
{
    int32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return bits;
}

// Sum and maximum of a row in a fixed order.
void total(const float *v, int n, double *sum, float *peak)
{
    Vec8 sums = Vec8::all(0.0f), high = sums;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const Vec8 x = Vec8::load(v + i);
        sums = sums + x;
        high = Vec8::larger(high, x);
    }
    float lanes[8], top[8];
    sums.store(lanes);
    high.store(top);
    for (; i < n; ++i) {
        lanes[0] += v[i];
        top[0] = top[0] > v[i] ? top[0] : v[i];
    }
    for (int k = 0; k < 8; ++k) {
        *sum += static_cast<double>(lanes[k]);
        *peak = *peak > top[k] ? *peak : top[k];
    }
}

// The nearest steps of the signal, looked up as light.
inline Vec8 to_light(Vec8 signal, const float *linear)
{
    int32_t index[8];
    float light[8];
    (Vec8::smaller(signal.positive(), Vec8::all(static_cast<float>(kLightCodes - 1))) + Vec8::all(0.5f)).store_whole(index);
    for (int i = 0; i < 8; ++i)
        light[i] = linear[index[i]];
    return Vec8::load(light);
}

void light_row(const LightRow &row, int n, const LightTables &t, float *work, uint16_t *bins, LightSums &sums)
{
    float *const luminance = work, *const largest = work + (n + 7) / 8 * 8;
    const float *const linear = t.linear, *const gain = t.gain;
    const Vec8 luma = Vec8::all(t.luma), black = Vec8::all(t.black), neutral = Vec8::all(t.neutral);
    const Vec8 share0 = Vec8::all(row.share[0]), share1 = Vec8::all(row.share[1]);
    const Vec8 cr_red = Vec8::all(t.cr_red), cb_green = Vec8::all(t.cb_green), cr_green = Vec8::all(t.cr_green), cb_blue = Vec8::all(t.cb_blue);
    const Vec8 red = Vec8::all(t.red), green = Vec8::all(t.green), blue = Vec8::all(t.blue);
    for (int x = 0; x < n; x += 8) {
        const Vec8 l = Vec8::load(row.luma + x) * luma + black;
        if (!row.cb[0]) {
            const Vec8 grey = to_light(l, linear);
            grey.store(luminance + x);
            grey.store(largest + x);
            continue;
        }
        const Vec8 cb = (Vec8::load(row.cb[0] + x) * share0 + Vec8::load(row.cb[1] + x) * share1) + neutral;
        const Vec8 cr = (Vec8::load(row.cr[0] + x) * share0 + Vec8::load(row.cr[1] + x) * share1) + neutral;
        const Vec8 r = to_light(l + cr * cr_red, linear);
        const Vec8 g = to_light(l + (cb * cb_green + cr * cr_green), linear);
        const Vec8 b = to_light(l + cb * cb_blue, linear);
        ((r * red + b * blue) + g * green).store(luminance + x);
        Vec8::larger(Vec8::larger(r, g), b).store(largest + x);
    }
    if (gain)
        for (int x = 0; x < n; ++x) {
            const int32_t over = light_bits(luminance[x]) - kLightFirst;
            const int32_t bin = over < 0 ? 0 : (over >> 13) + 1;
            const float part = static_cast<float>(over & 8191) * (1.0f / 8192.0f);
            const float factor = bin ? gain[bin] + part * (gain[bin + 1] - gain[bin]) : 0.0f;
            luminance[x] *= factor;
            largest[x] *= factor;
        }
    for (int x = 0; x < n; ++x) {
        const int32_t over = light_bits(luminance[x]) - kLightFirst;
        bins[x] = static_cast<uint16_t>(over < 0 ? 0 : (over >> 13) + 1);
    }
    total(luminance, n, &sums.luminance, &sums.peak);
    total(largest, n, &sums.rgb, &sums.peak_rgb);
}

#include "kernels_half.h"
#include "kernels_model.h"

} // namespace

extern const Kernels GSCOPE_KERNELS;
const Kernels GSCOPE_KERNELS = {GSCOPE_KERNELS_LABEL, plane_row<uint8_t>, plane_row<uint16_t>, mismatch,
                                block_cost, search, to_float<uint8_t>, to_float<uint16_t>, sobel_row,
                                diff_row<uint8_t>, diff_row<uint16_t>, split, shift_down, double_row, light_row, refine, model};

} // namespace gscope
