// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// The per-block work, written once for CUDA and for host-side checks.
//
// A GPU runs each block with a team of N threads. The work is split into phases;
// every thread finishes a phase before any thread starts the next. On the GPU a
// barrier separates the phases, in the tests a loop does. The arithmetic follows
// kernels_body.h operation by operation, so results are bit-identical to the CPU.
#pragma once
#include "dct.h"
#include "kernels.h"

#include <cstdint>
#include <cstring>

namespace gscope {

// ---------------------------------------------------------------------------
// Motion search rules, shared by every implementation

constexpr int kMaxVector = 28;             // analysis samples; below AnalysisPlane::kPad
constexpr uint32_t kStillPerSample = 1;    // 10-bit scale: up to this a block counts as unmoved
constexpr uint32_t kVectorPenalty = 2;     // SAD cost per unit of vector length or difference
constexpr int kFirstStep = 8;              // then 4, 2, 1

inline namespace GSCOPE_ISA {

GSCOPE_HD int magnitude(int v)
{
    return v < 0 ? -v : v;
}

GSCOPE_HD bool in_range(int x, int y)
{
    return magnitude(x) <= kMaxVector && magnitude(y) <= kMaxVector;
}

GSCOPE_HD uint32_t distance(int x, int y, Vector to)
{
    return static_cast<uint32_t>(magnitude(x - to.x) + magnitude(y - to.y));
}

// Offsets of the eight positions around a centre, in test order.
GSCOPE_HD Vector ring(int i)
{
    const int k = i < 4 ? i : i + 1;
    return {static_cast<int16_t>(k % 3 - 1), static_cast<int16_t>(k / 3 - 1)};
}

// First pass: prefer short vectors.
GSCOPE_HD uint32_t first_penalty(int x, int y)
{
    return kVectorPenalty * distance(x, y, {0, 0});
}

// The first-pass vectors a block looks at in the second pass.
struct Neighbours {
    Vector v[4]; // left, top, right, bottom
    int present[4];
};

GSCOPE_HD Neighbours neighbours(const FirstVector *all, int column, int row, int columns, int rows)
{
    Neighbours n;
    const int i = row * columns + column;
    n.present[0] = column > 0;
    n.present[1] = row > 0;
    n.present[2] = column + 1 < columns;
    n.present[3] = row + 1 < rows;
    const int at[4] = {i - 1, i - columns, i + 1, i + columns};
    for (int k = 0; k < 4; ++k) {
        n.v[k] = {0, 0};
        if (n.present[k])
            n.v[k] = all[at[k]].v;
    }
    return n;
}

// Second pass: prefer short vectors and vectors close to a neighbour's.
GSCOPE_HD uint32_t second_penalty(int x, int y, const Neighbours &n)
{
    uint32_t best = distance(x, y, {0, 0});
    for (int k = 0; k < 4; ++k)
        if (n.present[k]) {
            const uint32_t d = distance(x, y, n.v[k]);
            best = d < best ? d : best;
        }
    return kVectorPenalty * best;
}

// ---------------------------------------------------------------------------
// Team version of Kernels::block_cost

GSCOPE_HD float team_log2(float v)
{
    int32_t bits;
    memcpy(&bits, &v, 4);
    const float exponent = static_cast<float>((bits >> 23) - 127);
    const int32_t mantissa = (bits & 0x007fffff) | 0x3f800000;
    float m;
    memcpy(&m, &mantissa, 4);
    m = m - 1.0f;
    return exponent + m * (1.4228654f + m * (-0.5820855f + m * 0.1592201f));
}

template <int N>
struct CostTeam {
    static constexpr int kPhases = 3;
    struct Shared {
        float turned[N * N], bits[N];
    };

    // Runs phase `p` for team member `t`. `ref` may be null.
    GSCOPE_HD static void phase(int p, int t, Shared &s, const uint16_t *src, int src_stride, const uint16_t *ref,
                                int ref_stride, const float *factors, const CostParams &c, float *cost, float *mean)
    {
        float v[N];
        if (p == 0) {
            for (int y = 0; y < N; ++y) {
                const int other = ref ? ref[y * ref_stride + t] : 0;
                v[y] = static_cast<float>(static_cast<int>(src[y * src_stride + t]) - other);
            }
            Dct<N>::run(v, factors);
            for (int k = 0; k < N; ++k)
                s.turned[t * N + k] = v[k];
        } else if (p == 1) {
            for (int y = 0; y < N; ++y)
                v[y] = s.turned[y * N + t];
            Dct<N>::run(v, factors);
            if (t == 0)
                *mean = v[0] * c.level;
            const float gain = t ? c.gain : c.edge, top = t ? c.edge : ref ? c.corner : 0.0f;
            float bits = 0.0f;
            for (int k = 0; k < N; k += 4) {
                float product = 1.0f;
                for (int i = k; i < k + 4; ++i) {
                    float a = (v[i] < 0.0f ? -v[i] : v[i]) * (i ? gain : top) - c.dead;
                    a = a > 0.0f ? a : 0.0f;
                    product = product * (1.0f + a * a);
                }
                bits = bits + team_log2(product);
            }
            s.bits[t] = bits;
        } else if (t == 0) {
            float sum = 0.0f;
            for (int x = 0; x < N; ++x)
                sum += s.bits[x];
            *cost = 0.5f * sum / static_cast<float>(N * N);
        }
    }
};

// ---------------------------------------------------------------------------
// Team version of the two search passes. Odd phases are decisions by member 0.

struct SearchShared {
    uint32_t sad[8][64]; // candidate, team member
    uint32_t best;
    int x, y;            // best vector so far
    int from_x, from_y;  // centre of the current ring
    int active;
};

template <int N>
GSCOPE_HD uint32_t row_sad(const uint16_t *src, int src_stride, const uint16_t *ref, int ref_stride, int row, int x, int y)
{
    const uint16_t *a = src + row * src_stride, *b = ref + (row + y) * ref_stride + x;
    uint32_t sum = 0;
    for (int i = 0; i < N; ++i)
        sum += static_cast<uint32_t>(magnitude(static_cast<int>(a[i]) - static_cast<int>(b[i])));
    return sum;
}

template <int N>
GSCOPE_HD uint32_t team_sum(const uint32_t *rows)
{
    uint32_t sum = 0;
    for (int i = 0; i < N; ++i)
        sum += rows[i];
    return sum;
}

GSCOPE_HD void keep_better(SearchShared &s, uint32_t cost, int x, int y)
{
    if (cost < s.best) {
        s.best = cost;
        s.x = x;
        s.y = y;
    }
}

template <int N>
struct FirstSearchTeam {
    static constexpr int kPhases = 10;

    GSCOPE_HD static void phase(int p, int t, SearchShared &s, const uint16_t *src, int src_stride, const uint16_t *ref,
                                int ref_stride, FirstVector *out)
    {
        const int step = kFirstStep >> (p / 2 - 1 < 0 ? 0 : p / 2 - 1);
        if (p == 0) {
            s.sad[0][t] = row_sad<N>(src, src_stride, ref, ref_stride, t, 0, 0);
        } else if (p == 1) {
            if (t)
                return;
            s.best = team_sum<N>(s.sad[0]);
            s.x = s.y = s.from_x = s.from_y = 0;
            s.active = s.best > kStillPerSample * N * N;
        } else if (p % 2 == 0) {
            if (!s.active)
                return;
            for (int i = 0; i < 8; ++i) {
                const int x = s.from_x + ring(i).x * step, y = s.from_y + ring(i).y * step;
                if (in_range(x, y))
                    s.sad[i][t] = row_sad<N>(src, src_stride, ref, ref_stride, t, x, y);
            }
        } else if (t == 0) {
            if (s.active) {
                for (int i = 0; i < 8; ++i) {
                    const int x = s.from_x + ring(i).x * step, y = s.from_y + ring(i).y * step;
                    if (in_range(x, y))
                        keep_better(s, team_sum<N>(s.sad[i]) + first_penalty(x, y), x, y);
                }
                s.from_x = s.x;
                s.from_y = s.y;
            }
            if (p == kPhases - 1)
                *out = {{static_cast<int16_t>(s.x), static_cast<int16_t>(s.y)}, !s.active};
        }
    }
};

template <int N>
struct SecondSearchTeam {
    static constexpr int kPhases = 4;

    GSCOPE_HD static void phase(int p, int t, SearchShared &s, const uint16_t *src, int src_stride, const uint16_t *ref,
                                int ref_stride, const FirstVector &first, const Neighbours &around, Vector *out)
    {
        if (first.still) {
            if (p == 0 && t == 0)
                *out = {0, 0};
            return;
        }
        if (p == 0) {
            s.sad[4][t] = row_sad<N>(src, src_stride, ref, ref_stride, t, first.v.x, first.v.y);
            for (int i = 0; i < 4; ++i)
                if (around.present[i])
                    s.sad[i][t] = row_sad<N>(src, src_stride, ref, ref_stride, t, around.v[i].x, around.v[i].y);
        } else if (p == 1) {
            if (t)
                return;
            s.x = first.v.x;
            s.y = first.v.y;
            s.best = team_sum<N>(s.sad[4]) + second_penalty(s.x, s.y, around);
            for (int i = 0; i < 4; ++i)
                if (around.present[i])
                    keep_better(s, team_sum<N>(s.sad[i]) + second_penalty(around.v[i].x, around.v[i].y, around), around.v[i].x, around.v[i].y);
            s.active = s.x != first.v.x || s.y != first.v.y;
            s.from_x = s.x;
            s.from_y = s.y;
        } else if (p == 2) {
            if (!s.active)
                return;
            for (int i = 0; i < 8; ++i) {
                const int x = s.from_x + ring(i).x, y = s.from_y + ring(i).y;
                if (in_range(x, y))
                    s.sad[i][t] = row_sad<N>(src, src_stride, ref, ref_stride, t, x, y);
            }
        } else if (t == 0) {
            if (s.active)
                for (int i = 0; i < 8; ++i) {
                    const int x = s.from_x + ring(i).x, y = s.from_y + ring(i).y;
                    if (in_range(x, y))
                        keep_better(s, team_sum<N>(s.sad[i]) + second_penalty(x, y, around), x, y);
                }
            *out = {static_cast<int16_t>(s.x), static_cast<int16_t>(s.y)};
        }
    }
};

// ---------------------------------------------------------------------------
// One sample of the analysis plane, any position including the padding.

template <class T>
GSCOPE_HD uint16_t plane_sample(const T *in, const PlaneShape &p, int x, int y)
{
    x = x < 0 ? 0 : x >= p.out_w ? p.out_w - 1 : x;
    y = y < 0 ? 0 : y >= p.out_h ? p.out_h - 1 : y;
    int v;
    if (p.half) {
        const int x0 = 2 * x, x1 = x0 + 1 < p.width ? x0 + 1 : p.width - 1;
        const int y0 = 2 * y, y1 = y0 + 1 < p.height ? y0 + 1 : p.height - 1;
        v = in[y0 * p.width + x0] + in[y0 * p.width + x1] + in[y1 * p.width + x0] + in[y1 * p.width + x1];
    } else {
        v = in[y * p.width + x];
    }
    return static_cast<uint16_t>(p.shift > 0 ? (v + (1 << (p.shift - 1))) >> p.shift : v << -p.shift);
}

} // namespace GSCOPE_ISA
} // namespace gscope
