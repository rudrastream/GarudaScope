// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// OpenCL C 1.2 source of the block work. The driver compiles it when the analysis starts,
// with N (block edge), SAMPLE (uchar or ushort) and the constants of block_math.h defined.
// Step by step the same arithmetic as block_math.h, so a change there belongs here too.
// Additions, multiplications and conversions are correctly rounded in every full-profile
// OpenCL; divisions are not, so there are none.
#pragma once

namespace gscope {

constexpr char kOpenClSource[] = R"CL(
#pragma OPENCL FP_CONTRACT OFF

// ---- Analysis plane

__kernel void fill_plane(__global const uchar *bytes, int offset, int width, int height, int out_w, int out_h, int half_size,
                         int shift, __global ushort *out, int stride)
{
    __global const SAMPLE *in = (__global const SAMPLE *)(bytes + offset);
    const int column = (int)get_global_id(0), line = (int)get_global_id(1);
    const int x = clamp(column - PAD, 0, out_w - 1), y = clamp(line - PAD, 0, out_h - 1);
    int v;
    if (half_size) {
        const int x0 = 2 * x, x1 = min(x0 + 1, width - 1), y0 = 2 * y, y1 = min(y0 + 1, height - 1);
        v = (int)in[y0 * width + x0] + in[y0 * width + x1] + in[y1 * width + x0] + in[y1 * width + x1];
    } else {
        v = in[y * width + x];
    }
    out[line * stride + column] = (ushort)(shift > 0 ? (v + (1 << (shift - 1))) >> shift : v << -shift);
}

// ---- Transform and rate

void dct1(float *v, __constant float *f) {}

#define DCT(SIZE, HALF)                                         \
    void dct##SIZE(float *v, __constant float *f)               \
    {                                                           \
        float sum[HALF], diff[HALF];                            \
        for (int n = 0; n < HALF; ++n) {                        \
            sum[n] = v[n] + v[SIZE - 1 - n];                    \
            diff[n] = (v[n] - v[SIZE - 1 - n]) * f[n];          \
        }                                                       \
        dct##HALF(sum, f + HALF);                               \
        dct##HALF(diff, f + HALF);                              \
        for (int k = 0; k + 1 < HALF; ++k) {                    \
            v[2 * k] = sum[k];                                  \
            v[2 * k + 1] = diff[k] + diff[k + 1];               \
        }                                                       \
        v[SIZE - 2] = sum[HALF - 1];                            \
        v[SIZE - 1] = diff[HALF - 1];                           \
    }
DCT(2, 1)
DCT(4, 2)
DCT(8, 4)
DCT(16, 8)
DCT(32, 16)
DCT(64, 32)
#define JOIN_(a, b) a##b
#define JOIN(a, b) JOIN_(a, b)
#define DCT_N JOIN(dct, N)

float rate_log2(float v)
{
    const int bits = as_int(v);
    const float exponent = convert_float((bits >> 23) - 127);
    const float m = as_float((bits & 0x007fffff) | 0x3f800000) - 1.0f;
    return exponent + m * (1.4228654f + m * (-0.5820855f + m * 0.1592201f));
}

// One block per work-group, one column per work-item. With `predicted`, scores the
// difference from the block that the vector points at.
__kernel void block_cost(__global const ushort *src, __global const ushort *ref, int predicted, int origin, int stride, int columns,
                         __global const short2 *vectors, __constant float *factors, float gain, float edge, float corner,
                         float dead, float level, __global float *cost, __global float *mean, __local float *turned,
                         __local float *sums)
{
    const int block = (int)get_group_id(0), t = (int)get_local_id(0);
    const int at = origin + block / columns * N * stride + block % columns * N + t;
    float v[N];
    if (predicted) {
        const short2 move = vectors[block];
        const int from = at + move.y * stride + move.x;
        for (int y = 0; y < N; ++y)
            v[y] = convert_float((int)src[at + y * stride] - (int)ref[from + y * stride]);
    } else {
        for (int y = 0; y < N; ++y)
            v[y] = convert_float((int)src[at + y * stride]);
    }
    DCT_N(v, factors);
    for (int k = 0; k < N; ++k)
        turned[t * N + k] = v[k];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int y = 0; y < N; ++y)
        v[y] = turned[y * N + t];
    DCT_N(v, factors);
    if (t == 0)
        mean[block] = v[0] * level;
    const float others = t ? gain : edge, top = t ? edge : predicted ? corner : 0.0f;
    float bits = 0.0f;
    for (int k = 0; k < N; k += 4) {
        float product = 1.0f;
        for (int i = k; i < k + 4; ++i) {
            float a = (v[i] < 0.0f ? -v[i] : v[i]) * (i ? others : top) - dead;
            a = a > 0.0f ? a : 0.0f;
            product = product * (1.0f + a * a);
        }
        bits = bits + rate_log2(product);
    }
    sums[t] = bits;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (t == 0) {
        float sum = 0.0f;
        for (int x = 0; x < N; ++x)
            sum = sum + sums[x];
        cost[block] = 0.5f * sum * (1.0f / (N * N)); // exact: a power of two
    }
}
)CL"
// A string literal may have at most 16 KB in Visual C++, so there are two.
R"CL(
// ---- Motion search

typedef struct {
    uint sad[8][N]; // candidate, row
    uint best;
    int x, y;           // best vector so far
    int from_x, from_y; // centre of the current ring
    int active;
} Search;

typedef struct {
    int x[4], y[4], present[4]; // left, top, right, bottom
} Neighbours;

int in_range(int x, int y) { return abs(x) <= MAX_VECTOR && abs(y) <= MAX_VECTOR; }
uint distance_to(int x, int y, int to_x, int to_y) { return abs(x - to_x) + abs(y - to_y); }
uint first_penalty(int x, int y) { return VECTOR_PENALTY * distance_to(x, y, 0, 0); }

// Offsets of the eight positions around a centre, in test order.
int2 ring(int i)
{
    const int k = i < 4 ? i : i + 1;
    return (int2)(k % 3 - 1, k / 3 - 1);
}

uint second_penalty(int x, int y, const Neighbours *n)
{
    uint best = distance_to(x, y, 0, 0);
    for (int k = 0; k < 4; ++k)
        if (n->present[k])
            best = min(best, distance_to(x, y, n->x[k], n->y[k]));
    return VECTOR_PENALTY * best;
}

// `a` and `b` point at the first sample of one row.
uint row_sad(__global const ushort *a, __global const ushort *b)
{
    uint sum = 0;
    for (int i = 0; i < N; ++i)
        sum += abs((int)a[i] - (int)b[i]);
    return sum;
}

uint total(__local const uint *rows)
{
    uint sum = 0;
    for (int i = 0; i < N; ++i)
        sum += rows[i];
    return sum;
}

void keep_better(__local Search *s, uint cost, int x, int y)
{
    if (cost < s->best) {
        s->best = cost;
        s->x = x;
        s->y = y;
    }
}

// One block per work-group, one row per work-item.
__kernel void first_search(__global const ushort *src, __global const ushort *ref, int origin, int stride, int columns,
                           __global int4 *out, __local Search *s)
{
    const int block = (int)get_group_id(0), t = (int)get_local_id(0);
    const int at = origin + block / columns * N * stride + block % columns * N + t * stride;
    s->sad[0][t] = row_sad(src + at, ref + at);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t == 0) {
        s->best = total(s->sad[0]);
        s->x = s->y = s->from_x = s->from_y = 0;
        s->active = s->best > STILL_PER_SAMPLE * N * N;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = FIRST_STEP; step; step >>= 1) {
        if (s->active)
            for (int i = 0; i < 8; ++i) {
                const int x = s->from_x + ring(i).x * step, y = s->from_y + ring(i).y * step;
                if (in_range(x, y))
                    s->sad[i][t] = row_sad(src + at, ref + at + y * stride + x);
            }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t == 0 && s->active) {
            for (int i = 0; i < 8; ++i) {
                const int x = s->from_x + ring(i).x * step, y = s->from_y + ring(i).y * step;
                if (in_range(x, y))
                    keep_better(s, total(s->sad[i]) + first_penalty(x, y), x, y);
            }
            s->from_x = s->x;
            s->from_y = s->y;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (t == 0)
        out[block] = (int4)(s->x, s->y, !s->active, 0);
}

__kernel void second_search(__global const ushort *src, __global const ushort *ref, int origin, int stride, int columns, int rows,
                            __global const int4 *first, __global short2 *out, __local Search *s)
{
    const int block = (int)get_group_id(0), t = (int)get_local_id(0);
    const int column = block % columns, row = block / columns;
    const int at = origin + row * N * stride + column * N + t * stride;
    const int4 start = first[block];
    const int still = start.z;
    Neighbours around;
    around.present[0] = column > 0;
    around.present[1] = row > 0;
    around.present[2] = column + 1 < columns;
    around.present[3] = row + 1 < rows;
    const int next_to[4] = {block - 1, block - columns, block + 1, block + columns};
    for (int k = 0; k < 4; ++k) {
        around.x[k] = around.y[k] = 0;
        if (around.present[k]) {
            around.x[k] = first[next_to[k]].x;
            around.y[k] = first[next_to[k]].y;
        }
    }

    if (!still) {
        s->sad[4][t] = row_sad(src + at, ref + at + start.y * stride + start.x);
        for (int i = 0; i < 4; ++i)
            if (around.present[i])
                s->sad[i][t] = row_sad(src + at, ref + at + around.y[i] * stride + around.x[i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t == 0) {
        s->active = 0;
        if (!still) {
            s->x = start.x;
            s->y = start.y;
            s->best = total(s->sad[4]) + second_penalty(s->x, s->y, &around);
            for (int i = 0; i < 4; ++i)
                if (around.present[i])
                    keep_better(s, total(s->sad[i]) + second_penalty(around.x[i], around.y[i], &around), around.x[i], around.y[i]);
            s->active = s->x != start.x || s->y != start.y;
            s->from_x = s->x;
            s->from_y = s->y;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s->active)
        for (int i = 0; i < 8; ++i) {
            const int x = s->from_x + ring(i).x, y = s->from_y + ring(i).y;
            if (in_range(x, y))
                s->sad[i][t] = row_sad(src + at, ref + at + y * stride + x);
        }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t == 0) {
        if (s->active)
            for (int i = 0; i < 8; ++i) {
                const int x = s->from_x + ring(i).x, y = s->from_y + ring(i).y;
                if (in_range(x, y))
                    keep_better(s, total(s->sad[i]) + second_penalty(x, y, &around), x, y);
            }
        out[block] = still ? (short2)(0, 0) : (short2)((short)s->x, (short)s->y);
    }
}

// ---- Tones for shot detection: every fourth line, one work-group each

__kernel void count_tones(__global const ushort *plane, int origin, int stride, int width, __global uint *bins, __local uint *counts)
{
    const int t = (int)get_local_id(0), size = (int)get_local_size(0);
    for (int i = t; i < TONE_BINS; i += size)
        counts[i] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const ushort *line = plane + origin + (int)get_group_id(0) * 4 * stride;
    for (int x = t; x < width; x += size)
        atomic_inc(&counts[line[x] >> 4 & (TONE_BINS - 1)]);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = t; i < TONE_BINS; i += size)
        if (counts[i])
            atomic_add(&bins[i], counts[i]);
}

__kernel void clear_tones(__global uint *bins) { bins[get_global_id(0)] = 0; }
)CL";

} // namespace gscope
