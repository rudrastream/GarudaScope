// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// A small model of a block-based encoder at one quantiser, see docs/method.md. For every block of
// 32x32 luma samples it compares skipping, prediction from the frame before and intra coding, and
// keeps the cheapest. All constants describe encoders in general; none is fitted to measurements.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gscope {

constexpr int kModelBlock = 32;  // luma samples
constexpr int kModelPad = 64;    // around the planes, in samples of each plane
constexpr int kModelReach = 57;  // longest vector in luma samples; filters need three more

// A full-size copy of one colour plane in 10-bit scale, padded on every side.
struct ModelPlane {
    int width = 0, height = 0;   // samples of the picture
    int block_w = 0, block_h = 0; // what belongs to one block: 32x32 for luma, less for chroma
    ptrdiff_t stride = 0;
    std::vector<uint16_t> data;

    void shape(int w, int h, int bw, int bh, int columns, int rows)
    {
        width = w;
        height = h;
        block_w = bw;
        block_h = bh;
        stride = columns * bw + 2 * kModelPad;
        data.resize(static_cast<size_t>(stride) * (rows * bh + 2 * kModelPad));
    }
    uint16_t *at(int x, int y) { return data.data() + (y + kModelPad) * stride + x + kModelPad; }
    const uint16_t *at(int x, int y) const { return data.data() + (y + kModelPad) * stride + x + kModelPad; }
};

struct ModelVector {
    int16_t x, y; // half luma samples
};

// Pass 0 refines the vectors, pass 1 needs all of them and fills `bits` and `error`. Both can be
// divided by rows of blocks.
struct ModelJob {
    const ModelPlane *current[3], *previous[3]; // unused planes and, for intra pictures, previous are null
    int columns, rows;
    float step;             // quantiser step, 8-bit scale
    ModelVector *vectors;   // in: found by the search; out: refined
    ModelVector *refined;
    float *bits;            // per block, all planes
    float *error;           // squared error of luma per block, in squares of the step
};

} // namespace gscope
