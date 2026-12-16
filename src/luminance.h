// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Light measurement for PQ (SMPTE ST 2084) and HLG (ITU-R BT.2100) video with BT.2020 colours.
#pragma once
#include "garudascope/garudascope.h"
#include "kernels.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace gscope {

double pq_to_nits(double signal);                        // signal 0..1
double hlg_to_nits(double signal, double peak = 1000.0); // of a grey, includes the BT.2100 OOTF

struct LightPlane {
    const uint8_t *data;
    ptrdiff_t stride; // bytes
    int width, height;
};

class LightMeter {
public:
    explicit LightMeter(const gscope_config &config);
    // What is known about a frame. Sums are kept per row and added in order at the end, so that they
    // do not depend on how the rows were divided.
    struct Tally {
        std::vector<LightSums> rows;
        // As many as threads took part; each has two counters per bin.
        std::vector<std::unique_ptr<std::vector<uint32_t>>> histograms;
        std::mutex mutex; // guards the list
    };
    // start(), then measure() for all rows, in any order and from any thread, then finish(). Planes are Y,
    // Cb, Cr. Without `colour` only the first is read, and the picture is taken as grey.
    void start(Tally &tally, int height) const;
    void measure(const Kernels &k, const LightPlane *planes, bool colour, int from, int to, Tally &tally) const;
    void finish(Tally &tally, int width, bool colour, gscope_metrics &out) const; // *_nits, range_stops

private:
    const gscope_config cfg_;
    std::vector<float> linear_, gain_;
    LightTables tables_{};
};

} // namespace gscope
