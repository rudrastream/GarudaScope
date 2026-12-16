// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#pragma once
#include "garudascope/garudascope.h"

#include <cstdint>
#include <string>
#include <vector>

// Collects results and writes a self-contained interactive HTML page: complexity
// over time, shots, and a per-block heatmap. Keeps at most kMaxMaps heatmaps by
// thinning them evenly, so memory stays bounded for long inputs.
class HtmlReport {
public:
    HtmlReport(std::string title, uint32_t width, uint32_t height, uint32_t columns, uint32_t rows,
               uint32_t block_size, double fps);
    bool wants_map(uint64_t frame) const { return frame % step_ == 0; }
    void add(const gscope_metrics &m, const std::vector<float> &spatial, const std::vector<float> &temporal);
    bool write(const std::string &path) const;

private:
    static constexpr size_t kMaxMaps = 120;
    struct Map {
        uint64_t frame;
        std::string spatial, temporal; // base64, one byte per block, 1/64 bit per sample
    };
    std::string title_;
    uint32_t width_, height_, columns_, rows_, block_;
    double fps_;
    uint64_t step_ = 1;
    std::vector<gscope_metrics> metrics_;
    std::vector<Map> maps_;
};
