// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#include "luminance.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace gscope {

double pq_to_nits(double signal)
{
    constexpr double m1 = 2610.0 / 16384, m2 = 2523.0 / 4096 * 128;
    constexpr double c1 = 3424.0 / 4096, c2 = 2413.0 / 4096 * 32, c3 = 2392.0 / 4096 * 32;
    const double p = std::pow(std::clamp(signal, 0.0, 1.0), 1.0 / m2);
    return 10000.0 * std::pow(std::max(p - c1, 0.0) / (c2 - c3 * p), 1.0 / m1);
}

static double hlg_to_scene(double signal) // 0..1
{
    constexpr double a = 0.17883277, b = 1.0 - 4.0 * a;
    const double c = 0.5 - a * std::log(4.0 * a);
    const double s = std::clamp(signal, 0.0, 1.0);
    return s <= 0.5 ? s * s / 3.0 : (std::exp((s - c) / a) + b) / 12.0;
}

double hlg_to_nits(double signal, double peak)
{
    const double gamma = 1.2 + 0.42 * std::log10(peak / 1000.0);
    return peak * std::pow(hlg_to_scene(signal), gamma);
}

LightMeter::LightMeter(const gscope_config &config) : cfg_(config), linear_(kLightCodes)
{
    const bool hlg = cfg_.transfer == GSCOPE_HLG;
    for (int i = 0; i < kLightCodes; ++i) {
        const double signal = static_cast<double>(i) / (kLightCodes - 1);
        linear_[i] = static_cast<float>(hlg ? 1000.0 * hlg_to_scene(signal) : pq_to_nits(signal));
    }
    if (hlg) {
        // The OOTF multiplies all three colours by (scene luminance)^0.2 for a 1000-nit display.
        gain_.resize(kLightBins + 1);
        for (int b = 1; b <= kLightBins; ++b)
            gain_[b] = static_cast<float>(std::pow(light_bin_start(b) / 1000.0, 0.2));
    }

    // BT.2020 non-constant luminance, scaled so that the table index is the sum.
    constexpr double red = 0.2627, blue = 0.0593, green = 1.0 - red - blue;
    constexpr double to_red = 2.0 * (1.0 - red), to_blue = 2.0 * (1.0 - blue);
    const double unit = static_cast<double>(1u << (cfg_.bit_depth - 8)), top = 256.0 * unit - 1.0;
    const bool full = cfg_.range == GSCOPE_RANGE_FULL;
    const double luma = (kLightCodes - 1) / (full ? top : 219.0 * unit), chroma = (kLightCodes - 1) / (full ? top : 224.0 * unit);
    tables_.linear = linear_.data();
    tables_.gain = hlg ? gain_.data() : nullptr;
    tables_.luma = static_cast<float>(luma);
    tables_.black = static_cast<float>(full ? 0.0 : -16.0 * unit * luma);
    tables_.neutral = static_cast<float>(-128.0 * unit);
    tables_.cr_red = static_cast<float>(to_red * chroma);
    tables_.cb_green = static_cast<float>(-to_blue * blue / green * chroma);
    tables_.cr_green = static_cast<float>(-to_red * red / green * chroma);
    tables_.cb_blue = static_cast<float>(to_blue * chroma);
    tables_.red = static_cast<float>(red);
    tables_.green = static_cast<float>(green);
    tables_.blue = static_cast<float>(blue);
}

void LightMeter::start(Tally &tally, int height) const
{
    tally.rows.assign(static_cast<size_t>(height), LightSums{});
    for (auto &h : tally.histograms)
        std::fill(h->begin(), h->end(), 0);
}

void LightMeter::measure(const Kernels &k, const LightPlane *planes, bool colour, int from, int to, Tally &tally) const
{
    const int width = planes[0].width;
    const auto load = [&](const LightPlane &p, int y, float *to) {
        const uint8_t *s = p.data + y * p.stride;
        if (cfg_.bit_depth > 8)
            k.to_float16(reinterpret_cast<const uint16_t *>(s), to, p.width, 1.0f);
        else
            k.to_float8(s, to, p.width, 1.0f);
    };
    const size_t row = (static_cast<size_t>(width) + 1 + 7) / 8 * 8; // an odd width gives one sample more
    std::vector<float> samples(6 * row), work(2 * row);
    std::vector<uint16_t> bins(row);
    std::unique_ptr<std::vector<uint32_t>> counts;
    {
        std::lock_guard<std::mutex> lock(tally.mutex);
        if (!tally.histograms.empty()) {
            counts = std::move(tally.histograms.back());
            tally.histograms.pop_back();
        }
    }
    if (!counts)
        counts = std::make_unique<std::vector<uint32_t>>(2 * static_cast<size_t>(kLightBins));
    std::vector<uint32_t> &histogram = *counts;
    float *const luma = samples.data();

    // With 4:2:0 and 4:2:2, chroma sits on the even samples. With 4:2:0 it also sits on the even rows
    // or half-way between two rows. The rest is interpolated.
    const bool wide = cfg_.chroma != GSCOPE_444, tall = cfg_.chroma == GSCOPE_420;
    const bool left = cfg_.chroma_position == GSCOPE_CHROMA_LEFT;
    float *chroma[2][2] = {{luma + row, luma + 2 * row}, {luma + 3 * row, luma + 4 * row}}; // [Cb, Cr][this row, other]
    int loaded[2] = {-1, -1};
    const auto load_chroma = [&](int y, int slot) {
        if (loaded[slot] == y)
            return;
        for (int c = 0; c < 2; ++c) {
            if (wide) {
                load(planes[c + 1], y, luma + 5 * row);
                k.double_row(luma + 5 * row, chroma[c][slot], planes[c + 1].width);
            } else {
                load(planes[c + 1], y, chroma[c][slot]);
            }
        }
        loaded[slot] = y;
    };

    for (int y = from; y < to; ++y) {
        load(planes[0], y, luma);
        LightRow job{luma, {nullptr, nullptr}, {nullptr, nullptr}, {1.0f, 0.0f}};
        if (colour) {
            const int here = tall ? y / 2 : y;
            int other = here;
            if (tall && (y % 2 || left))
                other = std::clamp(y % 2 ? here + 1 : here - 1, 0, planes[1].height - 1);
            if (here != loaded[0] && here == loaded[1]) {
                for (auto &c : chroma)
                    std::swap(c[0], c[1]);
                std::swap(loaded[0], loaded[1]);
            }
            load_chroma(here, 0);
            if (other != here)
                load_chroma(other, 1);
            const int second = other != here;
            const float share = !second ? 0.0f : left ? 0.25f : 0.5f;
            job = {luma, {chroma[0][0], chroma[0][second]}, {chroma[1][0], chroma[1][second]}, {1.0f - share, share}};
        }
        k.light_row(job, width, tables_, work.data(), bins.data(), tally.rows[static_cast<size_t>(y)]);
        int x = 0;
        for (; x + 2 <= width; x += 2) { // two counters each, because neighbours are often equal
            ++histogram[2 * static_cast<size_t>(bins[x])];
            ++histogram[2 * static_cast<size_t>(bins[x + 1]) + 1];
        }
        if (x < width)
            ++histogram[2 * static_cast<size_t>(bins[x])];
    }

    std::lock_guard<std::mutex> lock(tally.mutex);
    tally.histograms.push_back(std::move(counts));
}

void LightMeter::finish(Tally &tally, int width, bool colour, gscope_metrics &out) const
{
    LightSums sums{};
    for (const LightSums &r : tally.rows) {
        sums.luminance += r.luminance;
        sums.rgb += r.rgb;
        sums.peak = std::max(sums.peak, r.peak);
        sums.peak_rgb = std::max(sums.peak_rgb, r.peak_rgb);
    }
    std::vector<uint32_t> histogram(static_cast<size_t>(kLightBins));
    for (const auto &h : tally.histograms)
        for (size_t b = 0; b < histogram.size(); ++b)
            histogram[b] += (*h)[2 * b] + (*h)[2 * b + 1];
    const double count = static_cast<double>(width) * static_cast<double>(tally.rows.size());
    const auto percentile = [&](double q) {
        uint64_t seen = 0;
        for (int b = 0; b < kLightBins; ++b) {
            seen += histogram[static_cast<size_t>(b)];
            if (seen && static_cast<double>(seen) >= q * count)
                return b ? std::min(0.5 * (light_bin_start(b) + light_bin_start(b + 1)), static_cast<double>(sums.peak)) : 0.0;
        }
        return static_cast<double>(sums.peak);
    };
    constexpr double floor_nits = 0.005; // typical mastering display black
    out.avg_nits = sums.luminance / count;
    out.peak_nits = sums.peak;
    out.dark_nits = percentile(0.01);
    out.bright_nits = percentile(0.999);
    out.range_stops = std::log2(std::max(out.bright_nits, floor_nits) / std::max(out.dark_nits, floor_nits));
    if (colour || cfg_.chroma == GSCOPE_400) {
        out.peak_rgb_nits = sums.peak_rgb;
        out.avg_rgb_nits = sums.rgb / count;
    }
}

} // namespace gscope
