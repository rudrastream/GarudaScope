// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Checks that the CUDA path gives exactly the numbers of the CPU path.
// Exit code 77 means there is no usable GPU.
#include "garudascope/garudascope.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Case {
    const char *name;
    uint32_t width, height, depth, block;
    gscope_chroma chroma;
    int full_resolution;
    float coring;
};

struct Output {
    std::vector<gscope_metrics> metrics;
    std::vector<float> spatial, temporal;
    std::vector<int16_t> mv_x, mv_y;
};

// Panning texture, noise, a still patch, a level change and a cut.
std::vector<uint16_t> picture(const Case &c, uint32_t w, uint32_t h, int plane, int frame)
{
    std::mt19937 noise(static_cast<unsigned>(frame * 7 + plane));
    const int scene = frame >= 5, top = (1 << c.depth) - 1;
    std::vector<uint16_t> out(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            double v = (scene ? 0.7 : 0.4) + 0.25 * std::sin((x + 3.0 * frame) * (scene ? 0.9 : 0.12)) * std::cos((y - 2.0 * frame) * 0.17);
            if (x < w / 3 && y < h / 3)
                v = 0.25 + (frame == 3 ? 0.2 : 0.0);
            else
                v += (static_cast<double>(noise() % 1000) / 1000.0 - 0.5) * 0.03;
            const int s = static_cast<int>(v * top);
            out[static_cast<size_t>(y) * w + x] = static_cast<uint16_t>(s < 0 ? 0 : s > top ? top : s);
        }
    return out;
}

gscope_status analyse(const Case &c, gscope_device device, int index, Output &out)
{
    gscope_config config;
    gscope_config_init(&config);
    config.width = c.width;
    config.height = c.height;
    config.bit_depth = c.depth;
    config.block_size = c.block;
    config.chroma = c.chroma;
    config.full_resolution = c.full_resolution;
    config.coring = c.coring;
    config.analyse_siti = 1;
    config.transfer = c.depth > 8 ? GSCOPE_PQ : GSCOPE_SDR;
    config.device = device;
    config.device_index = index;
    gscope_context *ctx;
    const gscope_status opened = gscope_open(&config, &ctx);
    if (opened != GSCOPE_OK)
        return opened;
    if (device != GSCOPE_DEVICE_CPU && std::strcmp(c.name, "8-bit") == 0)
        std::printf("%s\n", gscope_backend(ctx));

    const size_t blocks = gscope_block_count(ctx, nullptr, nullptr);
    const uint32_t cw = c.chroma == GSCOPE_444 ? c.width : (c.width + 1) / 2, ch = c.chroma == GSCOPE_420 ? (c.height + 1) / 2 : c.height;
    constexpr int frames = 8;
    gscope_status status = GSCOPE_OK;
    for (int f = 0; f < frames && status == GSCOPE_OK; ++f) {
        std::vector<uint8_t> bytes[3];
        gscope_picture p{};
        for (int i = 0; i < (c.chroma == GSCOPE_400 ? 1 : 3); ++i) {
            const uint32_t w = i ? cw : c.width;
            const auto samples = picture(c, w, i ? ch : c.height, i, f);
            const size_t size = c.depth > 8 ? 2 : 1;
            bytes[i].resize(samples.size() * size);
            if (size == 2)
                std::memcpy(bytes[i].data(), samples.data(), bytes[i].size());
            else
                for (size_t k = 0; k < samples.size(); ++k)
                    bytes[i][k] = static_cast<uint8_t>(samples[k]);
            p.plane[i] = bytes[i].data();
            p.stride[i] = static_cast<ptrdiff_t>(w * size);
        }
        status = gscope_push(ctx, &p);
    }
    for (int f = 0; f < frames && status == GSCOPE_OK; ++f) {
        gscope_metrics m;
        std::memset(&m, 0, sizeof m);
        std::vector<float> s(blocks), t(blocks);
        std::vector<int16_t> x(blocks), y(blocks);
        gscope_maps maps{};
        maps.spatial = s.data();
        maps.temporal = t.data();
        maps.mv_x = x.data();
        maps.mv_y = y.data();
        status = gscope_pull(ctx, 1, &m, &maps);
        out.metrics.push_back(m);
        out.spatial.insert(out.spatial.end(), s.begin(), s.end());
        out.temporal.insert(out.temporal.end(), t.begin(), t.end());
        out.mv_x.insert(out.mv_x.end(), x.begin(), x.end());
        out.mv_y.insert(out.mv_y.end(), y.begin(), y.end());
    }
    gscope_close(ctx);
    return status;
}

bool same(const gscope_metrics &a, const gscope_metrics &b)
{
    return a.frame == b.frame && a.spatial == b.spatial && a.temporal == b.temporal && a.spatial_u == b.spatial_u
           && a.spatial_v == b.spatial_v && a.level == b.level && a.level_u == b.level_u && a.level_v == b.level_v
           && a.motion == b.motion && a.novelty == b.novelty && a.tone_change == b.tone_change
           && a.shot_start == b.shot_start && a.SI == b.SI && a.TI == b.TI && a.avg_nits == b.avg_nits;
}

} // namespace

// device_test [cuda|opencl] [index]
int main(int argc, char **argv)
{
    const gscope_device device = argc > 1 && !std::strcmp(argv[1], "opencl") ? GSCOPE_DEVICE_OPENCL : GSCOPE_DEVICE_CUDA;
    const int index = argc > 2 ? std::atoi(argv[2]) : 0;
    const Case cases[] = {
        {"8-bit", 320, 192, 8, 32, GSCOPE_420, 0, 0},       {"odd size", 221, 131, 8, 32, GSCOPE_420, 0, 0},
        {"10-bit 4:2:2", 160, 98, 10, 16, GSCOPE_422, 0, 0}, {"12-bit 4:4:4, coring", 130, 70, 12, 32, GSCOPE_444, 0, 4},
        {"blocks of 8", 96, 64, 8, 8, GSCOPE_420, 0, 0},     {"full resolution", 160, 96, 8, 32, GSCOPE_420, 1, 0},
        {"full, 10-bit, 8", 99, 61, 10, 8, GSCOPE_420, 1, 0}, {"12-bit full, mono", 130, 66, 12, 16, GSCOPE_400, 1, 0},
        {"blocks of 64", 320, 192, 8, 64, GSCOPE_420, 0, 0}, {"64, full resolution", 330, 200, 10, 64, GSCOPE_420, 1, 0},
    };
    int failed = 0;
    for (const Case &c : cases) {
        Output cpu, gpu;
        const gscope_status a = analyse(c, GSCOPE_DEVICE_CPU, 0, cpu), b = analyse(c, device, index, gpu);
        if (b == GSCOPE_ERR_DEVICE) {
            std::printf("SKIP  no usable device\n");
            return 77;
        }
        bool ok = a == GSCOPE_OK && b == GSCOPE_OK && cpu.metrics.size() == gpu.metrics.size();
        for (size_t i = 0; ok && i < cpu.metrics.size(); ++i)
            ok = same(cpu.metrics[i], gpu.metrics[i]);
        ok = ok && cpu.spatial == gpu.spatial && cpu.temporal == gpu.temporal && cpu.mv_x == gpu.mv_x && cpu.mv_y == gpu.mv_y;
        // Guard against a test that compares nothing interesting.
        bool moved = false;
        for (int16_t v : cpu.mv_x)
            moved = moved || v;
        ok = ok && moved && cpu.metrics[5].shot_start;
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", c.name);
        failed += !ok;
    }
    return failed != 0;
}
