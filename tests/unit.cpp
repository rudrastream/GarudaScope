// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#include "garudascope/garudascope.h"
#ifndef GSCOPE_API_ONLY
#include "kernels.h"
#include "luminance.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int failures = 0;

static void check(bool ok, const char *what)
{
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

#ifndef GSCOPE_API_ONLY
// Straight from the definition, in double precision.
static double reference_cost(const std::vector<uint16_t> &a, const std::vector<uint16_t> *b, int n, double step, double coring)
{
    const double pi = std::acos(-1.0);
    double bits = 0;
    for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
            double c = 0;
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x)
                    c += (a[y * n + x] - (b ? (*b)[y * n + x] : 0)) / 4.0 * std::cos(pi * (2 * x + 1) * u / (2.0 * n))
                         * std::cos(pi * (2 * y + 1) * v / (2.0 * n));
            c *= std::sqrt((u ? 2.0 : 1.0) / n) * std::sqrt((v ? 2.0 : 1.0) / n);
            if (!b && !u && !v)
                continue;
            const double q = std::max(0.0, std::fabs(c) - coring) / step;
            bits += 0.5 * std::log2(1 + q * q);
        }
    return bits / (n * n);
}

// Every code path this processor can run, the baseline first.
static std::vector<const gscope::Kernels *> paths()
{
    std::vector<const gscope::Kernels *> all;
    for (gscope_simd s : {GSCOPE_SIMD_BASELINE, GSCOPE_SIMD_AVX2, GSCOPE_SIMD_AVX512})
        if (const gscope::Kernels *k = gscope::find_kernels(s))
            all.push_back(k);
    return all;
}

static void kernels()
{
    std::mt19937 rng(1);
    const auto all = paths();
    for (int n : {4, 8, 16, 32, 64}) {
        bool exact = true, sums = true;
        std::vector<double> worst(all.size());
        for (int round = 0; round < 6; ++round) {
            std::uniform_int_distribution<int> d(0, round < 3 ? 1023 : 40);
            std::vector<uint16_t> a(n * n + 8), b(n * n + 8); // kernels may read a little further
            for (auto &v : a)
                v = static_cast<uint16_t>(d(rng));
            for (auto &v : b)
                v = static_cast<uint16_t>(d(rng));
            const float coring = round % 2 ? 3.0f : 0.0f;
            const gscope::CostParams p = gscope::cost_params(n, 10.0f, coring);
            uint32_t sad = 0;
            for (int i = 0; i < n * n; ++i)
                sad += static_cast<uint32_t>(std::abs(a[i] - b[i]));
            for (const auto *ref : {static_cast<const std::vector<uint16_t> *>(nullptr), static_cast<const std::vector<uint16_t> *>(&b)}) {
                const double want = reference_cost(a, ref, n, 10.0, coring);
                float mean0 = 0, got0 = 0;
                for (size_t i = 0; i < all.size(); ++i) {
                    float mean, got = all[i]->block_cost(a.data(), n, ref ? ref->data() : nullptr, n, n, p, &mean);
                    worst[i] = std::max(worst[i], std::fabs(got - want));
                    if (!i) {
                        got0 = got;
                        mean0 = mean;
                    }
                    exact = exact && got == got0 && mean == mean0;
                }
            }
            for (const auto *k : all) {
                sums = sums && k->mismatch(a.data(), n, b.data(), n, n, 0xffffffffu) == sad;
                sums = sums && k->mismatch(a.data(), n, b.data(), n, n, sad / 2) >= sad / 2;
                sums = sums && k->mismatch(a.data(), n, b.data(), n, n, sad + 1) == sad;
            }
        }
        // The largest differences must not overflow the narrow lanes.
        const std::vector<uint16_t> white(n * n + 8, 1023), black(n * n + 8, 0);
        for (const auto *k : all)
            sums = sums && k->mismatch(white.data(), n, black.data(), n, n, 0xffffffffu) == 1023u * n * n;
        std::printf("block %d, largest error:", n);
        for (size_t i = 0; i < all.size(); ++i)
            std::printf(" %.5f (%s)", worst[i], all[i]->name);
        std::printf("\n");
        check(*std::max_element(worst.begin(), worst.end()) < 0.002, "block cost matches a double-precision reference");
        check(exact, "all code paths are bit-identical");
        check(sums, "block differences are exact");
    }
}

static std::vector<uint8_t> low_bytes(const std::vector<uint16_t> &v)
{
    std::vector<uint8_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        out[i] = static_cast<uint8_t>(v[i]);
    return out;
}

// The row kernels against plain loops, for lengths around the lane counts and for
// the largest sample values.
static void rows()
{
    std::mt19937 rng(2);
    bool plane = true, diff = true, gradient = true, convert = true;
    for (const gscope::Kernels *k : paths())
        for (int n : {14, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 300, 1920})
            for (int depth : {8, 10, 12}) {
                const int top = (1 << depth) - 1;
                std::uniform_int_distribution<int> any(0, top);
                std::vector<uint16_t> a(2 * n + 2), b(2 * n + 2), out(n), want(n);
                for (size_t i = 0; i < a.size(); ++i) {
                    a[i] = static_cast<uint16_t>(n == 300 ? top : any(rng));
                    b[i] = static_cast<uint16_t>(n == 300 ? 0 : any(rng));
                }
                const std::vector<uint8_t> a8 = low_bytes(a), b8 = low_bytes(b);
                for (int half = 0; half < 2; ++half) {
                    const int shift = depth + (half ? 2 : 0) - 10;
                    for (int i = 0; i < n; ++i) {
                        const int v = half ? a[2 * i] + a[2 * i + 1] + b[2 * i] + b[2 * i + 1] : a[i];
                        want[i] = static_cast<uint16_t>(shift < 0 ? v << -shift : shift ? (v + (1 << (shift - 1))) >> shift : v);
                    }
                    if (depth == 8)
                        k->plane_row8(a8.data(), half ? b8.data() : nullptr, out.data(), n, shift);
                    else
                        k->plane_row16(a.data(), half ? b.data() : nullptr, out.data(), n, shift);
                    plane = plane && out == want;
                }
                int64_t sum = 0, sq = 0, sum2 = 0, sq2 = 0;
                for (int i = 0; i < n; ++i) {
                    const int64_t d = a[i] - b[i];
                    sum += d;
                    sq += d * d;
                }
                if (depth == 8)
                    k->diff_row8(a8.data(), b8.data(), n, &sum2, &sq2);
                else
                    k->diff_row16(a.data(), b.data(), n, &sum2, &sq2);
                diff = diff && sum == sum2 && sq == sq2;

                const float scale = 1.0f / static_cast<float>(1 << (depth - 8));
                std::vector<float> f[3];
                for (int r = 0; r < 3; ++r) {
                    f[r].resize(n + 2);
                    std::vector<uint16_t> line(n + 2);
                    for (auto &v : line)
                        v = static_cast<uint16_t>(any(rng));
                    const std::vector<uint8_t> line8 = low_bytes(line);
                    if (depth == 8)
                        k->to_float8(line8.data(), f[r].data(), n + 2, scale);
                    else
                        k->to_float16(line.data(), f[r].data(), n + 2, scale);
                    for (int i = 0; i < n + 2; ++i)
                        convert = convert && f[r][i] == static_cast<float>(line[i]) * scale;
                }
                double s = 0, q = 0, s2 = 0, q2 = 0;
                for (int i = 0; i < n; ++i) {
                    const double gx = f[0][i + 2] - f[0][i] + 2.0 * (f[1][i + 2] - f[1][i]) + f[2][i + 2] - f[2][i];
                    const double gy = f[2][i] - f[0][i] + 2.0 * (f[2][i + 1] - f[0][i + 1]) + f[2][i + 2] - f[0][i + 2];
                    s += std::sqrt(gx * gx + gy * gy);
                    q += gx * gx + gy * gy;
                }
                k->sobel_row(f[0].data(), f[1].data(), f[2].data(), n, &s2, &q2);
                gradient = gradient && std::fabs(s - s2) < 1e-5 * s && std::fabs(q - q2) < 1e-5 * q;
            }
    check(plane, "analysis plane rows match plain loops");
    check(diff, "frame difference sums are exact");
    check(convert && gradient, "Sobel rows match a double-precision reference");
}

static void luminance()
{
    // Reference points from SMPTE ST 2084 / ITU-R BT.2408.
    check(std::fabs(gscope::pq_to_nits(0.5081) - 100) < 0.5 && std::fabs(gscope::pq_to_nits(0.7518) - 1000) < 3
              && std::fabs(gscope::pq_to_nits(1.0) - 10000) < 1e-6 && gscope::pq_to_nits(0.0) == 0,
          "PQ reference points");
    check(std::fabs(gscope::hlg_to_nits(0.75) - 203) < 1.5 && std::fabs(gscope::hlg_to_nits(1.0) - 1000) < 0.1, "HLG reference points");

    // Whole pictures of random colours against plain double-precision arithmetic.
    std::mt19937 rng(5);
    bool exact = true, same = true;
    std::string worst;
    for (gscope_transfer transfer : {GSCOPE_PQ, GSCOPE_HLG})
        for (gscope_chroma chroma : {GSCOPE_400, GSCOPE_420, GSCOPE_422, GSCOPE_444})
            for (int depth : {8, 10, 12})
                for (int variant = 0; variant < 4; ++variant) {
                    const gscope_range range = variant & 1 ? GSCOPE_RANGE_FULL : GSCOPE_RANGE_LIMITED;
                    const bool left = variant > 1 && chroma == GSCOPE_420;
                    const int w = chroma == GSCOPE_444 ? 64 : 77, h = 35, unit = 1 << (depth - 8), top = 256 * unit - 1;
                    const int cw = chroma == GSCOPE_444 ? w : (w + 1) / 2, ch = chroma == GSCOPE_420 ? (h + 1) / 2 : h;
                    std::vector<uint16_t> p[3];
                    std::vector<uint8_t> p8[3];
                    gscope::LightPlane planes[3];
                    for (int i = 0; i < 3; ++i) {
                        const int pw = i ? cw : w, ph = i ? ch : h;
                        std::uniform_int_distribution<int> any(i ? 90 * unit : 0, i ? 166 * unit : top);
                        for (int k = 0; k < pw * ph; ++k)
                            p[i].push_back(static_cast<uint16_t>(any(rng)));
                        p8[i] = low_bytes(p[i]);
                        planes[i] = {depth > 8 ? reinterpret_cast<const uint8_t *>(p[i].data()) : p8[i].data(), pw * (depth > 8 ? 2 : 1), pw, ph};
                    }
                    const bool full = range == GSCOPE_RANGE_FULL, colour = chroma != GSCOPE_400;
                    const auto chroma_at = [&](int i, int x, int y) { // between the samples at even positions
                        const int sx = chroma == GSCOPE_444 ? 1 : 2, sy = chroma == GSCOPE_420 ? 2 : 1;
                        const int x0 = x / sx, x1 = std::min((x + sx - 1) / sx, cw - 1), y0 = y / sy;
                        const int y1 = std::clamp(left && y % 2 == 0 ? y0 - 1 : (y + sy - 1) / sy, 0, ch - 1);
                        const double share = left ? 0.25 : 0.5;
                        const double v = ((p[i][y0 * cw + x0] + p[i][y0 * cw + x1]) * (1 - share) + (p[i][y1 * cw + x0] + p[i][y1 * cw + x1]) * share) / 2;
                        return (v - 128 * unit) / (full ? top : 224.0 * unit);
                    };
                    const auto scene = [&](double s) { // HLG inverse OETF
                        s = std::clamp(s, 0.0, 1.0);
                        return s <= 0.5 ? s * s / 3 : (std::exp((s - 0.55991073) / 0.17883277) + 0.28466892) / 12;
                    };
                    std::vector<double> light;
                    double sum = 0, sum_rgb = 0, peak_rgb = 0;
                    for (int y = 0; y < h; ++y)
                        for (int x = 0; x < w; ++x) {
                            const double l = full ? p[0][y * w + x] / static_cast<double>(top) : (p[0][y * w + x] - 16 * unit) / (219.0 * unit);
                            const double cb = colour ? chroma_at(1, x, y) : 0, cr = colour ? chroma_at(2, x, y) : 0;
                            double c[3] = {l + 1.4746 * cr, l - 0.16455313 * cb - 0.57135313 * cr, l + 1.8814 * cb};
                            for (double &v : c)
                                v = transfer == GSCOPE_PQ ? gscope::pq_to_nits(v) : scene(v);
                            double lum = 0.2627 * c[0] + 0.6780 * c[1] + 0.0593 * c[2], big = std::max({c[0], c[1], c[2]});
                            if (transfer == GSCOPE_HLG) {
                                const double gain = 1000 * std::pow(lum, 0.2);
                                lum *= gain;
                                big *= gain;
                            }
                            light.push_back(lum);
                            sum += lum;
                            sum_rgb += big;
                            peak_rgb = std::max(peak_rgb, big);
                        }
                    std::sort(light.begin(), light.end());
                    const double n = static_cast<double>(light.size());
                    const double want[6] = {sum / n, light.back(), light[static_cast<size_t>(std::ceil(0.01 * n)) - 1],
                                            light[static_cast<size_t>(std::ceil(0.999 * n)) - 1], peak_rgb, sum_rgb / n};
                    gscope_config config;
                    gscope_config_init(&config);
                    config.transfer = transfer;
                    config.chroma = chroma;
                    config.range = range;
                    config.chroma_position = left ? GSCOPE_CHROMA_LEFT : GSCOPE_CHROMA_TOPLEFT;
                    config.bit_depth = static_cast<uint32_t>(depth);
                    const gscope::LightMeter meter(config);
                    gscope_metrics first{};
                    for (const gscope::Kernels *k : paths()) {
                        gscope_metrics m{};
                        gscope::LightMeter::Tally tally;
                        meter.start(tally, h);
                        meter.measure(*k, planes, colour, 13, h, tally); // any division gives the same
                        meter.measure(*k, planes, colour, 0, 13, tally);
                        meter.finish(tally, w, colour, m);
                        const double got[6] = {m.avg_nits, m.peak_nits, m.dark_nits, m.bright_nits, m.peak_rgb_nits, m.avg_rgb_nits};
                        for (int i = 0; i < 6; ++i)
                            if (std::fabs(got[i] - want[i]) > 0.002 * want[i] + 0.0001) {
                                exact = false;
                                worst = ", value " + std::to_string(i) + ": " + std::to_string(got[i]) + " instead of " + std::to_string(want[i]);
                            }
                        if (k == paths().front())
                            first = m;
                        same = same && std::memcmp(&first, &m, sizeof m) == 0;
                    }
                }
    check(exact, ("light of HDR colours matches a double-precision reference" + worst).c_str());
    check(same, "light of HDR colours is the same on every path");
}
#endif

static void api()
{
    gscope_config c;
    gscope_config_init(&c);
    gscope_context *ctx = nullptr;
    check(gscope_open(&c, &ctx) == GSCOPE_ERR_ARGUMENT && !ctx, "open rejects a missing frame size");
    c.width = 101; // odd size, smaller than four blocks
    c.height = 67;
    c.threads = 3;
    check(gscope_open(&c, &ctx) == GSCOPE_OK, "open");
    uint32_t cols, rows;
    const size_t blocks = gscope_block_count(ctx, &cols, &rows);
    check(cols == 4 && rows == 3 && blocks == 12, "partial blocks are counted");

    gscope_metrics m;
    check(gscope_pull(ctx, 1, &m, nullptr) == GSCOPE_END, "pull on an empty queue ends");
    std::vector<uint8_t> luma(128 * 67), chroma(64 * 34, 128);
    gscope_picture pic{};
    pic.plane[0] = luma.data();
    pic.plane[1] = pic.plane[2] = chroma.data();
    pic.stride[0] = 128;
    pic.stride[1] = pic.stride[2] = 64;
    bool ok = true;
    for (int f = 0; f < 20; ++f) {
        for (int y = 0; y < 67; ++y)
            for (int x = 0; x < 101; ++x)
                luma[y * 128 + x] = static_cast<uint8_t>(128 + 60 * std::sin((x + 4 * f) * 0.21) * std::cos((x + 4 * f) * 0.043 + y * 0.17));
        ok = ok && gscope_push(ctx, &pic) == GSCOPE_OK;
    }
    std::vector<float> e(blocks), tc(blocks);
    std::vector<int16_t> mx(blocks), my(blocks);
    gscope_maps maps{};
    maps.spatial = e.data();
    maps.temporal = tc.data();
    maps.mv_x = mx.data();
    maps.mv_y = my.data();
    for (uint64_t f = 0; f < 20; ++f) {
        ok = ok && gscope_pull(ctx, 1, &m, &maps) == GSCOPE_OK && m.frame == f;
        if (f)
            ok = ok && mx[5] == 4 && my[5] == 0 && m.temporal < 0.3 * m.spatial;
    }
    check(ok, "a 4-pixel pan gives vector (4, 0) and a low temporal score, in push order");
    pic.plane[1] = nullptr;
    check(gscope_push(ctx, &pic) == GSCOPE_ERR_ARGUMENT, "push rejects a missing plane");
    pic.plane[1] = chroma.data();
    for (int f = 0; f < 4; ++f)
        gscope_push(ctx, &pic);
    gscope_close(ctx); // with results still pending
    gscope_close(nullptr);
    check(true, "close with pending frames");
}

// The ways an encoder or decoder can hand over pictures. All must give the same scores.
struct Feed {
    int depth;
    bool semiplanar, high_bits, borrow, siti;
};

static std::atomic<int> released{0};

// Scores of 24 frames: one thread pushes while another pulls.
static std::vector<double> scores(const Feed &feed)
{
    constexpr int W = 98, H = 66, CW = W / 2, CH = H / 2, kFrames = 24;
    gscope_config c;
    gscope_config_init(&c);
    c.width = W;
    c.height = H;
    c.bit_depth = static_cast<uint32_t>(feed.depth);
    c.threads = 3;
    c.layout = feed.semiplanar ? GSCOPE_SEMIPLANAR : GSCOPE_PLANAR;
    c.high_bits = feed.high_bits;
    c.analyse_siti = feed.siti;
    gscope_context *ctx = nullptr;
    if (gscope_open(&c, &ctx) != GSCOPE_OK)
        return {};

    struct Buffer {
        std::vector<uint16_t> plane[3];
        std::atomic<bool> released{false};
    };
    std::vector<Buffer> buffers(kFrames);
    const int bytes = feed.depth > 8 ? 2 : 1, up = feed.high_bits ? 16 - feed.depth : 0;
    bool ok = true;
    std::thread pusher([&] {
        for (int f = 0; f < kFrames; ++f) {
            Buffer &b = buffers[f];
            gscope_picture pic{};
            for (int i = 0; i < (feed.semiplanar ? 2 : 3); ++i) {
                const bool pairs = i && feed.semiplanar;
                const int w = i ? CW * (pairs ? 2 : 1) : W, h = i ? CH : H, stride = w + 6;
                b.plane[i].resize(static_cast<size_t>(stride) * h);
                auto *narrow = reinterpret_cast<uint8_t *>(b.plane[i].data());
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        const int plane = pairs ? 1 + x % 2 : i, at = pairs ? x / 2 : x;
                        const int v = 16 + (at * (5 + plane) + y * 3 + f * 2 + (at * y * (f / 12 + 1)) % 31) % 200;
                        if (bytes == 1)
                            narrow[y * stride + x] = static_cast<uint8_t>(v);
                        else
                            b.plane[i][static_cast<size_t>(y) * stride + x] = static_cast<uint16_t>(v << (feed.depth - 8 + up));
                    }
                pic.plane[i] = b.plane[i].data();
                pic.stride[i] = stride * bytes;
            }
            pic.pts = 1000 + 40 * f;
            pic.user = &b;
            if (feed.borrow)
                pic.release = [](void *user) {
                    auto *buffer = static_cast<Buffer *>(user);
                    for (auto &p : buffer->plane) // a later read would change the scores
                        std::fill(p.begin(), p.end(), uint16_t{0});
                    if (!buffer->released.exchange(true))
                        ++released;
                };
            ok = ok && gscope_push(ctx, &pic) == GSCOPE_OK;
        }
    });
    std::vector<double> out;
    for (int f = 0; f < kFrames;) {
        gscope_metrics m;
        const gscope_status s = gscope_pull(ctx, 1, &m, nullptr);
        if (s == GSCOPE_END) { // the pusher is behind
            std::this_thread::yield();
            continue;
        }
        if (s != GSCOPE_OK || m.pts != 1000 + 40 * f || m.user != &buffers[f])
            break;
        out.insert(out.end(), {m.spatial, m.temporal, m.spatial_u, m.spatial_v, m.level, m.level_u, m.tone_change, m.motion});
        ++f;
    }
    pusher.join();
    gscope_close(ctx);
    if (!ok)
        out.clear();
    return out;
}

static void feeds()
{
    const std::vector<double> want = scores({8, false, false, false, false});
    check(want.size() == 24 * 8, "push and pull from two threads; pts and user pointer come back");
    check(scores({8, true, false, false, false}) == want, "NV12 gives the same scores");
    released = 0;
    check(scores({8, false, false, true, false}) == want && released == 24, "borrowed pictures give the same scores and are released");
    released = 0;
    check(scores({8, false, false, true, true}) == want && released == 24, "pictures are released when they had to be copied");
    const std::vector<double> ten = scores({10, false, false, false, false});
    check(ten.size() == want.size() && scores({10, true, true, false, false}) == ten, "P010 gives the same scores as 10-bit planar");
    released = 0;
    check(scores({10, false, false, true, false}) == ten && released == 24, "borrowed 10-bit pictures");

    // Closing must release pictures that were never analysed.
    gscope_config c;
    gscope_config_init(&c);
    c.width = c.height = 512;
    c.threads = 1;
    c.analyse_chroma = 0;
    gscope_context *ctx = nullptr;
    gscope_open(&c, &ctx);
    std::vector<uint8_t> luma(512 * 512);
    gscope_picture pic{};
    pic.plane[0] = luma.data();
    pic.stride[0] = 512;
    pic.release = [](void *) { ++released; };
    released = 0;
    for (int i = 0; i < 4; ++i)
        gscope_push(ctx, &pic);
    pic.stride[0] = 1;
    const bool refused = gscope_push(ctx, &pic) == GSCOPE_ERR_ARGUMENT;
    gscope_close(ctx);
    check(refused && released == 4, "close releases waiting pictures; a refused push does not release");
}

// Where shots start in a video of 320x180 that `paint` fills sample by sample.
template <class F>
static std::vector<int> shots(int frames, F paint)
{
    constexpr int W = 320, H = 180;
    gscope_config c;
    gscope_config_init(&c);
    c.width = W;
    c.height = H;
    c.analyse_chroma = 0;
    gscope_context *ctx = nullptr;
    gscope_open(&c, &ctx);
    std::vector<uint8_t> luma(W * H);
    gscope_picture pic{};
    pic.plane[0] = luma.data();
    pic.stride[0] = W;
    std::vector<int> starts;
    gscope_metrics m;
    for (int f = 0; f < frames; ++f) {
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                luma[y * W + x] = static_cast<uint8_t>(std::clamp(std::lround(paint(f, x, y)), 0L, 255L));
        gscope_push(ctx, &pic);
        gscope_pull(ctx, 1, &m, nullptr);
        if (m.shot_start)
            starts.push_back(f);
    }
    gscope_close(ctx);
    return starts;
}

static void shot_detection()
{
    const auto scene = [](int s, double x, double y) { // 0 to 200
        return 100 + 60 * std::sin(x * (0.031 + 0.017 * s) + s) * std::cos(y * (0.053 - 0.011 * s))
               + 40 * std::sin(x * (0.21 - 0.05 * s) + y * (0.13 + 0.06 * s));
    };
    const auto gain = [](int f, int from, int length) { return std::clamp((f - from) / static_cast<double>(length), 0.0, 1.0); };
    using Starts = std::vector<int>;
    check(shots(40, [&](int f, int x, int y) { return 16 + scene(f < 20 ? 0 : 1, x + f, y); }) == Starts{0, 20}, "a cut starts a shot");
    bool still = true, through = true;
    for (int length : {12, 25, 50}) {
        const auto fade_out = shots(20 + length + 10, [&](int f, int x, int y) { return 16 + (1 - gain(f, 10, length)) * scene(0, x + f, y); });
        still = still && fade_out == Starts{0};
        const auto both = shots(2 * length + 25, [&](int f, int x, int y) {
            const int black = 5 + length;
            return f < black ? 16 + (1 - gain(f, 5, length)) * scene(0, x + f, y) : 16 + gain(f, black + 5, length) * scene(1, x + f, y);
        });
        through = through && both.size() == 2 && both[1] >= 5 + length && both[1] < 5 + 2 * length;
    }
    check(still, "a fade to black starts none");
    check(through, "a fade through black starts one, when the new picture appears");
    check(shots(70, [&](int f, int x, int y) { return 16 + gain(f, 5, 50) * scene(0, x + f, y); }) == Starts{0}, "nor does a slow fade from black");
    check(shots(40, [&](int f, int x, int y) { return 16 + scene(0, x + f, y) + (f == 20 || f == 21 ? 50 : 0); }) == Starts{0}, "nor does a flash");
    check(shots(40, [&](int f, int x, int y) { // a third of the picture stays
              return 16 + scene(0, x, y) * 0.5 + (x < 210 ? 0.5 * scene(f < 20 ? 1 : 2, x, y) : 0);
          }) == Starts{0, 20}, "a cut within the same setting does");
}

// Mean rate and PSNR of the frames after the first, which comes first.
template <class F>
static std::vector<double> model(float qp, gscope_simd simd, uint32_t threads, int depth, gscope_chroma chroma, int frames, F paint)
{
    constexpr int W = 150, H = 100;
    gscope_config c;
    gscope_config_init(&c);
    c.width = W;
    c.height = H;
    c.bit_depth = static_cast<uint32_t>(depth);
    c.chroma = chroma;
    c.qp = qp;
    c.simd = simd;
    c.threads = threads;
    gscope_context *ctx = nullptr;
    if (gscope_open(&c, &ctx) != GSCOPE_OK)
        return {};
    std::vector<double> out;
    for (int f = 0; f < frames; ++f) {
        std::vector<uint8_t> narrow[3];
        std::vector<uint16_t> wide[3];
        gscope_picture pic{};
        for (int i = 0; i < 3; ++i) {
            const int w = i && chroma != GSCOPE_444 ? W / 2 : W, h = i && chroma == GSCOPE_420 ? H / 2 : H;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const auto v = static_cast<uint8_t>(paint(f, x * W / w, y * H / h) * (i ? 0.5 : 1.0));
                    narrow[i].push_back(v);
                    wide[i].push_back(static_cast<uint16_t>(v << (depth - 8)));
                }
            pic.plane[i] = depth > 8 ? static_cast<const void *>(wide[i].data()) : narrow[i].data();
            pic.stride[i] = w * (depth > 8 ? 2 : 1);
        }
        gscope_metrics m;
        gscope_push(ctx, &pic);
        gscope_pull(ctx, 1, &m, nullptr);
        out.insert(out.end(), {m.rate, m.psnr});
    }
    gscope_close(ctx);
    return out;
}

static void encoder_model()
{
    const auto texture = [](double x, double y) { return 120 + 50 * std::sin(0.4 * x + 0.1 * y) * std::cos(0.33 * y) + 20 * std::sin(1.3 * x); };
    const auto pan = [&](int f, int x, int y) { return texture(x + 5 * f, y - 3 * f); };
    const auto half = [&](int f, int x, int y) { return texture(x + 2.5 * f, y); };
    const auto still = [&](int, int x, int y) { return texture(x, y); };
    const auto noise = [](int f, int x, int y) { return 64 + (static_cast<unsigned>(x * 7919 + y * 104729 + f * 1299709) * 2654435761u >> 25); };

    const auto want = model(27, GSCOPE_SIMD_AUTO, 1, 8, GSCOPE_420, 4, pan);
    bool same = want.size() == 8;
    for (const gscope_simd s : {GSCOPE_SIMD_BASELINE, GSCOPE_SIMD_AVX2, GSCOPE_SIMD_AVX512})
        for (const uint32_t threads : {1u, 5u}) {
            const auto got = model(27, s, threads, 8, GSCOPE_420, 4, pan);
            same = same && (got.empty() || got == want); // empty: not on this processor
        }
    check(same, "encoder model: the same on every code path, for any number of threads");
    check(model(27, GSCOPE_SIMD_AUTO, 2, 10, GSCOPE_420, 4, pan) == want && model(27, GSCOPE_SIMD_AUTO, 2, 12, GSCOPE_420, 4, pan) == want,
          "encoder model: the same for 8, 10 and 12 bit");
    check(model(27, GSCOPE_SIMD_AUTO, 2, 8, GSCOPE_422, 2, pan).size() == 4 && model(27, GSCOPE_SIMD_AUTO, 2, 8, GSCOPE_444, 2, pan)[2] < want[0]
              && model(27, GSCOPE_SIMD_AUTO, 2, 8, GSCOPE_400, 2, pan)[0] < want[0],
          "encoder model: other chroma formats");

    bool falls = true;
    std::vector<double> before = model(5, GSCOPE_SIMD_AUTO, 1, 8, GSCOPE_420, 3, noise);
    for (const float qp : {17.0f, 27.0f, 37.0f, 47.0f}) {
        const auto now = model(qp, GSCOPE_SIMD_AUTO, 1, 8, GSCOPE_420, 3, noise);
        for (size_t i = 0; i < now.size(); ++i)
            falls = falls && now[i] < before[i];
        before = now;
    }
    check(falls, "encoder model: a higher QP costs fewer bits and more quality");
    const auto quiet = model(27, GSCOPE_SIMD_AUTO, 1, 8, GSCOPE_420, 3, still), soft = model(27, GSCOPE_SIMD_AUTO, 1, 8, GSCOPE_420, 3, half);
    check(quiet[2] < 0.002 && std::fabs(quiet[3] - quiet[1]) < 0.5, "encoder model: a still picture costs nothing and keeps its quality");
    check(want[4] < 0.4 * want[0] && soft[2] < 0.5 * soft[0], "encoder model: whole and half samples of motion are predicted");
    check(model(0.5f, GSCOPE_SIMD_AUTO, 1, 8, GSCOPE_420, 1, still).empty() && model(52, GSCOPE_SIMD_AUTO, 1, 8, GSCOPE_420, 1, still).empty()
              && model(0, GSCOPE_SIMD_AUTO, 1, 8, GSCOPE_420, 1, still) == std::vector<double>{0, 0},
          "encoder model: off by default, wrong QP refused");
}

#ifndef GSCOPE_API_ONLY
// An intra picture of one block against the definition in double precision.
static void model_reference()
{
    constexpr int B = gscope::kModelBlock;
    const double step = std::pow(2.0, (27 - 4) / 6.0), pi = std::acos(-1.0);
    gscope::ModelPlane p;
    p.shape(B, B, B, B, 1, 1);
    std::mt19937 rng(5);
    std::vector<double> v(B * B);
    for (int y = 0; y < B; ++y)
        for (int x = 0; x < B; ++x) {
            const int s = static_cast<int>(500 + 300 * std::sin(0.3 * x) * std::cos(0.2 * y)) + static_cast<int>(rng() % 120);
            *p.at(x, y) = static_cast<uint16_t>(s);
            v[y * B + x] = s / 4.0;
        }
    double best_cost = 1e30, bits = 0, error = 0;
    for (const int n : {8, 16}) {
        double b = 0, e = 0;
        for (int y0 = 0; y0 < B; y0 += n)
            for (int x0 = 0; x0 < B; x0 += n) {
                double block = 0;
                for (int k = 1; k < n * n; ++k) {
                    double c = 0;
                    for (int i = 0; i < n * n; ++i)
                        c += v[(y0 + i / n) * B + x0 + i % n] * std::cos(pi * (2 * (i % n) + 1) * (k % n) / (2.0 * n)) * std::cos(pi * (2 * (i / n) + 1) * (k / n) / (2.0 * n));
                    c = std::fabs(c) * std::sqrt((k % n ? 2.0 : 1.0) / n) * std::sqrt((k / n ? 2.0 : 1.0) / n) / step;
                    const double level = std::floor(c + 1.0 / 3);
                    e += (c - level) * (c - level);
                    block += level > 0 ? 4 + 1.5 * std::log2(level) : 0;
                }
                b += block > 0 ? block + 2 : 0;
            }
        if (e + 0.13386 * b < best_cost) {
            best_cost = e + 0.13386 * b;
            bits = b + 12;
            error = e;
        }
    }
    bool ok = true;
    for (const gscope::Kernels *k : paths()) {
        float b = 0, e = 0;
        gscope::ModelJob job{};
        job.current[0] = &p;
        job.columns = job.rows = 1;
        job.step = static_cast<float>(step);
        job.bits = &b;
        job.error = &e;
        k->model(job, 1, 0, 1);
        ok = ok && std::fabs(b - bits) < 0.002 * bits && std::fabs(e - error) < 0.002 * error;
    }
    check(ok, "encoder model: bits and error of a block follow the definition");
}
#endif

// Scores of the second of two frames, 8-bit 4:2:0.
template <class F>
static gscope_metrics second(int colour, F paint)
{
    constexpr int W = 130, H = 98;
    gscope_config c;
    gscope_config_init(&c);
    c.width = W;
    c.height = H;
    c.analyse_chroma = colour;
    gscope_context *ctx = nullptr;
    gscope_metrics m{};
    if (gscope_open(&c, &ctx) != GSCOPE_OK)
        return m;
    for (int f = 0; f < 2; ++f) {
        std::vector<uint8_t> plane[3];
        gscope_picture pic{};
        for (int i = 0; i < 3; ++i) {
            const int w = i ? W / 2 : W, h = i ? H / 2 : H;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    plane[i].push_back(static_cast<uint8_t>(paint(f, i, x, y)));
            pic.plane[i] = plane[i].data();
            pic.stride[i] = w;
        }
        gscope_push(ctx, &pic);
        gscope_pull(ctx, 1, &m, nullptr);
    }
    gscope_close(ctx);
    return m;
}

static void scores()
{
    const auto noise = [](int f, int x, int y) { return static_cast<int>(static_cast<unsigned>(x * 7919 + y * 104729 + f * 1299709) * 2654435761u >> 26); };
    const auto stripes = second(1, [](int, int plane, int x, int) { return plane ? 128 : 100 + 40 * (x & 1); });
    check(stripes.spatial > 0.05 && stripes.temporal == 0.0, "scores: spatial sees texture that halving the picture hides");
    const auto tint = [&](int f, int plane, int x, int y) { return plane ? 90 + noise(f, x, y) : 100; };
    const auto with = second(1, tint), without = second(0, tint);
    check(with.spatial > 0.05 && with.temporal > 0.05 && without.spatial == 0.0 && without.temporal == 0.0, "scores: detail and change of colour count");
    const auto wave = [](double x, double y) { return 120 + 35 * std::sin(0.35 * x) * std::cos(0.3 * y) + 45 * std::sin(0.09 * x + 0.13 * y); };
    // 8 luma samples are 2 samples of the halved chroma planes.
    const auto moving = second(1, [&](int f, int plane, int x, int y) { return plane ? wave(2 * x + 8 * f, 2 * y) : wave(x + 8 * f, y); });
    const auto changing = second(1, [&](int f, int plane, int x, int y) { return plane ? wave(2 * x + 41 * f, 2 * y + 17 * f) : wave(x + 8 * f, y); });
    check(moving.temporal < 0.5 * moving.spatial && moving.temporal < 0.7 * changing.temporal, "scores: chroma is predicted with the vectors of luma");
}

static void offsets()
{
    gscope_config c;
    gscope_config_init(&c);
    c.width = 100;
    c.height = 70;
    c.block_size = 16;
    gscope_context *ctx = nullptr;
    gscope_open(&c, &ctx);
    std::vector<float> map(gscope_block_count(ctx, nullptr, nullptr), 0.49f); // 7 x 5
    map[0] = 1.99f;
    bool ok = true;
    for (uint32_t unit : {8u, 16u, 32u, 64u}) {
        const size_t count = gscope_qp_offsets(ctx, map.data(), unit, 1.0f, nullptr);
        ok = ok && count == static_cast<size_t>((100 + unit - 1) / unit) * ((70 + unit - 1) / unit);
        std::vector<float> o(count);
        gscope_qp_offsets(ctx, map.data(), unit, 1.0f, o.data());
        double sum = 0;
        for (float v : o)
            sum += v;
        ok = ok && std::fabs(sum) < 1e-3 && o[0] > o[count - 1];
        if (unit <= 16) // 0.5 to 2 is two doublings
            ok = ok && std::fabs(o[0] - o[count - 1] - 2.0f) < 1e-4f;
    }
    check(ok, "QP offsets: size, mean 0, one step per doubling");
    check(!gscope_qp_offsets(ctx, map.data(), 12, 1.0f, nullptr) && !gscope_qp_offsets(ctx, nullptr, 16, 1.0f, nullptr),
          "QP offsets reject bad arguments");
    gscope_close(ctx);
}

int main()
{
#ifndef GSCOPE_API_ONLY
    kernels();
    rows();
    luminance();
    model_reference();
#endif
    api();
    feeds();
    shot_detection();
    encoder_model();
    scores();
    offsets();
    return failures != 0;
}
