// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#include "garudascope/garudascope.h"
#include "input.h"
#include "report.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

volatile std::sig_atomic_t g_interrupted = 0;

const char kHelp[] = R"(Usage: garudascope --input <file> [options]

Input
  --input <file>                    Y4M or raw YUV file, or - for standard input
  --y4m                             Read standard input as Y4M
  --size <W>x<H>                    Frame size (raw YUV)
  --depth <8|10|12>                 Bit depth (raw YUV)
  --chroma <400|420|422|444>        Chroma format (raw YUV)
  --fps <rate>                      Frame rate; read from Y4M when present
  --range <limited|full>            Signal range; read from Y4M when present, else limited
  --start <n>                       Skip the first n frames
  --count <n>                       Analyse at most n frames

Analysis
  --block <8|16|32|64>              Block size in luma samples (default 32)
  --quant-step <q>                  Quantiser step the estimate refers to (default 10)
  --coring <t>                      Ignore coefficients below t, e.g. 4 for film grain
  --full-res                        Analyse at full instead of half resolution
  --luma-only                       Skip the chroma planes
  --qp <1..51>                      Also estimate bitrate and PSNR of an encode with this QP
  --siti                            Also compute SI and TI (ITU-T P.910)
  --transfer <pq|hlg|sdr>           Enable luminance metrics for HDR video
  --chroma-position <topleft|left>  Position of 4:2:0 chroma, for luminance (default topleft)
  --threads <n>                     Worker threads (default: all)
  --device <cpu|cuda|opencl|auto>   Where to analyse (default cpu; same results)
  --gpu <n>                         Which device, see --list-devices (default 0)
  --simd <auto|baseline|avx2|avx512>
                                    CPU code path (default auto; same results)

Output
  --frames-csv <file>               Per frame
  --segments-csv <file>             Per segment
  --segment-length <seconds>        Segment length (default 1)
  --shots-csv <file>                Per shot
  --siti-csv <file>                 SI and TI per frame
  --luminance-csv <file>            Luminance per frame
  --report <file>                   Interactive HTML page with charts and heatmap
  --yuview <file>                   Per-block statistics for YUView
  --quiet                           Print errors only

  --benchmark <n>                   Load the frames into memory, then analyse them n times
  --help, --version, --list-devices
)";

struct Options {
    gscope_config config;
    std::string input, frame_csv, segment_csv, shot_csv, siti_csv, hdr_csv, report, yuview;
    bool y4m = false, range_set = false, quiet = false;
    double fps = 0.0, segment_seconds = 1.0;
    uint64_t skip = 0, frames = 0, benchmark = 0;
};

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

double real(const std::string &name, const std::string &text, double low, double high)
{
    char *end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (text.empty() || *end || !(v >= low && v <= high))
        throw UsageError(name + ": invalid value '" + text + "'");
    return v;
}

uint32_t whole(const std::string &name, const std::string &text, uint32_t high = 1000000000)
{
    if (text.empty() || text.size() > 10 || text.find_first_not_of("0123456789") != std::string::npos
        || std::stoull(text) > high)
        throw UsageError(name + ": invalid value '" + text + "'");
    return static_cast<uint32_t>(std::stoull(text));
}

template <class T>
T choice(const std::string &name, const std::string &text, const std::map<std::string, T> &values)
{
    const auto it = values.find(text);
    if (it == values.end())
        throw UsageError(name + ": invalid value '" + text + "'");
    return it->second;
}

// What the library picks for this processor.
std::string fastest_path()
{
    gscope_config c;
    gscope_config_init(&c);
    c.width = c.height = 16;
    c.threads = 1;
    gscope_context *ctx = nullptr;
    const gscope_status status = gscope_open(&c, &ctx);
    const std::string path = status == GSCOPE_OK ? gscope_backend(ctx) : gscope_status_text(status);
    gscope_close(ctx);
    return path;
}

Options parse(int argc, char **argv)
{
    Options o;
    gscope_config_init(&o.config);
    gscope_config &c = o.config;
    using Text = const std::string &;

    const std::map<std::string, std::function<void()>> flags = {
        {"--y4m", [&] { o.y4m = true; }},
        {"--full-res", [&] { c.full_resolution = 1; }},
        {"--luma-only", [&] { c.analyse_chroma = 0; }},
        {"--siti", [&] { c.analyse_siti = 1; }},
        {"--quiet", [&] { o.quiet = true; }},
    };
    const std::map<std::string, std::function<void(Text, Text)>> settings = {
        {"--input", [&](Text, Text v) { o.input = v; }},
        {"--size", [&](Text n, Text v) {
             const size_t x = v.find('x');
             if (x == std::string::npos)
                 throw UsageError(n + ": expected <W>x<H>");
             c.width = whole(n, v.substr(0, x));
             c.height = whole(n, v.substr(x + 1));
         }},
        {"--depth", [&](Text n, Text v) { c.bit_depth = choice<uint32_t>(n, v, {{"8", 8}, {"10", 10}, {"12", 12}}); }},
        {"--chroma", [&](Text n, Text v) {
             c.chroma = choice<gscope_chroma>(n, v, {{"400", GSCOPE_400}, {"420", GSCOPE_420}, {"422", GSCOPE_422}, {"444", GSCOPE_444}});
         }},
        {"--fps", [&](Text n, Text v) { o.fps = real(n, v, 0.001, 10000); }},
        {"--range", [&](Text n, Text v) {
             c.range = choice<gscope_range>(n, v, {{"limited", GSCOPE_RANGE_LIMITED}, {"full", GSCOPE_RANGE_FULL}});
             o.range_set = true;
         }},
        {"--start", [&](Text n, Text v) { o.skip = whole(n, v); }},
        {"--benchmark", [&](Text n, Text v) { o.benchmark = std::max(1u, whole(n, v, 1000000)); }},
        {"--count", [&](Text n, Text v) { o.frames = whole(n, v); }},
        {"--block", [&](Text n, Text v) { c.block_size = choice<uint32_t>(n, v, {{"8", 8}, {"16", 16}, {"32", 32}, {"64", 64}}); }},
        {"--quant-step", [&](Text n, Text v) { c.quant_step = static_cast<float>(real(n, v, 0.5, 255)); }},
        {"--qp", [&](Text n, Text v) { c.qp = static_cast<float>(real(n, v, 1, 51)); }},
        {"--coring", [&](Text n, Text v) { c.coring = static_cast<float>(real(n, v, 0, 255)); }},
        {"--transfer", [&](Text n, Text v) {
             c.transfer = choice<gscope_transfer>(n, v, {{"pq", GSCOPE_PQ}, {"smpte2084", GSCOPE_PQ}, {"hlg", GSCOPE_HLG},
                                                      {"arib-std-b67", GSCOPE_HLG}, {"sdr", GSCOPE_SDR}, {"bt709", GSCOPE_SDR}});
         }},
        {"--device", [&](Text n, Text v) {
             c.device = choice<gscope_device>(n, v, {{"cpu", GSCOPE_DEVICE_CPU}, {"cuda", GSCOPE_DEVICE_CUDA}, {"opencl", GSCOPE_DEVICE_OPENCL}, {"auto", GSCOPE_DEVICE_AUTO}});
         }},
        {"--simd", [&](Text n, Text v) {
             c.simd = choice<gscope_simd>(n, v, {{"auto", GSCOPE_SIMD_AUTO}, {"baseline", GSCOPE_SIMD_BASELINE}, {"avx2", GSCOPE_SIMD_AVX2}, {"avx512", GSCOPE_SIMD_AVX512}});
         }},
        {"--gpu", [&](Text n, Text v) { c.device_index = static_cast<int>(whole(n, v, 255)); }},
        {"--threads", [&](Text n, Text v) { c.threads = whole(n, v, 256); }},
        {"--frames-csv", [&](Text, Text v) { o.frame_csv = v; }},
        {"--segments-csv", [&](Text, Text v) { o.segment_csv = v; }},
        {"--segment-length", [&](Text n, Text v) { o.segment_seconds = real(n, v, 0.001, 1e6); }},
        {"--shots-csv", [&](Text, Text v) { o.shot_csv = v; }},
        {"--siti-csv", [&](Text, Text v) { o.siti_csv = v; c.analyse_siti = 1; }},
        {"--chroma-position", [&](Text n, Text v) {
             c.chroma_position = choice<gscope_chroma_position>(n, v, {{"topleft", GSCOPE_CHROMA_TOPLEFT}, {"left", GSCOPE_CHROMA_LEFT}});
         }},
        {"--luminance-csv", [&](Text, Text v) { o.hdr_csv = v; }},
        {"--report", [&](Text, Text v) { o.report = v; }},
        {"--yuview", [&](Text, Text v) { o.yuview = v; }},
    };

    for (int i = 1; i < argc; ++i) {
        const std::string name = argv[i];
        if (const auto f = flags.find(name); f != flags.end())
            f->second();
        else if (const auto s = settings.find(name); s != settings.end()) {
            if (i + 1 >= argc)
                throw UsageError(name + " needs a value");
            s->second(name, argv[++i]);
        } else
            throw UsageError("unknown option '" + name + "'");
    }
    if (o.input.empty())
        throw UsageError("no input given");
    if (o.input.size() > 4 && o.input.compare(o.input.size() - 4, 4, ".y4m") == 0)
        o.y4m = true;
    if (!o.y4m && !c.width)
        throw UsageError("raw YUV needs --size (or use --y4m)");
    if (o.benchmark && !(o.frame_csv + o.segment_csv + o.shot_csv + o.siti_csv + o.hdr_csv + o.report + o.yuview).empty())
        throw UsageError("--benchmark writes no files");
    if (!o.hdr_csv.empty() && c.transfer == GSCOPE_SDR)
        throw UsageError("--luminance-csv needs --transfer pq or hlg");
    return o;
}

// A CSV file whose rows are either frames or averages over a run of frames.
class Table {
public:
    using Column = std::pair<const char *, double gscope_metrics::*>;
    Table(const std::string &path, const std::string &lead, std::vector<Column> columns)
        : columns_(std::move(columns)), sums_(columns_.size())
    {
        if (path.empty())
            return;
        out_.open(path);
        if (!out_)
            throw std::runtime_error("cannot write '" + path + "'");
        out_ << lead;
        for (const auto &c : columns_)
            out_ << ',' << c.first;
        out_ << '\n';
    }
    void frame(const gscope_metrics &m)
    {
        if (!out_.is_open())
            return;
        out_ << m.frame;
        for (const auto &c : columns_)
            out_ << ',' << m.*c.second;
        out_ << '\n';
    }
    void collect(const gscope_metrics &m)
    {
        if (!count_)
            first_ = m.frame;
        ++count_;
        for (size_t i = 0; i < columns_.size(); ++i)
            sums_[i] += m.*columns_[i].second;
    }
    void flush()
    {
        if (count_ && out_.is_open()) {
            out_ << row_ << ',' << first_ << ',' << count_;
            for (double s : sums_)
                out_ << ',' << s / static_cast<double>(count_);
            out_ << '\n';
        }
        if (count_)
            ++row_;
        count_ = 0;
        sums_.assign(sums_.size(), 0.0);
    }
    uint64_t rows() const { return row_; }
    void finish(const std::string &path)
    {
        if (out_.is_open() && !out_.flush())
            throw std::runtime_error("error while writing '" + path + "'");
    }

private:
    std::ofstream out_;
    std::vector<Column> columns_;
    std::vector<double> sums_;
    uint64_t first_ = 0, count_ = 0, row_ = 0;
};

int run(Options &o)
{
    gscope_config &c = o.config;
    const gscope_range asked = c.range;
    VideoInput input;
    const unsigned workers = c.threads ? c.threads : std::max(1u, std::thread::hardware_concurrency());
    input.open(o.input, o.y4m, c, std::clamp(workers / 3, 1u, 4u));
    if (o.range_set)
        c.range = asked;
    const double fps = o.fps > 0 ? o.fps : input.fps();

    gscope_context *raw = nullptr;
    const gscope_status opened = gscope_open(&c, &raw);
    if (opened != GSCOPE_OK)
        throw std::runtime_error(std::string("cannot start the analyser: ") + gscope_status_text(opened));
    const std::unique_ptr<gscope_context, void (*)(gscope_context *)> ctx(raw, gscope_close);

    std::vector<Table::Column> columns = {{"spatial", &gscope_metrics::spatial}, {"temporal", &gscope_metrics::temporal},
                                          {"level", &gscope_metrics::level}, {"motion", &gscope_metrics::motion},
                                          {"novelty", &gscope_metrics::novelty},
                                          {"tone_change", &gscope_metrics::tone_change}};
    if (c.analyse_chroma && c.chroma != GSCOPE_400)
        columns.insert(columns.end(), {{"spatial_u", &gscope_metrics::spatial_u}, {"spatial_v", &gscope_metrics::spatial_v},
                                       {"level_u", &gscope_metrics::level_u}, {"level_v", &gscope_metrics::level_v}});
    if (c.qp > 0)
        columns.insert(columns.end(), {{"rate", &gscope_metrics::rate}, {"psnr", &gscope_metrics::psnr}});
    Table frames(o.frame_csv, "frame", columns);
    Table segments(o.segment_csv, "segment,first_frame,frames", columns);
    Table shots(o.shot_csv, "shot,first_frame,frames", columns);
    Table siti(o.siti_csv, "frame", {{"SI", &gscope_metrics::SI}, {"TI", &gscope_metrics::TI}});
    Table hdr(o.hdr_csv, "frame", {{"avg_nits", &gscope_metrics::avg_nits}, {"peak_nits", &gscope_metrics::peak_nits},
                                   {"dark_nits", &gscope_metrics::dark_nits}, {"bright_nits", &gscope_metrics::bright_nits},
                                   {"range_stops", &gscope_metrics::range_stops},
                                   {"peak_rgb_nits", &gscope_metrics::peak_rgb_nits},
                                   {"avg_rgb_nits", &gscope_metrics::avg_rgb_nits}});

    uint32_t cols = 0, rows = 0;
    const size_t blocks = gscope_block_count(ctx.get(), &cols, &rows);
    std::unique_ptr<HtmlReport> report;
    if (!o.report.empty())
        report = std::make_unique<HtmlReport>(o.input, c.width, c.height, cols, rows, c.block_size, fps);
    std::ofstream yuview;
    if (!o.yuview.empty()) {
        yuview.open(o.yuview);
        if (!yuview)
            throw std::runtime_error("cannot write '" + o.yuview + "'");
        yuview << "%;syntax-version;v1.2\n%;seq-specs;" << o.input << ";GarudaScope;" << c.width << ';' << c.height
               << ';' << (fps > 0 ? fps : 25) << "\n%;type;0;spatial (milli-bits per sample);range\n%;defaultRange;0;3000;jet\n"
               << "%;type;1;temporal (milli-bits per sample);range\n%;defaultRange;0;3000;jet\n";
    }
    const bool need_maps = report || yuview.is_open();
    std::vector<float> map_spatial(need_maps ? blocks : 0), map_temporal(need_maps ? blocks : 0);
    gscope_maps maps{};
    maps.spatial = map_spatial.data();
    maps.temporal = map_temporal.data();

    // Segment k starts at the first frame at or after k * length seconds.
    const double per_segment = std::max(1.0, o.segment_seconds * (fps > 0 ? fps : 25.0));
    uint64_t segment = 0, finished = 0, pushed = 0;
    double sum_spatial = 0, sum_temporal = 0, max_cll = 0, max_fall = 0;
    const uint64_t known = input.frames() > o.skip ? input.frames() - o.skip : 0;
    const uint64_t expected = (o.frames && (!known || o.frames < known) ? o.frames : known) * std::max<uint64_t>(1, o.benchmark);
    using Clock = std::chrono::steady_clock;
    auto begin = Clock::now(), shown = begin;

    // Returns false when no result is ready.
    const auto drain = [&](bool wait) {
        gscope_metrics m;
        const gscope_status s = gscope_pull(ctx.get(), wait, &m, need_maps ? &maps : nullptr);
        if (s == GSCOPE_AGAIN || s == GSCOPE_END)
            return false;
        if (s != GSCOPE_OK)
            throw std::runtime_error(gscope_status_text(s));
        frames.frame(m);
        siti.frame(m);
        hdr.frame(m);
        if (static_cast<double>(m.frame) >= std::ceil(static_cast<double>(segment + 1) * per_segment - 1e-9)) {
            segments.flush();
            ++segment;
        }
        segments.collect(m);
        if (m.shot_start)
            shots.flush();
        shots.collect(m);
        sum_spatial += m.spatial;
        sum_temporal += m.temporal;
        max_cll = std::max(max_cll, m.peak_rgb_nits);
        max_fall = std::max(max_fall, m.avg_rgb_nits);
        if (report)
            report->add(m, map_spatial, map_temporal);
        if (yuview.is_open())
            for (size_t i = 0; i < blocks; ++i)
                for (int type = 0; type < 2; ++type)
                    yuview << m.frame << ';' << i % cols * c.block_size << ';' << i / cols * c.block_size << ';'
                           << c.block_size << ';' << c.block_size << ';' << type << ';'
                           << std::lround((type ? map_temporal : map_spatial)[i] * 1000.0f) << '\n';
        ++finished;
        const auto now = Clock::now();
        if (!o.quiet && now - shown > std::chrono::milliseconds(500)) {
            shown = now;
            std::cerr << "\r" << finished << (expected ? "/" + std::to_string(expected) : "") << " frames, "
                      << static_cast<int>(static_cast<double>(finished) / std::chrono::duration<double>(now - begin).count())
                      << " fps   " << std::flush;
        }
        return true;
    };

    const auto analyse = [&](const gscope_picture &picture) {
        const gscope_status s = gscope_push(ctx.get(), &picture);
        if (s != GSCOPE_OK)
            throw std::runtime_error(gscope_status_text(s));
        while (drain(false)) {
        }
    };
    // Frames for --benchmark. They are never released, so the input keeps their memory.
    std::vector<gscope_picture> loaded;
    for (uint64_t i = 0; !g_interrupted && (!o.frames || pushed < o.frames); ++i) {
        const gscope_picture *const picture = input.read();
        if (!picture)
            break;
        if (i < o.skip) {
            picture->release(picture->user);
            continue;
        }
        ++pushed;
        if (!o.benchmark) {
            analyse(*picture);
            continue;
        }
        loaded.push_back(*picture);
        loaded.back().release = [](void *) {};
        if (loaded.size() * input.frame_bytes() > (uint64_t{4} << 30))
            throw std::runtime_error("the frames for --benchmark need more than 4 GB of memory; use --count");
    }
    if (!loaded.empty())
        begin = shown = Clock::now();
    for (uint64_t n = 0; n < o.benchmark; ++n)
        for (size_t i = 0; i < loaded.size() && !g_interrupted; ++i)
            analyse(loaded[i]);
    while (drain(true)) {
    }
    segments.flush();
    shots.flush();
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();

    if (!finished)
        throw std::runtime_error("the input has no complete frame to analyse");
    frames.finish(o.frame_csv);
    segments.finish(o.segment_csv);
    shots.finish(o.shot_csv);
    siti.finish(o.siti_csv);
    hdr.finish(o.hdr_csv);
    if (report && !report->write(o.report))
        throw std::runtime_error("cannot write '" + o.report + "'");
    if (yuview.is_open() && !yuview.flush())
        throw std::runtime_error("error while writing '" + o.yuview + "'");
    if (!o.quiet)
        std::cerr << "\rAnalysed " << finished << " frames in " << seconds << " s ("
                  << static_cast<double>(finished) / seconds << " fps, " << gscope_backend(ctx.get())
                  << "): mean spatial " << sum_spatial / static_cast<double>(finished) << ", mean temporal "
                  << sum_temporal / static_cast<double>(finished) << ", " << shots.rows() << " shot(s)\n";
    if (!o.quiet && c.transfer == GSCOPE_PQ && max_cll > 0)
        std::cerr << "MaxCLL " << std::lround(max_cll) << " nits, MaxFALL " << std::lround(max_fall) << " nits\n";
    return g_interrupted ? 130 : 0;
}

} // namespace

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << kHelp;
            return 0;
        }
        if (a == "--list-devices") {
            const std::pair<const char *, gscope_device> kinds[] = {{"cpu", GSCOPE_DEVICE_CPU}, {"cuda", GSCOPE_DEVICE_CUDA},
                                                                    {"opencl", GSCOPE_DEVICE_OPENCL}};
            for (const auto &[name, kind] : kinds)
                for (int index = 0; *gscope_device_name(kind, index); ++index)
                    std::cout << "--device " << name << " --gpu " << index << "   " << gscope_device_name(kind, index) << '\n';
            return 0;
        }
        if (a == "--version") {
            std::cout << "GarudaScope " << gscope_version() << "\nProcessor: " << gscope_cpu() << "\nCode path: " << fastest_path() << '\n';
            return 0;
        }
    }
    std::signal(SIGINT, [](int) { g_interrupted = 1; });
    try {
        Options o = parse(argc, argv);
        return run(o);
    } catch (const UsageError &e) {
        std::cerr << "garudascope: " << e.what() << "\nRun garudascope --help for the options.\n";
        return 2;
    } catch (const std::exception &e) {
        std::cerr << "garudascope: " << e.what() << '\n';
        return 1;
    }
}
