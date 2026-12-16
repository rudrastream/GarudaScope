// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#include "engine.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>

namespace gscope {

namespace {

// Counts samples in four interleaved tables: runs of equal samples would otherwise
// wait for each other's update of the same counter.
class Histogram {
public:
    explicit Histogram(size_t bins) : tables_(4 * bins) {}

    template <class T, class F>
    void add(const T *s, size_t n, F bin)
    {
        uint32_t *t = tables_.data();
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++t[4 * bin(s[i])];
            ++t[4 * bin(s[i + 1]) + 1];
            ++t[4 * bin(s[i + 2]) + 2];
            ++t[4 * bin(s[i + 3]) + 3];
        }
        for (; i < n; ++i)
            ++t[4 * bin(s[i])];
    }
    std::vector<uint32_t> counts() const
    {
        std::vector<uint32_t> out(tables_.size() / 4);
        for (size_t b = 0; b < out.size(); ++b)
            out[b] = tables_[4 * b] + tables_[4 * b + 1] + tables_[4 * b + 2] + tables_[4 * b + 3];
        return out;
    }

private:
    std::vector<uint32_t> tables_;
};

// Edge of a thumbnail cell in luma samples.
int thumbnail_cell(int width, int height)
{
    return std::max(1, std::min(width / 80, height / 45));
}

// How many rows to give a thread at once. `cost` compares the work per sample with that of the
// luma plane. Smaller parts would spend more time on handing over than they gain.
int rows_per_part(double samples_per_row, double cost)
{
    return std::max(1, static_cast<int>(std::lround(160000.0 / (samples_per_row * cost))));
}

// The full-size detail is measured on every fourth block of 16x16, shifted by two in every other row.
constexpr int kSampleStep = 4;
int first_sample(int row)
{
    return row % 2 ? 2 : 0;
}
int sampled_blocks(int columns, int rows)
{
    int count = 0;
    for (int r = 0; r < rows; ++r)
        count += columns > first_sample(r) ? (columns - first_sample(r) + kSampleStep - 1) / kSampleStep : 0;
    return count;
}

// Returns borrowed samples to their owner.
void give_back(FrameTask &t)
{
    if (const auto release = t.release) {
        t.release = nullptr;
        release(t.metrics.user);
    }
}

} // namespace

static_assert(kMaxVector < AnalysisPlane::kPad, "vectors must stay inside the padding");

void AnalysisPlane::shape(int width, int height, int block)
{
    n = block;
    cols = (width + block - 1) / block;
    rows = (height + block - 1) / block;
    stride = cols * n + 2 * kPad;
    data.resize(static_cast<size_t>(stride) * (rows * n + 2 * kPad) + 16); // filters may read a little further
}

// ---------------------------------------------------------------------------
// Shots

bool ShotDetector::Signal::jumps(double value) const
{
    constexpr double kRise = 0.35;
    double level = 0.0;
    for (double v : recent)
        level += v;
    return value - (recent.empty() ? 0.0 : level / static_cast<double>(recent.size())) > kRise;
}

Likeness compare(const Thumbnail &now, const Thumbnail &before)
{
    constexpr int kPatch = 4;      // cells
    constexpr double kFlat = 1.0;  // contrast below this is no structure
    constexpr double kClear = 4.0; // contrast above this is clear structure
    constexpr double kAlike = 0.7; // correlation of patches that show the same
    Likeness out;

    double product = 0.0;
    for (size_t i = 0; i < now.cells.size(); ++i)
        product += (now.cells[i] - now.level) * (before.cells[i] - before.level);
    const double scale = now.contrast * before.contrast * static_cast<double>(now.cells.size());
    out.layout = scale > 1e-6 ? product / scale : 0.0;

    int structured = 0, changed = 0;
    for (int y = 0; y + kPatch <= now.rows; y += kPatch)
        for (int x = 0; x + kPatch <= now.columns; x += kPatch) {
            double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
            for (int j = 0; j < kPatch; ++j)
                for (int i = 0; i < kPatch; ++i) {
                    const size_t at = static_cast<size_t>(y + j) * now.columns + x + i;
                    const double p = now.cells[at], q = before.cells[at];
                    a += p;
                    b += q;
                    aa += p * p;
                    bb += q * q;
                    ab += p * q;
                }
            constexpr double n = kPatch * kPatch;
            const double va = std::max(0.0, aa / n - a / n * (a / n)), vb = std::max(0.0, bb / n - b / n * (b / n));
            const double low = std::min(va, vb), high = std::max(va, vb); // variances
            if (low >= kFlat * kFlat) {
                ++structured;
                changed += ab / n - a / n * (b / n) < kAlike * std::sqrt(va * vb);
            } else if (high >= kClear * kClear) {
                ++structured; // structure came or went
                ++changed;
            }
        }
    out.changed = structured ? static_cast<double>(changed) / structured : 0.0;
    return out;
}

bool ShotDetector::update(uint64_t frame, const Evidence &e)
{
    static constexpr size_t kWindow = 12; // static: MSVC needs it inside the lambda
    constexpr uint64_t kMinLength = 4;
    constexpr double kBlankContrast = 1.0, kBlankDetail = 0.01;

    // Frames without a picture, such as black. Leaving that state takes a little more than
    // entering it, so that noise does not switch back and forth.
    const double slack = blank_ ? 2.0 : 1.0;
    const bool blank = e.contrast < slack * kBlankContrast && e.spatial < slack * kBlankDetail;

    bool start;
    if (frame == 0) {
        start = true;
    } else {
        // A cut makes much of the frame unpredictable at once. Comparing with the recent
        // level keeps fast content from triggering on every frame.
        const bool novel = novelty_.jumps(e.novelty);
        if (blank) {
            start = false; // black belongs to the shot before
        } else if (blank_) {
            start = seen_picture_ || novel; // and the picture after it starts the next one
        } else {
            // Fades, flashes and automatic exposure change the brightness, not the structure.
            const bool light = e.likeness.changed < 0.2
                               || (e.likeness.layout > 0.7 && std::fabs(e.level - level_) > 20.0);
            start = (novel || tone_.jumps(e.tone_change)) && !light;
            // In noise prediction always fails, so nothing jumps. A cut still changes the layout.
            start = start || (e.novelty > 0.65 && e.likeness.layout < 0.3 && e.likeness.changed > 0.7
                              && std::min(e.contrast, contrast_) >= kBlankContrast);
        }
        start = start && frame - last_start_ >= kMinLength;
    }
    blank_ = blank;
    seen_picture_ = seen_picture_ || !blank;
    level_ = e.level;
    contrast_ = e.contrast;

    if (start) {
        novelty_.recent.clear();
        tone_.recent.clear();
        last_start_ = frame;
        return true;
    }
    const auto remember = [](Signal &s, double v) {
        s.recent.push_back(v);
        if (s.recent.size() > kWindow)
            s.recent.pop_front();
    };
    remember(novelty_, e.novelty);
    remember(tone_, e.tone_change);
    return false;
}

// ---------------------------------------------------------------------------
// Set-up

AcceleratorSetup Engine::accelerator_setup(const gscope_config &c)
{
    const bool half = !c.full_resolution;
    const int edge = static_cast<int>(c.block_size) >> (half ? 1 : 0);
    const int shift = static_cast<int>(c.bit_depth) + (half ? 2 : 0) - 10;
    const auto shape = [&](uint32_t width, uint32_t height) {
        const int w = static_cast<int>(width), h = static_cast<int>(height);
        return PlaneShape{w, h, half ? (w + 1) / 2 : w, half ? (h + 1) / 2 : h, half, shift};
    };
    const auto blocks = [&](int samples) { return (samples + edge - 1) / edge; };

    AcceleratorSetup s{};
    s.luma = shape(c.width, c.height);
    if (c.chroma != GSCOPE_400 && c.analyse_chroma)
        s.chroma = shape(c.chroma == GSCOPE_444 ? c.width : (c.width + 1) / 2,
                         c.chroma == GSCOPE_420 ? (c.height + 1) / 2 : c.height);
    s.columns = blocks(s.luma.out_w);
    s.rows = blocks(s.luma.out_h);
    s.chroma_columns = blocks(s.chroma.out_w);
    s.chroma_rows = blocks(s.chroma.out_h);
    s.block = edge;
    s.bytes = c.bit_depth > 8 ? 2 : 1;
    s.cost = cost_params(edge, c.quant_step, c.coring);
    return s;
}

Engine::Engine(const gscope_config &config, std::unique_ptr<Accelerator> accelerator)
    : cfg_(config), k_(*find_kernels(config.simd)), accelerator_(std::move(accelerator)),
      backend_(accelerator_ ? accelerator_->name() : std::string("CPU, ") + k_.name),
      half_(!config.full_resolution),
      cost_(cost_params(static_cast<int>(config.block_size) >> (half_ ? 1 : 0), config.quant_step, config.coring)),
      detail_cost_{cost_params(16, config.quant_step, config.coring), cost_params(8, config.quant_step, config.coring)},
      bytes_(config.bit_depth > 8 ? 2 : 1)
{
    const int w = static_cast<int>(cfg_.width), h = static_cast<int>(cfg_.height);
    if (cfg_.chroma != GSCOPE_400) {
        cw_ = cfg_.chroma == GSCOPE_444 ? w : (w + 1) / 2;
        ch_ = cfg_.chroma == GSCOPE_420 ? (h + 1) / 2 : h;
        chroma_share_ = cfg_.chroma == GSCOPE_444 ? 1.0 : cfg_.chroma == GSCOPE_422 ? 0.5 : 0.25;
    }
    const int b = static_cast<int>(cfg_.block_size);
    cols_ = (w + b - 1) / b;
    rows_ = (h + b - 1) / b;
    if (cfg_.transfer != GSCOPE_SDR)
        light_ = std::make_unique<LightMeter>(cfg_);

    // Long parts first, so that short ones fill the gaps at the end.
    if (light_)
        add_parts(Part::Light, h, w, cw_ && cfg_.analyse_chroma ? 8.0 : 3.0);
    if (cfg_.analyse_siti)
        add_parts(Part::Edges, h - 2, w, 2.0);
    const double work = (half_ ? 1.0 : 4.0) * (accelerator_ ? 0.3 : 1.0);
    add_parts(Part::Luma, rows_, static_cast<double>(w) * b, work);
    if (colour())
        for (const Part::Kind kind : {Part::Cb, Part::Cr})
            add_parts(kind, (ch_ + b - 1) / b, static_cast<double>(cw_) * b, work);
    if (half_)
        add_parts(Part::Detail, h / 16, static_cast<double>(w) * 16, 1.5);
    if (cfg_.qp > 0.0f) {
        model_cols_ = (w + kModelBlock - 1) / kModelBlock;
        model_rows_ = (h + kModelBlock - 1) / kModelBlock;
        add_parts(Part::Copy, model_rows_, static_cast<double>(w) * kModelBlock, 0.3);
        if (cw_ && cfg_.analyse_chroma)
            for (const Part::Kind kind : {Part::CopyCb, Part::CopyCr})
                add_parts(kind, model_rows_, static_cast<double>(cw_) * kModelBlock, 0.3);
    }
    add_parts(Part::Cells, h / thumbnail_cell(w, h), static_cast<double>(w) * thumbnail_cell(w, h), 0.25);
    search_rows_ = rows_per_part(static_cast<double>(w) * b, half_ ? 1.5 : 6.0);

    unsigned count = cfg_.threads ? cfg_.threads : std::max(1u, std::thread::hardware_concurrency());
    // Device workers mostly wait, so a few are enough to keep the device busy.
    if (accelerator_ && !cfg_.threads)
        count = std::clamp(count, 2u, 4u);
    count = std::min(count, 256u);
    for (unsigned i = 0; i < count; ++i) {
        scratch_.push_back(std::make_unique<Scratch>());
        if (accelerator_)
            scratch_.back()->lane = accelerator_->make_lane();
    }
    queue_limit_ = count + 2;
    threads_count_ = count;
    try {
        for (unsigned i = 0; i < count; ++i)
            threads_.emplace_back(&Engine::worker, this, std::ref(*scratch_[i]));
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        work_cv_.notify_all();
        for (auto &t : threads_)
            t.join();
        throw;
    }
}

void Engine::add_parts(Part::Kind kind, int rows, double samples_per_row, double cost)
{
    const int step = rows_per_part(samples_per_row, cost);
    for (int from = 0; from < rows; from += step)
        parts_.push_back({kind, from, std::min(from + step, rows)});
}

Engine::~Engine()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        queue_.clear();
    }
    work_cv_.notify_all();
    for (auto &t : threads_)
        t.join();
    for (const auto &t : ordered_)
        give_back(*t); // pictures that no worker got to
}

// ---------------------------------------------------------------------------
// Push and pull

std::shared_ptr<FrameTask> Engine::take_task()
{
    std::lock_guard<std::mutex> lock(mutex_);
    // Only the pool refers to a task once its successor has finished with it.
    for (size_t i = 0; i < pool_.size(); ++i)
        if (pool_[i].use_count() == 1) {
            auto t = std::move(pool_[i]);
            pool_.erase(pool_.begin() + static_cast<ptrdiff_t>(i));
            t->metrics = {};
            t->spatial_done = t->done = t->failed = false;
            return t;
        }
    return std::make_shared<FrameTask>();
}

// Reading the caller's memory saves a copy. It is possible when the samples are in the
// expected form and nothing needs them after the spatial stage.
bool Engine::can_borrow(const gscope_picture &pic) const
{
    if (!pic.release || cfg_.analyse_siti || cfg_.layout != GSCOPE_PLANAR || (cfg_.high_bits && bytes_ == 2))
        return false;
    for (int i = 0; i < 3 && bytes_ == 2; ++i)
        if (reinterpret_cast<uintptr_t>(pic.plane[i]) % 2 || pic.stride[i] % 2)
            return false;
    for (int i = 0; accelerator_ && i < (cw_ && cfg_.analyse_chroma ? 3 : 1); ++i)
        if (pic.stride[i] != static_cast<ptrdiff_t>(i ? cw_ : static_cast<int>(cfg_.width)) * bytes_)
            return false; // devices take whole planes
    return true;
}

void Engine::copy_samples(FrameTask &t, const gscope_picture &pic) const
{
    const int shift = cfg_.high_bits && bytes_ == 2 ? 16 - static_cast<int>(cfg_.bit_depth) : 0;
    const bool pairs = cfg_.layout == GSCOPE_SEMIPLANAR;
    for (int i = 0; i < (cw_ && cfg_.analyse_chroma ? 3 : 1); ++i) {
        const int w = i ? cw_ : static_cast<int>(cfg_.width), h = i ? ch_ : static_cast<int>(cfg_.height);
        const size_t row = static_cast<size_t>(w) * bytes_;
        t.samples[i].resize(row * h);
        t.plane[i] = {t.samples[i].data(), static_cast<ptrdiff_t>(row)};
    }
    for (int i = 0; i < (cw_ && cfg_.analyse_chroma ? pairs ? 2 : 3 : 1); ++i) {
        const int w = i ? cw_ : static_cast<int>(cfg_.width), h = i ? ch_ : static_cast<int>(cfg_.height);
        const size_t row = static_cast<size_t>(w) * bytes_;
        const auto *src = static_cast<const uint8_t *>(pic.plane[i]);
        for (int y = 0; y < h; ++y, src += pic.stride[i]) {
            uint8_t *to = t.samples[i].data() + y * row;
            if (i && pairs)
                k_.split(src, to, t.samples[2].data() + y * row, w, bytes_, shift);
            else if (shift)
                k_.shift_down(src, to, w, shift);
            else
                std::memcpy(to, src, row);
        }
    }
}

gscope_status Engine::push(const gscope_picture &pic)
{
    const bool chroma = cw_ && cfg_.analyse_chroma, pairs = cfg_.layout == GSCOPE_SEMIPLANAR;
    for (int i = 0; i < (chroma ? pairs ? 2 : 3 : 1); ++i) {
        const ptrdiff_t samples = i ? (pairs ? 2 : 1) * cw_ : static_cast<ptrdiff_t>(cfg_.width);
        if (!pic.plane[i] || std::abs(pic.stride[i]) < samples * bytes_)
            return GSCOPE_ERR_ARGUMENT;
    }

    auto t = take_task();
    t->metrics.pts = pic.pts;
    t->metrics.user = pic.user;
    const bool borrow = can_borrow(pic);
    if (borrow)
        for (int i = 0; i < (chroma ? 3 : 1); ++i)
            t->plane[i] = {static_cast<const uint8_t *>(pic.plane[i]), pic.stride[i]};
    else
        copy_samples(*t, pic);

    std::unique_lock<std::mutex> lock(mutex_);
    space_cv_.wait(lock, [&] { return queue_.size() < queue_limit_; });
    t->release = borrow ? pic.release : nullptr;
    t->index = pushed_;
    t->metrics.frame = pushed_;
    t->previous = last_;
    ordered_.push_back(t);
    queue_.push_back(t);
    last_ = std::move(t);
    ++pushed_;
    lock.unlock();
    work_cv_.notify_one();
    if (pic.release && !borrow)
        pic.release(pic.user);
    return GSCOPE_OK;
}

gscope_status Engine::pull(bool wait, gscope_metrics &metrics, const gscope_maps *maps)
{
    std::unique_lock<std::mutex> lock(mutex_);
    if (ordered_.empty())
        return GSCOPE_END;
    if (!ordered_.front()->done) {
        if (!wait)
            return GSCOPE_AGAIN;
        state_cv_.wait(lock, [&] { return ordered_.front()->done; });
    }
    auto t = std::move(ordered_.front());
    ordered_.pop_front();
    const bool failed = t->failed;
    lock.unlock();

    if (!failed) {
        t->metrics.shot_start = shots_.update(
            t->index, {t->metrics.novelty, t->metrics.tone_change, t->texture, t->thumbnail.level,
                       t->thumbnail.contrast, t->likeness});
        metrics = t->metrics;
        if (maps) {
            const auto copy = [](auto *dst, const auto &src) {
                if (dst)
                    std::copy(src.begin(), src.end(), dst);
            };
            copy(maps->spatial, t->spatial);
            copy(maps->temporal, t->temporal);
            copy(maps->mv_x, t->mv_x);
            copy(maps->mv_y, t->mv_y);
        }
    }
    lock.lock();
    pool_.push_back(std::move(t));
    return failed ? GSCOPE_ERR_INTERNAL : GSCOPE_OK;
}

// ---------------------------------------------------------------------------
// Workers. With many frames waiting, each thread analyses frames of its own, which needs the least
// coordination. Threads without a frame help with those in progress, so a single frame is fast, too.
// Frames start in order, so the previous frame's spatial step is always finished or running: waiting
// for it cannot deadlock. Parts of a batch never wait for anything.

void Engine::worker(Scratch &scratch)
{
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        while (!stop_ && queue_.empty()) {
            if (Batch *const b = open_batch()) {
                help(*b, lock);
            } else {
                ++idle_;
                work_cv_.wait(lock);
                --idle_;
            }
        }
        if (stop_)
            return;
        auto t = std::move(queue_.front());
        queue_.pop_front();
        lock.unlock();
        space_cv_.notify_one();

        bool ok = true;
        try {
            spatial(*t, scratch);
        } catch (...) {
            ok = false;
        }
        give_back(*t);

        lock.lock();
        t->spatial_done = true;
        t->failed = !ok;
        t->ready.notify_one();
        if (t->previous) {
            FrameTask &prev = *t->previous;
            while (!prev.spatial_done) {
                if (Batch *const b = open_batch())
                    help(*b, lock);
                else
                    prev.ready.wait(lock);
            }
            ok = ok && !prev.failed;
        }
        lock.unlock();
        if (ok) {
            try {
                temporal(*t, scratch);
            } catch (...) {
                ok = false;
            }
        }
        lock.lock();
        t->previous.reset();
        t->failed = !ok;
        t->done = true;
        if (!ordered_.empty() && ordered_.front() == t)
            state_cv_.notify_one();
    }
}

// The oldest step that still has parts to give away. Needs the lock.
Batch *Engine::open_batch() const
{
    for (Batch *b : batches_)
        if (b->next.load(std::memory_order_relaxed) < b->parts)
            return b;
    return nullptr;
}

// Takes parts until none is left. Called and left with the lock.
void Engine::help(Batch &batch, std::unique_lock<std::mutex> &lock)
{
    ++batch.helpers;
    lock.unlock();
    std::exception_ptr error;
    try {
        for (int i; (i = batch.next.fetch_add(1, std::memory_order_relaxed)) < batch.parts;)
            (*batch.run)(i);
    } catch (...) {
        error = std::current_exception();
        batch.next.store(batch.parts, std::memory_order_relaxed);
    }
    lock.lock();
    if (error && !batch.error)
        batch.error = error;
    if (--batch.helpers == 0)
        batch.left.notify_one();
}

// Runs run(0) to run(parts - 1), on this thread and on those that have nothing else to do.
void Engine::divide(int parts, const std::function<void(int)> &run)
{
    if (parts < 2 || threads_count_ < 2) {
        for (int i = 0; i < parts; ++i)
            run(i);
        return;
    }
    Batch batch;
    batch.run = &run;
    batch.parts = parts;
    std::unique_lock<std::mutex> lock(mutex_);
    batches_.push_back(&batch);
    for (unsigned i = std::min(idle_, static_cast<unsigned>(parts - 1)); i; --i)
        work_cv_.notify_one();
    help(batch, lock);
    batches_.erase(std::find(batches_.begin(), batches_.end(), &batch));
    batch.left.wait(lock, [&] { return batch.helpers == 0; });
    if (batch.error)
        std::rethrow_exception(batch.error);
}

// ---------------------------------------------------------------------------
// Spatial stage

void Engine::shape_plane(AnalysisPlane &out, int plane) const
{
    const int width = plane ? cw_ : static_cast<int>(cfg_.width), height = plane ? ch_ : static_cast<int>(cfg_.height);
    out.shape(half_ ? (width + 1) / 2 : width, half_ ? (height + 1) / 2 : height, static_cast<int>(cfg_.block_size) >> (half_ ? 1 : 0));
}

// Fills rows `from` to `to` - 1 of blocks.
void Engine::fill_plane(AnalysisPlane &out, const FrameTask &t, int plane, int from, int to) const
{
    const uint8_t *const in = t.plane[plane].data;
    const ptrdiff_t row = t.plane[plane].stride;
    const int width = plane ? cw_ : static_cast<int>(cfg_.width), height = plane ? ch_ : static_cast<int>(cfg_.height);
    const int aw = half_ ? (width + 1) / 2 : width, ah = half_ ? (height + 1) / 2 : height;
    const int shift = static_cast<int>(cfg_.bit_depth) + (half_ ? 2 : 0) - 10;
    const int whole = half_ ? width / 2 : width;
    const int used_w = out.cols * out.n, used_h = out.rows * out.n;
    const bool first = from == 0, last = to == out.rows;
    constexpr int P = AnalysisPlane::kPad;

    const auto convert = [&](auto kernel, auto tag) {
        using T = decltype(tag);
        for (int y = from * out.n; y < std::min(to * out.n, ah); ++y) {
            const auto *a = reinterpret_cast<const T *>(in + (half_ ? 2 * y : y) * row);
            const T *b = nullptr;
            if (half_)
                b = reinterpret_cast<const T *>(in + std::min(2 * y + 1, height - 1) * row);
            uint16_t *d = out.at(0, y);
            kernel(a, b, d, whole, shift);
            if (whole < aw) { // odd width: repeat the last column
                const int v = 2 * (a[width - 1] + b[width - 1]);
                d[whole] = static_cast<uint16_t>(shift > 0 ? (v + (1 << (shift - 1))) >> shift : v);
            }
            std::fill(d + aw, d + used_w + P, d[aw - 1]);
            std::fill(d - P, d, d[0]);
        }
    };
    if (bytes_ == 1)
        convert(k_.plane_row8, uint8_t{});
    else
        convert(k_.plane_row16, uint16_t{});

    const size_t line = static_cast<size_t>(out.stride) * sizeof(uint16_t);
    for (int y = -P; first && y < 0; ++y)
        std::memcpy(out.at(-P, y), out.at(-P, 0), line);
    for (int y = ah; last && y < used_h + P; ++y)
        std::memcpy(out.at(-P, y), out.at(-P, ah - 1), line);
}

// Rows `from` to `to` - 1 of Sobel magnitudes; row 0 is centred on line 1.
void Engine::sobel(const FrameTask &t, Scratch &scratch, int from, int to) const
{
    const int w = static_cast<int>(cfg_.width);
    const float scale = 1.0f / static_cast<float>(1 << (cfg_.bit_depth - 8));
    std::vector<float> rows(static_cast<size_t>(w) * 3);
    const auto load = [&](int y) {
        float *d = rows.data() + static_cast<size_t>(y % 3) * w;
        const uint8_t *s = t.plane[0].data + y * t.plane[0].stride;
        if (bytes_ == 1)
            k_.to_float8(s, d, w, scale);
        else
            k_.to_float16(reinterpret_cast<const uint16_t *>(s), d, w, scale);
    };
    const auto line = [&](int y) { return rows.data() + static_cast<size_t>(y % 3) * w; };
    load(from);
    load(from + 1);
    for (int y = from; y < to; ++y) {
        load(y + 2);
        double sum = 0.0, square = 0.0;
        k_.sobel_row(line(y), line(y + 1), line(y + 2), w - 2, &sum, &square);
        scratch.edge_sums[static_cast<size_t>(y)] = sum;
        scratch.edge_squares[static_cast<size_t>(y)] = square;
    }
}

void Engine::luminance(const FrameTask &t, Scratch &scratch, int from, int to) const
{
    LightPlane planes[3];
    const bool colour = cw_ && cfg_.analyse_chroma;
    for (int i = 0; i < (colour ? 3 : 1); ++i)
        planes[i] = {t.plane[i].data, t.plane[i].stride, i ? cw_ : static_cast<int>(cfg_.width), i ? ch_ : static_cast<int>(cfg_.height)};
    light_->measure(k_, planes, colour, from, to, scratch.light);
}

void Engine::set_tones(FrameTask &t, const uint32_t *count) const
{
    uint32_t total = 0;
    for (size_t i = 0; i < t.tones.size(); ++i)
        total += count[i];
    for (size_t i = 0; i < t.tones.size(); ++i)
        t.tones[i] = static_cast<float>(count[i]) / static_cast<float>(total);
}

void Engine::shape_thumbnail(FrameTask &t) const
{
    const int w = static_cast<int>(cfg_.width), h = static_cast<int>(cfg_.height), cell = thumbnail_cell(w, h);
    t.thumbnail.columns = w / cell;
    t.thumbnail.rows = h / cell;
    t.thumbnail.cells.resize(static_cast<size_t>(t.thumbnail.columns) * t.thumbnail.rows);
}

void Engine::thumbnail_rows(FrameTask &t, int from, int to) const
{
    const int w = static_cast<int>(cfg_.width);
    const int cell = thumbnail_cell(w, static_cast<int>(cfg_.height)), step = std::max(1, cell / 8);
    const int lines = (cell + step - 1) / step; // per cell; at most 15, so 16 bits hold their sum
    Thumbnail &out = t.thumbnail;
    const float scale = 1.0f / static_cast<float>(lines * cell * (1 << (cfg_.bit_depth - 8)));
    std::vector<uint16_t> sums(static_cast<size_t>(w));
    for (int r = from; r < to; ++r) {
        std::fill(sums.begin(), sums.end(), uint16_t{0});
        for (int y = r * cell; y < (r + 1) * cell; y += step) {
            const uint8_t *s = t.plane[0].data + y * t.plane[0].stride;
            uint16_t *const d = sums.data();
            if (bytes_ == 1) {
                for (int x = 0; x < w; ++x)
                    d[x] = static_cast<uint16_t>(d[x] + s[x]);
            } else {
                const auto *wide = reinterpret_cast<const uint16_t *>(s);
                for (int x = 0; x < w; ++x)
                    d[x] = static_cast<uint16_t>(d[x] + wide[x]);
            }
        }
        for (int c = 0; c < out.columns; ++c) {
            uint32_t sum = 0;
            for (int x = c * cell; x < (c + 1) * cell; ++x)
                sum += sums[x];
            out.cells[static_cast<size_t>(r) * out.columns + c] = static_cast<float>(sum) * scale;
        }
    }
}

void Engine::spatial_part(const Part &part, FrameTask &t, Scratch &scratch) const
{
    switch (part.kind) {
    case Part::Cells: return thumbnail_rows(t, part.from, part.to);
    case Part::Edges: return sobel(t, scratch, part.from, part.to);
    case Part::Light: return luminance(t, scratch, part.from, part.to);
    case Part::Copy: return fill_model(t, 0, part.from, part.to);
    case Part::CopyCb: return fill_model(t, 1, part.from, part.to);
    case Part::CopyCr: return fill_model(t, 2, part.from, part.to);
    case Part::Detail: return detail(t, scratch, part.from, part.to);
    default: break;
    }
    const int index = part.kind == Part::Luma ? 0 : part.kind == Part::Cb ? 1 : 2;
    AnalysisPlane &p = index ? t.chroma[index - 1] : t.luma;
    fill_plane(p, t, index, part.from, part.to);
    if (accelerator_) // it has done the rest
        return;
    float *cost = scratch.spatial.cost[index].data() + part.from * p.cols, *level = scratch.spatial.level[index].data() + part.from * p.cols;
    for (int r = part.from; r < part.to; ++r)
        for (int c = 0; c < p.cols; ++c)
            *cost++ = k_.block_cost(p.at(c * p.n, r * p.n), p.stride, nullptr, 0, p.n, cost_, level++);
    if (index)
        return;
    // Every fourth line is plenty for a tone distribution.
    Histogram tones(t.tones.size());
    for (int y = part.from * p.n; y < part.to * p.n; y += 4)
        tones.add(p.at(0, y), static_cast<size_t>(p.cols) * p.n, [](uint16_t v) { return static_cast<size_t>(v >> 4 & 63); });
    const std::vector<uint32_t> counts = tones.counts();
    std::lock_guard<std::mutex> lock(scratch.tones_mutex);
    for (size_t i = 0; i < counts.size(); ++i)
        scratch.spatial.tones[i] += counts[i];
}

// Metrics of the input signal itself; always computed on the CPU. Sums are taken here and in order, so
// that they do not depend on which thread did what.
void Engine::finish_signal(FrameTask &t, Scratch &scratch) const
{
    Thumbnail &small = t.thumbnail;
    double total = 0.0, squares = 0.0;
    for (const float v : small.cells) {
        total += v;
        squares += static_cast<double>(v) * v;
    }
    const double cells = static_cast<double>(small.cells.size());
    small.level = total / cells;
    small.contrast = std::sqrt(std::max(0.0, squares / cells - small.level * small.level));

    if (cfg_.analyse_siti) {
        double sum = 0.0, square = 0.0;
        for (size_t y = 0; y < scratch.edge_sums.size(); ++y) {
            sum += scratch.edge_sums[y];
            square += scratch.edge_squares[y];
        }
        const double count = static_cast<double>(cfg_.width - 2) * (cfg_.height - 2);
        t.metrics.SI = std::sqrt(std::max(0.0, square / count - (sum / count) * (sum / count)));
    }
    if (light_)
        light_->finish(scratch.light, static_cast<int>(cfg_.width), cw_ && cfg_.analyse_chroma, t.metrics);
}

void Engine::spatial(FrameTask &t, Scratch &scratch)
{
    const size_t blocks = static_cast<size_t>(cols_) * rows_;
    t.spatial.resize(blocks);
    t.temporal.assign(blocks, 0.0f);
    t.mv_x.assign(blocks, 0);
    t.mv_y.assign(blocks, 0);
    shape_thumbnail(t);
    if (cfg_.analyse_siti) {
        scratch.edge_sums.resize(cfg_.height - 2);
        scratch.edge_squares.resize(cfg_.height - 2);
    }
    if (light_)
        light_->start(scratch.light, static_cast<int>(cfg_.height));

    SpatialResult &r = scratch.spatial;
    if (accelerator_) {
        if (!t.on_device)
            t.on_device = accelerator_->make_frame();
        const uint8_t *const planes[3] = {t.plane[0].data, t.plane[1].data, t.plane[2].data};
        accelerator_->spatial_start(*scratch.lane, *t.on_device, planes);
    }
    for (auto &rows : scratch.detail)
        rows.assign(static_cast<size_t>(cfg_.height / 16), 0.0);
    for (int i = 0; i < (colour() ? 3 : 1); ++i)
        shape_plane(i ? t.chroma[i - 1] : t.luma, i);
    if (!accelerator_) {
        for (int i = 0; i < (colour() ? 3 : 1); ++i) {
            const AnalysisPlane &p = i ? t.chroma[i - 1] : t.luma;
            r.cost[i].resize(static_cast<size_t>(p.cols) * p.rows);
            r.level[i].resize(static_cast<size_t>(p.cols) * p.rows);
        }
        r.tones.assign(t.tones.size(), 0);
    }
    for (int i = 0; model_rows_ && i < (cw_ && cfg_.analyse_chroma ? 3 : 1); ++i) {
        const int w = i ? cw_ : static_cast<int>(cfg_.width), h = i ? ch_ : static_cast<int>(cfg_.height);
        const int across = i && cfg_.chroma != GSCOPE_444 ? 2 : 1, down = i && cfg_.chroma == GSCOPE_420 ? 2 : 1;
        t.model[i].shape(w, h, kModelBlock / across, kModelBlock / down, model_cols_, model_rows_);
    }
    divide(static_cast<int>(parts_.size()), [&](int i) { spatial_part(parts_[static_cast<size_t>(i)], t, scratch); });
    finish_signal(t, scratch);
    if (accelerator_)
        accelerator_->spatial_finish(*scratch.lane, r);

    const auto mean = [](const std::vector<float> &v) {
        double sum = 0.0;
        for (float x : v)
            sum += x;
        return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
    };
    t.spatial = r.cost[0];
    t.texture = mean(r.cost[0]);
    t.metrics.level = mean(r.level[0]);
    t.metrics.spatial_u = mean(r.cost[1]);
    t.metrics.level_u = mean(r.level[1]);
    t.metrics.spatial_v = mean(r.cost[2]);
    t.metrics.level_v = mean(r.level[2]);
    set_tones(t, r.tones.data());

    // Everything an intra picture has to code, in bits per luma sample.
    if (half_) {
        double sum[3] = {};
        for (int i = 0; i < 3; ++i)
            for (const double row : scratch.detail[i])
                sum[i] += row;
        const double sampled = static_cast<double>(sampled_blocks(static_cast<int>(cfg_.width) / 16, static_cast<int>(cfg_.height) / 16));
        t.metrics.spatial = sum[0] / sampled + chroma_share_ * (sum[1] + sum[2]) / sampled;
    } else {
        t.metrics.spatial = t.texture + chroma_share_ * (t.metrics.spatial_u + t.metrics.spatial_v);
    }
}

// Detail of the full-size picture. Halving it would hide the finest texture, on which intra pictures
// spend many bits. Every fourth block is enough for the mean; the pattern never changes, so that still
// pictures keep their score.
void Engine::detail(const FrameTask &t, Scratch &scratch, int from, int to) const
{
    constexpr int B = 16;
    const int columns = static_cast<int>(cfg_.width) / B, shift = static_cast<int>(cfg_.bit_depth) - 10;
    for (int i = 0; i < (colour() ? 3 : 1); ++i) {
        const int across = i && cfg_.chroma != GSCOPE_444 ? 2 : 1, down = i && cfg_.chroma == GSCOPE_420 ? 2 : 1;
        const int w = B / across, h = B / down, n = std::min(w, h);
        uint16_t block[B * B];
        for (int r = from; r < to; ++r) {
            double sum = 0.0;
            for (int c = first_sample(r); c < columns; c += kSampleStep) {
                for (int y = 0; y < h; ++y) {
                    const uint8_t *const in = t.plane[i].data + (r * h + y) * t.plane[i].stride;
                    if (bytes_ == 1)
                        k_.plane_row8(in + c * w, nullptr, block + y * w, w, shift);
                    else
                        k_.plane_row16(reinterpret_cast<const uint16_t *>(in) + c * w, nullptr, block + y * w, w, shift);
                }
                float bits = 0.0f, level;
                for (int y = 0; y < h; y += n)
                    bits += k_.block_cost(block + y * w, w, nullptr, 0, n, detail_cost_[n == B ? 0 : 1], &level);
                sum += static_cast<double>(bits) * n / h;
            }
            scratch.detail[i][static_cast<size_t>(r)] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Temporal stage

void Engine::search(const AnalysisPlane &cur, const AnalysisPlane &ref, Scratch &scratch)
{
    const size_t blocks = static_cast<size_t>(cols_) * rows_;
    TemporalResult &out = scratch.temporal;
    scratch.first.resize(blocks);
    out.vectors.resize(blocks);
    out.cost.resize(blocks);
    out.level.resize(blocks);
    const SearchJob job{cur.at(0, 0), ref.at(0, 0), cur.stride, cur.n, cols_, rows_, cost_, scratch.first.data(),
                        out.vectors.data(), out.cost.data(), out.level.data()};
    for (int pass = 0; pass < 2; ++pass)
        divide((rows_ + search_rows_ - 1) / search_rows_, [&](int i) {
            k_.search(job, pass, i * search_rows_, std::min((i + 1) * search_rows_, rows_));
        });
}

// What is left to code after prediction, for all planes and in bits per luma sample. Blocks that are
// cheaper without prediction count with their own detail.
double Engine::residual(FrameTask &t, const FrameTask &prev, Scratch &scratch)
{
    const size_t blocks = static_cast<size_t>(cols_) * rows_;
    scratch.refined_vectors.resize(blocks);
    scratch.refined_bits.resize(blocks);
    const TemporalResult &found = scratch.temporal;
    const int n = t.luma.n, parts = (rows_ + search_rows_ - 1) / search_rows_;
    const RefineJob job{t.luma.at(0, 0), prev.luma.at(0, 0), t.luma.stride, n, cols_, cost_, found.vectors.data(),
                        found.cost.data(), scratch.refined_vectors.data(), scratch.refined_bits.data()};
    divide(parts, [&](int i) { k_.refine(job, i * search_rows_, std::min((i + 1) * search_rows_, rows_)); });
    double sum = 0.0;
    for (size_t i = 0; i < blocks; ++i) {
        t.temporal[i] = std::min(scratch.refined_bits[i], t.spatial[i]);
        sum += t.temporal[i];
    }
    double total = sum / static_cast<double>(blocks);

    // Chroma follows the vectors of luma, in whole samples. Its blocks cover more of the picture when it is
    // subsampled, so their prediction is put together from pieces.
    const int across = cfg_.chroma == GSCOPE_444 ? 1 : 2, down = cfg_.chroma == GSCOPE_420 ? 2 : 1;
    const int pw = n / across, ph = n / down;
    const auto scaled = [](int v, int ratio) { // from half luma samples, rounded away from zero
        const int d = 2 * ratio;
        return v < 0 ? -((-v + ratio) / d) : (v + ratio) / d;
    };
    for (int plane = 0; colour() && plane < 2; ++plane) {
        const AnalysisPlane &cur = t.chroma[plane], &ref = prev.chroma[plane];
        const std::vector<float> &intra = scratch.spatial.cost[plane + 1];
        scratch.chroma_bits.resize(static_cast<size_t>(cur.cols) * cur.rows);
        const int step = std::max(1, search_rows_);
        divide((cur.rows + step - 1) / step, [&](int part) {
            uint16_t predicted[64 * 64];
            for (int r = part * step; r < std::min((part + 1) * step, cur.rows); ++r)
                for (int c = 0; c < cur.cols; ++c) {
                    for (int y = 0; y < n; y += ph)
                        for (int x = 0; x < n; x += pw) {
                            const int row = std::min((r * n + y) / ph, rows_ - 1), column = std::min((c * n + x) / pw, cols_ - 1);
                            const Vector v = scratch.refined_vectors[static_cast<size_t>(row) * cols_ + column];
                            const uint16_t *from = ref.at(c * n + x + scaled(v.x, across), r * n + y + scaled(v.y, down));
                            for (int line = 0; line < ph; ++line)
                                std::memcpy(predicted + (y + line) * n + x, from + line * ref.stride, static_cast<size_t>(pw) * sizeof(uint16_t));
                        }
                    float level;
                    scratch.chroma_bits[static_cast<size_t>(r) * cur.cols + c] =
                        k_.block_cost(cur.at(c * n, r * n), cur.stride, predicted, n, n, cost_, &level);
                }
        });
        sum = 0.0;
        for (size_t i = 0; i < intra.size(); ++i)
            sum += std::min(scratch.chroma_bits[i], intra[i]);
        total += chroma_share_ * sum / static_cast<double>(intra.size());
    }
    return total;
}

void Engine::temporal(FrameTask &t, Scratch &scratch)
{
    if (!t.previous) {
        // Nothing to predict from: the first frame costs what it costs spatially.
        t.temporal = t.spatial;
        t.metrics.temporal = t.texture + chroma_share_ * (t.metrics.spatial_u + t.metrics.spatial_v);
        t.metrics.novelty = 1.0;
        t.likeness = {};
        if (model_rows_)
            encoder_model(t, scratch);
        return;
    }
    const FrameTask &prev = *t.previous;
    t.likeness = compare(t.thumbnail, prev.thumbnail);
    if (accelerator_)
        accelerator_->temporal(*scratch.lane, *t.on_device, *prev.on_device, scratch.temporal);
    else
        search(t.luma, prev.luma, scratch);

    const TemporalResult &found = scratch.temporal;
    const int unit = half_ ? 2 : 1;
    double length = 0.0, novel = 0.0;
    for (size_t i = 0; i < t.spatial.size(); ++i) {
        const float inter = found.cost[i], intra = t.spatial[i];
        const int x = found.vectors[i].x, y = found.vectors[i].y;
        t.mv_x[i] = static_cast<int16_t>(x * unit);
        t.mv_y[i] = static_cast<int16_t>(y * unit);

        // A block is new when prediction saves little, or when a flat block
        // changed its level.
        const bool unpredicted = inter > 0.05f && inter > 0.8f * intra;
        const bool relit = std::fabs(found.level[i]) > 12.0f;
        novel += unpredicted || relit ? 1.0 : 0.0;

        length += std::sqrt(static_cast<double>(x * x + y * y)) * unit;
    }

    const double blocks = static_cast<double>(rows_) * cols_;
    t.metrics.temporal = residual(t, prev, scratch);
    t.metrics.motion = length / blocks;
    t.metrics.novelty = novel / blocks;
    double moved = 0.0;
    for (size_t i = 0; i < t.tones.size(); ++i)
        moved += std::fabs(t.tones[i] - prev.tones[i]);
    t.metrics.tone_change = 0.5 * moved;
    if (model_rows_)
        encoder_model(t, scratch);

    if (cfg_.analyse_siti) {
        int64_t sum = 0, sq = 0;
        const int w = static_cast<int>(cfg_.width), h = static_cast<int>(cfg_.height);
        const int step = rows_per_part(w, 0.5);
        std::mutex sums;
        divide((h + step - 1) / step, [&](int i) {
            int64_t part_sum = 0, part_sq = 0;
            for (int y = i * step; y < std::min((i + 1) * step, h); ++y) {
                const uint8_t *a = t.plane[0].data + y * t.plane[0].stride, *b = prev.plane[0].data + y * prev.plane[0].stride;
                if (bytes_ == 1)
                    k_.diff_row8(a, b, w, &part_sum, &part_sq);
                else
                    k_.diff_row16(reinterpret_cast<const uint16_t *>(a), reinterpret_cast<const uint16_t *>(b), w, &part_sum, &part_sq);
            }
            std::lock_guard<std::mutex> lock(sums);
            sum += part_sum;
            sq += part_sq;
        });
        const double count = static_cast<double>(w) * h, mean = static_cast<double>(sum) / count;
        t.metrics.TI = std::sqrt(std::max(0.0, static_cast<double>(sq) / count - mean * mean))
                       / static_cast<double>(1 << (cfg_.bit_depth - 8));
    }
}

// ---------------------------------------------------------------------------
// Encoder model

// Fills rows `from` to `to` - 1 of blocks of the full-size copy.
void Engine::fill_model(FrameTask &t, int plane, int from, int to) const
{
    ModelPlane &out = t.model[plane];
    constexpr int P = kModelPad;
    const int shift = static_cast<int>(cfg_.bit_depth) - 10, used_w = static_cast<int>(out.stride) - 2 * P;
    for (int y = from * out.block_h; y < std::min(to * out.block_h, out.height); ++y) {
        const uint8_t *in = t.plane[plane].data + y * t.plane[plane].stride;
        uint16_t *const d = out.at(0, y);
        if (bytes_ == 1)
            k_.plane_row8(in, nullptr, d, out.width, shift);
        else
            k_.plane_row16(reinterpret_cast<const uint16_t *>(in), nullptr, d, out.width, shift);
        std::fill(d + out.width, d + used_w + P, d[out.width - 1]);
        std::fill(d - P, d, d[0]);
    }
    const size_t line = static_cast<size_t>(out.stride) * sizeof(uint16_t);
    for (int y = -P; from == 0 && y < 0; ++y)
        std::memcpy(out.at(-P, y), out.at(-P, 0), line);
    for (int y = out.height; to == model_rows_ && y < model_rows_ * out.block_h + P; ++y)
        std::memcpy(out.at(-P, y), out.at(-P, out.height - 1), line);
}

void Engine::encoder_model(FrameTask &t, Scratch &scratch)
{
    const size_t blocks = static_cast<size_t>(model_cols_) * model_rows_;
    const FrameTask *const prev = t.previous.get();
    ModelJob job{};
    for (int i = 0; i < (cw_ && cfg_.analyse_chroma ? 3 : 1); ++i) {
        job.current[i] = &t.model[i];
        job.previous[i] = prev ? &prev->model[i] : nullptr;
    }
    scratch.start.resize(blocks);
    scratch.refined.resize(blocks);
    scratch.bits.resize(blocks);
    scratch.error.resize(blocks);
    // Vectors of the search, taken at the middle of each block.
    const int size = static_cast<int>(cfg_.block_size);
    for (int r = 0; r < model_rows_; ++r)
        for (int c = 0; c < model_cols_; ++c) {
            const int y = std::min((r * kModelBlock + kModelBlock / 2) / size, rows_ - 1), x = std::min((c * kModelBlock + kModelBlock / 2) / size, cols_ - 1);
            const size_t at = static_cast<size_t>(y) * cols_ + x;
            scratch.start[static_cast<size_t>(r) * model_cols_ + c] = {static_cast<int16_t>(2 * t.mv_x[at]), static_cast<int16_t>(2 * t.mv_y[at])};
        }
    job.columns = model_cols_;
    job.rows = model_rows_;
    job.step = static_cast<float>(std::pow(2.0, (static_cast<double>(cfg_.qp) - 4.0) / 6.0));
    job.vectors = scratch.start.data();
    job.refined = scratch.refined.data();
    job.bits = scratch.bits.data();
    job.error = scratch.error.data();
    const int rows = rows_per_part(static_cast<double>(cfg_.width) * kModelBlock, 12.0);
    for (int pass = prev ? 0 : 1; pass < 2; ++pass)
        divide((model_rows_ + rows - 1) / rows, [&](int i) { k_.model(job, pass, i * rows, std::min((i + 1) * rows, model_rows_)); });

    double bits = 0.0, error = 0.0;
    for (size_t i = 0; i < blocks; ++i) {
        bits += scratch.bits[i];
        error += scratch.error[i];
    }
    const double samples = static_cast<double>(blocks) * kModelBlock * kModelBlock;
    const double mse = error * job.step * job.step / samples;
    t.metrics.rate = bits / samples;
    t.metrics.psnr = mse > 0.0 ? std::min(100.0, 10.0 * std::log10(255.0 * 255.0 / mse)) : 100.0;
}

// ---------------------------------------------------------------------------
// For encoders

size_t Engine::qp_offsets(const float *map, uint32_t unit, float strength, float *offsets) const
{
    const uint32_t block = cfg_.block_size;
    const uint32_t columns = (cfg_.width + unit - 1) / unit, rows = (cfg_.height + unit - 1) / unit;
    const size_t count = static_cast<size_t>(columns) * rows;
    if (!offsets)
        return count;
    // Below the floor nothing is visible, so flat blocks do not drift towards minus infinity.
    constexpr float kFloor = 0.01f;
    const uint32_t span = std::max(1u, unit / block); // map blocks per unit and direction
    double sum = 0.0;
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < columns; ++c) {
            const uint32_t y0 = r * unit / block, x0 = c * unit / block;
            float total = 0.0f;
            int blocks = 0;
            for (uint32_t y = y0; y < std::min(y0 + span, static_cast<uint32_t>(rows_)); ++y)
                for (uint32_t x = x0; x < std::min(x0 + span, static_cast<uint32_t>(cols_)); ++x, ++blocks)
                    total += map[y * static_cast<uint32_t>(cols_) + x];
            const float v = std::log2(kFloor + total / static_cast<float>(blocks));
            offsets[r * columns + c] = v;
            sum += v;
        }
    const auto mean = static_cast<float>(sum / static_cast<double>(count));
    for (size_t i = 0; i < count; ++i)
        offsets[i] = strength * (offsets[i] - mean);
    return count;
}

} // namespace gscope
