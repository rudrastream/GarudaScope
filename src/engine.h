// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#pragma once
#include "garudascope/garudascope.h"
#include "accelerator.h"
#include "kernels.h"
#include "luminance.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gscope {

// A 10-bit-scale copy of one colour plane, at full or half resolution, padded on
// every side so that blocks and motion vectors never need bounds checks.
struct AnalysisPlane {
    static constexpr int kPad = 32;
    int cols = 0, rows = 0, n = 0; // block grid and block edge in analysis samples
    ptrdiff_t stride = 0;
    std::vector<uint16_t> data;

    void shape(int width, int height, int block);
    uint16_t *at(int x, int y) { return data.data() + (y + kPad) * stride + x + kPad; }
    const uint16_t *at(int x, int y) const { return data.data() + (y + kPad) * stride + x + kPad; }
};

// A small copy of the luma plane, about 80x45 cells in 8-bit scale. It tells cuts from
// changes of light. Always made on the CPU and from the input, whatever the settings.
struct Thumbnail {
    int columns = 0, rows = 0;
    std::vector<float> cells;
    double level = 0.0, contrast = 0.0; // mean and standard deviation
};

// How the structure of a frame relates to that of the frame before.
struct Likeness {
    double layout = 0.0;  // correlation of the thumbnails, -1 to 1
    double changed = 0.0; // share of small patches whose structure is different, 0 to 1
};
Likeness compare(const Thumbnail &now, const Thumbnail &before);

struct FrameTask {
    uint64_t index = 0;
    std::vector<uint8_t> samples[3]; // tightly packed copies, empty when borrowed
    struct {
        const uint8_t *data;
        ptrdiff_t stride;
    } plane[3] = {};                  // the samples to analyse: copies or the caller's
    void (*release)(void *) = nullptr; // set while samples are borrowed
    AnalysisPlane luma, chroma[2];
    std::unique_ptr<Accelerator::Frame> on_device; // accelerator only
    std::vector<float> spatial, temporal;
    double texture = 0.0;            // mean of `spatial`
    ModelPlane model[3];             // with gscope_config.qp only
    Thumbnail thumbnail;
    Likeness likeness;
    std::array<float, 64> tones{}; // share of samples per luma level
    std::vector<int16_t> mv_x, mv_y; // luma samples
    gscope_metrics metrics{};
    std::shared_ptr<FrameTask> previous;
    std::condition_variable ready; // spatial_done was set; only the next frame waits for it
    bool spatial_done = false; // guarded by Engine::mutex_
    bool done = false;         // guarded by Engine::mutex_
    bool failed = false;       // guarded by Engine::mutex_
};

// The work of one step of a frame, divided into parts that can run in any order.
struct Batch {
    const std::function<void(int)> *run;
    int parts;
    std::atomic<int> next{0};
    int helpers = 0;          // guarded by Engine::mutex_, like the rest
    std::exception_ptr error;
    std::condition_variable left; // a helper has finished
};

// Decides where shots start. Causal: uses only frames already seen.
class ShotDetector {
public:
    struct Evidence {
        double novelty, tone_change, spatial;
        double level, contrast; // of the thumbnail
        Likeness likeness;
    };
    bool update(uint64_t frame, const Evidence &e);

private:
    struct Signal {
        std::deque<double> recent;
        bool jumps(double value) const;
    };
    Signal novelty_, tone_;
    uint64_t last_start_ = 0;
    double level_ = 0.0, contrast_ = 0.0; // of the previous frame
    bool blank_ = false, seen_picture_ = false;
};

class Engine {
public:
    // `accelerator` does the block work when given; the numbers are the same.
    explicit Engine(const gscope_config &config, std::unique_ptr<Accelerator> accelerator = nullptr);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;

    gscope_status push(const gscope_picture &picture);
    gscope_status pull(bool wait, gscope_metrics &metrics, const gscope_maps *maps);
    size_t qp_offsets(const float *map, uint32_t unit, float strength, float *offsets) const;
    int columns() const { return cols_; }
    int rows() const { return rows_; }
    const char *backend() const { return backend_.c_str(); }
    static AcceleratorSetup accelerator_setup(const gscope_config &config);

private:
    // Buffers owned by one worker thread.
    struct Scratch {
        std::vector<double> detail[3]; // sums per row of sampled blocks
        std::vector<Vector> refined_vectors;
        std::vector<float> refined_bits, chroma_bits;
        std::vector<FirstVector> first;
        LightMeter::Tally light;
        std::vector<double> edge_sums, edge_squares; // per row, for SI
        SpatialResult spatial;
        std::mutex tones_mutex; // guards spatial.tones
        TemporalResult temporal;
        std::unique_ptr<Accelerator::Lane> lane;
        std::vector<ModelVector> start, refined;
        std::vector<float> bits, error;
    };

    // A piece of the spatial step: rows of blocks of a plane, or rows of something else.
    struct Part {
        enum Kind { Luma, Cb, Cr, Cells, Edges, Light, Detail, Copy, CopyCb, CopyCr } kind;
        int from, to;
    };
    void add_parts(Part::Kind kind, int rows, double samples_per_row, double cost);

    void worker(Scratch &scratch);
    void divide(int parts, const std::function<void(int)> &run);
    Batch *open_batch() const;
    void help(Batch &batch, std::unique_lock<std::mutex> &lock);
    void spatial_part(const Part &part, FrameTask &t, Scratch &scratch) const;
    void spatial(FrameTask &t, Scratch &scratch);
    void shape_thumbnail(FrameTask &t) const;
    void thumbnail_rows(FrameTask &t, int from, int to) const;
    void finish_signal(FrameTask &t, Scratch &scratch) const;
    void search(const AnalysisPlane &cur, const AnalysisPlane &ref, Scratch &scratch);
    void temporal(FrameTask &t, Scratch &scratch);
    void set_tones(FrameTask &t, const uint32_t *count) const;
    bool can_borrow(const gscope_picture &picture) const;
    void copy_samples(FrameTask &t, const gscope_picture &picture) const;
    void shape_plane(AnalysisPlane &out, int plane) const;
    void fill_plane(AnalysisPlane &out, const FrameTask &t, int plane, int from, int to) const;
    void sobel(const FrameTask &t, Scratch &scratch, int from, int to) const;
    void luminance(const FrameTask &t, Scratch &scratch, int from, int to) const;
    bool colour() const { return cw_ && cfg_.analyse_chroma; }
    void detail(const FrameTask &t, Scratch &scratch, int from, int to) const;
    double residual(FrameTask &t, const FrameTask &prev, Scratch &scratch);
    void fill_model(FrameTask &t, int plane, int from, int to) const;
    void encoder_model(FrameTask &t, Scratch &scratch);
    std::shared_ptr<FrameTask> take_task();

    const gscope_config cfg_;
    const Kernels &k_;
    const std::unique_ptr<Accelerator> accelerator_;
    const std::string backend_;
    const bool half_;
    const CostParams cost_;
    const CostParams detail_cost_[2]; // for blocks of 16 and 8
    double chroma_share_ = 0.0;       // samples of a chroma plane per luma sample
    const int bytes_;
    int cw_ = 0, ch_ = 0, cols_ = 0, rows_ = 0;
    std::unique_ptr<LightMeter> light_;
    std::vector<Part> parts_; // of the spatial step, the same for every frame
    int search_rows_ = 1;     // rows of blocks per part of the temporal step
    int model_cols_ = 0, model_rows_ = 0; // blocks of the encoder model

    std::mutex mutex_;
    std::condition_variable work_cv_, state_cv_, space_cv_;
    std::vector<Batch *> batches_; // steps in progress, the oldest first
    unsigned idle_ = 0;            // workers that wait for work
    std::deque<std::shared_ptr<FrameTask>> queue_;   // waiting for a worker
    std::deque<std::shared_ptr<FrameTask>> ordered_; // pushed, not yet pulled
    std::vector<std::shared_ptr<FrameTask>> pool_;   // recycled buffers
    std::shared_ptr<FrameTask> last_;
    uint64_t pushed_ = 0;
    size_t queue_limit_ = 0;
    unsigned threads_count_ = 0;
    bool stop_ = false;
    ShotDetector shots_;
    std::vector<std::unique_ptr<Scratch>> scratch_;
    std::vector<std::thread> threads_;
};

} // namespace gscope
