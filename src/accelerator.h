// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Optional device that does the per-block work of the engine. Implementations
// must give exactly the same numbers as the CPU path.
#pragma once
#include "block_math.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gscope {

struct AcceleratorSetup {
    PlaneShape luma, chroma; // chroma.width is 0 when chroma is not analysed
    int columns, rows;       // luma blocks
    int chroma_columns, chroma_rows;
    int block;               // block edge in analysis samples
    int bytes;               // per input sample
    CostParams cost;
};

// Per-block results in raster order. Level is the block mean, 8-bit scale.
struct SpatialResult {
    std::vector<float> cost[3], level[3];
    std::vector<uint32_t> tones; // 64 bins over every fourth line of the luma plane
};

struct TemporalResult {
    std::vector<float> cost, level; // of the motion-compensated difference
    std::vector<Vector> vectors;    // analysis samples
};

class Accelerator {
public:
    // Device copy of one frame's luma analysis plane.
    struct Frame {
        virtual ~Frame() = default;
    };
    // Resources of one worker thread.
    struct Lane {
        virtual ~Lane() = default;
    };

    virtual ~Accelerator() = default;
    virtual std::string name() const = 0;
    virtual std::unique_ptr<Frame> make_frame() = 0;
    virtual std::unique_ptr<Lane> make_lane() = 0;

    // Starts the spatial stage. `planes` are packed without gaps and must stay valid until
    // spatial_finish().
    virtual void spatial_start(Lane &lane, Frame &frame, const uint8_t *const *planes) = 0;
    virtual void spatial_finish(Lane &lane, SpatialResult &out) = 0;
    virtual void temporal(Lane &lane, const Frame &current, const Frame &previous, TemporalResult &out) = 0;
};

#ifdef GSCOPE_HAVE_CUDA
// Null when there is no usable GPU with that index.
std::unique_ptr<Accelerator> make_cuda_accelerator(const AcceleratorSetup &setup, int device);
std::string cuda_device_name(int index);
#endif

#ifdef GSCOPE_HAVE_OPENCL
// Null when there is no usable device with that index. `automatic` accepts only GPUs with
// memory of their own: others are often slower than the CPU code.
std::unique_ptr<Accelerator> make_opencl_accelerator(const AcceleratorSetup &setup, int index, bool automatic);
std::string opencl_device_name(int index); // empty when there is none
#endif

} // namespace gscope
