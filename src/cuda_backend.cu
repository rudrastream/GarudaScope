// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// CUDA implementation of Accelerator. All arithmetic lives in block_math.h.
// Build with -fmad=false: a fused multiply-add would change the results.
#include "accelerator.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace gscope {
namespace {

constexpr int kPad = 32; // AnalysisPlane::kPad
constexpr int kToneBins = 64;

void check(cudaError_t error)
{
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error));
}

// ---------------------------------------------------------------------------
// Memory

template <class T>
class DeviceArray {
public:
    explicit DeviceArray(size_t count) : count_(count)
    {
        if (count)
            check(cudaMalloc(&data_, count * sizeof(T)));
    }
    ~DeviceArray() { cudaFree(data_); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
    T *get() const { return data_; }
    size_t bytes() const { return count_ * sizeof(T); }

private:
    T *data_ = nullptr;
    size_t count_;
};

// Page-locked host memory, for fast asynchronous copies.
template <class T>
class HostArray {
public:
    explicit HostArray(size_t count) : count_(count)
    {
        if (count)
            check(cudaMallocHost(&data_, count * sizeof(T)));
    }
    ~HostArray() { cudaFreeHost(data_); }
    HostArray(const HostArray &) = delete;
    HostArray &operator=(const HostArray &) = delete;
    T *get() const { return data_; }
    void copy_to(std::vector<T> &out) const { out.assign(data_, data_ + count_); }

private:
    T *data_ = nullptr;
    size_t count_;
};

template <class T>
struct Mirrored {
    explicit Mirrored(size_t count) : device(count), host(count) {}
    void fetch(cudaStream_t stream) const
    {
        if (device.bytes())
            check(cudaMemcpyAsync(host.get(), device.get(), device.bytes(), cudaMemcpyDeviceToHost, stream));
    }
    DeviceArray<T> device;
    HostArray<T> host;
};

// ---------------------------------------------------------------------------
// Kernels

template <class T>
__global__ void plane_kernel(const T *in, PlaneShape shape, uint16_t *out, int stride, int lines)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < stride && y < lines)
        out[y * stride + x] = plane_sample(in, shape, x - kPad, y - kPad);
}

// `src` and `ref` point at sample (0, 0). Without `ref` this scores the block itself.
template <int N>
__global__ void cost_kernel(const uint16_t *src, const uint16_t *ref, int stride, int columns, const Vector *vectors,
                            const float *factors, CostParams params, float *cost, float *mean)
{
    __shared__ typename CostTeam<N>::Shared shared;
    const int i = blockIdx.x, x = i % columns * N, y = i / columns * N;
    const uint16_t *a = src + y * stride + x;
    const uint16_t *b = ref ? ref + (y + vectors[i].y) * stride + x + vectors[i].x : nullptr;
    for (int p = 0; p < CostTeam<N>::kPhases; ++p) {
        CostTeam<N>::phase(p, threadIdx.x, shared, a, stride, b, stride, factors, params, cost + i, mean + i);
        __syncthreads();
    }
}

template <int N>
__global__ void first_search_kernel(const uint16_t *src, const uint16_t *ref, int stride, int columns, FirstVector *out)
{
    __shared__ SearchShared shared;
    const int i = blockIdx.x, at = i / columns * N * stride + i % columns * N;
    for (int p = 0; p < FirstSearchTeam<N>::kPhases; ++p) {
        FirstSearchTeam<N>::phase(p, threadIdx.x, shared, src + at, stride, ref + at, stride, out + i);
        __syncthreads();
    }
}

template <int N>
__global__ void second_search_kernel(const uint16_t *src, const uint16_t *ref, int stride, int columns, int rows,
                                     const FirstVector *first, Vector *out)
{
    __shared__ SearchShared shared;
    const int i = blockIdx.x, at = i / columns * N * stride + i % columns * N;
    const Neighbours around = neighbours(first, i % columns, i / columns, columns, rows);
    for (int p = 0; p < SecondSearchTeam<N>::kPhases; ++p) {
        SecondSearchTeam<N>::phase(p, threadIdx.x, shared, src + at, stride, ref + at, stride, first[i], around, out + i);
        __syncthreads();
    }
}

// One block of threads per sampled line.
__global__ void tone_kernel(const uint16_t *plane, int stride, int width, uint32_t *bins)
{
    __shared__ uint32_t local[kToneBins];
    if (threadIdx.x < kToneBins)
        local[threadIdx.x] = 0;
    __syncthreads();
    const uint16_t *line = plane + blockIdx.x * 4 * stride;
    for (int x = threadIdx.x; x < width; x += blockDim.x)
        atomicAdd(&local[line[x] >> 4 & (kToneBins - 1)], 1u);
    __syncthreads();
    if (threadIdx.x < kToneBins && local[threadIdx.x])
        atomicAdd(&bins[threadIdx.x], local[threadIdx.x]);
}

// ---------------------------------------------------------------------------
// Device objects

struct PlaneSize {
    PlaneSize(int columns, int rows, int n)
        : stride(columns * n + 2 * kPad), lines(rows * n + 2 * kPad), blocks(columns * rows), columns(columns)
    {
    }
    size_t samples() const { return static_cast<size_t>(stride) * lines; }
    size_t origin() const { return static_cast<size_t>(kPad) * stride + kPad; }
    int stride, lines, blocks, columns;
};

struct CudaFrame : Accelerator::Frame {
    explicit CudaFrame(size_t samples) : plane(samples) {}
    DeviceArray<uint16_t> plane;
};

struct CudaLane : Accelerator::Lane {
    CudaLane(size_t input_bytes, const PlaneSize &luma, const PlaneSize &chroma, bool has_chroma)
        : input(input_bytes), upload(input_bytes), chroma_plane(has_chroma ? chroma.samples() : 0),
          luma_cost(luma.blocks), luma_level(luma.blocks), u_cost(has_chroma ? chroma.blocks : 0),
          u_level(has_chroma ? chroma.blocks : 0), v_cost(has_chroma ? chroma.blocks : 0),
          v_level(has_chroma ? chroma.blocks : 0), tones(kToneBins), first(luma.blocks), vectors(luma.blocks)
    {
        check(cudaStreamCreate(&stream));
    }
    ~CudaLane() override
    {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
    cudaStream_t stream = nullptr;
    DeviceArray<uint8_t> input;
    HostArray<uint8_t> upload;
    DeviceArray<uint16_t> chroma_plane;
    Mirrored<float> luma_cost, luma_level, u_cost, u_level, v_cost, v_level;
    Mirrored<uint32_t> tones;
    DeviceArray<FirstVector> first;
    Mirrored<Vector> vectors;
};

class CudaAccelerator : public Accelerator {
public:
    CudaAccelerator(const AcceleratorSetup &setup, int device)
        : s_(setup), device_(device), luma_(setup.columns, setup.rows, setup.block),
          chroma_(setup.chroma_columns, setup.chroma_rows, setup.block), has_chroma_(setup.chroma.width > 0),
          luma_bytes_(static_cast<size_t>(setup.luma.width) * setup.luma.height * setup.bytes),
          chroma_bytes_(has_chroma_ ? static_cast<size_t>(setup.chroma.width) * setup.chroma.height * setup.bytes : 0),
          factors_(static_cast<size_t>(setup.block) - 1)
    {
        check(cudaMemcpy(factors_.get(), dct_factors(setup.block), factors_.bytes(), cudaMemcpyHostToDevice));
        cudaDeviceProp properties;
        check(cudaGetDeviceProperties(&properties, device));
        name_ = std::string("CUDA, ") + properties.name;
    }

    std::string name() const override { return name_; }

    std::unique_ptr<Frame> make_frame() override
    {
        check(cudaSetDevice(device_));
        return std::make_unique<CudaFrame>(luma_.samples());
    }

    std::unique_ptr<Lane> make_lane() override
    {
        check(cudaSetDevice(device_));
        return std::make_unique<CudaLane>(luma_bytes_ + 2 * chroma_bytes_, luma_, chroma_, has_chroma_);
    }

    void spatial_start(Lane &lane_base, Frame &frame_base, const uint8_t *const *planes) override
    {
        check(cudaSetDevice(device_));
        auto &lane = static_cast<CudaLane &>(lane_base);
        uint16_t *plane = static_cast<CudaFrame &>(frame_base).plane.get();
        const size_t total = luma_bytes_ + 2 * chroma_bytes_;

        std::copy_n(planes[0], luma_bytes_, lane.upload.get());
        for (int i = 0; has_chroma_ && i < 2; ++i)
            std::copy_n(planes[i + 1], chroma_bytes_, lane.upload.get() + luma_bytes_ + i * chroma_bytes_);
        check(cudaMemcpyAsync(lane.input.get(), lane.upload.get(), total, cudaMemcpyHostToDevice, lane.stream));

        fill(lane, 0, s_.luma, luma_, plane);
        score(lane, luma_, plane + luma_.origin(), nullptr, nullptr, lane.luma_cost, lane.luma_level);
        check(cudaMemsetAsync(lane.tones.device.get(), 0, lane.tones.device.bytes(), lane.stream));
        const int used_lines = s_.rows * s_.block;
        tone_kernel<<<(used_lines + 3) / 4, 128, 0, lane.stream>>>(plane + luma_.origin(), luma_.stride,
                                                                    s_.columns * s_.block, lane.tones.device.get());
        check(cudaGetLastError());
        lane.tones.fetch(lane.stream);
        if (has_chroma_) {
            uint16_t *scratch = lane.chroma_plane.get();
            fill(lane, luma_bytes_, s_.chroma, chroma_, scratch);
            score(lane, chroma_, scratch + chroma_.origin(), nullptr, nullptr, lane.u_cost, lane.u_level);
            fill(lane, luma_bytes_ + chroma_bytes_, s_.chroma, chroma_, scratch);
            score(lane, chroma_, scratch + chroma_.origin(), nullptr, nullptr, lane.v_cost, lane.v_level);
        }
    }

    void spatial_finish(Lane &lane_base, SpatialResult &out) override
    {
        auto &lane = static_cast<CudaLane &>(lane_base);
        check(cudaStreamSynchronize(lane.stream));
        lane.luma_cost.host.copy_to(out.cost[0]);
        lane.luma_level.host.copy_to(out.level[0]);
        lane.u_cost.host.copy_to(out.cost[1]);
        lane.u_level.host.copy_to(out.level[1]);
        lane.v_cost.host.copy_to(out.cost[2]);
        lane.v_level.host.copy_to(out.level[2]);
        lane.tones.host.copy_to(out.tones);
    }

    void temporal(Lane &lane_base, const Frame &current, const Frame &previous, TemporalResult &out) override
    {
        check(cudaSetDevice(device_));
        auto &lane = static_cast<CudaLane &>(lane_base);
        const uint16_t *src = static_cast<const CudaFrame &>(current).plane.get() + luma_.origin();
        const uint16_t *ref = static_cast<const CudaFrame &>(previous).plane.get() + luma_.origin();
        switch (s_.block) {
        case 4: search<4>(lane, src, ref); break;
        case 8: search<8>(lane, src, ref); break;
        case 16: search<16>(lane, src, ref); break;
        case 32: search<32>(lane, src, ref); break;
        default: search<64>(lane, src, ref); break;
        }
        check(cudaGetLastError());
        lane.vectors.fetch(lane.stream);
        score(lane, luma_, src, ref, lane.vectors.device.get(), lane.luma_cost, lane.luma_level);
        check(cudaStreamSynchronize(lane.stream));
        lane.luma_cost.host.copy_to(out.cost);
        lane.luma_level.host.copy_to(out.level);
        lane.vectors.host.copy_to(out.vectors);
    }

private:
    template <int N>
    void search(CudaLane &lane, const uint16_t *src, const uint16_t *ref) const
    {
        first_search_kernel<N><<<luma_.blocks, N, 0, lane.stream>>>(src, ref, luma_.stride, luma_.columns,
                                                                    lane.first.get());
        second_search_kernel<N><<<luma_.blocks, N, 0, lane.stream>>>(src, ref, luma_.stride, luma_.columns, s_.rows,
                                                                     lane.first.get(), lane.vectors.device.get());
    }

    template <int N>
    void launch_cost(CudaLane &lane, const PlaneSize &size, const uint16_t *src, const uint16_t *ref,
                     const Vector *vectors, float *cost, float *level) const
    {
        cost_kernel<N><<<size.blocks, N, 0, lane.stream>>>(src, ref, size.stride, size.columns, vectors, factors_.get(),
                                                           s_.cost, cost, level);
    }

    void fill(CudaLane &lane, size_t offset, const PlaneShape &shape, const PlaneSize &size, uint16_t *out) const
    {
        const dim3 threads(32, 8), grid((size.stride + 31) / 32, (size.lines + 7) / 8);
        const uint8_t *in = lane.input.get() + offset;
        if (s_.bytes == 1)
            plane_kernel<uint8_t><<<grid, threads, 0, lane.stream>>>(in, shape, out, size.stride, size.lines);
        else
            plane_kernel<uint16_t><<<grid, threads, 0, lane.stream>>>(reinterpret_cast<const uint16_t *>(in), shape, out,
                                                                      size.stride, size.lines);
        check(cudaGetLastError());
    }

    void score(CudaLane &lane, const PlaneSize &size, const uint16_t *src, const uint16_t *ref, const Vector *vectors,
               const Mirrored<float> &cost, const Mirrored<float> &level) const
    {
        switch (s_.block) {
        case 4: launch_cost<4>(lane, size, src, ref, vectors, cost.device.get(), level.device.get()); break;
        case 8: launch_cost<8>(lane, size, src, ref, vectors, cost.device.get(), level.device.get()); break;
        case 16: launch_cost<16>(lane, size, src, ref, vectors, cost.device.get(), level.device.get()); break;
        case 32: launch_cost<32>(lane, size, src, ref, vectors, cost.device.get(), level.device.get()); break;
        default: launch_cost<64>(lane, size, src, ref, vectors, cost.device.get(), level.device.get()); break;
        }
        check(cudaGetLastError());
        cost.fetch(lane.stream);
        level.fetch(lane.stream);
    }

    const AcceleratorSetup s_;
    const int device_;
    const PlaneSize luma_, chroma_;
    const bool has_chroma_;
    const size_t luma_bytes_, chroma_bytes_;
    DeviceArray<float> factors_;
    std::string name_;
};

} // namespace

std::string cuda_device_name(int index)
{
    int count = 0;
    cudaDeviceProp properties;
    if (cudaGetDeviceCount(&count) != cudaSuccess || index < 0 || index >= count || cudaGetDeviceProperties(&properties, index) != cudaSuccess)
        return "";
    return properties.name;
}

std::unique_ptr<Accelerator> make_cuda_accelerator(const AcceleratorSetup &setup, int device)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device < 0 || device >= count || cudaSetDevice(device) != cudaSuccess)
        return nullptr;
    return std::make_unique<CudaAccelerator>(setup, device);
}

} // namespace gscope
