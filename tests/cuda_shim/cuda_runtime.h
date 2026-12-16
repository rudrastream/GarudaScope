// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Just enough of the CUDA runtime to run cuda_backend.cu on a CPU, for tests on
// machines without a GPU. Each thread of a block is a fibre; __syncthreads()
// switches to the next one, so all of them reach a barrier before any goes on.
// translate.py turns the kernel launch syntax into shim::launch() calls.
#pragma once
#include <ucontext.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#define __global__ static
#define __shared__ static thread_local

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
inline thread_local dim3 blockIdx, blockDim, threadIdx;

namespace shim {

struct Fibres {
    static constexpr size_t kStack = 64 * 1024;
    ucontext_t scheduler;
    std::vector<ucontext_t> threads;
    std::vector<std::unique_ptr<char[]>> stacks;
    std::vector<char> finished;
    size_t current = 0;
    const std::function<void()> *body = nullptr;
};
inline thread_local Fibres fibres;

inline void fibre_main()
{
    (*fibres.body)();
    fibres.finished[fibres.current] = 1;
    swapcontext(&fibres.threads[fibres.current], &fibres.scheduler);
}

inline void launch(dim3 grid, dim3 block, const std::function<void()> &body)
{
    Fibres &f = fibres;
    const size_t count = static_cast<size_t>(block.x) * block.y * block.z;
    f.threads.resize(count);
    while (f.stacks.size() < count)
        f.stacks.emplace_back(new char[Fibres::kStack]);
    f.body = &body;
    blockDim = block;
    for (unsigned by = 0; by < grid.y; ++by)
        for (unsigned bx = 0; bx < grid.x; ++bx) {
            blockIdx = dim3(bx, by, 0);
            f.finished.assign(count, 0);
            for (size_t i = 0; i < count; ++i) {
                getcontext(&f.threads[i]);
                f.threads[i].uc_stack.ss_sp = f.stacks[i].get();
                f.threads[i].uc_stack.ss_size = Fibres::kStack;
                f.threads[i].uc_link = nullptr;
                makecontext(&f.threads[i], fibre_main, 0);
            }
            for (size_t left = count; left;)
                for (size_t i = 0; i < count; ++i)
                    if (!f.finished[i]) {
                        f.current = i;
                        threadIdx = dim3(static_cast<unsigned>(i % block.x), static_cast<unsigned>(i / block.x), 0);
                        swapcontext(&f.scheduler, &f.threads[i]);
                        left -= f.finished[i] != 0;
                    }
        }
}

} // namespace shim

inline void __syncthreads()
{
    swapcontext(&shim::fibres.threads[shim::fibres.current], &shim::fibres.scheduler);
}

inline uint32_t atomicAdd(uint32_t *p, uint32_t v)
{
    const uint32_t old = *p;
    *p += v;
    return old;
}

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
using cudaStream_t = void *;
struct cudaDeviceProp {
    char name[256];
};

inline const char *cudaGetErrorString(cudaError_t) { return "shim error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int *n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int)
{
    std::strcpy(p->name, "emulated on the CPU");
    return cudaSuccess;
}
// New memory holds garbage, so that a missing initialisation shows up.
template <class T>
cudaError_t cudaMalloc(T **p, size_t bytes)
{
    *p = static_cast<T *>(std::malloc(bytes));
    if (!*p)
        return cudaErrorMemoryAllocation;
    std::memset(static_cast<void *>(*p), 0xA5, bytes);
    return cudaSuccess;
}
template <class T>
cudaError_t cudaMallocHost(T **p, size_t bytes) { return cudaMalloc(p, bytes); }
inline cudaError_t cudaFree(void *p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void *p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void *to, const void *from, size_t n, cudaMemcpyKind) { std::memcpy(to, from, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void *to, const void *from, size_t n, cudaMemcpyKind k, cudaStream_t) { return cudaMemcpy(to, from, n, k); }
inline cudaError_t cudaMemsetAsync(void *p, int v, size_t n, cudaStream_t) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t *s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
