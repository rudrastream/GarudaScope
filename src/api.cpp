// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#include "engine.h"

#include <cmath>
#include <memory>
#include <new>
#include <thread>

#ifndef GSCOPE_VERSION
#define GSCOPE_VERSION "unknown"
#endif

struct gscope_context {
    gscope_context(const gscope_config &c, std::unique_ptr<gscope::Accelerator> a) : engine(c, std::move(a)) {}
    gscope::Engine engine;
};

namespace {

bool valid(const gscope_config &c)
{
    const auto flag = [](int v, int hi) { return v >= 0 && v <= hi; };
    for (uint32_t r : c.reserved)
        if (r)
            return false;
    return c.struct_size == sizeof(gscope_config) && c.width >= 16 && c.width <= 16384 && c.height >= 16
           && c.height <= 16384 && (c.bit_depth == 8 || c.bit_depth == 10 || c.bit_depth == 12)
           && flag(c.chroma, GSCOPE_444) && flag(c.layout, GSCOPE_SEMIPLANAR) && flag(c.transfer, GSCOPE_HLG) && flag(c.range, GSCOPE_RANGE_FULL)
           && flag(c.chroma_position, GSCOPE_CHROMA_LEFT)
           && flag(c.device, GSCOPE_DEVICE_OPENCL) && flag(c.simd, GSCOPE_SIMD_AVX512) && c.device_index >= 0
           && (c.block_size == 8 || c.block_size == 16 || c.block_size == 32 || c.block_size == 64)
           && std::isfinite(c.quant_step) && c.quant_step >= 0.5f && c.quant_step <= 255.0f
           && std::isfinite(c.coring) && c.coring >= 0.0f && (c.qp == 0.0f || (c.qp >= 1.0f && c.qp <= 51.0f));
}

} // namespace

extern "C" {

const char *gscope_version(void)
{
    return GSCOPE_VERSION;
}

const char *gscope_status_text(gscope_status status)
{
    switch (status) {
    case GSCOPE_OK: return "ok";
    case GSCOPE_AGAIN: return "no result ready yet";
    case GSCOPE_END: return "no more results";
    case GSCOPE_ERR_ARGUMENT: return "invalid argument";
    case GSCOPE_ERR_MEMORY: return "out of memory";
    case GSCOPE_ERR_INTERNAL: return "internal error";
    case GSCOPE_ERR_DEVICE: return "the requested device is not available";
    case GSCOPE_ERR_SIMD: return "this processor does not support the requested SIMD level";
    }
    return "unknown status";
}

void gscope_config_init(gscope_config *c)
{
    if (!c)
        return;
    *c = gscope_config{};
    c->struct_size = sizeof(gscope_config);
    c->bit_depth = 8;
    c->chroma = GSCOPE_420;
    c->block_size = 32;
    c->quant_step = 10.0f;
    c->analyse_chroma = 1;
}

gscope_status gscope_open(const gscope_config *config, gscope_context **out)
{
    if (!out)
        return GSCOPE_ERR_ARGUMENT;
    *out = nullptr;
    if (!config || !valid(*config))
        return GSCOPE_ERR_ARGUMENT;
    try {
        if (!gscope::find_kernels(config->simd))
            return GSCOPE_ERR_SIMD;
        std::unique_ptr<gscope::Accelerator> accelerator;
        // Even small processors are fast enough for most videos, so take a graphics card only
        // when there are very few threads.
        constexpr unsigned kEnoughThreads = 4;
        const unsigned threads = config->threads ? config->threads : std::thread::hardware_concurrency();
        const bool automatic = config->device == GSCOPE_DEVICE_AUTO && threads < kEnoughThreads;
        (void)automatic;
#ifdef GSCOPE_HAVE_CUDA
        if (config->device == GSCOPE_DEVICE_CUDA || automatic)
            accelerator = gscope::make_cuda_accelerator(gscope::Engine::accelerator_setup(*config), config->device_index);
#endif
#ifdef GSCOPE_HAVE_OPENCL
        if (!accelerator && (config->device == GSCOPE_DEVICE_OPENCL || automatic))
            accelerator = gscope::make_opencl_accelerator(gscope::Engine::accelerator_setup(*config), config->device_index, automatic);
#endif
        if ((config->device == GSCOPE_DEVICE_CUDA || config->device == GSCOPE_DEVICE_OPENCL) && !accelerator)
            return GSCOPE_ERR_DEVICE;
        *out = new gscope_context(*config, std::move(accelerator));
        return GSCOPE_OK;
    } catch (const std::bad_alloc &) {
        return GSCOPE_ERR_MEMORY;
    } catch (...) {
        return GSCOPE_ERR_INTERNAL;
    }
}

void gscope_close(gscope_context *ctx)
{
    delete ctx;
}

const char *gscope_cpu(void)
{
    try {
        return gscope::cpu_description().c_str();
    } catch (...) {
        return "unknown processor";
    }
}

const char *gscope_device_name(gscope_device device, int index)
{
    static thread_local std::string name;
    try {
        name.clear();
        (void)index;
        if (device == GSCOPE_DEVICE_CPU && index == 0)
            name = gscope::cpu().name;
#ifdef GSCOPE_HAVE_CUDA
        if (device == GSCOPE_DEVICE_CUDA)
            name = gscope::cuda_device_name(index);
#endif
#ifdef GSCOPE_HAVE_OPENCL
        if (device == GSCOPE_DEVICE_OPENCL)
            name = gscope::opencl_device_name(index);
#endif
        return name.c_str();
    } catch (...) {
        return "";
    }
}

const char *gscope_backend(const gscope_context *ctx)
{
    return ctx ? ctx->engine.backend() : "";
}

size_t gscope_block_count(const gscope_context *ctx, uint32_t *columns, uint32_t *rows)
{
    if (!ctx)
        return 0;
    const auto c = static_cast<uint32_t>(ctx->engine.columns()), r = static_cast<uint32_t>(ctx->engine.rows());
    if (columns)
        *columns = c;
    if (rows)
        *rows = r;
    return static_cast<size_t>(c) * r;
}

gscope_status gscope_push(gscope_context *ctx, const gscope_picture *picture)
{
    if (!ctx || !picture)
        return GSCOPE_ERR_ARGUMENT;
    try {
        return ctx->engine.push(*picture);
    } catch (const std::bad_alloc &) {
        return GSCOPE_ERR_MEMORY;
    } catch (...) {
        return GSCOPE_ERR_INTERNAL;
    }
}

gscope_status gscope_pull(gscope_context *ctx, int wait, gscope_metrics *metrics, const gscope_maps *maps)
{
    if (!ctx || !metrics)
        return GSCOPE_ERR_ARGUMENT;
    try {
        return ctx->engine.pull(wait != 0, *metrics, maps);
    } catch (const std::bad_alloc &) {
        return GSCOPE_ERR_MEMORY;
    } catch (...) {
        return GSCOPE_ERR_INTERNAL;
    }
}

size_t gscope_qp_offsets(const gscope_context *ctx, const float *map, uint32_t unit, float strength, float *offsets)
{
    if (!ctx || !map || !std::isfinite(strength) || (unit != 8 && unit != 16 && unit != 32 && unit != 64))
        return 0;
    return ctx->engine.qp_offsets(map, unit, strength, offsets);
}

} // extern "C"
