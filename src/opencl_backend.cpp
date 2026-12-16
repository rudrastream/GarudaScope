// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// OpenCL implementation of Accelerator. The OpenCL library of the system is looked up at
// run time: building needs no SDK, and the program also runs where there is none.
#define _CRT_SECURE_NO_WARNINGS // Visual C++ dislikes std::getenv
#include "accelerator.h"
#include "opencl_kernels.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define CL_CALL __stdcall
#else
#include <dlfcn.h>
#define CL_CALL
#endif

namespace gscope {
namespace {

constexpr int kPad = 32; // AnalysisPlane::kPad
constexpr int kToneBins = 64;

// ---------------------------------------------------------------------------
// The part of the OpenCL 1.2 interface in use, from the Khronos specification

using Status = int32_t;
using Flags = uint64_t;
using Handle = void *; // platforms, devices, contexts and so on are opaque pointers

enum : uint32_t {
    kDeviceType = 0x1000, kDeviceMaxGroup = 0x1004, kDeviceAvailable = 0x1027, kDeviceCompiler = 0x1028,
    kDeviceLittleEndian = 0x1026, kDeviceSingleFp = 0x101B, kDeviceName = 0x102B, kDeviceProfile = 0x102E,
    kDeviceVersion = 0x102F, kDeviceUnifiedMemory = 0x1035, kProgramBuildLog = 0x1183, kKernelGroupSize = 0x11B0
};
constexpr Flags kTypeGpu = 1 << 2, kTypeAll = 0xFFFFFFFF, kRoundToNearest = 1 << 2;
constexpr Flags kReadWrite = 1 << 0, kReadOnly = 1 << 2, kCopyHost = 1 << 5;

struct Api {
    Status(CL_CALL *GetPlatformIDs)(uint32_t, Handle *, uint32_t *);
    Status(CL_CALL *GetDeviceIDs)(Handle, Flags, uint32_t, Handle *, uint32_t *);
    Status(CL_CALL *GetDeviceInfo)(Handle, uint32_t, size_t, void *, size_t *);
    Handle(CL_CALL *CreateContext)(const intptr_t *, uint32_t, const Handle *, void *, void *, Status *);
    Status(CL_CALL *ReleaseContext)(Handle);
    Handle(CL_CALL *CreateCommandQueue)(Handle, Handle, Flags, Status *);
    Status(CL_CALL *ReleaseCommandQueue)(Handle);
    Handle(CL_CALL *CreateBuffer)(Handle, Flags, size_t, void *, Status *);
    Status(CL_CALL *ReleaseMemObject)(Handle);
    Handle(CL_CALL *CreateProgramWithSource)(Handle, uint32_t, const char **, const size_t *, Status *);
    Status(CL_CALL *BuildProgram)(Handle, uint32_t, const Handle *, const char *, void *, void *);
    Status(CL_CALL *GetProgramBuildInfo)(Handle, Handle, uint32_t, size_t, void *, size_t *);
    Status(CL_CALL *ReleaseProgram)(Handle);
    Handle(CL_CALL *CreateKernel)(Handle, const char *, Status *);
    Status(CL_CALL *ReleaseKernel)(Handle);
    Status(CL_CALL *SetKernelArg)(Handle, uint32_t, size_t, const void *);
    Status(CL_CALL *GetKernelWorkGroupInfo)(Handle, Handle, uint32_t, size_t, void *, size_t *);
    Status(CL_CALL *EnqueueNDRangeKernel)(Handle, Handle, uint32_t, const size_t *, const size_t *, const size_t *, uint32_t,
                                          const Handle *, Handle *);
    Status(CL_CALL *EnqueueReadBuffer)(Handle, Handle, uint32_t, size_t, size_t, void *, uint32_t, const Handle *, Handle *);
    Status(CL_CALL *EnqueueWriteBuffer)(Handle, Handle, uint32_t, size_t, size_t, const void *, uint32_t, const Handle *, Handle *);
    Status(CL_CALL *Flush)(Handle);
    Status(CL_CALL *Finish)(Handle);
};

// Null when the system has no OpenCL.
const Api *api()
{
    static const Api *const loaded = []() -> const Api * {
#ifdef _WIN32
        const HMODULE library = LoadLibraryExA("OpenCL.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        const auto find = [&](const char *name) { return reinterpret_cast<void *>(GetProcAddress(library, name)); };
#else
        void *library = nullptr;
#ifdef __APPLE__
        for (const char *name : {"/System/Library/Frameworks/OpenCL.framework/OpenCL"})
#else
        for (const char *name : {"libOpenCL.so.1", "libOpenCL.so"})
#endif
            if (!library)
                library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        const auto find = [&](const char *name) { return dlsym(library, name); };
#endif
        if (!library)
            return nullptr;
        static Api a;
        bool complete = true;
        const auto bind = [&](auto &function, const char *name) {
            function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(find(name));
            complete = complete && function;
        };
#define GSCOPE_BIND(name) bind(a.name, "cl" #name)
        GSCOPE_BIND(GetPlatformIDs);
        GSCOPE_BIND(GetDeviceIDs);
        GSCOPE_BIND(GetDeviceInfo);
        GSCOPE_BIND(CreateContext);
        GSCOPE_BIND(ReleaseContext);
        GSCOPE_BIND(CreateCommandQueue);
        GSCOPE_BIND(ReleaseCommandQueue);
        GSCOPE_BIND(CreateBuffer);
        GSCOPE_BIND(ReleaseMemObject);
        GSCOPE_BIND(CreateProgramWithSource);
        GSCOPE_BIND(BuildProgram);
        GSCOPE_BIND(GetProgramBuildInfo);
        GSCOPE_BIND(ReleaseProgram);
        GSCOPE_BIND(CreateKernel);
        GSCOPE_BIND(ReleaseKernel);
        GSCOPE_BIND(SetKernelArg);
        GSCOPE_BIND(GetKernelWorkGroupInfo);
        GSCOPE_BIND(EnqueueNDRangeKernel);
        GSCOPE_BIND(EnqueueReadBuffer);
        GSCOPE_BIND(EnqueueWriteBuffer);
        GSCOPE_BIND(Flush);
        GSCOPE_BIND(Finish);
#undef GSCOPE_BIND
        return complete ? &a : nullptr;
    }();
    return loaded;
}

void check(Status status, const char *what)
{
    if (status != 0)
        throw std::runtime_error(std::string("OpenCL: ") + what + " failed with " + std::to_string(status));
}

// ---------------------------------------------------------------------------
// Devices

template <class T>
T number(Handle device, uint32_t what)
{
    T value{};
    return api()->GetDeviceInfo(device, what, sizeof value, &value, nullptr) == 0 ? value : T{};
}

std::string text(Handle device, uint32_t what)
{
    size_t size = 0;
    if (api()->GetDeviceInfo(device, what, 0, nullptr, &size) != 0 || !size)
        return "";
    std::string s(size, '\0');
    api()->GetDeviceInfo(device, what, size, s.data(), nullptr);
    s.resize(s.find('\0') == std::string::npos ? size : s.find('\0'));
    return s;
}

struct Device {
    Handle id;
    std::string name;
    int rank; // 0 = GPU with its own memory, 1 = GPU in the processor, 2 = others such as the CPU itself
};

// Every device that can give exact results, the best first.
std::vector<Device> find_devices()
{
    std::vector<Device> found;
    if (!api())
        return found;
    uint32_t count = 0;
    if (api()->GetPlatformIDs(0, nullptr, &count) != 0 || !count)
        return found;
    std::vector<Handle> platforms(count);
    api()->GetPlatformIDs(count, platforms.data(), nullptr);
    for (Handle platform : platforms) {
        uint32_t n = 0;
        if (api()->GetDeviceIDs(platform, kTypeAll, 0, nullptr, &n) != 0 || !n)
            continue;
        std::vector<Handle> ids(n);
        api()->GetDeviceIDs(platform, kTypeAll, n, ids.data(), nullptr);
        for (Handle id : ids) {
            const std::string version = text(id, kDeviceVersion); // "OpenCL 1.2 ..."
            const bool usable = number<uint32_t>(id, kDeviceAvailable) && number<uint32_t>(id, kDeviceCompiler)
                                && number<uint32_t>(id, kDeviceLittleEndian) && text(id, kDeviceProfile) == "FULL_PROFILE"
                                && (number<Flags>(id, kDeviceSingleFp) & kRoundToNearest)
                                && number<size_t>(id, kDeviceMaxGroup) >= 64 && version.size() > 9
                                && version.compare(7, 3, "1.2") >= 0;
            if (!usable)
                continue;
            const bool gpu = (number<Flags>(id, kDeviceType) & kTypeGpu) != 0;
            found.push_back({id, text(id, kDeviceName), !gpu ? 2 : number<uint32_t>(id, kDeviceUnifiedMemory) ? 1 : 0});
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const Device &a, const Device &b) { return a.rank < b.rank; });
    return found;
}

// ---------------------------------------------------------------------------
// Owners of OpenCL objects

template <Status(CL_CALL *Api::*Release)(Handle)>
class Owned {
public:
    Owned() = default;
    explicit Owned(Handle h) : h_(h) {}
    Owned(Owned &&other) noexcept : h_(std::exchange(other.h_, nullptr)) {}
    Owned &operator=(Owned &&other) noexcept
    {
        std::swap(h_, other.h_);
        return *this;
    }
    ~Owned()
    {
        if (h_)
            (api()->*Release)(h_);
    }
    Handle get() const { return h_; }

private:
    Handle h_ = nullptr;
};
using Context = Owned<&Api::ReleaseContext>;
using Queue = Owned<&Api::ReleaseCommandQueue>;
using Program = Owned<&Api::ReleaseProgram>;
using Kernel = Owned<&Api::ReleaseKernel>;
using Buffer = Owned<&Api::ReleaseMemObject>;

Buffer make_buffer(Handle context, size_t bytes, Flags flags = kReadWrite, const void *data = nullptr)
{
    if (!bytes)
        return {};
    Status status = 0;
    Buffer b(api()->CreateBuffer(context, flags | (data ? kCopyHost : 0), bytes, const_cast<void *>(data), &status));
    check(status, "creating a buffer");
    return b;
}

struct Local {
    size_t bytes;
};

void set_argument(Handle kernel, uint32_t i, const Buffer &b)
{
    const Handle h = b.get();
    check(api()->SetKernelArg(kernel, i, sizeof h, &h), "setting an argument");
}
void set_argument(Handle kernel, uint32_t i, Local l)
{
    check(api()->SetKernelArg(kernel, i, l.bytes, nullptr), "setting an argument");
}
void set_argument(Handle kernel, uint32_t i, int32_t v)
{
    check(api()->SetKernelArg(kernel, i, sizeof v, &v), "setting an argument");
}
void set_argument(Handle kernel, uint32_t i, float v)
{
    check(api()->SetKernelArg(kernel, i, sizeof v, &v), "setting an argument");
}

template <class... Args>
void set_arguments(const Kernel &kernel, const Args &...args)
{
    uint32_t i = 0;
    (set_argument(kernel.get(), i++, args), ...);
}

// ---------------------------------------------------------------------------

struct PlaneSize {
    PlaneSize(int block_columns, int block_rows, int n)
        : stride(block_columns * n + 2 * kPad), lines(block_rows * n + 2 * kPad), blocks(block_columns * block_rows),
          columns(block_columns)
    {
    }
    size_t bytes() const { return static_cast<size_t>(stride) * lines * sizeof(uint16_t); }
    int origin() const { return kPad * stride + kPad; }
    int stride, lines, blocks, columns;
};

struct ClFrame : Accelerator::Frame {
    Buffer plane;
};

struct Scores {
    Buffer cost, level;
};

struct ClLane : Accelerator::Lane {
    ~ClLane() override
    {
        if (queue.get())
            api()->Finish(queue.get());
    }
    Buffer input, chroma_plane, tones, first, vectors;
    Scores luma, u, v;
    // Kernels hold their arguments, so every thread needs its own.
    Kernel fill_plane, block_cost, first_search, second_search, count_tones, clear_tones;
    Queue queue;
};

class ClAccelerator : public Accelerator {
public:
    ClAccelerator(const AcceleratorSetup &setup, const Device &device)
        : s_(setup), device_(device.id), luma_(setup.columns, setup.rows, setup.block),
          chroma_(setup.chroma_columns, setup.chroma_rows, setup.block), has_chroma_(setup.chroma.width > 0),
          luma_bytes_(static_cast<size_t>(setup.luma.width) * setup.luma.height * setup.bytes),
          chroma_bytes_(has_chroma_ ? static_cast<size_t>(setup.chroma.width) * setup.chroma.height * setup.bytes : 0),
          name_("OpenCL, " + device.name)
    {
        Status status = 0;
        context_ = Context(api()->CreateContext(nullptr, 1, &device_, nullptr, nullptr, &status));
        check(status, "creating a context");
        build();
        factors_ = make_buffer(context_.get(), (static_cast<size_t>(s_.block) - 1) * sizeof(float), kReadOnly, dct_factors(s_.block));
        make_lane(); // reports a device that cannot run the kernels now and not at the first frame
    }

    std::string name() const override { return name_; }

    std::unique_ptr<Frame> make_frame() override
    {
        auto frame = std::make_unique<ClFrame>();
        frame->plane = make_buffer(context_.get(), luma_.bytes());
        return frame;
    }

    std::unique_ptr<Lane> make_lane() override
    {
        auto lane = std::make_unique<ClLane>();
        const Handle c = context_.get();
        Status status = 0;
        lane->queue = Queue(api()->CreateCommandQueue(c, device_, 0, &status));
        check(status, "creating a queue");
        const auto scores = [&](Scores &s, int blocks) {
            s.cost = make_buffer(c, static_cast<size_t>(blocks) * sizeof(float));
            s.level = make_buffer(c, static_cast<size_t>(blocks) * sizeof(float));
        };
        lane->input = make_buffer(c, chroma_offset(2), kReadOnly);
        scores(lane->luma, luma_.blocks);
        if (has_chroma_) {
            lane->chroma_plane = make_buffer(c, chroma_.bytes());
            scores(lane->u, chroma_.blocks);
            scores(lane->v, chroma_.blocks);
        }
        lane->tones = make_buffer(c, kToneBins * sizeof(uint32_t));
        lane->first = make_buffer(c, static_cast<size_t>(luma_.blocks) * 4 * sizeof(int32_t));
        lane->vectors = make_buffer(c, static_cast<size_t>(luma_.blocks) * sizeof(Vector));

        const auto n = static_cast<size_t>(s_.block);
        lane->fill_plane = make_kernel("fill_plane", 1);
        lane->block_cost = make_kernel("block_cost", n);
        lane->first_search = make_kernel("first_search", n);
        lane->second_search = make_kernel("second_search", n);
        lane->count_tones = make_kernel("count_tones", kToneBins);
        lane->clear_tones = make_kernel("clear_tones", 1);
        return lane;
    }

    void spatial_start(Lane &lane_base, Frame &frame_base, const uint8_t *const *planes) override
    {
        auto &lane = static_cast<ClLane &>(lane_base);
        const Buffer &plane = static_cast<ClFrame &>(frame_base).plane;
        // The samples stay valid until spatial_finish(), so there is no need to wait.
        write(lane, planes[0], luma_bytes_, 0);
        fill(lane, 0, s_.luma, luma_, plane);
        score(lane, luma_, plane, nullptr, lane.luma);
        set_arguments(lane.clear_tones, lane.tones);
        run(lane, lane.clear_tones, {kToneBins}, {});
        const size_t lines = static_cast<size_t>(s_.rows * s_.block + 3) / 4;
        set_arguments(lane.count_tones, plane, luma_.origin(), luma_.stride, s_.columns * s_.block, lane.tones,
                      Local{kToneBins * sizeof(uint32_t)});
        run(lane, lane.count_tones, {lines * kToneBins}, {kToneBins});
        for (int i = 0; has_chroma_ && i < 2; ++i) {
            const size_t offset = chroma_offset(i);
            write(lane, planes[i + 1], chroma_bytes_, offset);
            fill(lane, offset, s_.chroma, chroma_, lane.chroma_plane);
            score(lane, chroma_, lane.chroma_plane, nullptr, i ? lane.v : lane.u);
        }
        check(api()->Flush(lane.queue.get()), "flushing");
    }

    void spatial_finish(Lane &lane_base, SpatialResult &out) override
    {
        auto &lane = static_cast<ClLane &>(lane_base);
        read(lane, lane.luma.cost, out.cost[0], luma_.blocks);
        read(lane, lane.luma.level, out.level[0], luma_.blocks);
        const int chroma_blocks = has_chroma_ ? chroma_.blocks : 0;
        read(lane, lane.u.cost, out.cost[1], chroma_blocks);
        read(lane, lane.u.level, out.level[1], chroma_blocks);
        read(lane, lane.v.cost, out.cost[2], chroma_blocks);
        read(lane, lane.v.level, out.level[2], chroma_blocks);
        read(lane, lane.tones, out.tones, kToneBins);
        check(api()->Finish(lane.queue.get()), "the spatial stage");
    }

    void temporal(Lane &lane_base, const Frame &current, const Frame &previous, TemporalResult &out) override
    {
        auto &lane = static_cast<ClLane &>(lane_base);
        const Buffer &src = static_cast<const ClFrame &>(current).plane, &ref = static_cast<const ClFrame &>(previous).plane;
        const auto n = static_cast<size_t>(s_.block), items = static_cast<size_t>(luma_.blocks) * n;
        const Local shared{(8 * n + 6) * sizeof(uint32_t)}; // Search
        set_arguments(lane.first_search, src, ref, luma_.origin(), luma_.stride, luma_.columns, lane.first, shared);
        run(lane, lane.first_search, {items}, {n});
        set_arguments(lane.second_search, src, ref, luma_.origin(), luma_.stride, luma_.columns, s_.rows, lane.first, lane.vectors,
                      shared);
        run(lane, lane.second_search, {items}, {n});
        score(lane, luma_, src, &ref, lane.luma);
        read(lane, lane.luma.cost, out.cost, luma_.blocks);
        read(lane, lane.luma.level, out.level, luma_.blocks);
        read(lane, lane.vectors, out.vectors, luma_.blocks);
        check(api()->Finish(lane.queue.get()), "the temporal stage");
    }

private:
    // Planes start at multiples of 4 bytes.
    size_t padded_chroma() const { return (chroma_bytes_ + 3) / 4 * 4; }
    size_t chroma_offset(int i) const { return (luma_bytes_ + 3) / 4 * 4 + i * padded_chroma(); }

    void build()
    {
        Status status = 0;
        const char *source = kOpenClSource;
        program_ = Program(api()->CreateProgramWithSource(context_.get(), 1, &source, nullptr, &status));
        check(status, "creating the program");
        const auto define = [](const char *name, const std::string &value) { return std::string(" -D") + name + "=" + value; };
        const std::string options = "-cl-std=CL1.2" + define("N", std::to_string(s_.block))
                                    + define("SAMPLE", s_.bytes == 1 ? "uchar" : "ushort") + define("PAD", std::to_string(kPad))
                                    + define("MAX_VECTOR", std::to_string(kMaxVector))
                                    + define("VECTOR_PENALTY", std::to_string(kVectorPenalty))
                                    + define("STILL_PER_SAMPLE", std::to_string(kStillPerSample))
                                    + define("FIRST_STEP", std::to_string(kFirstStep))
                                    + define("TONE_BINS", std::to_string(kToneBins));
        status = api()->BuildProgram(program_.get(), 1, &device_, options.c_str(), nullptr, nullptr);
        if (status != 0) {
            size_t size = 0;
            api()->GetProgramBuildInfo(program_.get(), device_, kProgramBuildLog, 0, nullptr, &size);
            std::string log(size, '\0');
            api()->GetProgramBuildInfo(program_.get(), device_, kProgramBuildLog, size, log.data(), nullptr);
            throw std::runtime_error("OpenCL: the driver of " + name_ + " rejects the program:\n" + log);
        }
    }

    Kernel make_kernel(const char *name, size_t group) const
    {
        Status status = 0;
        Kernel k(api()->CreateKernel(program_.get(), name, &status));
        check(status, name);
        size_t most = 0;
        check(api()->GetKernelWorkGroupInfo(k.get(), device_, kKernelGroupSize, sizeof most, &most, nullptr), name);
        if (most < group)
            throw std::runtime_error(std::string("OpenCL: work-groups are too small for ") + name);
        return k;
    }

    struct Range {
        size_t x, y = 0;
    };

    // A local size of {} lets the driver choose.
    static void run(ClLane &lane, const Kernel &kernel, Range global, std::initializer_list<size_t> local)
    {
        const size_t size[2] = {global.x, global.y};
        check(api()->EnqueueNDRangeKernel(lane.queue.get(), kernel.get(), global.y ? 2 : 1, nullptr, size,
                                          local.size() ? local.begin() : nullptr, 0, nullptr, nullptr), "starting a kernel");
    }

    static void write(ClLane &lane, const uint8_t *from, size_t bytes, size_t offset)
    {
        check(api()->EnqueueWriteBuffer(lane.queue.get(), lane.input.get(), 0, offset, bytes, from, 0, nullptr, nullptr),
              "uploading");
    }

    // `out` is complete after the next Finish().
    template <class T>
    static void read(ClLane &lane, const Buffer &from, std::vector<T> &out, int count)
    {
        out.resize(static_cast<size_t>(count));
        if (count)
            check(api()->EnqueueReadBuffer(lane.queue.get(), from.get(), 0, 0, out.size() * sizeof(T), out.data(), 0, nullptr, nullptr),
                  "downloading");
    }

    void fill(ClLane &lane, size_t offset, const PlaneShape &shape, const PlaneSize &size, const Buffer &out) const
    {
        set_arguments(lane.fill_plane, lane.input, static_cast<int32_t>(offset), shape.width, shape.height, shape.out_w, shape.out_h,
                      shape.half, shape.shift, out, size.stride);
        run(lane, lane.fill_plane, {static_cast<size_t>(size.stride), static_cast<size_t>(size.lines)}, {});
    }

    // With `ref`, scores the difference from what the vectors point at.
    void score(ClLane &lane, const PlaneSize &size, const Buffer &src, const Buffer *ref, const Scores &out) const
    {
        const auto n = static_cast<size_t>(s_.block);
        const CostParams &c = s_.cost;
        set_arguments(lane.block_cost, src, ref ? *ref : src, ref ? 1 : 0, size.origin(), size.stride, size.columns, lane.vectors,
                      factors_, c.gain, c.edge, c.corner, c.dead, c.level, out.cost, out.level, Local{n * n * sizeof(float)},
                      Local{n * sizeof(float)});
        run(lane, lane.block_cost, {static_cast<size_t>(size.blocks) * n}, {n});
    }

    const AcceleratorSetup s_;
    const Handle device_;
    const PlaneSize luma_, chroma_;
    const bool has_chroma_;
    const size_t luma_bytes_, chroma_bytes_;
    const std::string name_;
    Context context_;
    Program program_;
    Buffer factors_;
};

} // namespace

// Devices that also work: some report themselves as usable but cannot build or run the program, for
// example under Rosetta on a Mac. Each is tried once with a small picture; the answer is kept.
const std::vector<Device> &working_devices()
{
    static const std::vector<Device> devices = [] {
        AcceleratorSetup probe{};
        probe.luma = {64, 64, 32, 32, 1, 0};
        probe.chroma = {32, 32, 16, 16, 1, 0};
        probe.columns = probe.rows = 2;
        probe.chroma_columns = probe.chroma_rows = 1;
        probe.block = 16;
        probe.bytes = 1;
        probe.cost = cost_params(probe.block, 1.0f, 0.5f);
        std::vector<Device> found;
        for (const Device &device : find_devices()) {
            try {
                ClAccelerator test(probe, device);
                found.push_back(device);
            } catch (const std::exception &e) {
                if (std::getenv("GARUDASCOPE_DEBUG"))
                    std::fprintf(stderr, "%s\n", e.what());
            }
        }
        return found;
    }();
    return devices;
}

std::string opencl_device_name(int index)
{
    const auto &devices = working_devices();
    return index >= 0 && static_cast<size_t>(index) < devices.size() ? devices[index].name : "";
}

std::unique_ptr<Accelerator> make_opencl_accelerator(const AcceleratorSetup &setup, int index, bool automatic)
{
    const auto &devices = working_devices();
    if (index < 0 || static_cast<size_t>(index) >= devices.size() || (automatic && devices[index].rank > 0))
        return nullptr;
    try {
        return std::make_unique<ClAccelerator>(setup, devices[index]);
    } catch (const std::runtime_error &e) {
        // Drivers differ, so give people a way to see what theirs dislikes.
        if (std::getenv("GARUDASCOPE_DEBUG"))
            std::fprintf(stderr, "%s\n", e.what());
        return nullptr;
    }
}

} // namespace gscope
