// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
#include "cpu.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>

#ifdef GSCOPE_X86_64
#ifdef _MSC_VER
#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace gscope {
namespace {

#ifdef GSCOPE_X86_64

struct Registers {
    uint32_t a = 0, b = 0, c = 0, d = 0;
};

Registers query(uint32_t leaf)
{
    Registers r;
#ifdef _MSC_VER
    int v[4];
    __cpuid(v, static_cast<int>(leaf & 0x80000000u));
    if (static_cast<uint32_t>(v[0]) >= leaf) {
        __cpuidex(v, static_cast<int>(leaf), 0);
        std::memcpy(&r, v, sizeof r);
    }
#else
    __get_cpuid_count(leaf, 0, &r.a, &r.b, &r.c, &r.d);
#endif
    return r;
}

// The register sets that the operating system saves, or 0.
uint32_t saved_state()
{
    if (!(query(1).c & (1u << 27))) // OSXSAVE
        return 0;
#ifdef _MSC_VER
    return static_cast<uint32_t>(_xgetbv(0));
#else
    uint32_t low, high;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return low;
#endif
}

void detect_features(Cpu &c)
{
    const auto has = [](uint32_t value, uint32_t bits) { return (value & bits) == bits; };
    const uint32_t saved = saved_state();
    const Registers r = query(7);
    const bool avx = has(saved, 0x06) && has(query(1).c, 1u << 28);
#ifdef __APPLE__
    const bool wide = avx; // macOS turns the AVX-512 state on at first use
#else
    const bool wide = avx && has(saved, 0xe6);
#endif
    c.avx2 = avx && has(r.b, 1u << 5);
    c.avx512 = wide && c.avx2 && has(r.b, 1u << 16 | 1u << 17 | 1u << 30 | 1u << 31);
    c.avx512_fast = c.avx512 && has(r.c, 1u << 6); // AVX512_VBMI2 came with the cores that cope well
}

std::string brand()
{
    char text[49] = {};
    for (uint32_t i = 0; i < 3; ++i) {
        const Registers r = query(0x80000002u + i);
        std::memcpy(text + 16 * i, &r, 16);
    }
    return text;
}

#else

void detect_features(Cpu &) {}

std::string brand()
{
#if defined(_WIN32)
#ifdef _MSC_VER
#pragma warning(suppress : 4996) // the returned pointer is read at once
#endif
    const char *id = std::getenv("PROCESSOR_IDENTIFIER");
    return id ? id : "";
#elif defined(__linux__)
    std::ifstream file("/proc/cpuinfo");
    for (std::string line; std::getline(file, line);) {
        const size_t colon = line.find(": ");
        if (colon == std::string::npos)
            continue;
        const std::string value = line.substr(colon + 2);
        if (line.compare(0, 10, "model name") == 0)
            return value;
        if (line.compare(0, 15, "CPU implementer") == 0) {
            static const struct {
                int id;
                const char *name;
            } makers[] = {{0x41, "Arm"}, {0x42, "Broadcom"}, {0x46, "Fujitsu"}, {0x48, "HiSilicon"}, {0x4e, "NVIDIA"},
                          {0x51, "Qualcomm"}, {0x53, "Samsung"}, {0x61, "Apple"}, {0x6d, "Microsoft"}, {0xc0, "Ampere"}};
            for (const auto &m : makers)
                if (std::strtol(value.c_str(), nullptr, 0) == m.id)
                    return std::string(m.name) + " processor";
        }
    }
    return "";
#else
    return "";
#endif
}

#endif

std::string trimmed(const std::string &s)
{
    const size_t first = s.find_first_not_of(" \t");
    return first == std::string::npos ? "" : s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

Cpu detect()
{
    Cpu c;
    detect_features(c);
#ifdef __APPLE__
    char text[128] = {};
    size_t size = sizeof text - 1;
    if (sysctlbyname("machdep.cpu.brand_string", text, &size, nullptr, 0) == 0)
        c.name = trimmed(text);
#ifdef GSCOPE_X86_64
    int translated = 0;
    size = sizeof translated;
    c.translated = sysctlbyname("sysctl.proc_translated", &translated, &size, nullptr, 0) == 0 && translated == 1;
#endif
#endif
    if (c.name.empty())
        c.name = trimmed(brand());
    if (c.name.empty())
        c.name = "unknown processor";
    return c;
}

} // namespace

const Cpu &cpu()
{
    static const Cpu c = detect();
    return c;
}

const std::string &cpu_description()
{
#if defined(__APPLE__)
    const char *const system = "macOS";
#elif defined(_WIN32)
    const char *const system = "Windows";
#elif defined(__ANDROID__)
    const char *const system = "Android";
#elif defined(__linux__)
    const char *const system = "Linux";
#else
    const char *const system = "other system";
#endif
#if defined(GSCOPE_X86_64)
    const char *const architecture = "x86-64";
#elif defined(GSCOPE_ARM64)
    const char *const architecture = "ARM64";
#else
    const char *const architecture = "other architecture";
#endif
    static const std::string text = cpu().name + " (" + system + ", " + architecture
                                    + (cpu().translated ? " under Rosetta; the ARM64 build is faster)" : ")");
    return text;
}

} // namespace gscope
