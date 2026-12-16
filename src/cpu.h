// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// What the program was built for and what the processor can do.
#pragma once
#include <string>

// On macOS one compile command can build for both processors, so decide here and not
// in CMake.
#if defined(__x86_64__) || defined(_M_X64)
#define GSCOPE_X86_64 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#define GSCOPE_ARM64 1
#endif

namespace gscope {

struct Cpu {
    std::string name;        // as the processor or the system reports it
    bool avx2 = false;
    bool avx512 = false;     // F, BW, DQ and VL, and the system saves the registers
    bool avx512_fast = false; // wide vectors do not lower the clock much: Ice Lake, Zen 4 and later
    bool translated = false; // an x86-64 build that runs on Apple silicon
};

const Cpu &cpu(); // detected once

// For example "Apple M3 (macOS, ARM64)".
const std::string &cpu_description();

} // namespace gscope
