// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Macros for code shared between instruction sets and CUDA.
#pragma once

// Marks functions for host and device, always inlined.
#if defined(__CUDACC__)
#define GSCOPE_HD __host__ __device__ __forceinline__
#elif defined(_MSC_VER)
#define GSCOPE_HD __forceinline
#else
#define GSCOPE_HD inline __attribute__((always_inline))
#endif

// Shared inline functions live in a namespace named after the instruction set. Without
// it, the linker could keep the AVX2 copy of a function for code that runs everywhere.
#ifndef GSCOPE_ISA
#define GSCOPE_ISA common
#endif
