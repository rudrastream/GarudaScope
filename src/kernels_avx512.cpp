// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Compiled with AVX-512 F, BW, DQ and VL enabled; only reached after a run-time CPU check.
#include "cpu.h"

#ifdef GSCOPE_X86_64 // empty in the ARM half of a universal macOS build
#define GSCOPE_KERNELS kernels_avx512
#define GSCOPE_ISA isa_avx512
#define GSCOPE_KERNELS_LABEL "AVX-512"
#include "kernels_body.h"
#endif
