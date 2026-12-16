// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Integer lanes for sample rows: sums of neighbours, absolute and squared
// differences. Integer arithmetic is exact, so the lane count may differ per target.
#pragma once
#include "vec8.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace gscope {
namespace {

// Samples8, Samples16 and Samples32 hold that many samples of at most 12 bits each.
// WideSamples is the widest one the target has.
#if defined(__SSE2__) || defined(_M_X64)

struct Samples8 {
    static constexpr int kWidth = 8;
    __m128i v;
    static Samples8 load(const uint16_t *p) { return {_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))}; }
    static Samples8 load(const uint8_t *p)
    {
        return {_mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)), _mm_setzero_si128())};
    }
    // Four samples from each of two rows.
    static Samples8 load_rows(const uint16_t *p, const uint16_t *q)
    {
        return {_mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)), _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q)))};
    }
    static Samples8 zero() { return {_mm_setzero_si128()}; }
    void store(uint16_t *p) const { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), v); }
    friend Samples8 operator+(Samples8 a, Samples8 b) { return {_mm_add_epi16(a.v, b.v)}; }
    friend Samples8 operator-(Samples8 a, Samples8 b) { return {_mm_sub_epi16(a.v, b.v)}; }
    static Samples8 distance(Samples8 a, Samples8 b) { return (a - b).magnitude(); }
    Samples8 magnitude() const { return {_mm_max_epi16(v, _mm_sub_epi16(_mm_setzero_si128(), v))}; }
    Samples8 rounded_shift(int n) const
    {
        const __m128i bias = _mm_set1_epi16(static_cast<short>(n ? 1 << (n - 1) : 0));
        return {_mm_srl_epi16(_mm_add_epi16(v, bias), _mm_cvtsi32_si128(n))};
    }
    static Samples8 pairs(const uint8_t *p)
    {
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        return {_mm_add_epi16(_mm_and_si128(b, _mm_set1_epi16(0xff)), _mm_srli_epi16(b, 8))};
    }
    static Samples8 pairs(const uint16_t *p)
    {
        const __m128i one = _mm_set1_epi16(1);
        return {_mm_packs_epi32(_mm_madd_epi16(load(p).v, one), _mm_madd_epi16(load(p + kWidth).v, one))};
    }
    // Products with o added in pairs, as signed 32-bit lanes.
    using Sums = __m128i;
    static Sums no_sums() { return _mm_setzero_si128(); }
    Sums add_products(Sums s, Samples8 o) const { return _mm_add_epi32(s, _mm_madd_epi16(v, o.v)); }
    static int32_t reduce(Sums s)
    {
        const __m128i h = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
        return _mm_cvtsi128_si32(_mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1)));
    }
    static Samples8 ones() { return {_mm_set1_epi16(1)}; }
    int32_t sum() const { return reduce(add_products(no_sums(), ones())); }
};

#elif defined(__aarch64__) || defined(_M_ARM64)

struct Samples8 {
    static constexpr int kWidth = 8;
    int16x8_t v;
    static Samples8 load(const uint16_t *p) { return {vreinterpretq_s16_u16(vld1q_u16(p))}; }
    static Samples8 load(const uint8_t *p) { return {vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p)))}; }
    static Samples8 load_rows(const uint16_t *p, const uint16_t *q) { return {vreinterpretq_s16_u16(vcombine_u16(vld1_u16(p), vld1_u16(q)))}; }
    static Samples8 zero() { return {vdupq_n_s16(0)}; }
    void store(uint16_t *p) const { vst1q_u16(p, vreinterpretq_u16_s16(v)); }
    friend Samples8 operator+(Samples8 a, Samples8 b) { return {vaddq_s16(a.v, b.v)}; }
    friend Samples8 operator-(Samples8 a, Samples8 b) { return {vsubq_s16(a.v, b.v)}; }
    static Samples8 distance(Samples8 a, Samples8 b) { return {vabdq_s16(a.v, b.v)}; }
    Samples8 rounded_shift(int n) const { return {vrshlq_s16(v, vdupq_n_s16(static_cast<int16_t>(-n)))}; }
    static Samples8 pairs(const uint8_t *p) { return {vreinterpretq_s16_u16(vpaddlq_u8(vld1q_u8(p)))}; }
    static Samples8 pairs(const uint16_t *p) { return {vpaddq_s16(load(p).v, load(p + kWidth).v)}; }
    using Sums = int32x4_t;
    static Sums no_sums() { return vdupq_n_s32(0); }
    Sums add_products(Sums s, Samples8 o) const
    {
        return vmlal_s16(vmlal_s16(s, vget_low_s16(v), vget_low_s16(o.v)), vget_high_s16(v), vget_high_s16(o.v));
    }
    static int32_t reduce(Sums s) { return vaddvq_s32(s); }
    static Samples8 ones() { return {vdupq_n_s16(1)}; }
    int32_t sum() const { return vaddlvq_s16(v); }
};

#else

struct Samples8 {
    static constexpr int kWidth = 8;
    int16_t v[8];
    template <class F>
    static Samples8 make(F f)
    {
        Samples8 r;
        for (int i = 0; i < 8; ++i)
            r.v[i] = static_cast<int16_t>(f(i));
        return r;
    }
    template <class T>
    static Samples8 load(const T *p) { return make([&](int i) { return p[i]; }); }
    static Samples8 load_rows(const uint16_t *p, const uint16_t *q) { return make([&](int i) { return i < 4 ? p[i] : q[i - 4]; }); }
    static Samples8 zero() { return make([](int) { return 0; }); }
    void store(uint16_t *p) const
    {
        for (int i = 0; i < 8; ++i)
            p[i] = static_cast<uint16_t>(v[i]);
    }
    friend Samples8 operator+(Samples8 a, Samples8 b) { return make([&](int i) { return a.v[i] + b.v[i]; }); }
    friend Samples8 operator-(Samples8 a, Samples8 b) { return make([&](int i) { return a.v[i] - b.v[i]; }); }
    static Samples8 distance(Samples8 a, Samples8 b) { return (a - b).magnitude(); }
    Samples8 magnitude() const { return make([&](int i) { return v[i] < 0 ? -v[i] : v[i]; }); }
    Samples8 rounded_shift(int n) const { return make([&](int i) { return (v[i] + (n ? 1 << (n - 1) : 0)) >> n; }); }
    template <class T>
    static Samples8 pairs(const T *p) { return make([&](int i) { return p[2 * i] + p[2 * i + 1]; }); }
    using Sums = int32_t;
    static Sums no_sums() { return 0; }
    Sums add_products(Sums s, Samples8 o) const
    {
        for (int i = 0; i < 8; ++i)
            s += v[i] * o.v[i];
        return s;
    }
    static int32_t reduce(Sums s) { return s; }
    static Samples8 ones() { return make([](int) { return 1; }); }
    int32_t sum() const
    {
        int32_t total = 0;
        for (int i = 0; i < 8; ++i)
            total += v[i];
        return total;
    }
};

#endif

#if defined(__AVX2__)

struct Samples16 {
    static constexpr int kWidth = 16;
    __m256i v;
    static Samples16 load(const uint16_t *p) { return {_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p))}; }
    static Samples16 load(const uint8_t *p) { return {_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)))}; }
    static Samples16 zero() { return {_mm256_setzero_si256()}; }
    void store(uint16_t *p) const { _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), v); }
    friend Samples16 operator+(Samples16 a, Samples16 b) { return {_mm256_add_epi16(a.v, b.v)}; }
    friend Samples16 operator-(Samples16 a, Samples16 b) { return {_mm256_sub_epi16(a.v, b.v)}; }
    static Samples16 distance(Samples16 a, Samples16 b) { return (a - b).magnitude(); }
    Samples16 magnitude() const { return {_mm256_abs_epi16(v)}; }
    Samples16 rounded_shift(int n) const
    {
        const __m256i bias = _mm256_set1_epi16(static_cast<short>(n ? 1 << (n - 1) : 0));
        return {_mm256_srl_epi16(_mm256_add_epi16(v, bias), _mm_cvtsi32_si128(n))};
    }
    // Sums of horizontal neighbours from the 2 * kWidth samples at p.
    static Samples16 pairs(const uint8_t *p)
    {
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
        return {_mm256_add_epi16(_mm256_and_si256(b, _mm256_set1_epi16(0xff)), _mm256_srli_epi16(b, 8))};
    }
    static Samples16 pairs(const uint16_t *p)
    {
        return {_mm256_permute4x64_epi64(_mm256_hadd_epi16(load(p).v, load(p + kWidth).v), 0xd8)};
    }
    // Products with o added in pairs, as signed 32-bit lanes.
    using Sums = __m256i;
    static Sums no_sums() { return _mm256_setzero_si256(); }
    Sums add_products(Sums s, Samples16 o) const { return _mm256_add_epi32(s, _mm256_madd_epi16(v, o.v)); }
    static int32_t reduce(Sums s)
    {
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
        return _mm_cvtsi128_si32(_mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1)));
    }
    static Samples16 ones() { return {_mm256_set1_epi16(1)}; }
    int32_t sum() const { return reduce(add_products(no_sums(), ones())); }
};

#elif defined(__aarch64__) || defined(_M_ARM64)

// Two registers. ARM cores start up to four vector operations per cycle, but one chain
// of additions would make each wait for the one before.
struct Samples16 {
    static constexpr int kWidth = 16;
    Samples8 a, b;
    template <class T>
    static Samples16 load(const T *p) { return {Samples8::load(p), Samples8::load(p + 8)}; }
    static Samples16 zero() { return {Samples8::zero(), Samples8::zero()}; }
    void store(uint16_t *p) const
    {
        a.store(p);
        b.store(p + 8);
    }
    friend Samples16 operator+(Samples16 x, Samples16 y) { return {x.a + y.a, x.b + y.b}; }
    friend Samples16 operator-(Samples16 x, Samples16 y) { return {x.a - y.a, x.b - y.b}; }
    static Samples16 distance(Samples16 x, Samples16 y) { return {Samples8::distance(x.a, y.a), Samples8::distance(x.b, y.b)}; }
    Samples16 rounded_shift(int n) const { return {a.rounded_shift(n), b.rounded_shift(n)}; }
    template <class T>
    static Samples16 pairs(const T *p) { return {Samples8::pairs(p), Samples8::pairs(p + 16)}; }
    using Sums = int32x4x2_t;
    static Sums no_sums() { return {{vdupq_n_s32(0), vdupq_n_s32(0)}}; }
    Sums add_products(Sums s, Samples16 o) const { return {{a.add_products(s.val[0], o.a), b.add_products(s.val[1], o.b)}}; }
    static int32_t reduce(Sums s) { return vaddvq_s32(vaddq_s32(s.val[0], s.val[1])); }
    static Samples16 ones() { return {Samples8::ones(), Samples8::ones()}; }
    int32_t sum() const { return a.sum() + b.sum(); }
};

#else

using Samples16 = Samples8; // kWidth stays 8

#endif

#if defined(__AVX512BW__)

struct Samples32 {
    static constexpr int kWidth = 32;
    __m512i v;
    static Samples32 load(const uint16_t *p) { return {_mm512_loadu_si512(p)}; }
    static Samples32 load(const uint8_t *p) { return {_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)))}; }
    static Samples32 zero() { return {_mm512_setzero_si512()}; }
    void store(uint16_t *p) const { _mm512_storeu_si512(p, v); }
    friend Samples32 operator+(Samples32 a, Samples32 b) { return {_mm512_add_epi16(a.v, b.v)}; }
    friend Samples32 operator-(Samples32 a, Samples32 b) { return {_mm512_sub_epi16(a.v, b.v)}; }
    static Samples32 distance(Samples32 a, Samples32 b) { return {_mm512_abs_epi16((a - b).v)}; }
    Samples32 rounded_shift(int n) const
    {
        const __m512i bias = _mm512_set1_epi16(static_cast<short>(n ? 1 << (n - 1) : 0));
        return {_mm512_srl_epi16(_mm512_add_epi16(v, bias), _mm_cvtsi32_si128(n))};
    }
    static Samples32 pairs(const uint8_t *p)
    {
        const __m512i b = _mm512_loadu_si512(p);
        return {_mm512_add_epi16(_mm512_and_si512(b, _mm512_set1_epi16(0xff)), _mm512_srli_epi16(b, 8))};
    }
    static Samples32 pairs(const uint16_t *p)
    {
        const auto sums = [](const uint16_t *q) { return _mm512_cvtepi32_epi16(_mm512_madd_epi16(load(q).v, _mm512_set1_epi16(1))); };
        return {_mm512_inserti64x4(_mm512_castsi256_si512(sums(p)), sums(p + kWidth), 1)};
    }
    using Sums = __m512i;
    static Sums no_sums() { return _mm512_setzero_si512(); }
    Sums add_products(Sums s, Samples32 o) const { return _mm512_add_epi32(s, _mm512_madd_epi16(v, o.v)); }
    static int32_t reduce(Sums s) { return Samples16::reduce(_mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1))); }
    static Samples32 ones() { return {_mm512_set1_epi16(1)}; }
    int32_t sum() const { return reduce(add_products(no_sums(), ones())); }
};

using WideSamples = Samples32;

#else

using WideSamples = Samples16;

#endif

// The type for one row of an N x N block.
template <int N>
using RowSamples = std::conditional_t<(N >= WideSamples::kWidth), WideSamples, std::conditional_t<(N >= 16), Samples16, Samples8>>;

} // namespace
} // namespace gscope
