// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// Eight float lanes, or sixteen with AVX-512. The same operations in the same order on every target, so
// results do not depend on the instruction set.
#pragma once
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#else
#include <cmath>
#include <cstring>
#endif

namespace gscope {
namespace {

#if defined(__AVX2__)

struct Vec8 {
    static constexpr int kLanes = 8;
    __m256 v;
    static Vec8 load(const float *p) { return {_mm256_loadu_ps(p)}; }
    static Vec8 all(float f) { return {_mm256_set1_ps(f)}; }
    void store(float *p) const { _mm256_storeu_ps(p, v); }
    friend Vec8 operator+(Vec8 a, Vec8 b) { return {_mm256_add_ps(a.v, b.v)}; }
    friend Vec8 operator-(Vec8 a, Vec8 b) { return {_mm256_sub_ps(a.v, b.v)}; }
    friend Vec8 operator*(Vec8 a, Vec8 b) { return {_mm256_mul_ps(a.v, b.v)}; }
    static Vec8 load(const uint8_t *p) { return {_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p))))}; }
    static Vec8 load(const uint16_t *p) { return {_mm256_cvtepi32_ps(widen(p))}; }
    static Vec8 difference(const uint16_t *p, const uint16_t *q) { return {_mm256_cvtepi32_ps(_mm256_sub_epi32(widen(p), widen(q)))}; }
    Vec8 root() const { return {_mm256_sqrt_ps(v)}; }
    static Vec8 larger(Vec8 a, Vec8 b) { return {_mm256_max_ps(a.v, b.v)}; }
    static Vec8 smaller(Vec8 a, Vec8 b) { return {_mm256_min_ps(a.v, b.v)}; }
    // Positive numbers without their fraction.
    Vec8 whole() const { return {_mm256_cvtepi32_ps(_mm256_cvttps_epi32(v))}; }
    void store_whole(int32_t *p) const { _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), _mm256_cvttps_epi32(v)); }
    Vec8 positive() const { return {_mm256_max_ps(v, _mm256_setzero_ps())}; }
    Vec8 magnitude() const { return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), v)}; }
    // Splits a positive number into 2^exponent * mantissa, with mantissa in [1, 2).
    void split(Vec8 &exponent, Vec8 &mantissa) const
    {
        const __m256i bits = _mm256_castps_si256(v);
        exponent.v = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(127)));
        mantissa.v = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi32(0x007fffff)),
                                                         _mm256_set1_epi32(0x3f800000)));
    }

private:
    static __m256i widen(const uint16_t *p) { return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))); }
};

// Transposes the 4x4 block in lanes 0 to 3 of r[0..4) in place and clears lanes 4 to 7.
inline void transpose4(Vec8 *r)
{
    __m128 a = _mm256_castps256_ps128(r[0].v), b = _mm256_castps256_ps128(r[1].v);
    __m128 c = _mm256_castps256_ps128(r[2].v), d = _mm256_castps256_ps128(r[3].v);
    _MM_TRANSPOSE4_PS(a, b, c, d);
    const __m256 zero = _mm256_setzero_ps();
    r[0].v = _mm256_insertf128_ps(zero, a, 0);
    r[1].v = _mm256_insertf128_ps(zero, b, 0);
    r[2].v = _mm256_insertf128_ps(zero, c, 0);
    r[3].v = _mm256_insertf128_ps(zero, d, 0);
}

// Writes row i of the transposed 8x8 block to out + i * stride.
inline void store_transposed(const Vec8 *r, float *out, int stride)
{
    __m256 pair[8], quad[8];
    for (int i = 0; i < 8; i += 2) {
        pair[i] = _mm256_unpacklo_ps(r[i].v, r[i + 1].v);
        pair[i + 1] = _mm256_unpackhi_ps(r[i].v, r[i + 1].v);
    }
    for (int i = 0; i < 8; i += 4)
        for (int k = 0; k < 2; ++k) {
            quad[i + 2 * k] = _mm256_shuffle_ps(pair[i + k], pair[i + 2 + k], 0x44);
            quad[i + 2 * k + 1] = _mm256_shuffle_ps(pair[i + k], pair[i + 2 + k], 0xee);
        }
    for (int k = 0; k < 4; ++k) {
        _mm256_storeu_ps(out + k * stride, _mm256_permute2f128_ps(quad[k], quad[k + 4], 0x20));
        _mm256_storeu_ps(out + (k + 4) * stride, _mm256_permute2f128_ps(quad[k], quad[k + 4], 0x31));
    }
}

#elif defined(__SSE2__) || defined(_M_X64)

struct Vec8 {
    static constexpr int kLanes = 8;
    __m128 a, b;
    static Vec8 load(const float *p) { return {_mm_loadu_ps(p), _mm_loadu_ps(p + 4)}; }
    static Vec8 all(float f) { return {_mm_set1_ps(f), _mm_set1_ps(f)}; }
    void store(float *p) const
    {
        _mm_storeu_ps(p, a);
        _mm_storeu_ps(p + 4, b);
    }
    friend Vec8 operator+(Vec8 x, Vec8 y) { return {_mm_add_ps(x.a, y.a), _mm_add_ps(x.b, y.b)}; }
    friend Vec8 operator-(Vec8 x, Vec8 y) { return {_mm_sub_ps(x.a, y.a), _mm_sub_ps(x.b, y.b)}; }
    friend Vec8 operator*(Vec8 x, Vec8 y) { return {_mm_mul_ps(x.a, y.a), _mm_mul_ps(x.b, y.b)}; }
    static Vec8 load(const uint8_t *p)
    {
        return words(_mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)), _mm_setzero_si128()));
    }
    static Vec8 load(const uint16_t *p) { return words(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))); }
    // Samples have at most 12 bits, so 16-bit differences cannot overflow.
    static Vec8 difference(const uint16_t *p, const uint16_t *q)
    {
        return words(_mm_sub_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)), _mm_loadu_si128(reinterpret_cast<const __m128i *>(q))));
    }
    Vec8 root() const { return {_mm_sqrt_ps(a), _mm_sqrt_ps(b)}; }
    static Vec8 larger(Vec8 x, Vec8 y) { return {_mm_max_ps(x.a, y.a), _mm_max_ps(x.b, y.b)}; }
    static Vec8 smaller(Vec8 x, Vec8 y) { return {_mm_min_ps(x.a, y.a), _mm_min_ps(x.b, y.b)}; }
    Vec8 whole() const { return {_mm_cvtepi32_ps(_mm_cvttps_epi32(a)), _mm_cvtepi32_ps(_mm_cvttps_epi32(b))}; }
    void store_whole(int32_t *p) const
    {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm_cvttps_epi32(a));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p + 4), _mm_cvttps_epi32(b));
    }
    Vec8 positive() const { return {_mm_max_ps(a, _mm_setzero_ps()), _mm_max_ps(b, _mm_setzero_ps())}; }
    Vec8 magnitude() const
    {
        const __m128 sign = _mm_set1_ps(-0.0f);
        return {_mm_andnot_ps(sign, a), _mm_andnot_ps(sign, b)};
    }
    void split(Vec8 &exponent, Vec8 &mantissa) const
    {
        half(a, exponent.a, mantissa.a);
        half(b, exponent.b, mantissa.b);
    }

private:
    static Vec8 words(__m128i w) // signed 16 bit
    {
        return {_mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(w, w), 16)), _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(w, w), 16))};
    }
    static void half(__m128 v, __m128 &e, __m128 &m)
    {
        const __m128i bits = _mm_castps_si128(v);
        e = _mm_cvtepi32_ps(_mm_sub_epi32(_mm_srli_epi32(bits, 23), _mm_set1_epi32(127)));
        m = _mm_castsi128_ps(_mm_or_si128(_mm_and_si128(bits, _mm_set1_epi32(0x007fffff)), _mm_set1_epi32(0x3f800000)));
    }
};

inline void transpose4(Vec8 *r)
{
    __m128 a = r[0].a, b = r[1].a, c = r[2].a, d = r[3].a;
    _MM_TRANSPOSE4_PS(a, b, c, d);
    const __m128 zero = _mm_setzero_ps();
    r[0] = {a, zero};
    r[1] = {b, zero};
    r[2] = {c, zero};
    r[3] = {d, zero};
}

inline void store_transposed(const Vec8 *r, float *out, int stride)
{
    const auto corner = [&](__m128 p, __m128 q, __m128 u, __m128 w, float *to) {
        _MM_TRANSPOSE4_PS(p, q, u, w);
        _mm_storeu_ps(to, p);
        _mm_storeu_ps(to + stride, q);
        _mm_storeu_ps(to + 2 * stride, u);
        _mm_storeu_ps(to + 3 * stride, w);
    };
    corner(r[0].a, r[1].a, r[2].a, r[3].a, out);
    corner(r[4].a, r[5].a, r[6].a, r[7].a, out + 4);
    corner(r[0].b, r[1].b, r[2].b, r[3].b, out + 4 * stride);
    corner(r[4].b, r[5].b, r[6].b, r[7].b, out + 4 * stride + 4);
}

#elif defined(__aarch64__) || defined(_M_ARM64)

struct Vec8 {
    static constexpr int kLanes = 8;
    float32x4_t a, b;
    static Vec8 load(const float *p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
    static Vec8 all(float f) { return {vdupq_n_f32(f), vdupq_n_f32(f)}; }
    void store(float *p) const
    {
        vst1q_f32(p, a);
        vst1q_f32(p + 4, b);
    }
    friend Vec8 operator+(Vec8 x, Vec8 y) { return {vaddq_f32(x.a, y.a), vaddq_f32(x.b, y.b)}; }
    friend Vec8 operator-(Vec8 x, Vec8 y) { return {vsubq_f32(x.a, y.a), vsubq_f32(x.b, y.b)}; }
    friend Vec8 operator*(Vec8 x, Vec8 y) { return {vmulq_f32(x.a, y.a), vmulq_f32(x.b, y.b)}; }
    static Vec8 load(const uint8_t *p) { return words(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p)))); }
    static Vec8 load(const uint16_t *p) { return words(vreinterpretq_s16_u16(vld1q_u16(p))); }
    static Vec8 difference(const uint16_t *p, const uint16_t *q) { return words(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(p), vld1q_u16(q)))); }
    Vec8 root() const { return {vsqrtq_f32(a), vsqrtq_f32(b)}; }
    static Vec8 larger(Vec8 x, Vec8 y) { return {vmaxq_f32(x.a, y.a), vmaxq_f32(x.b, y.b)}; }
    static Vec8 smaller(Vec8 x, Vec8 y) { return {vminq_f32(x.a, y.a), vminq_f32(x.b, y.b)}; }
    Vec8 whole() const { return {vcvtq_f32_s32(vcvtq_s32_f32(a)), vcvtq_f32_s32(vcvtq_s32_f32(b))}; }
    void store_whole(int32_t *p) const
    {
        vst1q_s32(p, vcvtq_s32_f32(a));
        vst1q_s32(p + 4, vcvtq_s32_f32(b));
    }
    Vec8 positive() const { return {vmaxq_f32(a, vdupq_n_f32(0)), vmaxq_f32(b, vdupq_n_f32(0))}; }
    Vec8 magnitude() const { return {vabsq_f32(a), vabsq_f32(b)}; }
    void split(Vec8 &exponent, Vec8 &mantissa) const
    {
        half(a, exponent.a, mantissa.a);
        half(b, exponent.b, mantissa.b);
    }

private:
    static Vec8 words(int16x8_t w) { return {vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(w)))}; }
    static void half(float32x4_t v, float32x4_t &e, float32x4_t &m)
    {
        const uint32x4_t bits = vreinterpretq_u32_f32(v);
        e = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(bits, 23)), vdupq_n_s32(127)));
        m = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(bits, vdupq_n_u32(0x007fffff)), vdupq_n_u32(0x3f800000)));
    }
};

inline void transpose4(Vec8 *r)
{
    const float32x4x2_t p = vtrnq_f32(r[0].a, r[1].a), q = vtrnq_f32(r[2].a, r[3].a);
    const float32x4_t zero = vdupq_n_f32(0);
    r[0] = {vcombine_f32(vget_low_f32(p.val[0]), vget_low_f32(q.val[0])), zero};
    r[1] = {vcombine_f32(vget_low_f32(p.val[1]), vget_low_f32(q.val[1])), zero};
    r[2] = {vcombine_f32(vget_high_f32(p.val[0]), vget_high_f32(q.val[0])), zero};
    r[3] = {vcombine_f32(vget_high_f32(p.val[1]), vget_high_f32(q.val[1])), zero};
}

inline void store_transposed(const Vec8 *r, float *out, int stride)
{
    const auto corner = [&](float32x4_t p, float32x4_t q, float32x4_t u, float32x4_t w, float *to) {
        const float32x4x2_t pq = vtrnq_f32(p, q), uw = vtrnq_f32(u, w);
        vst1q_f32(to, vcombine_f32(vget_low_f32(pq.val[0]), vget_low_f32(uw.val[0])));
        vst1q_f32(to + stride, vcombine_f32(vget_low_f32(pq.val[1]), vget_low_f32(uw.val[1])));
        vst1q_f32(to + 2 * stride, vcombine_f32(vget_high_f32(pq.val[0]), vget_high_f32(uw.val[0])));
        vst1q_f32(to + 3 * stride, vcombine_f32(vget_high_f32(pq.val[1]), vget_high_f32(uw.val[1])));
    };
    corner(r[0].a, r[1].a, r[2].a, r[3].a, out);
    corner(r[4].a, r[5].a, r[6].a, r[7].a, out + 4);
    corner(r[0].b, r[1].b, r[2].b, r[3].b, out + 4 * stride);
    corner(r[4].b, r[5].b, r[6].b, r[7].b, out + 4 * stride + 4);
}

#else

struct Vec8 {
    static constexpr int kLanes = 8;
    float v[8];
    template <class F>
    static Vec8 make(F f)
    {
        Vec8 r;
        for (int i = 0; i < 8; ++i)
            r.v[i] = f(i);
        return r;
    }
    template <class T>
    static Vec8 load(const T *p) { return make([&](int i) { return static_cast<float>(p[i]); }); }
    static Vec8 difference(const uint16_t *p, const uint16_t *q) { return make([&](int i) { return static_cast<float>(p[i] - q[i]); }); }
    Vec8 root() const { return make([&](int i) { return std::sqrt(v[i]); }); }
    static Vec8 all(float f) { return make([&](int) { return f; }); }
    void store(float *p) const { std::memcpy(p, v, sizeof v); }
    friend Vec8 operator+(Vec8 x, Vec8 y) { return make([&](int i) { return x.v[i] + y.v[i]; }); }
    friend Vec8 operator-(Vec8 x, Vec8 y) { return make([&](int i) { return x.v[i] - y.v[i]; }); }
    friend Vec8 operator*(Vec8 x, Vec8 y) { return make([&](int i) { return x.v[i] * y.v[i]; }); }
    static Vec8 larger(Vec8 x, Vec8 y) { return make([&](int i) { return x.v[i] > y.v[i] ? x.v[i] : y.v[i]; }); }
    static Vec8 smaller(Vec8 x, Vec8 y) { return make([&](int i) { return x.v[i] < y.v[i] ? x.v[i] : y.v[i]; }); }
    Vec8 whole() const { return make([&](int i) { return static_cast<float>(static_cast<int32_t>(v[i])); }); }
    void store_whole(int32_t *p) const
    {
        for (int i = 0; i < 8; ++i)
            p[i] = static_cast<int32_t>(v[i]);
    }
    Vec8 positive() const { return make([&](int i) { return v[i] > 0.0f ? v[i] : 0.0f; }); }
    Vec8 magnitude() const { return make([&](int i) { return std::fabs(v[i]); }); }
    void split(Vec8 &exponent, Vec8 &mantissa) const
    {
        for (int i = 0; i < 8; ++i) {
            int e;
            mantissa.v[i] = 2.0f * std::frexp(v[i], &e);
            exponent.v[i] = static_cast<float>(e - 1);
        }
    }
};

inline void transpose4(Vec8 *r)
{
    const Vec8 in[4] = {r[0], r[1], r[2], r[3]};
    for (int i = 0; i < 4; ++i)
        r[i] = Vec8::make([&](int k) { return k < 4 ? in[k].v[i] : 0.0f; });
}

inline void store_transposed(const Vec8 *r, float *out, int stride)
{
    float lanes[8];
    for (int i = 0; i < 8; ++i) {
        r[i].store(lanes);
        for (int k = 0; k < 8; ++k)
            out[k * stride + i] = lanes[k];
    }
}

#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__)

struct Vec16 {
    static constexpr int kLanes = 16;
    __m512 v;
    static Vec16 load(const float *p) { return {_mm512_loadu_ps(p)}; }
    static Vec16 all(float f) { return {_mm512_set1_ps(f)}; }
    void store(float *p) const { _mm512_storeu_ps(p, v); }
    friend Vec16 operator+(Vec16 a, Vec16 b) { return {_mm512_add_ps(a.v, b.v)}; }
    friend Vec16 operator-(Vec16 a, Vec16 b) { return {_mm512_sub_ps(a.v, b.v)}; }
    friend Vec16 operator*(Vec16 a, Vec16 b) { return {_mm512_mul_ps(a.v, b.v)}; }
    static Vec16 load(const uint8_t *p) { return {_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))))}; }
    static Vec16 load(const uint16_t *p) { return {_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(words(p)))}; }
    static Vec16 difference(const uint16_t *p, const uint16_t *q)
    {
        return {_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_sub_epi16(words(p), words(q))))};
    }
    Vec16 positive() const { return {_mm512_max_ps(v, _mm512_setzero_ps())}; }
    Vec16 magnitude() const { return {_mm512_andnot_ps(_mm512_set1_ps(-0.0f), v)}; }
    void split(Vec16 &exponent, Vec16 &mantissa) const
    {
        exponent.v = _mm512_getexp_ps(v);
        mantissa.v = _mm512_getmant_ps(v, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);
    }

private:
    static __m256i words(const uint16_t *p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)); }
};

inline Vec16 operator*(Vec16 x, float f)
{
    return x * Vec16::all(f);
}

// Writes row i of the transposed 16x16 block to out + i * stride.
inline void store_transposed(const Vec16 *r, float *out, int stride)
{
    __m512 quad[16];
    for (int i = 0; i < 16; i += 4) {
        const __m512 ab = _mm512_unpacklo_ps(r[i].v, r[i + 1].v), AB = _mm512_unpackhi_ps(r[i].v, r[i + 1].v);
        const __m512 cd = _mm512_unpacklo_ps(r[i + 2].v, r[i + 3].v), CD = _mm512_unpackhi_ps(r[i + 2].v, r[i + 3].v);
        quad[i] = _mm512_shuffle_ps(ab, cd, 0x44);
        quad[i + 1] = _mm512_shuffle_ps(ab, cd, 0xee);
        quad[i + 2] = _mm512_shuffle_ps(AB, CD, 0x44);
        quad[i + 3] = _mm512_shuffle_ps(AB, CD, 0xee);
    }
    // Each quad now holds columns k, k + 4, k + 8 and k + 12 of four rows.
    for (int k = 0; k < 4; ++k) {
        const __m512 even = _mm512_shuffle_f32x4(quad[k], quad[k + 4], 0x88), odd = _mm512_shuffle_f32x4(quad[k], quad[k + 4], 0xdd);
        const __m512 even2 = _mm512_shuffle_f32x4(quad[k + 8], quad[k + 12], 0x88), odd2 = _mm512_shuffle_f32x4(quad[k + 8], quad[k + 12], 0xdd);
        _mm512_storeu_ps(out + k * stride, _mm512_shuffle_f32x4(even, even2, 0x88));
        _mm512_storeu_ps(out + (k + 4) * stride, _mm512_shuffle_f32x4(odd, odd2, 0x88));
        _mm512_storeu_ps(out + (k + 8) * stride, _mm512_shuffle_f32x4(even, even2, 0xdd));
        _mm512_storeu_ps(out + (k + 12) * stride, _mm512_shuffle_f32x4(odd, odd2, 0xdd));
    }
}

using WideVec = Vec16;

#else

using WideVec = Vec8;

#endif

inline Vec8 operator*(Vec8 x, float f)
{
    return x * Vec8::all(f);
}

} // namespace
} // namespace gscope
