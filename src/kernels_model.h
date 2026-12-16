// GarudaScope - video encoding complexity analysis
// Copyright (C) 2026 RudraStream
// Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
// The encoder model, see encoder_model.h. Included by kernels_body.h inside its namespaces.

// Rate and error of quantised coefficients. The error is in squares of the step.
struct Coded {
    float bits, error;
    Coded operator+(const Coded &o) const { return {bits + o.bits, error + o.error}; }
    float cost() const
    {
        // The usual Lagrange multiplier 0.85 * 2^((QP - 12) / 3) divided by the square of the step.
        constexpr float kLambda = 0.13386f;
        return error + kLambda * bits;
    }
};

constexpr float kRoundIntra = 1.0f / 3.0f, kRoundInter = 1.0f / 6.0f; // share of a step that is rounded up
// Typical costs with arithmetic coding
constexpr float kBitsPerLevel = 4.0f;     // position, sign and the first unit of a level
constexpr float kBitsPerDoubling = 1.5f;  // for each doubling of the level
constexpr float kBitsPerBlock = 2.0f;     // for a transform block with any level
constexpr float kBitsIntra = 12.0f, kBitsInter = 3.0f, kBitsSkip = 1.0f;

// One N x N transform block of v, which holds residual samples in 10-bit scale.
template <int N>
Coded code_block(const float *in, ptrdiff_t stride, bool with_dc, float rounding, float step)
{
    constexpr int kLanes = Vec8::kLanes;
    const float *factors = dct_factors(N);
    const float gain = 0.25f * 2.0f / static_cast<float>(N) / step, edge = gain * 0.70710678f;
    float turned[N * N];
    for (int x = 0; x < N; x += kLanes) {
        Vec8 v[N];
        for (int y = 0; y < N; ++y)
            v[y] = Vec8::load(in + y * stride + x);
        Dct<N>::run(v, factors);
        for (int k = 0; k < N; k += kLanes)
            store_transposed(v + k, turned + x * N + k, N);
    }
    const Vec8 one = Vec8::all(1.0f), up = Vec8::all(rounding);
    Vec8 levels = Vec8::all(0.0f), logs = levels, error = levels;
    for (int x = 0; x < N; x += kLanes) {
        Vec8 v[N];
        for (int y = 0; y < N; ++y)
            v[y] = Vec8::load(turned + y * N + x);
        Dct<N>::run(v, factors);
        float top[kLanes], rest[kLanes];
        for (int i = 0; i < kLanes; ++i) {
            top[i] = edge;
            rest[i] = gain;
        }
        if (x == 0) {
            top[0] = with_dc ? gain * 0.5f : 0.0f;
            rest[0] = edge;
        }
        const Vec8 top_gain = Vec8::load(top), gains = Vec8::load(rest);
        for (int k = 0; k < N; k += 4) {
            Vec8 product = one;
            for (int i = k; i < k + 4; ++i) {
                const Vec8 a = v[i].magnitude() * (i ? gains : top_gain);
                const Vec8 level = (a + up).whole(), rest_of = a - level;
                levels = levels + Vec8::smaller(level, one);
                product = product * Vec8::larger(level, one);
                error = error + rest_of * rest_of;
            }
            logs = logs + fast_log2(product);
        }
    }
    float l[kLanes], g[kLanes], e[kLanes];
    levels.store(l);
    logs.store(g);
    error.store(e);
    float count = 0.0f, log = 0.0f, sum = 0.0f;
    for (int i = 0; i < kLanes; ++i) {
        count += l[i];
        log += g[i];
        sum += e[i];
    }
    return {count > 0.0f ? kBitsPerBlock + kBitsPerLevel * count + kBitsPerDoubling * log : 0.0f, sum};
}

template <int N>
Coded code_area(const float *v, int width, int height, bool with_dc, float rounding, float step)
{
    Coded sum{0.0f, 0.0f};
    for (int y = 0; y < height; y += N)
        for (int x = 0; x < width; x += N)
            sum = sum + code_block<N>(v + y * width + x, width, with_dc, rounding, step);
    return sum;
}

// Luma of a block with the better of two transform sizes.
Coded code_luma(const float *v, bool with_dc, float rounding, float step)
{
    const Coded small = code_area<8>(v, kModelBlock, kModelBlock, with_dc, rounding, step);
    const Coded large = code_area<16>(v, kModelBlock, kModelBlock, with_dc, rounding, step);
    return large.cost() < small.cost() ? large : small;
}

// a - b, or a alone.
void residual(const uint16_t *a, ptrdiff_t as, const uint16_t *b, ptrdiff_t bs, int width, int height, float *out)
{
    for (int y = 0; y < height; ++y, a += as, out += width)
        for (int x = 0; x < width; x += Vec8::kLanes)
            (b ? Vec8::difference(a + x, b + y * bs + x) : Vec8::load(a + x)).store(out + x);
}

// Prediction of a luma block for a vector in half samples. Copies only what it has to filter.
struct Prediction {
    const uint16_t *samples;
    ptrdiff_t stride;
};
Prediction predict(const ModelPlane &ref, int x, int y, ModelVector v, HalfSamples<kModelBlock> &half)
{
    const int whole_x = v.x >> 1, whole_y = v.y >> 1; // rounds down
    const uint16_t *const p = ref.at(x + whole_x, y + whole_y);
    if (!(v.x & 1) && !(v.y & 1))
        return {p, ref.stride};
    half.fill(p, ref.stride);
    return {half.at(v.x & 1, v.y & 1), half.kStride};
}

int vector_bits(int d) // signed exponential Golomb code
{
    unsigned v = static_cast<unsigned>(d < 0 ? -2 * d + 1 : 2 * d);
    int bits = 1;
    for (v += d == 0; v > 1; v >>= 1)
        bits += 2;
    return bits;
}

void refine_vector(const ModelJob &job, int column, int row)
{
    constexpr int B = kModelBlock;
    constexpr uint32_t kEnough = B * B; // a quarter of an 8-bit level per sample
    const ModelPlane &cur = *job.current[0], &ref = *job.previous[0];
    const int at = row * job.columns + column, x = column * B, y = row * B;
    const uint16_t *const src = cur.at(x, y);
    ModelVector whole{0, 0};
    uint32_t best = mismatch_n<B>(src, cur.stride, ref.at(x, y), ref.stride, kNoLimit);
    const auto offer = [&](int vx, int vy) {
        if (magnitude(vx) > kModelReach || magnitude(vy) > kModelReach)
            return;
        const uint32_t cost = mismatch_n<kModelBlock>(src, cur.stride, ref.at(x + vx, y + vy), ref.stride, best);
        if (cost < best) {
            best = cost;
            whole = {static_cast<int16_t>(vx), static_cast<int16_t>(vy)};
        }
    };
    if (best > kEnough) {
        const int from_x = job.vectors[at].x / 2, from_y = job.vectors[at].y / 2;
        offer(from_x, from_y);
        for (const Vector &d : kRing)
            offer(from_x + d.x, from_y + d.y);
    }
    ModelVector v{static_cast<int16_t>(2 * whole.x), static_cast<int16_t>(2 * whole.y)};
    if (best > kEnough) {
        HalfSamples<B> half;
        half.fill(ref.at(x + whole.x, y + whole.y), ref.stride);
        constexpr uint32_t kPenalty = B * B / 4; // less than that is not worth a longer vector
        for (const Vector &d : kRing) {
            if (best <= kPenalty)
                break;
            const uint32_t cost = mismatch_n<B>(src, cur.stride, half.at(d.x, d.y), half.kStride, best - kPenalty) + kPenalty;
            if (cost < best) {
                best = cost;
                v = {static_cast<int16_t>(2 * whole.x + d.x), static_cast<int16_t>(2 * whole.y + d.y)};
            }
        }
    }
    job.refined[at] = v;
}

// Chroma of a block, as it is or after prediction.
Coded code_chroma(const ModelJob &job, int column, int row, const ModelVector *v)
{
    Coded sum{0.0f, 0.0f};
    for (int i = 1; i < 3; ++i) {
        if (!job.current[i])
            continue;
        const ModelPlane &cur = *job.current[i];
        const int w = cur.block_w, h = cur.block_h;
        const uint16_t *ref = nullptr;
        if (v) { // whole chroma samples
            const auto scaled = [](int d, int size) {
                const int half = 2 * kModelBlock / size;
                return d < 0 ? -((-d + half / 2) / half) : (d + half / 2) / half;
            };
            ref = job.previous[i]->at(column * w + scaled(v->x, w), row * h + scaled(v->y, h));
        }
        float r[kModelBlock * kModelBlock];
        residual(cur.at(column * w, row * h), cur.stride, ref, cur.stride, w, h, r);
        sum = sum + code_area<8>(r, w, h, v != nullptr, v ? kRoundInter : kRoundIntra, job.step);
    }
    return sum;
}

void model_block(const ModelJob &job, int column, int row)
{
    constexpr int B = kModelBlock;
    const ModelPlane &cur = *job.current[0];
    const int at = row * job.columns + column, x = column * B, y = row * B;
    const uint16_t *const src = cur.at(x, y);
    float r[B * B];
    residual(src, cur.stride, nullptr, 0, B, B, r);
    Coded intra = code_luma(r, false, kRoundIntra, job.step);
    const float intra_error = intra.error;
    intra.bits += kBitsIntra;
    if (!job.previous[0]) {
        job.bits[at] = intra.bits + code_chroma(job, column, row, nullptr).bits;
        job.error[at] = intra.error;
        return;
    }

    const ModelPlane &ref = *job.previous[0];
    HalfSamples<B> half;
    const ModelVector v = job.refined[at];
    const ModelVector left = column ? job.refined[at - 1] : ModelVector{0, 0}, top = row ? job.refined[at - job.columns] : ModelVector{0, 0};
    const ModelVector expected = column ? left : top;
    Prediction p = predict(ref, x, y, v, half);
    residual(src, cur.stride, p.samples, p.stride, B, B, r);
    Coded inter = code_luma(r, true, kRoundInter, job.step);
    inter.bits += kBitsInter + static_cast<float>(vector_bits(v.x - expected.x) + vector_bits(v.y - expected.y));

    // Nothing is coded; the vector is that of a neighbour or zero.
    Coded skip{kBitsSkip, 0.0f};
    const float scale = 1.0f / (16.0f * job.step * job.step);
    const ModelVector tries[3] = {{0, 0}, left, top};
    for (int i = 0; i < 3; ++i) {
        const ModelVector s = tries[i];
        if (i && ((s.x == 0 && s.y == 0) || (i == 2 && s.x == left.x && s.y == left.y)))
            continue;
        p = predict(ref, x, y, s, half);
        int64_t sum = 0, square = 0;
        for (int j = 0; j < B; ++j)
            diff_row<uint16_t>(src + j * cur.stride, p.samples + j * p.stride, B, &sum, &square);
        const float error = static_cast<float>(square) * scale;
        if (i == 0 || error < skip.error)
            skip.error = error;
    }

    if (skip.cost() <= inter.cost() && skip.cost() <= intra.cost()) {
        job.bits[at] = skip.bits;
        // Still areas keep the error with which their detail was coded before.
        job.error[at] = skip.error > intra_error ? skip.error : intra_error;
    } else {
        const bool predicted = inter.cost() <= intra.cost();
        job.bits[at] = (predicted ? inter : intra).bits + code_chroma(job, column, row, predicted ? &v : nullptr).bits;
        job.error[at] = (predicted ? inter : intra).error;
    }
}

void model(const ModelJob &job, int pass, int from, int to)
{
    for (int r = from; r < to; ++r)
        for (int c = 0; c < job.columns; ++c)
            if (pass)
                model_block(job, c, r);
            else
                refine_vector(job, c, r);
}
