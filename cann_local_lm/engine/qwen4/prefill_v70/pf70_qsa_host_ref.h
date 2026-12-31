#pragma once
// Host-only scalar reference for Rev 16 §§4.1–4.4. Pointers name the start
// of the specified physical view, not a compacted copy of valid rows.
#include "pf70_private_abi.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace pf70::qsa_ref {
using Half = _Float16;
static_assert(sizeof(Half) == 2 && sizeof(float) == 4);
constexpr u32 blocksMax = maxCtx / 4;
constexpr u32 commandMagic = 0x33514650;
struct Command {
    u32 magic, start, valid, layer, capacity, generation, nonce, sparse, reserved[8];
    static constexpr u32 kSubCtrlRangeFlag = 1u << 11u;
    // Explicit 64-row-aligned [mBegin, mEnd) NPU panel range encoding in reserved[0] for subMode 2 or 4:
    //   bits[2:0]   = subMode (2=panels-only, 4=3-in-1 persistent doorbell)
    //   bit[11]     = 1 (explicit range mode; 0 preserves legacy mLo=(word>>16)*128, mHi=valid)
    //   bits[22:16] = mBegin / 64 (0..64)
    //   bits[29:23] = mEnd   / 64 (0..64)
    static constexpr u32 encodeNpuRange(u32 subMode, u32 mBegin, u32 mEnd)
    {
        return (subMode & 7u) | kSubCtrlRangeFlag | ((mBegin / 64u) << 16u) | ((mEnd / 64u) << 23u);
    }
    bool aw4Attn() const { return (sparse & 32u) != 0u; }
    void check() const
    {
        const bool w3 = (sparse & 8u) != 0u;
        const bool kv4 = (sparse & 16u) != 0u;
        const u32 maxStart = kv4 ? 262136u : 18424u;
        require(magic == commandMagic && start % 64 == 0 && valid && valid <= 4096 && start <= maxStart - valid &&
                layer < 40 && layer % 4 == 3 &&
                (capacity == 256 || (capacity >= (w3 ? 128u : 192u) && capacity <= 224)) && generation && nonce &&
                (sparse <= 63u));
        for (u32 x : reserved)
            require(!x);
    }
};
static_assert(sizeof(Command) == 64);
constexpr u32 trunk(u32 capacity) { return capacity * 1622016; }
constexpr u64 qsaAoTrunkOffset(bool aw4Attn) { return 64ULL * attnChunkBytes(aw4Attn); }
static_assert(trunk(256) + 64 * sym4 == toc.layer[3].o_bb && toc.layer[3].extra[2] == 441653248 - 2048);

inline float finite(float x)
{
    require(std::isfinite(x));
    return x;
}
inline float f16(float x) { return finite(float(Half(finite(x)))); }
inline float operand(float x)
{
    require(std::abs(x) <= 16.f);
    return f16(x);
}
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-std::clamp(finite(x), -40.f, 40.f))); }

struct Rope {
    const float *cos, *sin;
};
// Match the two independent 128-channel reductions, with eight vertical
// lanes per row. All normalization weights are already shifted in the bank.
template <u32 Width, typename T>
inline void normRotate(float* dst, const T* src, const float* w, Rope rope, u32 pos)
{
    static_assert(Width == 128 || Width == 256);
    require(pos < maxCtx);
    float ss = 0;
    for (u32 base = 0; base < Width; base += 128) {
        float lane[8] = {};
        for (u32 j = 0; j < 128; ++j) {
            float x = finite(float(src[base + j]));
            lane[j % 8] += x * x;
        }
        for (u32 d = 4; d; d /= 2)
            for (u32 j = 0; j < d; ++j)
                lane[j] += lane[j + d];
        ss += lane[0];
    }
    float rms = std::sqrt(finite(ss) / Width + 1.e-6f);
    for (u32 i = 0; i < Width; ++i)
        dst[i] = finite(float(src[i]) * w[i] / rms);
    for (u32 i = 0; i < 32; ++i) {
        float c = rope.cos[pos * 32 + i], s = rope.sin[pos * 32 + i], x = dst[i], y = dst[i + 32];
        dst[i] = finite(x * c - y * s);
        dst[i + 32] = finite(y * c + x * s);
    }
}

// The dot starts at zero for every K128 issue. Half inputs, FP32 dot,
// one RNE half drain, *not* half rounding after each multiply or add.
template <bool Mixed = true, typename A, typename B>
inline float dot128(const A* a, const B* b)
{
    float sum = 0;
    for (u32 i = 0; i < 128; ++i) {
        float x = float(a[i]), y = float(b[i]);
        if constexpr (Mixed) {
            x = operand(x);
            y = operand(y);
        }
        sum += x * y;
    }
    return Mixed ? f16(sum) : finite(sum);
}
inline float indexScore(const Half* q, const Half* k)
{
    float sum = 0;
    for (u32 h = 0; h < 4; ++h)
        sum = f16(sum + std::max(0.f, dot128(q + h * 128, k)));
    return sum;
}

struct Choice {
    u32 query = 0, completed = 0;
    bool dense = true;
    std::array<uint8_t, blocksMax> selected{};
    bool allows(u32 key) const { return key <= query && (dense || key >= 4 * completed || selected[key / 4]); }
};
// Scores omit padding. Neither the maximum nor any threshold pass may
// inspect the next row's larger completed prefix, even in a mixed panel.
inline Choice select(u32 query, bool enabled, const float* scores)
{
    require(query < maxCtx);
    Choice out;
    out.query = query;
    out.completed = (query + 1) / 4;
    const u32 n = out.completed;
    if (!enabled || n <= 524)
        return out;
    require(scores != nullptr);
    out.dense = false;
    float lo = 0, hi = 0;
    for (u32 b = 0; b < n; ++b)
        hi = std::max(hi, finite(scores[b]));
    const float pin = finite(hi + 16.f);
    auto score = [&](u32 b) { return b >= n - 16 ? pin : scores[b]; };
    for (u32 step = 0; step < 12; ++step) {
        float mid = 0.5f * (lo + hi);
        u32 total = 0;
        for (u32 b = 0; b < n; ++b)
            total += score(b) >= mid;
        if (total >= 508)
            lo = mid;
        else
            hi = mid;
    }
    u32 strict = 0;
    for (u32 b = 0; b < n; ++b)
        strict += score(b) > hi;
    require(strict <= 508);
    const u32 need = 508 - strict;
    u32 prefix = 0;
    for (u32 b = 0; b < n; ++b) {
        float v = score(b);
        if (v > hi)
            out.selected[b] = 1;
        else if (v >= lo)
            out.selected[b] = ++prefix <= need;
    }
    require(need <= prefix);
    return out;
}

// Relative to this layer's two KV bases and KRAW/KBLK slices. Index
// pointers can be null for a dense-only session.
struct Cache {
    Half *k, *v;
    float* raw;
    Half* blocks;
};
inline const Half* plane(const Half* ap, u32 p, u32 m) { return ap + apOffset(false, p, m, 0).n / 2; }
inline void publishKV(Cache cache, const Half* ap, const float* knorm, Rope rope, u32 start, u32 valid)
{
    require(start % 64 == 0 && valid && valid <= 4096 && start <= maxCtx - valid);
    for (u32 m = 0; m < valid; ++m)
        for (u32 h = 0; h < 2; ++h) {
            float x[256];
            normRotate<256>(x, plane(ap, 32 + h, m), knorm, rope, start + m);
            const Half* v = plane(ap, 34 + h, m);
            u32 dst = (start + m) * 512 + 256 * h;
            for (u32 c = 0; c < 256; ++c) {
                cache.k[dst + c] = Half(f16(x[c]));
                finite(float(v[c]));
                cache.v[dst + c] = v[c];
            }
        }
}
// Projection is row-major [rows,768]. Publish only complete groups, before
// replacing ring slots. The first row of every nonempty panel is 4-aligned.
inline void publishIndex(Cache cache, const float* projection, const float* knorm, Rope rope, u32 pos, u32 rows,
                         bool enabled)
{
    require(pos % 64 == 0 && rows && rows <= 64 && pos <= maxCtx - rows);
    if (!enabled)
        return;
    auto key = [&](u32 m) { return projection + 768 * m + 512; };
    for (u32 m = 0; m + 4 <= rows; m += 4) {
        float pooled[128], x[128];
        for (u32 j = 0; j < 128; ++j)
            pooled[j] = ((key(m)[j] + key(m + 1)[j]) + (key(m + 2)[j] + key(m + 3)[j])) * 0.25f;
        normRotate<128>(x, pooled, knorm, rope, pos + m);
        for (u32 j = 0; j < 128; ++j)
            cache.blocks[(pos + m) / 4 * 128 + j] = Half(operand(x[j]));
    }
    for (u32 m = rows > 16 ? rows - 16 : 0; m < rows; ++m)
        for (u32 j = 0; j < 128; ++j)
            cache.raw[((pos + m) % 16) * 128 + j] = finite(key(m)[j]);
}
inline Choice selectRow(Cache cache, const float* projection, const float* qnorm, Rope rope, u32 query, bool enabled)
{
    require(query < maxCtx);
    if (!enabled || query < 2099)
        return select(query, enabled, nullptr);
    Half q[512];
    float scores[blocksMax];
    for (u32 h = 0; h < 4; ++h) {
        float x[128];
        normRotate<128>(x, projection + h * 128, qnorm, rope, query);
        for (u32 j = 0; j < 128; ++j)
            q[h * 128 + j] = Half(operand(x[j]));
    }
    for (u32 b = 0; b < (query + 1) / 4; ++b)
        scores[b] = indexScore(q, cache.blocks + b * 128);
    return select(query, true, scores);
}

// Packed target A and B. The chunk numbers refer to the start of this
// operator's weight view, not to the start of a physical bank.
constexpr u32 nz(u32 m, u32 k)
{
    require(m < 4096 && k < 4096);
    return ((k / 512) * 32 + m / 128) * 65536 + ((k % 512) / 32 * 128 + m % 128) * 32 + k % 32;
}
inline float quantize(const float* gated, int8_t* act, u32 m)
{
    require(m < 4096);
    auto get = [&](u32 k) { return finite(gated[((k / 256) * 4096 + m) * 256 + k % 256]); };
    float peak = 1.e-6f;
    for (u32 k = 0; k < 4096; ++k)
        peak = std::max(peak, std::abs(get(k)));
    float s = peak / 127.f;
    for (u32 k = 0; k < 4096; ++k)
        act[nz(m, k)] = int8_t(std::clamp(std::nearbyint(get(k) / s), -127.f, 127.f));
    return s;
}
template <bool Indexer>
inline float linear(const uint8_t* w, const int8_t* a, u32 m, float s, u32 n)
{
    constexpr u32 width = Indexer ? 2048 : 4096, group = Indexer ? 256 : 128;
    require(n < (Indexer ? 768u : 2048u) && finite(s) > 0);
    float sum = 0;
    for (u32 k = 0; k < width; k += group) {
        const u32 span = n / 256 * (width / 512) + k / 512, col = n % 256;
        const uint8_t* chunk = w + (Indexer ? span * w8 : span / 2 * sym4);
        u32 g = Indexer ? k % 512 / 256 : span % 2 * 4 + k % 512 / 128;
        const uint8_t* codes = chunk + g * (Indexer ? 65536 : 16384);
        int32_t dot = 0;
        for (u32 j = 0; j < group; ++j) {
            int weight;
            if constexpr (Indexer)
                weight = int8_t(codes[(j / 32 * 256 + col) * 32 + j % 32]);
            else {
                int pair = codes[(j / 64 * 256 + col) * 32 + j % 64 / 2];
                weight = (((pair >> (4 * (j % 2))) & 15) ^ 8) - 8;
            }
            dot += int(a[nz(m, k + j)]) * weight;
        }
        Half scale;
        memcpy(&scale, chunk + 131072 + 512 * g + 2 * col, 2);
        sum += f16(float(dot) / 512.f) * finite(float(scale));
    }
    return finite(s * sum);
}
inline float linearAw4(const uint8_t* w, const int8_t* a, u32 m, float s, u32 n)
{
    require(n < 2048u && finite(s) > 0);
    float sum = 0.f;
    for (u32 k = 0; k < 4096u; k += 128u) {
        const u32 span = n / 256u * 8u + k / 512u, col = n % 256u;
        const uint8_t* chunk = w + (span / 2u) * kW4Aw4ChunkBytes;
        const u32 g = (span % 2u) * 4u + (k % 512u) / 128u;
        const uint8_t* codes = chunk + g * 16384u;
        int32_t dot = 0, gsum = 0;
        for (u32 j = 0; j < 128u; ++j) {
            int pair = codes[(j / 64u * 256u + col) * 32u + (j % 64u) / 2u];
            int weight = (((pair >> (4u * (j % 2u))) & 15) ^ 8) - 8;
            int qx = int(a[nz(m, k + j)]);
            dot += qx * weight;
            gsum += qx;
        }
        Half scale, mn;
        memcpy(&scale, chunk + 131072u + 512u * g + 2u * col, 2);
        memcpy(&mn, chunk + 135168u + 512u * g + 2u * col, 2);
        sum += f16(float(dot) / 512.f) * finite(float(scale)) + float(gsum) * finite(float(mn));
    }
    return finite(s * sum);
}
inline void projectIndex(float* dst, const uint8_t* record, const int8_t* a, u32 m, float scale)
{
    for (u32 n = 0; n < 768; ++n)
        dst[n] = linear<true>(record, a, m, scale, n);
}
inline void aoInject(float* h, float* ao, const uint8_t* weights, const int8_t* a, u32 m, float scale, const float* inj)
{
    require(m < 4096);
    for (u32 n = 0; n < 2048; ++n) {
        float y = linear<false>(weights, a, m, scale, n);
        ao[m * 2048 + n] = y;
        for (u32 stream = 0; stream < 4; ++stream) {
            float& x = h[m * 8192 + stream * 2048 + n];
            x = finite(x + inj[m * 4 + stream] * y);
        }
    }
}

// Tile-local FP32 state. Applying an empty tile is a true identity (including
// on a fresh row); no sentinel participates in a subtraction or exponential.
struct Online {
    float maximum = 0, denominator = 0, numerator[256] = {};
    template <bool Mixed>
    void tile(const float* scores, const bool* allowed, const float* vZN, float rv)
    {
        bool any = false;
        float next = maximum;
        for (u32 j = 0; j < 128; ++j)
            if (allowed[j]) {
                float x = finite(scores[j]);
                next = (any || denominator) ? std::max(next, x) : x;
                any = true;
            }
        if (!any)
            return;
        float alpha = denominator ? std::exp(maximum - next) : 0.f;
        float p[128] = {}, sum = 0;
        for (u32 j = 0; j < 128; ++j)
            if (allowed[j]) {
                float e = std::exp(scores[j] - next);
                sum += e;
                p[j] = Mixed ? f16(e) : e;
            }
        maximum = next;
        denominator = finite(alpha * denominator + sum);
        for (u32 c = 0; c < 256; ++c) {
            float dot = 0;
            for (u32 j = 0; j < 128; ++j)
                dot += p[j] * vZN[(j / 16 * 256 + c) * 16 + j % 16];
            numerator[c] = finite(alpha * numerator[c] + rv * (Mixed ? f16(dot) : dot));
        }
    }
};

// Physical M64 panel of one Q head. Mixed=false gives the independent
// FP32 math at the same AP/cache boundaries, without input or drain casts.
template <bool Mixed = true>
inline void attention(float* out, const Half* ap, Cache cache, const float* qnorm, Rope rope, u32 head, u32 m, u32 rows,
                      const Choice* choices)
{
    require(head < 16 && m % 64 == 0 && rows && rows <= 64 && m <= 4096 - rows);
    const u32 pos = choices[0].query;
    require(pos % 64 == 0 && pos <= maxCtx - rows);
    Online states[64];
    float queries[64][256];
    float rq[2] = {1.e-6f, 1.e-6f};
    for (u32 r = 0; r < rows; ++r) {
        require(choices[r].query == pos + r);
        normRotate<256>(queries[r], plane(ap, head * 2, m + r), qnorm, rope, pos + r);
        for (u32 c = 0; c < 256; ++c)
            rq[c / 128] = std::max(rq[c / 128], std::abs(queries[r][c]));
    }
    for (float& x : rq)
        x = Mixed ? x / 16.f : 1.f;
    if constexpr (Mixed)
        for (u32 r = 0; r < rows; ++r)
            for (u32 c = 0; c < 256; ++c)
                queries[r][c] = operand(queries[r][c] / rq[c / 128]);
    for (u32 base = 0; base < pos + rows; base += 128) {
        const u32 count = std::min(128u, pos + rows - base);
        float keys[128][256], vZN[128 * 256] = {}, rk[2] = {1.e-6f, 1.e-6f}, rv = 1.e-6f;
        auto offset = [&](u32 j, u32 c) { return (base + j) * 512 + (head >> 3) * 256 + c; };
        for (u32 j = 0; j < count; ++j)
            for (u32 c = 0; c < 256; ++c) {
                float k = finite(float(cache.k[offset(j, c)]));
                keys[j][c] = k;
                rk[c / 128] = std::max(rk[c / 128], std::abs(k));
                rv = std::max(rv, std::abs(finite(float(cache.v[offset(j, c)]))));
            }
        rv = Mixed ? rv / 16.f : 1.f;
        for (float& x : rk)
            x = Mixed ? x / 16.f : 1.f;
        for (u32 j = 0; j < count; ++j)
            for (u32 c = 0; c < 256; ++c) {
                if constexpr (Mixed)
                    keys[j][c] = operand(keys[j][c] / rk[c / 128]);
                float v = float(cache.v[offset(j, c)]) / rv;
                vZN[(j / 16 * 256 + c) * 16 + j % 16] = Mixed ? operand(v) : v;
            }
        for (u32 r = 0; r < rows; ++r) {
            float score[128] = {};
            bool allowed[128] = {};
            for (u32 j = 0; j < count; ++j)
                if ((allowed[j] = choices[r].allows(base + j))) {
                    for (u32 part = 0; part < 2; ++part)
                        score[j] += dot128<Mixed>(queries[r] + 128 * part, keys[j] + 128 * part) *
                                    (rq[part] * rk[part]);
                    score[j] /= 16.f;
                }
            states[r].tile<Mixed>(score, allowed, vZN, rv);
        }
    }
    for (u32 r = 0; r < rows; ++r) {
        const Half* gate = plane(ap, head * 2 + 1, m + r);
        require(states[r].denominator > 0);
        for (u32 c = 0; c < 256; ++c)
            out[r * 256 + c] = finite((states[r].numerator[c] / states[r].denominator) * sigmoid(float(gate[c])));
    }
}
} // namespace pf70::qsa_ref
