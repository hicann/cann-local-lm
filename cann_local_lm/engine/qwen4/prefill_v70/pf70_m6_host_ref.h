#pragma once
#include "pf70_private_abi.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// Independent scalar oracle. Packed pointers address the original tensor, not
// a transposed/unpacked checkpoint. No executor or cache state is used here.
namespace pf70::m6ref {
using Row = std::vector<float>;
using Bytes = const uint8_t*;
inline float finite(float x)
{
    require(std::isfinite(x));
    return x;
}
inline float half(float x) { return finite(float(_Float16(x))); }
inline float halfAt(Bytes p)
{
    _Float16 h;
    memcpy(&h, p, 2);
    return finite(float(h));
}
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-std::clamp(finite(x), -40.f, 40.f))); }
inline float silu(float x) { return x * sigmoid(x); }
inline float product(float a, float b)
{
    volatile float v = a * b;
    return v;
}
inline float maxabs(const float* x, u32 n)
{
    float high = 0;
    for (u32 i = 0; i < n; ++i)
        high = std::max(high, std::abs(finite(x[i])));
    return high;
}
inline int8_t rint8(float x)
{
    float a = std::min(127.f, std::abs(finite(x)));
    int n = int(a);
    if (a - n > 0.5f || (a - n == 0.5f && (n & 1)))
        ++n;
    return int8_t(x < 0 ? -n : n);
}
inline float tree(float* v, u32 n)
{
    for (u32 step = n / 2; step; step /= 2)
        for (u32 i = 0; i < step; ++i)
            v[i] += v[i + step];
    return v[0];
}
inline float dot(const float* x, const float* w, u32 n)
{
    require(!(n % 128));
    float total = 0;
    for (u32 base = 0; base < n; base += 128) {
        float lanes[8]{};
        for (u32 j = base; j < base + 128; ++j)
            lanes[j % 8] += product(x[j], w[j]);
        total += tree(lanes, 8);
    }
    return finite(total);
}
inline void rn(float* x, const float* w, u32 n)
{
    float r = 1.f / std::sqrt(dot(x, x, n) / n + 1.e-6f);
    for (u32 i = 0; i < n; ++i)
        x[i] = finite(product(x[i], w[i]) * r);
}
struct A8 {
    std::vector<int8_t> q;
    float scale;
};
inline A8 quant(const Row& x)
{
    A8 a{{}, std::max(maxabs(x.data(), u32(x.size())), 1.e-6f) / 127.f};
    a.q.reserve(x.size());
    for (auto v : x)
        a.q.push_back(rint8(v / a.scale));
    return a;
}
inline int32_t integerDot(const int8_t* q, Bytes w, u32 n, u32 group, bool four)
{
    int32_t sum = 0;
    for (u32 k = 0; k < group; ++k) {
        int value;
        if (four) {
            uint8_t b = w[((k / 64) * 256 + n) * 32 + (k % 64) / 2];
            value = int((b >> (4 * (k % 2))) & 15);
            if (value >= 8)
                value -= 16;
        } else
            value = int8_t(w[((k / 32) * 256 + n) * 32 + k % 32]);
        sum += q[k] * value;
    }
    return sum;
}
// Linear group number continues across tile boundaries. Thus K256 W8 and
// K512 W4 each consume precisely half a chunk per N tile.
inline Row linear(const A8& a, Bytes w, u32 outputs, bool four)
{
    u32 group = four ? 128 : 256, per = four ? 8 : 2;
    require(w && outputs % 256 == 0 && a.q.size() % group == 0);
    Row y(outputs);
    for (u32 g = 0; g < outputs / 256 * (a.q.size() / group); ++g) {
        auto chunk = w + (g / per) * (four ? sym4 : w8);
        auto weights = chunk + (g % per) * (131072 / per), scales = chunk + 131072 + 512 * (g % per);
        auto q = a.q.data() + (g % (a.q.size() / group)) * group;
        u32 base = u32(g / (a.q.size() / group)) * 256;
        for (u32 n = 0; n < 256; ++n) {
            float s = halfAt(scales + n * 2);
            if (!s)
                continue;
            float p = half(integerDot(q, weights, n, group, four) / 512.f);
            y[base + n] += product(p, s);
        }
    }
    for (auto& v : y)
        v = finite(v * a.scale);
    return y;
}
// FlexAda AW4_B128 (139,264 B/ch, unscaled 1.0 * m_eff FP16 at [135168..139264)) oracle.
inline Row linearAw4(const A8& a, Bytes w, u32 outputs)
{
    require(w && outputs % 256 == 0 && a.q.size() % 128 == 0);
    const u32 kGroups = u32(a.q.size() / 128);
    Row y(outputs);
    for (u32 g = 0; g < outputs / 256 * kGroups; ++g) {
        auto chunk = w + (g / 8) * kW4Aw4ChunkBytes;
        auto weights = chunk + (g % 8) * 16384;
        auto scales = chunk + 131072 + 512 * (g % 8);
        auto mins = chunk + 135168 + 512 * (g % 8);
        auto q = a.q.data() + (g % kGroups) * 128;
        int32_t gsum = 0;
        for (u32 k = 0; k < 128; ++k)
            gsum += int32_t(q[k]);
        u32 base = u32(g / kGroups) * 256;
        for (u32 n = 0; n < 256; ++n) {
            float s = halfAt(scales + n * 2), m = halfAt(mins + n * 2);
            if (!s && !m)
                continue;
            float p = half(integerDot(q, weights, n, 128, true) / 512.f);
            y[base + n] += product(p, s) + product(float(gsum), m);
        }
    }
    for (auto& v : y)
        v = finite(v * a.scale);
    return y;
}
struct HC {
    Row x;
    A8 published;
    std::array<float, 4> injection{};
};
inline HC hyper(Row h, const float* norm, Bytes down, Bytes up, Bytes inj = nullptr)
{
    require(h.size() == 8192);
    for (u32 s = 0; s < 4; ++s)
        rn(h.data() + 2048 * s, norm + 2048 * s, 2048);
    Row d = linear(quant(h), down, 256, false);
    for (auto& v : d)
        v = silu(0.25f * v);
    Row u = linear(quant(d), up, 8192, false);
    float scale = std::max(maxabs(h.data(), 8192), 1.e-6f) / 16;
    for (auto& v : h)
        v = half(v / scale);
    HC out;
    out.x.resize(2048);
    for (u32 s = 0; s < 4; ++s) {
        if (inj) {
            float sum = 0;
            for (u32 k = 0; k < 8192; k += 128) {
                double subtotal = 0;
                for (u32 i = k; i < k + 128; ++i) {
                    float w = halfAt(inj + 2 * (s * 8192 + i));
                    require(std::abs(w) <= 16);
                    subtotal += double(h[i]) * w;
                }
                sum += half(float(subtotal));
            }
            out.injection[s] = 2 * sigmoid(0.25f * (sum * scale));
        }
        for (u32 c = 0; c < 2048; ++c) {
            u32 k = s * 2048 + c;
            out.x[c] += product(sigmoid(u[k]), h[k] * scale);
        }
    }
    for (auto& v : out.x)
        v *= 0.25f;
    out.published = quant(out.x);
    return out;
}
inline Row expert(const A8& x, Bytes gu, Bytes down, bool four)
{
    auto g = linear(x, gu, 512, four), u = linear(x, gu + (four ? 4 * sym4 : 8 * w8), 512, four);
    for (u32 i = 0; i < 512; ++i)
        g[i] = silu(half(g[i])) * half(u[i]);
    auto y = linear(quant(g), down, 2048, four);
    if (four)
        for (auto& v : y)
            v = half(v);
    return y;
}
inline int32_t integerDotW3(const int8_t* q, Bytes grp12K, u32 n)
{
    int32_t sum = 0;
    for (u32 k = 0; k < 128; ++k) {
        u32 idx16K = ((k / 64) * 256 + n) * 32 + (k % 64) / 2;
        u32 p = idx16K >> 10, sub = (idx16K >> 8) & 3u, i = idx16K & 255u;
        Bytes s0 = grp12K + p * 768;
        uint8_t b = (sub < 3) ?
                        uint8_t(s0[sub * 256 + i] & 0x77u) :
                        uint8_t(((s0[i] >> 1) & 0x44u) | ((s0[256 + i] >> 2) & 0x22u) | ((s0[512 + i] >> 3) & 0x11u));
        int value = int((b >> (4 * (k & 1u))) & 7u);
        sum += int32_t(q[k]) * value;
    }
    return sum;
}
inline Row expertW3(const A8& x, Bytes eb)
{
    constexpr u32 w3Chunk = 102400, w3Grp = 12800;
    require(eb && x.q.size() == 2048);
    float gsIn[16]{};
    for (u32 g = 0; g < 16; ++g) {
        int32_t s = 0;
        for (u32 k = 0; k < 128; ++k)
            s += int32_t(x.q[g * 128 + k]);
        gsIn[g] = half(half(float(s) / 512.f) * 32.f);
    }
    Row gate(512), up(512);
    for (u32 nt = 0; nt < 4; ++nt) {
        Row& dst = (nt < 2) ? gate : up;
        u32 col0 = (nt & 1u) * 256;
        Bytes ntBase = eb + nt * 2 * w3Chunk, mTile = eb + 12 * w3Chunk + nt * 8192;
        for (u32 n = 0; n < 256; ++n) {
            float acc = 0.f;
            for (u32 g = 0; g < 16; ++g)
                acc += product(gsIn[g], halfAt(mTile + 2 * (n * 16 + g)));
            acc = half(acc);
            for (u32 g = 0; g < 16; ++g) {
                Bytes grp = ntBase + g * w3Grp;
                float sc = halfAt(grp + 12288 + 2 * n);
                if (!sc)
                    continue;
                float p = half(float(integerDotW3(x.q.data() + g * 128, grp, n)) / 512.f);
                acc += product(p, sc);
            }
            dst[col0 + n] = finite(acc * half(x.scale));
        }
    }
    for (u32 i = 0; i < 512; ++i)
        gate[i] = silu(half(gate[i])) * half(up[i]);
    A8 act = quant(gate);
    float gsAct[4]{};
    for (u32 g = 0; g < 4; ++g) {
        int32_t s = 0;
        for (u32 k = 0; k < 128; ++k)
            s += int32_t(act.q[g * 128 + k]);
        gsAct[g] = half(half(float(s) / 512.f) * 32.f);
    }
    Row y(2048);
    Bytes mDownAll = eb + 12 * w3Chunk + 32768;
    for (u32 nt = 0; nt < 8; ++nt) {
        Bytes ntBase = eb + 8 * w3Chunk + nt * 4 * w3Grp, mNt = mDownAll + nt * 2048;
        for (u32 n = 0; n < 256; ++n) {
            float acc = 0.f;
            for (u32 g = 0; g < 4; ++g)
                acc += product(gsAct[g], halfAt(mNt + 2 * (g * 256 + n)));
            acc = half(acc);
            for (u32 g = 0; g < 4; ++g) {
                Bytes grp = ntBase + g * w3Grp;
                float sc = halfAt(grp + 12288 + 2 * n);
                if (!sc)
                    continue;
                float p = half(float(integerDotW3(act.q.data() + g * 128, grp, n)) / 512.f);
                acc += product(p, sc);
            }
            y[nt * 256 + n] = half(finite(acc * half(act.scale)));
        }
    }
    return y;
}
struct Front {
    HC hc;
    Row router, block;
    float gate;
};
inline Front front(const Row& h, const float* norm, Bytes down, Bytes up, const float* shgate, Bytes router, Bytes gu,
                   Bytes shd)
{
    Front f;
    f.hc = hyper(h, norm, down, up, down + 16 * w8);
    f.gate = sigmoid(dot(f.hc.x.data(), shgate, 2048));
    f.router = linear(f.hc.published, router, 256, false);
    f.block = expert(f.hc.published, gu, shd, false);
    for (auto& v : f.block)
        v *= f.gate;
    return f;
}
struct DraftA {
    std::array<int8_t, 256> q{};
    float sc = 0, gs = 0;
};
inline DraftA draftQuant(const float* x, u32 group)
{
    require(group == 128 || group == 256);
    DraftA a;
    float hi = maxabs(x, group);
    if (hi <= 1.e-12f)
        return a;
    float inv = 127.f / hi, sum = 0;
    for (u32 i = 0; i < group; i += 64) {
        float block[64];
        std::copy_n(x + i, 64, block);
        sum += tree(block, 64);
    }
    a.sc = hi * (4.f / 127.f);
    a.gs = (sum * 0.25f) * inv;
    for (u32 i = 0; i < group; ++i)
        a.q[i] = rint8(half(x[i] * inv));
    return a;
}
inline float contribution(float previous, const DraftA& a, int dot32, float s, float m, Encoding type, bool fc)
{
    bool small = type == Encoding::A128, halfAcc = !fc && !small;
    float p = half(float(dot32) / (small ? 2048 : 256));
    float sc = a.sc, gs = a.gs;
    if (halfAcc) {
        sc = half(sc);
        gs = half(gs);
    }
    float v = product(p, s);
    if (halfAcc)
        v = half(v);
    if (type != Encoding::W8G256) {
        v += product(gs, m);
        if (halfAcc)
            v = half(v);
    }
    v = previous + product(sc, v);
    return halfAcc ? half(v) : finite(v);
}
inline Row draftLinear(const float* src, Bytes bank, Field field, bool fc)
{
    bool eight = field.dtype == Encoding::W8G256, small = field.dtype == Encoding::A128;
    u32 size = eight ? 132096 : (small ? 139264 : 135168), per = eight ? 2 : (small ? 8 : 4), group = small ? 128 : 256;
    u32 groups = (fc ? 10240 : 2048) / group, tiles = fc ? 8 : 1;
    require(field.length == tiles * groups / per * size);
    Row y(tiles * 256);
    for (u32 g = 0; g < groups; ++g) {
        auto a = draftQuant(src + g * group, group);
        if (!a.sc)
            continue;
        for (u32 t = 0; t < tiles; ++t) {
            auto chunk = bank + field.offset + ((t * groups + g) / per) * size;
            auto weights = chunk + (g % per) * (131072 / per);
            auto scales = chunk + 131072 + (g % per) * (eight || small ? 512 : 1024);
            for (u32 n = 0; n < 256; ++n) {
                float s = halfAt(scales + n * 2), m = eight ? 0.f : halfAt(scales + (small ? 4096 : 512) + 2 * n);
                if (!s && !m)
                    continue;
                auto& acc = y[t * 256 + n];
                acc = contribution(acc, a, integerDot(a.q.data(), weights, n, group, !eight), s, m, field.dtype, fc);
            }
        }
    }
    return y;
}
// Device range reduction splits 2*pi to keep the high product exact at
// the largest absolute position. Retain all FP32 Horner rounding points.
inline std::array<float, 2> rotaryPair(u32 pos, u32 i)
{
    require(pos < maxCtx && i < 64);
    float x = product(float(pos), float(std::pow(1.e7, -double(i) / 64)));
    float turns = (product(x, 0.15915494309189534f) + 12582912.f) - 12582912.f;
    x -= product(turns, 6.28125f);
    x -= product(turns, 0.0019353071795864769f);
    float z = product(x, x), co = 1.f / 20922789888000.f, si = 1.f / 355687428096000.f;
    for (float c : {-1.f / 87178291200.f, 1.f / 479001600.f, -1.f / 3628800.f, 1.f / 40320.f, -1.f / 720.f, 1.f / 24.f,
                    -0.5f, 1.f})
        co = product(co, z) + c;
    for (float c : {-1.f / 1307674368000.f, 1.f / 6227020800.f, -1.f / 39916800.f, 1.f / 362880.f, -1.f / 5040.f,
                    1.f / 120.f, -1.f / 6.f, 1.f})
        si = product(si, z) + c;
    return {co, product(si, x)};
}
inline void rotate(Row& k, const float* norm, u32 pos)
{
    require(k.size() == 256 && pos < maxCtx);
    for (u32 h = 0; h < 2; ++h) {
        auto head = k.data() + h * 128;
        rn(head, norm, 128);
        for (u32 i = 0; i < 64; ++i) {
            auto [c, s] = rotaryPair(pos, i);
            float x = head[i], y = head[i + 64];
            head[i] = product(x, c) - product(y, s);
            head[i + 64] = product(x, s) + product(y, c);
        }
    }
}
inline u32 ringOffset(u32 layer, bool value, u32 pos)
{
    require(layer < 5 && pos < maxCtx);
    return ((2 * layer + value) * 2048 + (pos & 2047)) * 256;
}
inline void contextRow(Package id, const float* tap, Bytes bank, const float* aux, u32 pos, _Float16* ring)
{
    auto h = draftLinear(tap, bank, draftField(id, 0), true);
    rn(h.data(), aux, 2048);
    for (u32 l = 0; l < 5; ++l)
        for (u32 v = 0; v < 2; ++v) {
            auto kv = draftLinear(h.data(), bank, draftField(id, 4 + 9 * l + v), false);
            if (!v)
                rotate(kv, aux + 4096 + 20736 * l + 2176, pos);
            auto dst = ring + ringOffset(l, v, pos);
            for (u32 i = 0; i < 256; ++i)
                dst[i] = _Float16(half(kv[i]));
        }
}
struct Terminal {
    A8 retained;
    Row logits;
    u32 anchorTok = UINT32_MAX;
    explicit Terminal(const HC& out) : retained(out.published) { logits.reserve(vocab); }
    template <class Tile>
    void append(u32 first, u32 count, Tile weights)
    {
        require(first < 970 && count && count <= 970 && first * 256 == logits.size());
        for (u32 nt = first; nt < std::min(970u, first + count); ++nt) {
            Row row = linear(retained, weights(nt), 256, true);
            logits.insert(logits.end(), row.begin(), row.end());
        }
        if (logits.size() == vocab)
            anchorTok = u32(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};
} // namespace pf70::m6ref
