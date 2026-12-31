#pragma once
#include "pf70_maleoon_cl.h"
#include "pf70_ple_ngram.h"

namespace pf70::hc {
struct alignas(64) Command {
    u32 magic, start, valid, layer, capacity, generation, nonce, nPf, flags, reserved[7];
    bool aw4Attn() const { return (reserved[0] & 16u) != 0u; }
    bool validHeader() const
    {
        const bool w3 = (reserved[0] & 8u) != 0u;
        return magic == 0x34434650 && !(start % 64) && valid && valid <= 4096 && nPf <= 262136 && valid <= nPf &&
               start <= nPf - valid && layer < 40 && generation && nonce && flags <= 1 &&
               (capacity == 256 || (capacity >= (w3 ? 128u : 192u) && capacity <= 224));
    }
    u32 padded() const
    {
        require(validHeader());
        return (valid + 127) & ~127u;
    }
};
struct alignas(64) Result {
    u32 echo[8];
    u64 enter, exit, ticks;
    u32 error, reserved, calls[16];
    float health[64];
    u64 stages[8];
    void poison(u32 nonce)
    {
        u32 word = ~nonce;
        for (u32 i = 0; i < 16; ++i)
            memcpy(reinterpret_cast<uint8_t*>(this) + 4 * i, &word, 4);
    }
    bool matches(const Command& cmd, u32 expectedCalls) const
    {
        if (!cmd.validHeader() || !expectedCalls)
            return false;
        const u32 expected[] = {13,        cmd.generation, cmd.nonce,    cmd.layer,
                                cmd.start, cmd.valid,      cmd.padded(), cmd.capacity};
        if (memcmp(expected, echo, sizeof(echo)) || exit <= enter || ticks != exit - enter || error || reserved)
            return false;
        for (auto v : calls)
            if (v != expectedCalls)
                return false;
        for (auto v : health)
            if (v != 0.f)
                return false;
        u64 last = enter;
        for (auto t : stages) {
            if (t < last)
                return false;
            last = t;
        }
        return last == exit;
    }
};
static_assert(sizeof(Command) == 64 && sizeof(Result) == 448 && offsetof(Result, health) == 128 &&
              offsetof(Result, stages) == 384);
static_assert(toc.layer[0].o_han - slab == 20471808 && toc.layer[3].o_han - slab == 16146432 &&
              toc.layer[0].extra[4] - slab == 29790976 && toc.layer[3].extra[0] - slab == 25333760 &&
              toc.header.pleOff - slab == 26417152 && toc.layer[3].end == 463017984);

// All references take immutable v4/v6/v7 bank bytes, not reshaped or pre-scaled
// floating weights. A trunk view lets host tests omit the unused expert slab.
struct Bank {
    const uint8_t* base;
    u64 size;
    const uint8_t* at(u64 canonical, u64 bytes) const
    {
        require(base && canonical >= slab && fits(canonical - slab, bytes, size));
        return base + canonical - slab;
    }
    const uint8_t* atTrunk(u64 trunkOff, u64 bytes) const
    {
        require(base && fits(trunkOff, bytes, size));
        return base + trunkOff;
    }
    static Bank bind(const void* bank, u64 bytes, u32 layer, u32 cap, bool w3 = false, bool aw4 = false)
    {
        require(bank && layer < 40 && (cap == 256 || (cap >= (w3 ? 128u : 192u) && cap <= 224)));
        const bool gdn = (layer % 4u != 3u);
        u64 skip = cap * (w3 ? 1277952ULL : expertBytes);
        u64 extraShift = aw4 ? (gdn ? 128ULL : 104ULL) * kW4Aw4ChunkDelta : 0ULL;
        u64 need = (toc.layer[layer].end - slab) + extraShift;
        require(fits(skip, need, bytes));
        return {static_cast<const uint8_t*>(bank) + skip, need};
    }
};
enum class Math { FP32, Cube };
using Half = _Float16;
using maleoon::finite;
using maleoon::product;
inline float halfRound(float x)
{
    require(__builtin_fabsf(x) <= 65504.f);
    return float(Half(x));
}
inline float load16(const uint8_t* p)
{
    Half v;
    memcpy(&v, p, 2);
    return finite(float(v));
}
inline float load32(const uint8_t* p)
{
    float v;
    memcpy(&v, p, 4);
    return finite(v);
}
inline float sigmoid(float x)
{
    x = finite(x);
    x = x < -40.f ? -40.f : (x > 40.f ? 40.f : x);
    return 1.f / (1.f + __builtin_expf(-x));
}
inline float silu(float x) { return x * sigmoid(x); }
inline float pleGate(float dot)
{
    float r = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(finite(dot)), 1.e-6f));
    return sigmoid(dot >= 0 ? r : -r);
}
inline float peak(const float* x, u32 n)
{
    float mx = 1.e-6f;
    for (u32 j = 0; j < n; ++j)
        mx = __builtin_fmaxf(mx, __builtin_fabsf(finite(x[j])));
    return mx;
}
inline float quant(const float* x, u32 n, int8_t* out)
{
    float scale = peak(x, n) / 127.f;
    for (u32 i = 0; i < n; ++i)
        out[i] = maleoon::code(x[i], scale);
    return scale;
}
// Model sum in channel order, or the two-level V strip reduction. The latter
// keeps the eight vertical lanes separate until each 128-channel block ends.
inline float dot2048(const float* a, const float* b, Math mode)
{
    float sum = 0;
    if (mode == Math::FP32) {
        for (u32 i = 0; i < 2048; ++i)
            sum += product(a[i], b[i]);
    } else {
        for (u32 i = 0; i < 2048; i += 128) {
            float lanes[8]{};
            for (u32 j = 0; j < 128; ++j)
                lanes[j % 8] += product(a[i + j], b[i + j]);
            for (u32 d = 4; d; d /= 2)
                for (u32 j = 0; j < d; ++j)
                    lanes[j] += lanes[j + d];
            sum += lanes[0];
        }
    }
    return finite(sum);
}
inline void rn(const float* x, const uint8_t* weights, float* out, Math mode)
{
    float inv = 1.f / __builtin_sqrtf(dot2048(x, x, mode) / 2048.f + 1.e-6f);
    for (u32 c = 0; c < 2048; ++c)
        out[c] = finite(product(x[c], load32(weights + 4 * c)) * inv);
}
// Reset half L0C every K128. Both homogeneous factors are restored only once.
inline float floating(const float* x, const uint8_t* w, u32 k, float rx, Math mode)
{
    require(k && k % 128 == 0 && rx > 0 && __builtin_isfinite(rx));
    float sum = 0;
    if (mode == Math::FP32) {
        for (u32 j = 0; j < k; ++j)
            sum += product(x[j], load16(w + 2 * j));
        return finite(sum);
    }
    float rw = 1.e-6f;
    for (u32 j = 0; j < k; ++j)
        rw = __builtin_fmaxf(rw, __builtin_fabsf(load16(w + 2 * j)));
    rw /= 16.f;
    for (u32 step = 0; step < k; step += 128) {
        float partial = 0;
        for (u32 j = step; j < step + 128; ++j) {
            float a = x[j] / rx, b = load16(w + 2 * j) / rw;
            require(__builtin_fabsf(a) <= 16 && __builtin_fabsf(b) <= 16);
            partial += product(halfRound(a), halfRound(b));
        }
        sum += halfRound(partial);
    }
    return finite(sum * (rx * rw));
}
inline float groupValue(int32_t dot, float stored, Math mode)
{
    require(stored != 0.f && __builtin_isfinite(stored));
    float scaled = float(dot) / 512.f;
    return (mode == Math::Cube ? halfRound(scaled) : scaled) * stored;
}
// Enumerate output channels directly, independently of L1 tile residency.
inline void linear8(const uint8_t* w, const int8_t* x, float sc, u32 k, u32 n, float* out, Math mode)
{
    require((k == 256 || k == 2048 || k == 8192) && n && !(n % 256) && sc > 0);
    for (u32 i = 0; i < n; ++i) {
        float acc = 0;
        for (u32 t = 0; t < k; t += 256) {
            u32 chunk = k == 256 ? i / 512 : i / 256 * (k / 512) + t / 512;
            u32 g = k == 256 ? i / 256 % 2 : t / 256 % 2;
            const uint8_t* base = w + chunk * w8;
            const int8_t* q = reinterpret_cast<const int8_t*>(base + g * 65536 + (i % 256) * 32);
            int32_t dot = 0;
            for (u32 j = 0; j < 256; ++j)
                dot += x[t + j] * q[j / 32 * 8192 + j % 32];
            acc += groupValue(dot, load16(base + 131072 + g * 512 + i % 256 * 2), mode);
        }
        out[i] = finite(sc * acc);
    }
}
inline void plane(const uint8_t* w, const int8_t* x, float sc, float* out, Math mode)
{
    for (u32 i = 0; i < 256; ++i) {
        float acc = 0;
        for (u32 g = 0; g < 16; ++g) {
            const uint8_t* chunk = w + (g / 8) * sym4;
            const uint8_t* q = chunk + g % 8 * 16384 + i * 32;
            int32_t dot = 0;
            for (u32 j = 0; j < 128; ++j) {
                int v = (q[j / 64 * 8192 + (j % 64) / 2] >> (4 * (j % 2))) & 15;
                dot += x[g * 128 + j] * (v < 8 ? v : v - 16);
            }
            acc += groupValue(dot, load16(chunk + 131072 + g % 8 * 512 + i * 2), mode);
        }
        out[i] = finite(acc * sc);
    }
}
inline void planeAw4(const uint8_t* w, const int8_t* x, float sc, float* out, Math mode)
{
    for (u32 i = 0; i < 256; ++i) {
        float acc = 0;
        for (u32 g = 0; g < 16; ++g) {
            const uint8_t* chunk = w + (g / 8) * kW4Aw4ChunkBytes;
            const uint8_t* q = chunk + g % 8 * 16384 + i * 32;
            int32_t dot = 0, gsum = 0;
            for (u32 j = 0; j < 128; ++j) {
                int v = (q[j / 64 * 8192 + (j % 64) / 2] >> (4 * (j % 2))) & 15;
                int qx = int(x[g * 128 + j]);
                dot += qx * (v < 8 ? v : v - 16);
                gsum += qx;
            }
            float s = load16(chunk + 131072 + g % 8 * 512 + i * 2);
            float m = load16(chunk + 135168 + g % 8 * 512 + i * 2);
            float term = groupValue(dot, s, mode) + product(float(gsum), m);
            acc += term;
        }
        out[i] = finite(acc * sc);
    }
}
inline u64 planeBase(u32 l, u32 p, bool aw4 = false)
{
    require(l < 40 && p < (l % 4 == 3 ? 36u : 48u));
    const auto& r = toc.layer[l];
    const u64 ch = attnChunkBytes(aw4);
    if (!r.is_gdn && p >= 32) {
        const u64 ex0 = r.extra[0] + postAttnTrunkShift(false, aw4);
        return ex0 + (p - 32u) * 2u * ch;
    }
    return r.o_ba + p * 2u * ch;
}
inline void pleInputs(const float* h, const float* key, const float* v, const uint8_t* norm, float* gated, float* conv,
                      Math mode)
{
    float k[2048], q[2048];
    for (u32 s = 0; s < 4; ++s) {
        u32 i = s * 2048;
        rn(key + i, norm + 4 * i, k, mode);
        rn(h + i, norm + 32768 + 4 * i, q, mode);
        float dot = dot2048(k, q, mode);
        float gate = pleGate(mode == Math::Cube ? dot * 0.02209708691f : dot / __builtin_sqrtf(2048.f));
        for (u32 c = 0; c < 2048; ++c)
            gated[i + c] = gate * v[c];
        rn(gated + i, norm + 65536 + 4 * i, conv + i, mode);
    }
}
// Sequential oracle; the four non-consecutive rows are read before the ring
// update. This deliberately does not reproduce the device snapshot algorithm.
inline void pleResidual(u32 pos, float* h, const float* gated, const float* conv, const uint8_t* cw, float* ring)
{
    require(pos < maxCtx);
    for (u32 i = 0; i < 8192; ++i) {
        float sum = 0;
        for (u32 j = 0; j < 4; ++j) {
            int time = int(pos) - 9 + 3 * int(j);
            float x = time < 0 ? 0.f : (j == 3 ? conv[i] : ring[time % 10 * 8192 + i]);
            sum += product(x, load32(cw + 4 * (j * 8192 + i)));
        }
        h[i] = finite(h[i] + (gated[i] + silu(sum)));
    }
    memcpy(ring + (pos % 10) * 8192, conv, 32768);
}
inline void pleRowRef(u32 pos, float* h, const float* embedding, const uint8_t* ple, float* ring, Math mode)
{
    int8_t q[2048];
    float k[8192], v[2048], g[8192], conv[8192];
    float sc = quant(embedding, 2048, q);
    linear8(ple, q, sc, 2048, 8192, k, mode);
    linear8(ple + 128 * w8, q, sc, 2048, 2048, v, mode);
    pleInputs(h, k, v, ple + 160 * w8, g, conv, mode);
    pleResidual(pos, h, g, conv, ple + 160 * w8 + 98304, ring);
}
inline bool capture(u32 layer, u32 prefix, u32 pos, const float* x, float* taps)
{
    if (layer < 20 || layer > 36 || layer % 4 || pos >= prefix || (prefix > 2048 && pos < prefix - 2048))
        return false;
    require(taps);
    memcpy(taps + tapOffset(prefix, pos, (layer - 20) / 4).n, x, 8192);
    return true;
}
struct Views {
    float *h, *embeddings, *ring, *taps;
    maleoon::Staging norm;
    int8_t* a2;
    float *sc2, *injection, *ba;
    Half* ap;
    static Views bind(void* work, u64 workSize, void* state, u64 stateSize)
    {
        require(work && state && workSize >= pf70_work_gm.n && stateSize >= pdBytes.n && !(uintptr_t(work) % 64) &&
                !(uintptr_t(state) % 64));
        auto p = static_cast<uint8_t*>(work);
        auto f = [&](Span s) { return reinterpret_cast<float*>(p + s.start.n); };
        auto meta = [&](phase::MetaView view) { return f(PF70_META) + phase::meta[view].start.n / 4; };
        return {f(PF70_H4_F32),
                f(PF70_PHASE_UNION),
                static_cast<float*>(state) + ple.n,
                f(PF70_DF2_TAP),
                {reinterpret_cast<int8_t*>(p + PF70_A8_8K.start.n), reinterpret_cast<Half*>(p + PF70_XN_F16.start.n),
                 meta(phase::SC_8K), meta(phase::SC_F16)},
                reinterpret_cast<int8_t*>(p + PF70_A8_2K.start.n),
                meta(phase::SC_2K),
                meta(phase::Injection),
                meta(phase::BA),
                reinterpret_cast<Half*>(f(PF70_PHASE_UNION))};
    }
};
// Consume one row from the GPU publication or recompute from the master.
// In Cube mode use the *original* A8 and restore the rounded XN16 separately.
inline void hcRow(const Command& cmd, u32 m, Bank bank, Views v, Math mode)
{
    const auto& r = toc.layer[cmd.layer];
    const bool aw4 = cmd.aw4Attn();
    const u64 trunkShift = postAttnTrunkShift(r.is_gdn, aw4);
    float xn[8192], d[256], up[8192], x[2048];
    int8_t q[8192], qd[256];
    float rx, sc;
    if (cmd.layer <= 1 || cmd.flags || mode == Math::FP32) {
        const uint8_t* norm = bank.at(r.o_han + trunkShift, 32768);
        for (u32 s = 0; s < 4; ++s)
            rn(v.h + m * 8192 + s * 2048, norm + s * 8192, xn + s * 2048, mode);
        float maximum = peak(xn, 8192);
        rx = maximum / 16.f;
        sc = quant(xn, 8192, q);
        if (cmd.layer <= 1 || cmd.flags)
            v.norm.store(m, xn, maximum);
    } else {
        rx = finite(v.norm.rx[m]);
        sc = finite(v.norm.sc[m]);
        require(rx > 0 && sc > 0);
        for (u32 k = 0; k < 8192; ++k) {
            q[k] = v.norm.a8[maleoon::nz(m, k)];
            float y = float(v.norm.x16[maleoon::xn(m, k)]);
            require(__builtin_fabsf(y) <= 16);
            xn[k] = y * rx;
        }
    }
    auto w = bank.at(r.o_had + trunkShift, 16 * w8 + 65536);
    for (u32 s = 0; s < 4; ++s)
        v.injection[4 * m + s] = 2.f * sigmoid(.25f * floating(xn, w + 16 * w8 + s * 16384, 8192, rx, mode));
    linear8(w, q, sc, 8192, 256, d, mode);
    for (float& a : d)
        a = silu(.25f * a);
    float sd = quant(d, 256, qd);
    linear8(bank.at(r.o_hau + trunkShift, 16 * w8), qd, sd, 256, 8192, up, mode);
    for (u32 c = 0; c < 2048; ++c) {
        float sum = 0;
        for (u32 i = c; i < 8192; i += 2048) {
            float y = mode == Math::Cube ? halfRound(xn[i] / rx) * rx : xn[i];
            sum += product(sigmoid(up[i]), y);
        }
        x[c] = finite(.25f * sum);
    }
    capture(cmd.layer, cmd.nPf, cmd.start + m, x, v.taps);
    v.sc2[m] = quant(x, 2048, q);
    for (u32 k = 0; k < 2048; ++k)
        v.a2[maleoon::nz(m, k)] = q[k];
    if (r.is_gdn) {
        float scale = peak(x, 2048) / 16.f;
        v.norm.rx[m] = scale;
        auto b = bank.at(r.extra[4] + trunkShift, 262144);
        for (u32 j = 0; j < 64; ++j)
            v.ba[m * 64 + j] = floating(x, b + 4096 * j, 2048, scale, mode);
    }
}
// Separate passes enforce the GM lifetime even when views alias U. Optional
// floatPlanes receives [valid,planes,256] before the final FP16 publication.
inline void run(const Command& cmd, Bank bank, Bank bank3, Views v, Math mode, float* floatPlanes = nullptr)
{
    u32 padded = cmd.padded();
    bool gdn = cmd.layer % 4 != 3;
    const bool aw4 = cmd.aw4Attn();
    const u64 ch = attnChunkBytes(aw4);
    u32 planes = gdn ? 48 : 36;
    if (cmd.layer == 1) {
        auto weights = bank3.atTrunk(pleTrunkOffset(aw4), 160 * w8 + 7 * 32768);
        for (u32 m = 0; m < cmd.valid; ++m)
            pleRowRef(cmd.start + m, v.h + m * 8192, v.embeddings + m * 2048, weights, v.ring, mode);
    }
    for (u32 m = 0; m < cmd.valid; ++m)
        hcRow(cmd, m, bank, v, mode);
    for (u32 m = cmd.valid; m < padded; ++m) {
        if (cmd.layer <= 1 || cmd.flags)
            v.norm.store(m, nullptr, 0);
        memset(v.injection + 4 * m, 0, 16);
        v.sc2[m] = 0;
        if (gdn) {
            memset(v.ba + 64 * m, 0, 256);
            v.norm.rx[m] = 0;
        }
        for (u32 k = 0; k < 2048; ++k)
            v.a2[maleoon::nz(m, k)] = 0;
    }
    for (u32 m = 0; m < cmd.valid; ++m) {
        int8_t q[2048];
        float y[256];
        for (u32 k = 0; k < 2048; ++k)
            q[k] = v.a2[maleoon::nz(m, k)];
        for (u32 p = 0; p < planes; ++p) {
            const uint8_t* wp = bank.at(planeBase(cmd.layer, p, aw4), 2u * ch);
            if (aw4)
                planeAw4(wp, q, v.sc2[m], y, mode);
            else
                plane(wp, q, v.sc2[m], y, mode);
            if (floatPlanes)
                memcpy(floatPlanes + (m * planes + p) * 256, y, sizeof(y));
            for (u32 j = 0; j < 256; ++j)
                v.ap[apOffset(gdn, p, m, j).n / 2] = Half(halfRound(y[j]));
        }
    }
    for (u32 p = 0; p < planes; ++p)
        if (padded > cmd.valid)
            memset(v.ap + apOffset(gdn, p, cmd.valid, 0).n / 2, 0, (padded - cmd.valid) * 512);
}
// Independent model-order reference for the post-FFN boundary.
inline void residual(u32 layer, u32 valid, float* h, const float* block, const float* inj, const float* nextNorm,
                     maleoon::Staging dst)
{
    require(layer < 40 && valid && valid <= 4096);
    for (u32 m = 0; m < valid; ++m) {
        float x[8192];
        for (u32 k = 0; k < 8192; ++k) {
            float& y = h[m * 8192 + k];
            y = finite(y + product(inj[m * 4 + k / 2048], block[m * 2048 + k % 2048]));
        }
        if (!layer || layer == 39)
            continue;
        require(nextNorm);
        for (u32 s = 0; s < 4; ++s)
            rn(h + m * 8192 + 2048 * s, reinterpret_cast<const uint8_t*>(nextNorm + s * 2048), x + s * 2048,
               Math::FP32);
        dst.store(m, x, peak(x, 8192));
    }
    if (layer && layer != 39)
        for (u32 m = valid; m < ((valid + 127) & ~127u); ++m)
            dst.store(m, nullptr, 0);
}
} // namespace pf70::hc
