#pragma once
// Test/canary code only. Never included by a device TU or an executor.
#include "pf70_private_abi.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace pf70::oracle {
using Half = _Float16;
static_assert(sizeof(Half) == 2);
constexpr unsigned M = 64, D = 128;

// This allocator belongs to the process/session owner, never the model's
// reset domain. Production seeds must be reserved before launching a run.
struct DispatchIds {
    u32 generation = 0, nonce = 0;
    void cold()
    {
        require(generation < UINT32_MAX);
        ++generation;
    }
    u32 next()
    {
        require(generation && nonce < UINT32_MAX);
        return ++nonce;
    }
};
struct Command {
    u32 magic = 0x33444650, origin, valid, layer, slots, generation = 0, nonce = 0, reserved[9]{};
    explicit Command(u32 pattern) : magic(0x33495350), origin(0), valid(128), layer(pattern), slots(2561 * KiB)
    {
        require(pattern < 2);
    }
    void bind(DispatchIds& ids)
    {
        require(!nonce && !generation);
        nonce = ids.next();
        generation = ids.generation;
    }
    Command(Board board, u32 start, u32 count, u32 physical, u32 capacitySlots, bool w3Offload = false,
            bool kv4Mode = false)
        : origin(start), valid(count), layer(physical), slots(capacitySlots)
    {
        const u32 maxPos = kv4Mode ? 262136u : (maxCtx - 8u);
        require(capacityFor(board, slots, w3Offload) && layer < 40 && layer % 4 != 3 && origin % M == 0 && valid &&
                valid <= 4096 && origin <= maxPos - valid);
    }
};
// Exactly two disjoint physical cache lines following either result payload.
struct alignas(64) Telemetry {
    u32 record[16], calls[16];
    void prepare(const Command& cmd, u32 k)
    {
        require(cmd.generation && cmd.nonce && k < UINT32_MAX);
        for (auto c : calls)
            require(c == k);
        std::fill_n(record, 16, ~cmd.nonce);
    }
    void checkPoison(const Command& cmd) const
    {
        for (auto x : record)
            require(x == ~cmd.nonce);
    }
    uint64_t clock(unsigned i) const { return uint64_t(record[i]) | (uint64_t(record[i + 1]) << 32); }
    uint64_t check(const Command& cmd, u32 k, uint64_t wallNs) const
    {
        require(wallNs && wallNs <= 320000000 && cmd.generation && cmd.nonce && k < UINT32_MAX);
        const u32 header[] = {
            13, cmd.generation, cmd.nonce, cmd.layer, cmd.origin, cmd.valid, (cmd.valid + 127) & ~127u, cmd.slots};
        require(!memcmp(record, header, sizeof(header)) && !record[14] && !record[15]);
        for (auto c : calls)
            require(c == k + 1);
        auto begin = clock(8), end = clock(10), elapsed = clock(12);
        require(end > begin && end - begin == elapsed && elapsed <= 321 * 6400 &&
                (elapsed + 1) * 1000000 <= (wallNs + 500000) * 6400);
        return elapsed;
    }
};
static_assert(sizeof(Telemetry) == 128 && offsetof(Telemetry, calls) == 64);
struct Completion {
    float error[64];
    u32 ticks[4][8];
    // Initialize the whole record to poison before launch. Inspect only after
    // device completion and CPU acquire. Failure invalidates all provisional
    // writes; the caller must discard the generation, never retry it.
    void check(bool completed, bool visible) const
    {
        require(completed && visible, Error::Visibility);
        for (float x : error)
            require(x == 0.f);
        for (const auto& stage : ticks) {
            require(stage[0] && stage[0] <= 400 * 6400);
            for (u32 value : stage)
                require(value == stage[0]);
        }
    }
};
static_assert(sizeof(Command) == 64 && sizeof(Completion) == 384);

template <class T>
inline T finite(T x)
{
    require(std::isfinite(x));
    return x;
}
inline float h(float x) { return finite(float(Half(x))); }
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-std::clamp(finite(x), -40.f, 40.f))); }
inline float decay(float x)
{
    require(x >= -1048576.f && x <= 0.f);
    return x;
}
inline float step(float ba, float bias, float ssm)
{
    float x = finite(ba + bias);
    const float y = std::exp(-std::abs(x)), sum = 1.f + y, delta = sum - 1.f;
    const float correction = delta == 0 ? y : std::log(sum) * (y / delta);
    return decay(ssm * (std::max(0.f, x) + correction));
}
inline float exponent(float x) { return x < -87.33654475f ? 0.f : std::exp(x); }

// Independent enumeration in wire order. No state addressing via the kernel's packer.
template <class Visit>
void znAddresses(Visit visit)
{
    unsigned i = 0;
    for (unsigned hv = 0; hv < 32; ++hv)
        for (unsigned kb = 0; kb < 8; ++kb)
            for (unsigned vb = 0; vb < 8; ++vb)
                for (unsigned vi = 0; vi < 16; ++vi)
                    for (unsigned ki = 0; ki < 16; ++ki)
                        visit(i++, hv, 16 * kb + ki, 16 * vb + vi);
}
inline unsigned nz(unsigned row, unsigned channel)
{
    require(row < 4096 && channel < 8192);
    return ((channel / 512 * 32 + row / 128) * 16 + channel % 512 / 32) * 4096 + row % 128 * 32 + channel % 32;
}
inline int8_t rne(float x)
{
    x = std::clamp(finite(x), -127.f, 127.f);
    int below = int(std::floor(x));
    float delta = x - below;
    return int8_t(below + (delta > .5f || (delta == .5f && (below & 1))));
}
inline float quantize(const float* row, int8_t* gm, unsigned m)
{
    float peak = 1.e-6f;
    for (unsigned k = 0; k < 4096; ++k)
        peak = std::max(peak, std::abs(finite(row[k])));
    float scale = peak / 127.f;
    for (unsigned k = 0; k < 4096; ++k)
        gm[nz(m, k)] = rne(row[k] / scale);
    return scale;
}
// One scalar output of the independent packed-weight oracle. bank points at the
// first chunk of the N256 tile; rowScale is applied only after the group sum.
template <unsigned G>
float projection(const uint8_t* bank, const int8_t* gm, unsigned m, unsigned n, unsigned groups, float rowScale)
{
    static_assert(G == 128 || G == 256);
    require(n < 256 && groups && groups <= 8192 / G && finite(rowScale) > 0);
    constexpr unsigned per = G == 128 ? 8 : 2;
    float acc = 0;
    for (unsigned g = 0; g < groups; ++g) {
        auto chunk = bank + (g / per) * (G == 128 ? sym4 : w8);
        auto base = chunk + (g % per) * (G == 128 ? 16384 : 65536);
        int dot = 0;
        for (unsigned k = 0; k < G; ++k) {
            int weight;
            if constexpr (G == 128) {
                unsigned b = base[(k / 64 * 256 + n) * 32 + k % 64 / 2];
                weight = int(((b >> ((k & 1) * 4)) & 15) ^ 8) - 8;
            } else {
                weight = int8_t(base[(k / 32 * 256 + n) * 32 + k % 32]);
            }
            dot += gm[nz(m, g * G + k)] * weight;
        }
        Half scale;
        memcpy(&scale, chunk + 131072 + (g % per) * 512 + n * 2, 2);
        acc += h(dot / 512.f) * float(scale);
    }
    return finite(acc * rowScale);
}
// FlexAda AW4_B128 (139,264 B/ch, unscaled 1.0 * m_eff FP16 at [135168..139264)) oracle.
inline float projectionAw4(const uint8_t* bank, const int8_t* gm, unsigned m, unsigned n, unsigned groups,
                           float rowScale)
{
    require(n < 256 && groups && groups <= 8192 / 128 && finite(rowScale) > 0);
    float acc = 0.f;
    for (unsigned g = 0; g < groups; ++g) {
        auto chunk = bank + (g / 8) * kW4Aw4ChunkBytes;
        auto base = chunk + (g % 8) * 16384;
        int dot = 0, gsum = 0;
        for (unsigned k = 0; k < 128; ++k) {
            unsigned b = base[(k / 64 * 256 + n) * 32 + k % 64 / 2];
            int weight = int(((b >> ((k & 1) * 4)) & 15) ^ 8) - 8;
            int qx = int(gm[nz(m, g * 128 + k)]);
            dot += qx * weight;
            gsum += qx;
        }
        Half scale, mn;
        memcpy(&scale, chunk + 131072 + (g % 8) * 512 + n * 2, 2);
        memcpy(&mn, chunk + 135168 + (g % 8) * 512 + n * 2, 2);
        acc += h(dot / 512.f) * float(scale) + float(gsum) * float(mn);
    }
    return finite(acc * rowScale);
}
// Rev 13 Anchor-0 wire order: 15 Cube, 3 fast, 6 slow, 2 GM, 5 SRAM
// (two trials each), 19 maxima over 64 single edges, whole kernel. The
// eight copies in each record are a publication guard, not eight trials.
struct AnchorTiming {
    static constexpr unsigned offset = 512 * KiB;
    u32 ticks[82][8];
    void validate(double wallMs) const
    {
        require(finite(wallMs) > 0 && wallMs <= 320);
        u32 minimum = 0;
        for (unsigned i = 0; i < 82; ++i) {
            const auto t = ticks[i][0];
            if (i < 81)
                minimum += t;
            require(t <= 320 * 6400 && (t || (i >= 62 && i < 81)));
            for (auto lane : ticks[i])
                require(lane == t);
        }
        // All brackets are disjoint; even the sum of the 19 maxima
        // plus the other intervals must fit inside the kernel clock.
        require(minimum <= ticks[81][0] && ticks[81][0] <= wallMs * 6400 + 1);
    }
    double upperMs(unsigned i) const
    {
        require(i < 81);
        return (double(ticks[i][0]) + 1) / 6400.;
    }
    bool certified(double wallMs) const
    {
        validate(wallMs);
        for (unsigned i = 0; i < 62; ++i) {
            const unsigned work = i < 30 ? (i / 2 == 2 ? 34603008 : 33554432) :
                                  i < 36 ? 4194304 :
                                  i < 52 ? 1048576 :
                                  i < 60 ? 2097152 :
                                           262144;
            const double perMs = i < 30 ? 5.e8 : i < 36 ? 8.e6 : i < 48 ? .8e6 : i < 52 ? 2.5e6 : 16.e6;
            if (work < upperMs(i) * perMs)
                return false;
        }
        for (unsigned i = 62; i < 81; ++i)
            if (upperMs(i) > .001)
                return false;
        return wallMs - ticks[81][0] / 6400. <= 25.;
    }
};
static_assert(sizeof(AnchorTiming) == 82 * 32);
// Exact synthetic image for pf70_isa_probes. All sums are dyadic and
// representable, every scaled row has peak 127 and the gaps stay poisoned. Vary
// the pass to distinguish all state addresses despite a 16-bit payload.
struct ProbeImage {
    static constexpr unsigned bytes = 2561 * KiB;
    std::vector<uint8_t> input = std::vector<uint8_t>(2 * MiB);
    std::vector<uint8_t> expected = std::vector<uint8_t>(bytes, 0xa5);
    template <class T>
    static void put(std::vector<uint8_t>& buf, unsigned off, T value)
    {
        require(fits(off, sizeof(T), buf.size()));
        memcpy(buf.data() + off, &value, sizeof(T));
    }
    explicit ProbeImage(unsigned pass)
    {
        require(pass < 2);
        auto codes = reinterpret_cast<int8_t*>(expected.data());
        float scale[128];
        for (unsigned m = 0; m < 128; ++m) {
            scale[m] = pass ? float(1u << (m % 4)) * .25f : 1.f;
            put(expected, 112 * KiB + 4 * m, scale[m]);
            for (unsigned band = 0; band < 4; ++band) {
                unsigned tile = m / 64 * 4 + band, row = m % 64;
                float sum = 0;
                for (unsigned c = 0; c < 128; ++c) {
                    int id = (m * 31 + band * 37 + c + pass * 127) % 254;
                    float x = (c == 127 ? 127.f : id - 126.5f) * scale[m];
                    put(input, (tile * 8192 + row * 128 + c) * 4, x);
                    codes[nz(m, band * 128 + c)] = rne(x / scale[m]);
                    sum += x * x;
                }
                unsigned at = (64 + tile * 6) * KiB;
                put(expected, at + 4 * row, sum);
                put(expected, at + 256 + 4 * row, 127.f * scale[m]);
                for (unsigned lane = 0; lane < 8; ++lane) {
                    put(expected, at + 512 + 4 * (row * 8 + lane), sum);
                    put(expected, at + 2560 + 4 * (row * 8 + lane), 127.f * scale[m]);
                }
            }
        }
        for (bool wide : {false, true}) {
            unsigned base = (wide ? 388 : 256) * KiB;
            for (unsigned i = 0; i < 131072; ++i)
                input[base + i] = uint8_t((i * 113 + (i >> 5) * 41 + (i >> 13) * 7 + pass) * 17);
            for (unsigned j = 0; j < (wide ? 512u : 2048u); ++j)
                put(input, base + 131072 + 2 * j, Half((1 + (j * 71 + j / 256) % 15) / 16.f));
            unsigned out = (wide ? 320 : 128) * KiB;
            for (unsigned m = 0; m < 128; ++m)
                for (unsigned n = 0; n < 256; ++n) {
                    float value = wide ? projection<256>(input.data() + base, codes, m, n, 2, scale[m]) :
                                         projection<128>(input.data() + base, codes, m, n, 4, scale[m]);
                    put(expected, out + 4 * (m * 256 + n), value);
                    put(expected, out + 128 * KiB + 2 * (m * 256 + n), Half(value));
                }
        }
        znAddresses([&](unsigned off, unsigned hv, unsigned k, unsigned v) {
            unsigned linear = (hv * 128 + k) * 128 + v;
            Half x = Half(int(pass ? linear / 1024 : linear % 1024) - 512);
            put(input, MiB + 2 * linear, x);
            put(expected, MiB + 2 * off, x);
        });
        unsigned cursor = 2 * MiB;
        for (unsigned i = 0; i < 4; ++i) {
            unsigned size = 32768u << i;
            memcpy(expected.data() + cursor, expected.data() + MiB + i * 262144, size);
            cursor += size + KiB;
        }
        memset(expected.data() + 2560 * KiB, 0, 256);
    }
    // Check all nine regions, including poison on both sides of the
    // timestamp records. Never use the device itself as the clock oracle.
    AnchorTiming verify(const uint8_t* result, size_t size, double wallMs) const
    {
        require(result && size == bytes);
        AnchorTiming timing;
        memcpy(&timing, result + AnchorTiming::offset, sizeof(timing));
        timing.validate(wallMs);
        unsigned start = 0;
        for (unsigned end : {64u, 112u, 128u, 320u, 512u, 1024u, 2048u, 2560u, 2561u}) {
            if (start == AnchorTiming::offset)
                start += sizeof(timing);
            require(!memcmp(result + start, expected.data() + start, end * KiB - start));
            start = end * KiB;
        }
        return timing;
    }
};
inline void residual(float* master, const float* inj, const float* ao)
{
    for (unsigned s = 0; s < 4; ++s)
        for (unsigned c = 0; c < 2048; ++c)
            master[s * 2048 + c] = finite(master[s * 2048 + c] + inj[s] * ao[c]);
}

// A single AP plane, in place. The caller passes the full layer ring (8192 pitch).
inline void convolve(Half* plane, float* ring, const float* weights, unsigned p, unsigned start, unsigned valid)
{
    require(p < 32 && valid && valid <= 4096 && start <= maxCtx - valid);
    for (unsigned t = 0; t < valid; ++t) {
        unsigned pos = start + t;
        for (unsigned band = 0; band < 2; ++band) {
            float lanes[8]{}, value[D];
            for (unsigned c = 0; c < D; ++c) {
                unsigned col = band * D + c, k = p * 256 + col;
                float raw = float(plane[t * 256 + col]);
                float sum = 0;
                for (unsigned j = 0; j < 4; ++j) {
                    float x = j == 3 ? raw : pos < 3 - j ? 0.f : ring[((pos + j) % 3) * 8192 + k];
                    sum += x * weights[j * 8192 + k];
                }
                ring[(pos % 3) * 8192 + k] = raw;
                value[c] = sum * sigmoid(sum);
                lanes[c % 8] += value[c] * value[c];
            }
            float norm = 1.f;
            if (p < 16) {
                for (unsigned width : {4u, 2u, 1u})
                    for (unsigned j = 0; j < width; ++j)
                        lanes[j] += lanes[j + width];
                norm = std::sqrt(finite(lanes[0]) + 1.e-6f) * (p < 8 ? std::sqrt(128.f) : 1.f);
            }
            const float inv = 1.f / norm;
            for (unsigned c = 0; c < D; ++c)
                plane[t * 256 + band * D + c] = Half(h(value[c] * inv));
        }
    }
}
inline void gated(float* out, const float* core, const float* norm, const Half* z)
{
    float lanes[8]{};
    for (unsigned i = 0; i < D; ++i)
        lanes[i % 8] += core[i] * core[i];
    for (unsigned width : {4u, 2u, 1u})
        for (unsigned j = 0; j < width; ++j)
            lanes[j] += lanes[j + width];
    float inv = 1.f / std::sqrt(finite(lanes[0]) / D + 1.e-6f);
    for (unsigned i = 0; i < D; ++i)
        out[i] = finite(core[i] * inv * norm[i] * sigmoid(float(z[i])));
}

template <unsigned R, unsigned C, class T = float>
struct Matrix {
    std::vector<T> data = std::vector<T>(R * C);
    T* operator[](unsigned i) { return data.data() + i * C; }
    const T* operator[](unsigned i) const { return data.data() + i * C; }
};
using Tile = Matrix<M, D>;
using Square = Matrix<M, M>;
using State = Matrix<D, D>;
struct Panel {
    Tile q, k, v;
    float a[M]{}, beta[M]{};
};
struct Intervals {
    Square e;
    float d[M]{};
};
inline Intervals intervals(const float* a, unsigned count)
{
    require(count && count <= M);
    Intervals t;
    for (unsigned i = 0; i < count; ++i) {
        t.d[i] = decay(a[i]);
        std::fill_n(t.e[i], i, t.d[i]);
    }
    // Descending traversal on CPU reads only the previous stage.
    for (unsigned r = 1; r < M; r *= 2) {
        for (unsigned i = count; i-- > r;) {
            t.d[i] += t.d[i - r];
            for (unsigned j = 0; j < i - r; ++j)
                t.e[i][j] += t.e[i - r][j];
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        t.d[i] = exponent(t.d[i]);
        for (unsigned j = 0; j <= i; ++j)
            t.e[i][j] = exponent(t.e[i][j]);
    }
    return t;
}
// Tier 2: each issue has an independent half L0C. Do not scale each row,
// round unscaled inputs or restore before rounding the completed dot.
template <unsigned R, unsigned C>
float scaleOperand(Matrix<R, C>& x)
{
    float peak = 1.e-6f;
    for (float f : x.data)
        peak = std::max(peak, std::abs(finite(f)));
    const float r = peak / 16.f, inverse = 1.f / r;
    for (float& f : x.data)
        f = h(std::clamp(f * inverse, -16.f, 16.f));
    return r;
}
template <unsigned K, unsigned N>
Matrix<M, N> product(Matrix<M, K> a, Matrix<K, N> b)
{
    static_assert((K == 64 || K == 128) && K * 16 * 16 < 65504);
    const float ra = scaleOperand(a), rb = scaleOperand(b), restore = finite(ra * rb);
    Matrix<M, N> out;
    for (unsigned i = 0; i < M; ++i)
        for (unsigned k = 0; k < K; ++k) {
            float v = a[i][k];
            for (unsigned j = 0; j < N; ++j)
                out[i][j] += v * b[k][j];
        }
    for (float& f : out.data)
        f = finite(h(f) * restore);
    return out;
}
// Only the two off-diagonal products cross a precision boundary at size >= 8.
inline Square schur(const Square& lower)
{
    Square r, tmp;
    for (unsigned i = 0; i < M; ++i)
        r[i][i] = 1;
    for (unsigned b = 1; b < M; b *= 2) {
        if (b >= 8) {
            Square diag, off;
            for (unsigned i = 0; i < M; ++i)
                for (unsigned j = 0; j < M; ++j) {
                    if ((i ^ j) < b)
                        diag[i][j] = r[i][j];
                    else if ((i ^ j) < 2 * b)
                        off[i][j] = lower[i][j];
                }
            auto cross = product(product(diag, off), diag);
            for (unsigned i = 0; i < M * M; ++i)
                r.data[i] = finite(r.data[i] - cross.data[i]);
            continue;
        }
        for (unsigned lo = 0; lo < M; lo += 2 * b) {
            unsigned hi = lo + b;
            for (unsigned i = hi; i < hi + b; ++i)
                for (unsigned j = lo; j < hi; ++j) {
                    float s = 0;
                    for (unsigned k = hi; k < hi + b; ++k)
                        s += r[i][k] * lower[k][j];
                    tmp[i][j] = s;
                }
            for (unsigned i = hi; i < hi + b; ++i)
                for (unsigned j = lo; j < hi; ++j) {
                    float s = 0;
                    for (unsigned k = lo; k < hi; ++k)
                        s += tmp[i][k] * r[k][j];
                    r[i][j] = -s;
                }
        }
    }
    return r;
}
template <unsigned R, unsigned C>
Matrix<R, C> rounded(Matrix<R, C> x)
{
    for (float& f : x.data)
        f = h(f);
    return x;
}
// Mixed-precision CPU comparison only. All inputs except a/beta have already
// crossed the AP/conv FP16 boundary. Never inspect a poisoned tail.
inline Tile wy(const Panel& x, unsigned count, State& state)
{
    auto e = intervals(x.a, count);
    Square lower, masked;
    Tile q, k, bk, bv;
    Matrix<D, M> kt;
    for (unsigned i = 0; i < count; ++i) {
        require(x.beta[i] >= 0 && x.beta[i] <= 1);
        for (unsigned c = 0; c < D; ++c) {
            q[i][c] = h(x.q[i][c]);
            kt[c][i] = k[i][c] = h(x.k[i][c]);
            bk[i][c] = x.beta[i] * e.d[i] * k[i][c];
            bv[i][c] = x.beta[i] * h(x.v[i][c]);
        }
    }
    auto kk = product(k, kt), qk = product(q, kt);
    for (unsigned i = 0; i < count; ++i)
        for (unsigned j = 0; j <= i; ++j) {
            if (i != j)
                lower[i][j] = x.beta[i] * e.e[i][j] * kk[i][j];
            masked[i][j] = qk[i][j] * e.e[i][j];
        }
    auto r = schur(lower);
    auto w = rounded(product(r, bk)), u = rounded(product(r, bv));
    auto old = rounded(state);
    auto ws = product(w, old), qs = product(q, old);
    Tile eff, weighted;
    for (unsigned i = 0; i < count; ++i)
        for (unsigned c = 0; c < D; ++c) {
            float diff = u[i][c] - ws[i][c];
            eff[i][c] = diff;
            weighted[i][c] = e.e[count - 1][i] * diff;
        }
    auto out = product(masked, eff);
    for (unsigned i = 0; i < count; ++i)
        for (unsigned c = 0; c < D; ++c)
            out[i][c] = finite(out[i][c] + e.d[i] * qs[i][c]);
    // K^T is two physical M64 issues; the maxima need not agree.
    for (unsigned side : {0u, 1u}) {
        Square block;
        std::copy_n(kt.data.begin() + side * M * M, M * M, block.data.begin());
        auto next = product(block, weighted);
        for (unsigned i = 0; i < M * D; ++i) {
            const unsigned off = side * M * D + i;
            state.data[off] = h(next.data[i] + e.d[count - 1] * old.data[off]);
        }
    }
    return out;
}

// Independent direct rank-one recurrence. No WY matrices, log prefixes, half
// updates, block solves or shared dot-product implementation.
using ExactState = Matrix<D, D, double>;
template <class T>
Matrix<M, D, T> sequential(const Panel& x, unsigned count, Matrix<D, D, T>& state)
{
    require(count && count <= M);
    Matrix<M, D, T> out;
    for (unsigned t = 0; t < count; ++t) {
        require(x.beta[t] >= 0 && x.beta[t] <= 1);
        T factor = std::exp(T(decay(x.a[t])));
        T pred[D]{};
        for (unsigned k = 0; k < D; ++k)
            for (unsigned v = 0; v < D; ++v) {
                state[k][v] *= factor;
                pred[v] += x.k[t][k] * state[k][v];
            }
        for (unsigned k = 0; k < D; ++k)
            for (unsigned v = 0; v < D; ++v) {
                state[k][v] += T(x.beta[t]) * x.k[t][k] * (x.v[t][v] - pred[v]);
                out[t][v] += x.q[t][k] * state[k][v];
            }
        for (unsigned v = 0; v < D; ++v)
            finite(out[t][v]);
    }
    return out;
}
struct ErrorStats {
    double peak = 0, maxAbs = 0, maxRel = 0, square = 0, refSquare = 0, testSquare = 0, dot = 0;
    unsigned n = 0;
    bool tier2 = true;
    void add(double test, double ref, bool stateHalf = false)
    {
        double e = std::abs(finite(test) - finite(ref));
        peak = std::max(peak, std::abs(ref));
        maxAbs = std::max(maxAbs, e);
        if (ref)
            maxRel = std::max(maxRel, e / std::abs(ref));
        square += e * e;
        refSquare += ref * ref;
        testSquare += test * test;
        dot += test * ref;
        ++n;
        tier2 &= e <= (stateHalf ? .002 + .005 * std::abs(ref) : .0002 + .002 * std::abs(ref));
    }
    double rms() const
    {
        require(n);
        return std::sqrt(square / n);
    }
    double cosine() const
    {
        require(n);
        if (!testSquare || !refSquare)
            return testSquare == refSquare ? 1 : 0;
        return dot / std::sqrt(testSquare * refSquare);
    }
    bool recurrenceOk() const { return n && maxAbs <= .01 + .02 * peak && square <= .0001 * std::max(1., refSquare); }
};
} // namespace pf70::oracle
