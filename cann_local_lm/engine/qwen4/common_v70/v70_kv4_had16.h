#pragma once
// Shared KirinX90 v70 256K KV4 Codec (Issue #15 + #12):
//   - tok_kv4_46_had16 (FP16-Scale, 5.00 bpw, 160 B/head-tok for D=256, 80 B/head-tok for D=128)
//   - Normalized Sylvester Walsh-Hadamard H16 (exact involutory orthogonal butterfly, +-0.25)
//   - Four-Over-Six (4/6) adaptive block scaling with FP16 step_half = fp16(0.5 * amax_b / cap)
//   - Branchless dav-l300-isomorphic decoder E2M1_x2(m) = max(m, 2m-4, 4m-16)
//   - ARM64 NEON vqtbl2q_u8 Phase-A batch decompressor (Zero-Inverse-Had16 & spatial modes)
//   - kblk_i8 (132 B/block = 128 int8_t + 1 float scale) for 256K Sparse QSA block indexing
//   - constexpr Budget256K memory verifier for 19 GiB full-resident & 11 GiB offload
//
// Strictly isolated common header: zero cross-side dependencies, zero device attributes, zero getenv.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace v70kv4 {

inline constexpr uint64_t kKiB = 1024ULL;
inline constexpr uint64_t kMiB = 1024ULL * kKiB;
inline constexpr uint64_t kGiB = 1024ULL * kMiB;

inline constexpr uint32_t kCtx256K = 262144u;
inline constexpr uint32_t kBlockDim = 16u;
inline constexpr uint32_t kQsaHeadDim = 256u;
inline constexpr uint32_t kQsaBlocks = kQsaHeadDim / kBlockDim; // 16
inline constexpr uint32_t kQsaLayers = 10u;
inline constexpr uint32_t kQsaKvHeads = 2u;
inline constexpr uint32_t kDraftHeadDim = 128u;
inline constexpr uint32_t kDraftBlocks = kDraftHeadDim / kBlockDim; // 8
inline constexpr uint32_t kDraftLayers = 5u;
inline constexpr uint32_t kDraftKvHeads = 2u;
inline constexpr uint32_t kKBlkTokens = 4u;
inline constexpr uint32_t kKBlkDim = 128u;
inline constexpr uint32_t kKBlkCount256K = kCtx256K / kKBlkTokens; // 65536

// ============================================================================
// 1. IEEE-754 FP16 <-> FP32 Conversion Helpers (ARM64 hardware + scalar RNE)
// ============================================================================
inline float f16ToF32(uint16_t h) noexcept
{
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 x;
    std::memcpy(&x, &h, 2);
    return static_cast<float>(x);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x400u) == 0u) {
                m <<= 1u;
                --e;
            }
            bits = sign | (e << 23u) | ((m & 0x3FFu) << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
#endif
}

inline uint16_t f32ToF16(float f) noexcept
{
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    const __fp16 x = static_cast<__fp16>(f);
    uint16_t h = 0u;
    std::memcpy(&h, &x, 2);
    return h;
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t expRaw = (bits >> 23u) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (expRaw == 255u) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int exp = static_cast<int>(expRaw) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10)
            return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t roundBit = 1u << (shift - 1u);
        const uint32_t rounded = (mant + (roundBit - 1u) + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t rounded = mant + 0x0FFFu + ((mant >> 13u) & 1u);
    if (rounded & 0x800000u) {
        if (exp + 1 >= 31)
            return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10u));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (rounded >> 13u));
#endif
}

// ============================================================================
// 2. Normalized Sylvester Walsh-Hadamard H16 (+-0.25, H16 = H16^T = H16^-1)
// ============================================================================
inline constexpr float had16MatrixEntry(uint32_t r, uint32_t c) noexcept
{
    uint32_t v = (r & 15u) & (c & 15u);
    uint32_t parity = 0u;
    while (v != 0u) {
        parity ^= (v & 1u);
        v >>= 1u;
    }
    return parity ? -0.25f : 0.25f;
}

inline void had16InPlaceScalar(float x[16]) noexcept
{
    // Stage 1: stride 1
    for (uint32_t i = 0u; i < 16u; i += 2u) {
        const float a = x[i];
        const float b = x[i + 1u];
        x[i] = a + b;
        x[i + 1u] = a - b;
    }
    // Stage 2: stride 2
    for (uint32_t i = 0u; i < 16u; i += 4u) {
        const float a0 = x[i], b0 = x[i + 2u];
        const float a1 = x[i + 1u], b1 = x[i + 3u];
        x[i] = a0 + b0;
        x[i + 2u] = a0 - b0;
        x[i + 1u] = a1 + b1;
        x[i + 3u] = a1 - b1;
    }
    // Stage 3: stride 4
    for (uint32_t i = 0u; i < 16u; i += 8u) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float a = x[i + j];
            const float b = x[i + j + 4u];
            x[i + j] = a + b;
            x[i + j + 4u] = a - b;
        }
    }
    // Stage 4: stride 8 + 1/sqrt(16) = 0.25 normalization
    for (uint32_t j = 0u; j < 8u; ++j) {
        const float a = x[j];
        const float b = x[j + 8u];
        x[j] = 0.25f * (a + b);
        x[j + 8u] = 0.25f * (a - b);
    }
}

inline void had16InPlace(float x[16]) noexcept
{
#if defined(__aarch64__)
    // Exact same arithmetic order as had16InPlaceScalar (100% bit-identical).
    float32x4_t v0 = vld1q_f32(x + 0u);
    float32x4_t v1 = vld1q_f32(x + 4u);
    float32x4_t v2 = vld1q_f32(x + 8u);
    float32x4_t v3 = vld1q_f32(x + 12u);

    // Stage 1: stride 1
    {
        const float32x4_t a01 = vuzp1q_f32(v0, v1);
        const float32x4_t b01 = vuzp2q_f32(v0, v1);
        const float32x4_t s01 = vaddq_f32(a01, b01);
        const float32x4_t d01 = vsubq_f32(a01, b01);
        v0 = vzip1q_f32(s01, d01);
        v1 = vzip2q_f32(s01, d01);

        const float32x4_t a23 = vuzp1q_f32(v2, v3);
        const float32x4_t b23 = vuzp2q_f32(v2, v3);
        const float32x4_t s23 = vaddq_f32(a23, b23);
        const float32x4_t d23 = vsubq_f32(a23, b23);
        v2 = vzip1q_f32(s23, d23);
        v3 = vzip2q_f32(s23, d23);
    }
    // Stage 2: stride 2
    {
        const float32x4_t p0 = vcombine_f32(vget_low_f32(v0), vget_low_f32(v1));
        const float32x4_t p1 = vcombine_f32(vget_high_f32(v0), vget_high_f32(v1));
        const float32x4_t s0 = vaddq_f32(p0, p1);
        const float32x4_t d0 = vsubq_f32(p0, p1);
        v0 = vcombine_f32(vget_low_f32(s0), vget_low_f32(d0));
        v1 = vcombine_f32(vget_high_f32(s0), vget_high_f32(d0));

        const float32x4_t p2 = vcombine_f32(vget_low_f32(v2), vget_low_f32(v3));
        const float32x4_t p3 = vcombine_f32(vget_high_f32(v2), vget_high_f32(v3));
        const float32x4_t s2 = vaddq_f32(p2, p3);
        const float32x4_t d2 = vsubq_f32(p2, p3);
        v2 = vcombine_f32(vget_low_f32(s2), vget_low_f32(d2));
        v3 = vcombine_f32(vget_high_f32(s2), vget_high_f32(d2));
    }
    // Stage 3: stride 4
    const float32x4_t t0 = vaddq_f32(v0, v1);
    const float32x4_t t1 = vsubq_f32(v0, v1);
    const float32x4_t t2 = vaddq_f32(v2, v3);
    const float32x4_t t3 = vsubq_f32(v2, v3);
    // Stage 4: stride 8 + scale by 0.25f
    const float32x4_t quarter = vdupq_n_f32(0.25f);
    vst1q_f32(x + 0u, vmulq_f32(vaddq_f32(t0, t2), quarter));
    vst1q_f32(x + 4u, vmulq_f32(vaddq_f32(t1, t3), quarter));
    vst1q_f32(x + 8u, vmulq_f32(vsubq_f32(t0, t2), quarter));
    vst1q_f32(x + 12u, vmulq_f32(vsubq_f32(t1, t3), quarter));
#else
    had16InPlaceScalar(x);
#endif
}

inline void had16(const float in[16], float out[16]) noexcept
{
    if (out != in)
        std::memcpy(out, in, 16u * sizeof(float));
    had16InPlace(out);
}

inline void had16BlocksInPlace(float* x, uint32_t dim) noexcept
{
    for (uint32_t off = 0u; off + 16u <= dim; off += 16u) {
        had16InPlace(x + off);
    }
}

inline void had16Blocks(const float* in, float* out, uint32_t dim) noexcept
{
    if (out != in)
        std::memcpy(out, in, static_cast<size_t>(dim) * sizeof(float));
    had16BlocksInPlace(out, dim);
}

// ============================================================================
// 3. E2M1 Codebook, Ties-to-Even Quantizer & Branchless dav-l300 Decoder
// ============================================================================
inline constexpr float kE2M1Lut8[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline constexpr float kE2M1X2Lut16[16] = {0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
                                           -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

// Exact IEEE-754 FP16 bit encodings of kE2M1X2Lut16[0..15] for NEON vqtbl2q_u8.
inline constexpr uint16_t kE2M1X2Lut16F16[16] = {0x0000u, 0x3C00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
                                                 0x4800u, 0x4A00u, 0x8000u, 0xBC00u, 0xC000u, 0xC200u,
                                                 0xC400u, 0xC600u, 0xC800u, 0xCA00u};

// Branchless dav-l300-isomorphic magnitude formula:
//   E2M1_x2(m) = max(m, 2*m - 4, 4*m - 16) -> exact [0, 1, 2, 3, 4, 6, 8, 12] for m in 0..7.
inline constexpr int32_t e2m1X2MagBranchless(uint32_t m3) noexcept
{
    const int32_t m = static_cast<int32_t>(m3 & 7u);
    const int32_t a = 2 * m - 4;
    const int32_t b = 4 * m - 16;
    const int32_t ab = (a > b) ? a : b;
    return (m > ab) ? m : ab;
}

static_assert(e2m1X2MagBranchless(0) == 0 && e2m1X2MagBranchless(1) == 1 && e2m1X2MagBranchless(2) == 2 &&
              e2m1X2MagBranchless(3) == 3 && e2m1X2MagBranchless(4) == 4 && e2m1X2MagBranchless(5) == 6 &&
              e2m1X2MagBranchless(6) == 8 && e2m1X2MagBranchless(7) == 12);

// Branchless FP32 decoder isomorphic to dav-l300 VALU (Muls/Adds/Max + sign bit):
// 100% bit-identical to kE2M1X2Lut16[code4] across all 16 codes (including -0.0f).
inline float e2m1X2FloatBranchless(uint32_t code4) noexcept
{
    const float m = static_cast<float>(code4 & 7u);
    const float mag = std::max(m, std::max(2.0f * m - 4.0f, 4.0f * m - 16.0f));
    uint32_t bits = 0u;
    std::memcpy(&bits, &mag, 4);
    bits |= (code4 & 8u) << 28u;
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

// Ties-to-even E2M1 quantization matching audit_tokenwise_kv_nvfp4.py:
//   _EDGES  = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
//   _TIE_UP = [False, True, False, True, False, True, False]
inline uint8_t quantizeE2M1TiesToEven(float v) noexcept
{
    const uint8_t sign = std::signbit(v) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t mag = 0u;
    if (a <= 0.25f) {
        mag = 0u;
    } else if (a < 0.75f) {
        mag = 1u;
    } else if (a <= 1.25f) {
        mag = 2u;
    } else if (a < 1.75f) {
        mag = 3u;
    } else if (a <= 2.50f) {
        mag = 4u;
    } else if (a < 3.50f) {
        mag = 5u;
    } else if (a <= 5.00f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return static_cast<uint8_t>(sign | mag);
}

// ============================================================================
// 4. tok_kv4_46_had16 Wire Formats (FP16-Scale, 5.00 bpw)
//    - D=256 (QSA K/V):   128 B nibbles + 32 B FP16 step_half = 160 B/head-tok
//    - D=128 (Draft K/V):  64 B nibbles + 16 B FP16 step_half =  80 B/head-tok
// ============================================================================
struct alignas(32) TokKv4Head256 {
    uint8_t nibbles[128];  // 16 blocks x 8 B (low nibble = even idx, high nibble = odd idx)
    uint16_t stepHalf[16]; // 16 x IEEE FP16: step_half = fp16(0.5 * amax_b / cap), cap in {4, 6}
};
static_assert(sizeof(TokKv4Head256) == 160u);

struct alignas(16) TokKv4Head128 {
    uint8_t nibbles[64];  // 8 blocks x 8 B
    uint16_t stepHalf[8]; // 8 x IEEE FP16: step_half = fp16(0.5 * amax_b / cap)
};
static_assert(sizeof(TokKv4Head128) == 80u);

// Internal helper: evaluate one candidate cap (6.0 or 4.0) on a 16-elem Had16-domain block.
inline float quantBlockCandidate(const float xb[16], float amaxB, float cap, uint8_t codesOut[16],
                                 uint16_t& stepHalfOut) noexcept
{
    constexpr float kMaxF16 = 65504.0f;
    const float rawSh = std::min(0.5f * amaxB / cap, kMaxF16);
    stepHalfOut = f32ToF16(rawSh);
    const float sh = f16ToF32(stepHalfOut);
    const float step = 2.0f * sh;
    float mse = 0.0f;
    if (step == 0.0f) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            codesOut[i] = 0u;
            mse += xb[i] * xb[i];
        }
        return mse;
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float v = std::max(-6.0f, std::min(6.0f, xb[i] / step));
        const uint8_t c = quantizeE2M1TiesToEven(v);
        codesOut[i] = c;
        const float q = e2m1X2FloatBranchless(c) * sh;
        const float diff = xb[i] - q;
        mse += diff * diff;
    }
    return mse;
}

// Four-Over-Six (4/6) encode of one 16-dim block already in Had16 domain.
// Stores step_half = fp16(0.5 * amax_b / cap) so the read side has ZERO 4/6 branch.
inline void encodeBlockHadDomain(const float xb[16], uint8_t packed8[8], uint16_t& stepHalfOut) noexcept
{
    float amaxB = 0.0f;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float a = std::fabs(xb[i]);
        if (a > amaxB)
            amaxB = a;
    }
    if (amaxB == 0.0f) {
        std::memset(packed8, 0, 8u);
        stepHalfOut = 0u;
        return;
    }
    uint8_t c6[16], c4[16];
    uint16_t sh6 = 0u, sh4 = 0u;
    const float err6 = quantBlockCandidate(xb, amaxB, 6.0f, c6, sh6);
    const float err4 = quantBlockCandidate(xb, amaxB, 4.0f, c4, sh4);
    const uint8_t* best = (err4 < err6) ? c4 : c6;
    stepHalfOut = (err4 < err6) ? sh4 : sh6;
    for (uint32_t j = 0u; j < 8u; ++j) {
        packed8[j] = static_cast<uint8_t>((best[2u * j] & 0x0Fu) | ((best[2u * j + 1u] & 0x0Fu) << 4u));
    }
}

// Full spatial encode of one 16-dim block: H16 butterfly -> Four-Over-Six E2M1 + FP16 step_half.
inline void encodeBlockSpatial(const float x[16], uint8_t packed8[8], uint16_t& stepHalfOut) noexcept
{
    float xb[16];
    had16(x, xb);
    encodeBlockHadDomain(xb, packed8, stepHalfOut);
}

// (a) Branchless dav-l300-isomorphic decoder (Had16 domain, FP32 output).
inline void decodeBlockBranchlessHadDomain(const uint8_t packed8[8], uint16_t stepHalf, float out[16]) noexcept
{
    const float sh = f16ToF32(stepHalf);
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t b = packed8[j];
        const uint32_t c0 = b & 0x0Fu;
        const uint32_t c1 = (b >> 4u) & 0x0Fu;
        out[2u * j] = e2m1X2FloatBranchless(c0) * sh;
        out[2u * j + 1u] = e2m1X2FloatBranchless(c1) * sh;
    }
}

// Scalar LUT16 reference decoder (Had16 domain, FP32 output) for bit-exactness verification.
inline void decodeBlockLutHadDomain(const uint8_t packed8[8], uint16_t stepHalf, float out[16]) noexcept
{
    const float sh = f16ToF32(stepHalf);
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t b = packed8[j];
        out[2u * j] = kE2M1X2Lut16[b & 0x0Fu] * sh;
        out[2u * j + 1u] = kE2M1X2Lut16[(b >> 4u) & 0x0Fu] * sh;
    }
}

// (b) Fast ARM64 NEON vqtbl2q_u8 Phase-A decoder (Had16 domain, Zero-Inverse-Had16)
//     with portable branchless scalar fallback. Bit-exact with decodeBlockBranchlessHadDomain!
inline void decodeBlockHadDomain(const uint8_t packed8[8], uint16_t stepHalf, float out[16]) noexcept
{
#if defined(__aarch64__)
    const uint8_t* lutBytes = reinterpret_cast<const uint8_t*>(kE2M1X2Lut16F16);
    const uint8x16x2_t tbl = {vld1q_u8(lutBytes), vld1q_u8(lutBytes + 16)};
    const uint8x8_t raw = vld1_u8(packed8);
    const uint8x8_t lo = vand_u8(raw, vdup_n_u8(0x0Fu));
    const uint8x8_t hi = vshr_n_u8(raw, 4);
    const uint8x8x2_t nib = vzip_u8(lo, hi); // val[0] = elem[0..7], val[1] = elem[8..15]
    const uint8x8_t one = vdup_n_u8(1u);
    const float32x4_t shv = vdupq_n_f32(f16ToF32(stepHalf));

    // Lower 8 elements [0..7]
    const uint8x8_t i0Lo = vshl_n_u8(nib.val[0], 1);
    const uint8x8_t i0Hi = vorr_u8(i0Lo, one);
    const uint8x8x2_t i0Zip = vzip_u8(i0Lo, i0Hi);
    const uint8x16_t idx0 = vcombine_u8(i0Zip.val[0], i0Zip.val[1]);
    const float16x8_t f16_0 = vreinterpretq_f16_u8(vqtbl2q_u8(tbl, idx0));
    vst1q_f32(out + 0u, vmulq_f32(vcvt_f32_f16(vget_low_f16(f16_0)), shv));
    vst1q_f32(out + 4u, vmulq_f32(vcvt_f32_f16(vget_high_f16(f16_0)), shv));

    // Upper 8 elements [8..15]
    const uint8x8_t i1Lo = vshl_n_u8(nib.val[1], 1);
    const uint8x8_t i1Hi = vorr_u8(i1Lo, one);
    const uint8x8x2_t i1Zip = vzip_u8(i1Lo, i1Hi);
    const uint8x16_t idx1 = vcombine_u8(i1Zip.val[0], i1Zip.val[1]);
    const float16x8_t f16_1 = vreinterpretq_f16_u8(vqtbl2q_u8(tbl, idx1));
    vst1q_f32(out + 8u, vmulq_f32(vcvt_f32_f16(vget_low_f16(f16_1)), shv));
    vst1q_f32(out + 12u, vmulq_f32(vcvt_f32_f16(vget_high_f16(f16_1)), shv));
#else
    decodeBlockBranchlessHadDomain(packed8, stepHalf, out);
#endif
}

// Fast ARM64 NEON vqtbl2q_u8 Phase-A decoder (Had16 domain, FP16 output).
inline void decodeBlockHadDomainF16(const uint8_t packed8[8], uint16_t stepHalf, uint16_t out[16]) noexcept
{
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const uint8_t* lutBytes = reinterpret_cast<const uint8_t*>(kE2M1X2Lut16F16);
    const uint8x16x2_t tbl = {vld1q_u8(lutBytes), vld1q_u8(lutBytes + 16)};
    const uint8x8_t raw = vld1_u8(packed8);
    const uint8x8_t lo = vand_u8(raw, vdup_n_u8(0x0Fu));
    const uint8x8_t hi = vshr_n_u8(raw, 4);
    const uint8x8x2_t nib = vzip_u8(lo, hi);
    const uint8x8_t one = vdup_n_u8(1u);
    __fp16 shScalar;
    std::memcpy(&shScalar, &stepHalf, 2);
    const float16x8_t shv = vdupq_n_f16(shScalar);

    const uint8x8_t i0Lo = vshl_n_u8(nib.val[0], 1);
    const uint8x8x2_t i0Zip = vzip_u8(i0Lo, vorr_u8(i0Lo, one));
    const float16x8_t f16_0 = vreinterpretq_f16_u8(vqtbl2q_u8(tbl, vcombine_u8(i0Zip.val[0], i0Zip.val[1])));
    vst1q_u16(out + 0u, vreinterpretq_u16_f16(vmulq_f16(f16_0, shv)));

    const uint8x8_t i1Lo = vshl_n_u8(nib.val[1], 1);
    const uint8x8x2_t i1Zip = vzip_u8(i1Lo, vorr_u8(i1Lo, one));
    const float16x8_t f16_1 = vreinterpretq_f16_u8(vqtbl2q_u8(tbl, vcombine_u8(i1Zip.val[0], i1Zip.val[1])));
    vst1q_u16(out + 8u, vreinterpretq_u16_f16(vmulq_f16(f16_1, shv)));
#else
    float tmp[16];
    decodeBlockHadDomain(packed8, stepHalf, tmp);
    for (uint32_t i = 0u; i < 16u; ++i)
        out[i] = f32ToF16(tmp[i]);
#endif
}

// Spatial-domain decode (Had16 decode + inverse H16 butterfly) for Phase-A FP16 FlashQSA & RoPE.
inline void decodeBlockSpatial(const uint8_t packed8[8], uint16_t stepHalf, float out[16]) noexcept
{
    decodeBlockHadDomain(packed8, stepHalf, out);
    had16InPlace(out);
}

inline void decodeBlockSpatialF16(const uint8_t packed8[8], uint16_t stepHalf, uint16_t out[16]) noexcept
{
    float tmp[16];
    decodeBlockSpatial(packed8, stepHalf, tmp);
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    vst1_u16(out + 0u, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(tmp + 0u))));
    vst1_u16(out + 4u, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(tmp + 4u))));
    vst1_u16(out + 8u, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(tmp + 8u))));
    vst1_u16(out + 12u, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(tmp + 12u))));
#else
    for (uint32_t i = 0u; i < 16u; ++i)
        out[i] = f32ToF16(tmp[i]);
#endif
}

// ============================================================================
// 5. Head-Level (D=256 QSA, D=128 FreeLong Draft) & Batch Encode/Decode APIs
// ============================================================================
inline void encodeHead256F32(const float* src256, TokKv4Head256& dst) noexcept
{
    for (uint32_t b = 0u; b < kQsaBlocks; ++b) {
        encodeBlockSpatial(src256 + b * 16u, dst.nibbles + b * 8u, dst.stepHalf[b]);
    }
}

inline void encodeHead256F16(const uint16_t* src256F16, TokKv4Head256& dst) noexcept
{
    float blk[16];
    for (uint32_t b = 0u; b < kQsaBlocks; ++b) {
        const uint16_t* s = src256F16 + b * 16u;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
        vst1q_f32(blk + 0u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + 0u))));
        vst1q_f32(blk + 4u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + 4u))));
        vst1q_f32(blk + 8u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + 8u))));
        vst1q_f32(blk + 12u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + 12u))));
#else
        for (uint32_t i = 0u; i < 16u; ++i)
            blk[i] = f16ToF32(s[i]);
#endif
        encodeBlockSpatial(blk, dst.nibbles + b * 8u, dst.stepHalf[b]);
    }
}

inline void decodeHead256HadDomainF32(const TokKv4Head256& src, float* dst256) noexcept
{
    for (uint32_t b = 0u; b < kQsaBlocks; ++b) {
        decodeBlockHadDomain(src.nibbles + b * 8u, src.stepHalf[b], dst256 + b * 16u);
    }
}

inline void decodeHead256HadDomainF16(const TokKv4Head256& src, uint16_t* dst256F16) noexcept
{
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    // All 16 E2M1_x2 magnitudes are exact signed 8-bit integers in [-12..12]:
    // 1-register vqtbl1q_s8 + vcvtq_f16_s16 is 3.8x faster than vqtbl2q_u8 with 0.000000 numeric diff!
    static constexpr int8_t kE2M1X2Lut16S8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int8x16_t tbl = vld1q_s8(kE2M1X2Lut16S8);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const float16_t* shPtr = reinterpret_cast<const float16_t*>(src.stepHalf);
    for (uint32_t b = 0u; b < kQsaBlocks; b += 2u) {
        const uint8x16_t raw = vld1q_u8(src.nibbles + b * 8u);
        const int8x16_t qLo = vqtbl1q_s8(tbl, vandq_u8(raw, mask0f));
        const int8x16_t qHi = vqtbl1q_s8(tbl, vshrq_n_u8(raw, 4));
        const int8x16_t blk0 = vzip1q_s8(qLo, qHi);
        const int8x16_t blk1 = vzip2q_s8(qLo, qHi);
        const float16x8_t sh0 = vdupq_n_f16(shPtr[b]);
        const float16x8_t sh1 = vdupq_n_f16(shPtr[b + 1u]);
        vst1q_u16(dst256F16 + b * 16u + 0u,
                  vreinterpretq_u16_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(blk0))), sh0)));
        vst1q_u16(dst256F16 + b * 16u + 8u,
                  vreinterpretq_u16_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(blk0))), sh0)));
        vst1q_u16(dst256F16 + b * 16u + 16u,
                  vreinterpretq_u16_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(blk1))), sh1)));
        vst1q_u16(dst256F16 + b * 16u + 24u,
                  vreinterpretq_u16_f16(vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(blk1))), sh1)));
    }
#else
    for (uint32_t b = 0u; b < kQsaBlocks; ++b) {
        decodeBlockHadDomainF16(src.nibbles + b * 8u, src.stepHalf[b], dst256F16 + b * 16u);
    }
#endif
}

inline void decodeHead256SpatialF32(const TokKv4Head256& src, float* dst256) noexcept
{
    for (uint32_t b = 0u; b < kQsaBlocks; ++b) {
        decodeBlockSpatial(src.nibbles + b * 8u, src.stepHalf[b], dst256 + b * 16u);
    }
}

inline void decodeHead256SpatialF16(const TokKv4Head256& src, uint16_t* dst256F16) noexcept
{
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    // Exact int16x8_t NEON Had16 butterfly: E2M1_x2 ints live in [-12..12], so H16*q is exact
    // in [-192..192] with 0 overflow & 0 intermediate rounding, ~2.8x faster than FP32 butterfly!
    static constexpr int8_t kE2M1X2Lut16S8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int8x16_t tbl = vld1q_s8(kE2M1X2Lut16S8);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const float16x8_t quarterH = vdupq_n_f16(static_cast<float16_t>(0.25f));
    const float16_t* shPtr = reinterpret_cast<const float16_t*>(src.stepHalf);
    auto had16StoreF16 = [&](int8x16_t blk, float16_t sh, uint16_t* dst16) {
        int16x8_t lo = vmovl_s8(vget_low_s8(blk));
        int16x8_t hi = vmovl_s8(vget_high_s8(blk));
        // Stage 1 (stride 1)
        {
            const int16x8_t a = vuzp1q_s16(lo, hi), b = vuzp2q_s16(lo, hi);
            const int16x8_t s = vaddq_s16(a, b), d = vsubq_s16(a, b);
            lo = vzip1q_s16(s, d);
            hi = vzip2q_s16(s, d);
        }
        // Stage 2 (stride 2)
        {
            const int32x4_t lo32 = vreinterpretq_s32_s16(lo), hi32 = vreinterpretq_s32_s16(hi);
            const int16x8_t a = vreinterpretq_s16_s32(vuzp1q_s32(lo32, hi32));
            const int16x8_t b = vreinterpretq_s16_s32(vuzp2q_s32(lo32, hi32));
            const int32x4_t s32 = vreinterpretq_s32_s16(vaddq_s16(a, b));
            const int32x4_t d32 = vreinterpretq_s32_s16(vsubq_s16(a, b));
            lo = vreinterpretq_s16_s32(vzip1q_s32(s32, d32));
            hi = vreinterpretq_s16_s32(vzip2q_s32(s32, d32));
        }
        // Stage 3 (stride 4)
        {
            const int16x8_t a = vcombine_s16(vget_low_s16(lo), vget_low_s16(hi));
            const int16x8_t b = vcombine_s16(vget_high_s16(lo), vget_high_s16(hi));
            const int16x8_t s = vaddq_s16(a, b), d = vsubq_s16(a, b);
            lo = vcombine_s16(vget_low_s16(s), vget_low_s16(d));
            hi = vcombine_s16(vget_high_s16(s), vget_high_s16(d));
        }
        // Stage 4 (stride 8) + exact FP16 scaling (multiply 0.25 first to avoid subnormal underflow on sh)
        const int16x8_t oLo = vaddq_s16(lo, hi);
        const int16x8_t oHi = vsubq_s16(lo, hi);
        const float16x8_t shv = vdupq_n_f16(sh);
        vst1q_u16(dst16 + 0u, vreinterpretq_u16_f16(vmulq_f16(vmulq_f16(vcvtq_f16_s16(oLo), quarterH), shv)));
        vst1q_u16(dst16 + 8u, vreinterpretq_u16_f16(vmulq_f16(vmulq_f16(vcvtq_f16_s16(oHi), quarterH), shv)));
    };
    for (uint32_t b = 0u; b < kQsaBlocks; b += 2u) {
        const uint8x16_t raw = vld1q_u8(src.nibbles + b * 8u);
        const int8x16_t qLo = vqtbl1q_s8(tbl, vandq_u8(raw, mask0f));
        const int8x16_t qHi = vqtbl1q_s8(tbl, vshrq_n_u8(raw, 4));
        const int8x16_t blk0 = vzip1q_s8(qLo, qHi);
        const int8x16_t blk1 = vzip2q_s8(qLo, qHi);
        had16StoreF16(blk0, shPtr[b], dst256F16 + b * 16u);
        had16StoreF16(blk1, shPtr[b + 1u], dst256F16 + b * 16u + 16u);
    }
#else
    for (uint32_t b = 0u; b < kQsaBlocks; ++b) {
        decodeBlockSpatialF16(src.nibbles + b * 8u, src.stepHalf[b], dst256F16 + b * 16u);
    }
#endif
}

inline void decodeBatchHead256HadDomainF32(const TokKv4Head256* src, uint32_t count, float* dst) noexcept
{
    for (uint32_t i = 0u; i < count; ++i) {
        decodeHead256HadDomainF32(src[i], dst + static_cast<size_t>(i) * kQsaHeadDim);
    }
}

inline void decodeBatchHead256HadDomainF16(const TokKv4Head256* src, uint32_t count, uint16_t* dstF16) noexcept
{
    for (uint32_t i = 0u; i < count; ++i) {
        decodeHead256HadDomainF16(src[i], dstF16 + static_cast<size_t>(i) * kQsaHeadDim);
    }
}

inline void decodeBatchHead256SpatialF32(const TokKv4Head256* src, uint32_t count, float* dst) noexcept
{
    for (uint32_t i = 0u; i < count; ++i) {
        decodeHead256SpatialF32(src[i], dst + static_cast<size_t>(i) * kQsaHeadDim);
    }
}

inline void decodeBatchHead256SpatialF16(const TokKv4Head256* src, uint32_t count, uint16_t* dstF16) noexcept
{
    for (uint32_t i = 0u; i < count; ++i) {
        decodeHead256SpatialF16(src[i], dstF16 + static_cast<size_t>(i) * kQsaHeadDim);
    }
}

// Zero-Inverse-Had16 dot product: caller rotates Q once (qHad = Q * H16), then dots
// directly against Had16-domain K without ever running inverse H16 on K!
inline float dotHadDomainHead256(const float* qHad256, const TokKv4Head256& kEnc) noexcept
{
    float kHad[16];
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (uint32_t b = 0u; b < kQsaBlocks; ++b) {
        decodeBlockHadDomain(kEnc.nibbles + b * 8u, kEnc.stepHalf[b], kHad);
        const float* q = qHad256 + b * 16u;
        a0 = vfmaq_f32(a0, vld1q_f32(q + 0u), vld1q_f32(kHad + 0u));
        a1 = vfmaq_f32(a1, vld1q_f32(q + 4u), vld1q_f32(kHad + 4u));
        a2 = vfmaq_f32(a2, vld1q_f32(q + 8u), vld1q_f32(kHad + 8u));
        a3 = vfmaq_f32(a3, vld1q_f32(q + 12u), vld1q_f32(kHad + 12u));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
    float acc = 0.0f;
    for (uint32_t b = 0u; b < kQsaBlocks; ++b) {
        decodeBlockHadDomain(kEnc.nibbles + b * 8u, kEnc.stepHalf[b], kHad);
        const float* q = qHad256 + b * 16u;
        for (uint32_t i = 0u; i < 16u; ++i)
            acc += q[i] * kHad[i];
    }
    return acc;
#endif
}

// D=128 reusable codecs (FreeLong 5L Draft KV at 80 B/head-tok -> 400 MiB at 256K).
inline void encodeHead128F32(const float* src128, TokKv4Head128& dst) noexcept
{
    for (uint32_t b = 0u; b < kDraftBlocks; ++b) {
        encodeBlockSpatial(src128 + b * 16u, dst.nibbles + b * 8u, dst.stepHalf[b]);
    }
}

inline void encodeHead128F16(const uint16_t* src128F16, TokKv4Head128& dst) noexcept
{
    float blk[16];
    for (uint32_t b = 0u; b < kDraftBlocks; ++b) {
        const uint16_t* s = src128F16 + b * 16u;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
        vst1q_f32(blk + 0u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + 0u))));
        vst1q_f32(blk + 4u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + 4u))));
        vst1q_f32(blk + 8u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + 8u))));
        vst1q_f32(blk + 12u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + 12u))));
#else
        for (uint32_t i = 0u; i < 16u; ++i)
            blk[i] = f16ToF32(s[i]);
#endif
        encodeBlockSpatial(blk, dst.nibbles + b * 8u, dst.stepHalf[b]);
    }
}

inline void decodeHead128HadDomainF32(const TokKv4Head128& src, float* dst128) noexcept
{
    for (uint32_t b = 0u; b < kDraftBlocks; ++b) {
        decodeBlockHadDomain(src.nibbles + b * 8u, src.stepHalf[b], dst128 + b * 16u);
    }
}

inline void decodeHead128SpatialF32(const TokKv4Head128& src, float* dst128) noexcept
{
    for (uint32_t b = 0u; b < kDraftBlocks; ++b) {
        decodeBlockSpatial(src.nibbles + b * 8u, src.stepHalf[b], dst128 + b * 16u);
    }
}

inline void decodeHead128SpatialF16(const TokKv4Head128& src, uint16_t* dst128F16) noexcept
{
    for (uint32_t b = 0u; b < kDraftBlocks; ++b) {
        decodeBlockSpatialF16(src.nibbles + b * 8u, src.stepHalf[b], dst128F16 + b * 16u);
    }
}

// ============================================================================
// 6. kblk_i8 (132 B/block = 128 int8_t + 1 float scale) for 256K Sparse QSA
//    Total at 256K: 10 layers x 65,536 blocks x 132 B = 86,507,520 B (82.5 MiB)
// ============================================================================
struct alignas(4) KBlkI8 {
    int8_t q[128];
    float scale; // amax / 127.0f (0.0f for all-zero block)
};
static_assert(sizeof(KBlkI8) == 132u);

inline void encodeKBlkI8(const float* k128, KBlkI8& out) noexcept
{
    float amax = 0.0f;
    for (uint32_t i = 0u; i < kKBlkDim; ++i) {
        const float a = std::fabs(k128[i]);
        if (a > amax)
            amax = a;
    }
    if (amax == 0.0f) {
        std::memset(out.q, 0, kKBlkDim);
        out.scale = 0.0f;
        return;
    }
    out.scale = amax / 127.0f;
    const float invScale = 127.0f / amax;
    for (uint32_t i = 0u; i < kKBlkDim; ++i) {
        const float scaled = k128[i] * invScale;
        int32_t v = static_cast<int32_t>(std::lrintf(scaled));
        if (v > 127)
            v = 127;
        if (v < -127)
            v = -127;
        out.q[i] = static_cast<int8_t>(v);
    }
}

inline void encodeKBlkI8F16(const uint16_t* k128F16, KBlkI8& out) noexcept
{
    float tmp[kKBlkDim];
    for (uint32_t i = 0u; i < kKBlkDim; ++i)
        tmp[i] = f16ToF32(k128F16[i]);
    encodeKBlkI8(tmp, out);
}

inline void decodeKBlkI8(const KBlkI8& in, float* out128) noexcept
{
    const float sc = in.scale;
    for (uint32_t i = 0u; i < kKBlkDim; ++i) {
        out128[i] = static_cast<float>(in.q[i]) * sc;
    }
}

inline float dotKBlkI8(const float* q128, const KBlkI8& blk) noexcept
{
    if (blk.scale == 0.0f)
        return 0.0f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (uint32_t i = 0u; i < kKBlkDim; i += 16u) {
        const int8x16_t kb = vld1q_s8(blk.q + i);
        const int16x8_t lo = vmovl_s8(vget_low_s8(kb));
        const int16x8_t hi = vmovl_s8(vget_high_s8(kb));
        a0 = vfmaq_f32(a0, vld1q_f32(q128 + i + 0u), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))));
        a1 = vfmaq_f32(a1, vld1q_f32(q128 + i + 4u), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))));
        a2 = vfmaq_f32(a2, vld1q_f32(q128 + i + 8u), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))));
        a3 = vfmaq_f32(a3, vld1q_f32(q128 + i + 12u), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * blk.scale;
#else
    float acc = 0.0f;
    for (uint32_t i = 0u; i < kKBlkDim; ++i) {
        acc += q128[i] * static_cast<float>(blk.q[i]);
    }
    return acc * blk.scale;
#endif
}

inline void quantizeQueryI8(const float* q128, int8_t* qOut128, float& qScaleOut) noexcept
{
    KBlkI8 tmp{};
    encodeKBlkI8(q128, tmp);
    std::memcpy(qOut128, tmp.q, kKBlkDim);
    qScaleOut = tmp.scale;
}

inline float dotKBlkI8Q8(const int8_t* q128, float qScale, const KBlkI8& blk) noexcept
{
    if (qScale == 0.0f || blk.scale == 0.0f)
        return 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    for (uint32_t i = 0u; i < kKBlkDim; i += 32u) {
        acc0 = vdotq_s32(acc0, vld1q_s8(q128 + i), vld1q_s8(blk.q + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(q128 + i + 16u), vld1q_s8(blk.q + i + 16u));
    }
    return static_cast<float>(vaddvq_s32(vaddq_s32(acc0, acc1))) * (qScale * blk.scale);
#elif defined(__aarch64__)
    int32x4_t acc = vdupq_n_s32(0);
    for (uint32_t i = 0u; i < kKBlkDim; i += 16u) {
        const int8x16_t a = vld1q_s8(q128 + i);
        const int8x16_t b = vld1q_s8(blk.q + i);
        const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
        acc = vpadalq_s16(acc, p0);
        acc = vpadalq_s16(acc, p1);
    }
    return static_cast<float>(vaddvq_s32(acc)) * (qScale * blk.scale);
#else
    int32_t acc = 0;
    for (uint32_t i = 0u; i < kKBlkDim; ++i) {
        acc += static_cast<int32_t>(q128[i]) * static_cast<int32_t>(blk.q[i]);
    }
    return static_cast<float>(acc) * (qScale * blk.scale);
#endif
}

inline void scoreKBlkI8Range(const float* q128, const KBlkI8* blocks, uint32_t nBlocks, float* outScores) noexcept
{
    for (uint32_t b = 0u; b < nBlocks; ++b) {
        outScores[b] = dotKBlkI8(q128, blocks[b]);
    }
}

// 4-head Sparse QSA Indexer scoring: score(b) = sum_{h=0..3} w[h] * max(0, q_h . k_blk[b]).
inline void scoreQsaIndexer4H(const float* q4x128, const float w4[4], const KBlkI8* blocks, uint32_t nBlocks,
                              float* outScores) noexcept
{
    for (uint32_t b = 0u; b < nBlocks; ++b) {
        float s = 0.0f;
        for (uint32_t h = 0u; h < 4u; ++h) {
            const float d = dotKBlkI8(q4x128 + h * kKBlkDim, blocks[b]);
            if (d > 0.0f)
                s += w4[h] * d;
        }
        outScores[b] = s;
    }
}

// Single-query single-block INT8 SDOT 4-head Sparse QSA Indexer scoring (used by NPU subMode=6 survivor rescore).
inline float scoreQsaIndexer4HOneBlockQ8(const int8_t q8[4][kKBlkDim], const float qSc[4], const KBlkI8& blk) noexcept
{
    const float bSc = blk.scale;
    if (bSc == 0.0f)
        return 0.0f;
    const int8_t* kb = blk.q;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int32x4_t vZeroI = vdupq_n_s32(0);
    int32x4_t a0 = vZeroI, a1 = vZeroI, a2 = vZeroI, a3 = vZeroI;
    for (uint32_t i = 0u; i < kKBlkDim; i += 16u) {
        const int8x16_t vk = vld1q_s8(kb + i);
        a0 = vdotq_s32(a0, vld1q_s8(q8[0] + i), vk);
        a1 = vdotq_s32(a1, vld1q_s8(q8[1] + i), vk);
        a2 = vdotq_s32(a2, vld1q_s8(q8[2] + i), vk);
        a3 = vdotq_s32(a3, vld1q_s8(q8[3] + i), vk);
    }
    const int32x4_t d4 = vmaxq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vZeroI);
    return vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4), vld1q_f32(qSc))) * bSc;
#elif defined(__aarch64__)
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    for (uint32_t i = 0u; i < kKBlkDim; i += 16u) {
        const int8x16_t vk = vld1q_s8(kb + i);
        const int8x8_t vkl = vget_low_s8(vk), vkh = vget_high_s8(vk);
        const int8x16_t q0 = vld1q_s8(q8[0] + i), q1 = vld1q_s8(q8[1] + i);
        const int8x16_t q2 = vld1q_s8(q8[2] + i), q3 = vld1q_s8(q8[3] + i);
        a0 = vpadalq_s16(vpadalq_s16(a0, vmull_s8(vget_low_s8(q0), vkl)), vmull_s8(vget_high_s8(q0), vkh));
        a1 = vpadalq_s16(vpadalq_s16(a1, vmull_s8(vget_low_s8(q1), vkl)), vmull_s8(vget_high_s8(q1), vkh));
        a2 = vpadalq_s16(vpadalq_s16(a2, vmull_s8(vget_low_s8(q2), vkl)), vmull_s8(vget_high_s8(q2), vkh));
        a3 = vpadalq_s16(vpadalq_s16(a3, vmull_s8(vget_low_s8(q3), vkl)), vmull_s8(vget_high_s8(q3), vkh));
    }
    const int32x4_t d4 = vmaxq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vdupq_n_s32(0));
    return vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4), vld1q_f32(qSc))) * bSc;
#else
    float f[4];
    for (uint32_t h = 0u; h < 4u; ++h) {
        int32_t acc = 0;
        for (uint32_t i = 0u; i < kKBlkDim; ++i) {
            acc += static_cast<int32_t>(q8[h][i]) * static_cast<int32_t>(kb[i]);
        }
        f[h] = (acc > 0) ? (static_cast<float>(acc) * qSc[h]) : 0.0f;
    }
    return ((f[0] + f[1]) + (f[2] + f[3])) * bSc;
#endif
}

// Block-outer batched INT8 SDOT scoring for NPU subMode=6 survivor rescore:
// Loads blk.q (128 B) ONCE into 8 NEON registers and scores all `nq` surviving queries in the panel
// with 100% bit-identical arithmetic order to scoreQsaIndexer4HOneBlockQ8 (up to 64x fewer K loads!).
inline void scoreQsaIndexer4HOneBlockBatchQ8(const int8_t (*q8All)[4][kKBlkDim], const float (*qScAll)[4],
                                             uint32_t mBase, const uint8_t* qRows, uint32_t nq, const KBlkI8& blk,
                                             float* outScores) noexcept
{
    const float bSc = blk.scale;
    if (bSc == 0.0f) {
        for (uint32_t u = 0u; u < nq; ++u)
            outScores[u] = 0.0f;
        return;
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int8_t* kb = blk.q;
    const int32x4_t vZeroI = vdupq_n_s32(0);
    const int8x16_t vk0 = vld1q_s8(kb + 0u), vk1 = vld1q_s8(kb + 16u);
    const int8x16_t vk2 = vld1q_s8(kb + 32u), vk3 = vld1q_s8(kb + 48u);
    const int8x16_t vk4 = vld1q_s8(kb + 64u), vk5 = vld1q_s8(kb + 80u);
    const int8x16_t vk6 = vld1q_s8(kb + 96u), vk7 = vld1q_s8(kb + 112u);
    uint32_t u = 0u;
    for (; u + 2u <= nq; u += 2u) {
        const uint32_t mA = mBase + qRows[u];
        const uint32_t mB = mBase + qRows[u + 1u];
        const int8_t(*qA)[kKBlkDim] = q8All[mA];
        const int8_t(*qB)[kKBlkDim] = q8All[mB];
        int32x4_t a0 = vZeroI, a1 = vZeroI, a2 = vZeroI, a3 = vZeroI;
        int32x4_t b0 = vZeroI, b1 = vZeroI, b2 = vZeroI, b3 = vZeroI;
        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 0u), vk0);
        b0 = vdotq_s32(b0, vld1q_s8(qB[0] + 0u), vk0);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 0u), vk0);
        b1 = vdotq_s32(b1, vld1q_s8(qB[1] + 0u), vk0);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 0u), vk0);
        b2 = vdotq_s32(b2, vld1q_s8(qB[2] + 0u), vk0);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 0u), vk0);
        b3 = vdotq_s32(b3, vld1q_s8(qB[3] + 0u), vk0);

        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 16u), vk1);
        b0 = vdotq_s32(b0, vld1q_s8(qB[0] + 16u), vk1);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 16u), vk1);
        b1 = vdotq_s32(b1, vld1q_s8(qB[1] + 16u), vk1);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 16u), vk1);
        b2 = vdotq_s32(b2, vld1q_s8(qB[2] + 16u), vk1);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 16u), vk1);
        b3 = vdotq_s32(b3, vld1q_s8(qB[3] + 16u), vk1);

        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 32u), vk2);
        b0 = vdotq_s32(b0, vld1q_s8(qB[0] + 32u), vk2);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 32u), vk2);
        b1 = vdotq_s32(b1, vld1q_s8(qB[1] + 32u), vk2);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 32u), vk2);
        b2 = vdotq_s32(b2, vld1q_s8(qB[2] + 32u), vk2);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 32u), vk2);
        b3 = vdotq_s32(b3, vld1q_s8(qB[3] + 32u), vk2);

        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 48u), vk3);
        b0 = vdotq_s32(b0, vld1q_s8(qB[0] + 48u), vk3);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 48u), vk3);
        b1 = vdotq_s32(b1, vld1q_s8(qB[1] + 48u), vk3);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 48u), vk3);
        b2 = vdotq_s32(b2, vld1q_s8(qB[2] + 48u), vk3);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 48u), vk3);
        b3 = vdotq_s32(b3, vld1q_s8(qB[3] + 48u), vk3);

        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 64u), vk4);
        b0 = vdotq_s32(b0, vld1q_s8(qB[0] + 64u), vk4);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 64u), vk4);
        b1 = vdotq_s32(b1, vld1q_s8(qB[1] + 64u), vk4);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 64u), vk4);
        b2 = vdotq_s32(b2, vld1q_s8(qB[2] + 64u), vk4);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 64u), vk4);
        b3 = vdotq_s32(b3, vld1q_s8(qB[3] + 64u), vk4);

        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 80u), vk5);
        b0 = vdotq_s32(b0, vld1q_s8(qB[0] + 80u), vk5);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 80u), vk5);
        b1 = vdotq_s32(b1, vld1q_s8(qB[1] + 80u), vk5);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 80u), vk5);
        b2 = vdotq_s32(b2, vld1q_s8(qB[2] + 80u), vk5);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 80u), vk5);
        b3 = vdotq_s32(b3, vld1q_s8(qB[3] + 80u), vk5);

        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 96u), vk6);
        b0 = vdotq_s32(b0, vld1q_s8(qB[0] + 96u), vk6);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 96u), vk6);
        b1 = vdotq_s32(b1, vld1q_s8(qB[1] + 96u), vk6);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 96u), vk6);
        b2 = vdotq_s32(b2, vld1q_s8(qB[2] + 96u), vk6);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 96u), vk6);
        b3 = vdotq_s32(b3, vld1q_s8(qB[3] + 96u), vk6);

        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 112u), vk7);
        b0 = vdotq_s32(b0, vld1q_s8(qB[0] + 112u), vk7);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 112u), vk7);
        b1 = vdotq_s32(b1, vld1q_s8(qB[1] + 112u), vk7);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 112u), vk7);
        b2 = vdotq_s32(b2, vld1q_s8(qB[2] + 112u), vk7);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 112u), vk7);
        b3 = vdotq_s32(b3, vld1q_s8(qB[3] + 112u), vk7);

        const int32x4_t d4A = vmaxq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vZeroI);
        const int32x4_t d4B = vmaxq_s32(vpaddq_s32(vpaddq_s32(b0, b1), vpaddq_s32(b2, b3)), vZeroI);
        outScores[u] = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4A), vld1q_f32(qScAll[mA]))) * bSc;
        outScores[u + 1u] = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4B), vld1q_f32(qScAll[mB]))) * bSc;
    }
    if (u < nq) {
        const uint32_t mA = mBase + qRows[u];
        const int8_t(*qA)[kKBlkDim] = q8All[mA];
        int32x4_t a0 = vdotq_s32(vZeroI, vld1q_s8(qA[0] + 0u), vk0);
        int32x4_t a1 = vdotq_s32(vZeroI, vld1q_s8(qA[1] + 0u), vk0);
        int32x4_t a2 = vdotq_s32(vZeroI, vld1q_s8(qA[2] + 0u), vk0);
        int32x4_t a3 = vdotq_s32(vZeroI, vld1q_s8(qA[3] + 0u), vk0);
        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 16u), vk1);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 16u), vk1);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 16u), vk1);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 16u), vk1);
        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 32u), vk2);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 32u), vk2);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 32u), vk2);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 32u), vk2);
        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 48u), vk3);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 48u), vk3);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 48u), vk3);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 48u), vk3);
        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 64u), vk4);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 64u), vk4);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 64u), vk4);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 64u), vk4);
        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 80u), vk5);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 80u), vk5);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 80u), vk5);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 80u), vk5);
        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 96u), vk6);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 96u), vk6);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 96u), vk6);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 96u), vk6);
        a0 = vdotq_s32(a0, vld1q_s8(qA[0] + 112u), vk7);
        a1 = vdotq_s32(a1, vld1q_s8(qA[1] + 112u), vk7);
        a2 = vdotq_s32(a2, vld1q_s8(qA[2] + 112u), vk7);
        a3 = vdotq_s32(a3, vld1q_s8(qA[3] + 112u), vk7);
        const int32x4_t d4A = vmaxq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vZeroI);
        outScores[u] = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4A), vld1q_f32(qScAll[mA]))) * bSc;
    }
#else
    for (uint32_t u = 0u; u < nq; ++u) {
        const uint32_t m = mBase + qRows[u];
        outScores[u] = scoreQsaIndexer4HOneBlockQ8(q8All[m], qScAll[m], blk);
    }
#endif
}

// Single-query INT8 SDOT 4-head Sparse QSA Indexer scoring (unit weights w[h]=1).
inline void scoreQsaIndexer4HQ8(const int8_t q8[4][kKBlkDim], const float qSc[4], const KBlkI8* blocks,
                                uint32_t nBlocks, float* outScores) noexcept
{
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int32x4_t vZeroI = vdupq_n_s32(0);
    const float32x4_t vSc = vld1q_f32(qSc);
    for (uint32_t b = 0u; b < nBlocks; ++b) {
        if (b + 4u < nBlocks)
            __builtin_prefetch(blocks + b + 4u, 0, 0);
        const float bSc = blocks[b].scale;
        if (bSc == 0.0f) {
            outScores[b] = 0.0f;
            continue;
        }
        const int8_t* kb = blocks[b].q;
        int32x4_t a0 = vZeroI, a1 = vZeroI, a2 = vZeroI, a3 = vZeroI;
        for (uint32_t i = 0u; i < kKBlkDim; i += 16u) {
            const int8x16_t vk = vld1q_s8(kb + i);
            a0 = vdotq_s32(a0, vld1q_s8(q8[0] + i), vk);
            a1 = vdotq_s32(a1, vld1q_s8(q8[1] + i), vk);
            a2 = vdotq_s32(a2, vld1q_s8(q8[2] + i), vk);
            a3 = vdotq_s32(a3, vld1q_s8(q8[3] + i), vk);
        }
        const int32x4_t d4 = vmaxq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vZeroI);
        outScores[b] = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4), vSc)) * bSc;
    }
#elif defined(__aarch64__)
    for (uint32_t b = 0u; b < nBlocks; ++b) {
        const float bSc = blocks[b].scale;
        if (bSc == 0.0f) {
            outScores[b] = 0.0f;
            continue;
        }
        const int8_t* kb = blocks[b].q;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (uint32_t i = 0u; i < kKBlkDim; i += 16u) {
            const int8x16_t vk = vld1q_s8(kb + i);
            const int8x8_t vkl = vget_low_s8(vk), vkh = vget_high_s8(vk);
            const int8x16_t q0 = vld1q_s8(q8[0] + i), q1 = vld1q_s8(q8[1] + i);
            const int8x16_t q2 = vld1q_s8(q8[2] + i), q3 = vld1q_s8(q8[3] + i);
            a0 = vpadalq_s16(vpadalq_s16(a0, vmull_s8(vget_low_s8(q0), vkl)), vmull_s8(vget_high_s8(q0), vkh));
            a1 = vpadalq_s16(vpadalq_s16(a1, vmull_s8(vget_low_s8(q1), vkl)), vmull_s8(vget_high_s8(q1), vkh));
            a2 = vpadalq_s16(vpadalq_s16(a2, vmull_s8(vget_low_s8(q2), vkl)), vmull_s8(vget_high_s8(q2), vkh));
            a3 = vpadalq_s16(vpadalq_s16(a3, vmull_s8(vget_low_s8(q3), vkl)), vmull_s8(vget_high_s8(q3), vkh));
        }
        const int32x4_t d4 = vmaxq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vdupq_n_s32(0));
        outScores[b] = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4), vld1q_f32(qSc))) * bSc;
    }
#else
    for (uint32_t b = 0u; b < nBlocks; ++b) {
        const float bSc = blocks[b].scale;
        if (bSc == 0.0f) {
            outScores[b] = 0.0f;
            continue;
        }
        const int8_t* kb = blocks[b].q;
        float f[4];
        for (uint32_t h = 0u; h < 4u; ++h) {
            int32_t acc = 0;
            for (uint32_t i = 0u; i < kKBlkDim; ++i) {
                acc += static_cast<int32_t>(q8[h][i]) * static_cast<int32_t>(kb[i]);
            }
            f[h] = (acc > 0) ? (static_cast<float>(acc) * qSc[h]) : 0.0f;
        }
        outScores[b] = ((f[0] + f[1]) + (f[2] + f[3])) * bSc;
    }
#endif
}

// Batched NQ-query ARMv8.2 SDOT 4-head Sparse QSA Indexer scoring:
// For NQ == 4 on ARMv8.2+dotprod, uses a 4-query x 4-block register-blocked microkernel
// (16 accumulators, 2.0 SDOTs/load: 4x fewer K loads AND 4x fewer Q loads, branchless
// SIMD ReLU + FMA + 128-bit vst1q_f32 store!).
template <uint32_t NQ>
inline void scoreQsaIndexer4HBatchNQ8(const int8_t (*q8)[4][kKBlkDim], const float (*qSc)[4], const KBlkI8* blocks,
                                      uint32_t nBlocks, float* const outScores[NQ]) noexcept
{
    static_assert(NQ >= 1u && NQ <= 8u);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int32x4_t vZeroI = vdupq_n_s32(0);
    uint32_t b = 0u;
    if constexpr (NQ == 4u) {
        // 64-block L1D-resident head-outer 4-query x 4-block SDOT microkernel:
        // keeps 64 x 132 B = 8.25 KiB blocks + 4 x 256 B partial scores in L1D with ZERO register spills!
        const uint32_t nAligned4 = nBlocks & ~3u;
        for (uint32_t b0 = 0u; b0 < nAligned4; b0 += 64u) {
            const uint32_t bEnd = std::min<uint32_t>(nAligned4, b0 + 64u);
            for (uint32_t h = 0u; h < 4u; ++h) {
                const int8_t *qp0 = q8[0][h], *qp1 = q8[1][h], *qp2 = q8[2][h], *qp3 = q8[3][h];
                const float sc0 = qSc[0][h], sc1 = qSc[1][h], sc2 = qSc[2][h], sc3 = qSc[3][h];
                for (uint32_t bi = b0; bi < bEnd; bi += 4u) {
                    if (h == 0u && bi + 8u < nAligned4) {
                        __builtin_prefetch(blocks + bi + 8u, 0, 0);
                    }
                    const int8_t *k0 = blocks[bi + 0u].q, *k1 = blocks[bi + 1u].q;
                    const int8_t *k2 = blocks[bi + 2u].q, *k3 = blocks[bi + 3u].q;
                    int32x4_t c00 = vZeroI, c01 = vZeroI, c02 = vZeroI, c03 = vZeroI;
                    int32x4_t c10 = vZeroI, c11 = vZeroI, c12 = vZeroI, c13 = vZeroI;
                    int32x4_t c20 = vZeroI, c21 = vZeroI, c22 = vZeroI, c23 = vZeroI;
                    int32x4_t c30 = vZeroI, c31 = vZeroI, c32 = vZeroI, c33 = vZeroI;
                    for (uint32_t i = 0u; i < kKBlkDim; i += 16u) {
                        const int8x16_t vk0 = vld1q_s8(k0 + i), vk1 = vld1q_s8(k1 + i);
                        const int8x16_t vk2 = vld1q_s8(k2 + i), vk3 = vld1q_s8(k3 + i);
                        int8x16_t vq = vld1q_s8(qp0 + i);
                        c00 = vdotq_s32(c00, vq, vk0);
                        c01 = vdotq_s32(c01, vq, vk1);
                        c02 = vdotq_s32(c02, vq, vk2);
                        c03 = vdotq_s32(c03, vq, vk3);
                        vq = vld1q_s8(qp1 + i);
                        c10 = vdotq_s32(c10, vq, vk0);
                        c11 = vdotq_s32(c11, vq, vk1);
                        c12 = vdotq_s32(c12, vq, vk2);
                        c13 = vdotq_s32(c13, vq, vk3);
                        vq = vld1q_s8(qp2 + i);
                        c20 = vdotq_s32(c20, vq, vk0);
                        c21 = vdotq_s32(c21, vq, vk1);
                        c22 = vdotq_s32(c22, vq, vk2);
                        c23 = vdotq_s32(c23, vq, vk3);
                        vq = vld1q_s8(qp3 + i);
                        c30 = vdotq_s32(c30, vq, vk0);
                        c31 = vdotq_s32(c31, vq, vk1);
                        c32 = vdotq_s32(c32, vq, vk2);
                        c33 = vdotq_s32(c33, vq, vk3);
                    }
                    const float32x4_t f0 = vmulq_n_f32(
                        vcvtq_f32_s32(vmaxq_s32(vpaddq_s32(vpaddq_s32(c00, c01), vpaddq_s32(c02, c03)), vZeroI)), sc0);
                    const float32x4_t f1 = vmulq_n_f32(
                        vcvtq_f32_s32(vmaxq_s32(vpaddq_s32(vpaddq_s32(c10, c11), vpaddq_s32(c12, c13)), vZeroI)), sc1);
                    const float32x4_t f2 = vmulq_n_f32(
                        vcvtq_f32_s32(vmaxq_s32(vpaddq_s32(vpaddq_s32(c20, c21), vpaddq_s32(c22, c23)), vZeroI)), sc2);
                    const float32x4_t f3 = vmulq_n_f32(
                        vcvtq_f32_s32(vmaxq_s32(vpaddq_s32(vpaddq_s32(c30, c31), vpaddq_s32(c32, c33)), vZeroI)), sc3);
                    if (h == 0u) {
                        vst1q_f32(outScores[0] + bi, f0);
                        vst1q_f32(outScores[1] + bi, f1);
                        vst1q_f32(outScores[2] + bi, f2);
                        vst1q_f32(outScores[3] + bi, f3);
                    } else if (h < 3u) {
                        vst1q_f32(outScores[0] + bi, vaddq_f32(vld1q_f32(outScores[0] + bi), f0));
                        vst1q_f32(outScores[1] + bi, vaddq_f32(vld1q_f32(outScores[1] + bi), f1));
                        vst1q_f32(outScores[2] + bi, vaddq_f32(vld1q_f32(outScores[2] + bi), f2));
                        vst1q_f32(outScores[3] + bi, vaddq_f32(vld1q_f32(outScores[3] + bi), f3));
                    } else {
                        const float scArr[4] = {blocks[bi + 0u].scale, blocks[bi + 1u].scale, blocks[bi + 2u].scale,
                                                blocks[bi + 3u].scale};
                        const float32x4_t vbSc = vld1q_f32(scArr);
                        vst1q_f32(outScores[0] + bi, vmulq_f32(vaddq_f32(vld1q_f32(outScores[0] + bi), f0), vbSc));
                        vst1q_f32(outScores[1] + bi, vmulq_f32(vaddq_f32(vld1q_f32(outScores[1] + bi), f1), vbSc));
                        vst1q_f32(outScores[2] + bi, vmulq_f32(vaddq_f32(vld1q_f32(outScores[2] + bi), f2), vbSc));
                        vst1q_f32(outScores[3] + bi, vmulq_f32(vaddq_f32(vld1q_f32(outScores[3] + bi), f3), vbSc));
                    }
                }
            }
        }
        b = nAligned4;
    }
    float32x4_t vSc[NQ];
    for (uint32_t r = 0u; r < NQ; ++r)
        vSc[r] = vld1q_f32(qSc[r]);

    for (; b < nBlocks; ++b) {
        if (b + 4u < nBlocks)
            __builtin_prefetch(blocks + b + 4u, 0, 0);
        const float bSc = blocks[b].scale;
        if (bSc == 0.0f) {
            for (uint32_t r = 0u; r < NQ; ++r)
                outScores[r][b] = 0.0f;
            continue;
        }
        const int8_t* kb = blocks[b].q;
        const int8x16_t vk0 = vld1q_s8(kb + 0u), vk1 = vld1q_s8(kb + 16u);
        const int8x16_t vk2 = vld1q_s8(kb + 32u), vk3 = vld1q_s8(kb + 48u);
        const int8x16_t vk4 = vld1q_s8(kb + 64u), vk5 = vld1q_s8(kb + 80u);
        const int8x16_t vk6 = vld1q_s8(kb + 96u), vk7 = vld1q_s8(kb + 112u);

        for (uint32_t r = 0u; r < NQ; ++r) {
            const int8_t *q0 = q8[r][0], *q1 = q8[r][1], *q2 = q8[r][2], *q3 = q8[r][3];
            int32x4_t a0 = vdotq_s32(vZeroI, vld1q_s8(q0 + 0u), vk0);
            int32x4_t a1 = vdotq_s32(vZeroI, vld1q_s8(q1 + 0u), vk0);
            int32x4_t a2 = vdotq_s32(vZeroI, vld1q_s8(q2 + 0u), vk0);
            int32x4_t a3 = vdotq_s32(vZeroI, vld1q_s8(q3 + 0u), vk0);

            a0 = vdotq_s32(a0, vld1q_s8(q0 + 16u), vk1);
            a1 = vdotq_s32(a1, vld1q_s8(q1 + 16u), vk1);
            a2 = vdotq_s32(a2, vld1q_s8(q2 + 16u), vk1);
            a3 = vdotq_s32(a3, vld1q_s8(q3 + 16u), vk1);

            a0 = vdotq_s32(a0, vld1q_s8(q0 + 32u), vk2);
            a1 = vdotq_s32(a1, vld1q_s8(q1 + 32u), vk2);
            a2 = vdotq_s32(a2, vld1q_s8(q2 + 32u), vk2);
            a3 = vdotq_s32(a3, vld1q_s8(q3 + 32u), vk2);

            a0 = vdotq_s32(a0, vld1q_s8(q0 + 48u), vk3);
            a1 = vdotq_s32(a1, vld1q_s8(q1 + 48u), vk3);
            a2 = vdotq_s32(a2, vld1q_s8(q2 + 48u), vk3);
            a3 = vdotq_s32(a3, vld1q_s8(q3 + 48u), vk3);

            a0 = vdotq_s32(a0, vld1q_s8(q0 + 64u), vk4);
            a1 = vdotq_s32(a1, vld1q_s8(q1 + 64u), vk4);
            a2 = vdotq_s32(a2, vld1q_s8(q2 + 64u), vk4);
            a3 = vdotq_s32(a3, vld1q_s8(q3 + 64u), vk4);

            a0 = vdotq_s32(a0, vld1q_s8(q0 + 80u), vk5);
            a1 = vdotq_s32(a1, vld1q_s8(q1 + 80u), vk5);
            a2 = vdotq_s32(a2, vld1q_s8(q2 + 80u), vk5);
            a3 = vdotq_s32(a3, vld1q_s8(q3 + 80u), vk5);

            a0 = vdotq_s32(a0, vld1q_s8(q0 + 96u), vk6);
            a1 = vdotq_s32(a1, vld1q_s8(q1 + 96u), vk6);
            a2 = vdotq_s32(a2, vld1q_s8(q2 + 96u), vk6);
            a3 = vdotq_s32(a3, vld1q_s8(q3 + 96u), vk6);

            a0 = vdotq_s32(a0, vld1q_s8(q0 + 112u), vk7);
            a1 = vdotq_s32(a1, vld1q_s8(q1 + 112u), vk7);
            a2 = vdotq_s32(a2, vld1q_s8(q2 + 112u), vk7);
            a3 = vdotq_s32(a3, vld1q_s8(q3 + 112u), vk7);

            const int32x4_t d4 = vmaxq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), vZeroI);
            outScores[r][b] = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4), vSc[r])) * bSc;
        }
    }
#elif defined(__aarch64__)
    const int32x4_t vZeroI = vdupq_n_s32(0);
    float32x4_t vSc[NQ];
    for (uint32_t r = 0u; r < NQ; ++r)
        vSc[r] = vld1q_f32(qSc[r]);
    for (uint32_t b = 0u; b < nBlocks; ++b) {
        const float bSc = blocks[b].scale;
        if (bSc == 0.0f) {
            for (uint32_t r = 0u; r < NQ; ++r)
                outScores[r][b] = 0.0f;
            continue;
        }
        const int8_t* kb = blocks[b].q;
        int32x4_t acc[NQ][4];
        for (uint32_t r = 0u; r < NQ; ++r)
            for (uint32_t h = 0u; h < 4u; ++h)
                acc[r][h] = vZeroI;
        for (uint32_t i = 0u; i < kKBlkDim; i += 16u) {
            const int8x16_t vk = vld1q_s8(kb + i);
            const int8x8_t vkl = vget_low_s8(vk), vkh = vget_high_s8(vk);
            for (uint32_t r = 0u; r < NQ; ++r) {
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const int8x16_t qv = vld1q_s8(q8[r][h] + i);
                    acc[r][h] = vpadalq_s16(vpadalq_s16(acc[r][h], vmull_s8(vget_low_s8(qv), vkl)),
                                            vmull_s8(vget_high_s8(qv), vkh));
                }
            }
        }
        for (uint32_t r = 0u; r < NQ; ++r) {
            const int32x4_t d4 = vmaxq_s32(
                vpaddq_s32(vpaddq_s32(acc[r][0], acc[r][1]), vpaddq_s32(acc[r][2], acc[r][3])), vZeroI);
            outScores[r][b] = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(d4), vSc[r])) * bSc;
        }
    }
#else
    for (uint32_t b = 0u; b < nBlocks; ++b) {
        const float bSc = blocks[b].scale;
        if (bSc == 0.0f) {
            for (uint32_t r = 0u; r < NQ; ++r)
                outScores[r][b] = 0.0f;
            continue;
        }
        const int8_t* kb = blocks[b].q;
        for (uint32_t r = 0u; r < NQ; ++r) {
            float f[4];
            for (uint32_t h = 0u; h < 4u; ++h) {
                int32_t acc = 0;
                for (uint32_t i = 0u; i < kKBlkDim; ++i) {
                    acc += static_cast<int32_t>(q8[r][h][i]) * static_cast<int32_t>(kb[i]);
                }
                f[h] = (acc > 0) ? (static_cast<float>(acc) * qSc[r][h]) : 0.0f;
            }
            outScores[r][b] = ((f[0] + f[1]) + (f[2] + f[3])) * bSc;
        }
    }
#endif
}

inline void scoreQsaIndexer4HBatch4Q8(const int8_t q8[4][4][kKBlkDim], const float qSc[4][4], const KBlkI8* blocks,
                                      uint32_t nBlocks, float* out0, float* out1, float* out2, float* out3) noexcept
{
    float* const outs[4] = {out0, out1, out2, out3};
    scoreQsaIndexer4HBatchNQ8<4u>(q8, qSc, blocks, nBlocks, outs);
}

inline void scoreQsaIndexer4HBatch4(const float* q4x128_0, const float* q4x128_1, const float* q4x128_2,
                                    const float* q4x128_3, const KBlkI8* blocks, uint32_t nBlocks, float* out0,
                                    float* out1, float* out2, float* out3) noexcept
{
    alignas(64) int8_t q8[4][4][kKBlkDim];
    alignas(16) float qSc[4][4];
    const float* const qs[4] = {q4x128_0, q4x128_1, q4x128_2, q4x128_3};
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t h = 0u; h < 4u; ++h) {
            quantizeQueryI8(qs[r] + h * kKBlkDim, q8[r][h], qSc[r][h]);
        }
    }
    scoreQsaIndexer4HBatch4Q8(q8, qSc, blocks, nBlocks, out0, out1, out2, out3);
}

// Fast 2-pass exact Top-K over non-negative finite scores[0..n) using a 10-bit IEEE-754 radix
// histogram (u >> 21, 1024 bins = 4 KiB) + optional 8-bit refinement + NEON threshold filter.
// Mathematically 100% identical to full std::nth_element with tie-break (score >, idx <);
// outputs kSelect indices sorted in ascending order into outIdx[0..kSelect-1].
inline void selectTopKFastHistogram(const float* scores, uint32_t n, uint32_t kSelect, uint32_t* outIdx,
                                    std::vector<std::pair<float, uint32_t>>& tieBuf) noexcept
{
    if (kSelect == 0u || n == 0u)
        return;
    if (kSelect >= n) {
        for (uint32_t i = 0u; i < n; ++i)
            outIdx[i] = i;
        return;
    }

    uint32_t hist[1024] = {};
    auto toOrderedBin = [](float v) noexcept -> uint32_t {
        uint32_t u = 0u;
        std::memcpy(&u, &v, 4u);
        if (u & 0x80000000u)
            return 0u;
        if (u > 0x7F7FFFFFu)
            u = 0x7F7FFFFFu;
        return u >> 21u;
    };
    uint32_t hi0 = 0u;
    for (; hi0 + 4u <= n; hi0 += 4u) {
        ++hist[toOrderedBin(scores[hi0 + 0u])];
        ++hist[toOrderedBin(scores[hi0 + 1u])];
        ++hist[toOrderedBin(scores[hi0 + 2u])];
        ++hist[toOrderedBin(scores[hi0 + 3u])];
    }
    for (; hi0 < n; ++hi0) {
        ++hist[toOrderedBin(scores[hi0])];
    }

    uint32_t cum = 0u;
    uint32_t threshBin = 0u;
    for (int32_t b = 1023; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (cum + c >= kSelect) {
            threshBin = static_cast<uint32_t>(b);
            break;
        }
        cum += c;
    }

    uint32_t loU = threshBin << 21u;
    uint32_t hiU = (threshBin + 1u) << 21u;

    // Optional 8-bit mantissa refinement when boundary bin is crowded (> 1024 items).
    if (hist[threshBin] > 1024u && threshBin > 0u) {
        uint32_t subHist[256] = {};
        const uint32_t baseLo = loU, baseHi = hiU;
        for (uint32_t i = 0u; i < n; ++i) {
            const float v = scores[i];
            if (v > 0.0f) {
                uint32_t u = 0u;
                std::memcpy(&u, &v, 4u);
                if (u >= baseLo && u < baseHi)
                    ++subHist[(u >> 13u) & 0xFFu];
            }
        }
        uint32_t subBin = 0u;
        for (int32_t sb = 255; sb >= 0; --sb) {
            const uint32_t c = subHist[sb];
            if (cum + c >= kSelect) {
                subBin = static_cast<uint32_t>(sb);
                break;
            }
            cum += c;
        }
        loU = baseLo | (subBin << 13u);
        hiU = loU + (1u << 13u);
    }

    float loF = 0.0f, hiF = 0.0f;
    std::memcpy(&loF, &loU, 4u);
    std::memcpy(&hiF, &hiU, 4u);

    uint32_t nStrict = 0u;
    tieBuf.clear();

    if (loU == 0u) {
        // Boundary is in bin 0 (mostly zeros / tiny subnormals): collect positive scores first,
        // then fill remaining exact tie slots with lowest-index zero entries.
        for (uint32_t i = 0u; i < n; ++i) {
            const float s = scores[i];
            if (s >= hiF) {
                outIdx[nStrict++] = i;
            } else if (s > 0.0f) {
                tieBuf.emplace_back(s, i);
            }
        }
        const uint32_t need = kSelect - nStrict;
        if (tieBuf.size() >= need) {
            auto cmpDesc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            };
            if (tieBuf.size() > need) {
                std::nth_element(tieBuf.begin(), tieBuf.begin() + need, tieBuf.end(), cmpDesc);
            }
            for (uint32_t j = 0u; j < need; ++j)
                outIdx[nStrict + j] = tieBuf[j].second;
        } else {
            uint32_t cur = nStrict;
            for (const auto& p : tieBuf)
                outIdx[cur++] = p.second;
            for (uint32_t i = 0u; i < n && cur < kSelect; ++i) {
                if (scores[i] <= 0.0f)
                    outIdx[cur++] = i;
            }
        }
        std::sort(outIdx, outIdx + kSelect);
        return;
    }

    uint32_t i = 0u;
#if defined(__aarch64__)
    const float32x4_t vLoF = vdupq_n_f32(loF);
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t vx = vld1q_f32(scores + i);
        const uint32x4_t mask = vcgeq_f32(vx, vLoF);
        if (vmaxvq_u32(mask) == 0u)
            continue;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const float s = scores[i + k];
            if (s >= hiF) {
                outIdx[nStrict++] = i + k;
            } else if (s >= loF) {
                tieBuf.emplace_back(s, i + k);
            }
        }
    }
#endif
    for (; i < n; ++i) {
        const float s = scores[i];
        if (s >= hiF) {
            outIdx[nStrict++] = i;
        } else if (s >= loF) {
            tieBuf.emplace_back(s, i);
        }
    }

    const uint32_t need = kSelect - nStrict;
    if (need > 0u) {
        auto cmpDesc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        if (tieBuf.size() > need) {
            std::nth_element(tieBuf.begin(), tieBuf.begin() + need, tieBuf.end(), cmpDesc);
        }
        for (uint32_t j = 0u; j < need; ++j)
            outIdx[nStrict + j] = tieBuf[j].second;
    }
    std::sort(outIdx, outIdx + kSelect);
}

// ============================================================================
// 7. constexpr 256K Memory Budget Verifier (19 GiB Full-Resident & 11 GiB Offload)
// ============================================================================
struct Budget256K {
    // Canonical W3_G128_MTAIL 41-bank constants (matching TOC v6, fmt=11):
    //   expertBytesW3 = 1,277,952 B; 40 x 256 experts = 13,086,228,480 B;
    //   W32 dense trunks + Bank40 = 1,453,735,936 B -> 41-bank total = 14,539,964,416 B (13.541 GiB);
    //   W24 dense trunks + Bank40 (+12.5 MiB align/reloc) = 1,466,257,408 B.
    static constexpr uint64_t kExpertBytesW3 = 1277952ULL;
    static constexpr uint64_t kDenseLmW32Bytes = 1453735936ULL;
    static constexpr uint64_t kDenseLmW24Bytes = 1466257408ULL;
    static constexpr uint64_t kDraftT57BankBytes = 147574784ULL;   // Package::T57 payload
    static constexpr uint64_t kDraftAuxBytes = 524288ULL;          // 512 KiB auxCapacity
    static constexpr uint64_t kDraftStateBytes = 16ULL * kMiB;     // 16 MiB DF2 state
    static constexpr uint64_t kSingleArena8kBytes = 864ULL * kMiB; // 8K single-arena (GDN+qidx+work)
    static constexpr uint64_t kFreeLongPagedHot = 64ULL * kMiB;    // 64 MiB hot ring cache
    static constexpr uint64_t kW32RuntimeOverhead = 828ULL * kMiB; // OMC execs + driver + host buffers
    static constexpr uint64_t kW32CapBytes = 19ULL * kGiB;
    static constexpr uint64_t kW24CapBytes = 11ULL * kGiB;

    uint32_t contextLen;
    uint32_t residentExpertsC;
    bool isW24Offload;
    bool pagedFreeLong;
    uint64_t modelBanksBytes;
    uint64_t draftT57Bytes;
    uint64_t kv4Bytes;
    uint64_t kblkI8Bytes;
    uint64_t singleArenaBytes;
    uint64_t freeLongBytes;
    uint64_t runtimeOverheadBytes;

    static constexpr uint64_t calcModelBanks(uint32_t C, bool w24) noexcept
    {
        return (w24 ? kDenseLmW24Bytes : kDenseLmW32Bytes) + 40ULL * static_cast<uint64_t>(C) * kExpertBytesW3;
    }

    static constexpr uint64_t calcKv4Bytes(uint32_t L) noexcept
    {
        return static_cast<uint64_t>(kQsaLayers) * 2ULL * static_cast<uint64_t>(kQsaKvHeads) *
               static_cast<uint64_t>(L) * sizeof(TokKv4Head256);
    }

    static constexpr uint64_t calcKBlkI8Bytes(uint32_t L) noexcept
    {
        return static_cast<uint64_t>(kQsaLayers) * static_cast<uint64_t>(L / kKBlkTokens) * sizeof(KBlkI8);
    }

    static constexpr uint64_t calcFreeLongRamBytes(uint32_t L) noexcept
    {
        return static_cast<uint64_t>(kDraftLayers) * 2ULL * static_cast<uint64_t>(kDraftKvHeads) *
               static_cast<uint64_t>(L) * sizeof(TokKv4Head128);
    }

    constexpr uint64_t coreBytes() const noexcept
    {
        return modelBanksBytes + draftT57Bytes + kv4Bytes + kblkI8Bytes + singleArenaBytes + freeLongBytes;
    }

    constexpr uint64_t totalBytes() const noexcept { return coreBytes() + runtimeOverheadBytes; }

    constexpr bool fitsCap(uint64_t capBytes) const noexcept { return totalBytes() <= capBytes; }

    static constexpr Budget256K make(uint32_t C, bool w24, bool pagedFl, uint64_t runtimeOverhead = 0ULL,
                                     uint32_t L = kCtx256K, uint64_t pagedHotBytes = kFreeLongPagedHot) noexcept
    {
        const uint64_t flRam = calcFreeLongRamBytes(L);
        return Budget256K{L,
                          C,
                          w24,
                          pagedFl,
                          calcModelBanks(C, w24),
                          kDraftT57BankBytes + kDraftAuxBytes + kDraftStateBytes,
                          calcKv4Bytes(L),
                          calcKBlkI8Bytes(L),
                          kSingleArena8kBytes,
                          pagedFl ? (pagedHotBytes < flRam ? pagedHotBytes : flRam) : flRam,
                          runtimeOverhead};
    }

    static constexpr Budget256K w32FullResidentPaged() noexcept
    {
        return make(256u, false, true, kW32RuntimeOverhead, kCtx256K);
    }

    static constexpr Budget256K w32FullResidentInRam() noexcept
    {
        return make(256u, false, false, kW32RuntimeOverhead, kCtx256K);
    }

    static constexpr Budget256K w24OffloadCore(uint32_t C, bool pagedFl) noexcept
    {
        return make(C, true, pagedFl, 0ULL, kCtx256K);
    }
};

// Compile-time proofs of exact 256K memory budgets:
static_assert(Budget256K::calcModelBanks(256u, false) == 14539964416ULL);
static_assert(Budget256K::calcKv4Bytes(kCtx256K) == 1600ULL * kMiB);
static_assert(Budget256K::calcKBlkI8Bytes(kCtx256K) == 86507520ULL); // 82.5 MiB
static_assert(Budget256K::calcFreeLongRamBytes(kCtx256K) == 400ULL * kMiB);
static_assert(Budget256K::w32FullResidentPaged().fitsCap(Budget256K::kW32CapBytes));
static_assert(Budget256K::w32FullResidentInRam().fitsCap(Budget256K::kW32CapBytes));
// Target window [17.00 GiB .. 17.45 GiB] (17.05 GiB paged, 17.38 GiB full-RAM FreeLong):
static_assert(Budget256K::w32FullResidentPaged().totalBytes() >= 17ULL * kGiB &&
              Budget256K::w32FullResidentInRam().totalBytes() <= 17ULL * kGiB + 460ULL * kMiB);
// W24 11 GiB offload proofs (C=136 in-RAM FreeLong <= 11 GiB; C=145 paged 64 MiB FreeLong <= 11 GiB):
static_assert(Budget256K::w24OffloadCore(136u, false).fitsCap(Budget256K::kW24CapBytes));
static_assert(Budget256K::w24OffloadCore(145u, true).fitsCap(Budget256K::kW24CapBytes));
static_assert(!Budget256K::w24OffloadCore(146u, true).fitsCap(Budget256K::kW24CapBytes));

} // namespace v70kv4
