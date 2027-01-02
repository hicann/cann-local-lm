#pragma once
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include "../common_v70/qwen4_thread.h"
#include <thread>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define DEC70_HAS_NEON 1
#else
#define DEC70_HAS_NEON 0
#endif

#if defined(__OHOS__) && defined(__aarch64__)
#include <sched.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#define DEC70_HAS_FUTEX 1
#else
#define DEC70_HAS_FUTEX 0
#endif

namespace dec70::cpumoe {

static constexpr uint32_t kW3ExpBytes = 1277952u;
static constexpr uint32_t kW3GrpBytes = 12800u;
static constexpr uint32_t kW3SpanBytes = 51200u;
static constexpr uint32_t kW3MtOff = 1228800u;
static constexpr uint32_t kMaxCpuExp = 28u;
static constexpr uint32_t kPoolWorkers = 11u; // + main coordinator (c16) = up to 12 Big+Mid cores

inline float fp16ToF32(uint16_t h) noexcept
{
#if DEC70_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
#else
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u)
            bits = sign;
        else {
            uint32_t e = 127u - 14u, m = mant;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

inline int8_t quantRintS8(float v) noexcept
{
    const float r = std::nearbyintf(v);
    if (r >= 127.0f)
        return 127;
    if (r <= -128.0f)
        return -128;
    return static_cast<int8_t>(r);
}

#if DEC70_HAS_NEON
inline float32x4_t fastExpF32x4(float32x4_t x) noexcept
{
    x = vmaxq_f32(vdupq_n_f32(-40.0f), vminq_f32(vdupq_n_f32(40.0f), x));
    const float32x4_t invLn2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2Hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2Lo = vdupq_n_f32(1.428606765330187e-6f);
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, invLn2));
    int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2Hi), kf, ln2Lo);
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t pow2 = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2));
}
#endif

inline void quantAndDeinterleaveRow(const float* __restrict__ xF32, uint32_t K, int8_t* __restrict__ aEven,
                                    int8_t* __restrict__ aOdd, float* __restrict__ gsum16, float& outScale) noexcept
{
    float mx = 0.0f;
#if DEC70_HAS_NEON
    float32x4_t vmx = vdupq_n_f32(0.0f);
    for (uint32_t k = 0; k < K; k += 4u) {
        vmx = vmaxq_f32(vmx, vabsq_f32(vld1q_f32(xF32 + k)));
    }
    mx = vmaxvq_f32(vmx);
#else
    for (uint32_t k = 0; k < K; ++k)
        mx = std::max(mx, std::fabs(xF32[k]));
#endif
    if (mx < 1e-6f)
        mx = 1e-6f;
    outScale = mx / 127.0f;
    const float inv = 127.0f / mx;

    alignas(64) int8_t qRow[2048];
#if DEC70_HAS_NEON
    const float32x4_t vInv = vdupq_n_f32(inv);
    for (uint32_t k = 0; k < K; k += 16u) {
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xF32 + k + 0u), vInv));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xF32 + k + 4u), vInv));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xF32 + k + 8u), vInv));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xF32 + k + 12u), vInv));
        int16x8_t s0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t s1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(qRow + k, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
    }
    for (uint32_t k = 0; k < K; k += 32u) {
        int8x16_t a0 = vld1q_s8(qRow + k);
        int8x16_t a1 = vld1q_s8(qRow + k + 16u);
        vst1q_s8(aEven + (k >> 1), vuzp1q_s8(a0, a1));
        vst1q_s8(aOdd + (k >> 1), vuzp2q_s8(a0, a1));
    }
#else
    for (uint32_t k = 0; k < K; ++k)
        qRow[k] = quantRintS8(xF32[k] * inv);
    for (uint32_t k = 0; k < K; k += 2u) {
        aEven[k >> 1] = qRow[k];
        aOdd[k >> 1] = qRow[k + 1u];
    }
#endif
    if (gsum16) {
        const uint32_t nG = K >> 7;
        for (uint32_t g = 0; g < nG; ++g) {
            int32_t sum = 0;
            const int8_t* p = qRow + g * 128u;
#if DEC70_HAS_NEON
            int16x8_t s16 = vdupq_n_s16(0);
            for (uint32_t i = 0; i < 128u; i += 16u)
                s16 = vpadalq_s8(s16, vld1q_s8(p + i));
            sum = vaddlvq_s16(s16);
#else
            for (uint32_t i = 0; i < 128u; ++i)
                sum += int32_t(p[i]);
#endif
#if DEC70_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            gsum16[g] = static_cast<float>(static_cast<__fp16>(static_cast<float>(sum) * 0.0625f));
#else
            gsum16[g] = static_cast<float>(sum) * 0.0625f;
#endif
        }
    }
}

// Zero-temp-buffer streaming 0x77/0x88 W3 unpack + ARMv8.2 SDOT for a single G128 group (256 cols x 128 K, B=1).
// Vectorized [8 p][8 c][4 j] acc buffer eliminates all 512 scalar vgetq_lane_s32 stalls per group!
// Matches NPU dav-l300 FP16 group accumulation (FixL0cToUb_Direct /512 -> FP16 -> VfDrainW3_F16_Acc).
inline void w3GroupB1AccumF16(const int8_t* __restrict__ aEven, const int8_t* __restrict__ aOdd,
                              const uint8_t* __restrict__ src12K8, uint16_t* __restrict__ y256H, bool init) noexcept
{
    alignas(64) int32_t acc[256];
#if DEC70_HAS_NEON && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const uint8x16_t m07 = vdupq_n_u8(0x07u);
    const uint8x16_t m44 = vdupq_n_u8(0x44u);
    const uint8x16_t m22 = vdupq_n_u8(0x22u);
    const uint8x16_t m11 = vdupq_n_u8(0x11u);
    const int8x16_t ae0 = vld1q_s8(aEven + 0u), ao0 = vld1q_s8(aOdd + 0u);
    const int8x16_t ae1 = vld1q_s8(aEven + 16u), ao1 = vld1q_s8(aOdd + 16u);
    const int8x16_t ae2 = vld1q_s8(aEven + 32u), ao2 = vld1q_s8(aOdd + 32u);
    const int8x16_t ae3 = vld1q_s8(aEven + 48u), ao3 = vld1q_s8(aOdd + 48u);

    auto dotCol = [&](uint8x16_t b0, uint8x16_t b1, int8x16_t xe0, int8x16_t xo0, int8x16_t xe1,
                      int8x16_t xo1) -> int32x4_t {
        int8x16_t w0e = vreinterpretq_s8_u8(vandq_u8(b0, m07));
        int8x16_t w0o = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b0, 4), m07));
        int8x16_t w1e = vreinterpretq_s8_u8(vandq_u8(b1, m07));
        int8x16_t w1o = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b1, 4), m07));
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), xe0, w0e);
        s = vdotq_s32(s, xo0, w0o);
        s = vdotq_s32(s, xe1, w1e);
        return vdotq_s32(s, xo1, w1o);
    };

    for (uint32_t p = 0u; p < 8u; ++p) {
        const uint8_t* s0 = src12K8 + p * 768u;
        const uint8_t* s1 = s0 + 256u;
        const uint8_t* s2 = s0 + 512u;
        __builtin_prefetch(s0 + 768u, 0, 0);
        __builtin_prefetch(s0 + 960u, 0, 0);
        __builtin_prefetch(s0 + 1152u, 0, 0);
        __builtin_prefetch(s0 + 1344u, 0, 0);
        int32_t* d0 = acc + p * 32u;
        for (uint32_t c = 0u; c < 8u; ++c) {
            const uint32_t off = c * 32u;
            uint8x16_t a0a = vld1q_u8(s0 + off), a0b = vld1q_u8(s0 + off + 16u);
            uint8x16_t a1a = vld1q_u8(s1 + off), a1b = vld1q_u8(s1 + off + 16u);
            uint8x16_t a2a = vld1q_u8(s2 + off), a2b = vld1q_u8(s2 + off + 16u);
            uint8x16_t a3a = vorrq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(a0a, 1), m44), vandq_u8(vshrq_n_u8(a1a, 2), m22)),
                                      vandq_u8(vshrq_n_u8(a2a, 3), m11));
            uint8x16_t a3b = vorrq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(a0b, 1), m44), vandq_u8(vshrq_n_u8(a1b, 2), m22)),
                                      vandq_u8(vshrq_n_u8(a2b, 3), m11));
            int32x4_t r0 = dotCol(a0a, a0b, ae0, ao0, ae1, ao1);
            int32x4_t r1 = dotCol(a1a, a1b, ae0, ao0, ae1, ao1);
            int32x4_t r2 = dotCol(a2a, a2b, ae0, ao0, ae1, ao1);
            int32x4_t r3 = dotCol(a3a, a3b, ae0, ao0, ae1, ao1);
            vst1q_s32(d0 + c * 4u, vpaddq_s32(vpaddq_s32(r0, r1), vpaddq_s32(r2, r3)));
        }
    }
    const __fp16* scPtr = reinterpret_cast<const __fp16*>(src12K8 + 12288u);
    __fp16* yH = reinterpret_cast<__fp16*>(y256H);
    const float32x4_t inv512 = vdupq_n_f32(1.0f / 512.0f);
    for (uint32_t p = 0u; p < 8u; ++p) {
        const uint8_t* s0 = src12K8 + (p + 8u) * 768u;
        const uint8_t* s1 = s0 + 256u;
        const uint8_t* s2 = s0 + 512u;
        __builtin_prefetch(s0 + 768u, 0, 0);
        __builtin_prefetch(s0 + 960u, 0, 0);
        __builtin_prefetch(s0 + 1152u, 0, 0);
        __builtin_prefetch(s0 + 1344u, 0, 0);
        int32_t* d0 = acc + p * 32u;
        int32x4_t v[8];
        for (uint32_t c = 0u; c < 8u; ++c) {
            const uint32_t off = c * 32u;
            uint8x16_t a0a = vld1q_u8(s0 + off), a0b = vld1q_u8(s0 + off + 16u);
            uint8x16_t a1a = vld1q_u8(s1 + off), a1b = vld1q_u8(s1 + off + 16u);
            uint8x16_t a2a = vld1q_u8(s2 + off), a2b = vld1q_u8(s2 + off + 16u);
            uint8x16_t a3a = vorrq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(a0a, 1), m44), vandq_u8(vshrq_n_u8(a1a, 2), m22)),
                                      vandq_u8(vshrq_n_u8(a2a, 3), m11));
            uint8x16_t a3b = vorrq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(a0b, 1), m44), vandq_u8(vshrq_n_u8(a1b, 2), m22)),
                                      vandq_u8(vshrq_n_u8(a2b, 3), m11));
            int32x4_t r0 = dotCol(a0a, a0b, ae2, ao2, ae3, ao3);
            int32x4_t r1 = dotCol(a1a, a1b, ae2, ao2, ae3, ao3);
            int32x4_t r2 = dotCol(a2a, a2b, ae2, ao2, ae3, ao3);
            int32x4_t r3 = dotCol(a3a, a3b, ae2, ao2, ae3, ao3);
            v[c] = vaddq_s32(vld1q_s32(d0 + c * 4u), vpaddq_s32(vpaddq_s32(r0, r1), vpaddq_s32(r2, r3)));
        }
        // In-register 4x4 transpose of v[0..3] and v[4..7] -> contiguous 8-wide FP16 accumulators!
        int32x4_t t0 = vtrn1q_s32(v[0], v[1]), t1 = vtrn2q_s32(v[0], v[1]);
        int32x4_t t2 = vtrn1q_s32(v[2], v[3]), t3 = vtrn2q_s32(v[2], v[3]);
        int32x4_t u0 = vtrn1q_s32(v[4], v[5]), u1 = vtrn2q_s32(v[4], v[5]);
        int32x4_t u2 = vtrn1q_s32(v[6], v[7]), u3 = vtrn2q_s32(v[6], v[7]);
        const uint32_t base = p * 32u;
        auto drain8 = [&](uint32_t off, int32x4_t lo, int32x4_t hi) {
            float16x8_t p8 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(lo), inv512)),
                                          vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(hi), inv512)));
            float16x8_t sh = vld1q_f16(scPtr + base + off);
            float16x8_t nxt = init ? vmulq_f16(p8, sh) : vfmaq_f16(vld1q_f16(yH + base + off), p8, sh);
            vst1q_f16(yH + base + off, nxt);
        };
        drain8(0u, vcombine_s32(vget_low_s32(t0), vget_low_s32(t2)), vcombine_s32(vget_low_s32(u0), vget_low_s32(u2)));
        drain8(8u, vcombine_s32(vget_low_s32(t1), vget_low_s32(t3)), vcombine_s32(vget_low_s32(u1), vget_low_s32(u3)));
        drain8(16u, vcombine_s32(vget_high_s32(t0), vget_high_s32(t2)),
               vcombine_s32(vget_high_s32(u0), vget_high_s32(u2)));
        drain8(24u, vcombine_s32(vget_high_s32(t1), vget_high_s32(t3)),
               vcombine_s32(vget_high_s32(u1), vget_high_s32(u3)));
    }
#else
    std::memset(acc, 0, sizeof(acc));
    for (uint32_t kf = 0u; kf < 2u; ++kf) {
        const int8_t* ae = aEven + kf * 32u;
        const int8_t* ao = aOdd + kf * 32u;
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint8_t* s0 = src12K8 + (kf * 8u + p) * 768u;
            const uint8_t *s1 = s0 + 256u, *s2 = s0 + 512u;
            int32_t* d0 = acc + p * 32u;
            for (uint32_t c = 0u; c < 8u; ++c) {
                int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint8_t b0 = s0[c * 32u + i], b1 = s1[c * 32u + i], b2 = s2[c * 32u + i];
                    const uint8_t b3 = uint8_t(((b0 >> 1) & 0x44u) | ((b1 >> 2) & 0x22u) | ((b2 >> 3) & 0x11u));
                    const int32_t xe = ae[i], xo = ao[i];
                    r0 += xe * int32_t(b0 & 7u) + xo * int32_t((b0 >> 4) & 7u);
                    r1 += xe * int32_t(b1 & 7u) + xo * int32_t((b1 >> 4) & 7u);
                    r2 += xe * int32_t(b2 & 7u) + xo * int32_t((b2 >> 4) & 7u);
                    r3 += xe * int32_t(b3 & 7u) + xo * int32_t((b3 >> 4) & 7u);
                }
                d0[c + 0u] += r0;
                d0[c + 8u] += r1;
                d0[c + 16u] += r2;
                d0[c + 24u] += r3;
            }
        }
    }
    const uint16_t* scPtr = reinterpret_cast<const uint16_t*>(src12K8 + 12288u);
    for (uint32_t n = 0u; n < 256u; ++n) {
        const float v = float(acc[n]) * (fp16ToF32(scPtr[n]) * (1.0f / 512.0f));
        const float tot = init ? v : (fp16ToF32(y256H[n]) + v);
        uint32_t fbits;
        std::memcpy(&fbits, &tot, 4);
        uint32_t sign = (fbits >> 16) & 0x8000u;
        int32_t exp = int32_t((fbits >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (fbits & 0x7FFFFFu) >> 13;
        y256H[n] = (exp <= 0) ? uint16_t(sign) :
                                (exp >= 31 ? uint16_t(sign | 0x7C00u) : uint16_t(sign | (uint32_t(exp) << 10) | mant));
    }
#endif
}

// Fine-grained sub-expert helpers for zero-tail work-stealing across 8+ Big cores:
// 4x Gate/Up tiles (200 KiB each) + SiLU/quant + 4x Down tile pairs (100 KiB each).
inline void runW3ExpertGuTileNeon(const uint8_t* __restrict__ expBase, uint32_t nt, const int8_t* __restrict__ aEven,
                                  const int8_t* __restrict__ aOdd, const float* __restrict__ gsumIn, float xSc,
                                  float* __restrict__ dst256) noexcept
{
    alignas(64) uint16_t tileH[256];
    const uint8_t* ntBase = expBase + size_t(nt) * 4u * kW3SpanBytes;
    for (uint32_t g = 0u; g < 16u; ++g) {
        w3GroupB1AccumF16(aEven + g * 64u, aOdd + g * 64u, ntBase + size_t(g) * kW3GrpBytes, tileH, g == 0u);
    }
    const uint16_t* mTile = reinterpret_cast<const uint16_t*>(expBase + kW3MtOff) + size_t(nt) * 4096u;
#if DEC70_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t gs0 = vld1q_f32(gsumIn + 0u), gs1 = vld1q_f32(gsumIn + 4u);
    float32x4_t gs2 = vld1q_f32(gsumIn + 8u), gs3 = vld1q_f32(gsumIn + 12u);
    const __fp16* thPtr = reinterpret_cast<const __fp16*>(tileH);
    for (uint32_t n = 0u; n < 256u; ++n) {
        const __fp16* mn = reinterpret_cast<const __fp16*>(mTile + n * 16u);
        float16x8_t m0 = vld1q_f16(mn), m1 = vld1q_f16(mn + 8u);
        float32x4_t s = vmulq_f32(vcvt_f32_f16(vget_low_f16(m0)), gs0);
        s = vfmaq_f32(s, vcvt_f32_f16(vget_high_f16(m0)), gs1);
        s = vfmaq_f32(s, vcvt_f32_f16(vget_low_f16(m1)), gs2);
        s = vfmaq_f32(s, vcvt_f32_f16(vget_high_f16(m1)), gs3);
        __fp16 sumH = thPtr[n] + static_cast<__fp16>(vaddvq_f32(s));
        dst256[n] = static_cast<float>(sumH) * xSc;
    }
#else
    for (uint32_t n = 0u; n < 256u; ++n) {
        const uint16_t* mn = mTile + n * 16u;
        float add = 0.0f;
        for (uint32_t g = 0u; g < 16u; ++g)
            add += gsumIn[g] * fp16ToF32(mn[g]);
        dst256[n] = (fp16ToF32(tileH[n]) + add) * xSc;
    }
#endif
}

inline void runW3ExpertSiluQuantNeon(const float* __restrict__ gu1024, int8_t* __restrict__ actEven256,
                                     int8_t* __restrict__ actOdd256, float* __restrict__ gsumAct4,
                                     float& actSc) noexcept
{
    alignas(64) float actF[512];
#if DEC70_HAS_NEON
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    for (uint32_t i = 0u; i < 512u; i += 4u) {
        float32x4_t gv = vld1q_f32(gu1024 + i);
        float32x4_t uv = vld1q_f32(gu1024 + 512u + i);
        float32x4_t denom = vaddq_f32(vOne, fastExpF32x4(vnegq_f32(gv)));
        vst1q_f32(actF + i, vmulq_f32(vdivq_f32(gv, denom), uv));
    }
#else
    for (uint32_t i = 0u; i < 512u; ++i) {
        float g = gu1024[i];
        float gc = (g < -40.0f) ? -40.0f : (g > 40.0f ? 40.0f : g);
        actF[i] = (g / (1.0f + std::exp(-gc))) * gu1024[512u + i];
    }
#endif
    quantAndDeinterleaveRow(actF, 512u, actEven256, actOdd256, gsumAct4, actSc);
}

inline void runW3ExpertDnPairNeon(const uint8_t* __restrict__ expBase, uint32_t q, const int8_t* __restrict__ actEven,
                                  const int8_t* __restrict__ actOdd, const float* __restrict__ gsumAct, float rowScale,
                                  float* __restrict__ dstOut512, bool addToDst) noexcept
{
    alignas(64) uint16_t tileH[256];
    const uint8_t* dnBase = expBase + 16u * kW3SpanBytes; // 819,200
    const uint16_t* mDnAll = reinterpret_cast<const uint16_t*>(expBase + kW3MtOff + 32768u);
    for (uint32_t d = 0u; d < 2u; ++d) {
        const uint32_t nt = q * 2u + d;
        const uint8_t* ntBase = dnBase + size_t(nt) * kW3SpanBytes;
        for (uint32_t g = 0u; g < 4u; ++g) {
            w3GroupB1AccumF16(actEven + g * 64u, actOdd + g * 64u, ntBase + size_t(g) * kW3GrpBytes, tileH, g == 0u);
        }
        const uint16_t* mNt = mDnAll + size_t(nt) * 1024u;
        float* outPtr = dstOut512 + d * 256u;
#if DEC70_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float16x8_t vg0 = vdupq_n_f16(static_cast<__fp16>(gsumAct[0]));
        const float16x8_t vg1 = vdupq_n_f16(static_cast<__fp16>(gsumAct[1]));
        const float16x8_t vg2 = vdupq_n_f16(static_cast<__fp16>(gsumAct[2]));
        const float16x8_t vg3 = vdupq_n_f16(static_cast<__fp16>(gsumAct[3]));
        const float32x4_t vrs = vdupq_n_f32(rowScale);
        const __fp16* thPtr = reinterpret_cast<const __fp16*>(tileH);
        for (uint32_t c = 0u; c < 256u; c += 8u) {
            float16x8_t yh = vld1q_f16(thPtr + c);
            yh = vfmaq_f16(yh, vld1q_f16(reinterpret_cast<const __fp16*>(mNt + 0u + c)), vg0);
            yh = vfmaq_f16(yh, vld1q_f16(reinterpret_cast<const __fp16*>(mNt + 256u + c)), vg1);
            yh = vfmaq_f16(yh, vld1q_f16(reinterpret_cast<const __fp16*>(mNt + 512u + c)), vg2);
            yh = vfmaq_f16(yh, vld1q_f16(reinterpret_cast<const __fp16*>(mNt + 768u + c)), vg3);
            float32x4_t yLo = vcvt_f32_f16(vget_low_f16(yh));
            float32x4_t yHi = vcvt_f32_f16(vget_high_f16(yh));
            if (addToDst) {
                vst1q_f32(outPtr + c, vfmaq_f32(vld1q_f32(outPtr + c), yLo, vrs));
                vst1q_f32(outPtr + c + 4u, vfmaq_f32(vld1q_f32(outPtr + c + 4u), yHi, vrs));
            } else {
                vst1q_f32(outPtr + c, vmulq_f32(yLo, vrs));
                vst1q_f32(outPtr + c + 4u, vmulq_f32(yHi, vrs));
            }
        }
#else
        for (uint32_t c = 0u; c < 256u; ++c) {
            float v = fp16ToF32(tileH[c]) + gsumAct[0] * fp16ToF32(mNt[0u + c]) +
                      gsumAct[1] * fp16ToF32(mNt[256u + c]) + gsumAct[2] * fp16ToF32(mNt[512u + c]) +
                      gsumAct[3] * fp16ToF32(mNt[768u + c]);
            outPtr[c] = addToDst ? (outPtr[c] + v * rowScale) : (v * rowScale);
        }
#endif
    }
}

// Compute ONE B=1 W3_G128_MTAIL expert from pre-quantized row (aEven[1024], aOdd[1024], gsumIn[16], xSc)
// and write gateWeight * out[2048] into dstOut[2048].
inline void runW3ExpertB1Neon(const uint8_t* __restrict__ expBase, const int8_t* __restrict__ aEven,
                              const int8_t* __restrict__ aOdd, const float* __restrict__ gsumIn, float xSc,
                              float gateWeight, float* __restrict__ dstOut, bool addToDst) noexcept
{
    alignas(64) float gu[1024];
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        runW3ExpertGuTileNeon(expBase, nt, aEven, aOdd, gsumIn, xSc, gu + nt * 256u);
    }
    alignas(64) int8_t actEven[256], actOdd[256];
    alignas(64) float gsumAct[4];
    float actSc = 0.0f;
    runW3ExpertSiluQuantNeon(gu, actEven, actOdd, gsumAct, actSc);
    const float rowScale = gateWeight * actSc;
    for (uint32_t q = 0u; q < 4u; ++q) {
        runW3ExpertDnPairNeon(expBase, q, actEven, actOdd, gsumAct, rowScale, dstOut + q * 512u, addToDst);
    }
}

// Ring-4 fine-grained work-stealing FUTEX-backed pool for W3_G128 B=1 MoE co-execution.
// - Fine-grained 4xGU (200 KiB) + 4xDN (100 KiB) lock-free work-stealing cuts wave tail imbalance from ~250 us to ~20
// us!
// - Workers spin in-step and sleep on SYS_futex between steps (endStep()) -> ZERO idle heat / ZERO thermal throttle!
class CpuMoePool {
    static constexpr uint32_t kRing = 4u;
    struct alignas(64) Slot {
        std::atomic<uint64_t> gen{0};
        const uint8_t* bank = nullptr;
        const float* xPtr = nullptr;
        float* outCpu = nullptr;
        uint32_t S = 0;
        uint32_t nUTok = 0;
        uint32_t uToks[8]{};
        uint32_t nCpu = 0;
        uint32_t eids[kMaxCpuExp]{};
        uint32_t toks[kMaxCpuExp]{};
        float weights[kMaxCpuExp]{};
        bool (*flushFn)(void*, uint64_t) = nullptr;
        std::atomic<uint32_t> nextQuant{0};
        std::atomic<uint32_t> quantDone{0};
        std::atomic<uint32_t> nextGu{0};
        std::atomic<uint32_t> dnPush{0};
        std::atomic<uint32_t> nextDn{0};
        std::atomic<uint32_t> dnDone{0};
        std::atomic<uint32_t> nextSum{0};
        std::atomic<uint32_t> sumDone{0};
        std::atomic<uint32_t> expGuDone[kMaxCpuExp]{};
        std::atomic<uint32_t> dnReady[kMaxCpuExp * 4u]{};
        alignas(64) int8_t aEven[8][1024]{};
        alignas(64) int8_t aOdd[8][1024]{};
        alignas(64) float gsumIn[8][16]{};
        alignas(64) float xSc[8]{};
        alignas(64) float expGu[kMaxCpuExp][1024]{};
        alignas(64) int8_t expActEven[kMaxCpuExp][256]{};
        alignas(64) int8_t expActOdd[kMaxCpuExp][256]{};
        alignas(64) float expGsumAct[kMaxCpuExp][4]{};
        alignas(64) float expRowScale[kMaxCpuExp]{};
        alignas(64) float expOut[kMaxCpuExp][2048]{};
    };

    Slot slots_[kRing]{};
    std::mutex mtx_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> activeWorkers_{0}; // 0 when between steps -> workers sleep on FUTEX!
    std::atomic<uint64_t> jobGen_{0};
    alignas(64) std::atomic<uint32_t> futexSeq_{0};
    ::cann_local_lm::qwen4::LargeStackThread workers_[kPoolWorkers];

    void wakeAll() noexcept
    {
        futexSeq_.fetch_add(1u, std::memory_order_release);
#if DEC70_HAS_FUTEX
        (void)syscall(SYS_futex, reinterpret_cast<uint32_t*>(&futexSeq_), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr,
                      0);
#else
        {
            std::lock_guard<std::mutex> lk(mtx_);
        }
        cv_.notify_all();
#endif
    }

    void runSlotWork(Slot& s, uint64_t myGen) noexcept
    {
        for (;;) {
            if (s.gen.load(std::memory_order_acquire) != myGen)
                return;
            const uint32_t qi = s.nextQuant.fetch_add(1u, std::memory_order_relaxed);
            if (qi >= s.nUTok)
                break;
            const uint32_t t = s.uToks[qi];
            quantAndDeinterleaveRow(s.xPtr + size_t(t) * 2048u, 2048u, s.aEven[t], s.aOdd[t], s.gsumIn[t], s.xSc[t]);
            s.quantDone.fetch_add(1u, std::memory_order_release);
        }
        while (s.quantDone.load(std::memory_order_acquire) < s.nUTok) {
            if (stop_.load(std::memory_order_relaxed) || s.gen.load(std::memory_order_acquire) != myGen)
                return;
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }

        const uint32_t totalGu = s.nCpu * 4u;
        for (;;) {
            if (s.gen.load(std::memory_order_acquire) != myGen)
                return;
            const uint32_t gi = s.nextGu.fetch_add(1u, std::memory_order_relaxed);
            if (gi >= totalGu)
                break;
            const uint32_t e = gi >> 2u;
            const uint32_t nt = gi & 3u;
            const uint32_t t = s.toks[e];
            runW3ExpertGuTileNeon(s.bank + size_t(s.eids[e]) * kW3ExpBytes, nt, s.aEven[t], s.aOdd[t], s.gsumIn[t],
                                  s.xSc[t], s.expGu[e] + nt * 256u);
            if (s.expGuDone[e].fetch_add(1u, std::memory_order_acq_rel) == 3u) {
                float actSc = 0.0f;
                runW3ExpertSiluQuantNeon(s.expGu[e], s.expActEven[e], s.expActOdd[e], s.expGsumAct[e], actSc);
                s.expRowScale[e] = s.weights[e] * actSc;
                const uint32_t base = s.dnPush.fetch_add(4u, std::memory_order_relaxed);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    s.dnReady[base + q].store(0x80000000u | (e << 2u) | q, std::memory_order_release);
                }
            }
        }

        const uint32_t totalDn = s.nCpu * 4u;
        for (;;) {
            if (s.gen.load(std::memory_order_acquire) != myGen)
                return;
            const uint32_t d = s.nextDn.fetch_add(1u, std::memory_order_relaxed);
            if (d >= totalDn)
                break;
            uint32_t item = 0u;
            while (((item = s.dnReady[d].load(std::memory_order_acquire)) & 0x80000000u) == 0u) {
                if (stop_.load(std::memory_order_relaxed) || s.gen.load(std::memory_order_acquire) != myGen)
                    return;
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
            }
            const uint32_t e = (item >> 2u) & 0xFFu;
            const uint32_t q = item & 3u;
            runW3ExpertDnPairNeon(s.bank + size_t(s.eids[e]) * kW3ExpBytes, q, s.expActEven[e], s.expActOdd[e],
                                  s.expGsumAct[e], s.expRowScale[e], s.expOut[e] + q * 512u, false);
            s.dnDone.fetch_add(1u, std::memory_order_release);
        }
        while (s.dnDone.load(std::memory_order_acquire) < totalDn) {
            if (stop_.load(std::memory_order_relaxed) || s.gen.load(std::memory_order_acquire) != myGen)
                return;
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        for (;;) {
            if (s.gen.load(std::memory_order_acquire) != myGen)
                return;
            const uint32_t si = s.nextSum.fetch_add(1u, std::memory_order_relaxed);
            if (si >= s.S)
                break;
            float* dst = s.outCpu + size_t(si) * 2048u;
            bool first = true;
            for (uint32_t idx = 0u; idx < s.nCpu; ++idx) {
                if (s.toks[idx] != si)
                    continue;
                const float* src = s.expOut[idx];
                if (first) {
                    std::memcpy(dst, src, 2048u * sizeof(float));
                    first = false;
                } else {
#if DEC70_HAS_NEON
                    for (uint32_t k = 0u; k < 2048u; k += 4u) {
                        vst1q_f32(dst + k, vaddq_f32(vld1q_f32(dst + k), vld1q_f32(src + k)));
                    }
#else
                    for (uint32_t k = 0u; k < 2048u; ++k)
                        dst[k] += src[k];
#endif
                }
            }
            if (first)
                std::memset(dst, 0, 2048u * sizeof(float));
            if (s.flushFn)
                (void)s.flushFn(dst, 2048u * sizeof(float));
            s.sumDone.fetch_add(1u, std::memory_order_release);
        }
    }

public:
    CpuMoePool()
    {
        for (uint32_t w = 0u; w < kPoolWorkers; ++w) {
            workers_[w] = ::cann_local_lm::qwen4::LargeStackThread([this, w]() {
#if defined(__OHOS__) && defined(__aarch64__)
                // Workers 0..6 stay strictly on 8 Big cores {19,18,17,16,15,13,12,10};
                // workers 7..10 float across Big+Mid {19..15,13,12,10,9,8,7,6} ONLY when activeWorkers_ > w!
                cpu_set_t mask;
                CPU_ZERO(&mask);
                if (w < 7u) {
                    for (int c : {19, 18, 17, 16, 15, 13, 12, 10})
                        CPU_SET(c, &mask);
                } else {
                    for (int c : {19, 18, 17, 16, 15, 13, 12, 10, 9, 8, 7, 6})
                        CPU_SET(c, &mask);
                }
                (void)sched_setaffinity(0, sizeof(mask), &mask);
#endif
                uint64_t seenGen = 0u;
                uint32_t idleSpins = 0u;
                for (;;) {
                    if (w >= activeWorkers_.load(std::memory_order_acquire)) {
                        if (stop_.load(std::memory_order_acquire))
                            return;
#if DEC70_HAS_FUTEX
                        const uint32_t seq = futexSeq_.load(std::memory_order_acquire);
                        if (w < activeWorkers_.load(std::memory_order_acquire) || stop_.load(std::memory_order_acquire))
                            continue;
                        (void)syscall(SYS_futex, reinterpret_cast<uint32_t*>(&futexSeq_), FUTEX_WAIT_PRIVATE, seq,
                                      nullptr, nullptr, 0);
#else
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_.wait(lk, [&] {
                            return stop_.load(std::memory_order_relaxed) ||
                                   w < activeWorkers_.load(std::memory_order_acquire);
                        });
#endif
                        if (stop_.load(std::memory_order_acquire))
                            return;
                        seenGen = jobGen_.load(std::memory_order_acquire);
                        idleSpins = 0u;
                        continue;
                    }
                    const uint64_t g = jobGen_.load(std::memory_order_acquire);
                    if (g != seenGen) {
                        seenGen = g;
                        idleSpins = 0u;
                        runSlotWork(slots_[g & (kRing - 1u)], g);
                    } else {
                        if (stop_.load(std::memory_order_relaxed))
                            return;
                        if (++idleSpins > 8192u) {
                            std::this_thread::yield();
                        } else {
#if defined(__aarch64__)
                            asm volatile("yield" ::: "memory");
#endif
                        }
                    }
                }
            });
        }
    }

    ~CpuMoePool()
    {
        stop_.store(true, std::memory_order_release);
        activeWorkers_.store(kPoolWorkers, std::memory_order_release);
        wakeAll();
        for (auto& th : workers_)
            if (th.joinable())
                th.join();
    }

    void beginStep(uint32_t nWorkers = 8u) noexcept
    {
        if (nWorkers > kPoolWorkers)
            nWorkers = kPoolWorkers;
        activeWorkers_.store(nWorkers, std::memory_order_release);
        wakeAll();
    }
    void endStep() noexcept { activeWorkers_.store(0u, std::memory_order_release); }

    void dispatchLayer(const uint8_t* bank, const float* xPtr, float* outCpu, uint32_t S, uint32_t nUTok,
                       const uint32_t* uToks, uint32_t nCpu, const uint32_t* eids, const uint32_t* toks,
                       const float* weights, bool (*flushFn)(void*, uint64_t)) noexcept
    {
        const uint64_t g = jobGen_.load(std::memory_order_relaxed) + 1u;
        Slot& s = slots_[g & (kRing - 1u)];
        s.bank = bank;
        s.xPtr = xPtr;
        s.outCpu = outCpu;
        s.S = S;
        s.nUTok = nUTok;
        std::memcpy(s.uToks, uToks, nUTok * sizeof(uint32_t));
        s.nCpu = nCpu;
        std::memcpy(s.eids, eids, nCpu * sizeof(uint32_t));
        std::memcpy(s.toks, toks, nCpu * sizeof(uint32_t));
        std::memcpy(s.weights, weights, nCpu * sizeof(float));
        s.flushFn = flushFn;
        s.nextQuant.store(0u, std::memory_order_relaxed);
        s.quantDone.store(0u, std::memory_order_relaxed);
        s.nextGu.store(0u, std::memory_order_relaxed);
        s.dnPush.store(0u, std::memory_order_relaxed);
        s.nextDn.store(0u, std::memory_order_relaxed);
        s.dnDone.store(0u, std::memory_order_relaxed);
        for (uint32_t e = 0u; e < nCpu; ++e)
            s.expGuDone[e].store(0u, std::memory_order_relaxed);
        for (uint32_t d = 0u; d < nCpu * 4u; ++d)
            s.dnReady[d].store(0u, std::memory_order_relaxed);
        s.nextSum.store(0u, std::memory_order_relaxed);
        s.sumDone.store(0u, std::memory_order_relaxed);
        s.gen.store(g, std::memory_order_release);
        jobGen_.store(g, std::memory_order_release);
        runSlotWork(s, g);
        while (s.sumDone.load(std::memory_order_acquire) < S) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }
};

} // namespace dec70::cpumoe
