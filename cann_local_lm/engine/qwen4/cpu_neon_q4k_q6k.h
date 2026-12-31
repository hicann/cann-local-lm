#pragma once

#include <arm_neon.h>
#include <sched.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>
#include "kirin_fast_router_topk.h"

namespace q4mip {

static inline void PinToDistinctCore(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static inline uint64_t GetBigMidMask()
{
    uint64_t bm = 0xffff0ULL;
    syscall(SYS_sched_setaffinity, 0, sizeof(bm), &bm);
    uint64_t cur = 0;
    if (syscall(SYS_sched_getaffinity, 0, sizeof(cur), &cur) == 0 && cur != 0)
        return cur;
    return 0xff0ULL;
}
static inline int PinBigOnlyCores()
{
    cpu_set_t avail;
    CPU_ZERO(&avail);
    sched_getaffinity(0, sizeof(avail), &avail);
    cpu_set_t set;
    CPU_ZERO(&set);
    int cnt = 0;
    for (int c = 12; c < 20; ++c) {
        if (CPU_ISSET(c, &avail)) {
            CPU_SET(c, &set);
            ++cnt;
        }
    }
    if (cnt >= 4) {
        sched_setaffinity(0, sizeof(set), &set);
        return cnt;
    }
    return 0;
}

static inline int PinBigMidCores() { return __builtin_popcountll(GetBigMidMask()); }
static inline void PinSingleBigFirst(int slot)
{
    uint64_t cur = GetBigMidMask();
    int cores[20];
    int nc = 0;
    for (int c = 19; c >= 4; --c) {
        if ((cur >> c) & 1ULL)
            cores[nc++] = c;
    }
    if (nc > 0) {
        int c = cores[slot % nc];
        uint64_t m = 1ULL << c;
        syscall(SYS_sched_setaffinity, 0, sizeof(m), &m);
    }
}

static inline void CivacRange(const void* p, size_t n)
{
    uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(63);
    uintptr_t e = reinterpret_cast<uintptr_t>(p) + n;
    for (; a < e; a += 64) {
        asm volatile("dc civac, %0" ::"r"(a) : "memory");
    }
    asm volatile("dsb ish" ::: "memory");
}

static inline void CvacRange(const void* p, size_t n)
{
    uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(63);
    uintptr_t e = reinterpret_cast<uintptr_t>(p) + n;
    for (; a < e; a += 64) {
        asm volatile("dc cvac, %0" ::"r"(a) : "memory");
    }
    asm volatile("dsb ish" ::: "memory");
}

// Quantize FP32 x[K] (K multiple of 32) -> deinterleaved signed int8 xEv[K/2], xOd[K/2]
// plus exact float per-32 group sums xSum32[K/32] and symmetric scale xSc = max(|x|)/127.
static inline void QuantizeX_Q4K_Q6K(const float* x, int K, int8_t* xEv, int8_t* xOd, float* xSum32, float& xSc)
{
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int i = 0; i < K; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    }
    float mx = vmaxvq_f32(vmax);
    if (mx < 1e-6f)
        mx = 1e-6f;
    xSc = mx / 127.0f;
    const float invSc = 127.0f / mx;
    const float32x4_t vInv = vdupq_n_f32(invSc);
    const int32x4_t vMin = vdupq_n_s32(-127);
    const int32x4_t vMax = vdupq_n_s32(127);
    const int nG = K >> 5;
    for (int g = 0; g < nG; ++g) {
        const float* xg = x + g * 32;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        int8_t* ev = xEv + g * 16;
        int8_t* od = xOd + g * 16;
        for (int b = 0; b < 4; ++b) {
            float32x4x2_t uz = vld2q_f32(xg + b * 8);
            s0 = vaddq_f32(s0, uz.val[0]);
            s1 = vaddq_f32(s1, uz.val[1]);
            int32x4_t qe = vmaxq_s32(vMin, vminq_s32(vMax, vcvtnq_s32_f32(vmulq_f32(uz.val[0], vInv))));
            int32x4_t qo = vmaxq_s32(vMin, vminq_s32(vMax, vcvtnq_s32_f32(vmulq_f32(uz.val[1], vInv))));
            ev[b * 4 + 0] = static_cast<int8_t>(vgetq_lane_s32(qe, 0));
            ev[b * 4 + 1] = static_cast<int8_t>(vgetq_lane_s32(qe, 1));
            ev[b * 4 + 2] = static_cast<int8_t>(vgetq_lane_s32(qe, 2));
            ev[b * 4 + 3] = static_cast<int8_t>(vgetq_lane_s32(qe, 3));
            od[b * 4 + 0] = static_cast<int8_t>(vgetq_lane_s32(qo, 0));
            od[b * 4 + 1] = static_cast<int8_t>(vgetq_lane_s32(qo, 1));
            od[b * 4 + 2] = static_cast<int8_t>(vgetq_lane_s32(qo, 2));
            od[b * 4 + 3] = static_cast<int8_t>(vgetq_lane_s32(qo, 3));
        }
        if (xSum32)
            xSum32[g] = vaddvq_f32(vaddq_f32(s0, s1));
    }
}

// Bit-exact ARMv8.2 NEON vdotq_s32 GEMV for KirinX90 Q4_K 148K FRACTAL_Z layout (151,552 B / 2 spans).
// Computes yOut[(tile - tileStart)*256 + n] (or accumulates alpha * val if accum==true)
// for tile in [tileStart, tileStart + tileCount), K = kSpans * 512.
static inline void CpuGemvQ4K148_TileRange(const uint8_t* __restrict__ wBase, int tileStart, int tileCount, int kSpans,
                                           const int8_t* __restrict__ xEv, const int8_t* __restrict__ xOd,
                                           const float* __restrict__ xSum32, float xSc, float* __restrict__ yOut,
                                           float alpha = 1.0f, bool accum = false)
{
    constexpr size_t kPackChunk = 151552;
    constexpr float kInv512 = 1.0f / 512.0f;
    const float32x4_t vXSc = vdupq_n_f32(xSc);
    const float32x4_t vAlpha = vdupq_n_f32(alpha);
    const float32x4_t vInv512 = vdupq_n_f32(kInv512);

    alignas(64) float tileAcc[256];
    alignas(64) float sBlk[256];
    alignas(64) float mBlk[256];

    for (int t = 0; t < tileCount; ++t) {
        const int tile = tileStart + t;
        std::memset(tileAcc, 0, sizeof(tileAcc));

        for (int sp = 0; sp < kSpans; ++sp) {
            const int spIdx = tile * kSpans + sp;
            const int ch = spIdx >> 1;
            const int sInCh = spIdx & 1;
            const uint8_t* chBase = wBase + static_cast<size_t>(ch) * kPackChunk;
            const uint8_t* meta = chBase + 131072 + static_cast<size_t>(sInCh) * 10240;
            const uint8_t* scBase = meta;
            const uint8_t* mnBase = meta + 4096;
            const __fp16* ddBase = reinterpret_cast<const __fp16*>(meta + 8192);

            for (int kb = 0; kb < 2; ++kb) {
                std::memset(sBlk, 0, sizeof(sBlk));
                std::memset(mBlk, 0, sizeof(mBlk));
                const uint8_t* wBurst = chBase + static_cast<size_t>(sInCh * 2 + kb) * 32768;

                for (int kf = 0; kf < 4; ++kf) {
                    const int g0 = kb * 8 + kf * 2;
                    const int g1 = g0 + 1;
                    const int gx0 = sp * 16 + g0;
                    const int gx1 = gx0 + 1;
                    const int8x16_t xv0e = vld1q_s8(xEv + gx0 * 16);
                    const int8x16_t xv0o = vld1q_s8(xOd + gx0 * 16);
                    const int8x16_t xv1e = vld1q_s8(xEv + gx1 * 16);
                    const int8x16_t xv1o = vld1q_s8(xOd + gx1 * 16);
                    const float32x4_t vXs0 = vdupq_n_f32(xSum32[gx0]);
                    const float32x4_t vXs1 = vdupq_n_f32(xSum32[gx1]);
                    const float32x4_t vXs0_8 = vdupq_n_f32(8.0f * xSum32[gx0]);
                    const float32x4_t vXs1_8 = vdupq_n_f32(8.0f * xSum32[gx1]);
                    const uint8_t* sc0p = scBase + g0 * 256;
                    const uint8_t* sc1p = scBase + g1 * 256;
                    const uint8_t* mn0p = mnBase + g0 * 256;
                    const uint8_t* mn1p = mnBase + g1 * 256;
                    const uint8_t* pKf = wBurst + static_cast<size_t>(kf) * 8192;

                    for (int n = 0; n < 256; n += 4) {
                        const int8_t* r0 = reinterpret_cast<const int8_t*>(pKf + (n + 0) * 32);
                        const int8_t* r1 = reinterpret_cast<const int8_t*>(pKf + (n + 1) * 32);
                        const int8_t* r2 = reinterpret_cast<const int8_t*>(pKf + (n + 2) * 32);
                        const int8_t* r3 = reinterpret_cast<const int8_t*>(pKf + (n + 3) * 32);

                        // Group g0 (bytes 0..15)
                        int8x16_t b00 = vld1q_s8(r0), b10 = vld1q_s8(r1), b20 = vld1q_s8(r2), b30 = vld1q_s8(r3);
                        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b00, 4), 4), xv0e),
                                                 vshrq_n_s8(b00, 4), xv0o);
                        int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b10, 4), 4), xv0e),
                                                 vshrq_n_s8(b10, 4), xv0o);
                        int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b20, 4), 4), xv0e),
                                                 vshrq_n_s8(b20, 4), xv0o);
                        int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b30, 4), 4), xv0e),
                                                 vshrq_n_s8(b30, 4), xv0o);
                        int32x4_t sum0 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));

                        // Group g1 (bytes 16..31)
                        int8x16_t b01 = vld1q_s8(r0 + 16), b11 = vld1q_s8(r1 + 16), b21 = vld1q_s8(r2 + 16),
                                  b31 = vld1q_s8(r3 + 16);
                        int32x4_t e0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b01, 4), 4), xv1e),
                                                 vshrq_n_s8(b01, 4), xv1o);
                        int32x4_t e1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b11, 4), 4), xv1e),
                                                 vshrq_n_s8(b11, 4), xv1o);
                        int32x4_t e2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b21, 4), 4), xv1e),
                                                 vshrq_n_s8(b21, 4), xv1o);
                        int32x4_t e3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b31, 4), 4), xv1e),
                                                 vshrq_n_s8(b31, 4), xv1o);
                        int32x4_t sum1 = vpaddq_s32(vpaddq_s32(e0, e1), vpaddq_s32(e2, e3));

                        uint32_t u_sc0, u_sc1, u_mn0, u_mn1;
                        std::memcpy(&u_sc0, sc0p + n, 4);
                        std::memcpy(&u_sc1, sc1p + n, 4);
                        std::memcpy(&u_mn0, mn0p + n, 4);
                        std::memcpy(&u_mn1, mn1p + n, 4);
                        float32x4_t sc0f = vcvtq_f32_u32(
                            vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_sc0))))));
                        float32x4_t sc1f = vcvtq_f32_u32(
                            vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_sc1))))));
                        float32x4_t mn0f = vcvtq_f32_u32(
                            vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_mn0))))));
                        float32x4_t mn1f = vcvtq_f32_u32(
                            vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_mn1))))));

                        float32x4_t sb = vld1q_f32(sBlk + n);
                        float32x4_t mb = vld1q_f32(mBlk + n);
                        sb = vfmaq_f32(sb, sc0f, vfmaq_f32(vXs0_8, vcvtq_f32_s32(sum0), vXSc));
                        sb = vfmaq_f32(sb, sc1f, vfmaq_f32(vXs1_8, vcvtq_f32_s32(sum1), vXSc));
                        mb = vfmaq_f32(mb, mn0f, vXs0);
                        mb = vfmaq_f32(mb, mn1f, vXs1);
                        vst1q_f32(sBlk + n, sb);
                        vst1q_f32(mBlk + n, mb);
                    }
                }
                const __fp16* dPtr = ddBase + kb * 256;
                const __fp16* mPtr = ddBase + (2 + kb) * 256;
                for (int n = 0; n < 256; n += 4) {
                    float32x4_t dv = vmulq_f32(vcvt_f32_f16(vld1_f16(dPtr + n)), vInv512);
                    float32x4_t mv = vmulq_f32(vcvt_f32_f16(vld1_f16(mPtr + n)), vInv512);
                    float32x4_t accV = vld1q_f32(tileAcc + n);
                    accV = vfmaq_f32(accV, vld1q_f32(sBlk + n), dv);
                    accV = vfmaq_f32(accV, vld1q_f32(mBlk + n), mv);
                    vst1q_f32(tileAcc + n, accV);
                }
            }
        }

        float* dst = yOut + static_cast<size_t>(t) * 256;
        if (accum) {
            for (int n = 0; n < 256; n += 4) {
                vst1q_f32(dst + n, vfmaq_f32(vld1q_f32(dst + n), vld1q_f32(tileAcc + n), vAlpha));
            }
        } else if (alpha == 1.0f) {
            std::memcpy(dst, tileAcc, 256 * sizeof(float));
        } else {
            for (int n = 0; n < 256; n += 4) {
                vst1q_f32(dst + n, vmulq_f32(vld1q_f32(tileAcc + n), vAlpha));
            }
        }
    }
}

// Bit-exact ARMv8.2 NEON vdotq_s32 GEMV for KirinX90 Q6_K 210K FRACTAL_Z layout (215,040 B / 4 spans).
// Computes 256 outputs for one tile `tile` across `kSpans256` spans (K = kSpans256 * 256).

// Bit-exact ARMv8.2 NEON vdotq_s32 GEMV for KirinX90 Q4_K 148K K=256 layout (HcMix hc_up: 4 tiles/chunk, 151,552
// B/chunk).
static inline void CpuGemvQ4K148_K256_TileRange(const uint8_t* __restrict__ wBase, int tileStart, int tileCount,
                                                const int8_t* __restrict__ xEv, const int8_t* __restrict__ xOd,
                                                const float* __restrict__ xSum32, float xSc, float* __restrict__ yOut)
{
    constexpr size_t kPackChunk = 151552;
    constexpr float kInv512 = 1.0f / 512.0f;
    const float32x4_t vXSc = vdupq_n_f32(xSc);
    const float32x4_t vInv512 = vdupq_n_f32(kInv512);
    alignas(64) float sBlk[256];
    alignas(64) float mBlk[256];

    for (int t = 0; t < tileCount; ++t) {
        const int tile = tileStart + t;
        const int ch = tile >> 2;
        const int tInCh = tile & 3;
        const uint8_t* chBase = wBase + static_cast<size_t>(ch) * kPackChunk;
        const uint8_t* wBurst = chBase + static_cast<size_t>(tInCh) * 32768;
        const uint8_t* meta = chBase + 131072 + static_cast<size_t>(tInCh) * 5120;
        const uint8_t* scBase = meta;
        const uint8_t* mnBase = meta + 2048;
        const __fp16* dPtr = reinterpret_cast<const __fp16*>(meta + 4096);
        const __fp16* mPtr = reinterpret_cast<const __fp16*>(meta + 4608);

        std::memset(sBlk, 0, sizeof(sBlk));
        std::memset(mBlk, 0, sizeof(mBlk));
        for (int kf = 0; kf < 4; ++kf) {
            const int g0 = kf * 2;
            const int g1 = g0 + 1;
            const int8x16_t xv0e = vld1q_s8(xEv + g0 * 16);
            const int8x16_t xv0o = vld1q_s8(xOd + g0 * 16);
            const int8x16_t xv1e = vld1q_s8(xEv + g1 * 16);
            const int8x16_t xv1o = vld1q_s8(xOd + g1 * 16);
            const float32x4_t vXs0 = vdupq_n_f32(xSum32[g0]);
            const float32x4_t vXs1 = vdupq_n_f32(xSum32[g1]);
            const float32x4_t vXs0_8 = vdupq_n_f32(8.0f * xSum32[g0]);
            const float32x4_t vXs1_8 = vdupq_n_f32(8.0f * xSum32[g1]);
            const uint8_t* sc0p = scBase + g0 * 256;
            const uint8_t* sc1p = scBase + g1 * 256;
            const uint8_t* mn0p = mnBase + g0 * 256;
            const uint8_t* mn1p = mnBase + g1 * 256;
            const uint8_t* pKf = wBurst + static_cast<size_t>(kf) * 8192;

            for (int n = 0; n < 256; n += 4) {
                const int8_t* r0 = reinterpret_cast<const int8_t*>(pKf + (n + 0) * 32);
                const int8_t* r1 = reinterpret_cast<const int8_t*>(pKf + (n + 1) * 32);
                const int8_t* r2 = reinterpret_cast<const int8_t*>(pKf + (n + 2) * 32);
                const int8_t* r3 = reinterpret_cast<const int8_t*>(pKf + (n + 3) * 32);

                int8x16_t b00 = vld1q_s8(r0), b10 = vld1q_s8(r1), b20 = vld1q_s8(r2), b30 = vld1q_s8(r3);
                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b00, 4), 4), xv0e),
                                         vshrq_n_s8(b00, 4), xv0o);
                int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b10, 4), 4), xv0e),
                                         vshrq_n_s8(b10, 4), xv0o);
                int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b20, 4), 4), xv0e),
                                         vshrq_n_s8(b20, 4), xv0o);
                int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b30, 4), 4), xv0e),
                                         vshrq_n_s8(b30, 4), xv0o);
                int32x4_t sum0 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));

                int8x16_t b01 = vld1q_s8(r0 + 16), b11 = vld1q_s8(r1 + 16), b21 = vld1q_s8(r2 + 16),
                          b31 = vld1q_s8(r3 + 16);
                int32x4_t e0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b01, 4), 4), xv1e),
                                         vshrq_n_s8(b01, 4), xv1o);
                int32x4_t e1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b11, 4), 4), xv1e),
                                         vshrq_n_s8(b11, 4), xv1o);
                int32x4_t e2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b21, 4), 4), xv1e),
                                         vshrq_n_s8(b21, 4), xv1o);
                int32x4_t e3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b31, 4), 4), xv1e),
                                         vshrq_n_s8(b31, 4), xv1o);
                int32x4_t sum1 = vpaddq_s32(vpaddq_s32(e0, e1), vpaddq_s32(e2, e3));

                uint32_t u_sc0, u_sc1, u_mn0, u_mn1;
                std::memcpy(&u_sc0, sc0p + n, 4);
                std::memcpy(&u_sc1, sc1p + n, 4);
                std::memcpy(&u_mn0, mn0p + n, 4);
                std::memcpy(&u_mn1, mn1p + n, 4);
                float32x4_t sc0f = vcvtq_f32_u32(
                    vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_sc0))))));
                float32x4_t sc1f = vcvtq_f32_u32(
                    vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_sc1))))));
                float32x4_t mn0f = vcvtq_f32_u32(
                    vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_mn0))))));
                float32x4_t mn1f = vcvtq_f32_u32(
                    vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_mn1))))));

                float32x4_t sb = vld1q_f32(sBlk + n);
                float32x4_t mb = vld1q_f32(mBlk + n);
                sb = vfmaq_f32(sb, sc0f, vfmaq_f32(vXs0_8, vcvtq_f32_s32(sum0), vXSc));
                sb = vfmaq_f32(sb, sc1f, vfmaq_f32(vXs1_8, vcvtq_f32_s32(sum1), vXSc));
                mb = vfmaq_f32(mb, mn0f, vXs0);
                mb = vfmaq_f32(mb, mn1f, vXs1);
                vst1q_f32(sBlk + n, sb);
                vst1q_f32(mBlk + n, mb);
            }
        }
        float* dst = yOut + static_cast<size_t>(t) * 256;
        for (int n = 0; n < 256; n += 4) {
            float32x4_t dv = vmulq_f32(vcvt_f32_f16(vld1_f16(dPtr + n)), vInv512);
            float32x4_t mv = vmulq_f32(vcvt_f32_f16(vld1_f16(mPtr + n)), vInv512);
            vst1q_f32(dst + n, vfmaq_f32(vmulq_f32(vld1q_f32(sBlk + n), dv), vld1q_f32(mBlk + n), mv));
        }
    }
}

// Compute ONE single Q4_K 148K span (spIdx in wBase) using local xEv/xOd/xSum32 (512 elems -> 256 outputs)
static inline void CpuGemvQ4K148_OneSpan(const uint8_t* __restrict__ wBase, int spIdx, const int8_t* __restrict__ xEv,
                                         const int8_t* __restrict__ xOd, const float* __restrict__ xSum32, float xSc,
                                         float* __restrict__ yOut256)
{
    constexpr size_t kPackChunk = 151552;
    constexpr float kInv512 = 1.0f / 512.0f;
    const float32x4_t vXSc = vdupq_n_f32(xSc);
    const float32x4_t vInv512 = vdupq_n_f32(kInv512);
    alignas(64) float sBlk[256];
    alignas(64) float mBlk[256];
    std::memset(yOut256, 0, 256 * sizeof(float));

    const int ch = spIdx >> 1;
    const int sInCh = spIdx & 1;
    const uint8_t* chBase = wBase + static_cast<size_t>(ch) * kPackChunk;
    const uint8_t* meta = chBase + 131072 + static_cast<size_t>(sInCh) * 10240;
    const uint8_t* scBase = meta;
    const uint8_t* mnBase = meta + 4096;
    const __fp16* ddBase = reinterpret_cast<const __fp16*>(meta + 8192);

    for (int kb = 0; kb < 2; ++kb) {
        std::memset(sBlk, 0, sizeof(sBlk));
        std::memset(mBlk, 0, sizeof(mBlk));
        const uint8_t* wBurst = chBase + static_cast<size_t>(sInCh * 2 + kb) * 32768;
        for (int kf = 0; kf < 4; ++kf) {
            const int g0 = kb * 8 + kf * 2;
            const int g1 = g0 + 1;
            const int8x16_t xv0e = vld1q_s8(xEv + g0 * 16);
            const int8x16_t xv0o = vld1q_s8(xOd + g0 * 16);
            const int8x16_t xv1e = vld1q_s8(xEv + g1 * 16);
            const int8x16_t xv1o = vld1q_s8(xOd + g1 * 16);
            const float32x4_t vXs0 = vdupq_n_f32(xSum32[g0]);
            const float32x4_t vXs1 = vdupq_n_f32(xSum32[g1]);
            const float32x4_t vXs0_8 = vdupq_n_f32(8.0f * xSum32[g0]);
            const float32x4_t vXs1_8 = vdupq_n_f32(8.0f * xSum32[g1]);
            const uint8_t* sc0p = scBase + g0 * 256;
            const uint8_t* sc1p = scBase + g1 * 256;
            const uint8_t* mn0p = mnBase + g0 * 256;
            const uint8_t* mn1p = mnBase + g1 * 256;
            const uint8_t* pKf = wBurst + static_cast<size_t>(kf) * 8192;
            for (int n = 0; n < 256; n += 4) {
                const int8_t* r0 = reinterpret_cast<const int8_t*>(pKf + (n + 0) * 32);
                const int8_t* r1 = reinterpret_cast<const int8_t*>(pKf + (n + 1) * 32);
                const int8_t* r2 = reinterpret_cast<const int8_t*>(pKf + (n + 2) * 32);
                const int8_t* r3 = reinterpret_cast<const int8_t*>(pKf + (n + 3) * 32);
                int8x16_t b00 = vld1q_s8(r0), b10 = vld1q_s8(r1), b20 = vld1q_s8(r2), b30 = vld1q_s8(r3);
                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b00, 4), 4), xv0e),
                                         vshrq_n_s8(b00, 4), xv0o);
                int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b10, 4), 4), xv0e),
                                         vshrq_n_s8(b10, 4), xv0o);
                int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b20, 4), 4), xv0e),
                                         vshrq_n_s8(b20, 4), xv0o);
                int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b30, 4), 4), xv0e),
                                         vshrq_n_s8(b30, 4), xv0o);
                int32x4_t sum0 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                int8x16_t b01 = vld1q_s8(r0 + 16), b11 = vld1q_s8(r1 + 16), b21 = vld1q_s8(r2 + 16),
                          b31 = vld1q_s8(r3 + 16);
                int32x4_t e0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b01, 4), 4), xv1e),
                                         vshrq_n_s8(b01, 4), xv1o);
                int32x4_t e1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b11, 4), 4), xv1e),
                                         vshrq_n_s8(b11, 4), xv1o);
                int32x4_t e2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b21, 4), 4), xv1e),
                                         vshrq_n_s8(b21, 4), xv1o);
                int32x4_t e3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(b31, 4), 4), xv1e),
                                         vshrq_n_s8(b31, 4), xv1o);
                int32x4_t sum1 = vpaddq_s32(vpaddq_s32(e0, e1), vpaddq_s32(e2, e3));
                uint32_t u_sc0, u_sc1, u_mn0, u_mn1;
                std::memcpy(&u_sc0, sc0p + n, 4);
                std::memcpy(&u_sc1, sc1p + n, 4);
                std::memcpy(&u_mn0, mn0p + n, 4);
                std::memcpy(&u_mn1, mn1p + n, 4);
                float32x4_t sc0f = vcvtq_f32_u32(
                    vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_sc0))))));
                float32x4_t sc1f = vcvtq_f32_u32(
                    vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_sc1))))));
                float32x4_t mn0f = vcvtq_f32_u32(
                    vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_mn0))))));
                float32x4_t mn1f = vcvtq_f32_u32(
                    vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u_mn1))))));
                float32x4_t sb = vld1q_f32(sBlk + n);
                float32x4_t mb = vld1q_f32(mBlk + n);
                sb = vfmaq_f32(sb, sc0f, vfmaq_f32(vXs0_8, vcvtq_f32_s32(sum0), vXSc));
                sb = vfmaq_f32(sb, sc1f, vfmaq_f32(vXs1_8, vcvtq_f32_s32(sum1), vXSc));
                mb = vfmaq_f32(mb, mn0f, vXs0);
                mb = vfmaq_f32(mb, mn1f, vXs1);
                vst1q_f32(sBlk + n, sb);
                vst1q_f32(mBlk + n, mb);
            }
        }
        const __fp16* dPtr = ddBase + kb * 256;
        const __fp16* mPtr = ddBase + (2 + kb) * 256;
        for (int n = 0; n < 256; n += 4) {
            float32x4_t dv = vmulq_f32(vcvt_f32_f16(vld1_f16(dPtr + n)), vInv512);
            float32x4_t mv = vmulq_f32(vcvt_f32_f16(vld1_f16(mPtr + n)), vInv512);
            float32x4_t accV = vld1q_f32(yOut256 + n);
            accV = vfmaq_f32(accV, vld1q_f32(sBlk + n), dv);
            accV = vfmaq_f32(accV, vld1q_f32(mBlk + n), mv);
            vst1q_f32(yOut256 + n, accV);
        }
    }
}

// Compute half-rows [rowStart .. rowStart+127] of ONE Q8_0 278K span (spIdx in wBase) using int8 xQ8[512]
static inline void CpuGemvQ8_278K_OneSpanHalf(const uint8_t* __restrict__ wBase, int spIdx,
                                              int rowStart, // 0 or 128
                                              const int8_t* __restrict__ xQ8, float xSc, float* __restrict__ yOut128)
{
    constexpr size_t kPackChunk = 278528;
    const int ch = spIdx >> 1;
    const int sInCh = spIdx & 1;
    const uint8_t* chBase = wBase + static_cast<size_t>(ch) * kPackChunk;
    const int8_t* wSpan = reinterpret_cast<const int8_t*>(chBase + static_cast<size_t>(sInCh) * 131072);
    const __fp16* scSpan = reinterpret_cast<const __fp16*>(chBase + 262144 + static_cast<size_t>(sInCh) * 8192);
    const float32x4_t vScale = vdupq_n_f32(xSc * (1.0f / 16.0f));
    std::memset(yOut128, 0, 128 * sizeof(float));

    const int nb0 = rowStart >> 4; // 0 or 8
    for (int b = 0; b < 4; ++b) {
        const int8_t* bPtr = wSpan + static_cast<size_t>(b) * 32768;
        for (int kf = 0; kf < 4; ++kf) {
            const int g = b * 4 + kf;
            const int8_t* gPtr = bPtr + static_cast<size_t>(kf) * 8192;
            const __fp16* scRow = scSpan + static_cast<size_t>(g) * 256 + rowStart;
            const int8x16_t x0 = vld1q_s8(xQ8 + g * 32);
            const int8x16_t x1 = vld1q_s8(xQ8 + g * 32 + 16);
            for (int nb = 0; nb < 8; ++nb) {
                const int8_t* blk = gPtr + static_cast<size_t>(nb0 + nb) * 512;
                float* dst = yOut128 + nb * 16;
                const __fp16* scp = scRow + nb * 16;
                for (int r = 0; r < 16; r += 4) {
                    const int8_t* r0 = blk + (r + 0) * 32;
                    const int8_t* r1 = blk + (r + 1) * 32;
                    const int8_t* r2 = blk + (r + 2) * 32;
                    const int8_t* r3 = blk + (r + 3) * 32;
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(r0), x0), vld1q_s8(r0 + 16), x1);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(r1), x0), vld1q_s8(r1 + 16), x1);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(r2), x0), vld1q_s8(r2 + 16), x1);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(r3), x0), vld1q_s8(r3 + 16), x1);
                    int32x4_t sum = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    float32x4_t scf = vmulq_f32(vcvt_f32_f16(vld1_f16(scp + r)), vScale);
                    vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vcvtq_f32_s32(sum), scf));
                }
            }
        }
    }
}

static inline void CpuGemvQ6K210_OneTile(const uint8_t* __restrict__ wBase, int tile, int kSpans256,
                                         const int8_t* __restrict__ xEv, const int8_t* __restrict__ xOd, float xSc,
                                         float* __restrict__ tileAcc, int kb0 = 0, int kb1 = -1)
{
    constexpr size_t kPackChunk = 215040;
    const float32x4_t vScale = vdupq_n_f32(xSc * (1.0f / 1024.0f));
    const uint8x16_t vMask03 = vdupq_n_u8(0x03);
    std::memset(tileAcc, 0, 256 * sizeof(float));
    alignas(64) float spSum[256];
    if (kb1 < 0)
        kb1 = kSpans256;

    for (int kb = kb0; kb < kb1; ++kb) {
        const int spIdx = tile * kSpans256 + kb;
        const int ch = spIdx >> 2;
        const int sInCh = spIdx & 3;
        const uint8_t* chBase = wBase + static_cast<size_t>(ch) * kPackChunk;
        const uint8_t* bHiBase = chBase + static_cast<size_t>(sInCh) * 32768;
        const uint8_t* qLoBase = chBase + 131072 + static_cast<size_t>(sInCh) * 16384;
        const int8_t* scBase = reinterpret_cast<const int8_t*>(chBase + 196608 + static_cast<size_t>(sInCh) * 4096);
        const __fp16* d1024 = reinterpret_cast<const __fp16*>(chBase + 212992 + static_cast<size_t>(sInCh) * 512);
        std::memset(spSum, 0, sizeof(spSum));

        for (int kf = 0; kf < 4; ++kf) {
            if (kf + 1 < 4) {
                __builtin_prefetch(bHiBase + static_cast<size_t>(kf + 1) * 8192, 0, 0);
                __builtin_prefetch(qLoBase + static_cast<size_t>(kf + 1) * 4096, 0, 0);
            }
            const int gx0 = kb * 8 + kf * 2;
            const int gx1 = gx0 + 1;
            const int8x16_t xv0e = vld1q_s8(xEv + gx0 * 16);
            const int8x16_t xv0o = vld1q_s8(xOd + gx0 * 16);
            const int8x16_t xv1e = vld1q_s8(xEv + gx1 * 16);
            const int8x16_t xv1o = vld1q_s8(xOd + gx1 * 16);
            const int g0 = kf * 4;
            const int8_t* sc0 = scBase + (g0 + 0) * 256;
            const int8_t* sc1 = scBase + (g0 + 1) * 256;
            const int8_t* sc2 = scBase + (g0 + 2) * 256;
            const int8_t* sc3 = scBase + (g0 + 3) * 256;
            const int8_t* pHi = reinterpret_cast<const int8_t*>(bHiBase + static_cast<size_t>(kf) * 8192);
            const uint8_t* pLo = qLoBase + static_cast<size_t>(kf & 1) * 8192;
            const bool hiShift = (kf >= 2);

            auto doRowQ6 = [&](int row) -> int32x4_t {
                const int8_t* rh = pHi + row * 32;
                const uint8_t* rl = pLo + row * 32;
                int8x16_t bh0 = vld1q_s8(rh);
                int8x16_t bh1 = vld1q_s8(rh + 16);
                uint8x16_t ql0 = vld1q_u8(rl);
                uint8x16_t ql1 = vld1q_u8(rl + 16);
                if (hiShift) {
                    ql0 = vshrq_n_u8(ql0, 2);
                    ql1 = vshrq_n_u8(ql1, 2);
                }
                int8x16_t q6_0e = vaddq_s8(vshlq_n_s8(vshrq_n_s8(vshlq_n_s8(bh0, 4), 4), 2),
                                           vreinterpretq_s8_u8(vandq_u8(ql0, vMask03)));
                int8x16_t q6_0o = vaddq_s8(vshlq_n_s8(vshrq_n_s8(bh0, 4), 2),
                                           vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ql0, 4), vMask03)));
                int8x16_t q6_1e = vaddq_s8(vshlq_n_s8(vshrq_n_s8(vshlq_n_s8(bh1, 4), 4), 2),
                                           vreinterpretq_s8_u8(vandq_u8(ql1, vMask03)));
                int8x16_t q6_1o = vaddq_s8(vshlq_n_s8(vshrq_n_s8(bh1, 4), 2),
                                           vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ql1, 4), vMask03)));
                int32x4_t v0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q6_0e, xv0e), q6_0o, xv0o);
                int32x4_t v1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q6_1e, xv1e), q6_1o, xv1o);
                return vpaddq_s32(v0, v1); // [dot(g0), dot(g1), dot(g2), dot(g3)]
            };
            for (int n = 0; n < 256; n += 4) {
                int32x4_t r0 = doRowQ6(n + 0);
                int32x4_t r1 = doRowQ6(n + 1);
                int32x4_t r2 = doRowQ6(n + 2);
                int32x4_t r3 = doRowQ6(n + 3);
                // 4x4 transpose: dg{k} holds [row n+0, n+1, n+2, n+3] for group g{k}
                int32x4_t t0 = vtrn1q_s32(r0, r1);
                int32x4_t t1 = vtrn2q_s32(r0, r1);
                int32x4_t t2 = vtrn1q_s32(r2, r3);
                int32x4_t t3 = vtrn2q_s32(r2, r3);
                int32x4_t dg0 = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                int32x4_t dg1 = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                int32x4_t dg2 = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                int32x4_t dg3 = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));

                uint32_t u0, u1, u2, u3;
                std::memcpy(&u0, sc0 + n, 4);
                std::memcpy(&u1, sc1 + n, 4);
                std::memcpy(&u2, sc2 + n, 4);
                std::memcpy(&u3, sc3 + n, 4);
                float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(u0))))));
                float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(u1))))));
                float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(u2))))));
                float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(u3))))));

                float32x4_t acc4 = vld1q_f32(spSum + n);
                acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(dg0), f0);
                acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(dg1), f1);
                acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(dg2), f2);
                acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(dg3), f3);
                vst1q_f32(spSum + n, acc4);
            }
        }
        for (int n = 0; n < 256; n += 4) {
            float32x4_t dv = vmulq_f32(vcvt_f32_f16(vld1_f16(d1024 + n)), vScale);
            vst1q_f32(tileAcc + n, vfmaq_f32(vld1q_f32(tileAcc + n), vld1q_f32(spSum + n), dv));
        }
    }
}

static inline void CpuGemvQ6K210_TileRange(const uint8_t* __restrict__ wBase, int tileStart, int tileCount,
                                           int kSpans256, const int8_t* __restrict__ xEv,
                                           const int8_t* __restrict__ xOd, float xSc, float* __restrict__ yOut,
                                           float alpha = 1.0f, bool accum = false)
{
    alignas(64) float tileAcc[256];
    const float32x4_t vAlpha = vdupq_n_f32(alpha);
    for (int t = 0; t < tileCount; ++t) {
        CpuGemvQ6K210_OneTile(wBase, tileStart + t, kSpans256, xEv, xOd, xSc, tileAcc);
        float* dst = yOut + static_cast<size_t>(t) * 256;
        if (accum) {
            for (int n = 0; n < 256; n += 4) {
                vst1q_f32(dst + n, vfmaq_f32(vld1q_f32(dst + n), vld1q_f32(tileAcc + n), vAlpha));
            }
        } else if (alpha == 1.0f) {
            std::memcpy(dst, tileAcc, 256 * sizeof(float));
        } else {
            for (int n = 0; n < 256; n += 4) {
                vst1q_f32(dst + n, vmulq_f32(vld1q_f32(tileAcc + n), vAlpha));
            }
        }
    }
}

static inline void CpuGemvQ6K210_ArgmaxRange(const uint8_t* __restrict__ wBase, int tileStart, int tileCount,
                                             int kSpans256, const int8_t* __restrict__ xEv,
                                             const int8_t* __restrict__ xOd, float xSc, int32_t& bestTok,
                                             float& bestLogit)
{
    alignas(64) float tileAcc[256];
    bestTok = tileStart * 256;
    bestLogit = -1e30f;
    for (int t = 0; t < tileCount; ++t) {
        const int tile = tileStart + t;
        CpuGemvQ6K210_OneTile(wBase, tile, kSpans256, xEv, xOd, xSc, tileAcc);
        for (int n = 0; n < 256; ++n) {
            if (tileAcc[n] > bestLogit) {
                bestLogit = tileAcc[n];
                bestTok = tile * 256 + n;
            }
        }
    }
}

// V44: In-place split of 970-tile Q6_K 210K LM-Head inside 544 MiB bank (ZERO extra RAM, ~15ms once at startup!)
static inline void SplitQ6K210InPlace(uint8_t* lmBank, uint64_t lo2Off, int nTiles = 970)
{
    const int nChunks = nTiles * 2;
    for (int ch = 0; ch < nChunks; ++ch) {
        uint8_t* src = lmBank + static_cast<size_t>(ch) * 215040ULL;
        std::memcpy(lmBank + lo2Off + static_cast<size_t>(ch) * 65536ULL, src + 131072ULL, 65536ULL);
        uint8_t* dst = lmBank + static_cast<size_t>(ch) * 149504ULL;
        if (dst != src)
            std::memmove(dst, src, 131072ULL);
        std::memmove(dst + 131072ULL, src + 196608ULL, 18432ULL);
    }
}

static inline void PrecomputeHi4Bias(const int8_t* xEv, const int8_t* xOd, int kSpans256, float* xGrpBias)
{
    for (int kb = 0; kb < kSpans256; ++kb) {
        for (int kf = 0; kf < 4; ++kf) {
            const int gx0 = kb * 8 + kf * 2;
            const int gx1 = gx0 + 1;
            const int8_t* e0 = xEv + gx0 * 16;
            const int8_t* o0 = xOd + gx0 * 16;
            const int8_t* e1 = xEv + gx1 * 16;
            const int8_t* o1 = xOd + gx1 * 16;
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int i = 0; i < 8; ++i) {
                s0 += static_cast<int>(e0[i]) + static_cast<int>(o0[i]);
                s1 += static_cast<int>(e0[8 + i]) + static_cast<int>(o0[8 + i]);
                s2 += static_cast<int>(e1[i]) + static_cast<int>(o1[i]);
                s3 += static_cast<int>(e1[8 + i]) + static_cast<int>(o1[8 + i]);
            }
            const int g0 = kb * 16 + kf * 4;
            xGrpBias[g0 + 0] = static_cast<float>(s0) * 0.375f;
            xGrpBias[g0 + 1] = static_cast<float>(s1) * 0.375f;
            xGrpBias[g0 + 2] = static_cast<float>(s2) * 0.375f;
            xGrpBias[g0 + 3] = static_cast<float>(s3) * 0.375f;
        }
    }
}

static inline float CpuGemvQ6K210_Hi4PrefixOneTile(const uint8_t* __restrict__ hi4Base, int tile, int kSpans256,
                                                   const int8_t* __restrict__ xEv, const int8_t* __restrict__ xOd,
                                                   const float* __restrict__ xGrpBias, float xSc)
{
    constexpr size_t kPackChunk = 149504;
    const float32x4_t vScale = vdupq_n_f32(xSc * (4.0f / 1024.0f));
    alignas(64) float tileAcc[256];
    alignas(64) float spSum[256];
    std::memset(tileAcc, 0, sizeof(tileAcc));

    for (int kb = 0; kb < kSpans256; ++kb) {
        const int spIdx = tile * kSpans256 + kb;
        const int ch = spIdx >> 2;
        const int sInCh = spIdx & 3;
        const uint8_t* chBase = hi4Base + static_cast<size_t>(ch) * kPackChunk;
        const uint8_t* bHiBase = chBase + static_cast<size_t>(sInCh) * 32768;
        const int8_t* scBase = reinterpret_cast<const int8_t*>(chBase + 131072 + static_cast<size_t>(sInCh) * 4096);
        const __fp16* d1024 = reinterpret_cast<const __fp16*>(chBase + 147456 + static_cast<size_t>(sInCh) * 512);
        std::memset(spSum, 0, sizeof(spSum));

        for (int kf = 0; kf < 4; ++kf) {
            if (kf + 1 < 4)
                __builtin_prefetch(bHiBase + static_cast<size_t>(kf + 1) * 8192, 0, 0);
            const int gx0 = kb * 8 + kf * 2;
            const int gx1 = gx0 + 1;
            const int8x16_t xv0e = vld1q_s8(xEv + gx0 * 16);
            const int8x16_t xv0o = vld1q_s8(xOd + gx0 * 16);
            const int8x16_t xv1e = vld1q_s8(xEv + gx1 * 16);
            const int8x16_t xv1o = vld1q_s8(xOd + gx1 * 16);
            const int g0 = kf * 4;
            const int8_t* sc0 = scBase + (g0 + 0) * 256;
            const int8_t* sc1 = scBase + (g0 + 1) * 256;
            const int8_t* sc2 = scBase + (g0 + 2) * 256;
            const int8_t* sc3 = scBase + (g0 + 3) * 256;
            const float32x4_t vb0 = vdupq_n_f32(xGrpBias[kb * 16 + g0 + 0]);
            const float32x4_t vb1 = vdupq_n_f32(xGrpBias[kb * 16 + g0 + 1]);
            const float32x4_t vb2 = vdupq_n_f32(xGrpBias[kb * 16 + g0 + 2]);
            const float32x4_t vb3 = vdupq_n_f32(xGrpBias[kb * 16 + g0 + 3]);
            const int8_t* pHi = reinterpret_cast<const int8_t*>(bHiBase + static_cast<size_t>(kf) * 8192);

            auto doRowHi4 = [&](int row) -> int32x4_t {
                const int8_t* rh = pHi + row * 32;
                int8x16_t bh0 = vld1q_s8(rh);
                int8x16_t bh1 = vld1q_s8(rh + 16);
                int8x16_t q4_0e = vshrq_n_s8(vshlq_n_s8(bh0, 4), 4);
                int8x16_t q4_0o = vshrq_n_s8(bh0, 4);
                int8x16_t q4_1e = vshrq_n_s8(vshlq_n_s8(bh1, 4), 4);
                int8x16_t q4_1o = vshrq_n_s8(bh1, 4);
                int32x4_t v0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q4_0e, xv0e), q4_0o, xv0o);
                int32x4_t v1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q4_1e, xv1e), q4_1o, xv1o);
                return vpaddq_s32(v0, v1);
            };
            for (int n = 0; n < 256; n += 4) {
                int32x4_t r0 = doRowHi4(n + 0);
                int32x4_t r1 = doRowHi4(n + 1);
                int32x4_t r2 = doRowHi4(n + 2);
                int32x4_t r3 = doRowHi4(n + 3);
                int32x4_t t0 = vtrn1q_s32(r0, r1);
                int32x4_t t1 = vtrn2q_s32(r0, r1);
                int32x4_t t2 = vtrn1q_s32(r2, r3);
                int32x4_t t3 = vtrn2q_s32(r2, r3);
                int32x4_t dg0 = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                int32x4_t dg1 = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                int32x4_t dg2 = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                int32x4_t dg3 = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                auto cvtSc4 = [](const int8_t* p) -> float32x4_t {
                    uint32_t u = 0;
                    std::memcpy(&u, p, 4);
                    int16x8_t s16 = vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(u)));
                    return vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
                };
                float32x4_t acc = vld1q_f32(spSum + n);
                (void)vb0;
                (void)vb1;
                (void)vb2;
                (void)vb3;
                acc = vmlaq_f32(acc, vcvtq_f32_s32(dg0), cvtSc4(sc0 + n));
                acc = vmlaq_f32(acc, vcvtq_f32_s32(dg1), cvtSc4(sc1 + n));
                acc = vmlaq_f32(acc, vcvtq_f32_s32(dg2), cvtSc4(sc2 + n));
                acc = vmlaq_f32(acc, vcvtq_f32_s32(dg3), cvtSc4(sc3 + n));
                vst1q_f32(spSum + n, acc);
            }
        }
        for (int n = 0; n < 256; n += 4) {
            float32x4_t dv = vcvt_f32_f16(vld1_f16(d1024 + n));
            float32x4_t prev = vld1q_f32(tileAcc + n);
            vst1q_f32(tileAcc + n, vmlaq_f32(prev, vld1q_f32(spSum + n), vmulq_f32(dv, vScale)));
        }
    }
    float32x4_t vmax = vdupq_n_f32(-1e30f);
    for (int n = 0; n < 256; n += 4)
        vmax = vmaxq_f32(vmax, vld1q_f32(tileAcc + n));
    return vmaxvq_f32(vmax);
}

static inline void CpuGemvQ6K210_SplitExactVerifyTile(const uint8_t* __restrict__ hi4Base,
                                                      const uint8_t* __restrict__ lo2Base, int tile, int kSpans256,
                                                      const int8_t* __restrict__ xEv, const int8_t* __restrict__ xOd,
                                                      float xSc, int32_t& outTok, float& outLogit)
{
    constexpr size_t kHiChunk = 149504;
    constexpr size_t kLoChunk = 65536;
    const float32x4_t vScale = vdupq_n_f32(xSc * (1.0f / 1024.0f));
    const uint8x16_t vMask03 = vdupq_n_u8(0x03);
    alignas(64) float tileAcc[256];
    alignas(64) float spSum[256];
    std::memset(tileAcc, 0, sizeof(tileAcc));

    for (int kb = 0; kb < kSpans256; ++kb) {
        const int spIdx = tile * kSpans256 + kb;
        const int ch = spIdx >> 2;
        const int sInCh = spIdx & 3;
        const uint8_t* chHi = hi4Base + static_cast<size_t>(ch) * kHiChunk;
        const uint8_t* bHiBase = chHi + static_cast<size_t>(sInCh) * 32768;
        const uint8_t* qLoBase = lo2Base + static_cast<size_t>(ch) * kLoChunk + static_cast<size_t>(sInCh) * 16384;
        const int8_t* scBase = reinterpret_cast<const int8_t*>(chHi + 131072 + static_cast<size_t>(sInCh) * 4096);
        const __fp16* d1024 = reinterpret_cast<const __fp16*>(chHi + 147456 + static_cast<size_t>(sInCh) * 512);
        std::memset(spSum, 0, sizeof(spSum));

        for (int kf = 0; kf < 4; ++kf) {
            const int gx0 = kb * 8 + kf * 2;
            const int gx1 = gx0 + 1;
            const int8x16_t xv0e = vld1q_s8(xEv + gx0 * 16);
            const int8x16_t xv0o = vld1q_s8(xOd + gx0 * 16);
            const int8x16_t xv1e = vld1q_s8(xEv + gx1 * 16);
            const int8x16_t xv1o = vld1q_s8(xOd + gx1 * 16);
            const int g0 = kf * 4;
            const int8_t* sc0 = scBase + (g0 + 0) * 256;
            const int8_t* sc1 = scBase + (g0 + 1) * 256;
            const int8_t* sc2 = scBase + (g0 + 2) * 256;
            const int8_t* sc3 = scBase + (g0 + 3) * 256;
            const int8_t* pHi = reinterpret_cast<const int8_t*>(bHiBase + static_cast<size_t>(kf) * 8192);
            const uint8_t* pLo = qLoBase + static_cast<size_t>(kf & 1) * 8192;
            const bool hiShift = (kf >= 2);

            auto doRowQ6 = [&](int row) -> int32x4_t {
                const int8_t* rh = pHi + row * 32;
                const uint8_t* rl = pLo + row * 32;
                int8x16_t bh0 = vld1q_s8(rh);
                int8x16_t bh1 = vld1q_s8(rh + 16);
                uint8x16_t ql0 = vld1q_u8(rl);
                uint8x16_t ql1 = vld1q_u8(rl + 16);
                if (hiShift) {
                    ql0 = vshrq_n_u8(ql0, 2);
                    ql1 = vshrq_n_u8(ql1, 2);
                }
                int8x16_t q6_0e = vaddq_s8(vshlq_n_s8(vshrq_n_s8(vshlq_n_s8(bh0, 4), 4), 2),
                                           vreinterpretq_s8_u8(vandq_u8(ql0, vMask03)));
                int8x16_t q6_0o = vaddq_s8(vshlq_n_s8(vshrq_n_s8(bh0, 4), 2),
                                           vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ql0, 4), vMask03)));
                int8x16_t q6_1e = vaddq_s8(vshlq_n_s8(vshrq_n_s8(vshlq_n_s8(bh1, 4), 4), 2),
                                           vreinterpretq_s8_u8(vandq_u8(ql1, vMask03)));
                int8x16_t q6_1o = vaddq_s8(vshlq_n_s8(vshrq_n_s8(bh1, 4), 2),
                                           vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ql1, 4), vMask03)));
                int32x4_t v0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q6_0e, xv0e), q6_0o, xv0o);
                int32x4_t v1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q6_1e, xv1e), q6_1o, xv1o);
                return vpaddq_s32(v0, v1);
            };
            for (int n = 0; n < 256; n += 4) {
                int32x4_t r0 = doRowQ6(n + 0);
                int32x4_t r1 = doRowQ6(n + 1);
                int32x4_t r2 = doRowQ6(n + 2);
                int32x4_t r3 = doRowQ6(n + 3);
                int32x4_t t0 = vtrn1q_s32(r0, r1);
                int32x4_t t1 = vtrn2q_s32(r0, r1);
                int32x4_t t2 = vtrn1q_s32(r2, r3);
                int32x4_t t3 = vtrn2q_s32(r2, r3);
                int32x4_t dg0 = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                int32x4_t dg1 = vreinterpretq_s32_s64(vzip1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                int32x4_t dg2 = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                int32x4_t dg3 = vreinterpretq_s32_s64(vzip2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                auto cvtSc4 = [](const int8_t* p) -> float32x4_t {
                    uint32_t u = 0;
                    std::memcpy(&u, p, 4);
                    int16x8_t s16 = vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(u)));
                    return vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
                };
                float32x4_t acc = vld1q_f32(spSum + n);
                acc = vmlaq_f32(acc, vcvtq_f32_s32(dg0), cvtSc4(sc0 + n));
                acc = vmlaq_f32(acc, vcvtq_f32_s32(dg1), cvtSc4(sc1 + n));
                acc = vmlaq_f32(acc, vcvtq_f32_s32(dg2), cvtSc4(sc2 + n));
                acc = vmlaq_f32(acc, vcvtq_f32_s32(dg3), cvtSc4(sc3 + n));
                vst1q_f32(spSum + n, acc);
            }
        }
        for (int n = 0; n < 256; n += 4) {
            float32x4_t dv = vcvt_f32_f16(vld1_f16(d1024 + n));
            float32x4_t prev = vld1q_f32(tileAcc + n);
            vst1q_f32(tileAcc + n, vmlaq_f32(prev, vld1q_f32(spSum + n), vmulq_f32(dv, vScale)));
        }
    }
    int bestJ = 0;
    float bestV = tileAcc[0];
    for (int j = 1; j < 256; ++j)
        if (tileAcc[j] > bestV) {
            bestV = tileAcc[j];
            bestJ = j;
        }
    outTok = tile * 256 + bestJ;
    outLogit = bestV;
}

static inline void FinishHi4PrefixVerify(const float* xF32, const uint8_t* hi4Base, const uint8_t* lo2Base,
                                         const float* npuTileMax, int lmNpuNT, const float* cpuTileMax, int totalNT,
                                         float margin, int32_t& outTok, float& outLogit, int& outNSurv)
{
    float gMax = -1e30f;
    for (int t = 0; t < lmNpuNT; ++t)
        if (npuTileMax[t] > gMax)
            gMax = npuTileMax[t];
    if (cpuTileMax) {
        for (int t = lmNpuNT; t < totalNT; ++t)
            if (cpuTileMax[t] > gMax)
                gMax = cpuTileMax[t];
    }
    int surv[64];
    float survV[64];
    int nSurv = 0;
    float thresh = gMax - margin;
    for (int t = 0; t < totalNT; ++t) {
        float v = (t < lmNpuNT) ? npuTileMax[t] : (cpuTileMax ? cpuTileMax[t] : -1e30f);
        if (v >= thresh) {
            if (nSurv < 64) {
                surv[nSurv] = t;
                survV[nSurv] = v;
                ++nSurv;
            } else {
                int minI = 0;
                for (int j = 1; j < 64; ++j)
                    if (survV[j] < survV[minI])
                        minI = j;
                if (v > survV[minI]) {
                    surv[minI] = t;
                    survV[minI] = v;
                }
            }
        }
    }
    if (nSurv == 0) {
        int bt = 0;
        float bv = -1e30f;
        for (int t = 0; t < totalNT; ++t) {
            float v = (t < lmNpuNT) ? npuTileMax[t] : (cpuTileMax ? cpuTileMax[t] : -1e30f);
            if (v > bv) {
                bv = v;
                bt = t;
            }
        }
        surv[nSurv++] = bt;
    }
    alignas(64) int8_t xEv[1024], xOd[1024];
    alignas(64) float xSum[256];
    float xSc = 1.0f;
    QuantizeX_Q4K_Q6K(xF32, 2048, xEv, xOd, xSum, xSc);
    int32_t bestTok = -1;
    float bestLog = -1e30f;
    for (int i = 0; i < nSurv; ++i) {
        int32_t tt = -1;
        float tl = -1e30f;
        CpuGemvQ6K210_SplitExactVerifyTile(hi4Base, lo2Base, surv[i], 8, xEv, xOd, xSc, tt, tl);
        if (tl > bestLog) {
            bestLog = tl;
            bestTok = tt;
        }
    }
    outTok = bestTok;
    outLogit = bestLog;
    outNSurv = nSurv;
}

// Persistent low-latency spin-barrier thread pool for Multi-IP ION mailbox execution
class SpinPool {
public:
    static inline int CoreForTid(int tid)
    {
        static constexpr int kOrder[10] = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
        return kOrder[tid % 10];
    }
    explicit SpinPool(int nt)
    {
        int avail = PinBigMidCores();
        // Reserve 1 core for main RunSync thread? Actually main thread sleeps inside ioctl during RunSync!
        // Keep nThreads <= avail so spinning workers NEVER preempt each other!
        int maxT = (avail >= 2) ? avail : 1;
        nThreads = (nt > maxT) ? maxT : (nt < 1 ? 1 : nt);
        workers.reserve(nThreads - 1);
        for (int t = 1; t < nThreads; ++t) {
            workers.emplace_back([this, t]() {
                PinBigMidCores();
                workerLoop(t);
            });
        }
    }
    ~SpinPool()
    {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            awake = true;
        }
        cv.notify_all();
        for (auto& w : workers)
            if (w.joinable())
                w.join();
    }

    void enterActive()
    {
        {
            std::lock_guard<std::mutex> lk(mu);
            awake = true;
        }
        cv.notify_all();
    }
    void leaveActive()
    {
        std::lock_guard<std::mutex> lk(mu);
        awake = false;
    }

    void parallelFor(int nItems, std::function<void(int, int)> fn)
    {
        if (nItems <= 0)
            return;
        if (nThreads == 1 || nItems == 1) {
            fn(0, nItems);
            return;
        }
        if (!awake.load(std::memory_order_acquire))
            enterActive();
        curFn = &fn;
        curItems = nItems;
        int ch = (nItems >= 128) ? 4 : ((nItems >= nThreads * 4) ? 2 : 1);
        curChunk = ch;
        nextIdx.store(0, std::memory_order_relaxed);
        doneCnt.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        // Caller (tid=0) + workers dynamically steal chunks -> ZERO tail-thread stall!
        while (true) {
            int lo = nextIdx.fetch_add(ch, std::memory_order_relaxed);
            if (lo >= nItems)
                break;
            int hi = (lo + ch < nItems) ? (lo + ch) : nItems;
            fn(lo, hi);
        }
        while (doneCnt.load(std::memory_order_acquire) < (nThreads - 1)) {
            asm volatile("yield" ::: "memory");
        }
    }

    int size() const { return nThreads; }

private:
    void workerLoop(int tid)
    {
        uint64_t myEp = 0;
        while (true) {
            if (!awake.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return stop || awake.load(std::memory_order_relaxed); });
                if (stop)
                    return;
            }
            uint64_t ep = epoch.load(std::memory_order_acquire);
            if (ep == myEp) {
                if (stop)
                    return;
                asm volatile("yield" ::: "memory");
                continue;
            }
            myEp = ep;
            int n = curItems;
            int ch = curChunk;
            auto* f = curFn;
            while (true) {
                int lo = nextIdx.fetch_add(ch, std::memory_order_relaxed);
                if (lo >= n)
                    break;
                int hi = (lo + ch < n) ? (lo + ch) : n;
                (*f)(lo, hi);
            }
            doneCnt.fetch_add(1, std::memory_order_release);
        }
    }

    int nThreads;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> awake{false};
    bool stop{false};
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> doneCnt{0};
    std::atomic<int> nextIdx{0};
    int curItems{0};
    int curChunk{1};
    std::function<void(int, int)>* curFn{nullptr};
};

struct LayerHostDesc {
    const uint8_t* tbPtr = nullptr;
    const uint8_t* ebPtr = nullptr;
    uint32_t isGdn = 1;
    uint32_t aFmt = 3;
    uint32_t aOff = 0;
    uint32_t bOff = 0;
    uint32_t shGateOff = 0;
    uint32_t shGOff = 0;
    uint32_t shUOff = 0;
    uint32_t shDOff = 0;
    uint32_t expBaseOff = 0;
    uint32_t expStride = 0;
    uint32_t expUpOff = 0;
    uint32_t expDnOff = 0;
    uint32_t eDnFmt = 3;  // 3=Q4K148, 4=Q6K210
    uint32_t shDnFmt = 3; // 3=Q4K148, 4=Q6K210
    uint32_t hcADownOff = 0;
    uint32_t hcAUpOff = 0;
    uint32_t hcFDownOff = 0;
    uint32_t hcFUpOff = 0;
};

struct StageMailboxSession {
    volatile int32_t* yI32 = nullptr;
    float* yF32 = nullptr;
    const LayerHostDesc* layers = nullptr;
    int nLayers = 0;
    const uint8_t* lmPtr = nullptr;
    uint32_t lmOff = 0;
    std::atomic<bool> stopStage{false};
    int32_t cpuBestTok = -1;
    float cpuBestLogit = -1e30f;
    alignas(64) float cpuTileMax[970]{};
    int opsHandled = 0;
    double cpuBusyUs = 0.0;
    int preSleepUs = 0;
    bool autoWakePool = false;
    std::mutex stopMu;
    std::condition_variable stopCv;
};

static inline float DotF32Neon(const float* a, const float* b, int n)
{
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

static inline void RunStageMailboxLoop(SpinPool& pool, StageMailboxSession& sess)
{
    alignas(64) int8_t xEv[4096], xOd[4096];
    alignas(64) float xSum[256];
    alignas(64) float guBuf[5][1024];
    alignas(64) float actBuf[5][512];
    alignas(64) int8_t eEv[5][256], eOd[5][256];
    alignas(64) float eSum[5][16], eSc[5], eW[5];
    int32_t eId[5];
    alignas(64) float hcdPart[12][256];
    alignas(64) float aoPart[6][8][256];
    alignas(64) float dnPart[5][2048];
    alignas(64) float qkvPart[2][16][256];
    float cachedMoeXSc = 1.0f;

    int32_t lastSeq = 0;
    volatile int32_t* tx = sess.yI32 + 10368;
    volatile int32_t* rx = sess.yI32 + 10384;

    if (sess.preSleepUs > 0) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(sess.preSleepUs);
        {
            std::unique_lock<std::mutex> lk(sess.stopMu);
            sess.stopCv.wait_until(lk, deadline, [&]() { return sess.stopStage.load(std::memory_order_acquire); });
        }
        if (sess.autoWakePool && !sess.stopStage.load(std::memory_order_acquire)) {
            pool.enterActive();
        }
        if (sess.lmPtr == nullptr)
            return;
    }

    while (!sess.stopStage.load(std::memory_order_acquire)) {
        CivacRange(const_cast<int32_t*>(tx), 64);
        int32_t seq = tx[0];
        if (seq <= lastSeq) {
            asm volatile("yield" ::: "memory");
            continue;
        }
        int32_t op = tx[1];
        int32_t lIdx = tx[2];
        int32_t arg0 = tx[3];
        int32_t arg1 = tx[4];
        int32_t arg2 = tx[5];
        lastSeq = seq;
        ++sess.opsHandled;

        if (op == 1 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_GDN_Z_ONLY: tiles [arg0 .. arg1-1] -> yF32[6144 .. 6144+(arg1-arg0)*256-1]
            const auto& L = sess.layers[lIdx];
            int tStart = (arg0 >= 32 && arg0 < 48) ? arg0 : 32;
            int tCnt = (arg1 > tStart && arg1 <= 48) ? (arg1 - tStart) : (48 - tStart);
            CivacRange(sess.yF32, 2048 * sizeof(float));
            float xSc = 1.0f;
            QuantizeX_Q4K_Q6K(sess.yF32, 2048, xEv, xOd, xSum, xSc);
            pool.parallelFor(tCnt, [&](int lo, int hi) {
                if (L.aFmt == 4) {
                    CpuGemvQ6K210_TileRange(L.tbPtr + L.aOff, tStart + lo, hi - lo, 8, xEv, xOd, xSc,
                                            sess.yF32 + 6144 + lo * 256);
                } else {
                    CpuGemvQ4K148_TileRange(L.tbPtr + L.aOff, tStart + lo, hi - lo, 4, xEv, xOd, xSum, xSc,
                                            sess.yF32 + 6144 + lo * 256);
                }
            });
            CvacRange(sess.yF32 + 6144, static_cast<size_t>(tCnt) * 256 * sizeof(float));
            rx[0] = seq;
            CvacRange(const_cast<int32_t*>(rx), 64);
        } else if (op == 5 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_GDN_QKV_AND_Z: Phase1 tiles [arg0..31] -> yF32[2048..] ACK seq; Phase2 tiles [32..47] -> yF32[6144..]
            // ACK seq+1
            const auto& L = sess.layers[lIdx];
            CivacRange(sess.yF32, 2048 * sizeof(float));
            float xSc = 1.0f;
            QuantizeX_Q4K_Q6K(sess.yF32, 2048, xEv, xOd, xSum, xSc);
            int nRem = 32 - arg0;
            if (nRem > 16)
                nRem = 16;
            if (nRem > 0) {
                pool.parallelFor(nRem * 2, [&](int lo, int hi) {
                    for (int idx = lo; idx < hi; ++idx) {
                        int t = idx >> 1;
                        int h = idx & 1;
                        float* dst = qkvPart[h][t];
                        if (L.aFmt == 4) {
                            CpuGemvQ6K210_OneTile(L.tbPtr + L.aOff, arg0 + t, 8, xEv, xOd, xSc, dst, h * 4, h * 4 + 4);
                        } else {
                            alignas(64) float tmpS[256];
                            int sp0 = (arg0 + t) * 4 + h * 2;
                            CpuGemvQ4K148_OneSpan(L.tbPtr + L.aOff, sp0, xEv + (h * 2) * 256, xOd + (h * 2) * 256,
                                                  xSum + (h * 2) * 16, xSc, dst);
                            CpuGemvQ4K148_OneSpan(L.tbPtr + L.aOff, sp0 + 1, xEv + (h * 2 + 1) * 256,
                                                  xOd + (h * 2 + 1) * 256, xSum + (h * 2 + 1) * 16, xSc, tmpS);
                            for (int n = 0; n < 256; n += 4)
                                vst1q_f32(dst + n, vaddq_f32(vld1q_f32(dst + n), vld1q_f32(tmpS + n)));
                        }
                    }
                });
                for (int t = 0; t < nRem; ++t) {
                    float* out = sess.yF32 + 2048 + t * 256;
                    for (int n = 0; n < 256; n += 4)
                        vst1q_f32(out + n, vaddq_f32(vld1q_f32(qkvPart[0][t] + n), vld1q_f32(qkvPart[1][t] + n)));
                }
                CvacRange(sess.yF32 + 2048, static_cast<size_t>(nRem) * 256 * sizeof(float));
            }
            rx[0] = seq;
            CvacRange(const_cast<int32_t*>(rx), 64);
            pool.parallelFor(16, [&](int lo, int hi) {
                if (L.aFmt == 4) {
                    CpuGemvQ6K210_TileRange(L.tbPtr + L.aOff, 32 + lo, hi - lo, 8, xEv, xOd, xSc,
                                            sess.yF32 + 6144 + lo * 256);
                } else {
                    CpuGemvQ4K148_TileRange(L.tbPtr + L.aOff, 32 + lo, hi - lo, 4, xEv, xOd, xSum, xSc,
                                            sess.yF32 + 6144 + lo * 256);
                }
            });
            CvacRange(sess.yF32 + 6144, 4096 * sizeof(float));
            rx[0] = seq + 1;
            CvacRange(const_cast<int32_t*>(rx), 64);
            lastSeq = seq + 1;
        } else if (op == 4 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_ATTN_OUT (v42): 24/32-way K-span split across all 16 cores! x[4096], tiles [arg0..7] -> yF32[6144..]
            const auto& L = sess.layers[lIdx];
            CivacRange(sess.yF32, 4096 * sizeof(float));
            float xSc = 1.0f;
            QuantizeX_Q4K_Q6K(sess.yF32, 4096, xEv, xOd, xSum, xSc);
            int nRem = 8 - arg0;
            if (nRem > 6)
                nRem = 6;
            if (nRem > 0) {
                pool.parallelFor(nRem * 8, [&](int lo, int hi) {
                    for (int idx = lo; idx < hi; ++idx) {
                        int t = idx >> 3;
                        int sp = idx & 7;
                        CpuGemvQ4K148_OneSpan(L.tbPtr + L.bOff, (arg0 + t) * 8 + sp, xEv + sp * 256, xOd + sp * 256,
                                              xSum + sp * 16, xSc, aoPart[t][sp]);
                    }
                });
                for (int t = 0; t < nRem; ++t) {
                    float* dst = sess.yF32 + 6144 + t * 256;
                    for (int n = 0; n < 256; n += 4) {
                        float32x4_t a0 = vaddq_f32(vaddq_f32(vld1q_f32(aoPart[t][0] + n), vld1q_f32(aoPart[t][1] + n)),
                                                   vaddq_f32(vld1q_f32(aoPart[t][2] + n), vld1q_f32(aoPart[t][3] + n)));
                        float32x4_t a1 = vaddq_f32(vaddq_f32(vld1q_f32(aoPart[t][4] + n), vld1q_f32(aoPart[t][5] + n)),
                                                   vaddq_f32(vld1q_f32(aoPart[t][6] + n), vld1q_f32(aoPart[t][7] + n)));
                        vst1q_f32(dst + n, vaddq_f32(a0, a1));
                    }
                }
                CvacRange(sess.yF32 + 6144, static_cast<size_t>(nRem) * 256 * sizeof(float));
            }
            rx[0] = seq;
            CvacRange(const_cast<int32_t*>(rx), 64);
        } else if (op == 6 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_QSA_Q (v42b): 2-way half-K split -> 20-24 tasks across all 16 cores!
            const auto& L = sess.layers[lIdx];
            CivacRange(sess.yF32, 2048 * sizeof(float));
            float xSc = 1.0f;
            QuantizeX_Q4K_Q6K(sess.yF32, 2048, xEv, xOd, xSum, xSc);
            int nRem = 32 - arg0;
            if (nRem > 16)
                nRem = 16;
            if (nRem > 0) {
                pool.parallelFor(nRem * 2, [&](int lo, int hi) {
                    for (int idx = lo; idx < hi; ++idx) {
                        int t = idx >> 1;
                        int h = idx & 1;
                        float* dst = qkvPart[h][t];
                        if (L.aFmt == 4) {
                            CpuGemvQ6K210_OneTile(L.tbPtr + L.aOff, arg0 + t, 8, xEv, xOd, xSc, dst, h * 4, h * 4 + 4);
                        } else {
                            alignas(64) float tmpS[256];
                            int sp0 = (arg0 + t) * 4 + h * 2;
                            CpuGemvQ4K148_OneSpan(L.tbPtr + L.aOff, sp0, xEv + (h * 2) * 256, xOd + (h * 2) * 256,
                                                  xSum + (h * 2) * 16, xSc, dst);
                            CpuGemvQ4K148_OneSpan(L.tbPtr + L.aOff, sp0 + 1, xEv + (h * 2 + 1) * 256,
                                                  xOd + (h * 2 + 1) * 256, xSum + (h * 2 + 1) * 16, xSc, tmpS);
                            for (int n = 0; n < 256; n += 4)
                                vst1q_f32(dst + n, vaddq_f32(vld1q_f32(dst + n), vld1q_f32(tmpS + n)));
                        }
                    }
                });
                for (int t = 0; t < nRem; ++t) {
                    float* out = sess.yF32 + 2048 + t * 256;
                    for (int n = 0; n < 256; n += 4)
                        vst1q_f32(out + n, vaddq_f32(vld1q_f32(qkvPart[0][t] + n), vld1q_f32(qkvPart[1][t] + n)));
                }
                CvacRange(sess.yF32 + 2048, static_cast<size_t>(nRem) * 256 * sizeof(float));
            }
            rx[0] = seq;
            CvacRange(const_cast<int32_t*>(rx), 64);
        } else if (op == 7 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_EARLY_SHARED (v40): runs shared_exp (shGate + sh_gu + SiLU + sh_dn -> yF32[2048..4095]) WHILE NPU runs
            // Router!
            const auto& L = sess.layers[lIdx];
            CivacRange(sess.yF32, 2048 * sizeof(float));
            const float* shGatePtr = reinterpret_cast<const float*>(L.tbPtr + L.shGateOff);
            float shDot = DotF32Neon(sess.yF32, shGatePtr, 2048);
            eW[0] = 1.0f / (1.0f + std::exp(-shDot));
            QuantizeX_Q4K_Q6K(sess.yF32, 2048, xEv, xOd, xSum, cachedMoeXSc);
            pool.parallelFor(4, [&](int lo, int hi) {
                for (int tl = lo; tl < hi; ++tl) {
                    if (tl < 2) {
                        CpuGemvQ4K148_TileRange(L.tbPtr + L.shGOff, tl, 1, 4, xEv, xOd, xSum, cachedMoeXSc,
                                                guBuf[0] + tl * 256);
                    } else {
                        CpuGemvQ4K148_TileRange(L.tbPtr + L.shUOff, tl - 2, 1, 4, xEv, xOd, xSum, cachedMoeXSc,
                                                guBuf[0] + tl * 256);
                    }
                }
            });
            for (int i = 0; i < 512; ++i) {
                float g = guBuf[0][i];
                actBuf[0][i] = (g / (1.0f + std::exp(-g))) * guBuf[0][512 + i];
            }
            QuantizeX_Q4K_Q6K(actBuf[0], 512, eEv[0], eOd[0], eSum[0], eSc[0]);
            pool.parallelFor(8, [&](int lo, int hi) {
                for (int tl = lo; tl < hi; ++tl) {
                    float* dst = sess.yF32 + 2048 + tl * 256;
                    if (L.shDnFmt == 4) {
                        CpuGemvQ6K210_TileRange(L.tbPtr + L.shDOff, tl, 1, 2, eEv[0], eOd[0], eSc[0], dst, eW[0],
                                                false);
                    } else {
                        CpuGemvQ4K148_TileRange(L.tbPtr + L.shDOff, tl, 1, 1, eEv[0], eOd[0], eSum[0], eSc[0], dst,
                                                eW[0], false);
                    }
                }
            });
        } else if (op == 8 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_HC_UP (v40): x[256] in yF32[0..255], tiles [arg0..arg1-1] -> yF32[2048..6143]
            const auto& L = sess.layers[lIdx];
            uint32_t uOff = (arg0 == 0) ? L.hcAUpOff : L.hcFUpOff;
            int tStart = arg1;
            int tCnt = arg2 - arg1;
            CivacRange(sess.yF32, 256 * sizeof(float));
            float xSc = 1.0f;
            QuantizeX_Q4K_Q6K(sess.yF32, 256, xEv, xOd, xSum, xSc);
            pool.parallelFor(tCnt, [&](int lo, int hi) {
                CpuGemvQ4K148_K256_TileRange(L.tbPtr + uOff, tStart + lo, hi - lo, xEv, xOd, xSum, xSc,
                                             sess.yF32 + 2048 + lo * 256);
            });
            CvacRange(sess.yF32 + 2048, static_cast<size_t>(tCnt) * 256 * sizeof(float));
            rx[0] = seq;
            CvacRange(const_cast<int32_t*>(rx), 64);
        } else if (op == 9 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_HC_DOWN_KSPLIT (v41): xn[spStart*512..8191] in yF32[0..spCnt*512-1], k_spans [arg1..arg2-1] ->
            // yF32[0..255]
            const auto& L = sess.layers[lIdx];
            uint32_t dOff = (arg0 == 0) ? L.hcADownOff : L.hcFDownOff;
            int spStart = arg1;
            int spCnt = arg2 - arg1;
            if (spCnt < 1)
                spCnt = 1;
            if (spCnt > 12)
                spCnt = 12;
            int nIn = spCnt * 512;
            CivacRange(sess.yF32, static_cast<size_t>(nIn) * sizeof(float));
            float xSc = 1.0f;
            QuantizeX_Q4K_Q6K(sess.yF32, nIn, xEv, xOd, xSum, xSc);
            pool.parallelFor(spCnt, [&](int lo, int hi) {
                for (int sp = lo; sp < hi; ++sp) {
                    CpuGemvQ4K148_OneSpan(L.tbPtr + dOff, spStart + sp, xEv + sp * 256, xOd + sp * 256, xSum + sp * 16,
                                          xSc, hcdPart[sp]);
                }
            });
            for (int n = 0; n < 256; n += 4) {
                float32x4_t acc = vld1q_f32(hcdPart[0] + n);
                for (int sp = 1; sp < spCnt; ++sp)
                    acc = vaddq_f32(acc, vld1q_f32(hcdPart[sp] + n));
                vst1q_f32(sess.yF32 + n, acc);
            }
            CvacRange(sess.yF32, 256 * sizeof(float));
            rx[0] = seq;
            CvacRange(const_cast<int32_t*>(rx), 64);
        } else if (op == 10 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_HC_DOWN_Q8_KSPLIT (v43): xn[4096..8191] in yF32[0..4095], Q8_0 278K spans [arg1..arg2-1] ->
            // yF32[0..255]
            const auto& L = sess.layers[lIdx];
            uint32_t dOff = (arg0 == 0) ? L.hcADownOff : L.hcFDownOff;
            int spStart = arg1;
            int spCnt = arg2 - arg1;
            if (spCnt < 1)
                spCnt = 1;
            if (spCnt > 8)
                spCnt = 8;
            int nIn = spCnt * 512;
            CivacRange(sess.yF32, static_cast<size_t>(nIn) * sizeof(float));
            float mx = 1e-6f;
            for (int i = 0; i < nIn; ++i) {
                float a = std::fabs(sess.yF32[i]);
                if (a > mx)
                    mx = a;
            }
            float xSc = mx / 127.0f;
            float invSc = 127.0f / mx;
            alignas(64) int8_t xQ8[4096];
            for (int i = 0; i < nIn; ++i) {
                int v = static_cast<int>(std::lrintf(sess.yF32[i] * invSc));
                if (v > 127)
                    v = 127;
                else if (v < -127)
                    v = -127;
                xQ8[i] = static_cast<int8_t>(v);
            }
            pool.parallelFor(spCnt * 2, [&](int lo, int hi) {
                for (int idx = lo; idx < hi; ++idx) {
                    int sp = idx >> 1;
                    int rh = (idx & 1) * 128;
                    CpuGemvQ8_278K_OneSpanHalf(L.tbPtr + dOff, spStart + sp, rh, xQ8 + sp * 512, xSc, hcdPart[sp] + rh);
                }
            });
            for (int n = 0; n < 256; n += 4) {
                float32x4_t acc = vld1q_f32(hcdPart[0] + n);
                for (int sp = 1; sp < spCnt; ++sp)
                    acc = vaddq_f32(acc, vld1q_f32(hcdPart[sp] + n));
                vst1q_f32(sess.yF32 + n, acc);
            }
            CvacRange(sess.yF32, 256 * sizeof(float));
            rx[0] = seq;
            CvacRange(const_cast<int32_t*>(rx), 64);
        } else if (op == 2 && lIdx >= 0 && lIdx < sess.nLayers) {
            // OP_MOE: shared_exp (unless arg2==1 already done in op==7!) + routed experts [nNpuE .. nNpuE+nCpuR-1] ->
            // yF32[2048..4095]
            const auto& L = sess.layers[lIdx];
            int nNpuE = arg0;
            int nCpuR = arg1;
            bool shDone = (arg2 != 0);
            CivacRange(const_cast<int32_t*>(sess.yI32 + 10400), 64);
            const int32_t* metaI = const_cast<const int32_t*>(sess.yI32 + 10400);
            const float* metaF = reinterpret_cast<const float*>(metaI + 8);
            float xSc = cachedMoeXSc;
            if (!shDone) {
                CivacRange(sess.yF32, 2048 * sizeof(float));
                const float* shGatePtr = reinterpret_cast<const float*>(L.tbPtr + L.shGateOff);
                float shDot = DotF32Neon(sess.yF32, shGatePtr, 2048);
                eW[0] = 1.0f / (1.0f + std::exp(-shDot));
                eId[0] = -1;
                QuantizeX_Q4K_Q6K(sess.yF32, 2048, xEv, xOd, xSum, xSc);
            }
            for (int r = 0; r < nCpuR; ++r) {
                eId[1 + r] = metaI[nNpuE + r];
                eW[1 + r] = metaF[nNpuE + r];
            }
            int eStart = shDone ? 1 : 0;
            int eCount = shDone ? nCpuR : (1 + nCpuR);
            if (eCount > 0) {
                pool.parallelFor(eCount * 4, [&](int lo, int hi) {
                    for (int task = lo; task < hi; ++task) {
                        int e = eStart + (task >> 2);
                        int tl = task & 3;
                        if (e == 0) {
                            if (tl < 2) {
                                CpuGemvQ4K148_TileRange(L.tbPtr + L.shGOff, tl, 1, 4, xEv, xOd, xSum, xSc,
                                                        guBuf[0] + tl * 256);
                            } else {
                                CpuGemvQ4K148_TileRange(L.tbPtr + L.shUOff, tl - 2, 1, 4, xEv, xOd, xSum, xSc,
                                                        guBuf[0] + tl * 256);
                            }
                        } else {
                            const uint8_t* ep = L.ebPtr + L.expBaseOff + static_cast<size_t>(eId[e]) * L.expStride;
                            if (tl < 2) {
                                CpuGemvQ4K148_TileRange(ep, tl, 1, 4, xEv, xOd, xSum, xSc, guBuf[e] + tl * 256);
                            } else {
                                CpuGemvQ4K148_TileRange(ep + L.expUpOff, tl - 2, 1, 4, xEv, xOd, xSum, xSc,
                                                        guBuf[e] + tl * 256);
                            }
                        }
                    }
                });
                for (int e = eStart; e < 1 + nCpuR; ++e) {
                    for (int i = 0; i < 512; ++i) {
                        float g = guBuf[e][i];
                        actBuf[e][i] = (g / (1.0f + std::exp(-g))) * guBuf[e][512 + i];
                    }
                    QuantizeX_Q4K_Q6K(actBuf[e], 512, eEv[e], eOd[e], eSum[e], eSc[e]);
                }
                pool.parallelFor(eCount * 8, [&](int lo, int hi) {
                    for (int idx = lo; idx < hi; ++idx) {
                        int k = idx >> 3;
                        int tl = idx & 7;
                        int e = eStart + k;
                        float* dst = dnPart[k] + tl * 256;
                        if (e == 0) {
                            if (L.shDnFmt == 4) {
                                CpuGemvQ6K210_TileRange(L.tbPtr + L.shDOff, tl, 1, 2, eEv[0], eOd[0], eSc[0], dst,
                                                        eW[0], false);
                            } else {
                                CpuGemvQ4K148_TileRange(L.tbPtr + L.shDOff, tl, 1, 1, eEv[0], eOd[0], eSum[0], eSc[0],
                                                        dst, eW[0], false);
                            }
                        } else {
                            const uint8_t* dp = L.ebPtr + L.expBaseOff + static_cast<size_t>(eId[e]) * L.expStride +
                                                L.expDnOff;
                            if (L.eDnFmt == 4) {
                                CpuGemvQ6K210_TileRange(dp, tl, 1, 2, eEv[e], eOd[e], eSc[e], dst, eW[e], false);
                            } else {
                                CpuGemvQ4K148_TileRange(dp, tl, 1, 1, eEv[e], eOd[e], eSum[e], eSc[e], dst, eW[e],
                                                        false);
                            }
                        }
                    }
                });
                float* outMoe = sess.yF32 + 2048;
                for (int n = 0; n < 2048; n += 4) {
                    float32x4_t acc = shDone ? vld1q_f32(outMoe + n) : vld1q_f32(dnPart[0] + n);
                    for (int k = shDone ? 0 : 1; k < eCount; ++k) {
                        acc = vaddq_f32(acc, vld1q_f32(dnPart[k] + n));
                    }
                    vst1q_f32(outMoe + n, acc);
                }
            }
            CvacRange(sess.yF32 + 2048, 2048 * sizeof(float));
            rx[0] = seq;
            CvacRange(const_cast<int32_t*>(rx), 64);
        } else if (op == 3 && sess.lmPtr != nullptr) {
            // OP_LM_HEAD: tiles [arg0 .. arg1-1]; arg2==1 -> v44 Hi4Prefix (-30.5% DRAM, -50% ALU!)
            CivacRange(sess.yF32, 2048 * sizeof(float));
            float xSc = 1.0f;
            QuantizeX_Q4K_Q6K(sess.yF32, 2048, xEv, xOd, xSum, xSc);
            int nRem = arg1 - arg0;
            if (nRem > 0) {
                if (nRem > 970)
                    nRem = 970;
                if (arg2 == 1) {
                    alignas(64) float xGrpBias[128];
                    PrecomputeHi4Bias(xEv, xOd, 8, xGrpBias);
                    pool.parallelFor(nRem, [&](int lo, int hi) {
                        for (int t = lo; t < hi; ++t) {
                            sess.cpuTileMax[arg0 + t] = CpuGemvQ6K210_Hi4PrefixOneTile(
                                sess.lmPtr + sess.lmOff, arg0 + t, 8, xEv, xOd, xGrpBias, xSc);
                        }
                    });
                } else {
                    alignas(64) int32_t lmTileTok[970];
                    alignas(64) float lmTileLog[970];
                    pool.parallelFor(nRem, [&](int lo, int hi) {
                        for (int t = lo; t < hi; ++t) {
                            int32_t bt = (arg0 + t) * 256;
                            float bl = -1e30f;
                            CpuGemvQ6K210_ArgmaxRange(sess.lmPtr + sess.lmOff, arg0 + t, 1, 8, xEv, xOd, xSc, bt, bl);
                            lmTileTok[t] = bt;
                            lmTileLog[t] = bl;
                        }
                    });
                    int32_t bt = lmTileTok[0];
                    float bl = lmTileLog[0];
                    for (int t = 1; t < nRem; ++t) {
                        if (lmTileLog[t] > bl) {
                            bl = lmTileLog[t];
                            bt = lmTileTok[t];
                        }
                    }
                    sess.cpuBestTok = bt;
                    sess.cpuBestLogit = bl;
                }
            }
            return; // Stage 5 finishes after LM-Head!
        }
    }
}

class PersistentMailboxRunner {
public:
    explicit PersistentMailboxRunner(int nt) : pool(nt)
    {
        bool bigOnly = (nt < 0);
        dispTh = std::thread([this, bigOnly]() {
            if (bigOnly)
                PinBigOnlyCores();
            else
                PinBigMidCores();
            loop();
        });
    }
    void verifyHi4(const float* xF32, const uint8_t* hi4Base, const uint8_t* lo2Base, const float* npuTileMax,
                   int lmNpuNT, const float* cpuTileMax, int totalNT, float margin, int maxSurv, int32_t& outTok,
                   float& outLogit, int& outNSurv)
    {
        float gMax = -1e30f;
        for (int t = 0; t < lmNpuNT; ++t)
            if (npuTileMax[t] > gMax)
                gMax = npuTileMax[t];
        if (cpuTileMax) {
            for (int t = lmNpuNT; t < totalNT; ++t)
                if (cpuTileMax[t] > gMax)
                    gMax = cpuTileMax[t];
        }
        if (maxSurv > 64)
            maxSurv = 64;
        int surv[64];
        float survV[64];
        int nSurv = 0;
        float thresh = gMax - margin;
        for (int t = 0; t < totalNT; ++t) {
            float v = (t < lmNpuNT) ? npuTileMax[t] : (cpuTileMax ? cpuTileMax[t] : -1e30f);
            if (v >= thresh) {
                if (nSurv < maxSurv) {
                    surv[nSurv] = t;
                    survV[nSurv] = v;
                    ++nSurv;
                } else {
                    int minI = 0;
                    for (int j = 1; j < maxSurv; ++j)
                        if (survV[j] < survV[minI])
                            minI = j;
                    if (v > survV[minI]) {
                        surv[minI] = t;
                        survV[minI] = v;
                    }
                }
            }
        }
        if (nSurv == 0) {
            int bt = 0;
            float bv = -1e30f;
            for (int t = 0; t < totalNT; ++t) {
                float v = (t < lmNpuNT) ? npuTileMax[t] : (cpuTileMax ? cpuTileMax[t] : -1e30f);
                if (v > bv) {
                    bv = v;
                    bt = t;
                }
            }
            surv[nSurv++] = bt;
        }
        alignas(64) int8_t xEv[1024], xOd[1024];
        alignas(64) float xSum[256];
        float xSc = 1.0f;
        QuantizeX_Q4K_Q6K(xF32, 2048, xEv, xOd, xSum, xSc);
        alignas(64) int32_t sTok[64];
        alignas(64) float sLog[64];
        pool.parallelFor(nSurv, [&](int lo, int hi) {
            for (int i = lo; i < hi; ++i) {
                CpuGemvQ6K210_SplitExactVerifyTile(hi4Base, lo2Base, surv[i], 8, xEv, xOd, xSc, sTok[i], sLog[i]);
            }
        });
        int32_t bestTok = sTok[0];
        float bestLog = sLog[0];
        for (int i = 1; i < nSurv; ++i)
            if (sLog[i] > bestLog) {
                bestLog = sLog[i];
                bestTok = sTok[i];
            }
        outTok = bestTok;
        outLogit = bestLog;
        outNSurv = nSurv;
    }
    ~PersistentMailboxRunner()
    {
        stopAll.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            hasJob = true;
        }
        cv.notify_one();
        if (dispTh.joinable())
            dispTh.join();
    }
    void beginToken() { pool.enterActive(); }
    void endToken() { pool.leaveActive(); }

    void startStage(StageMailboxSession* s)
    {
        curSess = s;
        stageDone.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            hasJob = true;
        }
        cv.notify_one();
    }
    void finishStage(StageMailboxSession* s)
    {
        {
            std::lock_guard<std::mutex> lk(s->stopMu);
            s->stopStage.store(true, std::memory_order_release);
        }
        s->stopCv.notify_all();
        while (!stageDone.load(std::memory_order_acquire)) {
            asm volatile("yield" ::: "memory");
        }
    }
    SpinPool& getPool() { return pool; }

private:
    void loop()
    {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return hasJob || stopAll.load(std::memory_order_relaxed); });
                if (stopAll.load(std::memory_order_acquire))
                    return;
                hasJob = false;
            }
            RunStageMailboxLoop(pool, *curSess);
            stageDone.store(true, std::memory_order_release);
        }
    }
    SpinPool pool;
    std::thread dispTh;
    std::mutex mu;
    std::condition_variable cv;
    bool hasJob{false};
    std::atomic<bool> stopAll{false};
    std::atomic<bool> stageDone{true};
    StageMailboxSession* curSess{nullptr};
};

// V47: In-RAM Non-Expert Dense Trunk Converter -> SymW4 B32 [-8..+7] (147,456 B/chunk, 4.5 bpw, cos=0.992-0.994!)
// Routed MoE experts (20xQ4_K / 20xQ6_K) & shared experts are 100% UNTOUCHED!
static inline int8_t SymW4Clamp87(float v)
{
    int q = static_cast<int>(std::lrintf(v));
    if (q < -8)
        q = -8;
    if (q > 7)
        q = 7;
    return static_cast<int8_t>(q);
}
static inline uint16_t F32ToF16Bits(float f)
{
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
static inline float F16BitsToF32(uint16_t u)
{
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

// Patch B1: Group-128 Symmetric W4 [-8..+7] packer (2 groups x 256 FP16 scales = 1024 B per K=256 burst!)
// PACK_CHUNK = 131,072 + 4,096 = 135,168 B (4.125 bpw, -75.89 MB/tok across non-expert trunk; MoE experts 100%
// untouched!)
static inline void PackBurst256ToSymW4B128(const float* w256, uint8_t* dstW, uint16_t* dstSc)
{
    for (int g = 0; g < 2; ++g) {
        int k0 = g * 128;
        uint16_t* scRow = dstSc + g * 256;
        for (int n = 0; n < 256; ++n) {
            const float* src = w256 + static_cast<size_t>(n) * 256 + k0;
            float vmin = 0.0f, vmax = 0.0f;
            for (int i = 0; i < 128; ++i) {
                if (src[i] < vmin)
                    vmin = src[i];
                if (src[i] > vmax)
                    vmax = src[i];
            }
            float scRaw = std::max(vmax / 7.0f, -vmin / 8.0f);
            uint16_t shBits = F32ToF16Bits(scRaw * 512.0f);
            scRow[n] = shBits;
            float sc = F16BitsToF32(shBits) * (1.0f / 512.0f);
            float inv = (sc > 1e-8f) ? (1.0f / sc) : 0.0f;
            for (int kfLocal = 0; kfLocal < 2; ++kfLocal) {
                int kf = g * 2 + kfLocal;
                uint8_t* out = dstW + static_cast<size_t>(kf) * 8192 + static_cast<size_t>(n) * 32;
                const float* s64 = src + kfLocal * 64;
                for (int b = 0; b < 32; ++b) {
                    int8_t qe = SymW4Clamp87(s64[2 * b + 0] * inv);
                    int8_t qo = SymW4Clamp87(s64[2 * b + 1] * inv);
                    out[b] = static_cast<uint8_t>((qe & 0x0F) | ((qo & 0x0F) << 4));
                }
            }
        }
    }
}

static inline void ConvertQ4K148ToSymW4B128InPlace(uint8_t* base, size_t nChunks)
{
    constexpr size_t kSrcCh = 151552, kDstCh = 135168;
    std::vector<uint8_t> tmpSrc(kSrcCh);
    std::vector<float> w256(256 * 256);
    for (size_t ch = 0; ch < nChunks; ++ch) {
        std::memcpy(tmpSrc.data(), base + ch * kSrcCh, kSrcCh);
        uint8_t* dstCh = base + ch * kDstCh;
        for (int sInCh = 0; sInCh < 2; ++sInCh) {
            const uint8_t* meta = tmpSrc.data() + 131072 + static_cast<size_t>(sInCh) * 10240;
            const uint8_t *scBase = meta, *mnBase = meta + 4096;
            const uint16_t* ddBase = reinterpret_cast<const uint16_t*>(meta + 8192);
            uint16_t* dstSc = reinterpret_cast<uint16_t*>(dstCh + 131072 + static_cast<size_t>(sInCh) * 2048);
            for (int kb = 0; kb < 2; ++kb) {
                const uint8_t* wBurst = tmpSrc.data() + static_cast<size_t>(sInCh * 2 + kb) * 32768;
                for (int n = 0; n < 256; ++n) {
                    float d = F16BitsToF32(ddBase[kb * 256 + n]) * (1.0f / 512.0f);
                    float m = F16BitsToF32(ddBase[(2 + kb) * 256 + n]) * (1.0f / 512.0f);
                    float* outRow = w256.data() + static_cast<size_t>(n) * 256;
                    for (int kf = 0; kf < 4; ++kf) {
                        const uint8_t* r = wBurst + static_cast<size_t>(kf) * 8192 + static_cast<size_t>(n) * 32;
                        for (int h = 0; h < 2; ++h) {
                            int g = kb * 8 + kf * 2 + h;
                            float sc = d * static_cast<float>(scBase[g * 256 + n]);
                            float mn = m * static_cast<float>(mnBase[g * 256 + n]);
                            for (int b = 0; b < 16; ++b) {
                                uint8_t byte = r[h * 16 + b];
                                int qe = static_cast<int>(static_cast<int8_t>(byte << 4) >> 4) + 8;
                                int qo = static_cast<int>(static_cast<int8_t>(byte) >> 4) + 8;
                                outRow[kf * 64 + h * 32 + 2 * b + 0] = sc * static_cast<float>(qe) + mn;
                                outRow[kf * 64 + h * 32 + 2 * b + 1] = sc * static_cast<float>(qo) + mn;
                            }
                        }
                    }
                }
                PackBurst256ToSymW4B128(w256.data(), dstCh + static_cast<size_t>(sInCh * 2 + kb) * 32768,
                                        dstSc + kb * 512);
            }
        }
    }
}

static inline void ConvertQ4K148K256ToSymW4B128InPlace(uint8_t* base, size_t nChunks)
{
    constexpr size_t kSrcCh = 151552, kDstCh = 135168;
    std::vector<uint8_t> tmpSrc(kSrcCh);
    std::vector<float> w256(256 * 256);
    for (size_t ch = 0; ch < nChunks; ++ch) {
        std::memcpy(tmpSrc.data(), base + ch * kSrcCh, kSrcCh);
        uint8_t* dstCh = base + ch * kDstCh;
        for (int tInCh = 0; tInCh < 4; ++tInCh) {
            const uint8_t* wBurst = tmpSrc.data() + static_cast<size_t>(tInCh) * 32768;
            const uint8_t* meta = tmpSrc.data() + 131072 + static_cast<size_t>(tInCh) * 5120;
            const uint8_t *scBase = meta, *mnBase = meta + 2048;
            const uint16_t* dPtr = reinterpret_cast<const uint16_t*>(meta + 4096);
            const uint16_t* mPtr = reinterpret_cast<const uint16_t*>(meta + 4608);
            uint16_t* dstSc = reinterpret_cast<uint16_t*>(dstCh + 131072 + static_cast<size_t>(tInCh) * 1024);
            for (int n = 0; n < 256; ++n) {
                float d = F16BitsToF32(dPtr[n]) * (1.0f / 512.0f);
                float m = F16BitsToF32(mPtr[n]) * (1.0f / 512.0f);
                float* outRow = w256.data() + static_cast<size_t>(n) * 256;
                for (int kf = 0; kf < 4; ++kf) {
                    const uint8_t* r = wBurst + static_cast<size_t>(kf) * 8192 + static_cast<size_t>(n) * 32;
                    for (int h = 0; h < 2; ++h) {
                        int g = kf * 2 + h;
                        float sc = d * static_cast<float>(scBase[g * 256 + n]);
                        float mn = m * static_cast<float>(mnBase[g * 256 + n]);
                        for (int b = 0; b < 16; ++b) {
                            uint8_t byte = r[h * 16 + b];
                            int qe = static_cast<int>(static_cast<int8_t>(byte << 4) >> 4) + 8;
                            int qo = static_cast<int>(static_cast<int8_t>(byte) >> 4) + 8;
                            outRow[kf * 64 + h * 32 + 2 * b + 0] = sc * static_cast<float>(qe) + mn;
                            outRow[kf * 64 + h * 32 + 2 * b + 1] = sc * static_cast<float>(qo) + mn;
                        }
                    }
                }
            }
            PackBurst256ToSymW4B128(w256.data(), dstCh + static_cast<size_t>(tInCh) * 32768, dstSc);
        }
    }
}

static inline void ConvertQ6K210ToSymW4B128InPlace(uint8_t* base, size_t nChunks)
{
    constexpr size_t kSrcCh = 215040, kDstCh = 135168;
    std::vector<uint8_t> tmpSrc(kSrcCh);
    std::vector<float> w256(256 * 256);
    for (size_t ch = 0; ch < nChunks; ++ch) {
        std::memcpy(tmpSrc.data(), base + ch * kSrcCh, kSrcCh);
        uint8_t* dstCh = base + ch * kDstCh;
        for (int s4 = 0; s4 < 4; ++s4) {
            const uint8_t* bHiBase = tmpSrc.data() + static_cast<size_t>(s4) * 32768;
            const uint8_t* qLoBase = tmpSrc.data() + 131072 + static_cast<size_t>(s4) * 16384;
            const int8_t* scBase = reinterpret_cast<const int8_t*>(tmpSrc.data() + 196608 +
                                                                   static_cast<size_t>(s4) * 4096);
            const uint16_t* d1024 = reinterpret_cast<const uint16_t*>(tmpSrc.data() + 212992 +
                                                                      static_cast<size_t>(s4) * 512);
            for (int n = 0; n < 256; ++n) {
                float d = F16BitsToF32(d1024[n]) * (1.0f / 1024.0f);
                float* outRow = w256.data() + static_cast<size_t>(n) * 256;
                for (int kf = 0; kf < 4; ++kf) {
                    const uint8_t* rh = bHiBase + static_cast<size_t>(kf) * 8192 + static_cast<size_t>(n) * 32;
                    const uint8_t* rl = qLoBase + static_cast<size_t>(kf & 1) * 8192 + static_cast<size_t>(n) * 32;
                    int loShift = (kf >= 2) ? 2 : 0;
                    for (int q = 0; q < 4; ++q) {
                        int g = kf * 4 + q;
                        float sc = d * static_cast<float>(scBase[g * 256 + n]);
                        for (int b = 0; b < 8; ++b) {
                            uint8_t bh = rh[q * 8 + b];
                            uint8_t ql = static_cast<uint8_t>(rl[q * 8 + b] >> loShift);
                            int q6e = (static_cast<int>(static_cast<int8_t>(bh << 4) >> 4) << 2) +
                                      static_cast<int>(ql & 3u);
                            int q6o = (static_cast<int>(static_cast<int8_t>(bh) >> 4) << 2) +
                                      static_cast<int>((ql >> 4) & 3u);
                            outRow[kf * 64 + q * 16 + 2 * b + 0] = sc * static_cast<float>(q6e);
                            outRow[kf * 64 + q * 16 + 2 * b + 1] = sc * static_cast<float>(q6o);
                        }
                    }
                }
            }
            uint16_t* dstSc = reinterpret_cast<uint16_t*>(dstCh + 131072 + static_cast<size_t>(s4) * 1024);
            PackBurst256ToSymW4B128(w256.data(), dstCh + static_cast<size_t>(s4) * 32768, dstSc);
        }
    }
}

static inline void ConvertQ8_278KToSymW4B128InPlace(uint8_t* base, size_t nChunks)
{
    constexpr size_t kSrcCh = 278528, kDstCh = 135168;
    std::vector<uint8_t> tmpSrc(kSrcCh);
    std::vector<float> w256(256 * 256);
    for (size_t ch = 0; ch < nChunks; ++ch) {
        std::memcpy(tmpSrc.data(), base + ch * kSrcCh, kSrcCh);
        uint8_t* dstCh = base + ch * kDstCh;
        for (int sInCh = 0; sInCh < 2; ++sInCh) {
            const int8_t* wSpan = reinterpret_cast<const int8_t*>(tmpSrc.data() + static_cast<size_t>(sInCh) * 131072);
            const uint16_t* scSpan = reinterpret_cast<const uint16_t*>(tmpSrc.data() + 262144 +
                                                                       static_cast<size_t>(sInCh) * 8192);
            uint16_t* dstSc = reinterpret_cast<uint16_t*>(dstCh + 131072 + static_cast<size_t>(sInCh) * 2048);
            for (int kb = 0; kb < 2; ++kb) {
                for (int bL = 0; bL < 2; ++bL) {
                    int b = kb * 2 + bL;
                    const int8_t* bPtr = wSpan + static_cast<size_t>(b) * 32768;
                    for (int kf = 0; kf < 4; ++kf) {
                        int g = b * 4 + kf;
                        const int8_t* gPtr = bPtr + static_cast<size_t>(kf) * 8192;
                        const uint16_t* scRow = scSpan + static_cast<size_t>(g) * 256;
                        for (int nb = 0; nb < 16; ++nb) {
                            const int8_t* blk = gPtr + static_cast<size_t>(nb) * 512;
                            for (int r = 0; r < 16; ++r) {
                                int n = nb * 16 + r;
                                float sc = F16BitsToF32(scRow[n]);
                                const int8_t* rr = blk + r * 32;
                                float* outRow = w256.data() + static_cast<size_t>(n) * 256 + bL * 128 + kf * 32;
                                for (int j = 0; j < 32; ++j)
                                    outRow[j] = static_cast<float>(rr[j]) * sc;
                            }
                        }
                    }
                }
                PackBurst256ToSymW4B128(w256.data(), dstCh + static_cast<size_t>(sInCh * 2 + kb) * 32768,
                                        dstSc + kb * 512);
            }
        }
    }
}

// V46: Zero-CPU-idle parallel Pass-2 Hi4+Lo2 exact LM-Head Verifier!
// Sleeps on condition_variable (0% CPU during NPU!), wakes 8 big cores for ~0.18ms verify.
class SleepingHi4Verifier {
public:
    explicit SleepingHi4Verifier(int nt = 4) : nT(nt > 1 ? (nt > 16 ? 16 : nt) : 1)
    {
        int nW = nT - 1;
        workers.reserve(nW);
        for (int t = 1; t < nT; ++t) {
            workers.emplace_back([this, t]() {
                PinBigMidCores();
                int myEp = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cvWork.wait(lk, [&]() { return stop || epoch != myEp; });
                        if (stop)
                            return;
                        myEp = epoch;
                    }
                    int32_t bt = 0;
                    float bl = -1e30f;
                    while (true) {
                        int i = nextIdx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= curNSurv)
                            break;
                        int32_t tt = 0;
                        float tl = -1e30f;
                        CpuGemvQ6K210_SplitExactVerifyTile(curHi4, curLo2, curSurv[i], 8, curXEv, curXOd, curXSc, tt,
                                                           tl);
                        if (tl > bl) {
                            bl = tl;
                            bt = tt;
                        }
                    }
                    thTok[t] = bt;
                    thLog[t] = bl;
                    if (doneCnt.fetch_add(1, std::memory_order_acq_rel) + 1 == (nT - 1)) {
                        std::lock_guard<std::mutex> lk(mu);
                        cvDone.notify_one();
                    }
                }
            });
        }
    }
    ~SleepingHi4Verifier()
    {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cvWork.notify_all();
        for (auto& w : workers)
            if (w.joinable())
                w.join();
    }
    void verify(const float* x2048, const uint8_t* lmHi4, const uint8_t* lmLo2, const float* tileMax, int nTiles,
                float margin, int maxSurv, int32_t& outTok, float& outLogit, int& outNSurv, int inlineThresh = 6)
    {
        int nSurv = FastSelectSurvivors2Pass(tileMax, nTiles, margin, maxSurv, curSurv);
        outNSurv = nSurv;
        QuantizeX_Q4K_Q6K(x2048, 2048, curXEv, curXOd, nullptr, curXSc);
        if (nSurv <= inlineThresh || nT <= 1) {
            int32_t bt = 0;
            float bl = -1e30f;
            for (int i = 0; i < nSurv; ++i) {
                int32_t tt = 0;
                float tl = -1e30f;
                CpuGemvQ6K210_SplitExactVerifyTile(lmHi4, lmLo2, curSurv[i], 8, curXEv, curXOd, curXSc, tt, tl);
                if (tl > bl) {
                    bl = tl;
                    bt = tt;
                }
            }
            outTok = bt;
            outLogit = bl;
            return;
        }
        curHi4 = lmHi4;
        curLo2 = lmLo2;
        curNSurv = nSurv;
        nextIdx.store(0, std::memory_order_relaxed);
        doneCnt.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            ++epoch;
        }
        cvWork.notify_all();
        // Caller (tid=0) participates directly in dynamic work-stealing!
        int32_t bt0 = 0;
        float bl0 = -1e30f;
        while (true) {
            int i = nextIdx.fetch_add(1, std::memory_order_relaxed);
            if (i >= nSurv)
                break;
            int32_t tt = 0;
            float tl = -1e30f;
            CpuGemvQ6K210_SplitExactVerifyTile(lmHi4, lmLo2, curSurv[i], 8, curXEv, curXOd, curXSc, tt, tl);
            if (tl > bl0) {
                bl0 = tl;
                bt0 = tt;
            }
        }
        thTok[0] = bt0;
        thLog[0] = bl0;
        {
            std::unique_lock<std::mutex> lk(mu);
            cvDone.wait(lk, [&]() { return doneCnt.load(std::memory_order_acquire) == (nT - 1); });
        }
        outTok = thTok[0];
        outLogit = thLog[0];
        for (int t = 1; t < nT; ++t) {
            if (thLog[t] > outLogit) {
                outLogit = thLog[t];
                outTok = thTok[t];
            }
        }
    }

private:
    int nT;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cvWork, cvDone;
    int epoch{0};
    bool stop{false};
    std::atomic<int> nextIdx{0};
    std::atomic<int> doneCnt{0};
    int curSurv[64]{};
    int curNSurv{0};
    const uint8_t* curHi4{nullptr};
    const uint8_t* curLo2{nullptr};
    alignas(64) int8_t curXEv[1024]{};
    alignas(64) int8_t curXOd[1024]{};
    float curXSc{1.0f};
    int32_t thTok[16]{};
    float thLog[16]{};
};

// One sleeping worker. A generation identifies the specific dispatch: a rapid
// disarm/rearm must not let a stale deadline consume the next pulse.
class CStatePreWaker {
public:
    CStatePreWaker()
    {
        th = std::thread([this]() {
            PinBigMidCores();
            while (true) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return stop || armed; });
                if (stop)
                    return;
                const auto ticket = generation;
                const auto until = deadline;
                if (cv.wait_until(lk, until, [&]() { return stop || !armed || generation != ticket; }))
                    continue;
                armed = false;
                lk.unlock();
                // Do not start a late pulse if the scheduler missed the window.
                const auto end = until + std::chrono::microseconds(650);
                uint64_t acc = 1;
                while (armedAtomic.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < end) {
                    for (int i = 0; i < 128; ++i)
                        acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
                    sink = acc;
                }
            }
        });
    }
    ~CStatePreWaker()
    {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            armed = false;
        }
        cv.notify_all();
        if (th.joinable())
            th.join();
    }
    void arm(int sleepUs)
    {
        {
            std::lock_guard<std::mutex> lk(mu);
            deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(sleepUs);
            ++generation;
            armed = true;
            armedAtomic.store(true, std::memory_order_release);
        }
        cv.notify_one();
    }
    void disarm()
    {
        if (!armedAtomic.load(std::memory_order_acquire))
            return;
        armedAtomic.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            armed = false;
        }
        cv.notify_one();
    }

private:
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> armedAtomic{false};
    bool armed{false}, stop{false};
    uint64_t generation{0};
    std::chrono::steady_clock::time_point deadline{};
    volatile uint64_t sink{0};
};

} // namespace q4mip
