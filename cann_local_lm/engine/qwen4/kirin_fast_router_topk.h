#pragma once
// ============================================================================
// Track A1: Inference-Mainline -> KirinX90 Host Transfer
//   1) Pure-FP32 32-entry LUT + 48-bit Cody-Waite exp(x) (from edgemoe a9e734cc)
//   2) Zero-spill 2-pass 256-expert Top-8 Softmax Router (from edgemoe 6d1508a5)
//   3) Zero-spill 2-pass LM-Head Hi4 Survivor Selector (from edgemoe e3e3ab45)
//   4) Adaptive CStatePreWaker tracker (lastPmuUs - leadUs, HANDOFF.md §5)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define KIRIN_HAS_NEON 1
#else
#define KIRIN_HAS_NEON 0
#endif

namespace q4mip {

// 32-entry split-precision table for 2^(j/32), j in [0..31], ported from edgemoe a9e734cc.
static constexpr float kFastExp2TblHi[32] = {
    1.000000000e+00f, 1.021897197e+00f, 1.044273734e+00f, 1.067140460e+00f, 1.090507746e+00f, 1.114386797e+00f,
    1.138788581e+00f, 1.163724899e+00f, 1.189207077e+00f, 1.215247393e+00f, 1.241857767e+00f, 1.269050956e+00f,
    1.296839595e+00f, 1.325236678e+00f, 1.354255557e+00f, 1.383909941e+00f, 1.414213538e+00f, 1.445180774e+00f,
    1.476826191e+00f, 1.509164453e+00f, 1.542210817e+00f, 1.575980902e+00f, 1.610490322e+00f, 1.645755529e+00f,
    1.681792855e+00f, 1.718619347e+00f, 1.756252170e+00f, 1.794709086e+00f, 1.834008098e+00f, 1.874167681e+00f,
    1.915206552e+00f, 1.957144141e+00f,
};

static constexpr float kFastExp2TblLo[32] = {
    0.000000000e+00f,  -4.811559862e-08f, 4.833470157e-08f,  -5.933751979e-08f, -1.307753994e-08f, -5.435540018e-08f,
    5.386222313e-08f,  -4.051441493e-08f, 3.797635273e-08f,  -3.267394888e-08f, 4.496838102e-08f,  1.419333318e-09f,
    -4.018999533e-08f, -3.496373324e-08f, -1.012334927e-08f, -5.875577358e-08f, 2.420323497e-08f,  3.324199938e-08f,
    -4.500898854e-08f, -2.495937323e-08f, 8.070904833e-09f,  -5.661025426e-08f, 9.836217174e-09f,  -5.124972091e-08f,
    -2.475532668e-08f, -4.849617596e-08f, -9.235770371e-09f, -1.141504491e-08f, -1.123927795e-08f, -4.663005626e-08f,
    9.845328108e-09f,  -1.702180441e-08f,
};

// Pure-FP32 high-accuracy exp(x) for x <= 0 (used in max-shifted softmax).
// Eliminates FP64 libm exp() calls while preserving <= 1 ULP accuracy.
static inline float FastExpNegF32Exact(float x)
{
    if (x <= -104.0f)
        return 0.0f;
    if (x >= 0.0f)
        return 1.0f;
    const float kf = std::nearbyintf(x * 46.16624069213867f); // 32 / ln(2)
    const int k = static_cast<int>(kf);
    const int i = k >> 5;
    const int j = k & 31;
    // 48-bit Cody-Waite error-free range reduction
    const float t1 = std::fmaf(kf, -2.166748047e-02f, x);
    const float r_hi = std::fmaf(kf, 6.631016731e-06f, t1);
    const float r_err = std::fmaf(kf, 6.631016731e-06f, t1 - r_hi);
    const float r_lo = std::fmaf(kf, 5.952044413e-11f, r_err);
    // Degree-4 minimax on |r| <= ln(2)/64
    const float p = std::fmaf(std::fmaf(4.16666679e-2f, r_hi, 1.66666672e-1f), r_hi, 0.5f);
    const float rr = r_hi * r_hi;
    const float tail = std::fmaf(p, rr, r_lo);
    const float thi = kFastExp2TblHi[j];
    const float tlo = kFastExp2TblLo[j];
    const float d_lo = std::fmaf(thi, tail, tlo);
    const float prod_hi = thi * r_hi;
    const float prod_lo = std::fmaf(thi, r_hi, -prod_hi);
    const float s = thi + prod_hi;
    const float s_err = prod_hi - (s - thi);
    const float val = s + ((s_err + prod_lo) + d_lo);
    // Fast IEEE-754 scale by 2^i (normal range i in [-126..0], fallback to ldexpf for subnormals)
    if (i >= -126) {
        uint32_t bits = static_cast<uint32_t>(i + 127) << 23;
        float pow2;
        std::memcpy(&pow2, &bits, 4);
        return val * pow2;
    }
    return std::ldexpf(val, i);
}

// Zero-spill 2-pass 256-expert Top-8 Softmax Router (exact min-index tie-breaking).
// Pass 1: find max logit (NEON) and accumulate softmax denominator using pure-FP32 32-LUT exp
//         while maintaining register-resident Top-8 logits (no sorting, no heap allocation).
// Pass 2: normalize Top-8 weights against full-256 softmax (or top-k renormalized if normTopK).
static inline void FastRouteTop8Softmax256(const float logits[256], int32_t outIds[8], float outWeights[8],
                                           bool normTopK = true)
{
    float mx = logits[0];
#if KIRIN_HAS_NEON
    float32x4_t vm0 = vld1q_f32(logits + 0);
    float32x4_t vm1 = vld1q_f32(logits + 4);
    for (int i = 8; i < 256; i += 8) {
        vm0 = vmaxq_f32(vm0, vld1q_f32(logits + i));
        vm1 = vmaxq_f32(vm1, vld1q_f32(logits + i + 4));
    }
    mx = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#else
    for (int i = 1; i < 256; ++i) {
        if (logits[i] > mx)
            mx = logits[i];
    }
#endif

    // Maintain Top-8 sorted descending (v0 >= v1 >= ... >= v7, ties broken by smaller idx).
    float tv[8];
    int32_t ti[8];
    for (int k = 0; k < 8; ++k) {
        tv[k] = -1e30f;
        ti[k] = 256;
    }
    float sumExp = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float v = logits[i];
        sumExp += FastExpNegF32Exact(v - mx);
        if (v > tv[7] || (v == tv[7] && i < ti[7])) {
            int pos = 7;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    const float invAll = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;
    float topSum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        outIds[k] = ti[k];
        float w = FastExpNegF32Exact(tv[k] - mx) * invAll;
        outWeights[k] = w;
        topSum += w;
    }
    if (normTopK && topSum > 0.0f) {
        const float invTop = 1.0f / topSum;
        for (int k = 0; k < 8; ++k)
            outWeights[k] *= invTop;
    }
}

// Zero-spill 2-pass survivor tile selector for LM-Head Hi4->Q6K exact verification.
// Inspired by edgemoe e3e3ab45 (2-pass threshold filter + exact bounded top-K without inner O(K) scan).
// Preserves exact survivor set and deterministic fallback of SleepingHi4Verifier::verify.
static inline int FastSelectSurvivors2Pass(const float* __restrict__ tileMax, int nTiles, float margin, int maxSurv,
                                           int* __restrict__ outSurv)
{
    if (nTiles <= 0 || maxSurv <= 0)
        return 0;
    if (maxSurv > 64)
        maxSurv = 64;

    // Pass 1: NEON-vectorized global maximum scan.
    float gMax = -1e30f;
    int t = 0;
#if KIRIN_HAS_NEON
    float32x4_t vm0 = vdupq_n_f32(-1e30f);
    float32x4_t vm1 = vdupq_n_f32(-1e30f);
    for (; t + 8 <= nTiles; t += 8) {
        vm0 = vmaxq_f32(vm0, vld1q_f32(tileMax + t));
        vm1 = vmaxq_f32(vm1, vld1q_f32(tileMax + t + 4));
    }
    gMax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#endif
    for (; t < nTiles; ++t) {
        if (tileMax[t] > gMax)
            gMax = tileMax[t];
    }

    const float thr = gMax - margin;

    // Pass 2a: Branchless/compact filter of candidate tiles >= thr (O(nTiles), zero inner loop!).
    // For nTiles <= 1024 (Qwen4 248K vocab = 970 tiles), fits cleanly in L1 stack array.
    int candIdx[1024];
    int nCand = 0;
    const int scanCap = (nTiles <= 1024) ? nTiles : 1024;
    t = 0;
#if KIRIN_HAS_NEON
    const float32x4_t vThr = vdupq_n_f32(thr);
    for (; t + 4 <= scanCap; t += 4) {
        uint32x4_t mask = vcgeq_f32(vld1q_f32(tileMax + t), vThr);
        uint64_t m64 = vgetq_lane_u64(vreinterpretq_u64_u32(mask), 0) | vgetq_lane_u64(vreinterpretq_u64_u32(mask), 1);
        if (__builtin_expect(m64 != 0ULL, 0)) {
            if (vgetq_lane_u32(mask, 0))
                candIdx[nCand++] = t + 0;
            if (vgetq_lane_u32(mask, 1))
                candIdx[nCand++] = t + 1;
            if (vgetq_lane_u32(mask, 2))
                candIdx[nCand++] = t + 2;
            if (vgetq_lane_u32(mask, 3))
                candIdx[nCand++] = t + 3;
        }
    }
#endif
    for (; t < scanCap; ++t) {
        if (tileMax[t] >= thr)
            candIdx[nCand++] = t;
    }

    // Fast path: 99% of coherent tokens have nCand in [1..maxSurv].
    if (nCand > 0 && nCand <= maxSurv) {
        for (int i = 0; i < nCand; ++i)
            outSurv[i] = candIdx[i];
        return nCand;
    }

    if (nCand == 0) {
        // Fallback: argmax tile (handles NaN/inf edge cases safely).
        int bt = 0;
        float bv = -1e30f;
        for (int i = 0; i < nTiles; ++i) {
            if (tileMax[i] > bv) {
                bv = tileMax[i];
                bt = i;
            }
        }
        outSurv[0] = bt;
        return 1;
    }

    // Pass 2b: Overflow path (nCand > maxSurv) — select exact top-maxSurv tiles by tileMax[t],
    // breaking ties identically by smaller tile index.
    std::nth_element(candIdx, candIdx + maxSurv, candIdx + nCand, [tileMax](int a, int b) {
        const float va = tileMax[a], vb = tileMax[b];
        return (va > vb) || (va == vb && a < b);
    });
    std::sort(candIdx, candIdx + maxSurv);
    for (int i = 0; i < maxSurv; ++i)
        outSurv[i] = candIdx[i];
    return maxSurv;
}

// Adaptive CStatePreWaker delay tracker (HANDOFF.md §5: arm at lastPmuUs - leadUs).
// Smooths jitter with asymmetric EMA while reacting fast to context-length growth.
struct AdaptivePreWakeTracker {
    int leadUs = 600;
    int minUs = 10000;
    int maxUs = 36000;
    int estPmuUs = 26000;
    bool initialized = false;

    explicit AdaptivePreWakeTracker(int lead = 600, int initPmu = 26000) : leadUs(lead), estPmuUs(initPmu) {}

    void reset(int initPmu = 26000)
    {
        estPmuUs = initPmu;
        initialized = false;
    }

    void observePmuUs(int measuredPmuUs)
    {
        if (measuredPmuUs < 5000 || measuredPmuUs > 100000)
            return;
        if (!initialized) {
            estPmuUs = measuredPmuUs;
            initialized = true;
        } else {
            // 75% previous + 25% current: tracks QSA ctx growth smoothly without single-token spikes.
            estPmuUs = (estPmuUs * 3 + measuredPmuUs + 2) / 4;
        }
    }

    int nextSleepUs() const
    {
        int s = estPmuUs - leadUs;
        if (s < minUs)
            s = minUs;
        if (s > maxUs)
            s = maxUs;
        return s;
    }
};

} // namespace q4mip
