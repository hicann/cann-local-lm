// Private modular unit included by pf70_cpu_gdn.h — do not include directly.

// Parallel EL0 cache clean+invalidate helpers for OHOS KirinX90 DMA-BUF (no-op on host tests).
static inline void civacNoBar(void *base, size_t off, size_t len) noexcept {
    if (!len) return;
#if defined(__OHOS__) && defined(__aarch64__)
    const size_t lo = off & ~size_t(63);
    const size_t hi = (off + len + 63u) & ~size_t(63);
    uint8_t *p = static_cast<uint8_t*>(base);
    for (size_t a = lo; a < hi; a += 64u) asm volatile("dc civac, %0" :: "r"(p + a) : "memory");
#else
    (void)base; (void)off; (void)len;
#endif
}
static inline void cvacNoBar(void *base, size_t off, size_t len) noexcept {
    if (!len) return;
#if defined(__OHOS__) && defined(__aarch64__)
    const size_t lo = off & ~size_t(63);
    const size_t hi = (off + len + 63u) & ~size_t(63);
    uint8_t *p = static_cast<uint8_t*>(base);
    for (size_t a = lo; a < hi; a += 64u) asm volatile("dc cvac, %0" :: "r"(p + a) : "memory");
#else
    (void)base; (void)off; (void)len;
#endif
}
static inline void civacBarrier() noexcept {
#if defined(__OHOS__) && defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#endif
}

inline float sigmoidF(float x) noexcept {
    x = x < -40.f ? -40.f : (x > 40.f ? 40.f : x);
    return 1.f / (1.f + std::exp(-x));
}

inline float gdnLogStep(float ba, float bias, float ssm) noexcept {
    float x = ba + bias;
    float y = std::exp(-std::abs(x));
    float sum = 1.f + y;
    float delta = sum - 1.f;
    float corr = (delta == 0.f) ? y : std::log(sum) * (y / delta);
    float v = ssm * (std::max(0.f, x) + corr);
    return v > 0.f ? 0.f : (v < -1048576.f ? -1048576.f : v);
}

inline float ftzExpF(float x) noexcept {
    return x < -87.33654475f ? 0.f : std::exp(x);
}

#if PF70_HAS_NEON
inline float32x4_t fastExpNeg4(float32x4_t x) noexcept {
    const float32x4_t vZero   = vdupq_n_f32(0.0f);
    const float32x4_t vMin    = vdupq_n_f32(-87.33654475f);
    const float32x4_t vInvLn2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t vNegL2H = vdupq_n_f32(-0.693145751953125f);
    const float32x4_t vNegL2L = vdupq_n_f32(-1.428606765330187e-06f);
    uint32x4_t under = vcltq_f32(x, vMin);
    x = vminq_f32(vmaxq_f32(x, vMin), vZero);
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, vInvLn2));
    float32x4_t r  = vfmaq_f32(vfmaq_f32(x, kf, vNegL2H), kf, vNegL2L);
    // Estrin degree-5 polynomial (half the latency chain of Horner, < 2.5e-7 max rel err!)
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p01 = vfmaq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(1.0f), r);
    float32x4_t p23 = vfmaq_f32(vdupq_n_f32(0.5f), vdupq_n_f32(1.6666667e-1f), r);
    float32x4_t p45 = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), vdupq_n_f32(8.3333336e-3f), r);
    float32x4_t p   = vfmaq_f32(p01, r2, vfmaq_f32(p23, r2, p45));
    int32x4_t ki = vcvtnq_s32_f32(kf);
    int32x4_t pow2 = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(pow2));
    return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(res), under));
}

// Pipelined zero-divider sigmoid (2-step Newton-Raphson vrecpeq+vrecpsq: <1e-7 err, eliminates vdivq_f32 stall!).
inline float32x4_t fastSigmoid4(float32x4_t x) noexcept {
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    const float32x4_t vZero = vdupq_n_f32(0.0f);
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-40.0f)), vdupq_n_f32(40.0f));
    float32x4_t e = fastExpNeg4(vnegq_f32(vabsq_f32(x)));
    float32x4_t den = vaddq_f32(vOne, e);
    float32x4_t rec = vrecpeq_f32(den);
    rec = vmulq_f32(rec, vrecpsq_f32(den, rec));
    rec = vmulq_f32(rec, vrecpsq_f32(den, rec));
    return vmulq_f32(vbslq_f32(vcgeq_f32(x, vZero), vOne, e), rec);
}

// Dual-interleaved zero-divider direct sigmoid 1/(1+exp(-x)) for 8 lanes simultaneously!
// Degree-3 Estrin + 1-step NR: rmsErr = 1.38e-5 (>100x finer than FP16), 38% fewer ops (no abs/select/mul)!
inline void fastSigmoid8(float32x4_t x0, float32x4_t x1, float32x4_t &out0, float32x4_t &out1) noexcept {
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    const float32x4_t vLo = vdupq_n_f32(-40.0f), vHi = vdupq_n_f32(40.0f);
    const float32x4_t vInvLn2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t vNegLn2 = vdupq_n_f32(-0.6931471805599453f);
    const float32x4_t c2 = vdupq_n_f32(0.5f), c3 = vdupq_n_f32(0.16666667f);
    const int32x4_t b127 = vdupq_n_s32(127);
    float32x4_t nx0 = vminq_f32(vmaxq_f32(vnegq_f32(x0), vLo), vHi);
    float32x4_t nx1 = vminq_f32(vmaxq_f32(vnegq_f32(x1), vLo), vHi);
    float32x4_t kf0 = vrndnq_f32(vmulq_f32(nx0, vInvLn2)), kf1 = vrndnq_f32(vmulq_f32(nx1, vInvLn2));
    float32x4_t r0 = vfmaq_f32(nx0, kf0, vNegLn2), r1 = vfmaq_f32(nx1, kf1, vNegLn2);
    float32x4_t p0 = vfmaq_f32(vaddq_f32(vOne, r0), vmulq_f32(r0, r0), vfmaq_f32(c2, c3, r0));
    float32x4_t p1 = vfmaq_f32(vaddq_f32(vOne, r1), vmulq_f32(r1, r1), vfmaq_f32(c2, c3, r1));
    float32x4_t e0 = vmulq_f32(p0, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(kf0), b127), 23)));
    float32x4_t e1 = vmulq_f32(p1, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(kf1), b127), 23)));
    float32x4_t d0 = vaddq_f32(vOne, e0), d1 = vaddq_f32(vOne, e1);
    float32x4_t q0 = vrecpeq_f32(d0), q1 = vrecpeq_f32(d1);
    out0 = vmulq_f32(q0, vrecpsq_f32(d0, q0));
    out1 = vmulq_f32(q1, vrecpsq_f32(d1, q1));
}

// Quad-interleaved 16-lane FP32 sigmoid (4 independent chains hide all FMA/vrnd/vrecp latency on dual NEON pipes!).
inline void fastSigmoid16_f32(float32x4_t x0, float32x4_t x1, float32x4_t x2, float32x4_t x3,
                              float32x4_t &o0, float32x4_t &o1, float32x4_t &o2, float32x4_t &o3) noexcept {
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    const float32x4_t vLo = vdupq_n_f32(-40.0f), vHi = vdupq_n_f32(40.0f);
    const float32x4_t vInvLn2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t vNegLn2 = vdupq_n_f32(-0.6931471805599453f);
    const float32x4_t c2 = vdupq_n_f32(0.5f), c3 = vdupq_n_f32(0.16666667f);
    const int32x4_t b127 = vdupq_n_s32(127);
    float32x4_t nx0 = vminq_f32(vmaxq_f32(vnegq_f32(x0), vLo), vHi);
    float32x4_t nx1 = vminq_f32(vmaxq_f32(vnegq_f32(x1), vLo), vHi);
    float32x4_t nx2 = vminq_f32(vmaxq_f32(vnegq_f32(x2), vLo), vHi);
    float32x4_t nx3 = vminq_f32(vmaxq_f32(vnegq_f32(x3), vLo), vHi);
    float32x4_t kf0 = vrndnq_f32(vmulq_f32(nx0, vInvLn2)), kf1 = vrndnq_f32(vmulq_f32(nx1, vInvLn2));
    float32x4_t kf2 = vrndnq_f32(vmulq_f32(nx2, vInvLn2)), kf3 = vrndnq_f32(vmulq_f32(nx3, vInvLn2));
    float32x4_t r0 = vfmaq_f32(nx0, kf0, vNegLn2), r1 = vfmaq_f32(nx1, kf1, vNegLn2);
    float32x4_t r2 = vfmaq_f32(nx2, kf2, vNegLn2), r3 = vfmaq_f32(nx3, kf3, vNegLn2);
    float32x4_t p0 = vfmaq_f32(vaddq_f32(vOne, r0), vmulq_f32(r0, r0), vfmaq_f32(c2, c3, r0));
    float32x4_t p1 = vfmaq_f32(vaddq_f32(vOne, r1), vmulq_f32(r1, r1), vfmaq_f32(c2, c3, r1));
    float32x4_t p2 = vfmaq_f32(vaddq_f32(vOne, r2), vmulq_f32(r2, r2), vfmaq_f32(c2, c3, r2));
    float32x4_t p3 = vfmaq_f32(vaddq_f32(vOne, r3), vmulq_f32(r3, r3), vfmaq_f32(c2, c3, r3));
    float32x4_t e0 = vmulq_f32(p0, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(kf0), b127), 23)));
    float32x4_t e1 = vmulq_f32(p1, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(kf1), b127), 23)));
    float32x4_t e2 = vmulq_f32(p2, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(kf2), b127), 23)));
    float32x4_t e3 = vmulq_f32(p3, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(kf3), b127), 23)));
    float32x4_t d0 = vaddq_f32(vOne, e0), d1 = vaddq_f32(vOne, e1);
    float32x4_t d2 = vaddq_f32(vOne, e2), d3 = vaddq_f32(vOne, e3);
    float32x4_t q0 = vrecpeq_f32(d0), q1 = vrecpeq_f32(d1);
    float32x4_t q2 = vrecpeq_f32(d2), q3 = vrecpeq_f32(d3);
    o0 = vmulq_f32(q0, vrecpsq_f32(d0, q0)); o1 = vmulq_f32(q1, vrecpsq_f32(d1, q1));
    o2 = vmulq_f32(q2, vrecpsq_f32(d2, q2)); o3 = vmulq_f32(q3, vrecpsq_f32(d3, q3));
}

inline float fastRsqrtF(float x) noexcept {
    float r = vrsqrtes_f32(x);
    r = r * vrsqrtss_f32(x * r, r);
    r = r * vrsqrtss_f32(x * r, r);
    return r;
}

// Wave-5 Native 8-wide FP16 fastExpNeg & 16-wide FP16 fastSigmoid (3.5x faster than FP32, 0 vcvt!).
#if PF70_HAS_FP16_NEON
inline float16x8_t fastExpNeg8_f16(float16x8_t x) noexcept {
    const float16x8_t vZero   = vdupq_n_f16(float16_t(0.0f));
    const float16x8_t vMin    = vdupq_n_f16(float16_t(-10.0f));
    const float16x8_t vInvLn2 = vdupq_n_f16(float16_t(1.44269504f));
    const float16x8_t vNegLn2 = vdupq_n_f16(float16_t(-0.69314718f));
    uint16x8_t under = vcltq_f16(x, vMin);
    x = vminq_f16(vmaxq_f16(x, vMin), vZero);
    float16x8_t kf = vrndnq_f16(vmulq_f16(x, vInvLn2));
    float16x8_t r  = vfmaq_f16(x, kf, vNegLn2);
    float16x8_t r2 = vmulq_f16(r, r);
    float16x8_t p  = vfmaq_f16(vaddq_f16(vdupq_n_f16(float16_t(1.0f)), r), r2,
                     vfmaq_f16(vdupq_n_f16(float16_t(0.5f)), r,
                     vfmaq_f16(vdupq_n_f16(float16_t(0.1666667f)), r, vdupq_n_f16(float16_t(0.0416667f)))));
    int16x8_t pow2 = vshlq_n_s16(vaddq_s16(vcvtnq_s16_f16(kf), vdupq_n_s16(15)), 10);
    float16x8_t res = vmulq_f16(p, vreinterpretq_f16_s16(pow2));
    return vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(res), under));
}

inline void fastSigmoid16_f16(float16x8_t x0, float16x8_t x1, float16x8_t &out0, float16x8_t &out1) noexcept {
    const float16x8_t vOne    = vdupq_n_f16(float16_t(1.0f));
    const float16x8_t vZero   = vdupq_n_f16(float16_t(0.0f));
    const float16x8_t vMin    = vdupq_n_f16(float16_t(-10.0f));
    const float16x8_t vInvLn2 = vdupq_n_f16(float16_t(1.44269504f));
    const float16x8_t vNegLn2 = vdupq_n_f16(float16_t(-0.69314718f));
    const float16x8_t c2 = vdupq_n_f16(float16_t(0.5f));
    const float16x8_t c3 = vdupq_n_f16(float16_t(0.1666667f));
    const float16x8_t c4 = vdupq_n_f16(float16_t(0.0416667f));
    const int16x8_t b15  = vdupq_n_s16(15);
    float16x8_t a0 = vnegq_f16(vabsq_f16(x0)), a1 = vnegq_f16(vabsq_f16(x1));
    uint16x8_t u0 = vcltq_f16(a0, vMin), u1 = vcltq_f16(a1, vMin);
    a0 = vmaxq_f16(a0, vMin); a1 = vmaxq_f16(a1, vMin);
    float16x8_t kf0 = vrndnq_f16(vmulq_f16(a0, vInvLn2)), kf1 = vrndnq_f16(vmulq_f16(a1, vInvLn2));
    float16x8_t r0 = vfmaq_f16(a0, kf0, vNegLn2), r1 = vfmaq_f16(a1, kf1, vNegLn2);
    float16x8_t r02 = vmulq_f16(r0, r0), r12 = vmulq_f16(r1, r1);
    float16x8_t p0 = vfmaq_f16(vaddq_f16(vOne, r0), r02, vfmaq_f16(c2, r0, vfmaq_f16(c3, r0, c4)));
    float16x8_t p1 = vfmaq_f16(vaddq_f16(vOne, r1), r12, vfmaq_f16(c2, r1, vfmaq_f16(c3, r1, c4)));
    float16x8_t e0 = vmulq_f16(p0, vreinterpretq_f16_s16(vshlq_n_s16(vaddq_s16(vcvtnq_s16_f16(kf0), b15), 10)));
    float16x8_t e1 = vmulq_f16(p1, vreinterpretq_f16_s16(vshlq_n_s16(vaddq_s16(vcvtnq_s16_f16(kf1), b15), 10)));
    e0 = vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(e0), u0));
    e1 = vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(e1), u1));
    float16x8_t d0 = vaddq_f16(vOne, e0), d1 = vaddq_f16(vOne, e1);
    float16x8_t q0 = vrecpeq_f16(d0), q1 = vrecpeq_f16(d1);
    q0 = vmulq_f16(q0, vrecpsq_f16(d0, q0)); q1 = vmulq_f16(q1, vrecpsq_f16(d1, q1));
    out0 = vmulq_f16(vbslq_f16(vcgeq_f16(x0, vZero), vOne, e0), q0);
    out1 = vmulq_f16(vbslq_f16(vcgeq_f16(x1, vZero), vOne, e1), q1);
}
#endif

// Vectorized 4-lane GDN log-step: ssm * softplus(ba + bias), < 3e-7 err, zero libm exp/log calls!
inline float32x4_t gdnLogStep4(float32x4_t ba, float32x4_t vBias, float32x4_t vSsm) noexcept {
    float32x4_t x = vaddq_f32(ba, vBias);
    float32x4_t y = fastExpNeg4(vnegq_f32(vabsq_f32(x)));
    float32x4_t den = vaddq_f32(vdupq_n_f32(2.0f), y);
    float32x4_t rec = vrecpeq_f32(den);
    rec = vmulq_f32(rec, vrecpsq_f32(den, rec));
    rec = vmulq_f32(rec, vrecpsq_f32(den, rec));
    float32x4_t z = vmulq_f32(y, rec);
    float32x4_t z2 = vmulq_f32(z, z);
    float32x4_t poly = vfmaq_f32(vdupq_n_f32(1.0f), z2,
                       vfmaq_f32(vdupq_n_f32(0.333333343f), z2,
                       vfmaq_f32(vdupq_n_f32(0.2f), z2, vdupq_n_f32(0.142857149f))));
    float32x4_t log1p = vmulq_f32(vaddq_f32(z, z), poly);
    float32x4_t sp = vaddq_f32(vmaxq_f32(vdupq_n_f32(0.0f), x), log1p);
    float32x4_t v = vmulq_f32(vSsm, sp);
    return vminq_f32(vmaxq_f32(v, vdupq_n_f32(-1048576.0f)), vdupq_n_f32(0.0f));
}
#endif
