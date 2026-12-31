// Private modular unit included by pf70_cpu_moe.h — do not include directly.

// ============================================================================
// 3. SymW4_B128 & W3_G128_MTAIL Routed Tail Microkernels (ZERO Padding to 16!)
//    - Pre-deinterleaves activation rows ONCE into even/odd int8 halves so
//      every W4/W3 column unpacks nibbles directly into vdotq_s32 with ZERO vzip!
// ============================================================================
inline void deinterleaveRowS8(const int8_t *__restrict__ src, u32 K,
                              int8_t *__restrict__ dstEven, int8_t *__restrict__ dstOdd) noexcept {
    u32 k = 0;
#if PF70_HAS_NEON
    for (; k + 32u <= K; k += 32u) {
        int8x16_t a0 = vld1q_s8(src + k);
        int8x16_t a1 = vld1q_s8(src + k + 16u);
        vst1q_s8(dstEven + (k >> 1), vuzp1q_s8(a0, a1));
        vst1q_s8(dstOdd  + (k >> 1), vuzp2q_s8(a0, a1));
    }
#endif
    for (; k < K; k += 2u) {
        dstEven[k >> 1] = src[k];
        dstOdd[k >> 1]  = src[k + 1u];
    }
}

// Unpack ONE 32-column W3_G128 slice (768 B -> 1,024 B L1D-hot [32 cols x 32 B])
inline void unpackW3Slice768To1024(const uint8_t *__restrict__ s0, uint8_t *__restrict__ d0) noexcept {
    const uint8_t *s1 = s0 + 256u;
    const uint8_t *s2 = s0 + 512u;
    uint8_t *d1 = d0 + 256u;
    uint8_t *d2 = d0 + 512u;
    uint8_t *d3 = d0 + 768u;
#if PF70_HAS_NEON
    const uint8x16_t m77 = vdupq_n_u8(0x77u);
    const uint8x16_t m44 = vdupq_n_u8(0x44u);
    const uint8x16_t m22 = vdupq_n_u8(0x22u);
    const uint8x16_t m11 = vdupq_n_u8(0x11u);
    for (u32 i = 0; i < 256u; i += 16u) {
        uint8x16_t a0 = vld1q_u8(s0 + i);
        uint8x16_t a1 = vld1q_u8(s1 + i);
        uint8x16_t a2 = vld1q_u8(s2 + i);
        vst1q_u8(d0 + i, vandq_u8(a0, m77));
        vst1q_u8(d1 + i, vandq_u8(a1, m77));
        vst1q_u8(d2 + i, vandq_u8(a2, m77));
        uint8x16_t t0 = vandq_u8(vshrq_n_u8(a0, 1), m44);
        uint8x16_t t1 = vandq_u8(vshrq_n_u8(a1, 2), m22);
        uint8x16_t t2 = vandq_u8(vshrq_n_u8(a2, 3), m11);
        vst1q_u8(d3 + i, vorrq_u8(vorrq_u8(t0, t1), t2));
    }
#else
    for (u32 i = 0; i < 256u; ++i) {
        uint8_t a0 = s0[i], a1 = s1[i], a2 = s2[i];
        d0[i] = a0 & 0x77u;
        d1[i] = a1 & 0x77u;
        d2[i] = a2 & 0x77u;
        d3[i] = uint8_t(((a0 >> 1) & 0x44u) | ((a1 >> 2) & 0x22u) | ((a2 >> 3) & 0x11u));
    }
#endif
}

inline void unpackW3Group12KTo16K(const uint8_t *__restrict__ src12K, uint8_t *__restrict__ dst16K) noexcept {
    for (u32 p = 0; p < 16u; ++p) unpackW3Slice768To1024(src12K + p * 768u, dst16K + p * 1024u);
}

#if PF70_HAS_NEON
// Compile-time specialized R-row (R in 1..4) x 4-col zero-branch sdot microkernel over 32-col L1D-hot slice.
// Unpacks every weight byte EXACTLY ONCE and emits 4-wide vector stores!
template<bool Signed4, u32 R>
inline void w4Slice32Fixed(const int8_t *__restrict__ aEven, const int8_t *__restrict__ aOdd,
                           u32 aHalfStride,
                           const uint8_t *__restrict__ wKf0, const uint8_t *__restrict__ wKf1,
                           const float *__restrict__ sc32,
                           float *__restrict__ yBase, u32 yRowStride, bool init) noexcept {
    static_assert(R >= 1u && R <= 4u);
    const uint8x16_t m07 = vdupq_n_u8(0x07u);
    auto unpack16 = [&](const uint8_t *p, int8x16_t &e, int8x16_t &o) {
        uint8x16_t b = vld1q_u8(p);
        if constexpr (Signed4) {
            e = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(b, 4)), 4);
            o = vshrq_n_s8(vreinterpretq_s8_u8(b), 4);
        } else {
            e = vreinterpretq_s8_u8(vandq_u8(b, m07));
            o = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b, 4), m07));
        }
    };
    auto hsum4 = [](int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) -> float32x4_t {
        return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d)));
    };
    const int8_t *ae0 = aEven, *ao0 = aOdd;
    const int8_t *ae1 = aEven + aHalfStride, *ao1 = aOdd + aHalfStride;
    const int8_t *ae2 = aEven + 2u * aHalfStride, *ao2 = aOdd + 2u * aHalfStride;
    const int8_t *ae3 = aEven + 3u * aHalfStride, *ao3 = aOdd + 3u * aHalfStride;
    float *y0 = yBase, *y1 = yBase + yRowStride, *y2 = yBase + 2u * yRowStride, *y3 = yBase + 3u * yRowStride;
    (void)ae1; (void)ao1; (void)ae2; (void)ao2; (void)ae3; (void)ao3;
    (void)y1; (void)y2; (void)y3;

    for (u32 n = 0; n < 32u; n += 4u) {
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
        const uint8_t *pKf[2] = {wKf0 + n * 32u, wKf1 + n * 32u};
        for (u32 kf = 0; kf < 2u; ++kf) {
            for (u32 h = 0; h < 2u; ++h) {
                const u32 aOff = kf * 32u + h * 16u, wOff = h * 16u;
                int8x16_t x0e = vld1q_s8(ae0 + aOff), x0o = vld1q_s8(ao0 + aOff);
                int8x16_t x1e, x1o, x2e, x2o, x3e, x3o;
                if constexpr (R >= 2u) { x1e = vld1q_s8(ae1 + aOff); x1o = vld1q_s8(ao1 + aOff); }
                if constexpr (R >= 3u) { x2e = vld1q_s8(ae2 + aOff); x2o = vld1q_s8(ao2 + aOff); }
                if constexpr (R >= 4u) { x3e = vld1q_s8(ae3 + aOff); x3o = vld1q_s8(ao3 + aOff); }
                int8x16_t we, wo;
                unpack16(pKf[kf] + 0u * 32u + wOff, we, wo);
                c00 = dotS8x16(dotS8x16(c00, x0e, we), x0o, wo);
                if constexpr (R >= 2u) c10 = dotS8x16(dotS8x16(c10, x1e, we), x1o, wo);
                if constexpr (R >= 3u) c20 = dotS8x16(dotS8x16(c20, x2e, we), x2o, wo);
                if constexpr (R >= 4u) c30 = dotS8x16(dotS8x16(c30, x3e, we), x3o, wo);
                unpack16(pKf[kf] + 1u * 32u + wOff, we, wo);
                c01 = dotS8x16(dotS8x16(c01, x0e, we), x0o, wo);
                if constexpr (R >= 2u) c11 = dotS8x16(dotS8x16(c11, x1e, we), x1o, wo);
                if constexpr (R >= 3u) c21 = dotS8x16(dotS8x16(c21, x2e, we), x2o, wo);
                if constexpr (R >= 4u) c31 = dotS8x16(dotS8x16(c31, x3e, we), x3o, wo);
                unpack16(pKf[kf] + 2u * 32u + wOff, we, wo);
                c02 = dotS8x16(dotS8x16(c02, x0e, we), x0o, wo);
                if constexpr (R >= 2u) c12 = dotS8x16(dotS8x16(c12, x1e, we), x1o, wo);
                if constexpr (R >= 3u) c22 = dotS8x16(dotS8x16(c22, x2e, we), x2o, wo);
                if constexpr (R >= 4u) c32 = dotS8x16(dotS8x16(c32, x3e, we), x3o, wo);
                unpack16(pKf[kf] + 3u * 32u + wOff, we, wo);
                c03 = dotS8x16(dotS8x16(c03, x0e, we), x0o, wo);
                if constexpr (R >= 2u) c13 = dotS8x16(dotS8x16(c13, x1e, we), x1o, wo);
                if constexpr (R >= 3u) c23 = dotS8x16(dotS8x16(c23, x2e, we), x2o, wo);
                if constexpr (R >= 4u) c33 = dotS8x16(dotS8x16(c33, x3e, we), x3o, wo);
            }
        }
        const float32x4_t vs = vld1q_f32(sc32 + n);
        float32x4_t f0 = vmulq_f32(hsum4(c00, c01, c02, c03), vs);
        if (!init) f0 = vaddq_f32(vld1q_f32(y0 + n), f0);
        vst1q_f32(y0 + n, f0);
        if constexpr (R >= 2u) {
            float32x4_t f1 = vmulq_f32(hsum4(c10, c11, c12, c13), vs);
            if (!init) f1 = vaddq_f32(vld1q_f32(y1 + n), f1);
            vst1q_f32(y1 + n, f1);
        }
        if constexpr (R >= 3u) {
            float32x4_t f2 = vmulq_f32(hsum4(c20, c21, c22, c23), vs);
            if (!init) f2 = vaddq_f32(vld1q_f32(y2 + n), f2);
            vst1q_f32(y2 + n, f2);
        }
        if constexpr (R >= 4u) {
            float32x4_t f3 = vmulq_f32(hsum4(c30, c31, c32, c33), vs);
            if (!init) f3 = vaddq_f32(vld1q_f32(y3 + n), f3);
            vst1q_f32(y3 + n, f3);
        }
    }
}
#endif

// 32-col L1D-hot sdot microkernel:
// - nRows in 1..4: zero-branch w4Slice32Fixed<R> (unpacks ONCE, 4-col vector stores)
// - nRows > 4: column-outer (n += 2) x row-inner (r += 4) so weights unpack ONLY ONCE across ALL nRows!
template<bool Signed4>
inline void w4Slice32AccumDeint(const int8_t *__restrict__ aEven, const int8_t *__restrict__ aOdd,
                                u32 nRows, u32 aHalfStride,
                                const uint8_t *__restrict__ wKf0, const uint8_t *__restrict__ wKf1,
                                const float *__restrict__ sc32,
                                float *__restrict__ yBase, u32 yRowStride, bool init) noexcept {
#if PF70_HAS_NEON
    if (nRows == 1u) { w4Slice32Fixed<Signed4, 1u>(aEven, aOdd, aHalfStride, wKf0, wKf1, sc32, yBase, yRowStride, init); return; }
    if (nRows == 2u) { w4Slice32Fixed<Signed4, 2u>(aEven, aOdd, aHalfStride, wKf0, wKf1, sc32, yBase, yRowStride, init); return; }
    if (nRows == 3u) { w4Slice32Fixed<Signed4, 3u>(aEven, aOdd, aHalfStride, wKf0, wKf1, sc32, yBase, yRowStride, init); return; }
    if (nRows == 4u) { w4Slice32Fixed<Signed4, 4u>(aEven, aOdd, aHalfStride, wKf0, wKf1, sc32, yBase, yRowStride, init); return; }

    // nRows > 4: unpack 2 columns ONCE into 16 NEON regs, then stream ALL nRows (zero weight re-unpack!)
    const uint8x16_t m07 = vdupq_n_u8(0x07u);
    auto unpackPair = [&](const uint8_t *p, int8x16_t &e0, int8x16_t &o0, int8x16_t &e1, int8x16_t &o1) {
        uint8x16_t b0 = vld1q_u8(p), b1 = vld1q_u8(p + 16u);
        if constexpr (Signed4) {
            e0 = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(b0, 4)), 4);
            o0 = vshrq_n_s8(vreinterpretq_s8_u8(b0), 4);
            e1 = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(b1, 4)), 4);
            o1 = vshrq_n_s8(vreinterpretq_s8_u8(b1), 4);
        } else {
            e0 = vreinterpretq_s8_u8(vandq_u8(b0, m07));
            o0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b0, 4), m07));
            e1 = vreinterpretq_s8_u8(vandq_u8(b1, m07));
            o1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b1, 4), m07));
        }
    };
    const u32 nRows2 = nRows & ~1u;
    for (u32 n = 0; n < 32u; n += 2u) {
        int8x16_t w0e0, w0o0, w0e1, w0o1, w0e2, w0o2, w0e3, w0o3;
        int8x16_t w1e0, w1o0, w1e1, w1o1, w1e2, w1o2, w1e3, w1o3;
        unpackPair(wKf0 + (n + 0u) * 32u, w0e0, w0o0, w0e1, w0o1);
        unpackPair(wKf1 + (n + 0u) * 32u, w0e2, w0o2, w0e3, w0o3);
        unpackPair(wKf0 + (n + 1u) * 32u, w1e0, w1o0, w1e1, w1o1);
        unpackPair(wKf1 + (n + 1u) * 32u, w1e2, w1o2, w1e3, w1o3);
        const float32x4_t vs = {sc32[n], sc32[n + 1u], sc32[n], sc32[n + 1u]};
        for (u32 r = 0; r < nRows2; r += 2u) {
            const int8_t *ae0 = aEven + size_t(r) * aHalfStride, *ao0 = aOdd + size_t(r) * aHalfStride;
            const int8_t *ae1 = ae0 + aHalfStride, *ao1 = ao0 + aHalfStride;
            int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
            int8x16_t x0e, x0o, x1e, x1o;
            x0e = vld1q_s8(ae0 + 0u);  x0o = vld1q_s8(ao0 + 0u);  x1e = vld1q_s8(ae1 + 0u);  x1o = vld1q_s8(ao1 + 0u);
            c00 = dotS8x16(dotS8x16(c00, x0e, w0e0), x0o, w0o0); c01 = dotS8x16(dotS8x16(c01, x0e, w1e0), x0o, w1o0);
            c10 = dotS8x16(dotS8x16(c10, x1e, w0e0), x1o, w0o0); c11 = dotS8x16(dotS8x16(c11, x1e, w1e0), x1o, w1o0);
            x0e = vld1q_s8(ae0 + 16u); x0o = vld1q_s8(ao0 + 16u); x1e = vld1q_s8(ae1 + 16u); x1o = vld1q_s8(ao1 + 16u);
            c00 = dotS8x16(dotS8x16(c00, x0e, w0e1), x0o, w0o1); c01 = dotS8x16(dotS8x16(c01, x0e, w1e1), x0o, w1o1);
            c10 = dotS8x16(dotS8x16(c10, x1e, w0e1), x1o, w0o1); c11 = dotS8x16(dotS8x16(c11, x1e, w1e1), x1o, w1o1);
            x0e = vld1q_s8(ae0 + 32u); x0o = vld1q_s8(ao0 + 32u); x1e = vld1q_s8(ae1 + 32u); x1o = vld1q_s8(ao1 + 32u);
            c00 = dotS8x16(dotS8x16(c00, x0e, w0e2), x0o, w0o2); c01 = dotS8x16(dotS8x16(c01, x0e, w1e2), x0o, w1o2);
            c10 = dotS8x16(dotS8x16(c10, x1e, w0e2), x1o, w0o2); c11 = dotS8x16(dotS8x16(c11, x1e, w1e2), x1o, w1o2);
            x0e = vld1q_s8(ae0 + 48u); x0o = vld1q_s8(ao0 + 48u); x1e = vld1q_s8(ae1 + 48u); x1o = vld1q_s8(ao1 + 48u);
            c00 = dotS8x16(dotS8x16(c00, x0e, w0e3), x0o, w0o3); c01 = dotS8x16(dotS8x16(c01, x0e, w1e3), x0o, w1o3);
            c10 = dotS8x16(dotS8x16(c10, x1e, w0e3), x1o, w0o3); c11 = dotS8x16(dotS8x16(c11, x1e, w1e3), x1o, w1o3);
            float32x4_t f = vmulq_f32(vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(c00, c01), vpaddq_s32(c10, c11))), vs);
            float *y0 = yBase + size_t(r) * yRowStride + n;
            float *y1 = y0 + yRowStride;
            float32x2_t d0 = vget_low_f32(f), d1 = vget_high_f32(f);
            if (!init) { d0 = vadd_f32(vld1_f32(y0), d0); d1 = vadd_f32(vld1_f32(y1), d1); }
            vst1_f32(y0, d0); vst1_f32(y1, d1);
        }
        if (nRows2 < nRows) {
            const int8_t *ae = aEven + size_t(nRows2) * aHalfStride, *ao = aOdd + size_t(nRows2) * aHalfStride;
            int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0);
            int8x16_t xe, xo;
            xe = vld1q_s8(ae + 0u);  xo = vld1q_s8(ao + 0u);
            c0 = dotS8x16(dotS8x16(c0, xe, w0e0), xo, w0o0); c1 = dotS8x16(dotS8x16(c1, xe, w1e0), xo, w1o0);
            xe = vld1q_s8(ae + 16u); xo = vld1q_s8(ao + 16u);
            c0 = dotS8x16(dotS8x16(c0, xe, w0e1), xo, w0o1); c1 = dotS8x16(dotS8x16(c1, xe, w1e1), xo, w1o1);
            xe = vld1q_s8(ae + 32u); xo = vld1q_s8(ao + 32u);
            c0 = dotS8x16(dotS8x16(c0, xe, w0e2), xo, w0o2); c1 = dotS8x16(dotS8x16(c1, xe, w1e2), xo, w1o2);
            xe = vld1q_s8(ae + 48u); xo = vld1q_s8(ao + 48u);
            c0 = dotS8x16(dotS8x16(c0, xe, w0e3), xo, w0o3); c1 = dotS8x16(dotS8x16(c1, xe, w1e3), xo, w1o3);
            float *y = yBase + size_t(nRows2) * yRowStride + n;
            float32x2_t d = vmul_f32(vcvt_f32_s32(vpadd_s32(vadd_s32(vget_low_s32(c0), vget_high_s32(c0)),
                                                             vadd_s32(vget_low_s32(c1), vget_high_s32(c1)))), vget_low_f32(vs));
            if (!init) d = vadd_f32(vld1_f32(y), d);
            vst1_f32(y, d);
        }
    }
#else
    for (u32 n = 0; n < 32u; ++n) {
        const uint8_t *p0 = wKf0 + n * 32u;
        const uint8_t *p1 = wKf1 + n * 32u;
        int8_t we[64], wo[64];
        for (u32 i = 0; i < 32u; ++i) {
            uint8_t b0 = p0[i], b1 = p1[i];
            if constexpr (Signed4) {
                int lo0 = int(b0 & 15u); if (lo0 >= 8) lo0 -= 16;
                int hi0 = int((b0 >> 4) & 15u); if (hi0 >= 8) hi0 -= 16;
                int lo1 = int(b1 & 15u); if (lo1 >= 8) lo1 -= 16;
                int hi1 = int((b1 >> 4) & 15u); if (hi1 >= 8) hi1 -= 16;
                we[i] = int8_t(lo0); wo[i] = int8_t(hi0);
                we[32u + i] = int8_t(lo1); wo[32u + i] = int8_t(hi1);
            } else {
                we[i] = int8_t(b0 & 7u); wo[i] = int8_t((b0 >> 4) & 7u);
                we[32u + i] = int8_t(b1 & 7u); wo[32u + i] = int8_t((b1 >> 4) & 7u);
            }
        }
        const float scN = sc32[n];
        for (u32 r = 0; r < nRows; ++r) {
            const int8_t *ae = aEven + size_t(r) * aHalfStride;
            const int8_t *ao = aOdd  + size_t(r) * aHalfStride;
            int32_t sum = 0;
            for (u32 i = 0; i < 64u; ++i) sum += int32_t(ae[i]) * int32_t(we[i]) + int32_t(ao[i]) * int32_t(wo[i]);
            float val = float(sum) * scN;
            float &dst = yBase[size_t(r) * yRowStride + n];
            dst = init ? val : (dst + val);
        }
    }
#endif
}

// Single G128 group [2(kf), 256(n), 32(k/2)] packed s4 (Signed4=true -> [-8..7], false -> W3 [0..7])
template<bool Signed4>
inline void w4GroupAccumDeint(const int8_t *__restrict__ aEven, const int8_t *__restrict__ aOdd,
                              u32 nRows, u32 aHalfStride,
                              const uint8_t *__restrict__ wGrp, const uint16_t *__restrict__ scGrp,
                              float *__restrict__ yBlock, u32 yRowStride, bool init) noexcept {
    alignas(64) float sc[256];
#if PF70_HAS_NEON
    loadScales256(scGrp, sc);
#else
    for (u32 n = 0; n < 256u; ++n) sc[n] = fp16BitsToF32(scGrp[n]) * (1.f / 512.f);
#endif
    for (u32 p = 0; p < 8u; ++p) {
        w4Slice32AccumDeint<Signed4>(aEven, aOdd, nRows, aHalfStride,
                                     wGrp + p * 1024u, wGrp + (8u + p) * 1024u,
                                     sc + p * 32u, yBlock + p * 32u, yRowStride, init);
    }
}

// Fused direct W3_G128 (2 x 768 B slices for kf=0,1) -> deinterleaved L1D-hot int8 [32 cols][64] (even & odd)!
// Eliminates intermediate s4Kf0/s4Kf1 2 KiB packing AND eliminates all bit-shifts inside the SDOT inner loop!
inline void unpackW3SlicePairToDeint(const uint8_t *__restrict__ srcKf0,
                                     const uint8_t *__restrict__ srcKf1,
                                     int8_t *__restrict__ wEven,
                                     int8_t *__restrict__ wOdd) noexcept {
    const uint8_t *kfSrc[2] = {srcKf0, srcKf1};
#if PF70_HAS_NEON
    const uint8x16_t m07 = vdupq_n_u8(0x07u);
    const uint8x16_t m44 = vdupq_n_u8(0x44u);
    const uint8x16_t m22 = vdupq_n_u8(0x22u);
    const uint8x16_t m11 = vdupq_n_u8(0x11u);
    for (u32 kf = 0; kf < 2u; ++kf) {
        const uint8_t *s0 = kfSrc[kf];
        const uint8_t *s1 = s0 + 256u;
        const uint8_t *s2 = s0 + 512u;
        const u32 kOff = kf * 32u;
        for (u32 c = 0; c < 8u; ++c) {
            for (u32 h = 0; h < 32u; h += 16u) {
                const u32 i = c * 32u + h;
                const u32 dOff = kOff + h;
                uint8x16_t a0 = vld1q_u8(s0 + i);
                uint8x16_t a1 = vld1q_u8(s1 + i);
                uint8x16_t a2 = vld1q_u8(s2 + i);
                vst1q_s8(wEven + (c + 0u)  * 64u + dOff, vreinterpretq_s8_u8(vandq_u8(a0, m07)));
                vst1q_s8(wOdd  + (c + 0u)  * 64u + dOff, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(a0, 4), m07)));
                vst1q_s8(wEven + (c + 8u)  * 64u + dOff, vreinterpretq_s8_u8(vandq_u8(a1, m07)));
                vst1q_s8(wOdd  + (c + 8u)  * 64u + dOff, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(a1, 4), m07)));
                vst1q_s8(wEven + (c + 16u) * 64u + dOff, vreinterpretq_s8_u8(vandq_u8(a2, m07)));
                vst1q_s8(wOdd  + (c + 16u) * 64u + dOff, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(a2, 4), m07)));
                uint8x16_t d3 = vorrq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(a0, 1), m44),
                                                  vandq_u8(vshrq_n_u8(a1, 2), m22)),
                                         vandq_u8(vshrq_n_u8(a2, 3), m11));
                vst1q_s8(wEven + (c + 24u) * 64u + dOff, vreinterpretq_s8_u8(vandq_u8(d3, m07)));
                vst1q_s8(wOdd  + (c + 24u) * 64u + dOff, vreinterpretq_s8_u8(vshrq_n_u8(d3, 4)));
            }
        }
    }
#else
    for (u32 kf = 0; kf < 2u; ++kf) {
        const uint8_t *s0 = kfSrc[kf];
        const uint8_t *s1 = s0 + 256u;
        const uint8_t *s2 = s0 + 512u;
        const u32 kOff = kf * 32u;
        for (u32 c = 0; c < 8u; ++c) {
            for (u32 h = 0; h < 32u; ++h) {
                const u32 i = c * 32u + h;
                const u32 dOff = kOff + h;
                uint8_t a0 = s0[i], a1 = s1[i], a2 = s2[i];
                uint8_t d3 = uint8_t(((a0 >> 1) & 0x44u) | ((a1 >> 2) & 0x22u) | ((a2 >> 3) & 0x11u));
                wEven[(c + 0u)  * 64u + dOff] = int8_t(a0 & 7u);        wOdd[(c + 0u)  * 64u + dOff] = int8_t((a0 >> 4) & 7u);
                wEven[(c + 8u)  * 64u + dOff] = int8_t(a1 & 7u);        wOdd[(c + 8u)  * 64u + dOff] = int8_t((a1 >> 4) & 7u);
                wEven[(c + 16u) * 64u + dOff] = int8_t(a2 & 7u);        wOdd[(c + 16u) * 64u + dOff] = int8_t((a2 >> 4) & 7u);
                wEven[(c + 24u) * 64u + dOff] = int8_t(d3 & 7u);        wOdd[(c + 24u) * 64u + dOff] = int8_t((d3 >> 4) & 7u);
            }
        }
    }
#endif
}

#if PF70_HAS_NEON
// Wave-8 zero-shift 4x4 register-blocked SDOT microkernel over 4 KiB L1D-hot wEven[32][64], wOdd[32][64].
// - Processes R in {1,2,3,4} rows x 4 columns = up to 16 int32x4 accumulators (26/32 NEON regs, 0 spills!)
// - Reads each weight byte ONCE across all nRows (4x fewer weight & activation loads vs old 2x2 kernel!)
// - Emits 100% 128-bit vst1q_f32 stores!
template<u32 R>
inline void wDeint32Block(const int8_t *__restrict__ aEven, const int8_t *__restrict__ aOdd,
                          u32 aHalfStride,
                          const int8_t *__restrict__ wEven, const int8_t *__restrict__ wOdd,
                          const float *__restrict__ sc32,
                          float *__restrict__ yBase, u32 yRowStride, bool init) noexcept {
    static_assert(R >= 1u && R <= 4u);
    auto hsum4 = [](int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) -> float32x4_t {
        return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d)));
    };
    const int8_t *ae0 = aEven, *ao0 = aOdd;
    const int8_t *ae1 = aEven + aHalfStride, *ao1 = aOdd + aHalfStride;
    const int8_t *ae2 = aEven + 2u * aHalfStride, *ao2 = aOdd + 2u * aHalfStride;
    const int8_t *ae3 = aEven + 3u * aHalfStride, *ao3 = aOdd + 3u * aHalfStride;
    float *y0 = yBase, *y1 = yBase + yRowStride, *y2 = yBase + 2u * yRowStride, *y3 = yBase + 3u * yRowStride;
    (void)ae1; (void)ao1; (void)ae2; (void)ao2; (void)ae3; (void)ao3;
    (void)y1; (void)y2; (void)y3;

    for (u32 n = 0; n < 32u; n += 4u) {
        int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
        int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
        int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
        const int8_t *weBase = wEven + n * 64u;
        const int8_t *woBase = wOdd  + n * 64u;
        for (u32 k = 0; k < 64u; k += 16u) {
            int8x16_t x0e = vld1q_s8(ae0 + k), x0o = vld1q_s8(ao0 + k);
            int8x16_t x1e, x1o, x2e, x2o, x3e, x3o;
            if constexpr (R >= 2u) { x1e = vld1q_s8(ae1 + k); x1o = vld1q_s8(ao1 + k); }
            if constexpr (R >= 3u) { x2e = vld1q_s8(ae2 + k); x2o = vld1q_s8(ao2 + k); }
            if constexpr (R >= 4u) { x3e = vld1q_s8(ae3 + k); x3o = vld1q_s8(ao3 + k); }

            int8x16_t we = vld1q_s8(weBase + 0u * 64u + k), wo = vld1q_s8(woBase + 0u * 64u + k);
            c00 = dotS8x16(dotS8x16(c00, x0e, we), x0o, wo);
            if constexpr (R >= 2u) c10 = dotS8x16(dotS8x16(c10, x1e, we), x1o, wo);
            if constexpr (R >= 3u) c20 = dotS8x16(dotS8x16(c20, x2e, we), x2o, wo);
            if constexpr (R >= 4u) c30 = dotS8x16(dotS8x16(c30, x3e, we), x3o, wo);

            we = vld1q_s8(weBase + 1u * 64u + k); wo = vld1q_s8(woBase + 1u * 64u + k);
            c01 = dotS8x16(dotS8x16(c01, x0e, we), x0o, wo);
            if constexpr (R >= 2u) c11 = dotS8x16(dotS8x16(c11, x1e, we), x1o, wo);
            if constexpr (R >= 3u) c21 = dotS8x16(dotS8x16(c21, x2e, we), x2o, wo);
            if constexpr (R >= 4u) c31 = dotS8x16(dotS8x16(c31, x3e, we), x3o, wo);

            we = vld1q_s8(weBase + 2u * 64u + k); wo = vld1q_s8(woBase + 2u * 64u + k);
            c02 = dotS8x16(dotS8x16(c02, x0e, we), x0o, wo);
            if constexpr (R >= 2u) c12 = dotS8x16(dotS8x16(c12, x1e, we), x1o, wo);
            if constexpr (R >= 3u) c22 = dotS8x16(dotS8x16(c22, x2e, we), x2o, wo);
            if constexpr (R >= 4u) c32 = dotS8x16(dotS8x16(c32, x3e, we), x3o, wo);

            we = vld1q_s8(weBase + 3u * 64u + k); wo = vld1q_s8(woBase + 3u * 64u + k);
            c03 = dotS8x16(dotS8x16(c03, x0e, we), x0o, wo);
            if constexpr (R >= 2u) c13 = dotS8x16(dotS8x16(c13, x1e, we), x1o, wo);
            if constexpr (R >= 3u) c23 = dotS8x16(dotS8x16(c23, x2e, we), x2o, wo);
            if constexpr (R >= 4u) c33 = dotS8x16(dotS8x16(c33, x3e, we), x3o, wo);
        }
        const float32x4_t vs = vld1q_f32(sc32 + n);
        float32x4_t f0 = vmulq_f32(hsum4(c00, c01, c02, c03), vs);
        if (!init) f0 = vaddq_f32(vld1q_f32(y0 + n), f0);
        vst1q_f32(y0 + n, f0);
        if constexpr (R >= 2u) {
            float32x4_t f1 = vmulq_f32(hsum4(c10, c11, c12, c13), vs);
            if (!init) f1 = vaddq_f32(vld1q_f32(y1 + n), f1);
            vst1q_f32(y1 + n, f1);
        }
        if constexpr (R >= 3u) {
            float32x4_t f2 = vmulq_f32(hsum4(c20, c21, c22, c23), vs);
            if (!init) f2 = vaddq_f32(vld1q_f32(y2 + n), f2);
            vst1q_f32(y2 + n, f2);
        }
        if constexpr (R >= 4u) {
            float32x4_t f3 = vmulq_f32(hsum4(c30, c31, c32, c33), vs);
            if (!init) f3 = vaddq_f32(vld1q_f32(y3 + n), f3);
            vst1q_f32(y3 + n, f3);
        }
    }
}
#endif

inline void wDeint32Accum4x4(const int8_t *__restrict__ aEven, const int8_t *__restrict__ aOdd,
                              u32 nRows, u32 aHalfStride,
                              const int8_t *__restrict__ wEven, const int8_t *__restrict__ wOdd,
                              const float *__restrict__ sc32,
                              float *__restrict__ yBase, u32 yRowStride, bool init) noexcept {
#if PF70_HAS_NEON
    u32 r = 0;
    for (; r + 4u <= nRows; r += 4u) {
        wDeint32Block<4u>(aEven + size_t(r) * aHalfStride, aOdd + size_t(r) * aHalfStride,
                          aHalfStride, wEven, wOdd, sc32, yBase + size_t(r) * yRowStride, yRowStride, init);
    }
    const u32 rem = nRows - r;
    if (rem == 1u)      wDeint32Block<1u>(aEven + size_t(r) * aHalfStride, aOdd + size_t(r) * aHalfStride,
                                          aHalfStride, wEven, wOdd, sc32, yBase + size_t(r) * yRowStride, yRowStride, init);
    else if (rem == 2u) wDeint32Block<2u>(aEven + size_t(r) * aHalfStride, aOdd + size_t(r) * aHalfStride,
                                          aHalfStride, wEven, wOdd, sc32, yBase + size_t(r) * yRowStride, yRowStride, init);
    else if (rem == 3u) wDeint32Block<3u>(aEven + size_t(r) * aHalfStride, aOdd + size_t(r) * aHalfStride,
                                          aHalfStride, wEven, wOdd, sc32, yBase + size_t(r) * yRowStride, yRowStride, init);
#else
    for (u32 n = 0; n < 32u; ++n) {
        const int8_t *we = wEven + n * 64u, *wo = wOdd + n * 64u;
        const float scN = sc32[n];
        for (u32 r = 0; r < nRows; ++r) {
            const int8_t *ae = aEven + size_t(r) * aHalfStride;
            const int8_t *ao = aOdd  + size_t(r) * aHalfStride;
            int32_t sum = 0;
            for (u32 k = 0; k < 64u; ++k) sum += int32_t(ae[k]) * int32_t(we[k]) + int32_t(ao[k]) * int32_t(wo[k]);
            float val = float(sum) * scN;
            float &dst = yBase[size_t(r) * yRowStride + n];
            dst = init ? val : (dst + val);
        }
    }
#endif
}

// Fused L1D-hot W3_G128 group accumulator:
// - Single-pass direct W3 768B x 2 -> 4 KiB L1D-hot wEven[32][64] + wOdd[32][64] (ZERO s4 intermediate!)
// - Full 4x4 register-blocked SDOT over ALL nRows (1..64+) with streaming prefetch lookahead!
inline void w3GroupAccumDeint(const int8_t *__restrict__ aEven, const int8_t *__restrict__ aOdd,
                              u32 nRows, u32 aHalfStride,
                              const uint8_t *__restrict__ w3Grp12800,
                              float *__restrict__ yBlock, u32 yRowStride, bool init,
                              const uint8_t *__restrict__ nextGrpHint = nullptr) noexcept {
    alignas(64) float sc[256];
    const uint16_t *scGrp = reinterpret_cast<const uint16_t*>(w3Grp12800 + 12288u);
#if PF70_HAS_NEON
    loadScales256(scGrp, sc);
#else
    for (u32 n = 0; n < 256u; ++n) sc[n] = fp16BitsToF32(scGrp[n]) * (1.f / 512.f);
#endif
    alignas(64) int8_t wEven[32u * 64u];
    alignas(64) int8_t wOdd[32u * 64u];
    for (u32 p = 0; p < 8u; ++p) {
        if (p + 1u < 8u) {
            const uint8_t *nx0 = w3Grp12800 + (p + 1u) * 768u;
            const uint8_t *nx1 = w3Grp12800 + (9u + p) * 768u;
            for (u32 off = 0; off < 768u; off += 128u) {
                __builtin_prefetch(nx0 + off, 0, 0);
                __builtin_prefetch(nx1 + off, 0, 0);
            }
        } else if (nextGrpHint) {
            for (u32 off = 0; off < 768u; off += 128u) {
                __builtin_prefetch(nextGrpHint + off, 0, 0);
                __builtin_prefetch(nextGrpHint + 8u * 768u + off, 0, 0);
            }
            __builtin_prefetch(nextGrpHint + 12288u, 0, 0);
            __builtin_prefetch(nextGrpHint + 12544u, 0, 0);
        }
        unpackW3SlicePairToDeint(w3Grp12800 + p * 768u, w3Grp12800 + (8u + p) * 768u, wEven, wOdd);
        wDeint32Accum4x4(aEven, aOdd, nRows, aHalfStride, wEven, wOdd,
                         sc + p * 32u, yBlock + p * 32u, yRowStride, init);
    }
}
