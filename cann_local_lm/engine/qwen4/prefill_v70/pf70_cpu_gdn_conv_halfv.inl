// Private modular unit included by pf70_cpu_gdn.h — do not include directly.

#if PF70_HAS_FP16_NEON
// Half-V-Head (64 cols: vHalf=0 -> vb 0..3, vHalf=1 -> vb 4..7) unpack/pack/GEMM/Conv/UpdateState helpers
// Enable exact 8 x 2.5 V-head load balancing for kCpuG=5 (nPairs=10) across 8 equal-speed KirinX90 Big Cores!
inline void unpackStateZnHalfH(const Half *__restrict__ zn, float16_t *__restrict__ s64, u32 vHalf) noexcept {
    const u32 vbOff = vHalf * 4u;
    uint16_t *dst = reinterpret_cast<uint16_t*>(s64);
    for (u32 kb = 0; kb < 8u; ++kb) {
        for (u32 vb = 0; vb < 4u; ++vb) {
            const uint16_t *blk = reinterpret_cast<const uint16_t*>(zn + (kb * 8u + vbOff + vb) * 256u);
            for (u32 vi0 = 0; vi0 < 16u; vi0 += 4u) {
                for (u32 ki0 = 0; ki0 < 16u; ki0 += 4u) {
                    uint16x4_t r0 = vld1_u16(blk + (vi0 + 0) * 16 + ki0), r1 = vld1_u16(blk + (vi0 + 1) * 16 + ki0);
                    uint16x4_t r2 = vld1_u16(blk + (vi0 + 2) * 16 + ki0), r3 = vld1_u16(blk + (vi0 + 3) * 16 + ki0);
                    uint16x4_t t0 = vtrn1_u16(r0, r1), t1 = vtrn2_u16(r0, r1);
                    uint16x4_t t2 = vtrn1_u16(r2, r3), t3 = vtrn2_u16(r2, r3);
                    u32 kBase = kb * 16u + ki0, vBase = vb * 16u + vi0;
                    vst1_u16(dst + (kBase + 0) * 64 + vBase, vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2))));
                    vst1_u16(dst + (kBase + 1) * 64 + vBase, vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3))));
                    vst1_u16(dst + (kBase + 2) * 64 + vBase, vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2))));
                    vst1_u16(dst + (kBase + 3) * 64 + vBase, vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3))));
                }
            }
        }
    }
}

inline void packStateZnHalfH(const float16_t *__restrict__ s64, Half *__restrict__ zn, u32 vHalf) noexcept {
    const u32 vbOff = vHalf * 4u;
    const uint16_t *src = reinterpret_cast<const uint16_t*>(s64);
    for (u32 kb = 0; kb < 8u; ++kb) {
        for (u32 vb = 0; vb < 4u; ++vb) {
            uint16_t *blk = reinterpret_cast<uint16_t*>(zn + (kb * 8u + vbOff + vb) * 256u);
            for (u32 vi0 = 0; vi0 < 16u; vi0 += 4u) {
                for (u32 ki0 = 0; ki0 < 16u; ki0 += 4u) {
                    u32 kBase = kb * 16u + ki0, vBase = vb * 16u + vi0;
                    uint16x4_t r0 = vld1_u16(src + (kBase + 0) * 64 + vBase), r1 = vld1_u16(src + (kBase + 1) * 64 + vBase);
                    uint16x4_t r2 = vld1_u16(src + (kBase + 2) * 64 + vBase), r3 = vld1_u16(src + (kBase + 3) * 64 + vBase);
                    uint16x4_t t0 = vtrn1_u16(r0, r1), t1 = vtrn2_u16(r0, r1);
                    uint16x4_t t2 = vtrn1_u16(r2, r3), t3 = vtrn2_u16(r2, r3);
                    vst1_u16(blk + (vi0 + 0) * 16 + ki0, vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2))));
                    vst1_u16(blk + (vi0 + 1) * 16 + ki0, vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3))));
                    vst1_u16(blk + (vi0 + 2) * 16 + ki0, vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2))));
                    vst1_u16(blk + (vi0 + 3) * 16 + ki0, vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3))));
                }
            }
        }
    }
}

template<u32 CHUNK>
inline void convolveHead64_f16(const Half *__restrict__ apPlane, u32 stripStart, u32 stripValid,
                               u32 globalStart, u32 planeId, u32 band, u32 vHalf,
                               float *__restrict__ convRing, const float *__restrict__ convW,
                               float16_t *__restrict__ dst64, u32 chunkOff, u32 validC) noexcept {
    const u32 colOff = band * 128u + vHalf * 64u;
    const u32 chBase = planeId * 256u + colOff;
    const float *w0 = convW + 0 * 8192 + chBase, *w1 = convW + 1 * 8192 + chBase;
    const float *w2 = convW + 2 * 8192 + chBase, *w3 = convW + 3 * 8192 + chBase;
    const u32 baseRow = stripStart + chunkOff;
    if (chunkOff >= 3u && chunkOff + validC + 3u <= stripValid) {
        // Wave-5 sliding-register c-outer 4-tap conv (1x convW load + 1x apPlane load/token!) + 14-op fastSigmoid8!
        for (u32 c = 0; c < 64u; c += 8u) {
            const float32x4_t w00 = vld1q_f32(w0 + c), w01 = vld1q_f32(w0 + c + 4);
            const float32x4_t w10 = vld1q_f32(w1 + c), w11 = vld1q_f32(w1 + c + 4);
            const float32x4_t w20 = vld1q_f32(w2 + c), w21 = vld1q_f32(w2 + c + 4);
            const float32x4_t w30 = vld1q_f32(w3 + c), w31 = vld1q_f32(w3 + c + 4);
            const float16_t *ap = reinterpret_cast<const float16_t*>(apPlane + size_t(baseRow - 3u) * 256 + colOff + c);
            float16x8_t h0 = vld1q_f16(ap + 0), h1 = vld1q_f16(ap + 256), h2 = vld1q_f16(ap + 512);
            float32x4_t x00 = vcvt_f32_f16(vget_low_f16(h0)), x01 = vcvt_f32_f16(vget_high_f16(h0));
            float32x4_t x10 = vcvt_f32_f16(vget_low_f16(h1)), x11 = vcvt_f32_f16(vget_high_f16(h1));
            float32x4_t x20 = vcvt_f32_f16(vget_low_f16(h2)), x21 = vcvt_f32_f16(vget_high_f16(h2));
            ap += 768;
            float16_t *out = dst64 + c;
            u32 t = 0;
            for (; t + 2u <= validC; t += 2u, ap += 512, out += 128) {
                float16x8_t h3 = vld1q_f16(ap), h4 = vld1q_f16(ap + 256);
                float32x4_t x30 = vcvt_f32_f16(vget_low_f16(h3)), x31 = vcvt_f32_f16(vget_high_f16(h3));
                float32x4_t x40 = vcvt_f32_f16(vget_low_f16(h4)), x41 = vcvt_f32_f16(vget_high_f16(h4));
                float32x4_t sA0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x00, w00), x10, w10), x20, w20), x30, w30);
                float32x4_t sA1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x01, w01), x11, w11), x21, w21), x31, w31);
                float32x4_t sB0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x10, w00), x20, w10), x30, w20), x40, w30);
                float32x4_t sB1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x11, w01), x21, w11), x31, w21), x41, w31);
                x00 = x20; x01 = x21; x10 = x30; x11 = x31; x20 = x40; x21 = x41;
                float32x4_t sgA0, sgA1, sgB0, sgB1;
                fastSigmoid16_f32(sA0, sA1, sB0, sB1, sgA0, sgA1, sgB0, sgB1);
                vst1q_f16(out + 0,  vcombine_f16(vcvt_f16_f32(vmulq_f32(sA0, sgA0)), vcvt_f16_f32(vmulq_f32(sA1, sgA1))));
                vst1q_f16(out + 64, vcombine_f16(vcvt_f16_f32(vmulq_f32(sB0, sgB0)), vcvt_f16_f32(vmulq_f32(sB1, sgB1))));
            }
            for (; t < validC; ++t, ap += 256, out += 64) {
                float16x8_t h3 = vld1q_f16(ap);
                float32x4_t x30 = vcvt_f32_f16(vget_low_f16(h3)), x31 = vcvt_f32_f16(vget_high_f16(h3));
                float32x4_t s0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x00, w00), x10, w10), x20, w20), x30, w30);
                float32x4_t s1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x01, w01), x11, w11), x21, w21), x31, w31);
                x00 = x10; x01 = x11; x10 = x20; x11 = x21; x20 = x30; x21 = x31;
                float32x4_t sg0, sg1;
                fastSigmoid8(s0, s1, sg0, sg1);
                vst1q_f16(out, vcombine_f16(vcvt_f16_f32(vmulq_f32(s0, sg0)), vcvt_f16_f32(vmulq_f32(s1, sg1))));
            }
        }
        if (validC < CHUNK) std::memset(dst64 + size_t(validC) * 64, 0, size_t(CHUNK - validC) * 64 * 2);
        return;
    }
    const float32x4_t vZero = vdupq_n_f32(0.f);
    for (u32 t = 0; t < validC; ++t) {
        const u32 rowInStrip = chunkOff + t;
        const u32 localRow = baseRow + t, pos = globalStart + localRow;
        const float16_t *srcH = reinterpret_cast<const float16_t*>(apPlane + size_t(localRow) * 256 + colOff);
        float16_t *outH = dst64 + size_t(t) * 64;
        float *ringDst = (rowInStrip + 3u >= stripValid) ? (convRing + (pos % 3) * 8192 + chBase) : nullptr;
        const float *r0 = (rowInStrip < 3u && pos >= 3) ? (convRing + ((pos + 0) % 3) * 8192 + chBase) : nullptr;
        const float *r1 = (rowInStrip < 2u && pos >= 2) ? (convRing + ((pos + 1) % 3) * 8192 + chBase) : nullptr;
        const float *r2 = (rowInStrip < 1u && pos >= 1) ? (convRing + ((pos + 2) % 3) * 8192 + chBase) : nullptr;
        const float16_t *p0 = (rowInStrip >= 3u) ? reinterpret_cast<const float16_t*>(apPlane + size_t(localRow - 3u) * 256 + colOff) : nullptr;
        const float16_t *p1 = (rowInStrip >= 2u) ? reinterpret_cast<const float16_t*>(apPlane + size_t(localRow - 2u) * 256 + colOff) : nullptr;
        const float16_t *p2 = (rowInStrip >= 1u) ? reinterpret_cast<const float16_t*>(apPlane + size_t(localRow - 1u) * 256 + colOff) : nullptr;
        for (u32 c = 0; c < 64u; c += 8u) {
            float32x4_t x00 = vZero, x01 = vZero, x10 = vZero, x11 = vZero, x20 = vZero, x21 = vZero;
            if (p0) { float16x8_t h = vld1q_f16(p0 + c); x00 = vcvt_f32_f16(vget_low_f16(h)); x01 = vcvt_f32_f16(vget_high_f16(h)); }
            else if (r0) { x00 = vld1q_f32(r0 + c); x01 = vld1q_f32(r0 + c + 4); }
            if (p1) { float16x8_t h = vld1q_f16(p1 + c); x10 = vcvt_f32_f16(vget_low_f16(h)); x11 = vcvt_f32_f16(vget_high_f16(h)); }
            else if (r1) { x10 = vld1q_f32(r1 + c); x11 = vld1q_f32(r1 + c + 4); }
            if (p2) { float16x8_t h = vld1q_f16(p2 + c); x20 = vcvt_f32_f16(vget_low_f16(h)); x21 = vcvt_f32_f16(vget_high_f16(h)); }
            else if (r2) { x20 = vld1q_f32(r2 + c); x21 = vld1q_f32(r2 + c + 4); }
            float16x8_t h3 = vld1q_f16(srcH + c);
            float32x4_t x30 = vcvt_f32_f16(vget_low_f16(h3)), x31 = vcvt_f32_f16(vget_high_f16(h3));
            if (ringDst) { vst1q_f32(ringDst + c, x30); vst1q_f32(ringDst + c + 4, x31); }
            float32x4_t s0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x00, vld1q_f32(w0 + c)),     x10, vld1q_f32(w1 + c)),     x20, vld1q_f32(w2 + c)),     x30, vld1q_f32(w3 + c));
            float32x4_t s1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x01, vld1q_f32(w0 + c + 4)), x11, vld1q_f32(w1 + c + 4)), x21, vld1q_f32(w2 + c + 4)), x31, vld1q_f32(w3 + c + 4));
            float32x4_t sg0, sg1;
            fastSigmoid8(s0, s1, sg0, sg1);
            vst1q_f16(outH + c, vcombine_f16(vcvt_f16_f32(vmulq_f32(s0, sg0)), vcvt_f16_f32(vmulq_f32(s1, sg1))));
        }
    }
    if (validC < CHUNK) std::memset(dst64 + size_t(validC) * 64, 0, size_t(CHUNK - validC) * 64 * 2);
}

inline void gemmMx128x64_f16H(const float16_t *__restrict__ A, const float16_t *__restrict__ B64,
                              float16_t *__restrict__ C64, u32 M) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    u32 i = 0;
    for (; i + 4 <= M; i += 4) {
        const float16_t *a0 = A + (i + 0) * 128, *a1 = A + (i + 1) * 128;
        const float16_t *a2 = A + (i + 2) * 128, *a3 = A + (i + 3) * 128;
        for (u32 n = 0; n < 64u; n += 32u) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 k = 0; k < 128u; k += 8u) {
                float16x8_t va0 = vld1q_f16(a0 + k), va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k), va3 = vld1q_f16(a3 + k);
#define STEP_KH64(L) do { \
                    const float16_t *bk = B64 + (k + (L)) * 64 + n; \
                    float16x8_t b0 = vld1q_f16(bk + 0), b1 = vld1q_f16(bk + 8); \
                    float16x8_t b2 = vld1q_f16(bk + 16), b3 = vld1q_f16(bk + 24); \
                    c00 = vfmaq_laneq_f16(c00, b0, va0, L); c01 = vfmaq_laneq_f16(c01, b1, va0, L); \
                    c02 = vfmaq_laneq_f16(c02, b2, va0, L); c03 = vfmaq_laneq_f16(c03, b3, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b0, va1, L); c11 = vfmaq_laneq_f16(c11, b1, va1, L); \
                    c12 = vfmaq_laneq_f16(c12, b2, va1, L); c13 = vfmaq_laneq_f16(c13, b3, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b0, va2, L); c21 = vfmaq_laneq_f16(c21, b1, va2, L); \
                    c22 = vfmaq_laneq_f16(c22, b2, va2, L); c23 = vfmaq_laneq_f16(c23, b3, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b0, va3, L); c31 = vfmaq_laneq_f16(c31, b1, va3, L); \
                    c32 = vfmaq_laneq_f16(c32, b2, va3, L); c33 = vfmaq_laneq_f16(c33, b3, va3, L); \
                } while (0)
                STEP_KH64(0); STEP_KH64(1); STEP_KH64(2); STEP_KH64(3);
                STEP_KH64(4); STEP_KH64(5); STEP_KH64(6); STEP_KH64(7);
#undef STEP_KH64
            }
            vst1q_f16(C64 + (i + 0) * 64 + n + 0, c00); vst1q_f16(C64 + (i + 0) * 64 + n + 8, c01);
            vst1q_f16(C64 + (i + 0) * 64 + n + 16, c02); vst1q_f16(C64 + (i + 0) * 64 + n + 24, c03);
            vst1q_f16(C64 + (i + 1) * 64 + n + 0, c10); vst1q_f16(C64 + (i + 1) * 64 + n + 8, c11);
            vst1q_f16(C64 + (i + 1) * 64 + n + 16, c12); vst1q_f16(C64 + (i + 1) * 64 + n + 24, c13);
            vst1q_f16(C64 + (i + 2) * 64 + n + 0, c20); vst1q_f16(C64 + (i + 2) * 64 + n + 8, c21);
            vst1q_f16(C64 + (i + 2) * 64 + n + 16, c22); vst1q_f16(C64 + (i + 2) * 64 + n + 24, c23);
            vst1q_f16(C64 + (i + 3) * 64 + n + 0, c30); vst1q_f16(C64 + (i + 3) * 64 + n + 8, c31);
            vst1q_f16(C64 + (i + 3) * 64 + n + 16, c32); vst1q_f16(C64 + (i + 3) * 64 + n + 24, c33);
        }
    }
    for (; i < M; ++i) {
        const float16_t *ai = A + i * 128;
        for (u32 n = 0; n < 64u; n += 32u) {
            float16x8_t c0 = z, c1 = z, c2 = z, c3 = z;
            for (u32 k = 0; k < 128u; k += 8u) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_KH64S(L) do { \
                    const float16_t *bk = B64 + (k + (L)) * 64 + n; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(bk + 0), va, L); c1 = vfmaq_laneq_f16(c1, vld1q_f16(bk + 8), va, L); \
                    c2 = vfmaq_laneq_f16(c2, vld1q_f16(bk + 16), va, L); c3 = vfmaq_laneq_f16(c3, vld1q_f16(bk + 24), va, L); \
                } while (0)
                STEP_KH64S(0); STEP_KH64S(1); STEP_KH64S(2); STEP_KH64S(3);
                STEP_KH64S(4); STEP_KH64S(5); STEP_KH64S(6); STEP_KH64S(7);
#undef STEP_KH64S
            }
            vst1q_f16(C64 + i * 64 + n + 0, c0); vst1q_f16(C64 + i * 64 + n + 8, c1);
            vst1q_f16(C64 + i * 64 + n + 16, c2); vst1q_f16(C64 + i * 64 + n + 24, c3);
        }
    }
}

template<u32 CHUNK>
inline void lowerTriMul64_f16H(const float16_t *__restrict__ L, const float16_t *__restrict__ X64,
                               float16_t *__restrict__ C64, u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    u32 i0 = 0;
    for (; i0 + 4 <= count; i0 += 4) {
        const float16_t *l0 = L + (i0 + 0) * CHUNK, *l1 = L + (i0 + 1) * CHUNK;
        const float16_t *l2 = L + (i0 + 2) * CHUNK, *l3 = L + (i0 + 3) * CHUNK;
        for (u32 d = 0; d < 64u; d += 32u) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 m = 0; m < i0; m += 4) {
                float16x4_t v0 = vld1_f16(l0 + m), v1 = vld1_f16(l1 + m);
                float16x4_t v2 = vld1_f16(l2 + m), v3 = vld1_f16(l3 + m);
#define LT64_STEP(P) do { \
                    const float16_t *xm = X64 + (m + (P)) * 64 + d; \
                    float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8); \
                    float16x8_t x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24); \
                    c00 = vfmaq_lane_f16(c00, x0, v0, P); c01 = vfmaq_lane_f16(c01, x1, v0, P); \
                    c02 = vfmaq_lane_f16(c02, x2, v0, P); c03 = vfmaq_lane_f16(c03, x3, v0, P); \
                    c10 = vfmaq_lane_f16(c10, x0, v1, P); c11 = vfmaq_lane_f16(c11, x1, v1, P); \
                    c12 = vfmaq_lane_f16(c12, x2, v1, P); c13 = vfmaq_lane_f16(c13, x3, v1, P); \
                    c20 = vfmaq_lane_f16(c20, x0, v2, P); c21 = vfmaq_lane_f16(c21, x1, v2, P); \
                    c22 = vfmaq_lane_f16(c22, x2, v2, P); c23 = vfmaq_lane_f16(c23, x3, v2, P); \
                    c30 = vfmaq_lane_f16(c30, x0, v3, P); c31 = vfmaq_lane_f16(c31, x1, v3, P); \
                    c32 = vfmaq_lane_f16(c32, x2, v3, P); c33 = vfmaq_lane_f16(c33, x3, v3, P); \
                } while (0)
                LT64_STEP(0); LT64_STEP(1); LT64_STEP(2); LT64_STEP(3);
#undef LT64_STEP
            }
            {
                const float16_t *xm = X64 + (i0 + 0) * 64 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8), x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s0 = vdupq_n_f16(l0[i0]), s1 = vdupq_n_f16(l1[i0]), s2 = vdupq_n_f16(l2[i0]), s3 = vdupq_n_f16(l3[i0]);
                c00 = vfmaq_f16(c00, x0, s0); c01 = vfmaq_f16(c01, x1, s0); c02 = vfmaq_f16(c02, x2, s0); c03 = vfmaq_f16(c03, x3, s0);
                c10 = vfmaq_f16(c10, x0, s1); c11 = vfmaq_f16(c11, x1, s1); c12 = vfmaq_f16(c12, x2, s1); c13 = vfmaq_f16(c13, x3, s1);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X64 + (i0 + 1) * 64 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8), x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s1 = vdupq_n_f16(l1[i0 + 1]), s2 = vdupq_n_f16(l2[i0 + 1]), s3 = vdupq_n_f16(l3[i0 + 1]);
                c10 = vfmaq_f16(c10, x0, s1); c11 = vfmaq_f16(c11, x1, s1); c12 = vfmaq_f16(c12, x2, s1); c13 = vfmaq_f16(c13, x3, s1);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X64 + (i0 + 2) * 64 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8), x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s2 = vdupq_n_f16(l2[i0 + 2]), s3 = vdupq_n_f16(l3[i0 + 2]);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X64 + (i0 + 3) * 64 + d;
                float16x8_t s3 = vdupq_n_f16(l3[i0 + 3]);
                c30 = vfmaq_f16(c30, vld1q_f16(xm + 0), s3); c31 = vfmaq_f16(c31, vld1q_f16(xm + 8), s3);
                c32 = vfmaq_f16(c32, vld1q_f16(xm + 16), s3); c33 = vfmaq_f16(c33, vld1q_f16(xm + 24), s3);
            }
            vst1q_f16(C64 + (i0 + 0) * 64 + d + 0, c00); vst1q_f16(C64 + (i0 + 0) * 64 + d + 8, c01);
            vst1q_f16(C64 + (i0 + 0) * 64 + d + 16, c02); vst1q_f16(C64 + (i0 + 0) * 64 + d + 24, c03);
            vst1q_f16(C64 + (i0 + 1) * 64 + d + 0, c10); vst1q_f16(C64 + (i0 + 1) * 64 + d + 8, c11);
            vst1q_f16(C64 + (i0 + 1) * 64 + d + 16, c12); vst1q_f16(C64 + (i0 + 1) * 64 + d + 24, c13);
            vst1q_f16(C64 + (i0 + 2) * 64 + d + 0, c20); vst1q_f16(C64 + (i0 + 2) * 64 + d + 8, c21);
            vst1q_f16(C64 + (i0 + 2) * 64 + d + 16, c22); vst1q_f16(C64 + (i0 + 2) * 64 + d + 24, c23);
            vst1q_f16(C64 + (i0 + 3) * 64 + d + 0, c30); vst1q_f16(C64 + (i0 + 3) * 64 + d + 8, c31);
            vst1q_f16(C64 + (i0 + 3) * 64 + d + 16, c32); vst1q_f16(C64 + (i0 + 3) * 64 + d + 24, c33);
        }
    }
    for (u32 i = i0; i < count; ++i) {
        const float16_t *lRow = L + i * CHUNK;
        float16_t *cRow = C64 + i * 64;
        for (u32 d = 0; d < 64u; d += 32u) {
            float16x8_t a0 = z, a1 = z, a2 = z, a3 = z;
            for (u32 m = 0; m <= i; ++m) {
                float16x8_t lv = vdupq_n_f16(lRow[m]);
                const float16_t *xm = X64 + m * 64 + d;
                a0 = vfmaq_f16(a0, lv, vld1q_f16(xm + 0)); a1 = vfmaq_f16(a1, lv, vld1q_f16(xm + 8));
                a2 = vfmaq_f16(a2, lv, vld1q_f16(xm + 16)); a3 = vfmaq_f16(a3, lv, vld1q_f16(xm + 24));
            }
            vst1q_f16(cRow + d + 0, a0); vst1q_f16(cRow + d + 8, a1);
            vst1q_f16(cRow + d + 16, a2); vst1q_f16(cRow + d + 24, a3);
        }
    }
}

inline void gemmSubUAndWeight64_f16H(const float16_t *__restrict__ W, const float16_t *__restrict__ S64,
                                     const float16_t *__restrict__ U64, const float *__restrict__ tail,
                                     float16_t *__restrict__ Eff64, float16_t *__restrict__ Wt64, u32 M) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    auto epilogueRow = [&](u32 r, u32 n, float16x8_t p0, float16x8_t p1, float16x8_t p2, float16x8_t p3) {
        const float16_t *ur = U64 + r * 64 + n;
        float16_t *er = Eff64 + r * 64 + n, *wr = Wt64 + r * 64 + n;
        const float16x8_t vtt = vdupq_n_f16(float16_t(tail[r] * 0.125f));
        auto do8 = [&](u32 off, float16x8_t pv) {
            float16x8_t diff = vsubq_f16(vld1q_f16(ur + off), pv);
            vst1q_f16(er + off, diff);
            vst1q_f16(wr + off, vmulq_f16(diff, vtt));
        };
        do8(0, p0); do8(8, p1); do8(16, p2); do8(24, p3);
    };
    u32 i = 0;
    for (; i + 4 <= M; i += 4) {
        const float16_t *a0 = W + (i + 0) * 128, *a1 = W + (i + 1) * 128;
        const float16_t *a2 = W + (i + 2) * 128, *a3 = W + (i + 3) * 128;
        for (u32 n = 0; n < 64u; n += 32u) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 k = 0; k < 128u; k += 8u) {
                float16x8_t va0 = vld1q_f16(a0 + k), va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k), va3 = vld1q_f16(a3 + k);
#define STEP_KEH64(L) do { \
                    const float16_t *bk = S64 + (k + (L)) * 64 + n; \
                    float16x8_t b0 = vld1q_f16(bk + 0), b1 = vld1q_f16(bk + 8); \
                    float16x8_t b2 = vld1q_f16(bk + 16), b3 = vld1q_f16(bk + 24); \
                    c00 = vfmaq_laneq_f16(c00, b0, va0, L); c01 = vfmaq_laneq_f16(c01, b1, va0, L); \
                    c02 = vfmaq_laneq_f16(c02, b2, va0, L); c03 = vfmaq_laneq_f16(c03, b3, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b0, va1, L); c11 = vfmaq_laneq_f16(c11, b1, va1, L); \
                    c12 = vfmaq_laneq_f16(c12, b2, va1, L); c13 = vfmaq_laneq_f16(c13, b3, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b0, va2, L); c21 = vfmaq_laneq_f16(c21, b1, va2, L); \
                    c22 = vfmaq_laneq_f16(c22, b2, va2, L); c23 = vfmaq_laneq_f16(c23, b3, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b0, va3, L); c31 = vfmaq_laneq_f16(c31, b1, va3, L); \
                    c32 = vfmaq_laneq_f16(c32, b2, va3, L); c33 = vfmaq_laneq_f16(c33, b3, va3, L); \
                } while (0)
                STEP_KEH64(0); STEP_KEH64(1); STEP_KEH64(2); STEP_KEH64(3);
                STEP_KEH64(4); STEP_KEH64(5); STEP_KEH64(6); STEP_KEH64(7);
#undef STEP_KEH64
            }
            epilogueRow(i + 0, n, c00, c01, c02, c03);
            epilogueRow(i + 1, n, c10, c11, c12, c13);
            epilogueRow(i + 2, n, c20, c21, c22, c23);
            epilogueRow(i + 3, n, c30, c31, c32, c33);
        }
    }
    for (; i < M; ++i) {
        const float16_t *ai = W + i * 128;
        for (u32 n = 0; n < 64u; n += 32u) {
            float16x8_t c0 = z, c1 = z, c2 = z, c3 = z;
            for (u32 k = 0; k < 128u; k += 8u) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_KEH64S(L) do { \
                    const float16_t *bk = S64 + (k + (L)) * 64 + n; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(bk + 0), va, L); c1 = vfmaq_laneq_f16(c1, vld1q_f16(bk + 8), va, L); \
                    c2 = vfmaq_laneq_f16(c2, vld1q_f16(bk + 16), va, L); c3 = vfmaq_laneq_f16(c3, vld1q_f16(bk + 24), va, L); \
                } while (0)
                STEP_KEH64S(0); STEP_KEH64S(1); STEP_KEH64S(2); STEP_KEH64S(3);
                STEP_KEH64S(4); STEP_KEH64S(5); STEP_KEH64S(6); STEP_KEH64S(7);
#undef STEP_KEH64S
            }
            epilogueRow(i, n, c0, c1, c2, c3);
        }
    }
}

template<u32 CHUNK>
inline void updateState128x64_f16T(float16_t *__restrict__ S64, float dLast,
                                   const float16_t *__restrict__ KhT,
                                   const float16_t *__restrict__ W64, u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float16x8_t vd = vdupq_n_f16(float16_t(dLast));
    const float16x8_t vUnlift = vdupq_n_f16(float16_t(0.125f));
    for (u32 k = 0; k < 128u; k += 4u) {
        const float16_t *kt0 = KhT + (k + 0u) * CHUNK, *kt1 = KhT + (k + 1u) * CHUNK;
        const float16_t *kt2 = KhT + (k + 2u) * CHUNK, *kt3 = KhT + (k + 3u) * CHUNK;
        for (u32 n = 0; n < 64u; n += 32u) {
            float16x8_t a00 = z, a01 = z, a02 = z, a03 = z;
            float16x8_t a10 = z, a11 = z, a12 = z, a13 = z;
            float16x8_t a20 = z, a21 = z, a22 = z, a23 = z;
            float16x8_t a30 = z, a31 = z, a32 = z, a33 = z;
            u32 t = 0;
            for (; t + 8u <= count; t += 8u) {
                float16x8_t vk0 = vld1q_f16(kt0 + t), vk1 = vld1q_f16(kt1 + t);
                float16x8_t vk2 = vld1q_f16(kt2 + t), vk3 = vld1q_f16(kt3 + t);
#define STEP_UT64(L) do { \
                    const float16_t *wt = W64 + (t + (L)) * 64u + n; \
                    float16x8_t w0 = vld1q_f16(wt + 0), w1 = vld1q_f16(wt + 8); \
                    float16x8_t w2 = vld1q_f16(wt + 16), w3 = vld1q_f16(wt + 24); \
                    a00 = vfmaq_laneq_f16(a00, w0, vk0, L); a01 = vfmaq_laneq_f16(a01, w1, vk0, L); \
                    a02 = vfmaq_laneq_f16(a02, w2, vk0, L); a03 = vfmaq_laneq_f16(a03, w3, vk0, L); \
                    a10 = vfmaq_laneq_f16(a10, w0, vk1, L); a11 = vfmaq_laneq_f16(a11, w1, vk1, L); \
                    a12 = vfmaq_laneq_f16(a12, w2, vk1, L); a13 = vfmaq_laneq_f16(a13, w3, vk1, L); \
                    a20 = vfmaq_laneq_f16(a20, w0, vk2, L); a21 = vfmaq_laneq_f16(a21, w1, vk2, L); \
                    a22 = vfmaq_laneq_f16(a22, w2, vk2, L); a23 = vfmaq_laneq_f16(a23, w3, vk2, L); \
                    a30 = vfmaq_laneq_f16(a30, w0, vk3, L); a31 = vfmaq_laneq_f16(a31, w1, vk3, L); \
                    a32 = vfmaq_laneq_f16(a32, w2, vk3, L); a33 = vfmaq_laneq_f16(a33, w3, vk3, L); \
                } while (0)
                STEP_UT64(0); STEP_UT64(1); STEP_UT64(2); STEP_UT64(3);
                STEP_UT64(4); STEP_UT64(5); STEP_UT64(6); STEP_UT64(7);
#undef STEP_UT64
            }
            for (; t < count; ++t) {
                const float16_t *wt = W64 + t * 64u + n;
                float16x8_t w0 = vld1q_f16(wt + 0), w1 = vld1q_f16(wt + 8);
                float16x8_t w2 = vld1q_f16(wt + 16), w3 = vld1q_f16(wt + 24);
                float16x8_t s0 = vdupq_n_f16(kt0[t]), s1 = vdupq_n_f16(kt1[t]);
                float16x8_t s2 = vdupq_n_f16(kt2[t]), s3 = vdupq_n_f16(kt3[t]);
                a00 = vfmaq_f16(a00, w0, s0); a01 = vfmaq_f16(a01, w1, s0); a02 = vfmaq_f16(a02, w2, s0); a03 = vfmaq_f16(a03, w3, s0);
                a10 = vfmaq_f16(a10, w0, s1); a11 = vfmaq_f16(a11, w1, s1); a12 = vfmaq_f16(a12, w2, s1); a13 = vfmaq_f16(a13, w3, s1);
                a20 = vfmaq_f16(a20, w0, s2); a21 = vfmaq_f16(a21, w1, s2); a22 = vfmaq_f16(a22, w2, s2); a23 = vfmaq_f16(a23, w3, s2);
                a30 = vfmaq_f16(a30, w0, s3); a31 = vfmaq_f16(a31, w1, s3); a32 = vfmaq_f16(a32, w2, s3); a33 = vfmaq_f16(a33, w3, s3);
            }
#define UPD_TROW64(R, u0, u1, u2, u3) do { \
                float16_t *sr = S64 + (k + (R)) * 64u + n; \
                vst1q_f16(sr + 0,  vfmaq_f16(vmulq_f16(vld1q_f16(sr + 0),  vd), u0, vUnlift)); \
                vst1q_f16(sr + 8,  vfmaq_f16(vmulq_f16(vld1q_f16(sr + 8),  vd), u1, vUnlift)); \
                vst1q_f16(sr + 16, vfmaq_f16(vmulq_f16(vld1q_f16(sr + 16), vd), u2, vUnlift)); \
                vst1q_f16(sr + 24, vfmaq_f16(vmulq_f16(vld1q_f16(sr + 24), vd), u3, vUnlift)); \
            } while (0)
            UPD_TROW64(0, a00, a01, a02, a03);
            UPD_TROW64(1, a10, a11, a12, a13);
            UPD_TROW64(2, a20, a21, a22, a23);
            UPD_TROW64(3, a30, a31, a32, a33);
#undef UPD_TROW64
        }
    }
}

// Single-V-Head Direct-FP16 4x32 state update: S_h = dLast * S_h + 0.125 * (K^T @ Wt_h)
inline void updateState128_f16DirectSingle(float16_t *__restrict__ S, float dLast,
                                           const float16_t *__restrict__ K,
                                           const float16_t *__restrict__ W, u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vd = vdupq_n_f32(dLast);
    const float32x4_t vUnlift = vdupq_n_f32(0.125f);
    for (u32 k = 0; k < 128; k += 4) {
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t a00 = z, a01 = z, a02 = z, a03 = z;
            float16x8_t a10 = z, a11 = z, a12 = z, a13 = z;
            float16x8_t a20 = z, a21 = z, a22 = z, a23 = z;
            float16x8_t a30 = z, a31 = z, a32 = z, a33 = z;
            for (u32 t = 0; t < count; ++t) {
                const float16_t *wt = W + t * 128 + n;
                float16x8_t w0 = vld1q_f16(wt + 0), w1 = vld1q_f16(wt + 8);
                float16x8_t w2 = vld1q_f16(wt + 16), w3 = vld1q_f16(wt + 24);
                float16x4_t vk = vld1_f16(K + t * 128 + k);
                a00 = vfmaq_lane_f16(a00, w0, vk, 0); a01 = vfmaq_lane_f16(a01, w1, vk, 0);
                a02 = vfmaq_lane_f16(a02, w2, vk, 0); a03 = vfmaq_lane_f16(a03, w3, vk, 0);
                a10 = vfmaq_lane_f16(a10, w0, vk, 1); a11 = vfmaq_lane_f16(a11, w1, vk, 1);
                a12 = vfmaq_lane_f16(a12, w2, vk, 1); a13 = vfmaq_lane_f16(a13, w3, vk, 1);
                a20 = vfmaq_lane_f16(a20, w0, vk, 2); a21 = vfmaq_lane_f16(a21, w1, vk, 2);
                a22 = vfmaq_lane_f16(a22, w2, vk, 2); a23 = vfmaq_lane_f16(a23, w3, vk, 2);
                a30 = vfmaq_lane_f16(a30, w0, vk, 3); a31 = vfmaq_lane_f16(a31, w1, vk, 3);
                a32 = vfmaq_lane_f16(a32, w2, vk, 3); a33 = vfmaq_lane_f16(a33, w3, vk, 3);
            }
#define UPD_SDIR8(R, u0, u1, u2, u3) do { \
                float16_t *sr = S + (k + (R)) * 128 + n; \
                auto upd8 = [&](u32 off, float16x8_t u) { \
                    float16x8_t cur = vld1q_f16(sr + off); \
                    float32x4_t lo = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(cur)), vd), vcvt_f32_f16(vget_low_f16(u)), vUnlift); \
                    float32x4_t hi = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(cur)), vd), vcvt_f32_f16(vget_high_f16(u)), vUnlift); \
                    vst1q_f16(sr + off, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi))); \
                }; \
                upd8(0, u0); upd8(8, u1); upd8(16, u2); upd8(24, u3); \
            } while (0)
            UPD_SDIR8(0, a00, a01, a02, a03);
            UPD_SDIR8(1, a10, a11, a12, a13);
            UPD_SDIR8(2, a20, a21, a22, a23);
            UPD_SDIR8(3, a30, a31, a32, a33);
#undef UPD_SDIR8
        }
    }
}

// Wave-5 FP32 4-tap Conv1d(K=4) + 16-wide FP16 fastSigmoid16_f16 SiLU + optional L2Norm (bit-exact across strip splits!).
template<u32 CHUNK = 64u>
inline void convolveHead128_f16(const Half *__restrict__ apPlane, u32 stripStart, u32 stripValid,
                                u32 globalStart, u32 planeId, u32 band,
                                float *__restrict__ convRing, const float *__restrict__ convW,
                                float16_t *__restrict__ dstChunkH, u32 chunkOff, u32 validC,
                                bool doNorm, bool isQ,
                                const float *__restrict__ initRing3 = nullptr, bool writeRing = true) noexcept {
    const u32 colOff = band * 128;
    const u32 chBase = planeId * 256 + colOff;
    const float qFactor = isQ ? 11.313708499f : 0.125f; // 8x lift when !isQ for clean FP16 Q/K precision!
    const float *w0 = convW + 0 * 8192 + chBase;
    const float *w1 = convW + 1 * 8192 + chBase;
    const float *w2 = convW + 2 * 8192 + chBase;
    const float *w3 = convW + 3 * 8192 + chBase;
    const u32 baseRow = stripStart + chunkOff;
    if (chunkOff >= 3u && (!writeRing || chunkOff + validC + 3u <= stripValid)) {
        // Fast sliding-register c-outer path (>93% of chunks): 1x convW load + 1x apPlane load/token + 14-op fastSigmoid8!
        if (!doNorm) {
            for (u32 c = 0; c < 128u; c += 8u) {
                const float32x4_t w00 = vld1q_f32(w0 + c), w01 = vld1q_f32(w0 + c + 4);
                const float32x4_t w10 = vld1q_f32(w1 + c), w11 = vld1q_f32(w1 + c + 4);
                const float32x4_t w20 = vld1q_f32(w2 + c), w21 = vld1q_f32(w2 + c + 4);
                const float32x4_t w30 = vld1q_f32(w3 + c), w31 = vld1q_f32(w3 + c + 4);
                const float16_t *ap = reinterpret_cast<const float16_t*>(apPlane + size_t(baseRow - 3u) * 256 + colOff + c);
                float16x8_t h0 = vld1q_f16(ap + 0), h1 = vld1q_f16(ap + 256), h2 = vld1q_f16(ap + 512);
                float32x4_t x00 = vcvt_f32_f16(vget_low_f16(h0)), x01 = vcvt_f32_f16(vget_high_f16(h0));
                float32x4_t x10 = vcvt_f32_f16(vget_low_f16(h1)), x11 = vcvt_f32_f16(vget_high_f16(h1));
                float32x4_t x20 = vcvt_f32_f16(vget_low_f16(h2)), x21 = vcvt_f32_f16(vget_high_f16(h2));
                ap += 768;
                float16_t *out = dstChunkH + c;
                u32 t = 0;
                for (; t + 2u <= validC; t += 2u, ap += 512, out += 256) {
                    float16x8_t h3 = vld1q_f16(ap), h4 = vld1q_f16(ap + 256);
                    float32x4_t x30 = vcvt_f32_f16(vget_low_f16(h3)), x31 = vcvt_f32_f16(vget_high_f16(h3));
                    float32x4_t x40 = vcvt_f32_f16(vget_low_f16(h4)), x41 = vcvt_f32_f16(vget_high_f16(h4));
                    float32x4_t sA0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x00, w00), x10, w10), x20, w20), x30, w30);
                    float32x4_t sA1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x01, w01), x11, w11), x21, w21), x31, w31);
                    float32x4_t sB0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x10, w00), x20, w10), x30, w20), x40, w30);
                    float32x4_t sB1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x11, w01), x21, w11), x31, w21), x41, w31);
                    x00 = x20; x01 = x21; x10 = x30; x11 = x31; x20 = x40; x21 = x41;
                    float32x4_t sgA0, sgA1, sgB0, sgB1;
                    fastSigmoid16_f32(sA0, sA1, sB0, sB1, sgA0, sgA1, sgB0, sgB1);
                    vst1q_f16(out + 0,   vcombine_f16(vcvt_f16_f32(vmulq_f32(sA0, sgA0)), vcvt_f16_f32(vmulq_f32(sA1, sgA1))));
                    vst1q_f16(out + 128, vcombine_f16(vcvt_f16_f32(vmulq_f32(sB0, sgB0)), vcvt_f16_f32(vmulq_f32(sB1, sgB1))));
                }
                for (; t < validC; ++t, ap += 256, out += 128) {
                    float16x8_t h3 = vld1q_f16(ap);
                    float32x4_t x30 = vcvt_f32_f16(vget_low_f16(h3)), x31 = vcvt_f32_f16(vget_high_f16(h3));
                    float32x4_t s0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x00, w00), x10, w10), x20, w20), x30, w30);
                    float32x4_t s1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x01, w01), x11, w11), x21, w21), x31, w31);
                    x00 = x10; x01 = x11; x10 = x20; x11 = x21; x20 = x30; x21 = x31;
                    float32x4_t sg0, sg1;
                    fastSigmoid8(s0, s1, sg0, sg1);
                    vst1q_f16(out, vcombine_f16(vcvt_f16_f32(vmulq_f32(s0, sg0)), vcvt_f16_f32(vmulq_f32(s1, sg1))));
                }
            }
        } else {
            // Sliding-register c-outer L2Norm path: 1x convW + 1x apPlane/token + vector vss[CHUNK] (32x fewer vaddvq!)
            alignas(64) float tmpChunk[CHUNK * 128u];
            alignas(64) float32x4_t vss[CHUNK];
            const float32x4_t vZero = vdupq_n_f32(0.f);
            for (u32 t = 0; t < validC; ++t) vss[t] = vZero;
            for (u32 c = 0; c < 128u; c += 8u) {
                const float32x4_t w00 = vld1q_f32(w0 + c), w01 = vld1q_f32(w0 + c + 4);
                const float32x4_t w10 = vld1q_f32(w1 + c), w11 = vld1q_f32(w1 + c + 4);
                const float32x4_t w20 = vld1q_f32(w2 + c), w21 = vld1q_f32(w2 + c + 4);
                const float32x4_t w30 = vld1q_f32(w3 + c), w31 = vld1q_f32(w3 + c + 4);
                const float16_t *ap = reinterpret_cast<const float16_t*>(apPlane + size_t(baseRow - 3u) * 256 + colOff + c);
                float16x8_t h0 = vld1q_f16(ap + 0), h1 = vld1q_f16(ap + 256), h2 = vld1q_f16(ap + 512);
                float32x4_t x00 = vcvt_f32_f16(vget_low_f16(h0)), x01 = vcvt_f32_f16(vget_high_f16(h0));
                float32x4_t x10 = vcvt_f32_f16(vget_low_f16(h1)), x11 = vcvt_f32_f16(vget_high_f16(h1));
                float32x4_t x20 = vcvt_f32_f16(vget_low_f16(h2)), x21 = vcvt_f32_f16(vget_high_f16(h2));
                ap += 768;
                float *dstT = tmpChunk + c;
                u32 t = 0;
                for (; t + 2u <= validC; t += 2u, ap += 512, dstT += 256) {
                    float16x8_t h3 = vld1q_f16(ap), h4 = vld1q_f16(ap + 256);
                    float32x4_t x30 = vcvt_f32_f16(vget_low_f16(h3)), x31 = vcvt_f32_f16(vget_high_f16(h3));
                    float32x4_t x40 = vcvt_f32_f16(vget_low_f16(h4)), x41 = vcvt_f32_f16(vget_high_f16(h4));
                    float32x4_t sA0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x00, w00), x10, w10), x20, w20), x30, w30);
                    float32x4_t sA1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x01, w01), x11, w11), x21, w21), x31, w31);
                    float32x4_t sB0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x10, w00), x20, w10), x30, w20), x40, w30);
                    float32x4_t sB1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x11, w01), x21, w11), x31, w21), x41, w31);
                    x00 = x20; x01 = x21; x10 = x30; x11 = x31; x20 = x40; x21 = x41;
                    float32x4_t sgA0, sgA1, sgB0, sgB1;
                    fastSigmoid16_f32(sA0, sA1, sB0, sB1, sgA0, sgA1, sgB0, sgB1);
                    float32x4_t vA0 = vmulq_f32(sA0, sgA0), vA1 = vmulq_f32(sA1, sgA1);
                    float32x4_t vB0 = vmulq_f32(sB0, sgB0), vB1 = vmulq_f32(sB1, sgB1);
                    vst1q_f32(dstT + 0, vA0);   vst1q_f32(dstT + 4, vA1);
                    vst1q_f32(dstT + 128, vB0); vst1q_f32(dstT + 132, vB1);
                    vss[t + 0u] = vfmaq_f32(vfmaq_f32(vss[t + 0u], vA0, vA0), vA1, vA1);
                    vss[t + 1u] = vfmaq_f32(vfmaq_f32(vss[t + 1u], vB0, vB0), vB1, vB1);
                }
                for (; t < validC; ++t, ap += 256, dstT += 128) {
                    float16x8_t h3 = vld1q_f16(ap);
                    float32x4_t x30 = vcvt_f32_f16(vget_low_f16(h3)), x31 = vcvt_f32_f16(vget_high_f16(h3));
                    float32x4_t s0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x00, w00), x10, w10), x20, w20), x30, w30);
                    float32x4_t s1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x01, w01), x11, w11), x21, w21), x31, w31);
                    x00 = x10; x01 = x11; x10 = x20; x11 = x21; x20 = x30; x21 = x31;
                    float32x4_t sg0, sg1;
                    fastSigmoid8(s0, s1, sg0, sg1);
                    float32x4_t v0 = vmulq_f32(s0, sg0), v1 = vmulq_f32(s1, sg1);
                    vst1q_f32(dstT + 0, v0); vst1q_f32(dstT + 4, v1);
                    vss[t] = vfmaq_f32(vfmaq_f32(vss[t], v0, v0), v1, v1);
                }
            }
            const float invQF = 1.f / qFactor;
            for (u32 t = 0; t < validC; ++t) {
                const float32x4_t vInv = vdupq_n_f32(fastRsqrtF(vaddvq_f32(vss[t]) + 1.e-6f) * invQF);
                const float *srcT = tmpChunk + size_t(t) * 128u;
                float16_t *outH = dstChunkH + size_t(t) * 128u;
                for (u32 c = 0; c < 128u; c += 8u) {
                    vst1q_f16(outH + c, vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(srcT + c),     vInv)),
                                                     vcvt_f16_f32(vmulq_f32(vld1q_f32(srcT + c + 4), vInv))));
                }
            }
        }
        if (validC < CHUNK) std::memset(dstChunkH + size_t(validC) * 128, 0, size_t(CHUNK - validC) * 128 * 2);
        return;
    }
    const float32x4_t vZero = vdupq_n_f32(0.f);
    alignas(64) float tmpRow[128];
    for (u32 t = 0; t < validC; ++t) {
        const u32 rowInStrip = chunkOff + t;
        const u32 localRow = baseRow + t;
        const u32 pos = globalStart + localRow;
        const float16_t *srcH = reinterpret_cast<const float16_t*>(apPlane + size_t(localRow) * 256 + colOff);
        float16_t *outH = dstChunkH + size_t(t) * 128;
        const bool saveRing = writeRing && (rowInStrip + 3u >= stripValid);
        float *ringDst = saveRing ? (convRing + (pos % 3) * 8192 + chBase) : nullptr;
        auto ringSlot = [&](u32 slot) -> const float* {
            return initRing3 ? (initRing3 + slot * 128u) : (convRing + slot * 8192u + chBase);
        };
        const float *r0 = (rowInStrip < 3u && pos >= 3) ? ringSlot((pos + 0) % 3) : nullptr;
        const float *r1 = (rowInStrip < 2u && pos >= 2) ? ringSlot((pos + 1) % 3) : nullptr;
        const float *r2 = (rowInStrip < 1u && pos >= 1) ? ringSlot((pos + 2) % 3) : nullptr;
        const float16_t *p0 = (rowInStrip >= 3u) ? reinterpret_cast<const float16_t*>(apPlane + size_t(localRow - 3u) * 256 + colOff) : nullptr;
        const float16_t *p1 = (rowInStrip >= 2u) ? reinterpret_cast<const float16_t*>(apPlane + size_t(localRow - 2u) * 256 + colOff) : nullptr;
        const float16_t *p2 = (rowInStrip >= 1u) ? reinterpret_cast<const float16_t*>(apPlane + size_t(localRow - 1u) * 256 + colOff) : nullptr;
        float32x4_t vss0 = vZero, vss1 = vZero;
        for (u32 c = 0; c < 128u; c += 16u) {
            auto tap8 = [&](u32 off, float32x4_t &s0, float32x4_t &s1) -> float16x8_t {
                float32x4_t x00 = vZero, x01 = vZero, x10 = vZero, x11 = vZero, x20 = vZero, x21 = vZero;
                if (p0) { float16x8_t h = vld1q_f16(p0 + off); x00 = vcvt_f32_f16(vget_low_f16(h)); x01 = vcvt_f32_f16(vget_high_f16(h)); }
                else if (r0) { x00 = vld1q_f32(r0 + off); x01 = vld1q_f32(r0 + off + 4); }
                if (p1) { float16x8_t h = vld1q_f16(p1 + off); x10 = vcvt_f32_f16(vget_low_f16(h)); x11 = vcvt_f32_f16(vget_high_f16(h)); }
                else if (r1) { x10 = vld1q_f32(r1 + off); x11 = vld1q_f32(r1 + off + 4); }
                if (p2) { float16x8_t h = vld1q_f16(p2 + off); x20 = vcvt_f32_f16(vget_low_f16(h)); x21 = vcvt_f32_f16(vget_high_f16(h)); }
                else if (r2) { x20 = vld1q_f32(r2 + off); x21 = vld1q_f32(r2 + off + 4); }
                float16x8_t h3 = vld1q_f16(srcH + off);
                float32x4_t x30 = vcvt_f32_f16(vget_low_f16(h3)), x31 = vcvt_f32_f16(vget_high_f16(h3));
                if (ringDst) { vst1q_f32(ringDst + off, x30); vst1q_f32(ringDst + off + 4, x31); }
                s0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x00, vld1q_f32(w0 + off)),     x10, vld1q_f32(w1 + off)),     x20, vld1q_f32(w2 + off)),     x30, vld1q_f32(w3 + off));
                s1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x01, vld1q_f32(w0 + off + 4)), x11, vld1q_f32(w1 + off + 4)), x21, vld1q_f32(w2 + off + 4)), x31, vld1q_f32(w3 + off + 4));
                return vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1));
            };
            float32x4_t sA0, sA1, sB0, sB1;
            (void)tap8(c, sA0, sA1); (void)tap8(c + 8, sB0, sB1);
            if (doNorm) {
                float32x4_t sgA0, sgA1, sgB0, sgB1;
                fastSigmoid16_f32(sA0, sA1, sB0, sB1, sgA0, sgA1, sgB0, sgB1);
                float32x4_t vA0 = vmulq_f32(sA0, sgA0), vA1 = vmulq_f32(sA1, sgA1);
                float32x4_t vB0 = vmulq_f32(sB0, sgB0), vB1 = vmulq_f32(sB1, sgB1);
                vst1q_f32(tmpRow + c + 0,  vA0); vst1q_f32(tmpRow + c + 4,  vA1);
                vst1q_f32(tmpRow + c + 8,  vB0); vst1q_f32(tmpRow + c + 12, vB1);
                vss0 = vfmaq_f32(vfmaq_f32(vss0, vA0, vA0), vA1, vA1);
                vss0 = vfmaq_f32(vfmaq_f32(vss0, vB0, vB0), vB1, vB1);
            } else {
                float32x4_t sgA0, sgA1, sgB0, sgB1;
                fastSigmoid16_f32(sA0, sA1, sB0, sB1, sgA0, sgA1, sgB0, sgB1);
                vst1q_f16(outH + c + 0, vcombine_f16(vcvt_f16_f32(vmulq_f32(sA0, sgA0)), vcvt_f16_f32(vmulq_f32(sA1, sgA1))));
                vst1q_f16(outH + c + 8, vcombine_f16(vcvt_f16_f32(vmulq_f32(sB0, sgB0)), vcvt_f16_f32(vmulq_f32(sB1, sgB1))));
            }
        }
        if (doNorm) {
            (void)vss1;
            const float32x4_t vInv = vdupq_n_f32(fastRsqrtF(vaddvq_f32(vss0) + 1.e-6f) * (1.f / qFactor));
            for (u32 c = 0; c < 128u; c += 8u) {
                vst1q_f16(outH + c, vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(tmpRow + c),     vInv)),
                                                 vcvt_f16_f32(vmulq_f32(vld1q_f32(tmpRow + c + 4), vInv))));
            }
        }
    }
    if (validC < CHUNK) std::memset(dstChunkH + size_t(validC) * 128, 0, size_t(CHUNK - validC) * 128 * 2);
}
#endif
