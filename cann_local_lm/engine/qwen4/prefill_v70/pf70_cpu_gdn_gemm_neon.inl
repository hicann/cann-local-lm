// Private modular unit included by pf70_cpu_gdn.h — do not include directly.

#if PF70_HAS_FP16_NEON
// Wave-5 Column-Slab-Major State S [NSLABS(v1), 128(k), 16(v0)] unpack/pack (zero 256B-strided stores!).
template<u32 NSLABS>
inline void unpackStateZnSlabH(const Half *__restrict__ zn, float16_t *__restrict__ sSlab, u32 vbOff = 0u) noexcept {
    uint16_t *dstBase = reinterpret_cast<uint16_t*>(sSlab);
    for (u32 vb = 0; vb < NSLABS; ++vb) {
        uint16_t *slab = dstBase + vb * 2048u;
        for (u32 kb = 0; kb < 8u; ++kb) {
            const uint16_t *blk = reinterpret_cast<const uint16_t*>(zn + (kb * 8u + vbOff + vb) * 256u);
            for (u32 vi0 = 0; vi0 < 16u; vi0 += 4u) {
                for (u32 ki0 = 0; ki0 < 16u; ki0 += 4u) {
                    uint16x4_t r0 = vld1_u16(blk + (vi0 + 0) * 16 + ki0);
                    uint16x4_t r1 = vld1_u16(blk + (vi0 + 1) * 16 + ki0);
                    uint16x4_t r2 = vld1_u16(blk + (vi0 + 2) * 16 + ki0);
                    uint16x4_t r3 = vld1_u16(blk + (vi0 + 3) * 16 + ki0);
                    uint16x4_t t0 = vtrn1_u16(r0, r1), t1 = vtrn2_u16(r0, r1);
                    uint16x4_t t2 = vtrn1_u16(r2, r3), t3 = vtrn2_u16(r2, r3);
                    const u32 kBase = kb * 16u + ki0;
                    vst1_u16(slab + (kBase + 0) * 16u + vi0, vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2))));
                    vst1_u16(slab + (kBase + 1) * 16u + vi0, vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3))));
                    vst1_u16(slab + (kBase + 2) * 16u + vi0, vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2))));
                    vst1_u16(slab + (kBase + 3) * 16u + vi0, vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3))));
                }
            }
        }
    }
}

template<u32 NSLABS>
inline void packStateZnSlabH(const float16_t *__restrict__ sSlab, Half *__restrict__ zn, u32 vbOff = 0u) noexcept {
    const uint16_t *srcBase = reinterpret_cast<const uint16_t*>(sSlab);
    for (u32 vb = 0; vb < NSLABS; ++vb) {
        const uint16_t *slab = srcBase + vb * 2048u;
        for (u32 kb = 0; kb < 8u; ++kb) {
            uint16_t *blk = reinterpret_cast<uint16_t*>(zn + (kb * 8u + vbOff + vb) * 256u);
            for (u32 vi0 = 0; vi0 < 16u; vi0 += 4u) {
                for (u32 ki0 = 0; ki0 < 16u; ki0 += 4u) {
                    const u32 kBase = kb * 16u + ki0;
                    uint16x4_t r0 = vld1_u16(slab + (kBase + 0) * 16u + vi0);
                    uint16x4_t r1 = vld1_u16(slab + (kBase + 1) * 16u + vi0);
                    uint16x4_t r2 = vld1_u16(slab + (kBase + 2) * 16u + vi0);
                    uint16x4_t r3 = vld1_u16(slab + (kBase + 3) * 16u + vi0);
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

// Wave-5 Outer-Product 8x16 KK = K*KhT and QK = Q*KhT (5.33 FMAs/load, ZERO horizontal vaddvq_f32!).
// Uses 4-quarter FP32 accumulation (32 FP16 FMAs per FP32 flush) to match 8-lane tree precision (a8_cos >= 0.99998!).
// Requires transposeKh_f16<CHUNK>(K, KhT, count) to have already run (reuses KhT needed for updateState!).
template<u32 CHUNK>
inline void computeKkQkT_f16(const float16_t *__restrict__ Q, const float16_t *__restrict__ K,
                             const float16_t *__restrict__ KhT,
                             float *__restrict__ KK, float *__restrict__ QK, u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vSc = vdupq_n_f32(0.015625f);
    auto run8x16 = [&](const float16_t *__restrict__ A, float *__restrict__ Out, u32 i0, u32 j0, u32 dStep) {
        const float16_t *a0 = A + (i0 + 0) * 128, *a1 = A + (i0 + 1) * 128;
        const float16_t *a2 = A + (i0 + 2) * 128, *a3 = A + (i0 + 3) * 128;
        const float16_t *a4 = A + (i0 + 4) * 128, *a5 = A + (i0 + 5) * 128;
        const float16_t *a6 = A + (i0 + 6) * 128, *a7 = A + (i0 + 7) * 128;
        for (u32 dq = 0; dq < 128u; dq += dStep) {
            float16x8_t c00 = z, c01 = z, c10 = z, c11 = z, c20 = z, c21 = z, c30 = z, c31 = z;
            float16x8_t c40 = z, c41 = z, c50 = z, c51 = z, c60 = z, c61 = z, c70 = z, c71 = z;
            for (u32 d = dq; d < dq + dStep; d += 8u) {
                float16x8_t va0 = vld1q_f16(a0 + d), va1 = vld1q_f16(a1 + d);
                float16x8_t va2 = vld1q_f16(a2 + d), va3 = vld1q_f16(a3 + d);
                float16x8_t va4 = vld1q_f16(a4 + d), va5 = vld1q_f16(a5 + d);
                float16x8_t va6 = vld1q_f16(a6 + d), va7 = vld1q_f16(a7 + d);
#define STEP_KK8(L) do { \
                    const float16_t *bk = KhT + (d + (L)) * CHUNK + j0; \
                    float16x8_t b0 = vld1q_f16(bk + 0), b1 = vld1q_f16(bk + 8); \
                    c00 = vfmaq_laneq_f16(c00, b0, va0, L); c01 = vfmaq_laneq_f16(c01, b1, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b0, va1, L); c11 = vfmaq_laneq_f16(c11, b1, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b0, va2, L); c21 = vfmaq_laneq_f16(c21, b1, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b0, va3, L); c31 = vfmaq_laneq_f16(c31, b1, va3, L); \
                    c40 = vfmaq_laneq_f16(c40, b0, va4, L); c41 = vfmaq_laneq_f16(c41, b1, va4, L); \
                    c50 = vfmaq_laneq_f16(c50, b0, va5, L); c51 = vfmaq_laneq_f16(c51, b1, va5, L); \
                    c60 = vfmaq_laneq_f16(c60, b0, va6, L); c61 = vfmaq_laneq_f16(c61, b1, va6, L); \
                    c70 = vfmaq_laneq_f16(c70, b0, va7, L); c71 = vfmaq_laneq_f16(c71, b1, va7, L); \
                } while (0)
                STEP_KK8(0); STEP_KK8(1); STEP_KK8(2); STEP_KK8(3);
                STEP_KK8(4); STEP_KK8(5); STEP_KK8(6); STEP_KK8(7);
#undef STEP_KK8
            }
            if (dq == 0u) {
#define ST_KK8_INIT(R, u0, u1) do { \
                float *dst = Out + (i0 + (R)) * CHUNK + j0; \
                vst1q_f32(dst + 0,  vmulq_f32(vcvt_f32_f16(vget_low_f16(u0)),  vSc)); \
                vst1q_f32(dst + 4,  vmulq_f32(vcvt_f32_f16(vget_high_f16(u0)), vSc)); \
                vst1q_f32(dst + 8,  vmulq_f32(vcvt_f32_f16(vget_low_f16(u1)),  vSc)); \
                vst1q_f32(dst + 12, vmulq_f32(vcvt_f32_f16(vget_high_f16(u1)), vSc)); \
            } while (0)
                ST_KK8_INIT(0, c00, c01); ST_KK8_INIT(1, c10, c11); ST_KK8_INIT(2, c20, c21); ST_KK8_INIT(3, c30, c31);
                ST_KK8_INIT(4, c40, c41); ST_KK8_INIT(5, c50, c51); ST_KK8_INIT(6, c60, c61); ST_KK8_INIT(7, c70, c71);
#undef ST_KK8_INIT
            } else {
#define ST_KK8_ACC(R, u0, u1) do { \
                float *dst = Out + (i0 + (R)) * CHUNK + j0; \
                vst1q_f32(dst + 0,  vfmaq_f32(vld1q_f32(dst + 0),  vcvt_f32_f16(vget_low_f16(u0)),  vSc)); \
                vst1q_f32(dst + 4,  vfmaq_f32(vld1q_f32(dst + 4),  vcvt_f32_f16(vget_high_f16(u0)), vSc)); \
                vst1q_f32(dst + 8,  vfmaq_f32(vld1q_f32(dst + 8),  vcvt_f32_f16(vget_low_f16(u1)),  vSc)); \
                vst1q_f32(dst + 12, vfmaq_f32(vld1q_f32(dst + 12), vcvt_f32_f16(vget_high_f16(u1)), vSc)); \
            } while (0)
                ST_KK8_ACC(0, c00, c01); ST_KK8_ACC(1, c10, c11); ST_KK8_ACC(2, c20, c21); ST_KK8_ACC(3, c30, c31);
                ST_KK8_ACC(4, c40, c41); ST_KK8_ACC(5, c50, c51); ST_KK8_ACC(6, c60, c61); ST_KK8_ACC(7, c70, c71);
#undef ST_KK8_ACC
            }
        }
    };
    u32 i0 = 0;
    for (; i0 + 8u <= count; i0 += 8u) {
        for (u32 j0 = 0; j0 <= i0; j0 += 16u) {
            run8x16(K, KK, i0, j0, 64u);
            run8x16(Q, QK, i0, j0, 16u);
        }
    }
    for (u32 i = i0; i < count; ++i) {
        const float16_t *ki = K + i * 128, *qi = Q + i * 128;
        for (u32 j0 = 0; j0 <= i; j0 += 16u) {
            float32x4_t fk0 = vdupq_n_f32(0.f), fk1 = fk0, fk2 = fk0, fk3 = fk0;
            float32x4_t fq0 = fk0, fq1 = fk0, fq2 = fk0, fq3 = fk0;
            for (u32 dq = 0; dq < 128u; dq += 32u) {
                float16x8_t k0 = z, k1 = z, q0 = z, q1 = z;
                for (u32 d = dq; d < dq + 32u; d += 8u) {
                    float16x8_t vk = vld1q_f16(ki + d), vq = vld1q_f16(qi + d);
#define STEP_KK1(L) do { \
                        const float16_t *bk = KhT + (d + (L)) * CHUNK + j0; \
                        float16x8_t b0 = vld1q_f16(bk + 0), b1 = vld1q_f16(bk + 8); \
                        k0 = vfmaq_laneq_f16(k0, b0, vk, L); k1 = vfmaq_laneq_f16(k1, b1, vk, L); \
                        q0 = vfmaq_laneq_f16(q0, b0, vq, L); q1 = vfmaq_laneq_f16(q1, b1, vq, L); \
                    } while (0)
                    STEP_KK1(0); STEP_KK1(1); STEP_KK1(2); STEP_KK1(3);
                    STEP_KK1(4); STEP_KK1(5); STEP_KK1(6); STEP_KK1(7);
#undef STEP_KK1
                }
                fk0 = vfmaq_f32(fk0, vcvt_f32_f16(vget_low_f16(k0)),  vSc);
                fk1 = vfmaq_f32(fk1, vcvt_f32_f16(vget_high_f16(k0)), vSc);
                fk2 = vfmaq_f32(fk2, vcvt_f32_f16(vget_low_f16(k1)),  vSc);
                fk3 = vfmaq_f32(fk3, vcvt_f32_f16(vget_high_f16(k1)), vSc);
                fq0 = vfmaq_f32(fq0, vcvt_f32_f16(vget_low_f16(q0)),  vSc);
                fq1 = vfmaq_f32(fq1, vcvt_f32_f16(vget_high_f16(q0)), vSc);
                fq2 = vfmaq_f32(fq2, vcvt_f32_f16(vget_low_f16(q1)),  vSc);
                fq3 = vfmaq_f32(fq3, vcvt_f32_f16(vget_high_f16(q1)), vSc);
            }
            float *dk = KK + i * CHUNK + j0, *dqP = QK + i * CHUNK + j0;
            vst1q_f32(dk + 0, fk0); vst1q_f32(dk + 4, fk1); vst1q_f32(dk + 8, fk2); vst1q_f32(dk + 12, fk3);
            vst1q_f32(dqP + 0, fq0); vst1q_f32(dqP + 4, fq1); vst1q_f32(dqP + 8, fq2); vst1q_f32(dqP + 12, fq3);
        }
    }
}

// Fast FP16 ZN [8(k1), 8(v1), 16(v0), 16(k0)] -> FP16 ND [128, 128] (32 KiB L1D-hot!)
inline void unpackStateZnH(const Half *__restrict__ zn, float16_t *__restrict__ s) noexcept {
    for (u32 kb = 0; kb < 8; ++kb) {
        for (u32 vb = 0; vb < 8; ++vb) {
            const uint16_t *blk = reinterpret_cast<const uint16_t*>(zn + (kb * 8 + vb) * 256);
            for (u32 vi0 = 0; vi0 < 16; vi0 += 4) {
                for (u32 ki0 = 0; ki0 < 16; ki0 += 4) {
                    uint16x4_t r0 = vld1_u16(blk + (vi0 + 0) * 16 + ki0);
                    uint16x4_t r1 = vld1_u16(blk + (vi0 + 1) * 16 + ki0);
                    uint16x4_t r2 = vld1_u16(blk + (vi0 + 2) * 16 + ki0);
                    uint16x4_t r3 = vld1_u16(blk + (vi0 + 3) * 16 + ki0);
                    uint16x4_t t0 = vtrn1_u16(r0, r1), t1 = vtrn2_u16(r0, r1);
                    uint16x4_t t2 = vtrn1_u16(r2, r3), t3 = vtrn2_u16(r2, r3);
                    uint16x4_t c0 = vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2)));
                    uint16x4_t c1 = vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3)));
                    uint16x4_t c2 = vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2)));
                    uint16x4_t c3 = vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3)));
                    u32 kBase = kb * 16 + ki0, vBase = vb * 16 + vi0;
                    uint16_t *dst = reinterpret_cast<uint16_t*>(s);
                    vst1_u16(dst + (kBase + 0) * 128 + vBase, c0);
                    vst1_u16(dst + (kBase + 1) * 128 + vBase, c1);
                    vst1_u16(dst + (kBase + 2) * 128 + vBase, c2);
                    vst1_u16(dst + (kBase + 3) * 128 + vBase, c3);
                }
            }
        }
    }
}

// Fast FP16 ND [128, 128] -> FP16 ZN [8(k1), 8(v1), 16(v0), 16(k0)]
inline void packStateZnH(const float16_t *__restrict__ s, Half *__restrict__ zn) noexcept {
    const uint16_t *src = reinterpret_cast<const uint16_t*>(s);
    for (u32 kb = 0; kb < 8; ++kb) {
        for (u32 vb = 0; vb < 8; ++vb) {
            uint16_t *blk = reinterpret_cast<uint16_t*>(zn + (kb * 8 + vb) * 256);
            for (u32 vi0 = 0; vi0 < 16; vi0 += 4) {
                for (u32 ki0 = 0; ki0 < 16; ki0 += 4) {
                    u32 kBase = kb * 16 + ki0, vBase = vb * 16 + vi0;
                    uint16x4_t r0 = vld1_u16(src + (kBase + 0) * 128 + vBase);
                    uint16x4_t r1 = vld1_u16(src + (kBase + 1) * 128 + vBase);
                    uint16x4_t r2 = vld1_u16(src + (kBase + 2) * 128 + vBase);
                    uint16x4_t r3 = vld1_u16(src + (kBase + 3) * 128 + vBase);
                    uint16x4_t t0 = vtrn1_u16(r0, r1), t1 = vtrn2_u16(r0, r1);
                    uint16x4_t t2 = vtrn1_u16(r2, r3), t3 = vtrn2_u16(r2, r3);
                    uint16x4_t c0 = vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2)));
                    uint16x4_t c1 = vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3)));
                    uint16x4_t c2 = vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2)));
                    uint16x4_t c3 = vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3)));
                    vst1_u16(blk + (vi0 + 0) * 16 + ki0, c0);
                    vst1_u16(blk + (vi0 + 1) * 16 + ki0, c1);
                    vst1_u16(blk + (vi0 + 2) * 16 + ki0, c2);
                    vst1_u16(blk + (vi0 + 3) * 16 + ki0, c3);
                }
            }
        }
    }
}

// Compute strict-lower KK[CHUNK,CHUNK] = K * K^T and lower QK[CHUNK,CHUNK] = Q * K^T (D=128) in FP16 NEON!
// 2x4 row/col register blocking cuts K loads by 2x vs 1x4 (16 FP16 accumulators, zero spills).
template<u32 CHUNK>
inline void computeKkQk_f16(const float16_t *__restrict__ Q, const float16_t *__restrict__ K,
                            float *__restrict__ KK, float *__restrict__ QK, u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    u32 i = 0;
    for (; i + 2 <= count; i += 2) {
        const float16_t *qi0 = Q + (i + 0) * 128, *qi1 = Q + (i + 1) * 128;
        const float16_t *ki0 = K + (i + 0) * 128, *ki1 = K + (i + 1) * 128;
        float *kk0 = KK + (i + 0) * CHUNK, *kk1 = KK + (i + 1) * CHUNK;
        float *qk0 = QK + (i + 0) * CHUNK, *qk1 = QK + (i + 1) * CHUNK;
        u32 j = 0;
        for (; j + 4 <= i; j += 4) {
            const float16_t *k0 = K + (j + 0) * 128, *k1 = K + (j + 1) * 128;
            const float16_t *k2 = K + (j + 2) * 128, *k3 = K + (j + 3) * 128;
            float16x8_t a_k0 = z, a_k1 = z, a_k2 = z, a_k3 = z;
            float16x8_t b_k0 = z, b_k1 = z, b_k2 = z, b_k3 = z;
            float16x8_t a_q0 = z, a_q1 = z, a_q2 = z, a_q3 = z;
            float16x8_t b_q0 = z, b_q1 = z, b_q2 = z, b_q3 = z;
            for (u32 d = 0; d < 128; d += 8) {
                float16x8_t vk0 = vld1q_f16(k0 + d), vk1 = vld1q_f16(k1 + d);
                float16x8_t vk2 = vld1q_f16(k2 + d), vk3 = vld1q_f16(k3 + d);
                float16x8_t vki0 = vld1q_f16(ki0 + d), vki1 = vld1q_f16(ki1 + d);
                a_k0 = vfmaq_f16(a_k0, vki0, vk0); a_k1 = vfmaq_f16(a_k1, vki0, vk1);
                a_k2 = vfmaq_f16(a_k2, vki0, vk2); a_k3 = vfmaq_f16(a_k3, vki0, vk3);
                b_k0 = vfmaq_f16(b_k0, vki1, vk0); b_k1 = vfmaq_f16(b_k1, vki1, vk1);
                b_k2 = vfmaq_f16(b_k2, vki1, vk2); b_k3 = vfmaq_f16(b_k3, vki1, vk3);
                float16x8_t vqi0 = vld1q_f16(qi0 + d), vqi1 = vld1q_f16(qi1 + d);
                a_q0 = vfmaq_f16(a_q0, vqi0, vk0); a_q1 = vfmaq_f16(a_q1, vqi0, vk1);
                a_q2 = vfmaq_f16(a_q2, vqi0, vk2); a_q3 = vfmaq_f16(a_q3, vqi0, vk3);
                b_q0 = vfmaq_f16(b_q0, vqi1, vk0); b_q1 = vfmaq_f16(b_q1, vqi1, vk1);
                b_q2 = vfmaq_f16(b_q2, vqi1, vk2); b_q3 = vfmaq_f16(b_q3, vqi1, vk3);
            }
            auto hsum = [](float16x8_t v) noexcept -> float {
                return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v)))) * 0.015625f;
            };
            kk0[j + 0] = hsum(a_k0); kk0[j + 1] = hsum(a_k1); kk0[j + 2] = hsum(a_k2); kk0[j + 3] = hsum(a_k3);
            kk1[j + 0] = hsum(b_k0); kk1[j + 1] = hsum(b_k1); kk1[j + 2] = hsum(b_k2); kk1[j + 3] = hsum(b_k3);
            qk0[j + 0] = hsum(a_q0); qk0[j + 1] = hsum(a_q1); qk0[j + 2] = hsum(a_q2); qk0[j + 3] = hsum(a_q3);
            qk1[j + 0] = hsum(b_q0); qk1[j + 1] = hsum(b_q1); qk1[j + 2] = hsum(b_q2); qk1[j + 3] = hsum(b_q3);
        }
        for (; j <= i + 1; ++j) {
            const float16_t *kj = K + j * 128;
            float16x8_t ak = z, bk = z, aq = z, bq = z;
            for (u32 d = 0; d < 128; d += 8) {
                float16x8_t vkj = vld1q_f16(kj + d);
                if (j < i) ak = vfmaq_f16(ak, vld1q_f16(ki0 + d), vkj);
                if (j <= i) {
                    aq = vfmaq_f16(aq, vld1q_f16(qi0 + d), vkj);
                    bk = vfmaq_f16(bk, vld1q_f16(ki1 + d), vkj);
                }
                bq = vfmaq_f16(bq, vld1q_f16(qi1 + d), vkj);
            }
            auto hsum = [](float16x8_t v) noexcept -> float {
                return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v)))) * 0.015625f;
            };
            if (j < i) kk0[j] = hsum(ak);
            if (j <= i) { qk0[j] = hsum(aq); kk1[j] = hsum(bk); }
            qk1[j] = hsum(bq);
        }
    }
    for (; i < count; ++i) {
        const float16_t *qi = Q + i * 128, *ki = K + i * 128;
        float *kkRow = KK + i * CHUNK, *qkRow = QK + i * CHUNK;
        for (u32 j = 0; j <= i; ++j) {
            const float16_t *kj = K + j * 128;
            float16x8_t sk = z, sq = z;
            for (u32 d = 0; d < 128; d += 8) {
                float16x8_t vkj = vld1q_f16(kj + d);
                if (j < i) sk = vfmaq_f16(sk, vld1q_f16(ki + d), vkj);
                sq = vfmaq_f16(sq, vld1q_f16(qi + d), vkj);
            }
            if (j < i) kkRow[j] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(sk)), vcvt_f32_f16(vget_high_f16(sk)))) * 0.015625f;
            qkRow[j] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(sq)), vcvt_f32_f16(vget_high_f16(sq)))) * 0.015625f;
        }
    }
}

inline void computeKkQk64_f16(const float16_t *__restrict__ Q, const float16_t *__restrict__ K,
                              float *__restrict__ KK, float *__restrict__ QK, u32 count) noexcept {
    computeKkQk_f16<64u>(Q, K, KK, QK, count);
}

inline float scaleToHalf(const float *__restrict__ src, float16_t *__restrict__ dst, u32 n) noexcept {
    float32x4_t vm0 = vdupq_n_f32(1.e-6f), vm1 = vm0, vm2 = vm0, vm3 = vm0;
    for (u32 i = 0; i < n; i += 16) {
        vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(src + i + 0)));
        vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(src + i + 4)));
        vm2 = vmaxq_f32(vm2, vabsq_f32(vld1q_f32(src + i + 8)));
        vm3 = vmaxq_f32(vm3, vabsq_f32(vld1q_f32(src + i + 12)));
    }
    float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
    float sc = peak * (1.f / 16.f);
    float32x4_t inv = vdupq_n_f32(1.f / sc);
    for (u32 i = 0; i < n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(src + i + 0), inv));
        float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(src + i + 4), inv));
        vst1q_f16(dst + i, vcombine_f16(lo, hi));
    }
    return sc;
}

inline float scaleLowerToHalf(const float *__restrict__ src, float16_t *__restrict__ dst, u32 count) noexcept {
    float32x4_t vm = vdupq_n_f32(1.e-6f);
    for (u32 i = 0; i < count; ++i) {
        const float *row = src + i * 64;
        const u32 n4 = (i + 4) & ~3u;
        for (u32 j = 0; j < n4; j += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(row + j)));
    }
    float peak = vmaxvq_f32(vm);
    float sc = peak * (1.f / 16.f);
    float32x4_t inv = vdupq_n_f32(1.f / sc);
    for (u32 i = 0; i < count; ++i) {
        const float *row = src + i * 64;
        float16_t *drow = dst + i * 64;
        const u32 n8 = (i + 8) & ~7u;
        for (u32 j = 0; j < n8; j += 8) {
            float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(row + j + 0), inv));
            float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(row + j + 4), inv));
            vst1q_f16(drow + j, vcombine_f16(lo, hi));
        }
    }
    return sc;
}

// Rescale FP16 S_raw [128,128] -> hS only if peak > 16.0 (otherwise zero-copy sc=1.0!).
inline float prepareStateHalf(const float16_t *__restrict__ sRaw, float16_t *__restrict__ hS,
                              float peakS, const float16_t *&outPtr) noexcept {
    if (peakS <= 16.f) {
        outPtr = sRaw;
        return 1.f;
    }
    float sc = peakS * (1.f / 16.f);
    float16x8_t vInv = vdupq_n_f16(float16_t(1.f / sc));
    for (u32 i = 0; i < 128 * 128; i += 16) {
        vst1q_f16(hS + i + 0, vmulq_f16(vld1q_f16(sRaw + i + 0), vInv));
        vst1q_f16(hS + i + 8, vmulq_f16(vld1q_f16(sRaw + i + 8), vInv));
    }
    outPtr = hS;
    return sc;
}

// Ultra-fast ARMv8.2-A FP16 NEON 4x32 register-blocked GEMM (vfmaq_laneq_f16 = 8 FP16 FMAs/op!):
// C_f32[M, 128] = combinedScale * (A_h[M, 128] * B_h[128, 128])
inline void gemmMx128x128_f16(const float16_t *__restrict__ A, const float16_t *__restrict__ B,
                              float *__restrict__ C, u32 M, float combinedScale) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vSc = vdupq_n_f32(combinedScale);
    u32 i = 0;
    for (; i + 4 <= M; i += 4) {
        const float16_t *a0 = A + (i + 0) * 128;
        const float16_t *a1 = A + (i + 1) * 128;
        const float16_t *a2 = A + (i + 2) * 128;
        const float16_t *a3 = A + (i + 3) * 128;
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va0 = vld1q_f16(a0 + k);
                float16x8_t va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k);
                float16x8_t va3 = vld1q_f16(a3 + k);
#define STEP_K(L) do { \
                    const float16_t *bk = B + (k + (L)) * 128 + n; \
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
                STEP_K(0); STEP_K(1); STEP_K(2); STEP_K(3);
                STEP_K(4); STEP_K(5); STEP_K(6); STEP_K(7);
#undef STEP_K
            }
#define STORE_ROW(R, v0, v1, v2, v3) do { \
                float *dst = C + (i + (R)) * 128 + n; \
                vst1q_f32(dst + 0,  vmulq_f32(vcvt_f32_f16(vget_low_f16(v0)),  vSc)); \
                vst1q_f32(dst + 4,  vmulq_f32(vcvt_f32_f16(vget_high_f16(v0)), vSc)); \
                vst1q_f32(dst + 8,  vmulq_f32(vcvt_f32_f16(vget_low_f16(v1)),  vSc)); \
                vst1q_f32(dst + 12, vmulq_f32(vcvt_f32_f16(vget_high_f16(v1)), vSc)); \
                vst1q_f32(dst + 16, vmulq_f32(vcvt_f32_f16(vget_low_f16(v2)),  vSc)); \
                vst1q_f32(dst + 20, vmulq_f32(vcvt_f32_f16(vget_high_f16(v2)), vSc)); \
                vst1q_f32(dst + 24, vmulq_f32(vcvt_f32_f16(vget_low_f16(v3)),  vSc)); \
                vst1q_f32(dst + 28, vmulq_f32(vcvt_f32_f16(vget_high_f16(v3)), vSc)); \
            } while (0)
            STORE_ROW(0, c00, c01, c02, c03);
            STORE_ROW(1, c10, c11, c12, c13);
            STORE_ROW(2, c20, c21, c22, c23);
            STORE_ROW(3, c30, c31, c32, c33);
#undef STORE_ROW
        }
    }
    for (; i < M; ++i) {
        const float16_t *ai = A + i * 128;
        float *ci = C + i * 128;
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t c0 = z, c1 = z, c2 = z, c3 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_K1(L) do { \
                    const float16_t *bk = B + (k + (L)) * 128 + n; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(bk + 0),  va, L); \
                    c1 = vfmaq_laneq_f16(c1, vld1q_f16(bk + 8),  va, L); \
                    c2 = vfmaq_laneq_f16(c2, vld1q_f16(bk + 16), va, L); \
                    c3 = vfmaq_laneq_f16(c3, vld1q_f16(bk + 24), va, L); \
                } while (0)
                STEP_K1(0); STEP_K1(1); STEP_K1(2); STEP_K1(3);
                STEP_K1(4); STEP_K1(5); STEP_K1(6); STEP_K1(7);
#undef STEP_K1
            }
            vst1q_f32(ci + n + 0,  vmulq_f32(vcvt_f32_f16(vget_low_f16(c0)),  vSc));
            vst1q_f32(ci + n + 4,  vmulq_f32(vcvt_f32_f16(vget_high_f16(c0)), vSc));
            vst1q_f32(ci + n + 8,  vmulq_f32(vcvt_f32_f16(vget_low_f16(c1)),  vSc));
            vst1q_f32(ci + n + 12, vmulq_f32(vcvt_f32_f16(vget_high_f16(c1)), vSc));
            vst1q_f32(ci + n + 16, vmulq_f32(vcvt_f32_f16(vget_low_f16(c2)),  vSc));
            vst1q_f32(ci + n + 20, vmulq_f32(vcvt_f32_f16(vget_high_f16(c2)), vSc));
            vst1q_f32(ci + n + 24, vmulq_f32(vcvt_f32_f16(vget_low_f16(c3)),  vSc));
            vst1q_f32(ci + n + 28, vmulq_f32(vcvt_f32_f16(vget_high_f16(c3)), vSc));
        }
    }
}

// Wave-3 Paired16 N=256 FP16 NEON 4x(16+16) register-blocked GEMM:
// Computes C0[M,128] = sc0 * (A[M,128] * B0[128,128]) AND C1[M,128] = sc1 * (A[M,128] * B1[128,128])
// in a single pass over A (2x A-register reuse, 24 NEON regs -> zero register spills!).
inline void gemmMx128x256_f16(const float16_t *__restrict__ A,
                              const float16_t *__restrict__ B0, const float16_t *__restrict__ B1,
                              float *__restrict__ C0, float *__restrict__ C1,
                              u32 M, float sc0, float sc1) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vSc0 = vdupq_n_f32(sc0), vSc1 = vdupq_n_f32(sc1);
    u32 i = 0;
    for (; i + 4 <= M; i += 4) {
        const float16_t *a0 = A + (i + 0) * 128;
        const float16_t *a1 = A + (i + 1) * 128;
        const float16_t *a2 = A + (i + 2) * 128;
        const float16_t *a3 = A + (i + 3) * 128;
        for (u32 n = 0; n < 128; n += 16) {
            float16x8_t c00 = z, c01 = z, d00 = z, d01 = z;
            float16x8_t c10 = z, c11 = z, d10 = z, d11 = z;
            float16x8_t c20 = z, c21 = z, d20 = z, d21 = z;
            float16x8_t c30 = z, c31 = z, d30 = z, d31 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va0 = vld1q_f16(a0 + k);
                float16x8_t va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k);
                float16x8_t va3 = vld1q_f16(a3 + k);
#define STEP_K256(L) do { \
                    const float16_t *b0k = B0 + (k + (L)) * 128 + n; \
                    const float16_t *b1k = B1 + (k + (L)) * 128 + n; \
                    float16x8_t b00 = vld1q_f16(b0k + 0), b01 = vld1q_f16(b0k + 8); \
                    float16x8_t b10 = vld1q_f16(b1k + 0), b11 = vld1q_f16(b1k + 8); \
                    c00 = vfmaq_laneq_f16(c00, b00, va0, L); c01 = vfmaq_laneq_f16(c01, b01, va0, L); \
                    d00 = vfmaq_laneq_f16(d00, b10, va0, L); d01 = vfmaq_laneq_f16(d01, b11, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b00, va1, L); c11 = vfmaq_laneq_f16(c11, b01, va1, L); \
                    d10 = vfmaq_laneq_f16(d10, b10, va1, L); d11 = vfmaq_laneq_f16(d11, b11, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b00, va2, L); c21 = vfmaq_laneq_f16(c21, b01, va2, L); \
                    d20 = vfmaq_laneq_f16(d20, b10, va2, L); d21 = vfmaq_laneq_f16(d21, b11, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b00, va3, L); c31 = vfmaq_laneq_f16(c31, b01, va3, L); \
                    d30 = vfmaq_laneq_f16(d30, b10, va3, L); d31 = vfmaq_laneq_f16(d31, b11, va3, L); \
                } while (0)
                STEP_K256(0); STEP_K256(1); STEP_K256(2); STEP_K256(3);
                STEP_K256(4); STEP_K256(5); STEP_K256(6); STEP_K256(7);
#undef STEP_K256
            }
#define STORE_ROW256(R, p0, p1, q0, q1) do { \
                float *dst0 = C0 + (i + (R)) * 128 + n; \
                float *dst1 = C1 + (i + (R)) * 128 + n; \
                vst1q_f32(dst0 + 0,  vmulq_f32(vcvt_f32_f16(vget_low_f16(p0)),  vSc0)); \
                vst1q_f32(dst0 + 4,  vmulq_f32(vcvt_f32_f16(vget_high_f16(p0)), vSc0)); \
                vst1q_f32(dst0 + 8,  vmulq_f32(vcvt_f32_f16(vget_low_f16(p1)),  vSc0)); \
                vst1q_f32(dst0 + 12, vmulq_f32(vcvt_f32_f16(vget_high_f16(p1)), vSc0)); \
                vst1q_f32(dst1 + 0,  vmulq_f32(vcvt_f32_f16(vget_low_f16(q0)),  vSc1)); \
                vst1q_f32(dst1 + 4,  vmulq_f32(vcvt_f32_f16(vget_high_f16(q0)), vSc1)); \
                vst1q_f32(dst1 + 8,  vmulq_f32(vcvt_f32_f16(vget_low_f16(q1)),  vSc1)); \
                vst1q_f32(dst1 + 12, vmulq_f32(vcvt_f32_f16(vget_high_f16(q1)), vSc1)); \
            } while (0)
            STORE_ROW256(0, c00, c01, d00, d01);
            STORE_ROW256(1, c10, c11, d10, d11);
            STORE_ROW256(2, c20, c21, d20, d21);
            STORE_ROW256(3, c30, c31, d30, d31);
#undef STORE_ROW256
        }
    }
    if (i < M) {
        gemmMx128x128_f16(A + i * 128, B0, C0 + i * 128, M - i, sc0);
        gemmMx128x128_f16(A + i * 128, B1, C1 + i * 128, M - i, sc1);
    }
}

// Wave-3 Paired16 N=256 FP16 NEON state update: updates BOTH S0 and S1 in one pass over K!
inline void updateState128x256_f16H(float16_t *__restrict__ S0, float16_t *__restrict__ S1,
                                    float dLast0, float dLast1,
                                    const float16_t *__restrict__ K,
                                    const float16_t *__restrict__ W0, const float16_t *__restrict__ W1,
                                    u32 count, float sc0, float sc1,
                                    float &peakS0, float &peakS1) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vd0 = vdupq_n_f32(dLast0), vd1 = vdupq_n_f32(dLast1);
    const float32x4_t vSc0 = vdupq_n_f32(sc0), vSc1 = vdupq_n_f32(sc1);
    float32x4_t vPeak0 = vdupq_n_f32(1.e-6f), vPeak1 = vdupq_n_f32(1.e-6f);
    for (u32 k = 0; k < 128; k += 4) {
        for (u32 n = 0; n < 128; n += 16) {
            float16x8_t a00 = z, a01 = z, b00 = z, b01 = z;
            float16x8_t a10 = z, a11 = z, b10 = z, b11 = z;
            float16x8_t a20 = z, a21 = z, b20 = z, b21 = z;
            float16x8_t a30 = z, a31 = z, b30 = z, b31 = z;
            for (u32 t = 0; t < count; ++t) {
                const float16_t *w0t = W0 + t * 128 + n;
                const float16_t *w1t = W1 + t * 128 + n;
                float16x8_t w00 = vld1q_f16(w0t + 0), w01 = vld1q_f16(w0t + 8);
                float16x8_t w10 = vld1q_f16(w1t + 0), w11 = vld1q_f16(w1t + 8);
                float16x4_t vk = vld1_f16(K + t * 128 + k);
                a00 = vfmaq_lane_f16(a00, w00, vk, 0); a01 = vfmaq_lane_f16(a01, w01, vk, 0);
                b00 = vfmaq_lane_f16(b00, w10, vk, 0); b01 = vfmaq_lane_f16(b01, w11, vk, 0);
                a10 = vfmaq_lane_f16(a10, w00, vk, 1); a11 = vfmaq_lane_f16(a11, w01, vk, 1);
                b10 = vfmaq_lane_f16(b10, w10, vk, 1); b11 = vfmaq_lane_f16(b11, w11, vk, 1);
                a20 = vfmaq_lane_f16(a20, w00, vk, 2); a21 = vfmaq_lane_f16(a21, w01, vk, 2);
                b20 = vfmaq_lane_f16(b20, w10, vk, 2); b21 = vfmaq_lane_f16(b21, w11, vk, 2);
                a30 = vfmaq_lane_f16(a30, w00, vk, 3); a31 = vfmaq_lane_f16(a31, w01, vk, 3);
                b30 = vfmaq_lane_f16(b30, w10, vk, 3); b31 = vfmaq_lane_f16(b31, w11, vk, 3);
            }
#define UPD_PAIR8(R, u0, u1, v0, v1) do { \
                float16_t *sr0 = S0 + (k + (R)) * 128 + n; \
                float16_t *sr1 = S1 + (k + (R)) * 128 + n; \
                auto upd8 = [](float16_t *sr, u32 off, float16x8_t u, float32x4_t vd, float32x4_t vSc, float32x4_t &vPk) { \
                    float16x8_t cur = vld1q_f16(sr + off); \
                    float32x4_t lo = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(cur)), vd), vcvt_f32_f16(vget_low_f16(u)), vSc); \
                    float32x4_t hi = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(cur)), vd), vcvt_f32_f16(vget_high_f16(u)), vSc); \
                    vPk = vmaxq_f32(vPk, vmaxq_f32(vabsq_f32(lo), vabsq_f32(hi))); \
                    vst1q_f16(sr + off, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi))); \
                }; \
                upd8(sr0, 0, u0, vd0, vSc0, vPeak0); upd8(sr0, 8, u1, vd0, vSc0, vPeak0); \
                upd8(sr1, 0, v0, vd1, vSc1, vPeak1); upd8(sr1, 8, v1, vd1, vSc1, vPeak1); \
            } while (0)
            UPD_PAIR8(0, a00, a01, b00, b01);
            UPD_PAIR8(1, a10, a11, b10, b11);
            UPD_PAIR8(2, a20, a21, b20, b21);
            UPD_PAIR8(3, a30, a31, b30, b31);
#undef UPD_PAIR8
        }
    }
    peakS0 = vmaxvq_f32(vPeak0);
    peakS1 = vmaxvq_f32(vPeak1);
}

// Fused ARMv8.2-A FP16 NEON 4x32 GEMM + Epilogue:
// Computes WS = scWS * (A_h * B_h), Eff = U - WS, Weighted = tail * Eff, and tracks dual peaks (vmE, vmW)
// directly in registers -> ZERO 32 KiB FP32 WS buffer write/read!
inline void gemmSubUAndWeight_f16(const float16_t *__restrict__ A, const float16_t *__restrict__ B,
                                  const float *U, const float *__restrict__ tail,
                                  float *__restrict__ Eff, float *Weighted,
                                  u32 M, float scWS, float &outPeakE, float &outPeakW) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vSc = vdupq_n_f32(scWS);
    float32x4_t vmE = vdupq_n_f32(1.e-6f), vmW = vdupq_n_f32(1.e-6f);
    auto epilogueRow = [&](u32 r, u32 n, float16x8_t p0, float16x8_t p1, float16x8_t p2, float16x8_t p3) {
        const float *ur = U + r * 128 + n;
        float *er = Eff + r * 128 + n, *wr = Weighted + r * 128 + n;
        const float32x4_t vtt = vdupq_n_f32(tail[r]);
        auto do8 = [&](u32 off, float16x8_t pv) {
            float32x4_t d0 = vfmsq_f32(vld1q_f32(ur + off + 0), vcvt_f32_f16(vget_low_f16(pv)),  vSc);
            float32x4_t d1 = vfmsq_f32(vld1q_f32(ur + off + 4), vcvt_f32_f16(vget_high_f16(pv)), vSc);
            float32x4_t w0 = vmulq_f32(vtt, d0), w1 = vmulq_f32(vtt, d1);
            vmE = vmaxq_f32(vmE, vmaxq_f32(vabsq_f32(d0), vabsq_f32(d1)));
            vmW = vmaxq_f32(vmW, vmaxq_f32(vabsq_f32(w0), vabsq_f32(w1)));
            vst1q_f32(er + off + 0, d0); vst1q_f32(er + off + 4, d1);
            vst1q_f32(wr + off + 0, w0); vst1q_f32(wr + off + 4, w1);
        };
        do8(0, p0); do8(8, p1); do8(16, p2); do8(24, p3);
    };
    u32 i = 0;
    for (; i + 4 <= M; i += 4) {
        const float16_t *a0 = A + (i + 0) * 128, *a1 = A + (i + 1) * 128;
        const float16_t *a2 = A + (i + 2) * 128, *a3 = A + (i + 3) * 128;
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va0 = vld1q_f16(a0 + k), va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k), va3 = vld1q_f16(a3 + k);
#define STEP_KE(L) do { \
                    const float16_t *bk = B + (k + (L)) * 128 + n; \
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
                STEP_KE(0); STEP_KE(1); STEP_KE(2); STEP_KE(3);
                STEP_KE(4); STEP_KE(5); STEP_KE(6); STEP_KE(7);
#undef STEP_KE
            }
            epilogueRow(i + 0, n, c00, c01, c02, c03);
            epilogueRow(i + 1, n, c10, c11, c12, c13);
            epilogueRow(i + 2, n, c20, c21, c22, c23);
            epilogueRow(i + 3, n, c30, c31, c32, c33);
        }
    }
    for (; i < M; ++i) {
        const float16_t *ai = A + i * 128;
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t c0 = z, c1 = z, c2 = z, c3 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_KE1(L) do { \
                    const float16_t *bk = B + (k + (L)) * 128 + n; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(bk + 0),  va, L); \
                    c1 = vfmaq_laneq_f16(c1, vld1q_f16(bk + 8),  va, L); \
                    c2 = vfmaq_laneq_f16(c2, vld1q_f16(bk + 16), va, L); \
                    c3 = vfmaq_laneq_f16(c3, vld1q_f16(bk + 24), va, L); \
                } while (0)
                STEP_KE1(0); STEP_KE1(1); STEP_KE1(2); STEP_KE1(3);
                STEP_KE1(4); STEP_KE1(5); STEP_KE1(6); STEP_KE1(7);
#undef STEP_KE1
            }
            epilogueRow(i, n, c0, c1, c2, c3);
        }
    }
    outPeakE = vmaxvq_f32(vmE);
    outPeakW = vmaxvq_f32(vmW);
}

// Fast ARMv8.2-A FP16 NEON state update directly on L1D-hot 32 KiB FP16 S_raw, returning new peak(|S|)!
inline float updateState128_f16H(float16_t *__restrict__ S, float dLast,
                                 const float16_t *__restrict__ K, const float16_t *__restrict__ W,
                                 u32 count, float combinedScale) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vd = vdupq_n_f32(dLast);
    const float32x4_t vSc = vdupq_n_f32(combinedScale);
    float32x4_t vPeak = vdupq_n_f32(1.e-6f);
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
#define UPD_ROW8(R, u0, u1, u2, u3) do { \
                float16_t *sr = S + (k + (R)) * 128 + n; \
                auto upd8 = [&](u32 off, float16x8_t u) { \
                    float16x8_t cur = vld1q_f16(sr + off); \
                    float32x4_t lo = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(cur)), vd), vcvt_f32_f16(vget_low_f16(u)), vSc); \
                    float32x4_t hi = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(cur)), vd), vcvt_f32_f16(vget_high_f16(u)), vSc); \
                    vPeak = vmaxq_f32(vPeak, vmaxq_f32(vabsq_f32(lo), vabsq_f32(hi))); \
                    vst1q_f16(sr + off, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi))); \
                }; \
                upd8(0, u0); upd8(8, u1); upd8(16, u2); upd8(24, u3); \
            } while (0)
            UPD_ROW8(0, a00, a01, a02, a03);
            UPD_ROW8(1, a10, a11, a12, a13);
            UPD_ROW8(2, a20, a21, a22, a23);
            UPD_ROW8(3, a30, a31, a32, a33);
#undef UPD_ROW8
        }
    }
    return vmaxvq_f32(vPeak);
}

// 4x32 register-blocked ARMv8.2-A FP16 NEON lower-triangular GEMM (4x X-load reuse vs 1x32!).
inline void lowerTriMul128_f16(const float16_t *__restrict__ L, const float16_t *__restrict__ X,
                               float *__restrict__ C, u32 count, float combinedScale) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vSc = vdupq_n_f32(combinedScale);
    u32 i0 = 0;
    for (; i0 + 4 <= count; i0 += 4) {
        const float16_t *l0 = L + (i0 + 0) * 64;
        const float16_t *l1 = L + (i0 + 1) * 64;
        const float16_t *l2 = L + (i0 + 2) * 64;
        const float16_t *l3 = L + (i0 + 3) * 64;
        for (u32 d = 0; d < 128; d += 32) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 m = 0; m < i0; m += 4) {
                float16x4_t v0 = vld1_f16(l0 + m);
                float16x4_t v1 = vld1_f16(l1 + m);
                float16x4_t v2 = vld1_f16(l2 + m);
                float16x4_t v3 = vld1_f16(l3 + m);
#define LT4_STEP(P) do { \
                    const float16_t *xm = X + (m + (P)) * 128 + d; \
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
                LT4_STEP(0); LT4_STEP(1); LT4_STEP(2); LT4_STEP(3);
#undef LT4_STEP
            }
            // Diagonal 4x4 corner: m = i0, i0+1, i0+2, i0+3
            {
                const float16_t *xm = X + (i0 + 0) * 128 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8);
                float16x8_t x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s0 = vdupq_n_f16(l0[i0]), s1 = vdupq_n_f16(l1[i0]);
                float16x8_t s2 = vdupq_n_f16(l2[i0]), s3 = vdupq_n_f16(l3[i0]);
                c00 = vfmaq_f16(c00, x0, s0); c01 = vfmaq_f16(c01, x1, s0); c02 = vfmaq_f16(c02, x2, s0); c03 = vfmaq_f16(c03, x3, s0);
                c10 = vfmaq_f16(c10, x0, s1); c11 = vfmaq_f16(c11, x1, s1); c12 = vfmaq_f16(c12, x2, s1); c13 = vfmaq_f16(c13, x3, s1);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X + (i0 + 1) * 128 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8);
                float16x8_t x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s1 = vdupq_n_f16(l1[i0 + 1]), s2 = vdupq_n_f16(l2[i0 + 1]), s3 = vdupq_n_f16(l3[i0 + 1]);
                c10 = vfmaq_f16(c10, x0, s1); c11 = vfmaq_f16(c11, x1, s1); c12 = vfmaq_f16(c12, x2, s1); c13 = vfmaq_f16(c13, x3, s1);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X + (i0 + 2) * 128 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8);
                float16x8_t x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s2 = vdupq_n_f16(l2[i0 + 2]), s3 = vdupq_n_f16(l3[i0 + 2]);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X + (i0 + 3) * 128 + d;
                float16x8_t s3 = vdupq_n_f16(l3[i0 + 3]);
                c30 = vfmaq_f16(c30, vld1q_f16(xm + 0),  s3); c31 = vfmaq_f16(c31, vld1q_f16(xm + 8),  s3);
                c32 = vfmaq_f16(c32, vld1q_f16(xm + 16), s3); c33 = vfmaq_f16(c33, vld1q_f16(xm + 24), s3);
            }
#define LT_STORE4(R, p0, p1, p2, p3) do { \
                float *dst = C + (i0 + (R)) * 128 + d; \
                vst1q_f32(dst + 0,  vmulq_f32(vcvt_f32_f16(vget_low_f16(p0)),  vSc)); \
                vst1q_f32(dst + 4,  vmulq_f32(vcvt_f32_f16(vget_high_f16(p0)), vSc)); \
                vst1q_f32(dst + 8,  vmulq_f32(vcvt_f32_f16(vget_low_f16(p1)),  vSc)); \
                vst1q_f32(dst + 12, vmulq_f32(vcvt_f32_f16(vget_high_f16(p1)), vSc)); \
                vst1q_f32(dst + 16, vmulq_f32(vcvt_f32_f16(vget_low_f16(p2)),  vSc)); \
                vst1q_f32(dst + 20, vmulq_f32(vcvt_f32_f16(vget_high_f16(p2)), vSc)); \
                vst1q_f32(dst + 24, vmulq_f32(vcvt_f32_f16(vget_low_f16(p3)),  vSc)); \
                vst1q_f32(dst + 28, vmulq_f32(vcvt_f32_f16(vget_high_f16(p3)), vSc)); \
            } while (0)
            LT_STORE4(0, c00, c01, c02, c03);
            LT_STORE4(1, c10, c11, c12, c13);
            LT_STORE4(2, c20, c21, c22, c23);
            LT_STORE4(3, c30, c31, c32, c33);
#undef LT_STORE4
        }
    }
    for (u32 i = i0; i < count; ++i) {
        const float16_t *lRow = L + i * 64;
        float *cRow = C + i * 128;
        for (u32 d = 0; d < 128; d += 32) {
            float16x8_t a0 = z, a1 = z, a2 = z, a3 = z;
            u32 m = 0;
            for (; m + 4 <= i + 1; m += 4) {
                float16x4_t lv = vld1_f16(lRow + m);
#define LT_STEP(L) do { \
                    const float16_t *xm = X + (m + (L)) * 128 + d; \
                    a0 = vfmaq_lane_f16(a0, vld1q_f16(xm + 0),  lv, L); \
                    a1 = vfmaq_lane_f16(a1, vld1q_f16(xm + 8),  lv, L); \
                    a2 = vfmaq_lane_f16(a2, vld1q_f16(xm + 16), lv, L); \
                    a3 = vfmaq_lane_f16(a3, vld1q_f16(xm + 24), lv, L); \
                } while (0)
                LT_STEP(0); LT_STEP(1); LT_STEP(2); LT_STEP(3);
#undef LT_STEP
            }
            for (; m <= i; ++m) {
                float16x8_t lv = vdupq_n_f16(lRow[m]);
                const float16_t *xm = X + m * 128 + d;
                a0 = vfmaq_f16(a0, lv, vld1q_f16(xm + 0));
                a1 = vfmaq_f16(a1, lv, vld1q_f16(xm + 8));
                a2 = vfmaq_f16(a2, lv, vld1q_f16(xm + 16));
                a3 = vfmaq_f16(a3, lv, vld1q_f16(xm + 24));
            }
            vst1q_f32(cRow + d + 0,  vmulq_f32(vcvt_f32_f16(vget_low_f16(a0)),  vSc));
            vst1q_f32(cRow + d + 4,  vmulq_f32(vcvt_f32_f16(vget_high_f16(a0)), vSc));
            vst1q_f32(cRow + d + 8,  vmulq_f32(vcvt_f32_f16(vget_low_f16(a1)),  vSc));
            vst1q_f32(cRow + d + 12, vmulq_f32(vcvt_f32_f16(vget_high_f16(a1)), vSc));
            vst1q_f32(cRow + d + 16, vmulq_f32(vcvt_f32_f16(vget_low_f16(a2)),  vSc));
            vst1q_f32(cRow + d + 20, vmulq_f32(vcvt_f32_f16(vget_high_f16(a2)), vSc));
            vst1q_f32(cRow + d + 24, vmulq_f32(vcvt_f32_f16(vget_low_f16(a3)),  vSc));
            vst1q_f32(cRow + d + 28, vmulq_f32(vcvt_f32_f16(vget_high_f16(a3)), vSc));
        }
    }
}
#endif
