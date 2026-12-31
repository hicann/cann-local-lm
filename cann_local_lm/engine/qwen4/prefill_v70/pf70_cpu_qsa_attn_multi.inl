// Private modular unit included by pf70_cpu_qsa.h — do not include directly.

// Wave-5 Multi-Token 4x6 FP16 QK^T + Online FP32 Softmax -> Packed P[nTok/2][6][8][8] for 16x8 PV!
// nTok must be 2 or 4 (16 or 32 Q-rows); nKeys <= 24. Returns true if firstTile.
template<u32 NTok>
inline bool qkSoftmaxNTokGqa8(const Half *__restrict__ qN, const Half *const *__restrict__ kPtrs, u32 nKeys,
                              Half *__restrict__ pPacked, float *__restrict__ alphaN,
                              float *__restrict__ mN, float *__restrict__ lN) noexcept {
    static_assert(NTok == 2u || NTok == 4u);
    constexpr u32 NRows = NTok * 8u;
    alignas(64) float sBuf[NRows][24];
    const bool firstTile = (lN[0] == 0.f);

#if PF70_QSA_HAS_FP16_NEON
    const float16_t *qp = reinterpret_cast<const float16_t*>(qN);
    const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.f));

    auto hsumF16x8ToF32 = [](float16x8_t v) -> float {
        return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
    };

    u32 j = 0;
    // 4 Q-rows x 6 K-rows register-blocked microkernel (24 accumulators, 2.40 FMAs/load, 4x/8x K reuse!)
    for (; j + 6 <= nKeys; j += 6) {
        if (j + 6 < nKeys) {
            __builtin_prefetch(kPtrs[j + 6], 0, 1);
            if (j + 7 < nKeys) __builtin_prefetch(kPtrs[j + 7], 0, 1);
        }
        const float16_t *k0 = reinterpret_cast<const float16_t*>(kPtrs[j + 0]);
        const float16_t *k1 = reinterpret_cast<const float16_t*>(kPtrs[j + 1]);
        const float16_t *k2 = reinterpret_cast<const float16_t*>(kPtrs[j + 2]);
        const float16_t *k3 = reinterpret_cast<const float16_t*>(kPtrs[j + 3]);
        const float16_t *k4 = reinterpret_cast<const float16_t*>(kPtrs[j + 4]);
        const float16_t *k5 = reinterpret_cast<const float16_t*>(kPtrs[j + 5]);

        for (u32 row = 0; row < NRows; row += 4) {
            const float16_t *q0 = qp + (row + 0) * 256u;
            const float16_t *q1 = qp + (row + 1) * 256u;
            const float16_t *q2 = qp + (row + 2) * 256u;
            const float16_t *q3 = qp + (row + 3) * 256u;
            float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH, c04 = vZeroH, c05 = vZeroH;
            float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH, c14 = vZeroH, c15 = vZeroH;
            float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH, c24 = vZeroH, c25 = vZeroH;
            float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH, c34 = vZeroH, c35 = vZeroH;
            for (u32 c = 0; c < 256; c += 8) {
                float16x8_t vq0 = vld1q_f16(q0 + c);
                float16x8_t vq1 = vld1q_f16(q1 + c);
                float16x8_t vq2 = vld1q_f16(q2 + c);
                float16x8_t vq3 = vld1q_f16(q3 + c);
                float16x8_t vk = vld1q_f16(k0 + c);
                c00 = vfmaq_f16(c00, vq0, vk); c10 = vfmaq_f16(c10, vq1, vk);
                c20 = vfmaq_f16(c20, vq2, vk); c30 = vfmaq_f16(c30, vq3, vk);
                vk = vld1q_f16(k1 + c);
                c01 = vfmaq_f16(c01, vq0, vk); c11 = vfmaq_f16(c11, vq1, vk);
                c21 = vfmaq_f16(c21, vq2, vk); c31 = vfmaq_f16(c31, vq3, vk);
                vk = vld1q_f16(k2 + c);
                c02 = vfmaq_f16(c02, vq0, vk); c12 = vfmaq_f16(c12, vq1, vk);
                c22 = vfmaq_f16(c22, vq2, vk); c32 = vfmaq_f16(c32, vq3, vk);
                vk = vld1q_f16(k3 + c);
                c03 = vfmaq_f16(c03, vq0, vk); c13 = vfmaq_f16(c13, vq1, vk);
                c23 = vfmaq_f16(c23, vq2, vk); c33 = vfmaq_f16(c33, vq3, vk);
                vk = vld1q_f16(k4 + c);
                c04 = vfmaq_f16(c04, vq0, vk); c14 = vfmaq_f16(c14, vq1, vk);
                c24 = vfmaq_f16(c24, vq2, vk); c34 = vfmaq_f16(c34, vq3, vk);
                vk = vld1q_f16(k5 + c);
                c05 = vfmaq_f16(c05, vq0, vk); c15 = vfmaq_f16(c15, vq1, vk);
                c25 = vfmaq_f16(c25, vq2, vk); c35 = vfmaq_f16(c35, vq3, vk);
            }
            auto storeRow6 = [&](u32 r, float16x8_t a0, float16x8_t a1, float16x8_t a2,
                                 float16x8_t a3, float16x8_t a4, float16x8_t a5) {
                float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
                float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
                float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
                float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
                float32x4_t f4 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a4)), vcvt_f32_f16(vget_high_f16(a4)));
                float32x4_t f5 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a5)), vcvt_f32_f16(vget_high_f16(a5)));
                vst1q_f32(&sBuf[r][j], vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)));
                float32x4_t p45 = vpaddq_f32(f4, f5);
                float32x2_t s45 = vpadd_f32(vget_low_f32(p45), vget_high_f32(p45));
                vst1_f32(&sBuf[r][j + 4], s45);
            };
            storeRow6(row + 0, c00, c01, c02, c03, c04, c05);
            storeRow6(row + 1, c10, c11, c12, c13, c14, c15);
            storeRow6(row + 2, c20, c21, c22, c23, c24, c25);
            storeRow6(row + 3, c30, c31, c32, c33, c34, c35);
        }
    }
    for (; j + 4 <= nKeys; j += 4) {
        const float16_t *k0 = reinterpret_cast<const float16_t*>(kPtrs[j + 0]);
        const float16_t *k1 = reinterpret_cast<const float16_t*>(kPtrs[j + 1]);
        const float16_t *k2 = reinterpret_cast<const float16_t*>(kPtrs[j + 2]);
        const float16_t *k3 = reinterpret_cast<const float16_t*>(kPtrs[j + 3]);
        for (u32 row = 0; row < NRows; row += 4) {
            const float16_t *q0 = qp + (row + 0) * 256u;
            const float16_t *q1 = qp + (row + 1) * 256u;
            const float16_t *q2 = qp + (row + 2) * 256u;
            const float16_t *q3 = qp + (row + 3) * 256u;
            float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH;
            float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH;
            float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH;
            float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH;
            for (u32 c = 0; c < 256; c += 8) {
                float16x8_t vk0 = vld1q_f16(k0 + c);
                float16x8_t vk1 = vld1q_f16(k1 + c);
                float16x8_t vk2 = vld1q_f16(k2 + c);
                float16x8_t vk3 = vld1q_f16(k3 + c);
                float16x8_t vq0 = vld1q_f16(q0 + c);
                c00 = vfmaq_f16(c00, vq0, vk0); c01 = vfmaq_f16(c01, vq0, vk1);
                c02 = vfmaq_f16(c02, vq0, vk2); c03 = vfmaq_f16(c03, vq0, vk3);
                float16x8_t vq1 = vld1q_f16(q1 + c);
                c10 = vfmaq_f16(c10, vq1, vk0); c11 = vfmaq_f16(c11, vq1, vk1);
                c12 = vfmaq_f16(c12, vq1, vk2); c13 = vfmaq_f16(c13, vq1, vk3);
                float16x8_t vq2 = vld1q_f16(q2 + c);
                c20 = vfmaq_f16(c20, vq2, vk0); c21 = vfmaq_f16(c21, vq2, vk1);
                c22 = vfmaq_f16(c22, vq2, vk2); c23 = vfmaq_f16(c23, vq2, vk3);
                float16x8_t vq3 = vld1q_f16(q3 + c);
                c30 = vfmaq_f16(c30, vq3, vk0); c31 = vfmaq_f16(c31, vq3, vk1);
                c32 = vfmaq_f16(c32, vq3, vk2); c33 = vfmaq_f16(c33, vq3, vk3);
            }
            auto storeRow4 = [&](u32 r, float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3) {
                float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
                float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
                float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
                float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
                vst1q_f32(&sBuf[r][j], vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)));
            };
            storeRow4(row + 0, c00, c01, c02, c03);
            storeRow4(row + 1, c10, c11, c12, c13);
            storeRow4(row + 2, c20, c21, c22, c23);
            storeRow4(row + 3, c30, c31, c32, c33);
        }
    }
    for (; j < nKeys; ++j) {
        const float16_t *k0 = reinterpret_cast<const float16_t*>(kPtrs[j]);
        for (u32 row = 0; row < NRows; row += 8) {
            float16x8_t a0 = vZeroH, a1 = vZeroH, a2 = vZeroH, a3 = vZeroH;
            float16x8_t a4 = vZeroH, a5 = vZeroH, a6 = vZeroH, a7 = vZeroH;
            for (u32 c = 0; c < 256; c += 8) {
                float16x8_t vk = vld1q_f16(k0 + c);
                a0 = vfmaq_f16(a0, vld1q_f16(qp + (row + 0) * 256u + c), vk);
                a1 = vfmaq_f16(a1, vld1q_f16(qp + (row + 1) * 256u + c), vk);
                a2 = vfmaq_f16(a2, vld1q_f16(qp + (row + 2) * 256u + c), vk);
                a3 = vfmaq_f16(a3, vld1q_f16(qp + (row + 3) * 256u + c), vk);
                a4 = vfmaq_f16(a4, vld1q_f16(qp + (row + 4) * 256u + c), vk);
                a5 = vfmaq_f16(a5, vld1q_f16(qp + (row + 5) * 256u + c), vk);
                a6 = vfmaq_f16(a6, vld1q_f16(qp + (row + 6) * 256u + c), vk);
                a7 = vfmaq_f16(a7, vld1q_f16(qp + (row + 7) * 256u + c), vk);
            }
            sBuf[row + 0][j] = hsumF16x8ToF32(a0); sBuf[row + 1][j] = hsumF16x8ToF32(a1);
            sBuf[row + 2][j] = hsumF16x8ToF32(a2); sBuf[row + 3][j] = hsumF16x8ToF32(a3);
            sBuf[row + 4][j] = hsumF16x8ToF32(a4); sBuf[row + 5][j] = hsumF16x8ToF32(a5);
            sBuf[row + 6][j] = hsumF16x8ToF32(a6); sBuf[row + 7][j] = hsumF16x8ToF32(a7);
        }
    }

    // Online FP32 Softmax -> pack directly into pPacked[g][kb][pair][2*4] for 16x8 PV!
    // pPacked stride per group g (16 Q-rows) = 6 * 64 = 384 Halfs!
    float16_t *pp = reinterpret_cast<float16_t*>(pPacked);
    for (u32 row = 0; row < NRows; ++row) {
        float *sr = sBuf[row];
        float mTile = -3.40282346e38f;
        u32 k = 0;
        if (nKeys >= 4) {
            float32x4_t vm = vdupq_n_f32(-3.40282346e38f);
            for (; k + 4 <= nKeys; k += 4) vm = vmaxq_f32(vm, vld1q_f32(sr + k));
            mTile = vmaxvq_f32(vm);
        }
        for (; k < nKeys; ++k) mTile = std::max(mTile, sr[k]);

        const float mOld = mN[row];
        const float mNew = firstTile ? mTile : std::max(mOld, mTile);
        const float alpha = firstTile ? 0.f : (mNew == mOld ? 1.f : std::exp(mOld - mNew));
        mN[row] = mNew;
        alphaN[row] = alpha;

        const float32x4_t vShift = vdupq_n_f32(mNew + kLn8);
        float32x4_t vSum = vdupq_n_f32(0.f);
        const u32 grp = row >> 4;
        const u32 rIn = row & 15u;
        const u32 pair = rIn >> 1;
        const u32 halfOff = (rIn & 1u) << 2;
        float16_t *pGrp = pp + grp * 384u + pair * 8u + halfOff;

        u32 kb = 0;
        for (k = 0; k + 4 <= nKeys; k += 4, ++kb) {
            float32x4_t e0 = fastExpNeg4(vsubq_f32(vld1q_f32(sr + k), vShift));
            vSum = vaddq_f32(vSum, e0);
            vst1_f16(pGrp + kb * 64u, vcvt_f16_f32(e0));
        }
        float sumTile = vaddvq_f32(vSum);
        if (k < nKeys) {
            float16_t *dst4 = pGrp + kb * 64u;
            u32 t = 0;
            for (; k < nKeys; ++k, ++t) {
                float e = std::exp(sr[k] - mNew - kLn8);
                sumTile += e;
                dst4[t] = static_cast<float16_t>(e);
            }
            for (; t < 4u; ++t) dst4[t] = static_cast<float16_t>(0.f);
        }
        lN[row] = firstTile ? (sumTile * 8.f) : (alpha * lN[row] + sumTile * 8.f);
    }
#else
    for (u32 row = 0; row < NRows; ++row) {
        const Half *qr = qN + row * 256u;
        float mTile = -3.40282346e38f;
        for (u32 j = 0; j < nKeys; ++j) {
            const Half *kr = kPtrs[j];
            float d = 0.f;
            for (u32 c = 0; c < 256; ++c) d += float(qr[c]) * float(kr[c]);
            sBuf[row][j] = d;
            mTile = std::max(mTile, d);
        }
        const float mOld = mN[row];
        const float mNew = firstTile ? mTile : std::max(mOld, mTile);
        const float alpha = firstTile ? 0.f : (mNew == mOld ? 1.f : std::exp(mOld - mNew));
        mN[row] = mNew;
        alphaN[row] = alpha;
        float sumTile = 0.f;
        const u32 grp = row >> 4;
        const u32 rIn = row & 15u;
        const u32 pair = rIn >> 1;
        const u32 halfOff = (rIn & 1u) << 2;
        Half *pGrp = pPacked + grp * 384u + pair * 8u + halfOff;
        const u32 nKb = (nKeys + 3u) >> 2;
        for (u32 kb = 0; kb < nKb; ++kb) {
            for (u32 t = 0; t < 4u; ++t) {
                const u32 k = kb * 4u + t;
                if (k < nKeys) {
                    float e = std::exp(sBuf[row][k] - mNew - kLn8);
                    sumTile += e;
                    pGrp[kb * 64u + t] = Half(e);
                } else {
                    pGrp[kb * 64u + t] = Half(0.f);
                }
            }
        }
        lN[row] = firstTile ? (sumTile * 8.f) : (alpha * lN[row] + sumTile * 8.f);
    }
#endif
    return firstTile;
}

// Wave-5 16x8 FP16 NEON PV Microkernel: 16 Q-rows (2 tokens x 8 heads) x 8 D-cols = 16 FMAs PER SINGLE V-LOAD!
// Branchless padding: caller guarantees vPtrs[nKeys .. ((nKeys+3)&~3)-1] are valid readable pointers (P=0 there).
inline void pv2TokGqa8(const Half *__restrict__ pGrp, const Half *const *__restrict__ vPtrs, u32 nKeys,
                       const float *__restrict__ alpha16, bool firstTile, Half *__restrict__ out16H) noexcept {
    const u32 nKb = (nKeys + 3u) >> 2;
#if PF70_QSA_HAS_FP16_NEON
    const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.f));
    const float16_t *pp = reinterpret_cast<const float16_t*>(pGrp);
    float16_t *outP = reinterpret_cast<float16_t*>(out16H);
    bool allOne = !firstTile;
    float16x8_t alH[16];
    if (!firstTile) {
        for (u32 r = 0; r < 16u; ++r) {
            if (alpha16[r] != 1.f) allOne = false;
            alH[r] = vdupq_n_f16(static_cast<float16_t>(alpha16[r]));
        }
    }

    for (u32 c = 0; c < 256; c += 8) {
        float16x8_t o0  = vZeroH, o1  = vZeroH, o2  = vZeroH, o3  = vZeroH;
        float16x8_t o4  = vZeroH, o5  = vZeroH, o6  = vZeroH, o7  = vZeroH;
        float16x8_t o8  = vZeroH, o9  = vZeroH, o10 = vZeroH, o11 = vZeroH;
        float16x8_t o12 = vZeroH, o13 = vZeroH, o14 = vZeroH, o15 = vZeroH;

        for (u32 kb = 0; kb < nKb; ++kb) {
            const float16_t *pk = pp + kb * 64u;
            float16x8_t vp0 = vld1q_f16(pk + 0);
            float16x8_t vp1 = vld1q_f16(pk + 8);
            float16x8_t vp2 = vld1q_f16(pk + 16);
            float16x8_t vp3 = vld1q_f16(pk + 24);
            float16x8_t vp4 = vld1q_f16(pk + 32);
            float16x8_t vp5 = vld1q_f16(pk + 40);
            float16x8_t vp6 = vld1q_f16(pk + 48);
            float16x8_t vp7 = vld1q_f16(pk + 56);
            const u32 kBase = kb * 4u;
            #define PF70_PV16_LANE(L) do { \
                float16x8_t vv = vld1q_f16(reinterpret_cast<const float16_t*>(vPtrs[kBase + (L)]) + c); \
                o0  = vfmaq_laneq_f16(o0,  vv, vp0, (L));     o1  = vfmaq_laneq_f16(o1,  vv, vp0, (L) + 4); \
                o2  = vfmaq_laneq_f16(o2,  vv, vp1, (L));     o3  = vfmaq_laneq_f16(o3,  vv, vp1, (L) + 4); \
                o4  = vfmaq_laneq_f16(o4,  vv, vp2, (L));     o5  = vfmaq_laneq_f16(o5,  vv, vp2, (L) + 4); \
                o6  = vfmaq_laneq_f16(o6,  vv, vp3, (L));     o7  = vfmaq_laneq_f16(o7,  vv, vp3, (L) + 4); \
                o8  = vfmaq_laneq_f16(o8,  vv, vp4, (L));     o9  = vfmaq_laneq_f16(o9,  vv, vp4, (L) + 4); \
                o10 = vfmaq_laneq_f16(o10, vv, vp5, (L));     o11 = vfmaq_laneq_f16(o11, vv, vp5, (L) + 4); \
                o12 = vfmaq_laneq_f16(o12, vv, vp6, (L));     o13 = vfmaq_laneq_f16(o13, vv, vp6, (L) + 4); \
                o14 = vfmaq_laneq_f16(o14, vv, vp7, (L));     o15 = vfmaq_laneq_f16(o15, vv, vp7, (L) + 4); \
            } while (0)
            PF70_PV16_LANE(0); PF70_PV16_LANE(1); PF70_PV16_LANE(2); PF70_PV16_LANE(3);
            #undef PF70_PV16_LANE
        }

        if (firstTile) {
            vst1q_f16(outP + 0  * 256u + c, o0);  vst1q_f16(outP + 1  * 256u + c, o1);
            vst1q_f16(outP + 2  * 256u + c, o2);  vst1q_f16(outP + 3  * 256u + c, o3);
            vst1q_f16(outP + 4  * 256u + c, o4);  vst1q_f16(outP + 5  * 256u + c, o5);
            vst1q_f16(outP + 6  * 256u + c, o6);  vst1q_f16(outP + 7  * 256u + c, o7);
            vst1q_f16(outP + 8  * 256u + c, o8);  vst1q_f16(outP + 9  * 256u + c, o9);
            vst1q_f16(outP + 10 * 256u + c, o10); vst1q_f16(outP + 11 * 256u + c, o11);
            vst1q_f16(outP + 12 * 256u + c, o12); vst1q_f16(outP + 13 * 256u + c, o13);
            vst1q_f16(outP + 14 * 256u + c, o14); vst1q_f16(outP + 15 * 256u + c, o15);
        } else if (allOne) {
            #define PF70_ADD_O(R, OV) vst1q_f16(outP + (R) * 256u + c, vaddq_f16((OV), vld1q_f16(outP + (R) * 256u + c)))
            PF70_ADD_O(0, o0);   PF70_ADD_O(1, o1);   PF70_ADD_O(2, o2);   PF70_ADD_O(3, o3);
            PF70_ADD_O(4, o4);   PF70_ADD_O(5, o5);   PF70_ADD_O(6, o6);   PF70_ADD_O(7, o7);
            PF70_ADD_O(8, o8);   PF70_ADD_O(9, o9);   PF70_ADD_O(10, o10); PF70_ADD_O(11, o11);
            PF70_ADD_O(12, o12); PF70_ADD_O(13, o13); PF70_ADD_O(14, o14); PF70_ADD_O(15, o15);
            #undef PF70_ADD_O
        } else {
            #define PF70_FMA_O(R, OV) vst1q_f16(outP + (R) * 256u + c, vfmaq_f16((OV), vld1q_f16(outP + (R) * 256u + c), alH[(R)]))
            PF70_FMA_O(0, o0);   PF70_FMA_O(1, o1);   PF70_FMA_O(2, o2);   PF70_FMA_O(3, o3);
            PF70_FMA_O(4, o4);   PF70_FMA_O(5, o5);   PF70_FMA_O(6, o6);   PF70_FMA_O(7, o7);
            PF70_FMA_O(8, o8);   PF70_FMA_O(9, o9);   PF70_FMA_O(10, o10); PF70_FMA_O(11, o11);
            PF70_FMA_O(12, o12); PF70_FMA_O(13, o13); PF70_FMA_O(14, o14); PF70_FMA_O(15, o15);
            #undef PF70_FMA_O
        }
    }
#else
    for (u32 r = 0; r < 16u; ++r) {
        Half *orow = out16H + r * 256u;
        const float al = alpha16[r];
        const u32 pair = r >> 1;
        const u32 halfOff = (r & 1u) << 2;
        for (u32 c = 0; c < 256u; ++c) {
            float pv = 0.f;
            for (u32 kb = 0; kb < nKb; ++kb) {
                const Half *p4 = pGrp + kb * 64u + pair * 8u + halfOff;
                for (u32 t = 0; t < 4u; ++t) {
                    const u32 k = kb * 4u + t;
                    if (k < nKeys) pv += float(p4[t]) * float(vPtrs[k][c]);
                }
            }
            orow[c] = Half(firstTile ? pv : (al * float(orow[c]) + pv));
        }
    }
#endif
}

// Wave-7 Arbitrary-Pair 2-Token QK^T + Softmax + 16x8 PV (enables ALL 6 pairs in 4-token sparse batch!)
inline void qkSoftmax2AnyGqa8(const Half *__restrict__ qA, const Half *__restrict__ qB,
                              const Half *const *__restrict__ kPtrs, u32 nKeys,
                              Half *__restrict__ pPacked, float *__restrict__ alpha16,
                              float *__restrict__ mA, float *__restrict__ mB,
                              float *__restrict__ lA, float *__restrict__ lB,
                              bool &ftA, bool &ftB) noexcept {
    alignas(64) float sBuf[16][24];
    ftA = (lA[0] == 0.f);
    ftB = (lB[0] == 0.f);
#if PF70_QSA_HAS_FP16_NEON
    const float16_t *qps[2] = {reinterpret_cast<const float16_t*>(qA), reinterpret_cast<const float16_t*>(qB)};
    const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.f));
    auto hsumF16x8ToF32 = [](float16x8_t v) -> float {
        return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
    };
    u32 j = 0;
    for (; j + 6 <= nKeys; j += 6) {
        if (j + 6 < nKeys) {
            __builtin_prefetch(kPtrs[j + 6], 0, 1);
            if (j + 7 < nKeys) __builtin_prefetch(kPtrs[j + 7], 0, 1);
        }
        const float16_t *k0 = reinterpret_cast<const float16_t*>(kPtrs[j + 0]);
        const float16_t *k1 = reinterpret_cast<const float16_t*>(kPtrs[j + 1]);
        const float16_t *k2 = reinterpret_cast<const float16_t*>(kPtrs[j + 2]);
        const float16_t *k3 = reinterpret_cast<const float16_t*>(kPtrs[j + 3]);
        const float16_t *k4 = reinterpret_cast<const float16_t*>(kPtrs[j + 4]);
        const float16_t *k5 = reinterpret_cast<const float16_t*>(kPtrs[j + 5]);
        for (u32 side = 0; side < 2; ++side) {
            const float16_t *qp = qps[side];
            for (u32 hg = 0; hg < 8; hg += 4) {
                const float16_t *q0 = qp + (hg + 0) * 256u;
                const float16_t *q1 = qp + (hg + 1) * 256u;
                const float16_t *q2 = qp + (hg + 2) * 256u;
                const float16_t *q3 = qp + (hg + 3) * 256u;
                float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH, c04 = vZeroH, c05 = vZeroH;
                float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH, c14 = vZeroH, c15 = vZeroH;
                float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH, c24 = vZeroH, c25 = vZeroH;
                float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH, c34 = vZeroH, c35 = vZeroH;
                for (u32 c = 0; c < 256; c += 8) {
                    float16x8_t vq0 = vld1q_f16(q0 + c), vq1 = vld1q_f16(q1 + c);
                    float16x8_t vq2 = vld1q_f16(q2 + c), vq3 = vld1q_f16(q3 + c);
                    float16x8_t vk = vld1q_f16(k0 + c);
                    c00 = vfmaq_f16(c00, vq0, vk); c10 = vfmaq_f16(c10, vq1, vk);
                    c20 = vfmaq_f16(c20, vq2, vk); c30 = vfmaq_f16(c30, vq3, vk);
                    vk = vld1q_f16(k1 + c);
                    c01 = vfmaq_f16(c01, vq0, vk); c11 = vfmaq_f16(c11, vq1, vk);
                    c21 = vfmaq_f16(c21, vq2, vk); c31 = vfmaq_f16(c31, vq3, vk);
                    vk = vld1q_f16(k2 + c);
                    c02 = vfmaq_f16(c02, vq0, vk); c12 = vfmaq_f16(c12, vq1, vk);
                    c22 = vfmaq_f16(c22, vq2, vk); c32 = vfmaq_f16(c32, vq3, vk);
                    vk = vld1q_f16(k3 + c);
                    c03 = vfmaq_f16(c03, vq0, vk); c13 = vfmaq_f16(c13, vq1, vk);
                    c23 = vfmaq_f16(c23, vq2, vk); c33 = vfmaq_f16(c33, vq3, vk);
                    vk = vld1q_f16(k4 + c);
                    c04 = vfmaq_f16(c04, vq0, vk); c14 = vfmaq_f16(c14, vq1, vk);
                    c24 = vfmaq_f16(c24, vq2, vk); c34 = vfmaq_f16(c34, vq3, vk);
                    vk = vld1q_f16(k5 + c);
                    c05 = vfmaq_f16(c05, vq0, vk); c15 = vfmaq_f16(c15, vq1, vk);
                    c25 = vfmaq_f16(c25, vq2, vk); c35 = vfmaq_f16(c35, vq3, vk);
                }
                auto storeRow6 = [&](u32 r, float16x8_t a0, float16x8_t a1, float16x8_t a2,
                                     float16x8_t a3, float16x8_t a4, float16x8_t a5) {
                    float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
                    float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
                    float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
                    float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
                    float32x4_t f4 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a4)), vcvt_f32_f16(vget_high_f16(a4)));
                    float32x4_t f5 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a5)), vcvt_f32_f16(vget_high_f16(a5)));
                    vst1q_f32(&sBuf[r][j], vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)));
                    float32x4_t p45 = vpaddq_f32(f4, f5);
                    vst1_f32(&sBuf[r][j + 4], vpadd_f32(vget_low_f32(p45), vget_high_f32(p45)));
                };
                u32 base = side * 8u + hg;
                storeRow6(base + 0, c00, c01, c02, c03, c04, c05);
                storeRow6(base + 1, c10, c11, c12, c13, c14, c15);
                storeRow6(base + 2, c20, c21, c22, c23, c24, c25);
                storeRow6(base + 3, c30, c31, c32, c33, c34, c35);
            }
        }
    }
    for (; j + 4 <= nKeys; j += 4) {
        const float16_t *k0 = reinterpret_cast<const float16_t*>(kPtrs[j + 0]);
        const float16_t *k1 = reinterpret_cast<const float16_t*>(kPtrs[j + 1]);
        const float16_t *k2 = reinterpret_cast<const float16_t*>(kPtrs[j + 2]);
        const float16_t *k3 = reinterpret_cast<const float16_t*>(kPtrs[j + 3]);
        for (u32 side = 0; side < 2; ++side) {
            const float16_t *qp = qps[side];
            for (u32 hg = 0; hg < 8; hg += 4) {
                const float16_t *q0 = qp + (hg + 0) * 256u;
                const float16_t *q1 = qp + (hg + 1) * 256u;
                const float16_t *q2 = qp + (hg + 2) * 256u;
                const float16_t *q3 = qp + (hg + 3) * 256u;
                float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH;
                float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH;
                float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH;
                float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH;
                for (u32 c = 0; c < 256; c += 8) {
                    float16x8_t vk0 = vld1q_f16(k0 + c), vk1 = vld1q_f16(k1 + c);
                    float16x8_t vk2 = vld1q_f16(k2 + c), vk3 = vld1q_f16(k3 + c);
                    float16x8_t vq0 = vld1q_f16(q0 + c);
                    c00 = vfmaq_f16(c00, vq0, vk0); c01 = vfmaq_f16(c01, vq0, vk1);
                    c02 = vfmaq_f16(c02, vq0, vk2); c03 = vfmaq_f16(c03, vq0, vk3);
                    float16x8_t vq1 = vld1q_f16(q1 + c);
                    c10 = vfmaq_f16(c10, vq1, vk0); c11 = vfmaq_f16(c11, vq1, vk1);
                    c12 = vfmaq_f16(c12, vq1, vk2); c13 = vfmaq_f16(c13, vq1, vk3);
                    float16x8_t vq2 = vld1q_f16(q2 + c);
                    c20 = vfmaq_f16(c20, vq2, vk0); c21 = vfmaq_f16(c21, vq2, vk1);
                    c22 = vfmaq_f16(c22, vq2, vk2); c23 = vfmaq_f16(c23, vq2, vk3);
                    float16x8_t vq3 = vld1q_f16(q3 + c);
                    c30 = vfmaq_f16(c30, vq3, vk0); c31 = vfmaq_f16(c31, vq3, vk1);
                    c32 = vfmaq_f16(c32, vq3, vk2); c33 = vfmaq_f16(c33, vq3, vk3);
                }
                auto storeRow4 = [&](u32 r, float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3) {
                    float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
                    float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
                    float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
                    float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
                    vst1q_f32(&sBuf[r][j], vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)));
                };
                u32 base = side * 8u + hg;
                storeRow4(base + 0, c00, c01, c02, c03);
                storeRow4(base + 1, c10, c11, c12, c13);
                storeRow4(base + 2, c20, c21, c22, c23);
                storeRow4(base + 3, c30, c31, c32, c33);
            }
        }
    }
    for (; j < nKeys; ++j) {
        const float16_t *k0 = reinterpret_cast<const float16_t*>(kPtrs[j]);
        for (u32 side = 0; side < 2; ++side) {
            const float16_t *qp = qps[side];
            float16x8_t a0 = vZeroH, a1 = vZeroH, a2 = vZeroH, a3 = vZeroH;
            float16x8_t a4 = vZeroH, a5 = vZeroH, a6 = vZeroH, a7 = vZeroH;
            for (u32 c = 0; c < 256; c += 8) {
                float16x8_t vk = vld1q_f16(k0 + c);
                a0 = vfmaq_f16(a0, vld1q_f16(qp + 0 * 256u + c), vk);
                a1 = vfmaq_f16(a1, vld1q_f16(qp + 1 * 256u + c), vk);
                a2 = vfmaq_f16(a2, vld1q_f16(qp + 2 * 256u + c), vk);
                a3 = vfmaq_f16(a3, vld1q_f16(qp + 3 * 256u + c), vk);
                a4 = vfmaq_f16(a4, vld1q_f16(qp + 4 * 256u + c), vk);
                a5 = vfmaq_f16(a5, vld1q_f16(qp + 5 * 256u + c), vk);
                a6 = vfmaq_f16(a6, vld1q_f16(qp + 6 * 256u + c), vk);
                a7 = vfmaq_f16(a7, vld1q_f16(qp + 7 * 256u + c), vk);
            }
            u32 base = side * 8u;
            sBuf[base + 0][j] = hsumF16x8ToF32(a0); sBuf[base + 1][j] = hsumF16x8ToF32(a1);
            sBuf[base + 2][j] = hsumF16x8ToF32(a2); sBuf[base + 3][j] = hsumF16x8ToF32(a3);
            sBuf[base + 4][j] = hsumF16x8ToF32(a4); sBuf[base + 5][j] = hsumF16x8ToF32(a5);
            sBuf[base + 6][j] = hsumF16x8ToF32(a6); sBuf[base + 7][j] = hsumF16x8ToF32(a7);
        }
    }
    float16_t *pp = reinterpret_cast<float16_t*>(pPacked);
    for (u32 row = 0; row < 16u; ++row) {
        const bool sideB = (row >= 8u);
        const u32 hq = row & 7u;
        const bool ft = sideB ? ftB : ftA;
        float &mRef = sideB ? mB[hq] : mA[hq];
        float &lRef = sideB ? lB[hq] : lA[hq];
        float *sr = sBuf[row];
        float mTile = -3.40282346e38f;
        u32 k = 0;
        if (nKeys >= 4) {
            float32x4_t vm = vdupq_n_f32(-3.40282346e38f);
            for (; k + 4 <= nKeys; k += 4) vm = vmaxq_f32(vm, vld1q_f32(sr + k));
            mTile = vmaxvq_f32(vm);
        }
        for (; k < nKeys; ++k) mTile = std::max(mTile, sr[k]);
        const float mOld = mRef;
        const float mNew = ft ? mTile : std::max(mOld, mTile);
        const float alpha = ft ? 0.f : (mNew == mOld ? 1.f : std::exp(mOld - mNew));
        mRef = mNew;
        alpha16[row] = alpha;
        const float32x4_t vShift = vdupq_n_f32(mNew + kLn8);
        float32x4_t vSum = vdupq_n_f32(0.f);
        const u32 pair = row >> 1;
        const u32 halfOff = (row & 1u) << 2;
        float16_t *pGrp = pp + pair * 8u + halfOff;
        u32 kb = 0;
        for (k = 0; k + 4 <= nKeys; k += 4, ++kb) {
            float32x4_t e0 = fastExpNeg4(vsubq_f32(vld1q_f32(sr + k), vShift));
            vSum = vaddq_f32(vSum, e0);
            vst1_f16(pGrp + kb * 64u, vcvt_f16_f32(e0));
        }
        float sumTile = vaddvq_f32(vSum);
        if (k < nKeys) {
            float16_t *dst4 = pGrp + kb * 64u;
            u32 t = 0;
            for (; k < nKeys; ++k, ++t) {
                float e = std::exp(sr[k] - mNew - kLn8);
                sumTile += e;
                dst4[t] = static_cast<float16_t>(e);
            }
            for (; t < 4u; ++t) dst4[t] = static_cast<float16_t>(0.f);
        }
        lRef = ft ? (sumTile * 8.f) : (alpha * lRef + sumTile * 8.f);
    }
#else
    const Half *qs[2] = {qA, qB};
    for (u32 row = 0; row < 16u; ++row) {
        const bool sideB = (row >= 8u);
        const u32 hq = row & 7u;
        const bool ft = sideB ? ftB : ftA;
        float &mRef = sideB ? mB[hq] : mA[hq];
        float &lRef = sideB ? lB[hq] : lA[hq];
        const Half *qr = qs[sideB ? 1 : 0] + hq * 256u;
        float mTile = -3.40282346e38f;
        for (u32 j = 0; j < nKeys; ++j) {
            const Half *kr = kPtrs[j];
            float d = 0.f;
            for (u32 c = 0; c < 256; ++c) d += float(qr[c]) * float(kr[c]);
            sBuf[row][j] = d;
            mTile = std::max(mTile, d);
        }
        const float mOld = mRef;
        const float mNew = ft ? mTile : std::max(mOld, mTile);
        const float alpha = ft ? 0.f : (mNew == mOld ? 1.f : std::exp(mOld - mNew));
        mRef = mNew;
        alpha16[row] = alpha;
        float sumTile = 0.f;
        const u32 pair = row >> 1;
        const u32 halfOff = (row & 1u) << 2;
        Half *pGrp = pPacked + pair * 8u + halfOff;
        const u32 nKb = (nKeys + 3u) >> 2;
        for (u32 kb = 0; kb < nKb; ++kb) {
            for (u32 t = 0; t < 4u; ++t) {
                const u32 k = kb * 4u + t;
                if (k < nKeys) {
                    float e = std::exp(sBuf[row][k] - mNew - kLn8);
                    sumTile += e;
                    pGrp[kb * 64u + t] = Half(e);
                } else {
                    pGrp[kb * 64u + t] = Half(0.f);
                }
            }
        }
        lRef = ft ? (sumTile * 8.f) : (alpha * lRef + sumTile * 8.f);
    }
#endif
}

inline void pv2AnyGqa8(const Half *__restrict__ pGrp, const Half *const *__restrict__ vPtrs, u32 nKeys,
                       const float *__restrict__ alpha16, bool ftA, bool ftB,
                       Half *__restrict__ outA, Half *__restrict__ outB) noexcept {
    const u32 nKb = (nKeys + 3u) >> 2;
#if PF70_QSA_HAS_FP16_NEON
    const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.f));
    const float16_t *pp = reinterpret_cast<const float16_t*>(pGrp);
    float16_t *outAP = reinterpret_cast<float16_t*>(outA);
    float16_t *outBP = reinterpret_cast<float16_t*>(outB);
    float16x8_t alH[16];
    for (u32 r = 0; r < 16u; ++r) alH[r] = vdupq_n_f16(static_cast<float16_t>(alpha16[r]));
    for (u32 c = 0; c < 256; c += 8) {
        float16x8_t o0  = vZeroH, o1  = vZeroH, o2  = vZeroH, o3  = vZeroH;
        float16x8_t o4  = vZeroH, o5  = vZeroH, o6  = vZeroH, o7  = vZeroH;
        float16x8_t o8  = vZeroH, o9  = vZeroH, o10 = vZeroH, o11 = vZeroH;
        float16x8_t o12 = vZeroH, o13 = vZeroH, o14 = vZeroH, o15 = vZeroH;
        for (u32 kb = 0; kb < nKb; ++kb) {
            const float16_t *pk = pp + kb * 64u;
            float16x8_t vp0 = vld1q_f16(pk + 0),  vp1 = vld1q_f16(pk + 8);
            float16x8_t vp2 = vld1q_f16(pk + 16), vp3 = vld1q_f16(pk + 24);
            float16x8_t vp4 = vld1q_f16(pk + 32), vp5 = vld1q_f16(pk + 40);
            float16x8_t vp6 = vld1q_f16(pk + 48), vp7 = vld1q_f16(pk + 56);
            const u32 kBase = kb * 4u;
            #define PF70_PV2A_LANE(L) do { \
                float16x8_t vv = vld1q_f16(reinterpret_cast<const float16_t*>(vPtrs[kBase + (L)]) + c); \
                o0  = vfmaq_laneq_f16(o0,  vv, vp0, (L));     o1  = vfmaq_laneq_f16(o1,  vv, vp0, (L) + 4); \
                o2  = vfmaq_laneq_f16(o2,  vv, vp1, (L));     o3  = vfmaq_laneq_f16(o3,  vv, vp1, (L) + 4); \
                o4  = vfmaq_laneq_f16(o4,  vv, vp2, (L));     o5  = vfmaq_laneq_f16(o5,  vv, vp2, (L) + 4); \
                o6  = vfmaq_laneq_f16(o6,  vv, vp3, (L));     o7  = vfmaq_laneq_f16(o7,  vv, vp3, (L) + 4); \
                o8  = vfmaq_laneq_f16(o8,  vv, vp4, (L));     o9  = vfmaq_laneq_f16(o9,  vv, vp4, (L) + 4); \
                o10 = vfmaq_laneq_f16(o10, vv, vp5, (L));     o11 = vfmaq_laneq_f16(o11, vv, vp5, (L) + 4); \
                o12 = vfmaq_laneq_f16(o12, vv, vp6, (L));     o13 = vfmaq_laneq_f16(o13, vv, vp6, (L) + 4); \
                o14 = vfmaq_laneq_f16(o14, vv, vp7, (L));     o15 = vfmaq_laneq_f16(o15, vv, vp7, (L) + 4); \
            } while (0)
            PF70_PV2A_LANE(0); PF70_PV2A_LANE(1); PF70_PV2A_LANE(2); PF70_PV2A_LANE(3);
            #undef PF70_PV2A_LANE
        }
        if (ftA) {
            vst1q_f16(outAP + 0 * 256u + c, o0); vst1q_f16(outAP + 1 * 256u + c, o1);
            vst1q_f16(outAP + 2 * 256u + c, o2); vst1q_f16(outAP + 3 * 256u + c, o3);
            vst1q_f16(outAP + 4 * 256u + c, o4); vst1q_f16(outAP + 5 * 256u + c, o5);
            vst1q_f16(outAP + 6 * 256u + c, o6); vst1q_f16(outAP + 7 * 256u + c, o7);
        } else {
            #define PF70_FMA_A(R, OV) vst1q_f16(outAP + (R) * 256u + c, vfmaq_f16((OV), vld1q_f16(outAP + (R) * 256u + c), alH[(R)]))
            PF70_FMA_A(0, o0); PF70_FMA_A(1, o1); PF70_FMA_A(2, o2); PF70_FMA_A(3, o3);
            PF70_FMA_A(4, o4); PF70_FMA_A(5, o5); PF70_FMA_A(6, o6); PF70_FMA_A(7, o7);
            #undef PF70_FMA_A
        }
        if (ftB) {
            vst1q_f16(outBP + 0 * 256u + c, o8);  vst1q_f16(outBP + 1 * 256u + c, o9);
            vst1q_f16(outBP + 2 * 256u + c, o10); vst1q_f16(outBP + 3 * 256u + c, o11);
            vst1q_f16(outBP + 4 * 256u + c, o12); vst1q_f16(outBP + 5 * 256u + c, o13);
            vst1q_f16(outBP + 6 * 256u + c, o14); vst1q_f16(outBP + 7 * 256u + c, o15);
        } else {
            #define PF70_FMA_B(R, OV) vst1q_f16(outBP + (R) * 256u + c, vfmaq_f16((OV), vld1q_f16(outBP + (R) * 256u + c), alH[(R) + 8]))
            PF70_FMA_B(0, o8);  PF70_FMA_B(1, o9);  PF70_FMA_B(2, o10); PF70_FMA_B(3, o11);
            PF70_FMA_B(4, o12); PF70_FMA_B(5, o13); PF70_FMA_B(6, o14); PF70_FMA_B(7, o15);
            #undef PF70_FMA_B
        }
    }
#else
    for (u32 r = 0; r < 16u; ++r) {
        const bool sideB = (r >= 8u);
        Half *orow = (sideB ? outB : outA) + (r & 7u) * 256u;
        const bool ft = sideB ? ftB : ftA;
        const float al = alpha16[r];
        const u32 pair = r >> 1;
        const u32 halfOff = (r & 1u) << 2;
        for (u32 c = 0; c < 256u; ++c) {
            float pv = 0.f;
            for (u32 kb = 0; kb < nKb; ++kb) {
                const Half *p4 = pGrp + kb * 64u + pair * 8u + halfOff;
                for (u32 t = 0; t < 4u; ++t) {
                    const u32 k = kb * 4u + t;
                    if (k < nKeys) pv += float(p4[t]) * float(vPtrs[k][c]);
                }
            }
            orow[c] = Half(ft ? pv : (al * float(orow[c]) + pv));
        }
    }
#endif
}
