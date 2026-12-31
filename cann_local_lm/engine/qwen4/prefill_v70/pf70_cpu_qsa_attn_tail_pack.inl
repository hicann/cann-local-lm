// Private modular unit included by pf70_cpu_qsa.h — do not include directly.

// Single-token QK^T + Softmax + PV (for causal diagonal tail & per-token unique sparse blocks, nKeys <= 24)
inline bool qkSoftmax1TokGqa8(const Half *__restrict__ q8, const Half *const *__restrict__ kPtrs, u32 nKeys,
                              Half *__restrict__ pOut, float *__restrict__ alphaF,
                              float *__restrict__ m8, float *__restrict__ l8) noexcept {
    alignas(64) float sBuf[8][24];
    const bool firstTile = (l8[0] == 0.f);

#if PF70_QSA_HAS_FP16_NEON
    const float16_t *qp = reinterpret_cast<const float16_t*>(q8);
    const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.f));
    auto hsumF16x8ToF32 = [](float16x8_t v) -> float {
        return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
    };
    u32 j = 0;
    for (; j + 6 <= nKeys; j += 6) {
        const float16_t *k0 = reinterpret_cast<const float16_t*>(kPtrs[j + 0]);
        const float16_t *k1 = reinterpret_cast<const float16_t*>(kPtrs[j + 1]);
        const float16_t *k2 = reinterpret_cast<const float16_t*>(kPtrs[j + 2]);
        const float16_t *k3 = reinterpret_cast<const float16_t*>(kPtrs[j + 3]);
        const float16_t *k4 = reinterpret_cast<const float16_t*>(kPtrs[j + 4]);
        const float16_t *k5 = reinterpret_cast<const float16_t*>(kPtrs[j + 5]);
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
            storeRow6(hg + 0, c00, c01, c02, c03, c04, c05);
            storeRow6(hg + 1, c10, c11, c12, c13, c14, c15);
            storeRow6(hg + 2, c20, c21, c22, c23, c24, c25);
            storeRow6(hg + 3, c30, c31, c32, c33, c34, c35);
        }
    }
    for (; j < nKeys; ++j) {
        const float16_t *k0 = reinterpret_cast<const float16_t*>(kPtrs[j]);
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
        sBuf[0][j] = hsumF16x8ToF32(a0); sBuf[1][j] = hsumF16x8ToF32(a1);
        sBuf[2][j] = hsumF16x8ToF32(a2); sBuf[3][j] = hsumF16x8ToF32(a3);
        sBuf[4][j] = hsumF16x8ToF32(a4); sBuf[5][j] = hsumF16x8ToF32(a5);
        sBuf[6][j] = hsumF16x8ToF32(a6); sBuf[7][j] = hsumF16x8ToF32(a7);
    }
    for (u32 hq = 0; hq < 8; ++hq) {
        float *sr = sBuf[hq];
        float mTile = -3.40282346e38f;
        u32 k = 0;
        if (nKeys >= 4) {
            float32x4_t vm = vdupq_n_f32(-3.40282346e38f);
            for (; k + 4 <= nKeys; k += 4) vm = vmaxq_f32(vm, vld1q_f32(sr + k));
            mTile = vmaxvq_f32(vm);
        }
        for (; k < nKeys; ++k) mTile = std::max(mTile, sr[k]);
        const float mOld = m8[hq];
        const float mNew = firstTile ? mTile : std::max(mOld, mTile);
        const float alpha = firstTile ? 0.f : (mNew == mOld ? 1.f : std::exp(mOld - mNew));
        m8[hq] = mNew;
        alphaF[hq] = alpha;
        const float32x4_t vShift = vdupq_n_f32(mNew + kLn8);
        float32x4_t vSum = vdupq_n_f32(0.f);
        float16_t *pr = reinterpret_cast<float16_t*>(pOut + hq * 24u);
        k = 0;
        for (; k + 8 <= nKeys; k += 8) {
            float32x4_t e0 = fastExpNeg4(vsubq_f32(vld1q_f32(sr + k + 0), vShift));
            float32x4_t e1 = fastExpNeg4(vsubq_f32(vld1q_f32(sr + k + 4), vShift));
            vSum = vaddq_f32(vSum, vaddq_f32(e0, e1));
            vst1q_f16(pr + k, vcombine_f16(vcvt_f16_f32(e0), vcvt_f16_f32(e1)));
        }
        float sumTile = vaddvq_f32(vSum);
        for (; k < nKeys; ++k) {
            float e = std::exp(sr[k] - mNew - kLn8);
            sumTile += e;
            pr[k] = static_cast<float16_t>(e);
        }
        l8[hq] = firstTile ? (sumTile * 8.f) : (alpha * l8[hq] + sumTile * 8.f);
    }
#else
    for (u32 hq = 0; hq < 8; ++hq) {
        const Half *qr = q8 + hq * 256u;
        float mTile = -3.40282346e38f;
        for (u32 j = 0; j < nKeys; ++j) {
            const Half *kr = kPtrs[j];
            float d = 0.f;
            for (u32 c = 0; c < 256; ++c) d += float(qr[c]) * float(kr[c]);
            sBuf[hq][j] = d;
            mTile = std::max(mTile, d);
        }
        const float mOld = m8[hq];
        const float mNew = firstTile ? mTile : std::max(mOld, mTile);
        const float alpha = firstTile ? 0.f : (mNew == mOld ? 1.f : std::exp(mOld - mNew));
        m8[hq] = mNew;
        alphaF[hq] = alpha;
        float sumTile = 0.f;
        Half *pr = pOut + hq * 24u;
        for (u32 j = 0; j < nKeys; ++j) {
            float e = std::exp(sBuf[hq][j] - mNew - kLn8);
            sumTile += e;
            pr[j] = Half(e);
        }
        l8[hq] = firstTile ? (sumTile * 8.f) : (alpha * l8[hq] + sumTile * 8.f);
    }
#endif
    return firstTile;
}

inline void pv1TokGqa8(const Half *__restrict__ pIn, const Half *const *__restrict__ vPtrs, u32 nKeys,
                       const float *__restrict__ alphaF, bool firstTile, Half *__restrict__ out8H) noexcept {
#if PF70_QSA_HAS_FP16_NEON
    const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.f));
    const float16_t *p0Base = reinterpret_cast<const float16_t*>(pIn + 0 * 24u);
    const float16_t *p1Base = reinterpret_cast<const float16_t*>(pIn + 1 * 24u);
    const float16_t *p2Base = reinterpret_cast<const float16_t*>(pIn + 2 * 24u);
    const float16_t *p3Base = reinterpret_cast<const float16_t*>(pIn + 3 * 24u);
    const float16_t *p4Base = reinterpret_cast<const float16_t*>(pIn + 4 * 24u);
    const float16_t *p5Base = reinterpret_cast<const float16_t*>(pIn + 5 * 24u);
    const float16_t *p6Base = reinterpret_cast<const float16_t*>(pIn + 6 * 24u);
    const float16_t *p7Base = reinterpret_cast<const float16_t*>(pIn + 7 * 24u);
    const float16x8_t alH[8] = {
        vdupq_n_f16(static_cast<float16_t>(alphaF[0])), vdupq_n_f16(static_cast<float16_t>(alphaF[1])),
        vdupq_n_f16(static_cast<float16_t>(alphaF[2])), vdupq_n_f16(static_cast<float16_t>(alphaF[3])),
        vdupq_n_f16(static_cast<float16_t>(alphaF[4])), vdupq_n_f16(static_cast<float16_t>(alphaF[5])),
        vdupq_n_f16(static_cast<float16_t>(alphaF[6])), vdupq_n_f16(static_cast<float16_t>(alphaF[7])),
    };
    float16_t *outP = reinterpret_cast<float16_t*>(out8H);
    for (u32 c = 0; c < 256; c += 16) {
        float16x8_t o0l = vZeroH, o0h = vZeroH, o1l = vZeroH, o1h = vZeroH;
        float16x8_t o2l = vZeroH, o2h = vZeroH, o3l = vZeroH, o3h = vZeroH;
        float16x8_t o4l = vZeroH, o4h = vZeroH, o5l = vZeroH, o5h = vZeroH;
        float16x8_t o6l = vZeroH, o6h = vZeroH, o7l = vZeroH, o7h = vZeroH;
        u32 k = 0;
        for (; k + 8 <= nKeys; k += 8) {
            float16x8_t vp0 = vld1q_f16(p0Base + k), vp1 = vld1q_f16(p1Base + k);
            float16x8_t vp2 = vld1q_f16(p2Base + k), vp3 = vld1q_f16(p3Base + k);
            float16x8_t vp4 = vld1q_f16(p4Base + k), vp5 = vld1q_f16(p5Base + k);
            float16x8_t vp6 = vld1q_f16(p6Base + k), vp7 = vld1q_f16(p7Base + k);
            #define PF70_PV1_LANE(L) do { \
                const float16_t *vrow = reinterpret_cast<const float16_t*>(vPtrs[k + (L)]) + c; \
                float16x8_t vl = vld1q_f16(vrow), vh = vld1q_f16(vrow + 8); \
                o0l = vfmaq_laneq_f16(o0l, vl, vp0, L); o0h = vfmaq_laneq_f16(o0h, vh, vp0, L); \
                o1l = vfmaq_laneq_f16(o1l, vl, vp1, L); o1h = vfmaq_laneq_f16(o1h, vh, vp1, L); \
                o2l = vfmaq_laneq_f16(o2l, vl, vp2, L); o2h = vfmaq_laneq_f16(o2h, vh, vp2, L); \
                o3l = vfmaq_laneq_f16(o3l, vl, vp3, L); o3h = vfmaq_laneq_f16(o3h, vh, vp3, L); \
                o4l = vfmaq_laneq_f16(o4l, vl, vp4, L); o4h = vfmaq_laneq_f16(o4h, vh, vp4, L); \
                o5l = vfmaq_laneq_f16(o5l, vl, vp5, L); o5h = vfmaq_laneq_f16(o5h, vh, vp5, L); \
                o6l = vfmaq_laneq_f16(o6l, vl, vp6, L); o6h = vfmaq_laneq_f16(o6h, vh, vp6, L); \
                o7l = vfmaq_laneq_f16(o7l, vl, vp7, L); o7h = vfmaq_laneq_f16(o7h, vh, vp7, L); \
            } while (0)
            PF70_PV1_LANE(0); PF70_PV1_LANE(1); PF70_PV1_LANE(2); PF70_PV1_LANE(3);
            PF70_PV1_LANE(4); PF70_PV1_LANE(5); PF70_PV1_LANE(6); PF70_PV1_LANE(7);
            #undef PF70_PV1_LANE
        }
        for (; k < nKeys; ++k) {
            const float16_t *vrow = reinterpret_cast<const float16_t*>(vPtrs[k]) + c;
            float16x8_t vl = vld1q_f16(vrow), vh = vld1q_f16(vrow + 8);
            o0l = vfmaq_n_f16(o0l, vl, p0Base[k]); o0h = vfmaq_n_f16(o0h, vh, p0Base[k]);
            o1l = vfmaq_n_f16(o1l, vl, p1Base[k]); o1h = vfmaq_n_f16(o1h, vh, p1Base[k]);
            o2l = vfmaq_n_f16(o2l, vl, p2Base[k]); o2h = vfmaq_n_f16(o2h, vh, p2Base[k]);
            o3l = vfmaq_n_f16(o3l, vl, p3Base[k]); o3h = vfmaq_n_f16(o3h, vh, p3Base[k]);
            o4l = vfmaq_n_f16(o4l, vl, p4Base[k]); o4h = vfmaq_n_f16(o4h, vh, p4Base[k]);
            o5l = vfmaq_n_f16(o5l, vl, p5Base[k]); o5h = vfmaq_n_f16(o5h, vh, p5Base[k]);
            o6l = vfmaq_n_f16(o6l, vl, p6Base[k]); o6h = vfmaq_n_f16(o6h, vh, p6Base[k]);
            o7l = vfmaq_n_f16(o7l, vl, p7Base[k]); o7h = vfmaq_n_f16(o7h, vh, p7Base[k]);
        }
        auto accOut16 = [&](u32 hq, float16x8_t pl, float16x8_t ph) {
            float16_t *dst = outP + hq * 256u + c;
            if (firstTile) {
                vst1q_f16(dst + 0, pl); vst1q_f16(dst + 8, ph);
            } else {
                vst1q_f16(dst + 0, vfmaq_f16(pl, vld1q_f16(dst + 0), alH[hq]));
                vst1q_f16(dst + 8, vfmaq_f16(ph, vld1q_f16(dst + 8), alH[hq]));
            }
        };
        accOut16(0, o0l, o0h); accOut16(1, o1l, o1h); accOut16(2, o2l, o2h); accOut16(3, o3l, o3h);
        accOut16(4, o4l, o4h); accOut16(5, o5l, o5h); accOut16(6, o6l, o6h); accOut16(7, o7l, o7h);
    }
#else
    for (u32 hq = 0; hq < 8; ++hq) {
        const Half *pr = pIn + hq * 24u;
        Half *orow = out8H + hq * 256u;
        const float al = alphaF[hq];
        for (u32 c = 0; c < 256; ++c) {
            float pv = 0.f;
            for (u32 j = 0; j < nKeys; ++j) pv += float(pr[j]) * float(vPtrs[j][c]);
            orow[c] = Half(firstTile ? pv : (al * float(orow[c]) + pv));
        }
    }
#endif
}

// Apply (8.0/l8[hq]) * sigmoid(gate) to FP16 out8H[0..7][256] -> gated8[0..7][256] FP32 and return peak abs
inline float applyOutGate8(float *__restrict__ gated8, const Half *__restrict__ out8H,
                           const float *__restrict__ l8, const Half *__restrict__ apBase,
                           u32 firstHead, u32 m) noexcept {
    float peak = 1.e-6f;
#if PF70_QSA_HAS_FP16_NEON
    float32x4_t vPeak = vdupq_n_f32(1.e-6f);
    for (u32 hq = 0; hq < 8; ++hq) {
        const u32 head = firstHead + hq;
        const float invL = 8.f / std::max(l8[hq], 1.e-12f);
        const float32x4_t vInvL = vdupq_n_f32(invL);
        const float16_t *oSrc = reinterpret_cast<const float16_t*>(out8H + hq * 256u);
        const float16_t *gSrc = reinterpret_cast<const float16_t*>(
            apBase + (size_t(2u * head + 1u) * 4096ULL + size_t(m)) * 256ULL);
        float *dst = gated8 + hq * 256u;
        for (u32 c = 0; c < 256; c += 8) {
            float16x8_t oh = vld1q_f16(oSrc + c);
            float16x8_t gh = vld1q_f16(gSrc + c);
            float32x4_t o0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(oh)),  vInvL);
            float32x4_t o1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(oh)), vInvL);
            float32x4_t g0 = fastSigmoid4(vcvt_f32_f16(vget_low_f16(gh)));
            float32x4_t g1 = fastSigmoid4(vcvt_f32_f16(vget_high_f16(gh)));
            float32x4_t y0 = vmulq_f32(o0, g0);
            float32x4_t y1 = vmulq_f32(o1, g1);
            vst1q_f32(dst + c,     y0);
            vst1q_f32(dst + c + 4, y1);
            vPeak = vmaxq_f32(vPeak, vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1)));
        }
    }
    peak = vmaxvq_f32(vPeak);
#else
    for (u32 hq = 0; hq < 8; ++hq) {
        const u32 head = firstHead + hq;
        const float invL = 8.f / std::max(l8[hq], 1.e-12f);
        const Half *oSrc = out8H + hq * 256u;
        const Half *gSrc = apBase + (size_t(2u * head + 1u) * 4096ULL + size_t(m)) * 256ULL;
        float *dst = gated8 + hq * 256u;
        for (u32 c = 0; c < 256; ++c) {
            float y = float(oSrc[c]) * invL * sigmoidScalar(float(gSrc[c]));
            dst[c] = y;
            peak = std::max(peak, std::abs(y));
        }
    }
#endif
    return peak;
}

// Quantize & pack 1 row [16 heads, 256] FP32 -> INT8 NZ in Act (232 MiB) + Sc4[m]
inline void quantizeRowToActNz(const float *__restrict__ gated16, float peak, u32 m,
                               int8_t *__restrict__ actDst, float *__restrict__ sc4Dst) noexcept {
    const float sc = peak / 127.f;
    const float invSc = 127.f / peak;
    sc4Dst[m] = sc;
    const u32 panel = m >> 7;
    const u32 rowInPanel = m & 127u;
#if PF70_HAS_NEON
    const float32x4_t vInv = vdupq_n_f32(invSc);
    const float32x4_t vLo  = vdupq_n_f32(-127.f);
    const float32x4_t vHi  = vdupq_n_f32(127.f);
    for (u32 head = 0; head < 16; ++head) {
        const u32 ks = head >> 1;
        const u32 kbBase = (head & 1u) << 3;
        int8_t *rowBase = actDst + (ks * 32u + panel) * 65536u + rowInPanel * 32u;
        const float *src = gated16 + head * 256u;
        for (u32 b = 0; b < 8; ++b) {
            const float *s32 = src + b * 32u;
            int8_t *d32 = rowBase + (kbBase + b) * 4096u;
            int32x4_t q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 0),  vInv), vLo), vHi));
            int32x4_t q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 4),  vInv), vLo), vHi));
            int32x4_t q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 8),  vInv), vLo), vHi));
            int32x4_t q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 12), vInv), vLo), vHi));
            vst1q_s8(d32, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                                      vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))));
            int32x4_t q4 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 16), vInv), vLo), vHi));
            int32x4_t q5 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 20), vInv), vLo), vHi));
            int32x4_t q6 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 24), vInv), vLo), vHi));
            int32x4_t q7 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 28), vInv), vLo), vHi));
            vst1q_s8(d32 + 16, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                                           vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))));
        }
    }
#else
    for (u32 head = 0; head < 16; ++head) {
        const u32 ks = head >> 1;
        const u32 kbBase = (head & 1u) << 3;
        int8_t *rowBase = actDst + (ks * 32u + panel) * 65536u + rowInPanel * 32u;
        const float *src = gated16 + head * 256u;
        for (u32 b = 0; b < 8; ++b) {
            int8_t *d32 = rowBase + (kbBase + b) * 4096u;
            for (u32 i = 0; i < 32; ++i) {
                float v = std::clamp(src[b * 32u + i] * invSc, -127.f, 127.f);
                d32[i] = static_cast<int8_t>(std::nearbyint(v));
            }
        }
    }
#endif
}

// Wave-7 Sequential 4-row Quantize & Pack [4][16][256] FP32 -> INT8 NZ in Act (128B contiguous stores!) + Sc4
inline void quantize4RowsToActNz(const float gatedBatch[4][16][256], const float rowPeaks[4], u32 mb,
                                 int8_t *__restrict__ actDst, float *__restrict__ sc4Dst) noexcept {
    float invSc[4];
    for (u32 r = 0; r < 4; ++r) {
        sc4Dst[mb + r] = rowPeaks[r] / 127.f;
        invSc[r] = 127.f / rowPeaks[r];
    }
    const u32 panel = mb >> 7;
    const u32 rowInPanel = mb & 127u;
#if PF70_HAS_NEON
    const float32x4_t vInv[4] = {
        vdupq_n_f32(invSc[0]), vdupq_n_f32(invSc[1]), vdupq_n_f32(invSc[2]), vdupq_n_f32(invSc[3])
    };
    const float32x4_t vLo = vdupq_n_f32(-127.f);
    const float32x4_t vHi = vdupq_n_f32(127.f);
    for (u32 head = 0; head < 16; ++head) {
        const u32 ks = head >> 1;
        const u32 kbBase = (head & 1u) << 3;
        int8_t *blkBase = actDst + (ks * 32u + panel) * 65536u + rowInPanel * 32u;
        for (u32 b = 0; b < 8; ++b) {
            int8_t *dBase = blkBase + (kbBase + b) * 4096u;
            for (u32 r = 0; r < 4; ++r) {
                const float *s32 = gatedBatch[r][head] + b * 32u;
                int8_t *d32 = dBase + r * 32u;
                const float32x4_t vi = vInv[r];
                int32x4_t q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 0),  vi), vLo), vHi));
                int32x4_t q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 4),  vi), vLo), vHi));
                int32x4_t q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 8),  vi), vLo), vHi));
                int32x4_t q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 12), vi), vLo), vHi));
                vst1q_s8(d32, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                                          vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))));
                int32x4_t q4 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 16), vi), vLo), vHi));
                int32x4_t q5 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 20), vi), vLo), vHi));
                int32x4_t q6 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 24), vi), vLo), vHi));
                int32x4_t q7 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 28), vi), vLo), vHi));
                vst1q_s8(d32 + 16, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                                               vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))));
            }
        }
    }
#else
    for (u32 r = 0; r < 4; ++r) quantizeRowToActNz(gatedBatch[r][0], rowPeaks[r], mb + r, actDst, sc4Dst);
#endif
}

// Helper: split sorted a[0..nA) and b[0..nB) into common[0..nCom), onlyA[0..nOA), onlyB[0..nOB)
inline void intersectPair(const uint16_t *a, u32 nA, const uint16_t *b, u32 nB,
                          uint16_t *com, u32 &nCom, uint16_t *onlyA, u32 &nOA,
                          uint16_t *onlyB, u32 &nOB) noexcept {
    u32 ia = 0, ib = 0;
    nCom = nOA = nOB = 0;
    while (ia < nA && ib < nB) {
        if (a[ia] == b[ib])      { com[nCom++] = a[ia]; ++ia; ++ib; }
        else if (a[ia] < b[ib])  { onlyA[nOA++] = a[ia++]; }
        else                     { onlyB[nOB++] = b[ib++]; }
    }
    while (ia < nA) onlyA[nOA++] = a[ia++];
    while (ib < nB) onlyB[nOB++] = b[ib++];
}
