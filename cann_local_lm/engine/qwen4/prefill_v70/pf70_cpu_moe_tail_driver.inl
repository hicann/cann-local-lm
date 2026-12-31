// Private modular unit included by pf70_cpu_moe.h — do not include directly.

struct TailScratch {
    static constexpr u32 kAInHalfStride  = 1088u; // 1024 + 64 (17 cachelines, coprime w/ 4-way 64 KiB L1D!)
    static constexpr u32 kActHalfStride  = 320u;  // 256  + 64 (5 cachelines, coprime!)
    static constexpr u32 kGuRowStride    = 528u;  // 512  + 16 floats (33 cachelines, coprime!)
    static constexpr u32 kDownRowStride  = 272u;  // 256  + 16 floats (17 cachelines, coprime!)
    std::vector<int8_t> aEven, aOdd, actEven, actOdd;
    std::vector<float> rowSc, gsumIn, gateBuf, upBuf, actSc, gsumAct, yTile;
    void reserveFor(u32 count, bool isW3) {
        aEven.resize(size_t(count) * kAInHalfStride);
        aOdd.resize(size_t(count) * kAInHalfStride);
        rowSc.resize(count);
        if (isW3) gsumIn.resize(size_t(count) * 16u);
        gateBuf.resize(size_t(count) * kGuRowStride);
        upBuf.resize(size_t(count) * kGuRowStride);
        actEven.resize(size_t(count) * kActHalfStride);
        actOdd.resize(size_t(count) * kActHalfStride);
        actSc.resize(count);
        if (isW3) gsumAct.resize(size_t(count) * 4u);
        yTile.resize(size_t(count) * kDownRowStride);
    }
};

// Unpack a single token's 2048-byte row from PF70_A8_2K NZ layout -> contiguous 2048 bytes.
inline void extractA2NzRow(const int8_t *__restrict__ a2Nz, u32 tok, int8_t *__restrict__ dst) noexcept {
    const int8_t *__restrict__ tokBase = a2Nz + size_t(tok >> 7) * 65536u + size_t(tok & 127u) * 32u;
    for (u32 ks = 0; ks < 4u; ++ks) {
        const int8_t *__restrict__ spBase = tokBase + size_t(ks) * 2097152u;
        int8_t *__restrict__ dstSp = dst + size_t(ks) * 512u;
        for (u32 kb = 0; kb < 16u; ++kb) {
            const int8_t *__restrict__ src = spBase + size_t(kb) * 4096u;
#if PF70_HAS_NEON
            vst1q_s8(dstSp + kb * 32u,       vld1q_s8(src));
            vst1q_s8(dstSp + kb * 32u + 16u, vld1q_s8(src + 16u));
#else
            std::memcpy(dstSp + kb * 32u, src, 32u);
#endif
        }
    }
}

// Fused single-pass NZ gather + deinterleave (aEven[1024], aOdd[1024]) + optional 16x128 group sums (gsumIn[16])!
// Eliminates intermediate nzRowBuf[2048] write + 2 re-reads per token!
inline void extractDeintAndSumA2NzRow(const int8_t *__restrict__ a2Nz, u32 tok,
                                      int8_t *__restrict__ dstEven, int8_t *__restrict__ dstOdd,
                                      float *__restrict__ gsumOut) noexcept {
    const int8_t *__restrict__ tokBase = a2Nz + size_t(tok >> 7) * 65536u + size_t(tok & 127u) * 32u;
    for (u32 ks = 0; ks < 4u; ++ks) {
        const int8_t *__restrict__ spBase = tokBase + size_t(ks) * 2097152u;
        int8_t *__restrict__ eSp = dstEven + size_t(ks) * 256u;
        int8_t *__restrict__ oSp = dstOdd  + size_t(ks) * 256u;
        for (u32 g4 = 0; g4 < 4u; ++g4) {
#if PF70_HAS_NEON
            int16x8_t gAcc0 = vdupq_n_s16(0), gAcc1 = vdupq_n_s16(0);
            for (u32 b = 0; b < 4u; ++b) {
                const u32 kb = g4 * 4u + b;
                const int8_t *__restrict__ src = spBase + size_t(kb) * 4096u;
                if (kb + 2u < 16u) __builtin_prefetch(spBase + size_t(kb + 2u) * 4096u, 0, 0);
                int8x16_t a0 = vld1q_s8(src);
                int8x16_t a1 = vld1q_s8(src + 16u);
                vst1q_s8(eSp + kb * 16u, vuzp1q_s8(a0, a1));
                vst1q_s8(oSp + kb * 16u, vuzp2q_s8(a0, a1));
                if (gsumOut) {
                    gAcc0 = vpadalq_s8(gAcc0, a0);
                    gAcc1 = vpadalq_s8(gAcc1, a1);
                }
            }
            if (gsumOut) gsumOut[ks * 4u + g4] = float(vaddlvq_s16(vaddq_s16(gAcc0, gAcc1))) * (1.f / 16.f);
#else
            int32_t sum = 0;
            for (u32 b = 0; b < 4u; ++b) {
                const u32 kb = g4 * 4u + b;
                const int8_t *__restrict__ src = spBase + size_t(kb) * 4096u;
                for (u32 i = 0; i < 32u; i += 2u) {
                    eSp[kb * 16u + (i >> 1)] = src[i];
                    oSp[kb * 16u + (i >> 1)] = src[i + 1u];
                    sum += int32_t(src[i]) + int32_t(src[i + 1u]);
                }
            }
            if (gsumOut) gsumOut[ks * 4u + g4] = float(sum) * (1.f / 16.f);
#endif
        }
    }
}

// Compute one routed expert's [count, 2048] FP16 output (stored as uint16_t bits matching NPU routed output!)
inline void runOneRoutedExpertCpu(u32 expertId, u32 count, bool isW3,
                                  const uint8_t *__restrict__ layerBank,
                                  const csr::Assignment *__restrict__ assigns,
                                  const int8_t *__restrict__ a2Src,
                                  const float *__restrict__ s2,
                                  uint16_t *__restrict__ outF16Bits,
                                  TailScratch &scBuf,
                                  bool a2IsNz = false,
                                  u32 splitTok = 0u,
                                  const int8_t *__restrict__ a2Src1 = nullptr,
                                  const float *__restrict__ s2_1 = nullptr) {
    if (!count) return;
    scBuf.reserveFor(count, isW3);
    auto &aEven   = scBuf.aEven;
    auto &aOdd    = scBuf.aOdd;
    auto &rowSc   = scBuf.rowSc;
    auto &gsumIn  = scBuf.gsumIn;
    auto &gateBuf = scBuf.gateBuf;
    auto &upBuf   = scBuf.upBuf;
    auto &actEven = scBuf.actEven;
    auto &actOdd  = scBuf.actOdd;
    auto &actSc   = scBuf.actSc;
    auto &gsumAct = scBuf.gsumAct;
    auto &yTile   = scBuf.yTile;

    constexpr u32 kAStr  = TailScratch::kAInHalfStride;
    constexpr u32 kAcStr = TailScratch::kActHalfStride;
    constexpr u32 kGuStr = TailScratch::kGuRowStride;
    constexpr u32 kDnStr = TailScratch::kDownRowStride;

    for (u32 r = 0; r < count; ++r) {
        const u32 tok = assigns[r].token;
        const bool inChunk1 = (splitTok > 0u && tok >= splitTok);
        const u32 localTok = inChunk1 ? (tok - splitTok) : tok;
        const int8_t *curA2 = inChunk1 ? a2Src1 : a2Src;
        const float  *curS2 = inChunk1 ? s2_1   : s2;
        rowSc[r] = curS2[localTok];
        if (a2IsNz) {
            extractDeintAndSumA2NzRow(curA2, localTok,
                                      aEven.data() + size_t(r) * kAStr,
                                      aOdd.data()  + size_t(r) * kAStr,
                                      isW3 ? (gsumIn.data() + size_t(r) * 16u) : nullptr);
        } else {
            const int8_t *src = curA2 + size_t(localTok) * 2048u;
            deinterleaveRowS8(src, 2048u, aEven.data() + size_t(r) * kAStr, aOdd.data() + size_t(r) * kAStr);
            if (isW3) {
                float *gs = gsumIn.data() + size_t(r) * 16u;
                for (u32 g = 0; g < 16u; ++g) {
#if PF70_HAS_NEON
                    gs[g] = sumS8x128Div16(src + g * 128u);
#else
                    int32_t sum = 0;
                    const int8_t *p = src + g * 128u;
                    for (u32 k = 0; k < 128u; ++k) sum += int32_t(p[k]);
                    gs[g] = float(sum) * (1.f / 16.f);
#endif
                }
            }
        }
    }

    if (!isW3) {
        const uint8_t *base = layerBank + size_t(expertId) * kSymW4Exp;
        for (u32 nt = 0; nt < 4u; ++nt) {
            float *dst = (nt < 2u) ? (gateBuf.data() + nt * 256u) : (upBuf.data() + (nt - 2u) * 256u);
            for (u32 ks = 0; ks < 4u; ++ks) {
                const uint8_t *ch = base + size_t(nt * 2u + ks / 2u) * kW4Chunk;
                const uint8_t *spW = ch + (ks & 1u) * 65536u;
                const uint16_t *spS = reinterpret_cast<const uint16_t*>(ch + 131072u + (ks & 1u) * 2048u);
                for (u32 g = 0; g < 4u; ++g) {
                    const u32 gIdx = ks * 4u + g;
                    w4GroupAccumDeint<true>(aEven.data() + gIdx * 64u, aOdd.data() + gIdx * 64u,
                                            count, kAStr, spW + g * 16384u, spS + g * 256u,
                                            dst, kGuStr, gIdx == 0u);
                }
            }
        }
    } else {
        const uint8_t *base = layerBank + size_t(expertId) * kW3Exp;
        const uint16_t *mTail = reinterpret_cast<const uint16_t*>(base + 12u * kW3Chunk);
        for (u32 nt = 0; nt < 4u; ++nt) {
            float *dst = (nt < 2u) ? (gateBuf.data() + nt * 256u) : (upBuf.data() + (nt - 2u) * 256u);
            const uint8_t *ntBase = base + size_t(nt) * 2u * kW3Chunk;
            for (u32 gIdx = 0; gIdx < 16u; ++gIdx) {
                const uint8_t *grp = ntBase + size_t(gIdx) * kW3Grp;
                const uint8_t *nextGrp = (gIdx + 1u < 16u) ? (grp + kW3Grp)
                                       : ((nt + 1u < 4u) ? (base + size_t(nt + 1u) * 2u * kW3Chunk) : nullptr);
                w3GroupAccumDeint(aEven.data() + gIdx * 64u, aOdd.data() + gIdx * 64u,
                                  count, kAStr, grp, dst, kGuStr, gIdx == 0u, nextGrp);
            }
            // Add M_Gate / M_Up: [16 n1][16 n0][16 g] == contiguous [256 n][16 g] FP16 (min * 16.0)
            // Zero 16 KiB mF32 stack buffer: convert 4 n-rows of FP16 -> FP32 in registers & FMA across count rows!
            const uint16_t *mTile = mTail + size_t(nt) * 4096u;
#if PF70_HAS_NEON
            for (u32 n = 0; n < 256u; n += 4u) {
                float16x8_t h0a = vreinterpretq_f16_u16(vld1q_u16(mTile + (n + 0u) * 16u));
                float16x8_t h0b = vreinterpretq_f16_u16(vld1q_u16(mTile + (n + 0u) * 16u + 8u));
                float16x8_t h1a = vreinterpretq_f16_u16(vld1q_u16(mTile + (n + 1u) * 16u));
                float16x8_t h1b = vreinterpretq_f16_u16(vld1q_u16(mTile + (n + 1u) * 16u + 8u));
                float16x8_t h2a = vreinterpretq_f16_u16(vld1q_u16(mTile + (n + 2u) * 16u));
                float16x8_t h2b = vreinterpretq_f16_u16(vld1q_u16(mTile + (n + 2u) * 16u + 8u));
                float16x8_t h3a = vreinterpretq_f16_u16(vld1q_u16(mTile + (n + 3u) * 16u));
                float16x8_t h3b = vreinterpretq_f16_u16(vld1q_u16(mTile + (n + 3u) * 16u + 8u));
                float32x4_t m00 = vcvt_f32_f16(vget_low_f16(h0a)), m01 = vcvt_f32_f16(vget_high_f16(h0a));
                float32x4_t m02 = vcvt_f32_f16(vget_low_f16(h0b)), m03 = vcvt_f32_f16(vget_high_f16(h0b));
                float32x4_t m10 = vcvt_f32_f16(vget_low_f16(h1a)), m11 = vcvt_f32_f16(vget_high_f16(h1a));
                float32x4_t m12 = vcvt_f32_f16(vget_low_f16(h1b)), m13 = vcvt_f32_f16(vget_high_f16(h1b));
                float32x4_t m20 = vcvt_f32_f16(vget_low_f16(h2a)), m21 = vcvt_f32_f16(vget_high_f16(h2a));
                float32x4_t m22 = vcvt_f32_f16(vget_low_f16(h2b)), m23 = vcvt_f32_f16(vget_high_f16(h2b));
                float32x4_t m30 = vcvt_f32_f16(vget_low_f16(h3a)), m31 = vcvt_f32_f16(vget_high_f16(h3a));
                float32x4_t m32 = vcvt_f32_f16(vget_low_f16(h3b)), m33 = vcvt_f32_f16(vget_high_f16(h3b));
                for (u32 r = 0; r < count; ++r) {
                    const float *gs = gsumIn.data() + size_t(r) * 16u;
                    float32x4_t g0 = vld1q_f32(gs + 0u), g1 = vld1q_f32(gs + 4u);
                    float32x4_t g2 = vld1q_f32(gs + 8u), g3 = vld1q_f32(gs + 12u);
                    float32x4_t a0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(g0, m00), g1, m01), g2, m02), g3, m03);
                    float32x4_t a1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(g0, m10), g1, m11), g2, m12), g3, m13);
                    float32x4_t a2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(g0, m20), g1, m21), g2, m22), g3, m23);
                    float32x4_t a3 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(g0, m30), g1, m31), g2, m32), g3, m33);
                    float32x4_t sum4 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                    float *yr = dst + size_t(r) * kGuStr + n;
                    vst1q_f32(yr, vaddq_f32(vld1q_f32(yr), sum4));
                }
            }
#else
            alignas(64) float mF32[256u * 16u];
            for (u32 n = 0; n < 256u; ++n) {
                const uint16_t *mn = mTile + n * 16u;
                for (u32 g = 0; g < 16u; ++g) mF32[n * 16u + g] = fp16BitsToF32(mn[g]);
            }
            for (u32 r = 0; r < count; ++r) {
                const float *gs = gsumIn.data() + size_t(r) * 16u;
                float *yr = dst + size_t(r) * kGuStr;
                for (u32 n = 0; n < 256u; ++n) {
                    const float *mn = mF32 + n * 16u;
                    float add = 0.f;
                    for (u32 g = 0; g < 16u; ++g) add += gs[g] * mn[g];
                    yr[n] += add;
                }
            }
#endif
        }
    }

    // SwiGLU + row-wise A8 quant + deinterleave + optional W3 gsumAct (fully NEON-vectorized!)
    alignas(64) int8_t actQRow[512];

    for (u32 r = 0; r < count; ++r) {
        const float rs = rowSc[r];
        float *gr = gateBuf.data() + size_t(r) * kGuStr;
        const float *ur = upBuf.data() + size_t(r) * kGuStr;
        float mx = 0.f;
#if PF70_HAS_NEON
        const float32x4_t vrs = vdupq_n_f32(rs);
        const float32x4_t vf16Lo = vdupq_n_f32(-65504.f), vf16Hi = vdupq_n_f32(65504.f);
        float32x4_t vmx0 = vdupq_n_f32(0.f), vmx1 = vdupq_n_f32(0.f);
        for (u32 c = 0; c < 512u; c += 8u) {
            float32x4_t g0 = vcvt_f32_f16(vcvt_f16_f32(vminq_f32(vf16Hi, vmaxq_f32(vf16Lo, vmulq_f32(vld1q_f32(gr + c),      vrs)))));
            float32x4_t u0 = vcvt_f32_f16(vcvt_f16_f32(vminq_f32(vf16Hi, vmaxq_f32(vf16Lo, vmulq_f32(vld1q_f32(ur + c),      vrs)))));
            float32x4_t g1 = vcvt_f32_f16(vcvt_f16_f32(vminq_f32(vf16Hi, vmaxq_f32(vf16Lo, vmulq_f32(vld1q_f32(gr + c + 4u), vrs)))));
            float32x4_t u1 = vcvt_f32_f16(vcvt_f16_f32(vminq_f32(vf16Hi, vmaxq_f32(vf16Lo, vmulq_f32(vld1q_f32(ur + c + 4u), vrs)))));
            float32x4_t v0 = vmulq_f32(siluF32x4(g0), u0);
            float32x4_t v1 = vmulq_f32(siluF32x4(g1), u1);
            vst1q_f32(gr + c,      v0);
            vst1q_f32(gr + c + 4u, v1);
            vmx0 = vmaxq_f32(vmx0, vabsq_f32(v0));
            vmx1 = vmaxq_f32(vmx1, vabsq_f32(v1));
        }
        mx = vmaxvq_f32(vmaxq_f32(vmx0, vmx1));
#else
        for (u32 c = 0; c < 512u; ++c) {
            float gv = float(_Float16(gr[c] * rs));
            float uv = float(_Float16(ur[c] * rs));
            float v = siluF32(gv) * uv;
            gr[c] = v;
            float av = std::abs(v);
            if (av > mx) mx = av;
        }
#endif
        const float sc = (mx > 1.e-6f ? mx : 1.e-6f) * (1.f / 127.f);
        const float inv = 1.f / sc;
        actSc[r] = sc;
#if PF70_HAS_NEON
        const float32x4_t vinv = vdupq_n_f32(inv);
        const float32x4_t vlo = vdupq_n_f32(-127.f), vhi = vdupq_n_f32(127.f);
        int8_t *aeDst = actEven.data() + size_t(r) * kAcStr;
        int8_t *aoDst = actOdd.data()  + size_t(r) * kAcStr;
        float *gs = isW3 ? (gsumAct.data() + size_t(r) * 4u) : nullptr;
        for (u32 g = 0; g < 4u; ++g) {
            int16x8_t gAcc0 = vdupq_n_s16(0), gAcc1 = vdupq_n_s16(0);
            for (u32 c = g * 128u; c < (g + 1u) * 128u; c += 32u) {
                auto quant16 = [&](const float *src) -> int8x16_t {
                    int32x4_t i0 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(src + 0u),  vinv))));
                    int32x4_t i1 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(src + 4u),  vinv))));
                    int32x4_t i2 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(src + 8u),  vinv))));
                    int32x4_t i3 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(src + 12u), vinv))));
                    return vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                       vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
                };
                int8x16_t q0 = quant16(gr + c);
                int8x16_t q1 = quant16(gr + c + 16u);
                vst1q_s8(aeDst + (c >> 1), vuzp1q_s8(q0, q1));
                vst1q_s8(aoDst + (c >> 1), vuzp2q_s8(q0, q1));
                if (isW3) {
                    gAcc0 = vpadalq_s8(gAcc0, q0);
                    gAcc1 = vpadalq_s8(gAcc1, q1);
                }
            }
            if (isW3) gs[g] = float(vaddlvq_s16(vaddq_s16(gAcc0, gAcc1))) * (1.f / 16.f);
        }
        (void)actQRow;
#else
        for (u32 c = 0; c < 512u; ++c) actQRow[c] = quantRint8(gr[c] * inv);
        deinterleaveRowS8(actQRow, 512u, actEven.data() + size_t(r) * kAcStr, actOdd.data() + size_t(r) * kAcStr);
        if (isW3) {
            float *gs = gsumAct.data() + size_t(r) * 4u;
            for (u32 g = 0; g < 4u; ++g) {
                int32_t sum = 0;
                for (u32 k = 0; k < 128u; ++k) sum += int32_t(actQRow[g * 128u + k]);
                gs[g] = float(sum) * (1.f / 16.f);
            }
        }
#endif
    }

    // Down: 8 N-tiles x 4 G128 groups -> FP16 output bits
    if (!isW3) {
        const uint8_t *base = layerBank + size_t(expertId) * kSymW4Exp;
        for (u32 nt = 0; nt < 8u; ++nt) {
            const uint8_t *ch = base + size_t(8u + nt / 2u) * kW4Chunk;
            const uint8_t *spW = ch + (nt & 1u) * 65536u;
            const uint16_t *spS = reinterpret_cast<const uint16_t*>(ch + 131072u + (nt & 1u) * 2048u);
            for (u32 g = 0; g < 4u; ++g) {
                w4GroupAccumDeint<true>(actEven.data() + g * 64u, actOdd.data() + g * 64u,
                                        count, kAcStr, spW + g * 16384u, spS + g * 256u,
                                        yTile.data(), kDnStr, g == 0u);
            }
            for (u32 r = 0; r < count; ++r) {
                const float sc = actSc[r];
                const float *yr = yTile.data() + size_t(r) * kDnStr;
                uint16_t *dst = outF16Bits + size_t(r) * 2048u + nt * 256u;
#if PF70_HAS_NEON
                const float32x4_t vsc = vdupq_n_f32(sc);
                for (u32 c = 0; c < 256u; c += 8u) {
                    float16x4_t h0 = vcvt_f16_f32(vmulq_f32(vld1q_f32(yr + c),      vsc));
                    float16x4_t h1 = vcvt_f16_f32(vmulq_f32(vld1q_f32(yr + c + 4u), vsc));
                    vst1q_u16(dst + c, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
                }
#else
                for (u32 c = 0; c < 256u; ++c) dst[c] = f32ToFp16Bits(yr[c] * sc);
#endif
            }
        }
    } else {
        const uint8_t *base = layerBank + size_t(expertId) * kW3Exp;
        const uint16_t *mDownAll = reinterpret_cast<const uint16_t*>(base + 12u * kW3Chunk + 32768u);
        for (u32 nt = 0; nt < 8u; ++nt) {
            const uint8_t *ntBase = base + 8u * kW3Chunk + size_t(nt) * 4u * kW3Grp;
            for (u32 g = 0; g < 4u; ++g) {
                const uint8_t *grp = ntBase + size_t(g) * kW3Grp;
                const uint8_t *nextGrp = (g + 1u < 4u) ? (grp + kW3Grp)
                                       : ((nt + 1u < 8u) ? (base + 8u * kW3Chunk + size_t(nt + 1u) * 4u * kW3Grp) : nullptr);
                w3GroupAccumDeint(actEven.data() + g * 64u, actOdd.data() + g * 64u,
                                  count, kAcStr, grp, yTile.data(), kDnStr, g == 0u, nextGrp);
            }
            // Add M_Down: [8 nt][4 g][256 n] row-major FP16 (min * 16.0) + NEON FP16 store!
            const uint16_t *mNt = mDownAll + size_t(nt) * 1024u;
            alignas(64) float mF[4u * 256u];
#if PF70_HAS_NEON
            for (u32 i = 0; i < 1024u; i += 8u) {
                float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(mNt + i));
                vst1q_f32(mF + i,      vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(mF + i + 4u, vcvt_f32_f16(vget_high_f16(h)));
            }
            for (u32 r = 0; r < count; ++r) {
                const float *gs = gsumAct.data() + size_t(r) * 4u;
                const float32x4_t vg0 = vdupq_n_f32(gs[0]), vg1 = vdupq_n_f32(gs[1]);
                const float32x4_t vg2 = vdupq_n_f32(gs[2]), vg3 = vdupq_n_f32(gs[3]);
                const float32x4_t vsc = vdupq_n_f32(actSc[r]);
                const float32x4_t vf16Lo = vdupq_n_f32(-65504.f), vf16Hi = vdupq_n_f32(65504.f);
                const float *yr = yTile.data() + size_t(r) * kDnStr;
                uint16_t *dst = outF16Bits + size_t(r) * 2048u + nt * 256u;
                for (u32 c = 0; c < 256u; c += 8u) {
                    float32x4_t v0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vld1q_f32(yr + c),
                                        vg0, vld1q_f32(mF + c)),
                                        vg1, vld1q_f32(mF + 256u + c)),
                                        vg2, vld1q_f32(mF + 512u + c)),
                                        vg3, vld1q_f32(mF + 768u + c));
                    float32x4_t v1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vld1q_f32(yr + c + 4u),
                                        vg0, vld1q_f32(mF + c + 4u)),
                                        vg1, vld1q_f32(mF + 256u + c + 4u)),
                                        vg2, vld1q_f32(mF + 512u + c + 4u)),
                                        vg3, vld1q_f32(mF + 768u + c + 4u));
                    float16x4_t h0 = vcvt_f16_f32(vminq_f32(vf16Hi, vmaxq_f32(vf16Lo, vmulq_f32(v0, vsc))));
                    float16x4_t h1 = vcvt_f16_f32(vminq_f32(vf16Hi, vmaxq_f32(vf16Lo, vmulq_f32(v1, vsc))));
                    vst1q_u16(dst + c, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
                }
            }
#else
            for (u32 i = 0; i < 1024u; ++i) mF[i] = fp16BitsToF32(mNt[i]);
            for (u32 r = 0; r < count; ++r) {
                const float *gs = gsumAct.data() + size_t(r) * 4u;
                const float sc = actSc[r];
                const float *yr = yTile.data() + size_t(r) * kDnStr;
                uint16_t *dst = outF16Bits + size_t(r) * 2048u + nt * 256u;
                for (u32 c = 0; c < 256u; ++c) {
                    float v = yr[c] + gs[0] * mF[0u * 256u + c] + gs[1] * mF[1u * 256u + c]
                                    + gs[2] * mF[2u * 256u + c] + gs[3] * mF[3u * 256u + c];
                    dst[c] = f32ToFp16Bits(v * sc);
                }
            }
#endif
        }
    }
}

// ============================================================================
// 4. Deterministic 8-Big-Core Cold-Tail Routed MoE Execution + Ordered Fold!
//    - Split into computeTailRoutedCpu (writes ONLY host TailPlan, 0 GM/outBlock writes ->
//      100% race-free overlap with NPU pf70_ffn_moe routed()!) and foldTailPlanToHost (<0.05 ms!).
//    - Final fold iterates each token's hits in strict ascending expert order -> det = 0!
// ============================================================================
struct TailPlan {
    u32 nOrd = 0u;
    u32 totalAssigns = 0u;
    u32 valid = 0u;
    u32 ordered[256]{};
    u32 dispatchOrder[256]{};
    u32 expRowOff[257]{};
    u32 costPrefix[257]{}; // cumulative work units along dispatchOrder for wave-balanced scheduling
    u32 slotPrefix[257]{}; // cumulative core sub-tasks (row-split cnt > 36) along dispatchOrder
    std::vector<u32> hitCnt;
    std::vector<uint16_t> tailOut;
    std::vector<csr::GpuFoldEntry> hits;
};

inline u32 tailRowParts(u32 cnt) noexcept {
    if (cnt <= 36u) return 1u;
    const u32 p = (cnt + 35u) / 36u;
    return p > 8u ? 8u : p;
}

// Prepare deterministic ascending-expert slabs, LPT dispatch order, and per-token hit table (<0.02 ms).
inline void prepareTailPlan(const csr::Csr &csrMat,
                            const u32 *tailExperts, u32 nTailExperts, u32 valid,
                            TailPlan &plan) {
    require(valid && valid <= 18432u);
    plan.nOrd = 0u;
    plan.totalAssigns = 0u;
    plan.valid = valid;
    if (!nTailExperts) return;
    require(tailExperts != nullptr && nTailExperts <= 256u);

    std::memcpy(plan.ordered, tailExperts, size_t(nTailExperts) * sizeof(u32));
    std::sort(plan.ordered, plan.ordered + nTailExperts);
    const u32 nOrd = u32(std::unique(plan.ordered, plan.ordered + nTailExperts) - plan.ordered);

    plan.expRowOff[0] = 0u;
    for (u32 i = 0; i < nOrd; ++i) {
        const u32 e = plan.ordered[i];
        require(e < 256u);
        plan.expRowOff[i + 1u] = plan.expRowOff[i] + (csrMat.offset[e + 1u] - csrMat.offset[e]);
    }
    const u32 totalAssigns = plan.expRowOff[nOrd];
    plan.nOrd = nOrd;
    plan.totalAssigns = totalAssigns;
    if (!totalAssigns) return;

    // LPT (descending token count) dispatch order + cumulative cost & row-split slot prefixes.
    for (u32 i = 0; i < nOrd; ++i) plan.dispatchOrder[i] = i;
    std::sort(plan.dispatchOrder, plan.dispatchOrder + nOrd, [&](u32 a, u32 b) {
        const u32 ca = plan.expRowOff[a + 1u] - plan.expRowOff[a];
        const u32 cb = plan.expRowOff[b + 1u] - plan.expRowOff[b];
        return ca != cb ? (ca > cb) : (a < b);
    });
    plan.costPrefix[0] = 0u;
    plan.slotPrefix[0] = 0u;
    for (u32 d = 0; d < nOrd; ++d) {
        const u32 i = plan.dispatchOrder[d];
        const u32 cnt = plan.expRowOff[i + 1u] - plan.expRowOff[i];
        const u32 parts = tailRowParts(cnt);
        plan.costPrefix[d + 1u] = plan.costPrefix[d] + cnt + 5u * parts;
        plan.slotPrefix[d + 1u] = plan.slotPrefix[d] + parts;
    }

    const size_t needOut = size_t(totalAssigns) * 2048u;
    if (plan.tailOut.size() < needOut) plan.tailOut.resize(needOut);

    // Deterministic ascending-expert hit table (<= 8 hits/token; zero 256 KiB init needed!)
    const size_t needHits = size_t(valid) * 8u;
    if (plan.hits.size() < needHits) plan.hits.resize(needHits);
    if (plan.hitCnt.size() < valid) plan.hitCnt.resize(valid);
    csr::GpuFoldEntry *const hitsPtr = plan.hits.data();
    u32 *const hitCntPtr = plan.hitCnt.data();
    std::memset(hitCntPtr, 0, size_t(valid) * sizeof(u32));
    for (u32 i = 0; i < nOrd; ++i) {
        const u32 e = plan.ordered[i];
        const u32 first = csrMat.offset[e];
        const u32 cnt = csrMat.offset[e + 1u] - first;
        const u32 outBase = plan.expRowOff[i];
        const csr::Assignment *__restrict__ ar = csrMat.rows.data() + first;
        for (u32 j = 0; j < cnt; ++j) {
            const u32 tok = ar[j].token;
            require(tok < valid);
            const u32 slot = hitCntPtr[tok]++;
            require(slot < 8u);
            hitsPtr[size_t(tok) * 8u + slot] = {outBase + j, ar[j].weight};
        }
    }
}

// Cost-balanced, 8-core sub-task-aware tail slice selector for pipelined multi-window NPU overlap.
// Accounts for automatic row-splitting of cnt > 36 experts (tailRowParts) so every window fills all 8 cores
// at <= ~2 ms latency without ever over-stuffing heavy early windows!
inline u32 nextTailSliceEnd(const TailPlan &plan, u32 dispCur, u32 remWins, bool firstWinNoFold = false) noexcept {
    if (dispCur >= plan.nOrd) return plan.nOrd;
    if (remWins <= 1u) return plan.nOrd;
    const u32 remCost = plan.costPrefix[plan.nOrd] - plan.costPrefix[dispCur];
    const u32 targetCost = firstWinNoFold
        ? ((remCost * 3u + remWins * 2u - 1u) / (remWins * 2u))
        : ((remCost + remWins - 1u) / remWins);
    u32 nextE = dispCur;
    while (nextE < plan.nOrd && (plan.costPrefix[nextE] - plan.costPrefix[dispCur]) < targetCost) {
        ++nextE;
    }
    if (nextE == dispCur) nextE = dispCur + 1u;
    // Gently top up to fill a full 8-core wave (8 sub-tasks) ONLY if it stays within 1.25x targetCost and <= 8 sub-tasks!
    const u32 maxCost = (targetCost * 5u + 3u) / 4u;
    while (nextE < plan.nOrd) {
        const u32 curSlots = plan.slotPrefix[nextE] - plan.slotPrefix[dispCur];
        const u32 nxtSlots = plan.slotPrefix[nextE + 1u] - plan.slotPrefix[dispCur];
        const u32 nxtCost  = plan.costPrefix[nextE + 1u] - plan.costPrefix[dispCur];
        if (curSlots < kBigCores && nxtSlots <= kBigCores && nxtCost <= maxCost) {
            ++nextE;
        } else {
            break;
        }
    }
    return nextE;
}

// Compute LPT dispatch slice [dispLo, dispHi) on 8 big cores into disjoint host slabs (0 GM/outBlock writes!).
// Automatically row-splits heavy experts (cnt > 36) across 2..N cores so single-task latency stays <= ~1.8 ms
// AND sibling cores share the exact same 1.28 MiB W3 expert weights hot inside 8 MiB L3! (0 ULP bit-exact!)
inline void computeTailRangeCpu(csr::Cpu12 &cpu12, const csr::Csr &csrMat,
                                u32 dispLo, u32 dispHi, bool isW3,
                                const uint8_t *__restrict__ layerBank,
                                const int8_t *__restrict__ a2Src,
                                const float *__restrict__ s2,
                                TailPlan &plan,
                                bool a2IsNz = false,
                                u32 splitTok = 0u,
                                const int8_t *__restrict__ a2Src1 = nullptr,
                                const float *__restrict__ s2_1 = nullptr) {
    require(layerBank && a2Src && s2 && dispLo <= dispHi && dispHi <= plan.nOrd);
    if (splitTok > 0u) require(a2Src1 && s2_1);
    if (dispLo == dispHi || !plan.totalAssigns) return;
    struct SubTask { uint16_t ordIdx; uint16_t rowLo; uint16_t rowCnt; };
    SubTask tasks[512];
    u32 nTasks = 0u;
    for (u32 k = dispLo; k < dispHi; ++k) {
        const u32 i = plan.dispatchOrder[k];
        const u32 e = plan.ordered[i];
        const u32 cnt = csrMat.offset[e + 1u] - csrMat.offset[e];
        if (!cnt) continue;
        const u32 parts = tailRowParts(cnt);
        if (parts <= 1u || nTasks + parts > 512u) {
            tasks[nTasks++] = {uint16_t(i), 0u, uint16_t(cnt)};
        } else {
            const u32 base = cnt / parts;
            const u32 rem  = cnt % parts;
            u32 off = 0u;
            for (u32 p = 0; p < parts; ++p) {
                const u32 rc = base + (p < rem ? 1u : 0u);
                tasks[nTasks++] = {uint16_t(i), uint16_t(off), uint16_t(rc)};
                off += rc;
            }
        }
    }
    if (!nTasks) return;
    uint16_t *const tailOutPtr = plan.tailOut.data();
    cpu12.parallelForTop(nTasks, 1u, kBigCores, [&](u32 lo, u32 hi) {
        thread_local TailScratch scBuf;
        for (u32 t = lo; t < hi; ++t) {
            const SubTask st = tasks[t];
            const u32 i = st.ordIdx;
            const u32 e = plan.ordered[i];
            const u32 first = csrMat.offset[e] + st.rowLo;
            runOneRoutedExpertCpu(e, st.rowCnt, isW3, layerBank, csrMat.rows.data() + first,
                                  a2Src, s2, tailOutPtr + size_t(plan.expRowOff[i] + st.rowLo) * 2048u, scBuf,
                                  a2IsNz, splitTok, a2Src1, s2_1);
        }
    });
}

inline void computeTailRoutedCpu(csr::Cpu12 &cpu12, const csr::Csr &csrMat,
                                 const u32 *tailExperts, u32 nTailExperts, u32 valid, bool isW3,
                                 const uint8_t *__restrict__ layerBank,
                                 const int8_t *__restrict__ a2Src,
                                 const float *__restrict__ s2,
                                 TailPlan &plan,
                                 bool a2IsNz = false) {
    prepareTailPlan(csrMat, tailExperts, nTailExperts, valid, plan);
    if (!plan.totalAssigns) return;
    computeTailRangeCpu(cpu12, csrMat, 0u, plan.nOrd, isW3, layerBank, a2Src, s2, plan, a2IsNz);
}

inline void foldTailPlanToHost(csr::Cpu12 &cpu12, const TailPlan &plan, u32 valid,
                               float *__restrict__ outBlock) {
    require(valid && valid <= 18432u && outBlock);
    if (!plan.totalAssigns) return;
    require(plan.valid == valid);
    const uint16_t *const tailOutPtr = plan.tailOut.data();
    const csr::GpuFoldEntry *const hitsPtr = plan.hits.data();
    const u32 *const hitCntPtr = plan.hitCnt.data();
    cpu12.parallelForTop(valid, valid >= 256u ? 32u : 16u, kBigCores, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            const u32 nH = hitCntPtr[t];
            if (!nH) continue;
            float *__restrict__ dst = outBlock + size_t(t) * 2048u;
            const csr::GpuFoldEntry *ht = hitsPtr + size_t(t) * 8u;
#if PF70_HAS_NEON
            if (nH == 1u) {
                const uint16_t *__restrict__ s0 = tailOutPtr + size_t(ht[0].rowIdx) * 2048u;
                const float32x4_t w0 = vdupq_n_f32(ht[0].weight);
                for (u32 c = 0; c < 2048u; c += 16u) {
                    if (c + 64u < 2048u) {
                        __builtin_prefetch(s0 + c + 64u, 0, 0);
                        __builtin_prefetch(dst + c + 64u, 0, 0);
                        __builtin_prefetch(dst + c + 128u, 1, 0);
                    }
                    float32x4_t a0 = vld1q_f32(dst + c + 0u),  a1 = vld1q_f32(dst + c + 4u);
                    float32x4_t a2 = vld1q_f32(dst + c + 8u),  a3 = vld1q_f32(dst + c + 12u);
                    const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(s0 + c));
                    const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(s0 + c + 8u));
                    float32x4_t p0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)),  w0);
                    float32x4_t p1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), w0);
                    float32x4_t p2 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)),  w0);
                    float32x4_t p3 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), w0);
                    asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                    vst1q_f32(dst + c + 0u,  vaddq_f32(a0, p0));
                    vst1q_f32(dst + c + 4u,  vaddq_f32(a1, p1));
                    vst1q_f32(dst + c + 8u,  vaddq_f32(a2, p2));
                    vst1q_f32(dst + c + 12u, vaddq_f32(a3, p3));
                }
            } else {
                const uint16_t *srcPtr[8];
                float32x4_t vW[8];
                for (u32 k = 0; k < nH; ++k) {
                    srcPtr[k] = tailOutPtr + size_t(ht[k].rowIdx) * 2048u;
                    vW[k] = vdupq_n_f32(ht[k].weight);
                }
                for (u32 c = 0; c < 2048u; c += 16u) {
                    if (c + 64u < 2048u) {
                        __builtin_prefetch(dst + c + 64u, 0, 0);
                        __builtin_prefetch(dst + c + 128u, 1, 0);
                    }
                    float32x4_t a0 = vld1q_f32(dst + c + 0u),  a1 = vld1q_f32(dst + c + 4u);
                    float32x4_t a2 = vld1q_f32(dst + c + 8u),  a3 = vld1q_f32(dst + c + 12u);
                    for (u32 k = 0; k < nH; ++k) {
                        const uint16_t *sk = srcPtr[k] + c;
                        if (c + 64u < 2048u) __builtin_prefetch(sk + 64u, 0, 0);
                        const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(sk));
                        const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(sk + 8u));
                        const float32x4_t wk = vW[k];
                        float32x4_t p0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)),  wk);
                        float32x4_t p1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), wk);
                        float32x4_t p2 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)),  wk);
                        float32x4_t p3 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), wk);
                        asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                        a0 = vaddq_f32(a0, p0); a1 = vaddq_f32(a1, p1);
                        a2 = vaddq_f32(a2, p2); a3 = vaddq_f32(a3, p3);
                    }
                    vst1q_f32(dst + c + 0u,  a0); vst1q_f32(dst + c + 4u,  a1);
                    vst1q_f32(dst + c + 8u,  a2); vst1q_f32(dst + c + 12u, a3);
                }
            }
#else
            for (u32 k = 0; k < nH; ++k) {
                csr::weightedAdd(dst, tailOutPtr + size_t(ht[k].rowIdx) * 2048u, ht[k].weight);
            }
#endif
        }
    });
}

inline void runTailRoutedCpu(csr::Cpu12 &cpu12, const csr::Csr &csrMat,
                             const u32 *tailExperts, u32 nTailExperts, u32 valid, bool isW3,
                             const uint8_t *__restrict__ layerBank,
                             const int8_t *__restrict__ a2Src,
                             const float *__restrict__ s2,
                             float *__restrict__ outBlock,
                             bool a2IsNz = false) {
    require(valid && valid <= 4096u && layerBank && a2Src && s2 && outBlock);
    if (!nTailExperts) return;
    thread_local TailPlan plan;
    computeTailRoutedCpu(cpu12, csrMat, tailExperts, nTailExperts, valid, isW3,
                         layerBank, a2Src, s2, plan, a2IsNz);
    foldTailPlanToHost(cpu12, plan, valid, outBlock);
}

// ============================================================================
// 5. Split CSR into Heavy NPU Experts + Cold Tail CPU Experts
//    - Leaves pf70_cpu_csr_pack.h 100% untouched!
//    - outNpuCsr packs heavy assignments contiguously in rows[0..outNpuCsr.offset[256])
//      and keeps numTokens & rows.size() compatible with csr::plan / csr::pack / Fold::add!
// ============================================================================
inline void splitCsrHeavyAndTail(const csr::Csr &fullCsr, u32 maxTailCount, u32 maxTailTotalAssigns,
                                 csr::Csr &outNpuCsr, std::vector<u32> &outTailExperts) {
    outTailExperts.clear();
    struct ExpCnt { u32 cnt, id; };
    ExpCnt active[256];
    u32 nActive = 0u;
    for (u32 e = 0; e < 256u; ++e) {
        const u32 c = fullCsr.offset[e + 1u] - fullCsr.offset[e];
        if (c) active[nActive++] = {c, e};
    }
    std::sort(active, active + nActive, [](const ExpCnt &a, const ExpCnt &b) {
        return a.cnt != b.cnt ? (a.cnt < b.cnt) : (a.id < b.id);
    });

    bool isTail[256]{};
    u32 tailSum = 0u;
    outTailExperts.reserve(256u);
    for (u32 i = 0; i < nActive; ++i) {
        const auto &ec = active[i];
        if (ec.cnt <= maxTailCount && tailSum + ec.cnt <= maxTailTotalAssigns) {
            isTail[ec.id] = true;
            tailSum += ec.cnt;
            outTailExperts.push_back(ec.id);
        }
    }
    std::sort(outTailExperts.begin(), outTailExperts.end());

    outNpuCsr.numTokens = fullCsr.numTokens;
    outNpuCsr.offset.fill(0u);
    const size_t totalRows = fullCsr.rows.size();
    outNpuCsr.rows.resize(totalRows);
    const phase::Assignment *__restrict__ srcRows = fullCsr.rows.data();
    phase::Assignment *__restrict__ dstRows = outNpuCsr.rows.data();
    u32 dstPos = 0u;
    for (u32 e = 0; e < 256u; ++e) {
        outNpuCsr.offset[e] = dstPos;
        if (!isTail[e]) {
            const u32 lo = fullCsr.offset[e], hi = fullCsr.offset[e + 1u];
            const u32 cnt = hi - lo;
            if (cnt) {
                std::memcpy(dstRows + dstPos, srcRows + lo, size_t(cnt) * sizeof(phase::Assignment));
                dstPos += cnt;
            }
        }
    }
    outNpuCsr.offset[256] = dstPos;
    for (size_t i = dstPos; i < totalRows; ++i) {
        dstRows[i] = phase::Assignment{csr::invalid, 0u, 0u, 0.f};
    }
}
