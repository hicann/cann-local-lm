// Private modular unit included by pf70_cpu_gdn.h — do not include directly.

// Exact FP32 unit lower-triangular inversion: (I + A) * T = I for CHUNKxCHUNK strictly lower A.
template<u32 CHUNK = 64u>
inline void invertUnitLower(const float *__restrict__ A, float *__restrict__ T, u32 count) noexcept {
    if (!count) return;
    T[0] = 1.f;
#if PF70_HAS_NEON
    const float32x4_t z = vdupq_n_f32(0.f);
    for (u32 i = 1; i < count; ++i) {
        const float *aRow = A + i * CHUNK;
        float *tRow = T + i * CHUNK;
        float32x4_t r[CHUNK / 4u];
        const u32 nq = (i + 4) >> 2;
        for (u32 q = 0; q < nq; ++q) r[q] = z;
        u32 m = 0;
        for (; m + 1 < i; m += 2) {
            float32x4_t va0 = vdupq_n_f32(aRow[m]);
            float32x4_t va1 = vdupq_n_f32(aRow[m + 1]);
            const float *t0 = T + m * CHUNK;
            const float *t1 = T + (m + 1) * CHUNK;
            const u32 mq = (m + 1) >> 2;
            for (u32 q = 0; q <= mq; ++q) {
                r[q] = vfmsq_f32(vfmsq_f32(r[q], va0, vld1q_f32(t0 + q * 4)), va1, vld1q_f32(t1 + q * 4));
            }
        }
        for (; m < i; ++m) {
            float32x4_t vam = vdupq_n_f32(aRow[m]);
            const float *tm = T + m * CHUNK;
            const u32 mq = m >> 2;
            for (u32 q = 0; q <= mq; ++q) r[q] = vfmsq_f32(r[q], vam, vld1q_f32(tm + q * 4));
        }
        for (u32 q = 0; q < nq; ++q) vst1q_f32(tRow + q * 4, r[q]);
        tRow[i] = 1.f;
        for (u32 k = i + 1; k < nq * 4u; ++k) tRow[k] = 0.f;
    }
#else
    std::memset(T, 0, CHUNK * CHUNK * sizeof(float));
    T[0] = 1.f;
    for (u32 i = 1; i < count; ++i) {
        const float *aRow = A + i * CHUNK;
        float *tRow = T + i * CHUNK;
        for (u32 m = 0; m < i; ++m) {
            float am = aRow[m];
            const float *tm = T + m * CHUNK;
            for (u32 c = 0; c <= m; ++c) tRow[c] -= am * tm[c];
        }
        tRow[i] = 1.f;
    }
#endif
}

inline void invertUnitLower64(const float *__restrict__ A, float *__restrict__ T, u32 count) noexcept {
    invertUnitLower<64u>(A, T, count);
}

// Scalar fallbacks for non-FP16 hosts
inline void unpackStateZn(const Half *__restrict__ zn, float *__restrict__ s) noexcept {
    for (u32 kb = 0; kb < 8; ++kb)
        for (u32 vb = 0; vb < 8; ++vb) {
            const Half *blk = zn + (kb * 8 + vb) * 256;
            for (u32 vi = 0; vi < 16; ++vi)
                for (u32 ki = 0; ki < 16; ++ki)
                    s[(kb * 16 + ki) * 128 + vb * 16 + vi] = float(blk[vi * 16 + ki]);
        }
}
inline void packStateZn(const float *__restrict__ s, Half *__restrict__ zn) noexcept {
    for (u32 kb = 0; kb < 8; ++kb)
        for (u32 vb = 0; vb < 8; ++vb) {
            Half *blk = zn + (kb * 8 + vb) * 256;
            for (u32 vi = 0; vi < 16; ++vi)
                for (u32 ki = 0; ki < 16; ++ki)
                    blk[vi * 16 + ki] = Half(s[(kb * 16 + ki) * 128 + vb * 16 + vi]);
        }
}
inline void computeKkQk64(const float *__restrict__ Q, const float *__restrict__ K,
                          float *__restrict__ KK, float *__restrict__ QK, u32 count) noexcept {
    std::memset(KK, 0, 64 * 64 * sizeof(float));
    std::memset(QK, 0, 64 * 64 * sizeof(float));
    for (u32 i = 0; i < count; ++i)
        for (u32 j = 0; j <= i; ++j) {
            float sk = 0.f, sq = 0.f;
            for (u32 d = 0; d < 128; ++d) {
                if (j < i) sk += K[i * 128 + d] * K[j * 128 + d];
                sq += Q[i * 128 + d] * K[j * 128 + d];
            }
            if (j < i) KK[i * 64 + j] = sk;
            QK[i * 64 + j] = sq;
        }
}
inline void lowerTriMul128(const float *__restrict__ L, const float *__restrict__ X,
                           float *__restrict__ C, u32 count) noexcept {
    std::memset(C, 0, count * 128 * sizeof(float));
    for (u32 i = 0; i < count; ++i)
        for (u32 m = 0; m <= i; ++m) {
            float lv = L[i * 64 + m];
            for (u32 d = 0; d < 128; ++d) C[i * 128 + d] += lv * X[m * 128 + d];
        }
}
inline void gemmMx128x128(const float *__restrict__ A, const float *__restrict__ B,
                          float *__restrict__ C, u32 M) noexcept {
    std::memset(C, 0, M * 128 * sizeof(float));
    for (u32 i = 0; i < M; ++i)
        for (u32 k = 0; k < 128; ++k) {
            float a = A[i * 128 + k];
            for (u32 n = 0; n < 128; ++n) C[i * 128 + n] += a * B[k * 128 + n];
        }
}
inline void updateState128(float *__restrict__ S, float dLast,
                           const float *__restrict__ K, const float *__restrict__ W, u32 count) noexcept {
    for (u32 k = 0; k < 128; ++k) {
        for (u32 n = 0; n < 128; ++n) S[k * 128 + n] *= dLast;
        for (u32 t = 0; t < count; ++t) {
            float kv = K[t * 128 + k];
            for (u32 n = 0; n < 128; ++n) S[k * 128 + n] += kv * W[t * 128 + n];
        }
        for (u32 n = 0; n < 128; ++n) S[k * 128 + n] = float(Half(S[k * 128 + n]));
    }
}
inline void convolveHead128(const Half *__restrict__ apPlane, u32 stripStart, u32 stripValid,
                            u32 globalStart, u32 planeId, u32 band,
                            float *__restrict__ convRing, const float *__restrict__ convW,
                            float *__restrict__ dstChunk, u32 chunkOff, u32 validC,
                            bool doNorm, bool isQ,
                            const float *__restrict__ initRing3 = nullptr, bool writeRing = true) noexcept {
    const u32 colOff = band * 128, chBase = planeId * 256 + colOff;
    const float qFactor = isQ ? 11.313708499f : 1.f;
    const float *w0 = convW + 0 * 8192 + chBase, *w1 = convW + 1 * 8192 + chBase;
    const float *w2 = convW + 2 * 8192 + chBase, *w3 = convW + 3 * 8192 + chBase;
    for (u32 t = 0; t < validC; ++t) {
        const u32 rowInStrip = chunkOff + t;
        const u32 localRow = stripStart + rowInStrip, pos = globalStart + localRow;
        const Half *srcRow = apPlane + size_t(localRow) * 256 + colOff;
        float *outRow = dstChunk + size_t(t) * 128;
        auto ringSlot = [&](u32 slot) -> const float* {
            return initRing3 ? (initRing3 + slot * 128u) : (convRing + slot * 8192u + chBase);
        };
        const float *r0 = (rowInStrip < 3u && pos >= 3u) ? ringSlot((pos + 0) % 3) : nullptr;
        const float *r1 = (rowInStrip < 2u && pos >= 2u) ? ringSlot((pos + 1) % 3) : nullptr;
        const float *r2 = (rowInStrip < 1u && pos >= 1u) ? ringSlot((pos + 2) % 3) : nullptr;
        const Half *p0 = (rowInStrip >= 3u) ? (apPlane + size_t(localRow - 3u) * 256 + colOff) : nullptr;
        const Half *p1 = (rowInStrip >= 2u) ? (apPlane + size_t(localRow - 2u) * 256 + colOff) : nullptr;
        const Half *p2 = (rowInStrip >= 1u) ? (apPlane + size_t(localRow - 1u) * 256 + colOff) : nullptr;
        float *ringDst = (writeRing && rowInStrip + 3u >= stripValid) ? (convRing + (pos % 3) * 8192 + chBase) : nullptr;
        float ss = 0.f;
        for (u32 c = 0; c < 128; ++c) {
            float raw = float(srcRow[c]);
            float x0 = p0 ? float(p0[c]) : (r0 ? r0[c] : 0.f);
            float x1 = p1 ? float(p1[c]) : (r1 ? r1[c] : 0.f);
            float x2 = p2 ? float(p2[c]) : (r2 ? r2[c] : 0.f);
            float sum = x0 * w0[c] + x1 * w1[c] + x2 * w2[c] + raw * w3[c];
            if (ringDst) ringDst[c] = raw;
            float val = sum * sigmoidF(sum);
            outRow[c] = val; ss += val * val;
        }
        if (doNorm) {
            float inv = 1.f / (std::sqrt(ss + 1.e-6f) * qFactor);
            for (u32 c = 0; c < 128; ++c) outRow[c] = float(Half(outRow[c] * inv));
        } else {
            for (u32 c = 0; c < 128; ++c) outRow[c] = float(Half(outRow[c]));
        }
    }
    if (validC < 64) std::memset(dstChunk + size_t(validC) * 128, 0, size_t(64 - validC) * 128 * sizeof(float));
}

inline u32 nz4k(u32 m, u32 k) noexcept {
    return ((k >> 9) * 32u + (m >> 7)) * 65536u + (((k & 511u) >> 5) * 128u + (m & 127u)) * 32u + (k & 31u);
}

// Compact L3-hot host-RAM workspace (kept strictly out of DMA-BUF workArena+128MiB!).
// Supports single-shot valid <= 4096u (eliminates 6 extra sub-strip RunSync launches & unlocks aoTo248!).
// Head-major Q15 int16_t layout [32, curValid, 128] on FP16 NEON hosts (15-bit precision = 32x finer than FP16,
// 2 bytes/elem = 4 MiB for kCpuG=4, 2-op sqrdmulh+sqrshrn INT8 pack!) + per-V-head row peaks [32, curValid] indexed by hv!
struct HostWorkspace {
    static constexpr u32 kMaxSubStrip = 4096u;
    std::vector<float>   gatedStage;   // Fallback FP32 [32, curValid, 128] on non-FP16 hosts
    std::vector<Half>    gatedStageH;  // [32, curValid, 128] FP16 (2 bytes/elem, 2-pass normZ + 8-wide FP16 pack!)
    std::vector<float>   pairPeaks;    // [32, curValid] FP32 indexed directly by hv in [0..31]
    u32 stageStride = 0;               // curValid

    void ensure(u32 subValid) {
        stageStride = subValid;
        const size_t gNeed = size_t(32) * subValid * 128ULL;
#if PF70_HAS_FP16_NEON
        if (gatedStageH.size() < gNeed) gatedStageH.resize(gNeed);
#else
        if (gatedStage.size() < gNeed) gatedStage.resize(gNeed);
#endif
        const size_t pNeed = size_t(32) * subValid;
        if (pairPeaks.size() < pNeed) pairPeaks.resize(pNeed);
    }
};

// Wave-5 Direct-FP16 Column-Slab L1D/L2-hot Paired16 per-thread scratch!
struct alignas(64) Paired16Scratch {
#if PF70_HAS_FP16_NEON
    alignas(64) float16_t sSlab[2][128 * 128];  // 64 KiB: [8(v1), 128(k), 16(v0)] column-slab-major!
    alignas(64) float16_t Qh[64 * 128];         // 8 KiB (C=32) / 16 KiB (C=64)
    alignas(64) float16_t Kh[64 * 128];
    alignas(64) float16_t KhT[128 * 64];        // Transposed K [128, CHUNK] for computeKkQkT & updateState!
    alignas(64) float16_t hQS[64 * 128];
    alignas(64) float16_t hW[64 * 128];
    alignas(64) float16_t hU[64 * 128];
    alignas(64) float16_t hEff[64 * 128];
    alignas(64) float16_t hV[64 * 128];
    alignas(64) float16_t hMw[64 * 64];         // R * diag(beta*d)
    alignas(64) float16_t hMu[64 * 64];         // R * diag(beta*8)
    alignas(64) float16_t hQKm[64 * 64];        // QKm * 16 directly in FP16!
    alignas(64) float KK[64 * 64], QK[64 * 64];
    alignas(64) float A[64 * 64], R[64 * 64];
    alignas(64) float16_t hIntra[64 * 128];
#else
    alignas(64) float S[2][128 * 128];
    alignas(64) float Q[64 * 128], K[64 * 128], V[64 * 128];
    alignas(64) float KK[64 * 64], QK[64 * 64];
    alignas(64) float A[64 * 64], R[64 * 64], QKm[64 * 64];
    alignas(64) float BK[64 * 128], BV[64 * 128], W[64 * 128], U[64 * 128];
    alignas(64) float WS[64 * 128], QS[64 * 128], Eff[64 * 128], Intra[64 * 128], Weighted[64 * 128];
#endif
    alignas(64) float beta[64], logD[64], d[64], tail[64], gPrefix[64], sW[64], sU[64];
};

// Shared L1D-hot Paired16 + Overflow Single-V-Head worker for K-head pairs [hkLo, hkHi).
// Eliminates the nPairs > 8 (kNpuG=3, kCpuG=5 -> nPairs=10) 2-wave cliff on 8 Big Cores (4 Prime + 4 Mid):
//   - nPairs <= 8: dispatches nPairs full Paired16 tasks (1 pair/core, zero duplicate Stage A).
//   - nPairs > 8:  dispatches 8 full Paired16 tasks + 2*(nPairs-8) single-V-head tasks so 4 Mid cores run
//                  1 pair each while 4 Prime cores run 1 pair + 1 overflow V-head (~2x faster for kCpuG=5!).
// Writes disjoint per-V-head peaks into hvPeaks[(pIdx*2 + h) * curValid + r].
template<u32 CHUNK = 16u>
inline void runPaired16RangeT(csr::Cpu12 &cpu12, u32 hkLo, u32 hkHi, u32 curStart, u32 curValid,
                              u32 globalOrigin, bool zeroInit,
                              const Half *apBase, const float *baBase,
                              const float *ssmA, const float *ssmBias,
                              const float *convW, const float *outNormW,
                              float *convRing, Half *bank0Zn,
#if PF70_HAS_FP16_NEON
                              Half *gatedStageH,
#else
                              float *gatedStage,
#endif
                              float *hvPeaks) {
    static_assert(CHUNK == 16u || CHUNK == 32u || CHUNK == 64u);
    const u32 nPairs = hkHi - hkLo;
    if (!nPairs) return;
    const u32 nChunks = (curValid + CHUNK - 1u) / CHUNK;

    // Split overflow pairs (> 8) so ALL 8 equal-speed KirinX90 Big Cores finish balanced:
    //   - nOver in {1, 2, 3} (e.g. kNpuG=3, kCpuG=5 -> nPairs=10, nOver=2):
    //     Use Half-V-Head split (8 full pairs + 4*nOver half-V-heads = 16 tasks -> EVERY core runs exactly 2.5 V-heads!)
    //   - nOver >= 4 (e.g. nPairs=12 or 16): 8 full pairs + 2*nOver full single-V-heads.
    const u32 nFull = (nPairs > 8u) ? 8u : nPairs;
    const u32 nOver = nPairs - nFull;
#if PF70_HAS_FP16_NEON
    const bool useHalfV = (nOver >= 1u && nOver <= 3u);
#else
    const bool useHalfV = false;
#endif
    const u32 nTasks = nFull + (useHalfV ? (4u * nOver) : (2u * nOver));
    const u32 maxT = (nTasks < 8u) ? nTasks : 8u;

    // Tiny partial sumSq & FP32 pre-RMSNorm rawO buffer for Half-V-Head merge (only allocated when useHalfV!).
    std::vector<float> halfSumSq;
    std::vector<float> halfRawO;
    if (useHalfV) {
        halfSumSq.resize(size_t(4u * nOver) * curValid);
        halfRawO.resize(size_t(2u * nOver) * curValid * 128ULL);
    }

    // Race-free snapshot of initial Q/K convRing 3-row history for any overflow pairs (<= 24 KiB stack).
    float initQkRing[8][2][3 * 128];
    if (nOver > 0u && !zeroInit) {
        for (u32 ov = 0; ov < nOver; ++ov) {
            const u32 hk = hkLo + nFull + ov;
            const u32 qCh = (hk / 2u) * 256u + (hk & 1u) * 128u;
            const u32 kCh = (8u + hk / 2u) * 256u + (hk & 1u) * 128u;
            for (u32 slot = 0; slot < 3u; ++slot) {
                std::memcpy(initQkRing[ov][0] + slot * 128u, convRing + slot * 8192u + qCh, 512u);
                std::memcpy(initQkRing[ov][1] + slot * 128u, convRing + slot * 8192u + kCh, 512u);
            }
        }
    } else if (nOver > 0u) {
        std::memset(initQkRing, 0, size_t(nOver) * sizeof(initQkRing[0]));
    }

    cpu12.parallelForTop(nTasks, 1u, maxT, [&](u32 tLo, u32 tHi) {
        static thread_local std::unique_ptr<Paired16Scratch> tls;
        if (!tls) tls.reset(new Paired16Scratch());
        auto &A = tls->A; auto &R = tls->R;
#if !PF70_HAS_FP16_NEON
        auto &QKm = tls->QKm;
#endif
        auto &KK = tls->KK; auto &QK = tls->QK;
        auto &beta = tls->beta; auto &logD = tls->logD; auto &d = tls->d;
        auto &tail = tls->tail; auto &gPrefix = tls->gPrefix;
#if PF70_HAS_FP16_NEON
        auto &sW = tls->sW; auto &sU = tls->sU;
#endif

        for (u32 task = tLo; task < tHi; ++task) {
#if PF70_HAS_FP16_NEON
            if (useHalfV && task >= nFull) {
                // Half-V-Head task: owns 64 V-columns (vHalf=0 -> 0..63, vHalf=1 -> 64..127) of one overflow V-head!
                const u32 hTask = task - nFull;
                const u32 ov    = hTask >> 2;
                const u32 h     = (hTask >> 1) & 1u;
                const u32 vHalf = hTask & 1u;
                const u32 pIdx  = nFull + ov;
                const u32 hk    = hkLo + pIdx;
                const u32 hv    = hk + h * 16u;
                const Half *qPlane = apBase + size_t(hk / 2) * 4096ULL * 256ULL;
                const Half *kPlane = apBase + size_t(8 + hk / 2) * 4096ULL * 256ULL;
                const Half *vPlane = apBase + size_t(16 + hv / 2) * 4096ULL * 256ULL;
                const u32 qkBand = hk & 1u, vBand = hv & 1u, vColOff = vHalf * 64u;
                const float aParam = ssmA[hv], biasParam = ssmBias[hv];
                const float32x4_t vSsm = vdupq_n_f32(aParam), vBias = vdupq_n_f32(biasParam);
                float *hvRaw   = halfRawO.data() + size_t(ov * 2u + h) * curValid * 128ULL;
                float *sqOut   = halfSumSq.data() + size_t(hTask) * curValid;
                const bool writeQkRing = (h == 0u && vHalf == 0u);

                float16_t *s64 = tls->sSlab[0];
                if (zeroInit) std::memset(s64, 0, 128 * 64 * 2);
                else unpackStateZnSlabH<4u>(bank0Zn + size_t(hv) * 16384ULL, s64, vHalf * 4u);

                for (u32 ci = 0; ci < nChunks; ++ci) {
                    const u32 chunkOff = ci * CHUNK;
                    const u32 validC = std::min(CHUNK, curValid - chunkOff);
                    convolveHead128_f16<CHUNK>(qPlane, curStart, curValid, globalOrigin, hk / 2, qkBand,
                                               convRing, convW, tls->Qh, chunkOff, validC, true, false,
                                               initQkRing[ov][0], writeQkRing);
                    convolveHead128_f16<CHUNK>(kPlane, curStart, curValid, globalOrigin, 8 + hk / 2, qkBand,
                                               convRing, convW, tls->Kh, chunkOff, validC, true, false,
                                               initQkRing[ov][1], writeQkRing);
                    transposeKh_f16<CHUNK>(tls->Kh, tls->KhT, validC);
                    computeKkQkT_f16<CHUNK>(tls->Qh, tls->Kh, tls->KhT, KK, QK, validC);

                    float gSum = 0.f;
                    u32 t = 0;
                    for (; t + 4u <= validC; t += 4u) {
                        const float *b0 = baBase + size_t(curStart + chunkOff + t + 0u) * 64ULL;
                        const float *b1 = baBase + size_t(curStart + chunkOff + t + 1u) * 64ULL;
                        const float *b2 = baBase + size_t(curStart + chunkOff + t + 2u) * 64ULL;
                        const float *b3 = baBase + size_t(curStart + chunkOff + t + 3u) * 64ULL;
                        float32x4_t vb = fastSigmoid4(float32x4_t{b0[hv], b1[hv], b2[hv], b3[hv]});
                        vst1q_f32(beta + t, vb);
                        float32x4_t vld = gdnLogStep4(float32x4_t{b0[32 + hv], b1[32 + hv], b2[32 + hv], b3[32 + hv]}, vBias, vSsm);
                        float l0 = vgetq_lane_f32(vld, 0), l1 = vgetq_lane_f32(vld, 1);
                        float l2 = vgetq_lane_f32(vld, 2), l3 = vgetq_lane_f32(vld, 3);
                        gSum += l0; gPrefix[t + 0u] = gSum;
                        gSum += l1; gPrefix[t + 1u] = gSum;
                        gSum += l2; gPrefix[t + 2u] = gSum;
                        gSum += l3; gPrefix[t + 3u] = gSum;
                        float32x4_t vd = fastExpNeg4(vld1q_f32(gPrefix + t));
                        vst1q_f32(d + t, vd);
                        vst1q_f32(sW + t, vmulq_f32(vb, vd));
                        vst1q_f32(sU + t, vmulq_f32(vb, vdupq_n_f32(8.f)));
                    }
                    for (; t < validC; ++t) {
                        const float *baRow = baBase + size_t(curStart + chunkOff + t) * 64ULL;
                        beta[t] = sigmoidF(baRow[hv]);
                        gSum += gdnLogStep(baRow[32 + hv], biasParam, aParam);
                        gPrefix[t] = gSum;
                        d[t] = ftzExpF(gSum);
                        sW[t] = beta[t] * d[t];
                        sU[t] = beta[t] * 8.f;
                    }
                    const u32 cPad8 = (validC + 7u) & ~7u;
                    for (u32 k = validC; k < cPad8; ++k) { sW[k] = 0.f; sU[k] = 0.f; gPrefix[k] = 0.f; }
                    const float gLast = gPrefix[validC - 1], dLast = d[validC - 1];
                    const float32x4_t vgLast = vdupq_n_f32(gLast);
                    t = 0;
                    for (; t + 4u <= validC; t += 4u)
                        vst1q_f32(tail + t, fastExpNeg4(vsubq_f32(vgLast, vld1q_f32(gPrefix + t))));
                    for (; t < validC; ++t) tail[t] = ftzExpF(gLast - gPrefix[t]);

                    convolveHead64_f16<CHUNK>(vPlane, curStart, curValid, globalOrigin, 16 + hv / 2, vBand, vHalf,
                                              convRing, convW, tls->hV, chunkOff, validC);

                    const float32x4_t v16 = vdupq_n_f32(16.f);
                    for (u32 i = 0; i < validC; ++i) {
                        const float32x4_t vgi = vdupq_n_f32(gPrefix[i]), vbi = vdupq_n_f32(beta[i]);
                        const float *kkR = KK + i * CHUNK, *qkR = QK + i * CHUNK;
                        float *aR = A + i * CHUNK;
                        float16_t *hqR = tls->hQKm + i * CHUNK;
                        for (u32 j = 0; j < i; j += 4u) {
                            float32x4_t eij = fastExpNeg4(vsubq_f32(vgi, vld1q_f32(gPrefix + j)));
                            vst1q_f32(aR + j, vmulq_f32(vmulq_f32(vbi, eij), vld1q_f32(kkR + j)));
                            vst1_f16(hqR + j, vcvt_f16_f32(vmulq_f32(vmulq_f32(vld1q_f32(qkR + j), eij), v16)));
                        }
                        hqR[i] = float16_t(qkR[i] * 16.f);
                        const u32 n8 = (i + 8u) & ~7u;
                        for (u32 k = i + 1u; k < n8; ++k) hqR[k] = float16_t(0.f);
                    }

                    invertUnitLower<CHUNK>(A, R, validC);
                    convertLowerScaledDual<CHUNK>(R, sW, tls->hMw, sU, tls->hMu, validC);

                    lowerTriMul8x16_f16H<CHUNK, 128u>(tls->hMw, tls->Kh, tls->hW, validC);
                    lowerTriMul8x16_f16H<CHUNK, 64u>(tls->hMu, tls->hV, tls->hU, validC);

                    fusedQsWsUpdateState_f16H<CHUNK, 64u>(tls->Qh, tls->hW, tls->hU, tls->KhT,
                                                          tail, dLast, s64, tls->hQS, tls->hEff, validC);

                    lowerTriMul8x16_f16H<CHUNK, 64u>(tls->hQKm, tls->hEff, tls->hIntra, validC);

                    const float32x4_t vq = vdupq_n_f32(0.08838834764831844f * (1.f / 128.f));
                    for (u32 r = 0; r < validC; ++r) {
                        const u32 rIdx = chunkOff + r;
                        const float16_t *inR = tls->hIntra + r * 64;
                        const float16_t *qsR = tls->hQS + r * 64;
                        float *dst = hvRaw + size_t(rIdx) * 128ULL + vColOff;
                        const float32x4_t vdt = vdupq_n_f32(d[r] * (0.08838834764831844f * 0.125f));
                        float32x4_t vss0 = vdupq_n_f32(0.f), vss1 = vdupq_n_f32(0.f);
                        for (u32 c = 0; c < 64u; c += 8u) {
                            float16x8_t inh = vld1q_f16(inR + c), qsh = vld1q_f16(qsR + c);
                            float32x4_t v0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(inh)),  vq), vdt, vcvt_f32_f16(vget_low_f16(qsh)));
                            float32x4_t v1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(inh)), vq), vdt, vcvt_f32_f16(vget_high_f16(qsh)));
                            vst1q_f32(dst + c, v0); vst1q_f32(dst + c + 4, v1);
                            vss0 = vfmaq_f32(vss0, v0, v0); vss1 = vfmaq_f32(vss1, v1, v1);
                        }
                        sqOut[rIdx] = vaddvq_f32(vaddq_f32(vss0, vss1));
                    }
                }
                packStateZnSlabH<4u>(s64, bank0Zn + size_t(hv) * 16384ULL, vHalf * 4u);
                continue;
            }
#endif
            const bool singleHead = (task >= nFull);
            const u32 pIdx = singleHead ? (nFull + ((task - nFull) >> 1)) : task;
            const u32 hStart = singleHead ? ((task - nFull) & 1u) : 0u;
            const u32 hEnd   = singleHead ? (hStart + 1u) : 2u;
            const u32 hk = hkLo + pIdx;
            const u32 hvPair[2] = {hk, hk + 16u};
            const Half *qPlane = apBase + size_t(hk / 2) * 4096ULL * 256ULL;
            const Half *kPlane = apBase + size_t(8 + hk / 2) * 4096ULL * 256ULL;
            const u32 qkBand = hk & 1u;
            const float *qInitRing = singleHead ? initQkRing[pIdx - nFull][0] : nullptr;
            const float *kInitRing = singleHead ? initQkRing[pIdx - nFull][1] : nullptr;
            const bool writeQkRing = (!singleHead || hStart == 0u);

            for (u32 h = hStart; h < hEnd; ++h) {
                if (hvPeaks) std::fill_n(hvPeaks + size_t(hvPair[h]) * curValid, curValid, 1.e-6f);
#if PF70_HAS_FP16_NEON
                if (zeroInit) std::memset(tls->sSlab[h], 0, sizeof(tls->sSlab[h]));
                else unpackStateZnSlabH<8u>(bank0Zn + size_t(hvPair[h]) * 16384ULL, tls->sSlab[h], 0u);
#else
                if (zeroInit) std::memset(tls->S[h], 0, sizeof(tls->S[h]));
                else unpackStateZn(bank0Zn + size_t(hvPair[h]) * 16384ULL, tls->S[h]);
#endif
            }

            for (u32 ci = 0; ci < nChunks; ++ci) {
                const u32 chunkOff = ci * CHUNK;
                const u32 validC = std::min(CHUNK, curValid - chunkOff);
#if PF70_HAS_FP16_NEON
                // Shared Q (unit-norm, 1/sqrt(128) folded at output), K, KhT, KK, QK
                convolveHead128_f16<CHUNK>(qPlane, curStart, curValid, globalOrigin, hk / 2, qkBand,
                                           convRing, convW, tls->Qh, chunkOff, validC, true, false,
                                           qInitRing, writeQkRing);
                convolveHead128_f16<CHUNK>(kPlane, curStart, curValid, globalOrigin, 8 + hk / 2, qkBand,
                                           convRing, convW, tls->Kh, chunkOff, validC, true, false,
                                           kInitRing, writeQkRing);
                transposeKh_f16<CHUNK>(tls->Kh, tls->KhT, validC);
                computeKkQkT_f16<CHUNK>(tls->Qh, tls->Kh, tls->KhT, KK, QK, validC);

                for (u32 h = hStart; h < hEnd; ++h) {
                    const u32 hv = hvPair[h];
                    const Half *vPlane = apBase + size_t(16 + hv / 2) * 4096ULL * 256ULL;
                    const Half *zPlane = apBase + size_t(32 + hv / 2) * 4096ULL * 256ULL;
                    const u32 vBand = hv & 1u, zBand = vBand * 128u;
                    const float aParam = ssmA[hv], biasParam = ssmBias[hv];
                    const float32x4_t vSsm = vdupq_n_f32(aParam), vBias = vdupq_n_f32(biasParam);
                    float16_t *hvStageH = reinterpret_cast<float16_t*>(gatedStageH + size_t(hv) * curValid * 128ULL);
                    float *pkOut = hvPeaks ? (hvPeaks + size_t(hv) * curValid) : nullptr;

                    float gSum = 0.f;
                    u32 t = 0;
                    for (; t + 4u <= validC; t += 4u) {
                        const float *b0 = baBase + size_t(curStart + chunkOff + t + 0u) * 64ULL;
                        const float *b1 = baBase + size_t(curStart + chunkOff + t + 1u) * 64ULL;
                        const float *b2 = baBase + size_t(curStart + chunkOff + t + 2u) * 64ULL;
                        const float *b3 = baBase + size_t(curStart + chunkOff + t + 3u) * 64ULL;
                        const float32x4_t vba = {b0[hv], b1[hv], b2[hv], b3[hv]};
                        float32x4_t vb = fastSigmoid4(vba);
                        vst1q_f32(beta + t, vb);
                        float32x4_t vld = gdnLogStep4(float32x4_t{b0[32 + hv], b1[32 + hv], b2[32 + hv], b3[32 + hv]}, vBias, vSsm);
                        gSum += vgetq_lane_f32(vld, 0); gPrefix[t + 0u] = gSum;
                        gSum += vgetq_lane_f32(vld, 1); gPrefix[t + 1u] = gSum;
                        gSum += vgetq_lane_f32(vld, 2); gPrefix[t + 2u] = gSum;
                        gSum += vgetq_lane_f32(vld, 3); gPrefix[t + 3u] = gSum;
                        float32x4_t vd = fastExpNeg4(vld1q_f32(gPrefix + t));
                        vst1q_f32(d + t, vd);
                        vst1q_f32(sW + t, vmulq_f32(vb, vd));
                        vst1q_f32(sU + t, vmulq_f32(vb, vdupq_n_f32(8.f)));
                    }
                    for (; t < validC; ++t) {
                        const float *baRow = baBase + size_t(curStart + chunkOff + t) * 64ULL;
                        beta[t] = sigmoidF(baRow[hv]);
                        logD[t] = gdnLogStep(baRow[32 + hv], biasParam, aParam);
                        gSum += logD[t];
                        gPrefix[t] = gSum;
                        d[t] = ftzExpF(gSum);
                        sW[t] = beta[t] * d[t];
                        sU[t] = beta[t] * 8.f;
                    }
                    const u32 cPad8 = (validC + 7u) & ~7u;
                    for (u32 k = validC; k < cPad8; ++k) { sW[k] = 0.f; sU[k] = 0.f; gPrefix[k] = 0.f; }
                    const float gLast = gPrefix[validC - 1];
                    const float dLast = d[validC - 1];
                    const float32x4_t vgLast = vdupq_n_f32(gLast);
                    t = 0;
                    for (; t + 4u <= validC; t += 4u)
                        vst1q_f32(tail + t, fastExpNeg4(vsubq_f32(vgLast, vld1q_f32(gPrefix + t))));
                    for (; t < validC; ++t) tail[t] = ftzExpF(gLast - gPrefix[t]);

                    convolveHead128_f16<CHUNK>(vPlane, curStart, curValid, globalOrigin, 16 + hv / 2, vBand,
                                               convRing, convW, tls->hV, chunkOff, validC, false, false);

                    const float32x4_t v16 = vdupq_n_f32(16.f);
                    for (u32 i = 0; i < validC; ++i) {
                        const float32x4_t vgi = vdupq_n_f32(gPrefix[i]);
                        const float32x4_t vbi = vdupq_n_f32(beta[i]);
                        const float *kkR = KK + i * CHUNK, *qkR = QK + i * CHUNK;
                        float *aR = A + i * CHUNK;
                        float16_t *hqR = tls->hQKm + i * CHUNK;
                        for (u32 j = 0; j < i; j += 4u) {
                            float32x4_t eij = fastExpNeg4(vsubq_f32(vgi, vld1q_f32(gPrefix + j)));
                            vst1q_f32(aR + j, vmulq_f32(vmulq_f32(vbi, eij), vld1q_f32(kkR + j)));
                            vst1_f16(hqR + j, vcvt_f16_f32(vmulq_f32(vmulq_f32(vld1q_f32(qkR + j), eij), v16)));
                        }
                        hqR[i] = float16_t(qkR[i] * 16.f);
                        const u32 n8 = (i + 8u) & ~7u;
                        for (u32 k = i + 1u; k < n8; ++k) hqR[k] = float16_t(0.f);
                    }

                    invertUnitLower<CHUNK>(A, R, validC);
                    convertLowerScaledDual<CHUNK>(R, sW, tls->hMw, sU, tls->hMu, validC);

                    // W = (R * diag(beta*d)) @ Kh, U = (R * diag(beta*8)) @ hV (zero hA staging!)
                    lowerTriMul8x16_f16H<CHUNK, 128u>(tls->hMw, tls->Kh, tls->hW, validC);
                    lowerTriMul8x16_f16H<CHUNK, 128u>(tls->hMu, tls->hV, tls->hU, validC);

                    // Single-pass column-slab fused Q@S + (U - W@S) + StateUpdate (reads 32 KiB S ONCE!)
                    fusedQsWsUpdateState_f16H<CHUNK, 128u>(tls->Qh, tls->hW, tls->hU, tls->KhT,
                                                           tail, dLast, tls->sSlab[h], tls->hQS, tls->hEff, validC);

                    lowerTriMul8x16_f16H<CHUNK, 128u>(tls->hQKm, tls->hEff, tls->hIntra, validC);

                    for (u32 r = 0; r < validC; ++r) {
                        const u32 rIdx = chunkOff + r;
                        const u32 localRow = curStart + rIdx;
                        const float16_t *zRow = reinterpret_cast<const float16_t*>(zPlane + size_t(localRow) * 256 + zBand);
                        if (r + 1u < validC) __builtin_prefetch(zRow + 256, 0, 0);
                        const float16_t *inR = tls->hIntra + r * 128;
                        const float16_t *qsR = tls->hQS + r * 128;
                        float16_t *dstH = hvStageH + size_t(rIdx) * 128ULL;
                        const float32x4_t vq = vdupq_n_f32(0.08838834764831844f * (1.f / 128.f));
                        const float32x4_t vdt = vdupq_n_f32(d[r] * (0.08838834764831844f * 0.125f));
                        float32x4_t vss0 = vdupq_n_f32(0.f), vss1 = vdupq_n_f32(0.f);
                        alignas(64) float rawO[128];
                        for (u32 c = 0; c < 128u; c += 8u) {
                            float16x8_t inh = vld1q_f16(inR + c);
                            float16x8_t qsh = vld1q_f16(qsR + c);
                            float32x4_t v0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(inh)),  vq), vdt, vcvt_f32_f16(vget_low_f16(qsh)));
                            float32x4_t v1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(inh)), vq), vdt, vcvt_f32_f16(vget_high_f16(qsh)));
                            vst1q_f32(rawO + c, v0); vst1q_f32(rawO + c + 4, v1);
                            vss0 = vfmaq_f32(vss0, v0, v0); vss1 = vfmaq_f32(vss1, v1, v1);
                        }
                        const float32x4_t vInv = vdupq_n_f32(fastRsqrtF(vaddvq_f32(vaddq_f32(vss0, vss1)) * (1.f / 128.f) + 1.e-6f));
                        float32x4_t vpk0 = vdupq_n_f32(1.e-6f), vpk1 = vpk0;
                        for (u32 c = 0; c < 128u; c += 16u) {
                            float16x8_t z0 = vld1q_f16(zRow + c + 0), z1 = vld1q_f16(zRow + c + 8);
                            float32x4_t g00, g01, g10, g11;
                            fastSigmoid16_f32(vcvt_f32_f16(vget_low_f16(z0)), vcvt_f32_f16(vget_high_f16(z0)),
                                              vcvt_f32_f16(vget_low_f16(z1)), vcvt_f32_f16(vget_high_f16(z1)),
                                              g00, g01, g10, g11);
                            float32x4_t o00 = vmulq_f32(vmulq_f32(vld1q_f32(rawO + c + 0),  vInv), vmulq_f32(vld1q_f32(outNormW + c + 0),  g00));
                            float32x4_t o01 = vmulq_f32(vmulq_f32(vld1q_f32(rawO + c + 4),  vInv), vmulq_f32(vld1q_f32(outNormW + c + 4),  g01));
                            float32x4_t o10 = vmulq_f32(vmulq_f32(vld1q_f32(rawO + c + 8),  vInv), vmulq_f32(vld1q_f32(outNormW + c + 8),  g10));
                            float32x4_t o11 = vmulq_f32(vmulq_f32(vld1q_f32(rawO + c + 12), vInv), vmulq_f32(vld1q_f32(outNormW + c + 12), g11));
                            vpk0 = vmaxq_f32(vpk0, vmaxq_f32(vabsq_f32(o00), vabsq_f32(o10)));
                            vpk1 = vmaxq_f32(vpk1, vmaxq_f32(vabsq_f32(o01), vabsq_f32(o11)));
                            vst1q_f16(dstH + c + 0, vcombine_f16(vcvt_f16_f32(o00), vcvt_f16_f32(o01)));
                            vst1q_f16(dstH + c + 8, vcombine_f16(vcvt_f16_f32(o10), vcvt_f16_f32(o11)));
                        }
                        if (pkOut) pkOut[rIdx] = vmaxvq_f32(vmaxq_f32(vpk0, vpk1));
                    }
                }
#else
                convolveHead128(qPlane, curStart, curValid, globalOrigin, hk / 2, qkBand,
                                convRing, convW, tls->Q, chunkOff, validC, true, true,
                                qInitRing, writeQkRing);
                convolveHead128(kPlane, curStart, curValid, globalOrigin, 8 + hk / 2, qkBand,
                                convRing, convW, tls->K, chunkOff, validC, true, false,
                                kInitRing, writeQkRing);
                computeKkQk64(tls->Q, tls->K, KK, QK, validC);
                for (u32 h = hStart; h < hEnd; ++h) {
                    const u32 hv = hvPair[h];
                    const Half *vPlane = apBase + size_t(16 + hv / 2) * 4096ULL * 256ULL;
                    const Half *zPlane = apBase + size_t(32 + hv / 2) * 4096ULL * 256ULL;
                    const u32 vBand = hv & 1u, zBand = vBand * 128u;
                    const float aParam = ssmA[hv], biasParam = ssmBias[hv];
                    float *hvStage = gatedStage + size_t(hv) * curValid * 128ULL;
                    float *pkOut = hvPeaks ? (hvPeaks + size_t(hv) * curValid) : nullptr;
                    float gSum = 0.f;
                    for (u32 t = 0; t < validC; ++t) {
                        const float *baRow = baBase + size_t(curStart + chunkOff + t) * 64ULL;
                        beta[t] = sigmoidF(baRow[hv]);
                        logD[t] = gdnLogStep(baRow[32 + hv], biasParam, aParam);
                        gSum += logD[t]; gPrefix[t] = gSum; d[t] = ftzExpF(gSum);
                    }
                    const float gLast = gPrefix[validC - 1], dLast = d[validC - 1];
                    for (u32 t = 0; t < validC; ++t) tail[t] = ftzExpF(gLast - gPrefix[t]);
                    convolveHead128(vPlane, curStart, curValid, globalOrigin, 16 + hv / 2, vBand, convRing, convW, tls->V, chunkOff, validC, false, false);
                    std::memset(A, 0, sizeof(A)); std::memset(QKm, 0, sizeof(QKm));
                    for (u32 i = 0; i < validC; ++i) {
                        for (u32 j = 0; j < i; ++j) {
                            float eij = ftzExpF(gPrefix[i] - gPrefix[j]);
                            A[i * 64 + j] = beta[i] * eij * KK[i * 64 + j];
                            QKm[i * 64 + j] = QK[i * 64 + j] * eij;
                        }
                        QKm[i * 64 + i] = QK[i * 64 + i];
                    }
                    invertUnitLower64(A, R, validC);
                    for (u32 t = 0; t < validC; ++t) {
                        float bdt = beta[t] * d[t], bt = beta[t];
                        for (u32 c = 0; c < 128; ++c) {
                            tls->BK[t * 128 + c] = bdt * tls->K[t * 128 + c];
                            tls->BV[t * 128 + c] = bt * tls->V[t * 128 + c];
                        }
                    }
                    lowerTriMul128(R, tls->BK, tls->W, validC);
                    lowerTriMul128(R, tls->BV, tls->U, validC);
                    gemmMx128x128(tls->W, tls->S[h], tls->WS, validC);
                    gemmMx128x128(tls->Q, tls->S[h], tls->QS, validC);
                    for (u32 t = 0; t < validC; ++t) {
                        float tt = tail[t];
                        for (u32 c = 0; c < 128; ++c) {
                            float diff = tls->U[t * 128 + c] - tls->WS[t * 128 + c];
                            tls->Eff[t * 128 + c] = diff; tls->Weighted[t * 128 + c] = tt * diff;
                        }
                    }
                    lowerTriMul128(QKm, tls->Eff, tls->Intra, validC);
                    for (u32 t = 0; t < validC; ++t) {
                        const u32 rIdx = chunkOff + t;
                        const u32 localRow = curStart + rIdx;
                        const Half *zRow = zPlane + size_t(localRow) * 256 + zBand;
                        float rawO[128], ss = 0.f; const float dt = d[t];
                        for (u32 c = 0; c < 128; ++c) { float v = tls->Intra[t * 128 + c] + dt * tls->QS[t * 128 + c]; rawO[c] = v; ss += v * v; }
                        const float inv = 1.f / std::sqrt(ss * (1.f / 128.f) + 1.e-6f);
                        float *dst = hvStage + size_t(rIdx) * 128ULL;
                        float rpk = 1.e-6f;
                        for (u32 c = 0; c < 128; ++c) {
                            float ov = rawO[c] * inv * outNormW[c] * sigmoidF(float(zRow[c]));
                            dst[c] = ov;
                            rpk = std::max(rpk, std::abs(ov));
                        }
                        if (pkOut) pkOut[rIdx] = rpk;
                    }
                    updateState128(tls->S[h], dLast, tls->K, tls->Weighted, validC);
                }
#endif
            }
            for (u32 h = hStart; h < hEnd; ++h) {
#if PF70_HAS_FP16_NEON
                packStateZnSlabH<8u>(tls->sSlab[h], bank0Zn + size_t(hvPair[h]) * 16384ULL, 0u);
#else
                packStateZn(tls->S[h], bank0Zn + size_t(hvPair[h]) * 16384ULL);
#endif
            }
        }
    });

#if PF70_HAS_FP16_NEON
    if (useHalfV) {
        // Fast 8-core in-place OutRMSNorm * sig(Z) merge across the 2*nOver Half-V-Heads (<0.25 ms!)
        const u32 nHalfHeads = 2u * nOver;
        const u32 rowTiles = (curValid + 63u) >> 6;
        cpu12.parallelForTop(nHalfHeads * rowTiles, 1u, 8u, [&](u32 tLo, u32 tHi) {
            for (u32 t = tLo; t < tHi; ++t) {
                const u32 hi = t / rowTiles;
                const u32 rt = t % rowTiles;
                const u32 rLo = rt << 6, rHi = std::min(curValid, rLo + 64u);
                const u32 ov = hi >> 1, h = hi & 1u;
                const u32 pIdx = nFull + ov;
                const u32 hk = hkLo + pIdx;
                const u32 hv = hk + h * 16u;
                const Half *zPlane = apBase + size_t(32 + hv / 2) * 4096ULL * 256ULL;
                const u32 zBand = (hv & 1u) * 128u;
                const float *hvRaw = halfRawO.data() + size_t(hi) * curValid * 128ULL;
                float16_t *hvStageH = reinterpret_cast<float16_t*>(gatedStageH + size_t(hv) * curValid * 128ULL);
                float *pkOut = hvPeaks ? (hvPeaks + size_t(hv) * curValid) : nullptr;
                const float *sq0 = halfSumSq.data() + size_t(hi * 2u + 0u) * curValid;
                const float *sq1 = halfSumSq.data() + size_t(hi * 2u + 1u) * curValid;
                for (u32 r = rLo; r < rHi; ++r) {
                    const float ss = sq0[r] + sq1[r];
                    const float32x4_t vInv = vdupq_n_f32(fastRsqrtF(ss * (1.f / 128.f) + 1.e-6f));
                    const float16_t *zRow = reinterpret_cast<const float16_t*>(zPlane + size_t(curStart + r) * 256 + zBand);
                    const float *src = hvRaw + size_t(r) * 128ULL;
                    float16_t *dstH = hvStageH + size_t(r) * 128ULL;
                    float32x4_t vpk0 = vdupq_n_f32(1.e-6f), vpk1 = vpk0;
                    for (u32 c = 0; c < 128u; c += 16u) {
                        float16x8_t z0 = vld1q_f16(zRow + c + 0), z1 = vld1q_f16(zRow + c + 8);
                        float32x4_t g00, g01, g10, g11;
                        fastSigmoid16_f32(vcvt_f32_f16(vget_low_f16(z0)), vcvt_f32_f16(vget_high_f16(z0)),
                                          vcvt_f32_f16(vget_low_f16(z1)), vcvt_f32_f16(vget_high_f16(z1)),
                                          g00, g01, g10, g11);
                        float32x4_t o00 = vmulq_f32(vmulq_f32(vld1q_f32(src + c + 0),  vInv), vmulq_f32(vld1q_f32(outNormW + c + 0),  g00));
                        float32x4_t o01 = vmulq_f32(vmulq_f32(vld1q_f32(src + c + 4),  vInv), vmulq_f32(vld1q_f32(outNormW + c + 4),  g01));
                        float32x4_t o10 = vmulq_f32(vmulq_f32(vld1q_f32(src + c + 8),  vInv), vmulq_f32(vld1q_f32(outNormW + c + 8),  g10));
                        float32x4_t o11 = vmulq_f32(vmulq_f32(vld1q_f32(src + c + 12), vInv), vmulq_f32(vld1q_f32(outNormW + c + 12), g11));
                        vpk0 = vmaxq_f32(vpk0, vmaxq_f32(vabsq_f32(o00), vabsq_f32(o10)));
                        vpk1 = vmaxq_f32(vpk1, vmaxq_f32(vabsq_f32(o01), vabsq_f32(o11)));
                        vst1q_f16(dstH + c + 0, vcombine_f16(vcvt_f16_f32(o00), vcvt_f16_f32(o01)));
                        vst1q_f16(dstH + c + 8, vcombine_f16(vcvt_f16_f32(o10), vcvt_f16_f32(o11)));
                    }
                    if (pkOut) pkOut[r] = vmaxvq_f32(vmaxq_f32(vpk0, vpk1));
                }
            }
        });
    }
#endif
}

inline void runPaired16Range(csr::Cpu12 &cpu12, u32 hkLo, u32 hkHi, u32 curStart, u32 curValid,
                             u32 globalOrigin, bool zeroInit,
                             const Half *apBase, const float *baBase,
                             const float *ssmA, const float *ssmBias,
                             const float *convW, const float *outNormW,
                             float *convRing, Half *bank0Zn,
#if PF70_HAS_FP16_NEON
                             Half *gatedStageH,
#else
                             float *gatedStage,
#endif
                             float *hvPeaks) {
    if (curValid >= 256u) {
        runPaired16RangeT<16u>(cpu12, hkLo, hkHi, curStart, curValid, globalOrigin, zeroInit,
                               apBase, baBase, ssmA, ssmBias, convW, outNormW,
                               convRing, bank0Zn,
#if PF70_HAS_FP16_NEON
                               gatedStageH,
#else
                               gatedStage,
#endif
                               hvPeaks);
    } else {
        runPaired16RangeT<64u>(cpu12, hkLo, hkHi, curStart, curValid, globalOrigin, zeroInit,
                               apBase, baBase, ssmA, ssmBias, convW, outNormW,
                               convRing, bank0Zn,
#if PF70_HAS_FP16_NEON
                               gatedStageH,
#else
                               gatedStage,
#endif
                               hvPeaks);
    }
}
