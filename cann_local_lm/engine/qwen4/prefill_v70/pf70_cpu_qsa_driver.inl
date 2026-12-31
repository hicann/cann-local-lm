// Private modular unit included by pf70_cpu_qsa.h — do not include directly.

// Host-RAM staging buffer for sparse QSA indexer inputs (kblk + qidxH), populated synchronously
// BEFORE launching NPU pf70_qsa_ao(subMode=2) so CPU issues ZERO dc civac and ZERO DMA-BUF kblk/qidxH
// reads concurrently with NPU DMA reads!
struct HostPanelStaging {
    std::vector<Half> kblkHost;
    std::vector<Half> qidxHost;
};

inline void preparePanelsRangeCpu(csr::Cpu12 &cpu12, u32 layer, u32 start, u32 mLo, u32 mHi, u32 totalValid,
                                  bool sparse, u32 capacity, bool w3Trunk,
                                  const uint8_t *layerBank, const uint8_t *pdState, const uint8_t *workArena,
                                  HostPanelStaging &staging) {
    require(layer < 40u && (layer % 4u) == 3u);
    require((start % 64u) == 0u && totalValid > 0u && totalValid <= 4096u && start <= 18424u - totalValid);
    require(mLo <= mHi && mHi <= totalValid && (mLo % 128u) == 0u && ((mHi % 128u) == 0u || mHi == totalValid));
    require(capacity == 256u || (capacity >= (w3Trunk ? 128u : 192u) && capacity <= 224u));
    require(layerBank != nullptr && pdState != nullptr && workArena != nullptr);
    if (mLo == mHi) return;

    const u32 qsaIdx = layer >> 2;
    const Half *kvBase = reinterpret_cast<const Half*>(
        pdState + detail::kKvOffBytes + u64(qsaIdx) * 18432ULL * 2048ULL);
    const Half *kBase  = kvBase;
    const Half *vBase  = kvBase + 18432ULL * 512ULL;
    const Half *kblk   = reinterpret_cast<const Half*>(
        pdState + detail::kBlkOffBytes + u64(qsaIdx) * 4608ULL * 256ULL);
    const Half *apBase = reinterpret_cast<const Half*>(workArena + detail::kApOffBytes);
    const Half *qidxH  = reinterpret_cast<const Half*>(workArena + detail::kQidxHBytes);

    const u32 maxPos = start + mHi;
    const u32 maxBlk = sparse ? (maxPos / 4u) : 0u;
    const bool anySparse = sparse && (maxBlk > 524u);
    if (anySparse) {
        const size_t needKblk = size_t(maxBlk) * 128ULL;
        if (staging.kblkHost.size() < needKblk) staging.kblkHost.resize(needKblk);
        constexpr size_t kNeedQidx = 4ULL * 4096ULL * 128ULL;
        if (staging.qidxHost.size() < kNeedQidx) staging.qidxHost.resize(kNeedQidx);
    }

    const u32 nKvChunks   = (maxPos + 255u) / 256u;
    const u32 nApPlanes   = 32u;
    const u32 nKblkChunks = anySparse ? ((maxBlk + 255u) / 256u) : 0u;
    const u32 nQidxHeads  = anySparse ? 4u : 0u;
    const u32 totalPrep   = nKvChunks + nApPlanes + nKblkChunks + nQidxHeads;
    const size_t apBytes  = size_t(mHi - mLo) * 512ULL;
    const size_t qiBytes  = size_t(mHi - mLo) * 256ULL;

    detail::dispatchTop8(cpu12, totalPrep, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            if (t < nKvChunks) {
                const u32 p0 = t * 256u;
                const u32 p1 = std::min(maxPos, p0 + 256u);
                if (p0 < p1) {
                    const size_t bytes = size_t(p1 - p0) * 1024ULL;
                    detail::civacNoBar(kBase + size_t(p0) * 512ULL, bytes);
                    detail::civacNoBar(vBase + size_t(p0) * 512ULL, bytes);
                }
            } else if (t < nKvChunks + nApPlanes) {
                const u32 p = t - nKvChunks;
                detail::civacNoBar(apBase + (size_t(p) * 4096ULL + size_t(mLo)) * 256ULL, apBytes);
            } else if (t < nKvChunks + nApPlanes + nKblkChunks) {
                const u32 kc = t - (nKvChunks + nApPlanes);
                const u32 b0 = kc * 256u;
                const u32 b1 = std::min(maxBlk, b0 + 256u);
                if (b0 < b1) {
                    const Half *src = kblk + size_t(b0) * 128ULL;
                    Half *dst = staging.kblkHost.data() + size_t(b0) * 128ULL;
                    const size_t bytes = size_t(b1 - b0) * 256ULL;
                    detail::civacNoBar(src, bytes);
                    detail::civacBarrier();
                    std::memcpy(dst, src, bytes);
                }
            } else {
                const u32 h = t - (nKvChunks + nApPlanes + nKblkChunks);
                const size_t off = (size_t(h) * 4096ULL + size_t(mLo)) * 128ULL;
                const Half *src = qidxH + off;
                Half *dst = staging.qidxHost.data() + off;
                detail::civacNoBar(src, qiBytes);
                detail::civacBarrier();
                std::memcpy(dst, src, qiBytes);
            }
        }
        detail::civacBarrier();
    });
}

// Split prepare helpers for Stage P1-E persistent QSA doorbell:
// 1) Pre-KV: invalidates already-ready Ap planes [mLo, mHi) and prior-chunk KV [0, start) while NPU runs publishKV+Index.
inline void preparePanelsPreKvCpu(csr::Cpu12 &cpu12, u32 layer, u32 start, u32 mLo, u32 mHi, u32 totalValid,
                                  const uint8_t *pdState, const uint8_t *workArena) {
    require(layer < 40u && (layer % 4u) == 3u);
    require((start % 64u) == 0u && totalValid > 0u && totalValid <= 4096u && start <= 18424u - totalValid);
    require(mLo <= mHi && mHi <= totalValid && (mLo % 128u) == 0u && ((mHi % 128u) == 0u || mHi == totalValid));
    require(pdState != nullptr && workArena != nullptr);
    if (mLo == mHi) return;

    const u32 qsaIdx = layer >> 2;
    const Half *kvBase = reinterpret_cast<const Half*>(
        pdState + detail::kKvOffBytes + u64(qsaIdx) * 18432ULL * 2048ULL);
    const Half *kBase  = kvBase;
    const Half *vBase  = kvBase + 18432ULL * 512ULL;
    const Half *apBase = reinterpret_cast<const Half*>(workArena + detail::kApOffBytes);

    const u32 nPriorKv  = (start + 255u) / 256u;
    const u32 nApPlanes = 32u;
    const u32 totalPrep = nPriorKv + nApPlanes;
    const size_t apBytes = size_t(mHi - mLo) * 512ULL;

    detail::dispatchTop8(cpu12, totalPrep, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            if (t < nPriorKv) {
                const u32 p0 = t * 256u;
                const u32 p1 = std::min(start, p0 + 256u);
                if (p0 < p1) {
                    const size_t bytes = size_t(p1 - p0) * 1024ULL;
                    detail::civacNoBar(kBase + size_t(p0) * 512ULL, bytes);
                    detail::civacNoBar(vBase + size_t(p0) * 512ULL, bytes);
                }
            } else {
                const u32 p = t - nPriorKv;
                detail::civacNoBar(apBase + (size_t(p) * 4096ULL + size_t(mLo)) * 256ULL, apBytes);
            }
        }
        detail::civacBarrier();
    });
}

// 2) Post-KV: invalidates newly published KV [start, start + mHi) and stages sparse kblk/qidxH immediately after QsaDbOut.
inline void preparePanelsPostKvCpu(csr::Cpu12 &cpu12, u32 layer, u32 start, u32 mLo, u32 mHi, u32 totalValid,
                                   bool sparse, const uint8_t *pdState, const uint8_t *workArena,
                                   HostPanelStaging &staging) {
    require(layer < 40u && (layer % 4u) == 3u);
    require((start % 64u) == 0u && totalValid > 0u && totalValid <= 4096u && start <= 18424u - totalValid);
    require(mLo <= mHi && mHi <= totalValid && (mLo % 128u) == 0u && ((mHi % 128u) == 0u || mHi == totalValid));
    require(pdState != nullptr && workArena != nullptr);
    if (mLo == mHi) return;

    const u32 qsaIdx = layer >> 2;
    const Half *kvBase = reinterpret_cast<const Half*>(
        pdState + detail::kKvOffBytes + u64(qsaIdx) * 18432ULL * 2048ULL);
    const Half *kBase  = kvBase;
    const Half *vBase  = kvBase + 18432ULL * 512ULL;
    const Half *kblk   = reinterpret_cast<const Half*>(
        pdState + detail::kBlkOffBytes + u64(qsaIdx) * 4608ULL * 256ULL);
    const Half *qidxH  = reinterpret_cast<const Half*>(workArena + detail::kQidxHBytes);

    const u32 maxPos = start + mHi;
    const u32 maxBlk = sparse ? (maxPos / 4u) : 0u;
    const bool anySparse = sparse && (maxBlk > 524u);
    if (anySparse) {
        const size_t needKblk = size_t(maxBlk) * 128ULL;
        if (staging.kblkHost.size() < needKblk) staging.kblkHost.resize(needKblk);
        constexpr size_t kNeedQidx = 4ULL * 4096ULL * 128ULL;
        if (staging.qidxHost.size() < kNeedQidx) staging.qidxHost.resize(kNeedQidx);
    }

    const u32 nNewKv      = (mHi + 255u) / 256u;
    const u32 nKblkChunks = anySparse ? ((maxBlk + 255u) / 256u) : 0u;
    const u32 nQidxHeads  = anySparse ? 4u : 0u;
    const u32 totalPrep   = nNewKv + nKblkChunks + nQidxHeads;
    const size_t qiBytes  = size_t(mHi - mLo) * 256ULL;

    detail::dispatchTop8(cpu12, totalPrep, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            if (t < nNewKv) {
                const u32 p0 = start + t * 256u;
                const u32 p1 = std::min(maxPos, p0 + 256u);
                if (p0 < p1) {
                    const size_t bytes = size_t(p1 - p0) * 1024ULL;
                    detail::civacNoBar(kBase + size_t(p0) * 512ULL, bytes);
                    detail::civacNoBar(vBase + size_t(p0) * 512ULL, bytes);
                }
            } else if (t < nNewKv + nKblkChunks) {
                const u32 kc = t - nNewKv;
                const u32 b0 = kc * 256u;
                const u32 b1 = std::min(maxBlk, b0 + 256u);
                if (b0 < b1) {
                    const Half *src = kblk + size_t(b0) * 128ULL;
                    Half *dst = staging.kblkHost.data() + size_t(b0) * 128ULL;
                    const size_t bytes = size_t(b1 - b0) * 256ULL;
                    detail::civacNoBar(src, bytes);
                    detail::civacBarrier();
                    std::memcpy(dst, src, bytes);
                }
            } else {
                const u32 h = t - (nNewKv + nKblkChunks);
                const size_t off = (size_t(h) * 4096ULL + size_t(mLo)) * 128ULL;
                const Half *src = qidxH + off;
                Half *dst = staging.qidxHost.data() + off;
                detail::civacNoBar(src, qiBytes);
                detail::civacBarrier();
                std::memcpy(dst, src, qiBytes);
            }
        }
        detail::civacBarrier();
    });
}

inline void publishPanelsRangeCpu(csr::Cpu12 &cpu12, u32 mLo, u32 mHi, uint8_t *workArena) {
    require(mLo <= mHi && mHi <= 4096u && (mLo % 128u) == 0u && workArena != nullptr);
    if (mLo == mHi) return;
    int8_t *actDst = reinterpret_cast<int8_t*>(workArena + detail::kActOffBytes);
    float  *sc4Dst = reinterpret_cast<float*>(workArena + detail::kSc4OffBytes);
    const u32 pLo = mLo >> 7;
    const u32 pHi = (mHi + 127u) >> 7;
    const u32 nPanels = pHi - pLo;
    const u32 scHi = (mHi + 127u) & ~127u;
    detail::dispatchTop8(cpu12, nPanels * 8u, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            const u32 ks = t / nPanels;
            const u32 p  = pLo + (t % nPanels);
            detail::civacNoBar(actDst + (ks * 32u + p) * 65536u, 65536ULL);
        }
        if (tLo == 0u) {
            detail::civacNoBar(sc4Dst + mLo, size_t(scHi - mLo) * sizeof(float));
        }
        detail::civacBarrier();
    });
}

// Compute [mLo, mHi) QSA query panels on CPU with ZERO dc civac calls during concurrent NPU subMode=2!
inline void computePanelsRangeCpu(csr::Cpu12 &cpu12, u32 layer, u32 start, u32 mLo, u32 mHi, u32 totalValid,
                                  bool sparse, u32 capacity, bool w3Trunk,
                                  const uint8_t *layerBank, const uint8_t *pdState, uint8_t *workArena,
                                  const HostPanelStaging *staging = nullptr, bool aw4Attn = false) {
    require(layer < 40u && (layer % 4u) == 3u);
    require((start % 64u) == 0u && totalValid > 0u && totalValid <= 4096u && start <= 18424u - totalValid);
    require(mLo <= mHi && mHi <= totalValid && (mLo % 128u) == 0u && ((mHi % 128u) == 0u || mHi == totalValid));
    require(capacity == 256u || (capacity >= (w3Trunk ? 128u : 192u) && capacity <= 224u));
    require(layerBank != nullptr && pdState != nullptr && workArena != nullptr);
    if (mLo == mHi) return;

    const u64 expStride = w3Trunk ? 1277952ULL : 1622016ULL;
    const uint8_t *weights = layerBank + u64(capacity) * expStride;
    const float *qnorm  = reinterpret_cast<const float*>(weights + detail::kQnormOffset + (aw4Attn ? 104ULL * 4096ULL : 0ULL));
    alignas(64) Half qnormH[256];
    for (u32 i = 0; i < 256; ++i) qnormH[i] = Half(qnorm[i]);
    const float *cosTab = reinterpret_cast<const float*>(pdState + detail::kCosOffBytes);
    const float *sinTab = reinterpret_cast<const float*>(pdState + detail::kSinOffBytes);

    const u32 qsaIdx = layer >> 2;
    const Half *kvBase = reinterpret_cast<const Half*>(
        pdState + detail::kKvOffBytes + u64(qsaIdx) * 18432ULL * 2048ULL);
    const Half *kBase  = kvBase;
    const Half *vBase  = kvBase + 18432ULL * 512ULL;
    const Half *kblkRaw = reinterpret_cast<const Half*>(
        pdState + detail::kBlkOffBytes + u64(qsaIdx) * 4608ULL * 256ULL);

    const Half *apBase  = reinterpret_cast<const Half*>(workArena + detail::kApOffBytes);
    const Half *qidxRaw = reinterpret_cast<const Half*>(workArena + detail::kQidxHBytes);
    int8_t *actDst      = reinterpret_cast<int8_t*>(workArena + detail::kActOffBytes);
    float *sc4Dst       = reinterpret_cast<float*>(workArena + detail::kSc4OffBytes);

    const u32 maxPos = start + mHi;
    const u32 maxBlk = sparse ? (maxPos / 4u) : 0u;
    const bool anySparse = sparse && (maxBlk > 524u);
    const Half *kblk  = (anySparse && staging && staging->kblkHost.size() >= size_t(maxBlk) * 128ULL)
        ? staging->kblkHost.data() : kblkRaw;
    const Half *qidxH = (anySparse && staging && staging->qidxHost.size() >= 4ULL * 4096ULL * 128ULL)
        ? staging->qidxHost.data() : qidxRaw;

    // Double-ended dynamic 8-row panel stealing (Big+SMT claim heavy top tasks, Little claim light bottom tasks with runway guard!)
    const u32 full8Hi = mLo + ((mHi - mLo) & ~7u);
    const u32 nTasks = (full8Hi - mLo) / 8u;
    const int extraMode = detail::gQsaExtraMode.load(std::memory_order_relaxed);
    const u32 littleRes = (start == 0u) ? 24u : 40u;
    detail::extraPool().dispatch(cpu12, nTasks, extraMode, littleRes, [&](u32 task) {
        alignas(64) Half  qPanel[4][8][256];      // 16 KiB (L1D-resident!)
        alignas(64) Half  oPanelH[4][8][256];     // 16 KiB (L1D-resident!)
        alignas(64) float mPanel[4][8];
        alignas(64) float lPanel[4][8];
        alignas(64) Half  pPacked[2 * 384];       // 1.5 KiB packed P for 2 groups x 16 rows x 24 keys
        alignas(64) float alphaBatch[4 * 8];
        alignas(64) float gatedBatch[4][16][256]; // 64 KiB
        alignas(64) uint16_t selBlocks[4][508];   // 4 KiB
        const Half *kPtrs[24];
        const Half *vPtrs[24];

        auto padTailPtrs = [&](u32 nKeys) {
            const u32 padEnd = (nKeys + 3u) & ~3u;
            for (u32 j = nKeys; j < padEnd; ++j) vPtrs[j] = vPtrs[0];
        };

        {
            const u32 m0 = mLo + task * 8u;
            const u32 maxTaskBlocks = sparse ? ((start + m0 + 8u) / 4u) : 0u;
            if (!sparse || maxTaskBlocks <= 524u) {
                // DENSE FAST PATH: 2 micro-batches of 4 tokens (4x6 QK^T + 16x8 PV, 44 KiB L1D-resident!)
                for (u32 sub = 0; sub < 2; ++sub) {
                    const u32 mb = m0 + sub * 4u;
                    float rowPeaks[4] = {1.e-6f, 1.e-6f, 1.e-6f, 1.e-6f};

                    for (u32 kvHead = 0; kvHead < 2; ++kvHead) {
                        const u32 firstHead = kvHead * 8u;
                        for (u32 r = 0; r < 4; ++r) {
                            const u32 m = mb + r;
                            const u32 pos = start + m;
                            const float *co = cosTab + size_t(pos) * 32ULL;
                            const float *sn = sinTab + size_t(pos) * 32ULL;
                            for (u32 hq = 0; hq < 8; ++hq) {
                                const Half *qSrc = apBase + (size_t(2u * (firstHead + hq)) * 4096ULL + size_t(m)) * 256ULL;
                                detail::normRotateScaleQ256(qPanel[r][hq], qSrc, qnorm, qnormH, co, sn);
                                mPanel[r][hq] = -3.40282346e38f;
                                lPanel[r][hq] = 0.f;
                            }
                        }

                        const Half *kH = kBase + size_t(kvHead) * 256ULL;
                        const Half *vH = vBase + size_t(kvHead) * 256ULL;
                        const u32 fullLimit = start + mb;

                        for (u32 kb = 0; kb < fullLimit; kb += 24u) {
                            const u32 nKeys = (fullLimit - kb < 24u) ? (fullLimit - kb) : 24u;
                            for (u32 j = 0; j < nKeys; ++j) {
                                kPtrs[j] = kH + size_t(kb + j) * 512ULL;
                                vPtrs[j] = vH + size_t(kb + j) * 512ULL;
                            }
                            padTailPtrs(nKeys);
                            bool firstTile = detail::qkSoftmaxNTokGqa8<4u>(
                                qPanel[0][0], kPtrs, nKeys, pPacked, alphaBatch, mPanel[0], lPanel[0]);
                            detail::pv2TokGqa8(pPacked,        vPtrs, nKeys, alphaBatch,      firstTile, oPanelH[0][0]);
                            detail::pv2TokGqa8(pPacked + 384u, vPtrs, nKeys, alphaBatch + 16, firstTile, oPanelH[2][0]);
                        }

                        // Diagonal causal tail [fullLimit, start + mb + r] (1..4 keys)
                        for (u32 j = 0; j < 4; ++j) {
                            kPtrs[j] = kH + size_t(fullLimit + j) * 512ULL;
                            vPtrs[j] = vH + size_t(fullLimit + j) * 512ULL;
                        }
                        for (u32 r = 0; r < 4; ++r) {
                            bool ft = detail::qkSoftmax1TokGqa8(
                                qPanel[r][0], kPtrs, r + 1u, pPacked, alphaBatch, mPanel[r], lPanel[r]);
                            detail::pv1TokGqa8(pPacked, vPtrs, r + 1u, alphaBatch, ft, oPanelH[r][0]);
                            float pk = detail::applyOutGate8(gatedBatch[r][firstHead], oPanelH[r][0],
                                                             lPanel[r], apBase, firstHead, mb + r);
                            rowPeaks[r] = std::max(rowPeaks[r], pk);
                        }
                    }

                    detail::quantize4RowsToActNz(gatedBatch, rowPeaks, mb, actDst, sc4Dst);
                }
            } else {
                // SPARSE FAST PATH: 4x4 batched FP16 indexer + 4-way & ALL-6-pairs 2-token reuse!
                uint16_t common4[508];
                uint16_t extra4[4][508];
                uint16_t pairCom[6][508];
                uint16_t remA[4][508];
                uint16_t remB[4][508];
                uint16_t uniq1[4][508];
                for (u32 sub = 0; sub < 2; ++sub) {
                    const u32 mb = m0 + sub * 4u;
                    bool isSp[4];
                    u32 compArr[4];
                    float rowPeaks[4] = {1.e-6f, 1.e-6f, 1.e-6f, 1.e-6f};
                    bool all4Sparse = true;
                    for (u32 r = 0; r < 4; ++r) {
                        const u32 pos = start + mb + r;
                        compArr[r] = (pos + 1u) / 4u;
                        isSp[r] = (compArr[r] > 524u);
                        all4Sparse = all4Sparse && isSp[r];
                    }
                    if (all4Sparse) {
                        detail::selectSparseBlocks508x4(selBlocks, qidxH, mb, kblk, compArr);
                    } else {
                        for (u32 r = 0; r < 4; ++r) {
                            if (isSp[r]) {
                                const u32 m = mb + r;
                                detail::selectSparseBlocks508(
                                    selBlocks[r],
                                    qidxH + (0ULL * 4096ULL + size_t(m)) * 128ULL,
                                    qidxH + (1ULL * 4096ULL + size_t(m)) * 128ULL,
                                    qidxH + (2ULL * 4096ULL + size_t(m)) * 128ULL,
                                    qidxH + (3ULL * 4096ULL + size_t(m)) * 128ULL,
                                    kblk, compArr[r]);
                            }
                        }
                    }

                    u32 nCommon4 = 0u, nExtra4[4] = {0u, 0u, 0u, 0u};
                    u32 nPairCom[6] = {0u, 0u, 0u, 0u, 0u, 0u};
                    u32 nRemA[4] = {0u, 0u, 0u, 0u}, nRemB[4] = {0u, 0u, 0u, 0u}, nUniq1[4] = {0u, 0u, 0u, 0u};
                    if (all4Sparse) {
                        u32 idx[4] = {0u, 0u, 0u, 0u};
                        while (idx[0] < 508u || idx[1] < 508u || idx[2] < 508u || idx[3] < 508u) {
                            uint16_t mn = 0xFFFFu;
                            for (u32 r = 0; r < 4; ++r)
                                if (idx[r] < 508u && selBlocks[r][idx[r]] < mn) mn = selBlocks[r][idx[r]];
                            bool inAll = true;
                            for (u32 r = 0; r < 4; ++r)
                                if (idx[r] >= 508u || selBlocks[r][idx[r]] != mn) { inAll = false; break; }
                            if (inAll) {
                                common4[nCommon4++] = mn;
                                for (u32 r = 0; r < 4; ++r) ++idx[r];
                            } else {
                                for (u32 r = 0; r < 4; ++r)
                                    if (idx[r] < 508u && selBlocks[r][idx[r]] == mn) {
                                        extra4[r][nExtra4[r]++] = mn;
                                        ++idx[r];
                                    }
                            }
                        }
                        // All 6 pairs: (0,1), (2,3), (0,2), (1,3), (0,3), (1,2) -> cuts slow 1-token uniq1 in HALF!
                        detail::intersectPair(extra4[0], nExtra4[0], extra4[1], nExtra4[1],
                                              pairCom[0], nPairCom[0], remA[0], nRemA[0], remA[1], nRemA[1]);
                        detail::intersectPair(extra4[2], nExtra4[2], extra4[3], nExtra4[3],
                                              pairCom[1], nPairCom[1], remA[2], nRemA[2], remA[3], nRemA[3]);
                        detail::intersectPair(remA[0], nRemA[0], remA[2], nRemA[2],
                                              pairCom[2], nPairCom[2], remB[0], nRemB[0], remB[2], nRemB[2]);
                        detail::intersectPair(remA[1], nRemA[1], remA[3], nRemA[3],
                                              pairCom[3], nPairCom[3], remB[1], nRemB[1], remB[3], nRemB[3]);
                        detail::intersectPair(remB[0], nRemB[0], remB[3], nRemB[3],
                                              pairCom[4], nPairCom[4], uniq1[0], nUniq1[0], uniq1[3], nUniq1[3]);
                        detail::intersectPair(remB[1], nRemB[1], remB[2], nRemB[2],
                                              pairCom[5], nPairCom[5], uniq1[1], nUniq1[1], uniq1[2], nUniq1[2]);
                    }

                    for (u32 kvHead = 0; kvHead < 2; ++kvHead) {
                        const u32 firstHead = kvHead * 8u;
                        const Half *kH = kBase + size_t(kvHead) * 256ULL;
                        const Half *vH = vBase + size_t(kvHead) * 256ULL;

                        if (all4Sparse) {
                            for (u32 r = 0; r < 4; ++r) {
                                const u32 m = mb + r;
                                const u32 pos = start + m;
                                const float *co = cosTab + size_t(pos) * 32ULL;
                                const float *sn = sinTab + size_t(pos) * 32ULL;
                                for (u32 hq = 0; hq < 8; ++hq) {
                                    const Half *qSrc = apBase + (size_t(2u * (firstHead + hq)) * 4096ULL + size_t(m)) * 256ULL;
                                    detail::normRotateScaleQ256(qPanel[r][hq], qSrc, qnorm, qnormH, co, sn);
                                    mPanel[r][hq] = -3.40282346e38f;
                                    lPanel[r][hq] = 0.f;
                                }
                            }
                            // 1) 4-token shared blocks: 4x6 QK^T + 16x8 PV!
                            for (u32 bi = 0; bi < nCommon4; bi += 6u) {
                                const u32 nb = (nCommon4 - bi < 6u) ? (nCommon4 - bi) : 6u;
                                const u32 nKeys = nb * 4u;
                                for (u32 s = 0; s < nb; ++s) {
                                    const u32 k0 = u32(common4[bi + s]) * 4u;
                                    kPtrs[s * 4u + 0u] = kH + size_t(k0 + 0u) * 512ULL;
                                    kPtrs[s * 4u + 1u] = kH + size_t(k0 + 1u) * 512ULL;
                                    kPtrs[s * 4u + 2u] = kH + size_t(k0 + 2u) * 512ULL;
                                    kPtrs[s * 4u + 3u] = kH + size_t(k0 + 3u) * 512ULL;
                                    vPtrs[s * 4u + 0u] = vH + size_t(k0 + 0u) * 512ULL;
                                    vPtrs[s * 4u + 1u] = vH + size_t(k0 + 1u) * 512ULL;
                                    vPtrs[s * 4u + 2u] = vH + size_t(k0 + 2u) * 512ULL;
                                    vPtrs[s * 4u + 3u] = vH + size_t(k0 + 3u) * 512ULL;
                                }
                                bool ft = detail::qkSoftmaxNTokGqa8<4u>(
                                    qPanel[0][0], kPtrs, nKeys, pPacked, alphaBatch, mPanel[0], lPanel[0]);
                                detail::pv2TokGqa8(pPacked,        vPtrs, nKeys, alphaBatch,      ft, oPanelH[0][0]);
                                detail::pv2TokGqa8(pPacked + 384u, vPtrs, nKeys, alphaBatch + 16, ft, oPanelH[2][0]);
                            }
                            // 2) All 6 2-token pair-shared blocks: 4x6 QK^T + 16x8 PV!
                            static constexpr u32 kPairA[6] = {0, 2, 0, 1, 0, 1};
                            static constexpr u32 kPairB[6] = {1, 3, 2, 3, 3, 2};
                            for (u32 pi = 0; pi < 6u; ++pi) {
                                const u32 nPC = nPairCom[pi];
                                const u32 rA = kPairA[pi], rB = kPairB[pi];
                                for (u32 bi = 0; bi < nPC; bi += 6u) {
                                    const u32 nb = (nPC - bi < 6u) ? (nPC - bi) : 6u;
                                    const u32 nKeys = nb * 4u;
                                    for (u32 s = 0; s < nb; ++s) {
                                        const u32 k0 = u32(pairCom[pi][bi + s]) * 4u;
                                        kPtrs[s * 4u + 0u] = kH + size_t(k0 + 0u) * 512ULL;
                                        kPtrs[s * 4u + 1u] = kH + size_t(k0 + 1u) * 512ULL;
                                        kPtrs[s * 4u + 2u] = kH + size_t(k0 + 2u) * 512ULL;
                                        kPtrs[s * 4u + 3u] = kH + size_t(k0 + 3u) * 512ULL;
                                        vPtrs[s * 4u + 0u] = vH + size_t(k0 + 0u) * 512ULL;
                                        vPtrs[s * 4u + 1u] = vH + size_t(k0 + 1u) * 512ULL;
                                        vPtrs[s * 4u + 2u] = vH + size_t(k0 + 2u) * 512ULL;
                                        vPtrs[s * 4u + 3u] = vH + size_t(k0 + 3u) * 512ULL;
                                    }
                                    bool ftA = false, ftB = false;
                                    detail::qkSoftmax2AnyGqa8(
                                        qPanel[rA][0], qPanel[rB][0], kPtrs, nKeys, pPacked, alphaBatch,
                                        mPanel[rA], mPanel[rB], lPanel[rA], lPanel[rB], ftA, ftB);
                                    detail::pv2AnyGqa8(pPacked, vPtrs, nKeys, alphaBatch, ftA, ftB,
                                                       oPanelH[rA][0], oPanelH[rB][0]);
                                }
                            }
                            // 3) Per-token unique blocks (~15%) + 0..3 residual causal keys + OutGate
                            for (u32 r = 0; r < 4; ++r) {
                                const u32 m = mb + r;
                                const u32 pos = start + m;
                                const u32 nEx = nUniq1[r];
                                u32 bi = 0;
                                for (; bi + 6u <= nEx; bi += 6u) {
                                    for (u32 s = 0; s < 6u; ++s) {
                                        const u32 k0 = u32(uniq1[r][bi + s]) * 4u;
                                        kPtrs[s * 4u + 0u] = kH + size_t(k0 + 0u) * 512ULL;
                                        kPtrs[s * 4u + 1u] = kH + size_t(k0 + 1u) * 512ULL;
                                        kPtrs[s * 4u + 2u] = kH + size_t(k0 + 2u) * 512ULL;
                                        kPtrs[s * 4u + 3u] = kH + size_t(k0 + 3u) * 512ULL;
                                        vPtrs[s * 4u + 0u] = vH + size_t(k0 + 0u) * 512ULL;
                                        vPtrs[s * 4u + 1u] = vH + size_t(k0 + 1u) * 512ULL;
                                        vPtrs[s * 4u + 2u] = vH + size_t(k0 + 2u) * 512ULL;
                                        vPtrs[s * 4u + 3u] = vH + size_t(k0 + 3u) * 512ULL;
                                    }
                                    bool ft = detail::qkSoftmax1TokGqa8(
                                        qPanel[r][0], kPtrs, 24u, pPacked, alphaBatch, mPanel[r], lPanel[r]);
                                    detail::pv1TokGqa8(pPacked, vPtrs, 24u, alphaBatch, ft, oPanelH[r][0]);
                                }
                                u32 nTail = 0u;
                                for (; bi < nEx; ++bi) {
                                    const u32 k0 = u32(uniq1[r][bi]) * 4u;
                                    for (u32 t = 0; t < 4u; ++t) {
                                        kPtrs[nTail] = kH + size_t(k0 + t) * 512ULL;
                                        vPtrs[nTail] = vH + size_t(k0 + t) * 512ULL;
                                        ++nTail;
                                    }
                                }
                                for (u32 kp = 4u * compArr[r]; kp <= pos; ++kp) {
                                    if (nTail == 24u) {
                                        bool ft = detail::qkSoftmax1TokGqa8(
                                            qPanel[r][0], kPtrs, 24u, pPacked, alphaBatch, mPanel[r], lPanel[r]);
                                        detail::pv1TokGqa8(pPacked, vPtrs, 24u, alphaBatch, ft, oPanelH[r][0]);
                                        nTail = 0u;
                                    }
                                    kPtrs[nTail] = kH + size_t(kp) * 512ULL;
                                    vPtrs[nTail] = vH + size_t(kp) * 512ULL;
                                    ++nTail;
                                }
                                if (nTail > 0u) {
                                    bool ft = detail::qkSoftmax1TokGqa8(
                                        qPanel[r][0], kPtrs, nTail, pPacked, alphaBatch, mPanel[r], lPanel[r]);
                                    detail::pv1TokGqa8(pPacked, vPtrs, nTail, alphaBatch, ft, oPanelH[r][0]);
                                }
                                float pk = detail::applyOutGate8(gatedBatch[r][firstHead], oPanelH[r][0],
                                                                 lPanel[r], apBase, firstHead, m);
                                rowPeaks[r] = std::max(rowPeaks[r], pk);
                            }
                        } else {
                            // Mixed dense/sparse boundary (only 1 sub-batch around pos == 2099!)
                            for (u32 r = 0; r < 4; ++r) {
                                const u32 m = mb + r;
                                const u32 pos = start + m;
                                const float *co = cosTab + size_t(pos) * 32ULL;
                                const float *sn = sinTab + size_t(pos) * 32ULL;
                                for (u32 hq = 0; hq < 8; ++hq) {
                                    const Half *qSrc = apBase + (size_t(2u * (firstHead + hq)) * 4096ULL + size_t(m)) * 256ULL;
                                    detail::normRotateScaleQ256(qPanel[0][hq], qSrc, qnorm, qnormH, co, sn);
                                    mPanel[0][hq] = -3.40282346e38f;
                                    lPanel[0][hq] = 0.f;
                                }
                                if (isSp[r]) {
                                    for (u32 bi = 0; bi < 504u; bi += 6u) {
                                        for (u32 s = 0; s < 6u; ++s) {
                                            const u32 k0 = u32(selBlocks[r][bi + s]) * 4u;
                                            kPtrs[s * 4u + 0u] = kH + size_t(k0 + 0u) * 512ULL;
                                            kPtrs[s * 4u + 1u] = kH + size_t(k0 + 1u) * 512ULL;
                                            kPtrs[s * 4u + 2u] = kH + size_t(k0 + 2u) * 512ULL;
                                            kPtrs[s * 4u + 3u] = kH + size_t(k0 + 3u) * 512ULL;
                                            vPtrs[s * 4u + 0u] = vH + size_t(k0 + 0u) * 512ULL;
                                            vPtrs[s * 4u + 1u] = vH + size_t(k0 + 1u) * 512ULL;
                                            vPtrs[s * 4u + 2u] = vH + size_t(k0 + 2u) * 512ULL;
                                            vPtrs[s * 4u + 3u] = vH + size_t(k0 + 3u) * 512ULL;
                                        }
                                        bool ft = detail::qkSoftmax1TokGqa8(
                                            qPanel[0][0], kPtrs, 24u, pPacked, alphaBatch, mPanel[0], lPanel[0]);
                                        detail::pv1TokGqa8(pPacked, vPtrs, 24u, alphaBatch, ft, oPanelH[0][0]);
                                    }
                                    u32 nTail = 0u;
                                    for (u32 bi = 504u; bi < 508u; ++bi) {
                                        const u32 k0 = u32(selBlocks[r][bi]) * 4u;
                                        for (u32 t = 0; t < 4u; ++t) {
                                            kPtrs[nTail] = kH + size_t(k0 + t) * 512ULL;
                                            vPtrs[nTail] = vH + size_t(k0 + t) * 512ULL;
                                            ++nTail;
                                        }
                                    }
                                    for (u32 kp = 4u * compArr[r]; kp <= pos; ++kp) {
                                        kPtrs[nTail] = kH + size_t(kp) * 512ULL;
                                        vPtrs[nTail] = vH + size_t(kp) * 512ULL;
                                        ++nTail;
                                    }
                                    bool ft = detail::qkSoftmax1TokGqa8(
                                        qPanel[0][0], kPtrs, nTail, pPacked, alphaBatch, mPanel[0], lPanel[0]);
                                    detail::pv1TokGqa8(pPacked, vPtrs, nTail, alphaBatch, ft, oPanelH[0][0]);
                                } else {
                                    const u32 nAll = pos + 1u;
                                    for (u32 kb = 0; kb < nAll; kb += 24u) {
                                        const u32 nKeys = (nAll - kb < 24u) ? (nAll - kb) : 24u;
                                        for (u32 j = 0; j < nKeys; ++j) {
                                            kPtrs[j] = kH + size_t(kb + j) * 512ULL;
                                            vPtrs[j] = vH + size_t(kb + j) * 512ULL;
                                        }
                                        bool ft = detail::qkSoftmax1TokGqa8(
                                            qPanel[0][0], kPtrs, nKeys, pPacked, alphaBatch, mPanel[0], lPanel[0]);
                                        detail::pv1TokGqa8(pPacked, vPtrs, nKeys, alphaBatch, ft, oPanelH[0][0]);
                                    }
                                }
                                float pk = detail::applyOutGate8(gatedBatch[r][firstHead], oPanelH[0][0],
                                                                 lPanel[0], apBase, firstHead, m);
                                rowPeaks[r] = std::max(rowPeaks[r], pk);
                            }
                        }
                    }

                    detail::quantize4RowsToActNz(gatedBatch, rowPeaks, mb, actDst, sc4Dst);
                }
            }
        }
    });

    // Handle trailing 1..7 non-8-aligned rows (when suffix scheduling covers [mLo, totalValid))
    if (full8Hi < mHi) {
        alignas(64) Half  qPanel[8][256];
        alignas(64) Half  oPanelH[8][256];
        alignas(64) float mPanel[8];
        alignas(64) float lPanel[8];
        alignas(64) Half  pPacked[384];
        alignas(64) float alphaBatch[8];
        alignas(64) float gatedRow[16][256];
        alignas(64) uint16_t selBlk[508];
        const Half *kPtrs[24];
        const Half *vPtrs[24];
        for (u32 m = full8Hi; m < mHi; ++m) {
            const u32 pos = start + m;
            const u32 comp = (pos + 1u) / 4u;
            const bool isSp = sparse && (comp > 524u);
            if (isSp) {
                detail::selectSparseBlocks508(
                    selBlk,
                    qidxH + (0ULL * 4096ULL + size_t(m)) * 128ULL,
                    qidxH + (1ULL * 4096ULL + size_t(m)) * 128ULL,
                    qidxH + (2ULL * 4096ULL + size_t(m)) * 128ULL,
                    qidxH + (3ULL * 4096ULL + size_t(m)) * 128ULL,
                    kblk, comp);
            }
            float rowPeak = 1.e-6f;
            const float *co = cosTab + size_t(pos) * 32ULL;
            const float *sn = sinTab + size_t(pos) * 32ULL;
            for (u32 kvHead = 0u; kvHead < 2u; ++kvHead) {
                const u32 firstHead = kvHead * 8u;
                const Half *kH = kBase + size_t(kvHead) * 256ULL;
                const Half *vH = vBase + size_t(kvHead) * 256ULL;
                for (u32 hq = 0u; hq < 8u; ++hq) {
                    const Half *qSrc = apBase + (size_t(2u * (firstHead + hq)) * 4096ULL + size_t(m)) * 256ULL;
                    detail::normRotateScaleQ256(qPanel[hq], qSrc, qnorm, qnormH, co, sn);
                    mPanel[hq] = -3.40282346e38f;
                    lPanel[hq] = 0.f;
                }
                if (isSp) {
                    for (u32 bi = 0u; bi < 504u; bi += 6u) {
                        for (u32 s = 0u; s < 6u; ++s) {
                            const u32 k0 = u32(selBlk[bi + s]) * 4u;
                            for (u32 t = 0u; t < 4u; ++t) {
                                kPtrs[s * 4u + t] = kH + size_t(k0 + t) * 512ULL;
                                vPtrs[s * 4u + t] = vH + size_t(k0 + t) * 512ULL;
                            }
                        }
                        bool ft = detail::qkSoftmax1TokGqa8(qPanel[0], kPtrs, 24u, pPacked, alphaBatch, mPanel, lPanel);
                        detail::pv1TokGqa8(pPacked, vPtrs, 24u, alphaBatch, ft, oPanelH[0]);
                    }
                    u32 nTail = 0u;
                    for (u32 bi = 504u; bi < 508u; ++bi) {
                        const u32 k0 = u32(selBlk[bi]) * 4u;
                        for (u32 t = 0u; t < 4u; ++t) {
                            kPtrs[nTail] = kH + size_t(k0 + t) * 512ULL;
                            vPtrs[nTail] = vH + size_t(k0 + t) * 512ULL;
                            ++nTail;
                        }
                    }
                    for (u32 kp = 4u * comp; kp <= pos; ++kp) {
                        kPtrs[nTail] = kH + size_t(kp) * 512ULL;
                        vPtrs[nTail] = vH + size_t(kp) * 512ULL;
                        ++nTail;
                    }
                    bool ft = detail::qkSoftmax1TokGqa8(qPanel[0], kPtrs, nTail, pPacked, alphaBatch, mPanel, lPanel);
                    detail::pv1TokGqa8(pPacked, vPtrs, nTail, alphaBatch, ft, oPanelH[0]);
                } else {
                    const u32 nAll = pos + 1u;
                    for (u32 kb = 0u; kb < nAll; kb += 24u) {
                        const u32 nKeys = (nAll - kb < 24u) ? (nAll - kb) : 24u;
                        for (u32 j = 0u; j < nKeys; ++j) {
                            kPtrs[j] = kH + size_t(kb + j) * 512ULL;
                            vPtrs[j] = vH + size_t(kb + j) * 512ULL;
                        }
                        bool ft = detail::qkSoftmax1TokGqa8(qPanel[0], kPtrs, nKeys, pPacked, alphaBatch, mPanel, lPanel);
                        detail::pv1TokGqa8(pPacked, vPtrs, nKeys, alphaBatch, ft, oPanelH[0]);
                    }
                }
                float pk = detail::applyOutGate8(gatedRow[firstHead], oPanelH[0], lPanel, apBase, firstHead, m);
                rowPeak = std::max(rowPeak, pk);
            }
            detail::quantizeRowToActNz(gatedRow[0], rowPeak, m, actDst, sc4Dst);
        }
    }
    if (mHi == totalValid) {
        const u32 padded = (totalValid + 127u) & ~127u;
        for (u32 m = totalValid; m < padded; ++m) {
            sc4Dst[m] = 0.f;
            const u32 panel = m >> 7;
            const u32 rowInPanel = m & 127u;
            for (u32 ks = 0u; ks < 8u; ++ks) {
                int8_t *base = actDst + (ks * 32u + panel) * 65536u;
                for (u32 kb = 0u; kb < 16u; ++kb) {
                    std::memset(base + (kb * 128u + rowInPanel) * 32u, 0, 32u);
                }
            }
        }
    }
}

// Standalone convenience wrapper: prepare -> compute -> publish.
inline void runPanelsRangeCpu(csr::Cpu12 &cpu12, u32 layer, u32 start, u32 mLo, u32 mHi, u32 totalValid,
                              bool sparse, u32 capacity, bool w3Trunk,
                              const uint8_t *layerBank, const uint8_t *pdState, uint8_t *workArena,
                              bool aw4Attn = false) {
    if (mLo == mHi) return;
    thread_local HostPanelStaging tlStaging;
    preparePanelsRangeCpu(cpu12, layer, start, mLo, mHi, totalValid, sparse, capacity, w3Trunk,
                          layerBank, pdState, workArena, tlStaging);
    computePanelsRangeCpu(cpu12, layer, start, mLo, mHi, totalValid, sparse, capacity, w3Trunk,
                          layerBank, pdState, workArena, &tlStaging, aw4Attn);
    publishPanelsRangeCpu(cpu12, mLo, mHi, workArena);
}

inline void runPanelsCpu(csr::Cpu12 &cpu12, u32 layer, u32 start, u32 mHi, u32 totalValid,
                         bool sparse, u32 capacity, bool w3Trunk,
                         const uint8_t *layerBank, const uint8_t *pdState, uint8_t *workArena,
                         bool aw4Attn = false) {
    runPanelsRangeCpu(cpu12, layer, start, 0u, mHi, totalValid, sparse, capacity, w3Trunk,
                      layerBank, pdState, workArena, aw4Attn);
}

// ============================================================================
// 256K KV4 Context Store integration (Part 1 <=18K direct NPU + Part 2 >18K gathered NPU)
// ============================================================================
inline void ingestChunkKv4CpuAt(csr::Cpu12 &cpu12, u32 layer, u32 origin, u32 valid, bool sparse,
                                u32 kvOffset, const uint8_t *pdState, v70kv4::Kv4ContextStore256K &kv4Store) {
    require(layer < 40u && (layer % 4u) == 3u && (origin % 64u) == 0u && valid > 0u && valid <= 4096u);
    require((kvOffset % 64u) == 0u && kvOffset <= 18432u - valid && pdState != nullptr);
    const u32 qsaIdx = layer >> 2;
    const uint16_t *kBase = reinterpret_cast<const uint16_t*>(
        pdState + detail::kKvOffBytes + u64(qsaIdx) * 18432ULL * 2048ULL);
    const uint16_t *vBase = kBase + 18432ULL * 512ULL;
    const uint16_t *kStaging = kBase + size_t(kvOffset) * 512ULL;
    const uint16_t *vStaging = vBase + size_t(kvOffset) * 512ULL;
    const uint16_t *blkStaging = sparse
        ? (reinterpret_cast<const uint16_t*>(pdState + detail::kBlkOffBytes + u64(qsaIdx) * 4608ULL * 256ULL)
           + size_t(kvOffset / 4u) * 128ULL)
        : nullptr;

    const u32 nKvChunks = (valid + 255u) / 256u;
    const u32 nBlkChunks = (sparse && valid >= 4u) ? (((valid / 4u) + 255u) / 256u) : 0u;
    detail::dispatchTop8(cpu12, nKvChunks + nBlkChunks, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            if (t < nKvChunks) {
                const u32 p0 = t * 256u;
                const u32 p1 = std::min(valid, p0 + 256u);
                const size_t bytes = size_t(p1 - p0) * 1024ULL;
                detail::civacNoBar(kStaging + size_t(p0) * 512ULL, bytes);
                detail::civacNoBar(vStaging + size_t(p0) * 512ULL, bytes);
            } else if (blkStaging) {
                const u32 b0 = (t - nKvChunks) * 256u;
                const u32 b1 = std::min(valid / 4u, b0 + 256u);
                if (b0 < b1) detail::civacNoBar(blkStaging + size_t(b0) * 128ULL, size_t(b1 - b0) * 256ULL);
            }
        }
        detail::civacBarrier();
    });

    auto pfor = [&](uint32_t count, const std::function<void(uint32_t, uint32_t)> &body) {
        const u32 grain = std::max<u32>(1u, std::min<u32>(32u, count / 8u));
        detail::dispatchTop8(cpu12, count, grain, body);
    };
    kv4Store.ingestChunkFp16(qsaIdx, origin, valid, kStaging, vStaging, blkStaging, sparse, pfor);
}

inline void ingestChunkKv4Cpu(csr::Cpu12 &cpu12, u32 layer, u32 origin, u32 valid, bool sparse,
                              const uint8_t *pdState, v70kv4::Kv4ContextStore256K &kv4Store) {
    ingestChunkKv4CpuAt(cpu12, layer, origin, valid, sparse, 0u, pdState, kv4Store);
}

// Part 1 helper (origin + valid <= 18,424): decode newly ingested [origin..origin+valid-1] KV4 back
// into pd_state[origin..origin+valid-1] (spatial FP16) + flush dc civac so NPU subMode=2 attends over
// exact KV4-quantized K/V matching kv4Store & Decode handoff!
inline void roundTripKv4ToPdStateCpu(csr::Cpu12 &cpu12, u32 layer, u32 origin, u32 valid,
                                     uint8_t *pdState, v70kv4::Kv4ContextStore256K &kv4Store) {
    require(layer < 40u && (layer % 4u) == 3u && (origin % 64u) == 0u && valid > 0u && origin + valid <= 18424u);
    require(pdState != nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    const u32 qsaIdx = layer >> 2;
    uint16_t *kBase = reinterpret_cast<uint16_t*>(
        pdState + detail::kKvOffBytes + u64(qsaIdx) * 18432ULL * 2048ULL);
    uint16_t *vBase = kBase + 18432ULL * 512ULL;
    uint16_t *kDst = kBase + size_t(origin) * 512ULL;
    uint16_t *vDst = vBase + size_t(origin) * 512ULL;

    auto pfor = [&](uint32_t count, const std::function<void(uint32_t, uint32_t)> &body) {
        const u32 grain = std::max<u32>(1u, std::min<u32>(32u, count / 8u));
        detail::dispatchTop8(cpu12, count, grain, body);
    };
    kv4Store.decodeSpatialRangeFp16(qsaIdx, origin, valid, kDst, vDst, pfor);

    const u32 nKvChunks = (valid + 255u) / 256u;
    detail::dispatchTop8(cpu12, nKvChunks, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            const u32 p0 = t * 256u;
            const u32 p1 = std::min(valid, p0 + 256u);
            const size_t bytes = size_t(p1 - p0) * 1024ULL;
            detail::civacNoBar(kDst + size_t(p0) * 512ULL, bytes);
            detail::civacNoBar(vDst + size_t(p0) * 512ULL, bytes);
        }
        detail::civacBarrier();
    });
    kv4Store.recordExternalAttnMs(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

inline void captureL23ScoresKv4Cpu(u32 origin, u32 valid, const uint8_t *workArena,
                                   v70kv4::Kv4ContextStore256K &kv4Store) {
    require(valid > 0u && valid <= 4096u && workArena != nullptr);
    const uint16_t *qidxH = reinterpret_cast<const uint16_t*>(workArena + detail::kQidxHBytes);
    const u32 qWin = std::min<u32>(v70kv4::Kv4ContextStore256K::kL23RecentMax, valid);
    const u32 rowBase = valid - qWin;
    for (u32 h = 0u; h < 4u; ++h) {
        detail::civacNoBar(qidxH + (size_t(h) * 4096ULL + size_t(rowBase)) * 128ULL, size_t(qWin) * 256ULL);
    }
    detail::civacBarrier();
    kv4Store.captureL23ScoresFromQidxH(origin, valid, qidxH);
}

// Part 2 (origin + valid > 18,424, sparse): NPU subMode=6 (mad_s8s8) Top-508 + zero-fallback multi-pass
// panel grouping with (panelMask, subMask) clustering + 2-slot ping-pong NPU subMode=5!
struct Kv4GatheredGroup {
    u32 gLo = 0u;
    u32 gHi = 0u;
    u32 uPastBlks = 0u; // aligned up to multiple of 32 and >= 544
    u32 passCtrl = 0u;  // 0=SINGLE, 1=FIRST, 2=MID, 3=LAST (multi-pass single panel -> 0% CPU fallback!)
    bool cpuFallback = false;
    std::vector<u32> pastBlks; // unique past block IDs (< (origin + gLo)/4) for THIS group/pass

    u32 tokens() const {
        return uPastBlks * 4u + ((passCtrl == 1u || passCtrl == 2u) ? 0u : gHi - gLo);
    }
};

struct Kv4GatheredPlan {
    static constexpr u32 kTopK = v70kv4::Kv4ContextStore256K::kSparseTopBlocks; // 508
    static constexpr u32 kContext = 18432u;
    static constexpr u32 kBatchTokens = 5u * kContext;
    static constexpr u32 kBatchGroups = 16u;
    static constexpr u32 kRecent = v70kv4::Kv4ContextStore256K::kSparseRecentBlocks;
    // Approximate prefill only: retain 96 globally ranked blocks (384 tokens)
    // plus the 16 most recent blocks. Decode handoff uses the full score vectors.
    static constexpr u32 kLongFree = 96u;
    static_assert(kLongFree > 0u && kLongFree + kRecent <= kTopK);
    static constexpr u32 kExtended = 1u << 12u;
    bool packed = false;
    u32 topBlocks = kTopK;
    struct Batch { u32 first, count; };
    std::vector<Batch> batches;

    void configure(u32 nPf, u32 origin) {
        // Keep both the first 32K and every chunk touching the final 8K on
        // the release path. The latter feeds the decode window and often
        // contains the actual question; pruning it can cause repetition.
        packed = nPf > 32768u && origin >= 32768u && origin + 4096u + 8192u <= nPf;
        topBlocks = packed ? kLongFree + kRecent : kTopK;
    }
    void scoreCommand(u32 *args) const {
        args[0] = 6u | (packed ? kExtended : 0u);
        args[1] = s6NBlocks | (packed ? ((topBlocks - kRecent) << 16u) : 0u);
        args[2] = s6MaskStrideWords;
    }
    u32 slot(u32 layer, u32 parity) const {
        return packed ? parity * 5u : ((layer >> 2u) ^ parity);
    }
    void batchCommand(u32 *args, u32 layer, size_t bi) const {
        const u32 parity = bi & 1u;
        args[0] = 5u | (1u << 3u) | (slot(layer, parity) << 4u) | (parity << 8u);
        const auto &b = batches[bi];
        if (packed) {
            args[0] |= kExtended;
            args[1] = b.count;
        } else {
            const auto &g = groups[b.first];
            args[0] |= g.passCtrl << 9u;
            args[1] = g.gLo; args[2] = g.gHi; args[3] = g.uPastBlks;
        }
    }
    std::vector<uint16_t> selBlks;    // [valid * 508] sorted ascending per query
    std::vector<u32>      epoch;      // [65536] O(1) dedup table
    std::vector<u32>      blkFreq;    // [65536] query-hit frequency within current group
    std::vector<uint16_t> blkFirstP;  // [65536] first panel index within current group
    std::vector<uint16_t> blkLastP;   // [65536] last panel index within current group
    std::vector<uint64_t> blkPMask;   // [65536] 64-bit panel usage mask within current group
    std::vector<uint8_t>  blkSubMask; // [65536] 4-bit 16-tok sub-panel mask for single-panel blocks
    std::vector<uint16_t> blkToVirt;  // [65536] past origBlk -> virtual block index
    std::vector<std::array<std::array<int8_t, 128>, 4>> q8Cache; // [valid][4][128] reused by subMode=6 rescore
    std::vector<std::array<float, 4>> qScCache;                  // [valid][4]
    u32                   s6NBlocks = 0u;
    u32                   s6MaskStrideWords = 0u;
    u32                   curEpoch = 0u;
    std::vector<Kv4GatheredGroup> groups;

    void ensureScratch(u32 valid) {
        const size_t needSel = size_t(valid) * kTopK;
        if (selBlks.size() < needSel) selBlks.resize(needSel);
        if (epoch.size() < 65536u) epoch.assign(65536u, 0u);
        if (blkFreq.size() < 65536u) blkFreq.assign(65536u, 0u);
        if (blkFirstP.size() < 65536u) blkFirstP.assign(65536u, 0u);
        if (blkLastP.size() < 65536u) blkLastP.assign(65536u, 0u);
        if (blkPMask.size() < 65536u) blkPMask.assign(65536u, 0ULL);
        if (blkSubMask.size() < 65536u) blkSubMask.assign(65536u, 0u);
        if (blkToVirt.size() < 65536u) blkToVirt.assign(65536u, 0u);
        if (q8Cache.size() < valid) q8Cache.resize(valid);
        if (qScCache.size() < valid) qScCache.resize(valid);
    }
    u32 nextEpoch() {
        if (++curEpoch == 0u) {
            std::fill(epoch.begin(), epoch.end(), 0u);
            curEpoch = 1u;
        }
        return curEpoch;
    }
};

// Precomputed exact lexicographic rank tables matching the (panelMask, subMask) clustering order:
//   - Single-panel subMask (4-bit 0..15): popcount desc, subMask asc -> rank in [0..79]
//   - Two-panel subMask (s0 | s1<<4, 0..255):
//       1) Shared {p0,p1}: (pop(s0)+pop(s1) desc, f15 desc, s0 desc, s1 desc) -> rank in [0..5375]
//       2) p0-private:     (pop(s0) desc, s0 asc)                             -> rank in [6000..6079]
//       3) p1-private:     (pop(s1) desc, s1 asc)                             -> rank in [6200..6279]
inline const uint16_t *kv4PairSubRankTable() noexcept {
    static const auto tbl = []() {
        std::array<uint16_t, 256> t{};
        for (u32 m = 0u; m < 256u; ++m) {
            const u32 s0 = m & 0xFu;
            const u32 s1 = (m >> 4u) & 0xFu;
            if (s0 != 0u && s1 != 0u) {
                const u32 sp = static_cast<u32>(__builtin_popcount(s0) + __builtin_popcount(s1));
                const u32 f15 = (s0 == 15u ? 1u : 0u) + (s1 == 15u ? 1u : 0u);
                t[m] = static_cast<uint16_t>((8u - sp) * 768u + (2u - f15) * 256u +
                                             (15u - s0) * 16u + (15u - s1));
            } else if (s0 != 0u) {
                const u32 sp = static_cast<u32>(__builtin_popcount(s0));
                t[m] = static_cast<uint16_t>(6000u + (4u - sp) * 16u + s0);
            } else {
                const u32 sp = static_cast<u32>(__builtin_popcount(s1));
                t[m] = static_cast<uint16_t>(6200u + (4u - sp) * 16u + s1);
            }
        }
        return t;
    }();
    return tbl.data();
}

// Partition 64-query panels [0..valid) into groups of up to two panels fitting the staging limit,
// splitting oversized panels into exact multi-pass NPU subMode=5 (passCtrl 1=FIRST/2=MID/3=LAST)
// so 0% panels EVER fall back to CPU! Orders pastBlks by exact (panelMask, subMask) clustering in parallel
// across all 8 big cores using packed uint32_t (rank << 16 | blkId) keys (100% bit-identical to serial sort!).
inline void partitionKv4PanelsIntoGroups(u32 origin, u32 valid, Kv4GatheredPlan &plan,
                                         csr::Cpu12 *cpu12 = nullptr) {
    require((origin % 64u) == 0u && valid > 0u && valid <= 4096u);
    plan.ensureScratch(valid);
    plan.groups.clear();
    plan.batches.clear();
    const u32 groupLimit = plan.packed ? 32768u : Kv4GatheredPlan::kContext;
    const u32 nPanels = (valid + 63u) / 64u;
    // Phase 1 (8-core parallel): deduplicate each 64-query panel's past blocks + compute its 4-bit subMask!
    // Cuts the 64 * 64 * 508 = 2.08M inner loop by ~8x AND gives Phase 2 13x fewer items to merge!
    struct PanelPastInfo {
        std::vector<u32> blks;
        std::vector<uint8_t> subMasks;
    };
    std::vector<PanelPastInfo> panelInfo(nPanels);
    auto dedupOnePanel = [&](u32 p) {
        thread_local std::vector<u32> tlEp(65536u, 0u);
        thread_local u32 tlCurEp = 0u;
        thread_local std::vector<uint8_t> tlSm(65536u, 0u);
        if (++tlCurEp == 0u) { std::fill(tlEp.begin(), tlEp.end(), 0u); tlCurEp = 1u; }
        const u32 ep = tlCurEp;
        const u32 pLo = p * 64u;
        const u32 pHi = std::min(valid, pLo + 64u);
        const u32 panelBaseBlk = (origin + pLo) / 4u;
        auto &pi = panelInfo[p];
        pi.blks.reserve(4096u);
        for (u32 m = pLo; m < pHi; ++m) {
            const uint8_t sBit = static_cast<uint8_t>(1u << ((m - pLo) >> 4u));
            const uint16_t *sb = plan.selBlks.data() + size_t(m) * Kv4GatheredPlan::kTopK;
            for (u32 i = 0u; i < plan.topBlocks; ++i) {
                const u32 b = sb[i];
                if (b >= panelBaseBlk) break;
                if (tlEp[b] != ep) {
                    tlEp[b] = ep;
                    tlSm[b] = sBit;
                    pi.blks.push_back(b);
                } else {
                    tlSm[b] |= sBit;
                }
            }
        }
        pi.subMasks.resize(pi.blks.size());
        for (size_t i = 0u; i < pi.blks.size(); ++i) pi.subMasks[i] = tlSm[pi.blks[i]];
    };
    if (cpu12 != nullptr && nPanels >= 2u) {
        detail::dispatchTop8(*cpu12, nPanels, 1u, [&](u32 pLo, u32 pHi) {
            for (u32 p = pLo; p < pHi; ++p) dedupOnePanel(p);
        });
    } else {
        for (u32 p = 0u; p < nPanels; ++p) dedupOnePanel(p);
    }

    std::vector<u32> candNew;
    candNew.reserve(8192u);
    struct RawGroup {
        u32 pStart = 0u;
        u32 pEnd = 0u; // pEnd == pStart -> single-panel multi-pass split!
        u32 gLo = 0u;
        u32 gHi = 0u;
        u32 uPastBlks = 0u;
        std::vector<u32> rawBlks;
        std::vector<Kv4GatheredGroup> outGroups;
    };
    std::vector<RawGroup> rawGroups;
    rawGroups.reserve(nPanels);

    u32 pStart = 0u;
    while (pStart < nPanels) {
        const u32 gLo = pStart * 64u;
        const u32 chunkBaseBlk = (origin + gLo) / 4u;
        const u32 grpEpoch = plan.nextEpoch();
        RawGroup rg{};
        rg.pStart = pStart;
        rg.gLo = gLo;
        rg.gHi = gLo;
        rg.rawBlks.reserve(4608u);

        u32 p = pStart;
        static constexpr u32 kMaxPanelsPerGroup = 2u;
        for (; p < nPanels && (p - pStart) < kMaxPanelsPerGroup; ++p) {
            const u32 pLo = p * 64u;
            const u32 pHi = std::min(valid, pLo + 64u);
            candNew.clear();
            const auto &pBlks = panelInfo[p].blks;
            if (p == pStart) {
                // p == pStart: panelBaseBlk == chunkBaseBlk, panelInfo[p].blks is already exact & deduplicated!
                candNew.assign(pBlks.begin(), pBlks.end());
            } else {
                for (u32 b : pBlks) {
                    if (b < chunkBaseBlk && plan.epoch[b] != grpEpoch) {
                        candNew.push_back(b);
                    }
                }
            }
            const u32 newRaw = u32(rg.rawBlks.size() + candNew.size());
            const u32 newAligned = std::max<u32>(544u, (newRaw + 31u) & ~31u);
            const u32 newGLen = pHi - gLo;
            if (newAligned * 4u + newGLen <= groupLimit) {
                for (u32 b : candNew) {
                    plan.epoch[b] = grpEpoch;
                    rg.rawBlks.push_back(b);
                }
                rg.gHi = pHi;
                rg.uPastBlks = newAligned;
            } else {
                break;
            }
        }
        rg.pEnd = p;
        if (p == pStart) {
            rg.gHi = std::min(valid, gLo + 64u);
            rg.rawBlks.swap(candNew);
            ++pStart;
        } else {
            pStart = p;
        }
        rawGroups.push_back(std::move(rg));
    }

    const uint16_t *pairRank = kv4PairSubRankTable();
    auto finalizeRawGroup = [&](u32 gi) {
        thread_local std::vector<uint8_t> tlSubMask(65536u, 0u);
        thread_local std::vector<u32> tlKeys;
        auto &rg = rawGroups[gi];
        const u32 chunkBaseBlk = (origin + rg.gLo) / 4u;
        const u32 nBlks = u32(rg.rawBlks.size());
        tlKeys.resize(nBlks);

        if (rg.pEnd == rg.pStart) {
            // Single-panel multi-pass (>4,576 unique past blocks): panelInfo[pStart].subMasks is ALREADY computed!
            const auto &smVec = panelInfo[rg.pStart].subMasks;
            for (u32 i = 0u; i < nBlks; ++i) {
                const u32 b = rg.rawBlks[i];
                const u32 sm = smVec[i];
                const u32 rank = (4u - static_cast<u32>(__builtin_popcount(sm))) * 16u + sm;
                tlKeys[i] = (rank << 16u) | b;
            }
            std::sort(tlKeys.begin(), tlKeys.end());
            for (u32 i = 0u; i < nBlks; ++i) rg.rawBlks[i] = tlKeys[i] & 0xFFFFu;

            const u32 maxMid = groupLimit / 4u;
            const u32 maxFin = ((groupLimit - (rg.gHi - rg.gLo)) / 4u) & ~31u;
            u32 offset = 0u;
            u32 passIdx = 0u;
            while (offset < nBlks) {
                const u32 rem = nBlks - offset;
                u32 take = 0u;
                bool isLast = false;
                if (rem <= maxFin) {
                    take = rem;
                    isLast = true;
                } else if (rem <= maxMid || (rem - maxMid) < 544u) {
                    take = (rem / 2u + 31u) & ~31u;
                    if (take > maxMid) take = maxMid;
                } else {
                    take = maxMid;
                }
                Kv4GatheredGroup mp{};
                mp.gLo = rg.gLo;
                mp.gHi = rg.gHi;
                mp.uPastBlks = std::max<u32>(544u, (take + 31u) & ~31u);
                mp.passCtrl = isLast ? 3u : (passIdx == 0u ? 1u : 2u);
                mp.cpuFallback = false;
                mp.pastBlks.assign(rg.rawBlks.begin() + offset, rg.rawBlks.begin() + offset + take);
                rg.outGroups.push_back(std::move(mp));
                offset += take;
                ++passIdx;
            }
        } else {
            for (u32 b : rg.rawBlks) tlSubMask[b] = 0u;
            for (u32 gp = rg.pStart; gp < rg.pEnd; ++gp) {
                const u32 shift = (gp != rg.pStart) ? 4u : 0u;
                const auto &pBlks = panelInfo[gp].blks;
                const auto &pSms  = panelInfo[gp].subMasks;
                for (size_t i = 0u; i < pBlks.size(); ++i) {
                    const u32 b = pBlks[i];
                    if (b < chunkBaseBlk) tlSubMask[b] |= static_cast<uint8_t>(pSms[i] << shift);
                }
            }
            for (u32 i = 0u; i < nBlks; ++i) {
                const u32 b = rg.rawBlks[i];
                const u32 rank = pairRank[tlSubMask[b]];
                tlKeys[i] = (rank << 16u) | b;
            }
            std::sort(tlKeys.begin(), tlKeys.end());
            Kv4GatheredGroup grp{};
            grp.gLo = rg.gLo;
            grp.gHi = rg.gHi;
            grp.uPastBlks = rg.uPastBlks;
            grp.passCtrl = 0u;
            grp.cpuFallback = false;
            grp.pastBlks.resize(nBlks);
            for (u32 i = 0u; i < nBlks; ++i) grp.pastBlks[i] = tlKeys[i] & 0xFFFFu;
            rg.outGroups.push_back(std::move(grp));
        }
    };

    const u32 nRaw = u32(rawGroups.size());
    if (cpu12 != nullptr && nRaw >= 2u) {
        detail::dispatchTop8(*cpu12, nRaw, 1u, [&](u32 gLoIdx, u32 gHiIdx) {
            for (u32 gi = gLoIdx; gi < gHiIdx; ++gi) finalizeRawGroup(gi);
        });
    } else {
        for (u32 gi = 0u; gi < nRaw; ++gi) finalizeRawGroup(gi);
    }

    plan.groups.reserve(nRaw + 8u);
    for (auto &rg : rawGroups) {
        for (auto &g : rg.outGroups) plan.groups.push_back(std::move(g));
    }
    // The KV4 store, not pd_state, owns history here. Split all ten idle KV
    // slots into disjoint producer/consumer halves; pack groups without holes.
    u32 used = 0u;
    for (u32 gi = 0u; gi < plan.groups.size(); ++gi) {
        const u32 tokens = plan.groups[gi].tokens();
        require(tokens <= groupLimit);
        if (!plan.packed || plan.batches.empty() || used + tokens > Kv4GatheredPlan::kBatchTokens ||
            plan.batches.back().count == Kv4GatheredPlan::kBatchGroups) {
            plan.batches.push_back({gi, 0u});
            used = 0u;
        }
        ++plan.batches.back().count;
        used += tokens;
    }
}

// Stage Q8 FRACTAL_NZ + qW FP16 + KBlk FRACTAL_ZN + kSc FP16 into workArena+Gated for NPU subMode=6 (mad_s8s8)!
inline void prepareSubMode6InputsCpu(csr::Cpu12 &cpu12, u32 layer, u32 origin, u32 valid,
                                     uint8_t *workArena, const v70kv4::Kv4ContextStore256K &kv4Store,
                                     Kv4GatheredPlan &plan, u32 nPf = 0u) {
    require(layer < 40u && (layer % 4u) == 3u && (origin % 64u) == 0u && valid > 0u && valid <= 4096u);
    require(origin >= 2099u && workArena != nullptr);
    plan.configure(nPf, origin);
    const u32 qsaIdx = layer >> 2;
    const u32 nBlocksTotal = (origin + valid) / 4u;
    require(nBlocksTotal > 524u && nBlocksTotal <= 65536u);
    const u32 maxFree = nBlocksTotal - v70kv4::Kv4ContextStore256K::kSparseRecentBlocks;
    const u32 maskStrideWords = (maxFree + 31u) / 32u;
    plan.ensureScratch(valid);
    plan.s6NBlocks = nBlocksTotal;
    plan.s6MaskStrideWords = maskStrideWords;

    const uint16_t *qidxH = reinterpret_cast<const uint16_t*>(workArena + detail::kQidxHBytes);
    const size_t qiBytes = size_t(valid) * 256ULL;
    detail::dispatchTop8(cpu12, 4u, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 h = tLo; h < tHi; ++h) {
            detail::civacNoBar(qidxH + size_t(h) * 4096ULL * 128ULL, qiBytes);
        }
        detail::civacBarrier();
    });

    const u32 nPanels = (valid + 63u) / 64u;
    int8_t   *qNzBase = reinterpret_cast<int8_t*>(workArena + detail::kS6QNzOffBytes);
    uint16_t *qScBase = reinterpret_cast<uint16_t*>(workArena + detail::kS6QScOffBytes);
    detail::dispatchTop8(cpu12, nPanels, 1u, [&](u32 pLo, u32 pHi) {
        alignas(64) float qTmp[128];
        for (u32 p = pLo; p < pHi; ++p) {
            const u32 mBase = p * 64u;
            const u32 rows = std::min<u32>(64u, valid - mBase);
            int8_t *pNz = qNzBase + size_t(p) * 32768ULL;
            uint16_t *pSc = qScBase + size_t(p) * 256ULL;
            if (rows < 64u) {
                std::memset(pNz, 0, 32768u);
                std::memset(pSc, 0, 512u);
            }
            for (u32 r = 0u; r < rows; ++r) {
                const u32 m = mBase + r;
                float maxSc = 0.0f;
                for (u32 h = 0u; h < 4u; ++h) {
                    const uint16_t *qh = qidxH + (size_t(h) * 4096ULL + m) * 128ULL;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                    const float16_t *qhp = reinterpret_cast<const float16_t *>(qh);
                    for (u32 d = 0u; d < 128u; d += 8u) {
                        const float16x8_t vh = vld1q_f16(qhp + d);
                        vst1q_f32(qTmp + d + 0u, vcvt_f32_f16(vget_low_f16(vh)));
                        vst1q_f32(qTmp + d + 4u, vcvt_f32_f16(vget_high_f16(vh)));
                    }
#else
                    for (u32 d = 0u; d < 128u; ++d) qTmp[d] = v70kv4::f16ToF32(qh[d]);
#endif
                    v70kv4::quantizeQueryI8(qTmp, plan.q8Cache[m][h].data(), plan.qScCache[m][h]);
                    if (plan.qScCache[m][h] > maxSc) maxSc = plan.qScCache[m][h];
                }
                const float invMax = (maxSc > 0.0f) ? (1.0f / maxSc) : 0.0f;
                const u32 m1 = r >> 4u;
                const u32 m0 = r & 15u;
                for (u32 h = 0u; h < 4u; ++h) {
                    pSc[h * 64u + r] = v70kv4::f32ToF16(plan.qScCache[m][h] * invMax);
                    int8_t *hNz = pNz + size_t(h) * 8192ULL;
                    const int8_t *qSrc = plan.q8Cache[m][h].data();
                    for (u32 k1 = 0u; k1 < 4u; ++k1) {
                        std::memcpy(hNz + (k1 * 4u + m1) * 512u + m0 * 32u, qSrc + k1 * 32u, 32u);
                    }
                }
            }
            detail::civacNoBar(pNz, 32768u);
            detail::civacNoBar(pSc, 512u);
        }
        detail::civacBarrier();
    });

    int8_t   *kZnBase = reinterpret_cast<int8_t*>(workArena + detail::kS6KZnOffBytes);
    uint16_t *kScBase = reinterpret_cast<uint16_t*>(workArena + detail::kS6KScOffBytes);
    auto pfor = [&](uint32_t count, const std::function<void(uint32_t, uint32_t)> &body) {
        const u32 grain = std::max<u32>(1u, std::min<u32>(8u, count / 8u));
        detail::dispatchTop8(cpu12, count, grain, body);
    };
    kv4Store.packKBlkZnForNpu(qsaIdx, nBlocksTotal, kZnBase, kScBase, pfor);
    const u32 nKTiles = (nBlocksTotal + 255u) / 256u;
    detail::dispatchTop8(cpu12, nKTiles, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 bt = tLo; bt < tHi; ++bt) {
            detail::civacNoBar(kZnBase + size_t(bt) * 32768ULL, 32768ULL);
            detail::civacNoBar(kScBase + size_t(bt) * 256ULL, 512ULL);
        }
        detail::civacBarrier();
    });
}

// Read subMode=6 survivors, rescore at the same rank requested of the NPU, then group panels.
inline void finishSubMode6PlanCpu(csr::Cpu12 &cpu12, u32 layer, u32 origin, u32 valid,
                                  const uint8_t *workArena, v70kv4::Kv4ContextStore256K &kv4Store,
                                  Kv4GatheredPlan &plan) {
    require(layer < 40u && (layer % 4u) == 3u && (origin % 64u) == 0u && valid > 0u && valid <= 4096u);
    require(origin >= 2099u && workArena != nullptr && plan.s6MaskStrideWords > 0u);
    const u32 qsaIdx = layer >> 2;
    const u32 nPanels = (valid + 63u) / 64u;
    const u32 *survMaskBase = reinterpret_cast<const u32*>(workArena + detail::kS6SurvMaskOffBytes);
    const size_t panelMaskBytes = size_t(plan.s6MaskStrideWords) * 256ULL;
    detail::dispatchTop8(cpu12, nPanels, 1u, [&](u32 pLo, u32 pHi) {
        for (u32 p = pLo; p < pHi; ++p) {
            detail::civacNoBar(survMaskBase + size_t(p) * plan.s6MaskStrideWords * 64ULL, panelMaskBytes);
        }
        detail::civacBarrier();
    });

    auto pfor = [&](uint32_t count, const std::function<void(uint32_t, uint32_t)> &body) {
        const u32 grain = (count <= 64u) ? 1u : std::max<u32>(1u, std::min<u32>(16u, count / 16u));
        const u32 nTasks = (count + grain - 1u) / grain;
        const int extraMode = detail::gQsaExtraMode.load(std::memory_order_relaxed);
        const u32 littleRes = 24u;
        detail::extraPool().dispatch(cpu12, nTasks, extraMode, littleRes, [&](u32 task) {
            const u32 lo = task * grain;
            const u32 hi = std::min(count, lo + grain);
            if (lo < hi) body(lo, hi);
        });
    };
    const auto *q8Ptr = reinterpret_cast<const int8_t (*)[4][v70kv4::kKBlkDim]>(plan.q8Cache.data());
    const auto *qScPtr = reinterpret_cast<const float (*)[4]>(plan.qScCache.data());
    kv4Store.selectTop508FromSurvMask(
        qsaIdx, origin, valid, q8Ptr, qScPtr,
        survMaskBase, plan.s6MaskStrideWords, plan.selBlks.data(), pfor, plan.topBlocks);
    const auto tp0 = std::chrono::steady_clock::now();
    partitionKv4PanelsIntoGroups(origin, valid, plan, &cpu12);
    kv4Store.recordExternalAttnMs(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count());
}

// Score all [0..valid) queries with fast L2-tiled SDOT + exact Top-508 and partition into NPU panel groups.
inline void buildKv4GatheredPlanCpu(csr::Cpu12 &cpu12, u32 layer, u32 origin, u32 valid,
                                    const uint8_t *workArena, v70kv4::Kv4ContextStore256K &kv4Store,
                                    Kv4GatheredPlan &plan) {
    require(layer < 40u && (layer % 4u) == 3u && (origin % 64u) == 0u && valid > 0u && valid <= 4096u);
    require(origin >= 2099u && workArena != nullptr);
    const u32 qsaIdx = layer >> 2;
    const uint16_t *qidxH = reinterpret_cast<const uint16_t*>(workArena + detail::kQidxHBytes);
    const size_t qiBytes = size_t(valid) * 256ULL;
    detail::dispatchTop8(cpu12, 4u, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 h = tLo; h < tHi; ++h) {
            detail::civacNoBar(qidxH + size_t(h) * 4096ULL * 128ULL, qiBytes);
        }
        detail::civacBarrier();
    });

    plan.ensureScratch(valid);
    auto pfor = [&](uint32_t count, const std::function<void(uint32_t, uint32_t)> &body) {
        const u32 grain = (count <= 64u) ? 1u : std::max<u32>(1u, std::min<u32>(16u, count / 16u));
        const u32 nTasks = (count + grain - 1u) / grain;
        const int extraMode = detail::gQsaExtraMode.load(std::memory_order_relaxed);
        const u32 littleRes = 24u;
        detail::extraPool().dispatch(cpu12, nTasks, extraMode, littleRes, [&](u32 task) {
            const u32 lo = task * grain;
            const u32 hi = std::min(count, lo + grain);
            if (lo < hi) body(lo, hi);
        });
    };
    plan.configure(0u, origin);
    kv4Store.scoreSparseBlocksChunk(qsaIdx, origin, valid, qidxH, plan.selBlks.data(), pfor);
    const auto tp0 = std::chrono::steady_clock::now();
    partitionKv4PanelsIntoGroups(origin, valid, plan, &cpu12);
    kv4Store.recordExternalAttnMs(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count());
}

// Pack 1-bit per-panel masks for group/pass into workArena+HostMask[hostMaskSlot] AND decode gathered KV4 into pdState[kvSlot]!
inline void packKv4GroupMasksHost(csr::Cpu12 &cpu12, u32 origin, const Kv4GatheredGroup &grp,
                                  uint8_t *workArena, Kv4GatheredPlan &plan, u32 hostMaskSlot = 0u,
                                  u32 panelBase = 0u) {
    require(!grp.cpuFallback && grp.gLo < grp.gHi && workArena != nullptr && hostMaskSlot < 2u);
    const bool pastOnly = (grp.passCtrl == 1u || grp.passCtrl == 2u);
    const bool multiPass = (grp.passCtrl != 0u);
    const u32 chunkBaseBlk = (origin + grp.gLo) / 4u;
    const u32 uPastRaw = u32(grp.pastBlks.size());
    const u32 uPastAligned = grp.uPastBlks;
    const u32 maskEpoch = plan.nextEpoch();
    for (u32 u = 0u; u < uPastRaw; ++u) {
        const u32 b = grp.pastBlks[u];
        plan.epoch[b] = maskEpoch;
        plan.blkToVirt[b] = static_cast<uint16_t>(u);
    }
    const u32 nGroupPanels = (grp.gHi - grp.gLo + 63u) / 64u;
    uint8_t *hostMaskBase = workArena + detail::kHostMaskOffBytes + u64(hostMaskSlot) * detail::kHostMaskSlotStride;

    detail::dispatchTop8(cpu12, nGroupPanels, 1u, [&](u32 piLo, u32 piHi) {
        for (u32 pi = piLo; pi < piHi; ++pi) {
            const u32 mBase = grp.gLo + pi * 64u;
            const u32 rows = std::min<u32>(64u, grp.gHi - mBase);
            const u32 vPosBase = uPastAligned * 4u + (pastOnly ? 0u : pi * 64u);
            const u32 vBlocks = pastOnly ? uPastAligned : ((vPosBase + rows) / 4u);
            const u32 pNTiles = (vBlocks + 31u) / 32u;
            const size_t maskBytes = size_t(pNTiles) * 256ULL;
            const size_t index = panelBase + pi;
            const u32 maskStride = plan.packed ? 65536u : detail::kHostMaskPanelStride;
            const u32 actStride = plan.packed ? 4096u : detail::kHostTileActPanelStride;
            require(maskBytes <= maskStride && index < (plan.packed ? 32u : 64u));
            auto *panelMask = reinterpret_cast<u32*>(hostMaskBase + index * maskStride);
            auto *tileAct   = reinterpret_cast<u32*>(hostMaskBase + detail::kHostTileActOffset + index * actStride);
            std::memset(panelMask, 0, maskBytes);
            for (u32 r = 0u; r < rows; ++r) {
                const u32 m = mBase + r;
                const uint16_t *sb = plan.selBlks.data() + size_t(m) * Kv4GatheredPlan::kTopK;
                for (u32 i = 0u; i < plan.topBlocks; ++i) {
                    const u32 origBlk = sb[i];
                    if (origBlk < chunkBaseBlk) {
                        if (multiPass && plan.epoch[origBlk] != maskEpoch) continue;
                        const u32 vBlk = u32(plan.blkToVirt[origBlk]);
                        panelMask[(vBlk >> 5u) * 64u + r] |= (1u << (vBlk & 31u));
                    } else if (!pastOnly) {
                        const u32 vBlk = uPastAligned + (origBlk - chunkBaseBlk);
                        panelMask[(vBlk >> 5u) * 64u + r] |= (1u << (vBlk & 31u));
                    }
                }
            }
            for (u32 t = 0u; t < pNTiles; ++t) {
                const u32 *tm = panelMask + size_t(t) * 64u;
                for (u32 q = 0u; q < 4u; ++q) {
                    u32 acc = 0u;
                    const u32 r0 = q * 16u;
                    for (u32 k = 0u; k < 16u; ++k) acc |= tm[r0 + k];
                    tileAct[t * 4u + q] = (acc != 0u) ? 0x3C003C00u : 0u;
                }
            }
            const size_t actBytes = ((size_t(pNTiles) * 16ULL) + 63ULL) & ~size_t(63);
            detail::civacNoBar(panelMask, maskBytes);
            detail::civacNoBar(tileAct, actBytes);
        }
        detail::civacBarrier();
    });
}

inline void stageKv4GroupToNpuCpu(csr::Cpu12 &cpu12, u32 layer, u32 origin, const Kv4GatheredGroup &grp,
                                  uint8_t *pdState, uint8_t *workArena,
                                  v70kv4::Kv4ContextStore256K &kv4Store, Kv4GatheredPlan &plan,
                                  u32 kvSlot = UINT32_MAX, u32 hostMaskSlot = 0u,
                                  u32 tokenBase = 0u, u32 panelBase = 0u) {
    require(layer < 40u && (layer % 4u) == 3u && !grp.cpuFallback && pdState != nullptr && workArena != nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    const u32 qsaIdx = layer >> 2;
    const u32 effKvSlot = (kvSlot < 10u) ? kvSlot : qsaIdx;
    const bool pastOnly = (grp.passCtrl == 1u || grp.passCtrl == 2u);
    const u32 uPastRaw = u32(grp.pastBlks.size());
    const u32 uPastAligned = grp.uPastBlks;
    const u32 gLen = pastOnly ? 0u : (grp.gHi - grp.gLo);
    const u32 totalVirtToks = uPastAligned * 4u + gLen;
    const u32 planeTokens = plan.packed ? Kv4GatheredPlan::kBatchTokens : Kv4GatheredPlan::kContext;
    require(tokenBase + totalVirtToks <= planeTokens && (!plan.packed || effKvSlot == hostMaskSlot * 5u));

    uint16_t *kBase = reinterpret_cast<uint16_t*>(
        pdState + detail::kKvOffBytes + u64(effKvSlot) * 18432ULL * 2048ULL) + tokenBase * 512ULL;
    uint16_t *vBase = kBase + planeTokens * 512ULL;

    auto pfor = [&](uint32_t count, const std::function<void(uint32_t, uint32_t)> &body) {
        const u32 grain = std::max<u32>(1u, std::min<u32>(32u, count / 8u));
        detail::dispatchTop8(cpu12, count, grain, body);
    };
    if (uPastRaw > 0u) {
        kv4Store.decodeSpatialBlocksFp16(
            qsaIdx, grp.pastBlks.data(), uPastRaw, kBase, vBase, pfor,
            [&](uint32_t bLo, uint32_t bHi) {
                const size_t tokOff = size_t(bLo) * 4ULL;
                const size_t bytes  = size_t(bHi - bLo) * 4ULL * 1024ULL;
                detail::civacNoBar(kBase + tokOff * 512ULL, bytes);
                detail::civacNoBar(vBase + tokOff * 512ULL, bytes);
                detail::civacBarrier();
            });
    }
    if (uPastAligned > uPastRaw) {
        const size_t padOff = size_t(uPastRaw) * 4ULL * 512ULL;
        const size_t padBytes = size_t(uPastAligned - uPastRaw) * 4ULL * 1024ULL;
        std::memset(kBase + padOff, 0, padBytes);
        std::memset(vBase + padOff, 0, padBytes);
        detail::civacNoBar(kBase + padOff, padBytes);
        detail::civacNoBar(vBase + padOff, padBytes);
        detail::civacBarrier();
    }
    if (!pastOnly && gLen > 0u) {
        uint16_t *kSelf = kBase + size_t(uPastAligned) * 4ULL * 512ULL;
        uint16_t *vSelf = vBase + size_t(uPastAligned) * 4ULL * 512ULL;
        kv4Store.decodeSpatialRangeFp16(
            qsaIdx, origin + grp.gLo, gLen, kSelf, vSelf, pfor,
            [&](uint32_t iLo, uint32_t iHi) {
                const size_t bytes = size_t(iHi - iLo) * 1024ULL;
                detail::civacNoBar(kSelf + size_t(iLo) * 512ULL, bytes);
                detail::civacNoBar(vSelf + size_t(iLo) * 512ULL, bytes);
                detail::civacBarrier();
            });
    }

    packKv4GroupMasksHost(cpu12, origin, grp, workArena, plan, hostMaskSlot, panelBase);
    kv4Store.recordExternalAttnMs(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

inline void stageKv4Batch(csr::Cpu12 &cpu12, u32 layer, u32 origin, size_t bi,
                          uint8_t *pdState, uint8_t *workArena, v70kv4::Kv4ContextStore256K &store,
                          Kv4GatheredPlan &plan) {
    const auto &batch = plan.batches[bi];
    const u32 parity = bi & 1u;
    constexpr size_t descBytes = Kv4GatheredPlan::kBatchGroups * 32u;
    constexpr size_t descOff = detail::kHostMaskSlotStride - descBytes;
    static_assert(32u * 65536u <= detail::kHostTileActOffset && detail::kHostTileActOffset + 32u * 4096u <= descOff);
    auto *desc = reinterpret_cast<u32*>(workArena + detail::kHostMaskOffBytes + parity * detail::kHostMaskSlotStride + descOff);
    u32 used = 0u;
    for (u32 i = 0u; i < batch.count; ++i) {
        const auto &g = plan.groups[batch.first + i];
        stageKv4GroupToNpuCpu(cpu12, layer, origin, g, pdState, workArena, store, plan,
                              plan.slot(layer, parity), parity, used, i * 2u);
        if (plan.packed) {
            desc[8u*i] = g.gLo; desc[8u*i + 1u] = g.gHi;
            desc[8u*i + 2u] = g.uPastBlks; desc[8u*i + 3u] = g.passCtrl;
        }
        used += g.tokens();
    }
    if (plan.packed) {
        detail::civacNoBar(desc, descBytes);
        detail::civacBarrier();
    }
}

inline void runPanelsKv4RangeCpu(csr::Cpu12 &cpu12, u32 layer, u32 origin, u32 valid,
                                 u32 mLo, u32 mHi, bool sparse, u32 capacity, bool w3Trunk,
                                 const uint8_t *layerBank, const uint8_t *pdState, uint8_t *workArena,
                                 v70kv4::Kv4ContextStore256K &kv4Store, bool aw4Attn = false) {
    require(layer < 40u && (layer % 4u) == 3u && (origin % 64u) == 0u && valid > 0u && valid <= 4096u);
    require(mLo < mHi && mHi <= valid && (mLo % 64u) == 0u);
    require(pd70::capacityFor(capacity == 256u ? pd70::Board::W32 : pd70::Board::W24, capacity, w3Trunk));
    require(layerBank != nullptr && pdState != nullptr && workArena != nullptr);

    const u32 qsaIdx = layer >> 2;
    const u64 expStride = w3Trunk ? 1277952ULL : 1622016ULL;
    const uint8_t *weights = layerBank + u64(capacity) * expStride;
    const float *qnorm  = reinterpret_cast<const float*>(weights + detail::kQnormOffset + (aw4Attn ? 104ULL * 4096ULL : 0ULL));
    const float *cosTab = reinterpret_cast<const float*>(pdState + detail::kCosOffBytes);
    const float *sinTab = reinterpret_cast<const float*>(pdState + detail::kSinOffBytes);
    const uint16_t *apBase = reinterpret_cast<const uint16_t*>(workArena + detail::kApOffBytes);
    const uint16_t *qidxH  = reinterpret_cast<const uint16_t*>(workArena + detail::kQidxHBytes);
    int8_t *actDst         = reinterpret_cast<int8_t*>(workArena + detail::kActOffBytes);
    float  *sc4Dst         = reinterpret_cast<float*>(workArena + detail::kSc4OffBytes);

    const size_t apBytes = size_t(mHi - mLo) * 512ULL;
    const size_t qiBytes = size_t(mHi - mLo) * 256ULL;
    const u32 totalPrep = 32u + (sparse ? 4u : 0u);
    detail::dispatchTop8(cpu12, totalPrep, 1u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            if (t < 32u) {
                detail::civacNoBar(apBase + (size_t(t) * 4096ULL + size_t(mLo)) * 256ULL, apBytes);
            } else {
                const u32 h = t - 32u;
                detail::civacNoBar(qidxH + (size_t(h) * 4096ULL + size_t(mLo)) * 128ULL, qiBytes);
            }
        }
        detail::civacBarrier();
    });

    auto pfor = [&](uint32_t count, const std::function<void(uint32_t, uint32_t)> &body) {
        const u32 grain = (count <= 64u) ? 1u : std::max<u32>(1u, std::min<u32>(16u, count / 16u));
        const u32 nTasks = (count + grain - 1u) / grain;
        const int extraMode = detail::gQsaExtraMode.load(std::memory_order_relaxed);
        const u32 littleRes = (origin == 0u) ? 16u : 24u;
        detail::extraPool().dispatch(cpu12, nTasks, extraMode, littleRes, [&](u32 task) {
            const u32 lo = task * grain;
            const u32 hi = std::min(count, lo + grain);
            if (lo < hi) body(lo, hi);
        });
    };
    kv4Store.runQsaAttention256K(
        qsaIdx, origin, valid, sparse, apBase, qnorm, cosTab, sinTab,
        sparse ? qidxH : nullptr, nullptr, actDst, sc4Dst, pfor, mLo, mHi);
    const u32 pLo = (mLo & ~127u);
    const u32 pHi = ((mHi + 127u) & ~127u);
    publishPanelsRangeCpu(cpu12, pLo, pHi, workArena);
}

inline void runPanelsKv4Cpu(csr::Cpu12 &cpu12, u32 layer, u32 origin, u32 valid, bool sparse,
                            u32 capacity, bool w3Trunk, const uint8_t *layerBank,
                            const uint8_t *pdState, uint8_t *workArena,
                            v70kv4::Kv4ContextStore256K &kv4Store, bool aw4Attn = false) {
    runPanelsKv4RangeCpu(cpu12, layer, origin, valid, 0u, valid, sparse, capacity, w3Trunk,
                         layerBank, pdState, workArena, kv4Store, aw4Attn);
}
