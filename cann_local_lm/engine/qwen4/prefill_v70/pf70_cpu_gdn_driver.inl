// Private modular unit included by pf70_cpu_gdn.h — do not include directly.

inline void runStrip(csr::Cpu12 &cpu12, u32 layer, u32 globalOrigin, u32 stripStart, u32 stripValid,
                     u32 capacity, const uint8_t *layerBank, uint8_t *pdState, uint8_t *workArena,
                     HostWorkspace *extWs = nullptr, bool w3Trunk = false, bool aw4Attn = false) {
    require(layer < 40 && layer % 4 != 3 && stripValid && stripStart + stripValid <= 4096 &&
            stripStart % 64 == 0 && layerBank && pdState && workArena);

    static HostWorkspace defaultWs;
    HostWorkspace &ws = extWs ? *extWs : defaultWs;

    const u32 gdnIdx = layer - layer / 4;
    uint8_t *history = pdState + size_t(gdnIdx) * 548864ULL * 4ULL;
    float *convRing  = reinterpret_cast<float*>(history);
    Half  *bank0Zn   = reinterpret_cast<Half*>(history + 24576ULL * 4ULL);

    const size_t expertBytes = w3Trunk ? 1277952ULL : 1622016ULL;
    const size_t w4Ch = aw4Attn ? 139264ULL : 135168ULL;
    const uint8_t *ssmPtr = layerBank + size_t(capacity) * expertBytes +
                            128ULL * w4Ch + 92ULL * 132096ULL + 204800ULL;
    const float *ssmA     = reinterpret_cast<const float*>(ssmPtr);
    const float *ssmBias  = ssmA + 32;
    const float *convW    = reinterpret_cast<const float*>(ssmPtr + 256);
    const float *outNormW = reinterpret_cast<const float*>(ssmPtr + 256 + 131072);

    const Half  *apBase   = reinterpret_cast<const Half*>(workArena + 248ULL * MiB);
    const float *baBase   = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 64ULL * KiB);
    int8_t *a8Dst         = reinterpret_cast<int8_t*>(workArena + 232ULL * MiB);
    float  *scDst         = reinterpret_cast<float*>(workArena + 344ULL * MiB + 32ULL * KiB);

    for (u32 subOff = 0; subOff < stripValid; subOff += HostWorkspace::kMaxSubStrip) {
        const u32 curStart = stripStart + subOff;
        const u32 curValid = std::min(HostWorkspace::kMaxSubStrip, stripValid - subOff);
        const bool zeroInit = (globalOrigin + curStart == 0);
        if (zeroInit) std::memset(convRing, 0, 24576ULL * 4ULL);

        ws.ensure(curValid);
#if PF70_HAS_FP16_NEON
        Half *gatedStageH = ws.gatedStageH.data();
#else
        float *gatedStage = ws.gatedStage.data();
#endif
        float *pairPeaks  = ws.pairPeaks.data();

        runPaired16Range(cpu12, 0u, 16u, curStart, curValid, globalOrigin, zeroInit,
                         apBase, baBase, ssmA, ssmBias, convW, outNormW,
                         convRing, bank0Zn,
#if PF70_HAS_FP16_NEON
                         gatedStageH,
#else
                         gatedStage,
#endif
                         pairPeaks);

        // Step 1: Reduce 32 V-head peaks -> SC_4K in < 0.04 ms (zero 64 MiB scan!)
        const u32 curEnd = curStart + curValid;
        const u32 paddedEnd = (curEnd + 127u) & ~127u;
        float invScArr[HostWorkspace::kMaxSubStrip];
        for (u32 r = 0; r < curValid; ++r) {
            float pk = 1.e-6f;
            for (u32 hv = 0; hv < 32u; ++hv) pk = std::max(pk, pairPeaks[size_t(hv) * curValid + r]);
            scDst[curStart + r] = pk / 127.f;
            invScArr[r] = 127.f / pk;
        }
        for (u32 m = curEnd; m < paddedEnd; ++m) scDst[m] = 0.f;

        // Step 2: Panel-tiled NEON FP16 -> INT8 A8_4K packing (8-wide vcvtnq_s16_f16 + vmaxq_s8(-127)!)
        const u32 panelLo = curStart >> 7;
        const u32 nPanels = (paddedEnd >> 7) - panelLo;
        cpu12.parallelForTop(8u * nPanels, 1u, 8u, [&](u32 tLo, u32 tHi) {
#if PF70_HAS_FP16_NEON
            const int8x16_t vMinS8 = vdupq_n_s8(-127);
#endif
            for (u32 tile = tLo; tile < tHi; ++tile) {
                const u32 ks = tile & 7u;
                const u32 panel = panelLo + (tile >> 3);
                const u32 mPanel0 = panel * 128u;
                int8_t *panelBase = a8Dst + (ks * 32u + panel) * 65536u;
                const u32 hvBase = ks * 4u;
                const u32 mLo = (mPanel0 < curStart) ? curStart : mPanel0;
                const u32 mHi = (mPanel0 + 128u < curEnd) ? (mPanel0 + 128u) : curEnd;
                const u32 mPadLo = (mHi > mLo) ? mHi : mLo;
                for (u32 q = 0; q < 4u; ++q) {
                    const u32 hv = hvBase + q;
                    const u32 kbBase = q << 2;
#if PF70_HAS_FP16_NEON
                    const float16_t *hvSrc = reinterpret_cast<const float16_t*>(gatedStageH + size_t(hv) * curValid * 128ULL);
                    for (u32 m = mLo; m < mHi; ++m) {
                        const u32 r = m - curStart;
                        const u32 mr = m - mPanel0;
                        int8_t *rowBase = panelBase + mr * 32u;
                        const float16_t *src128 = hvSrc + size_t(r) * 128ULL;
                        const float32x4_t vInv = vdupq_n_f32(invScArr[r]);
                        for (u32 b = 0; b < 4u; ++b) {
                            const float16_t *s32 = src128 + b * 32u;
                            int8_t *dst32 = rowBase + (kbBase + b) * 4096u;
                            float16x8_t h0 = vld1q_f16(s32 + 0u),  h1 = vld1q_f16(s32 + 8u);
                            float16x8_t h2 = vld1q_f16(s32 + 16u), h3 = vld1q_f16(s32 + 24u);
                            int16x8_t q0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)),  vInv))),
                                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), vInv))));
                            int16x8_t q1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)),  vInv))),
                                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), vInv))));
                            int16x8_t q2 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h2)),  vInv))),
                                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h2)), vInv))));
                            int16x8_t q3 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h3)),  vInv))),
                                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h3)), vInv))));
                            vst1q_s8(dst32 + 0,  vmaxq_s8(vcombine_s8(vqmovn_s16(q0), vqmovn_s16(q1)), vMinS8));
                            vst1q_s8(dst32 + 16, vmaxq_s8(vcombine_s8(vqmovn_s16(q2), vqmovn_s16(q3)), vMinS8));
                        }
                    }
#else
                    const float *hvSrc = gatedStage + size_t(hv) * curValid * 128ULL;
                    for (u32 m = mLo; m < mHi; ++m) {
                        const u32 r = m - curStart;
                        const float *src128 = hvSrc + size_t(r) * 128ULL;
                        const float invSc = invScArr[r];
                        for (u32 c = 0; c < 128u; ++c)
                            a8Dst[nz4k(m, hv * 128u + c)] = int8_t(std::nearbyint(std::clamp(src128[c] * invSc, -127.f, 127.f)));
                    }
#endif
                    if (mPadLo < mPanel0 + 128u) {
                        for (u32 b = 0; b < 4u; ++b)
                            std::memset(panelBase + (kbBase + b) * 4096u + (mPadLo - mPanel0) * 32u, 0, size_t(mPanel0 + 128u - mPadLo) * 32u);
                    }
                }
            }
        });
    }
}

// Strike E2: Parallel 4-Prime-Core DMA-BUF acquire for CPU GDN inputs (AP planes [devG..8) + BA + prior non-NPU state).
// Runs on maxThreads = 4 Prime cores (avoids 8-core DSU snoop contention while running ~4x faster than 1 core, <0.9 ms!).
inline void acquireCpuGdnInputsParallel(csr::Cpu12 &cpu12, uint8_t *workArena, uint8_t *pdState,
                                        u32 layer, u32 origin, u32 valid, u32 devG, u32 kNpuG) {
    require(layer < 40 && layer % 4 != 3 && valid && valid <= 4096 && devG <= 8u && kNpuG <= 8u && workArena && pdState);
    struct Slice { void *base; size_t off; size_t len; };
    Slice tasks[64];
    u32 nTasks = 0;
    for (u32 g = devG; g < 8u; ++g) {
        const u32 pls[6] = {g, 8u + g, 16u + g, 24u + g, 32u + g, 40u + g};
        for (u32 p : pls)
            tasks[nTasks++] = {workArena, 248ULL * MiB + size_t(p) * 4096ULL * 512ULL, size_t(valid) * 512ULL};
    }
    tasks[nTasks++] = {workArena, 344ULL * MiB + 64ULL * KiB, size_t(valid) * 256ULL};
    const u32 gdnIdx = layer - layer / 4u;
    const size_t histOff = size_t(gdnIdx) * 548864ULL * 4ULL;
    const bool needState = (origin > 0u && kNpuG < 8u);
    if (needState) {
        const size_t sBase = histOff + 24576ULL * 4ULL;
        const size_t hostSBytes = size_t(8u - kNpuG) * 65536ULL;
        tasks[nTasks++] = {pdState, sBase + size_t(kNpuG) * 65536ULL, hostSBytes};
        tasks[nTasks++] = {pdState, sBase + 16ULL * 32768ULL + size_t(kNpuG) * 65536ULL, hostSBytes};
    }
    const u32 ringTask = needState ? nTasks++ : 0xffffffffu;
    cpu12.parallelForTop(nTasks, 1u, 4u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            if (t == ringTask) {
                for (u32 slot = 0; slot < 3u; ++slot) {
                    const size_t b = histOff + size_t(slot) * 32768ULL;
                    for (u32 g = kNpuG; g < 8u; ++g) {
                        civacNoBar(pdState, b + size_t(g) * 1024ULL, 1024ULL);
                        civacNoBar(pdState, b + size_t(8u + g) * 1024ULL, 1024ULL);
                        civacNoBar(pdState, b + size_t(16u + g) * 1024ULL, 1024ULL);
                        civacNoBar(pdState, b + size_t(24u + g) * 1024ULL, 1024ULL);
                    }
                }
            } else {
                civacNoBar(tasks[t].base, tasks[t].off, tasks[t].len);
            }
        }
        civacBarrier();
    });
}

// Parallel 4-Prime-Core DMA-BUF publish for updated CPU+GPU GDN state groups [kNpuG..8).
inline void publishHostGdnStateParallel(csr::Cpu12 &cpu12, uint8_t *pdState, u32 layer, u32 kNpuG) {
    require(layer < 40 && layer % 4 != 3 && kNpuG <= 8u && pdState);
    if (kNpuG >= 8u) return;
    const u32 gdnIdx = layer - layer / 4u;
    const size_t histOff = size_t(gdnIdx) * 548864ULL * 4ULL;
    const size_t sBase = histOff + 24576ULL * 4ULL;
    const size_t hostSBytes = size_t(8u - kNpuG) * 65536ULL;
    cpu12.parallelForTop(3u, 1u, 3u, [&](u32 tLo, u32 tHi) {
        for (u32 t = tLo; t < tHi; ++t) {
            if (t == 0u) civacNoBar(pdState, sBase + size_t(kNpuG) * 65536ULL, hostSBytes);
            else if (t == 1u) civacNoBar(pdState, sBase + 16ULL * 32768ULL + size_t(kNpuG) * 65536ULL, hostSBytes);
            else {
                for (u32 slot = 0; slot < 3u; ++slot) {
                    const size_t b = histOff + size_t(slot) * 32768ULL;
                    for (u32 g = kNpuG; g < 8u; ++g) {
                        civacNoBar(pdState, b + size_t(g) * 1024ULL, 1024ULL);
                        civacNoBar(pdState, b + size_t(8u + g) * 1024ULL, 1024ULL);
                        civacNoBar(pdState, b + size_t(16u + g) * 1024ULL, 1024ULL);
                        civacNoBar(pdState, b + size_t(24u + g) * 1024ULL, 1024ULL);
                    }
                }
            }
        }
        civacBarrier();
    });
}

// Tri-IP CPU worker: runs L1D-resident Paired16 + N=256 merged GEMMs on Q/K pairs [hkLo, hkHi)
// (owning 2*(hkHi-hkLo) V-heads: hv = hk and hv = hk + 16), writing head-major FP32 outputs into ws.gatedStage
// and reducing in-register pair peaks -> cpuRowPeak[0..curValid) in < 0.03 ms (ZERO 32 MiB second scan!).
template<u32 CHUNK = 32u>
inline void runSubStripHeadsCpuT(csr::Cpu12 &cpu12, u32 layer, u32 globalOrigin, u32 curStart, u32 curValid,
                                 u32 capacity, const uint8_t *layerBank, uint8_t *pdState, uint8_t *workArena,
                                 HostWorkspace &ws, u32 hkLo, u32 hkHi, float *cpuRowPeak,
                                 bool w3Trunk = false, bool aw4Attn = false) {
    require(layer < 40 && layer % 4 != 3 && curValid && curValid <= HostWorkspace::kMaxSubStrip &&
            curStart + curValid <= 4096 && curStart % 64 == 0 && hkLo <= hkHi && hkHi <= 16 &&
            layerBank && pdState && workArena && cpuRowPeak);
    const u32 nPairs = hkHi - hkLo;
    if (!nPairs) {
        std::fill_n(cpuRowPeak, curValid, 1.e-6f);
        return;
    }
    const bool zeroInit = (globalOrigin + curStart == 0);
    const u32 gdnIdx = layer - layer / 4;
    uint8_t *history = pdState + size_t(gdnIdx) * 548864ULL * 4ULL;
    float *convRing  = reinterpret_cast<float*>(history);
    Half  *bank0Zn   = reinterpret_cast<Half*>(history + 24576ULL * 4ULL);
    if (zeroInit) {
        for (u32 slot = 0; slot < 3u; ++slot) {
            for (u32 hk = hkLo; hk < hkHi; ++hk) {
                std::memset(convRing + slot * 8192u + (hk / 2) * 256u + (hk & 1u) * 128u, 0, 512);
                std::memset(convRing + slot * 8192u + (8 + hk / 2) * 256u + (hk & 1u) * 128u, 0, 512);
                const u32 hv0 = hk, hv1 = hk + 16u;
                std::memset(convRing + slot * 8192u + (16 + hv0 / 2) * 256u + (hv0 & 1u) * 128u, 0, 512);
                std::memset(convRing + slot * 8192u + (16 + hv1 / 2) * 256u + (hv1 & 1u) * 128u, 0, 512);
            }
        }
    }

    const size_t expertBytes = w3Trunk ? 1277952ULL : 1622016ULL;
    const size_t w4Ch = aw4Attn ? 139264ULL : 135168ULL;
    const uint8_t *ssmPtr = layerBank + size_t(capacity) * expertBytes +
                            128ULL * w4Ch + 92ULL * 132096ULL + 204800ULL;
    const float *ssmA     = reinterpret_cast<const float*>(ssmPtr);
    const float *ssmBias  = ssmA + 32;
    const float *convW    = reinterpret_cast<const float*>(ssmPtr + 256);
    const float *outNormW = reinterpret_cast<const float*>(ssmPtr + 256 + 131072);

    const Half  *apBase   = reinterpret_cast<const Half*>(workArena + 248ULL * MiB);
    const float *baBase   = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 64ULL * KiB);
    ws.ensure(curValid);

    runPaired16RangeT<CHUNK>(cpu12, hkLo, hkHi, curStart, curValid, globalOrigin, zeroInit,
                             apBase, baBase, ssmA, ssmBias, convW, outNormW,
                             convRing, bank0Zn,
#if PF70_HAS_FP16_NEON
                             ws.gatedStageH.data(),
#else
                             ws.gatedStage.data(),
#endif
                             ws.pairPeaks.data());

    // Reduce 2*nPairs tiny per-V-head peak vectors indexed directly by hv in {hk, hk+16}!
    const float *pkBase = ws.pairPeaks.data();
    std::memcpy(cpuRowPeak, pkBase + size_t(hkLo) * curValid, size_t(curValid) * 4ULL);
    for (u32 hk = hkLo; hk < hkHi; ++hk) {
        const u32 hvs[2] = {hk, hk + 16u};
        for (u32 hi = 0; hi < 2u; ++hi) {
            if (hk == hkLo && hi == 0u) continue;
            const float *pp = pkBase + size_t(hvs[hi]) * curValid;
            u32 r = 0;
#if PF70_HAS_NEON
            for (; r + 4u <= curValid; r += 4u)
                vst1q_f32(cpuRowPeak + r, vmaxq_f32(vld1q_f32(cpuRowPeak + r), vld1q_f32(pp + r)));
#endif
            for (; r < curValid; ++r) cpuRowPeak[r] = std::max(cpuRowPeak[r], pp[r]);
        }
    }
}

inline void runSubStripHeadsCpu(csr::Cpu12 &cpu12, u32 layer, u32 globalOrigin, u32 curStart, u32 curValid,
                                u32 capacity, const uint8_t *layerBank, uint8_t *pdState, uint8_t *workArena,
                                HostWorkspace &ws, u32 hkLo, u32 hkHi, float *cpuRowPeak,
                                bool w3Trunk = false, bool aw4Attn = false) {
    runSubStripHeadsCpuT<16u>(cpu12, layer, globalOrigin, curStart, curValid, capacity,
                              layerBank, pdState, workArena, ws, hkLo, hkHi, cpuRowPeak, w3Trunk, aw4Attn);
}

// Pack ONLY CPU's 2 MiB K-spans (for hk in [hkLo, hkHi), hkLo/hkHi multiples of 4!) into A8_4K
// using already-merged scDst[curStart..curStart+curValid), with zero overlap against GPU spans!
inline void packA8SpansCpu(csr::Cpu12 &cpu12, u32 curStart, u32 curValid, const HostWorkspace &ws,
                           uint8_t *workArena, u32 hkLo, u32 hkHi) {
    require((hkLo & 3u) == 0u && (hkHi & 3u) == 0u && hkLo <= hkHi && hkHi <= 16u);
    if (hkLo == hkHi) return;
    const u32 paddedCur = (curValid + 127u) & ~127u;
#if PF70_HAS_FP16_NEON
    const Half *gatedStageH = ws.gatedStageH.data();
#else
    const float *gatedStage = ws.gatedStage.data();
#endif
    const u32 stride = ws.stageStride;
    int8_t *a8Dst = reinterpret_cast<int8_t*>(workArena + 232ULL * MiB);
    const float *scDst = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 32ULL * KiB);
    const u32 spLo0 = hkLo / 4u, spHi0 = hkHi / 4u;
    const u32 spLo1 = 4u + spLo0, spHi1 = 4u + spHi0;

    cpu12.parallelForDynamic(paddedCur, paddedCur >= 256 ? 32u : 16u, [&](u32 rLo, u32 rHi) {
        for (u32 r = rLo; r < rHi; ++r) {
            const u32 m = curStart + r;
            const auto doSpan = [&](u32 ks) {
                int8_t *spanBase = a8Dst + (ks * 32u + (m >> 7)) * 65536u + (m & 127u) * 32u;
                if (r >= curValid) {
                    for (u32 kb = 0; kb < 16; ++kb) std::memset(spanBase + kb * 4096u, 0, 32);
                    return;
                }
                const float invSc = 1.f / scDst[m];
                for (u32 q = 0; q < 4u; ++q) {
                    const u32 hv = ks * 4u + q;
#if PF70_HAS_FP16_NEON
                    const Half *src128 = gatedStageH + (size_t(hv) * stride + r) * 128ULL;
                    for (u32 c = 0; c < 128u; ++c)
                        a8Dst[nz4k(m, hv * 128u + c)] = int8_t(std::nearbyint(std::clamp(float(src128[c]) * invSc, -127.f, 127.f)));
#else
                    const float *src128 = gatedStage + (size_t(hv) * stride + r) * 128ULL;
                    for (u32 c = 0; c < 128u; ++c)
                        a8Dst[nz4k(m, hv * 128u + c)] = int8_t(std::nearbyint(std::clamp(src128[c] * invSc, -127.f, 127.f)));
#endif
                }
            };
            for (u32 ks = spLo0; ks < spHi0; ++ks) doSpan(ks);
            for (u32 ks = spLo1; ks < spHi1; ++ks) doSpan(ks);
        }
    });
}

// Tri-IP NPU (groups [0..kNpuG)) || Maleoon GPU (groups [kNpuG..kNpuG+kGpuG)) ||
// 8-Big-Core CPU (groups [kNpuG+kGpuG..8)) merge & NEON A8_4K packer!
// Reads contiguous head-major FP32 ws.gatedStage (zero FP16 roundtrip!) & RawO (NPU+GPU)!
// When doCacheSync == true: fuses per-tile RawO invalidate + 64 KiB A8_4K panel clean+invalidate
// + npuPeak/gpuPeak/scDst sync directly inside the 8-core tile loop (ZERO separate syncWork loops!).
inline void mergeAndPackA8TriIp(csr::Cpu12 &cpu12, u32 kNpuG, u32 kGpuG, u32 curStart, u32 curValid,
                                const HostWorkspace &ws, uint8_t *workArena,
                                const float *cpuRowPeak, bool doCacheSync = false,
                                u32 stageStart = 0u, bool wireHalf = false) {
    require(kNpuG + kGpuG <= 8u && (curStart & 127u) == 0u &&
            curValid > 0u && curValid <= HostWorkspace::kMaxSubStrip &&
            curStart + curValid <= 4096u);
    const u32 paddedCur = (curValid + 127u) & ~127u;
    const u32 devHkHi = (kNpuG + kGpuG) * 2u;
    const bool hasCpu = (kNpuG + kGpuG < 8u);
#if PF70_HAS_FP16_NEON
    const float16_t *gatedCpuH = hasCpu ? reinterpret_cast<const float16_t*>(ws.gatedStageH.data()) : nullptr;
#else
    const float *gatedCpu = hasCpu ? ws.gatedStage.data() : nullptr;
#endif
    const u32 stride      = ws.stageStride;
    const float *rawOF    = reinterpret_cast<const float*>(workArena + 128ULL * MiB);
    const float *npuPeak  = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 6064ULL * KiB) + curStart;
    const float *gpuPeak  = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 6096ULL * KiB) + curStart;
    float *scDst          = reinterpret_cast<float*>(workArena + 344ULL * MiB + 32ULL * KiB);
    int8_t *a8Dst         = reinterpret_cast<int8_t*>(workArena + 232ULL * MiB);

    if (doCacheSync && (kNpuG > 0u || kGpuG > 0u)) {
        if (kNpuG > 0u) civacNoBar(workArena, 344ULL * MiB + 6064ULL * KiB + size_t(curStart) * 4ULL, size_t(curValid) * 4ULL);
        if (kGpuG > 0u) civacNoBar(workArena, 344ULL * MiB + 6096ULL * KiB + size_t(curStart) * 4ULL, size_t(curValid) * 4ULL);
        civacBarrier();
    }

    // Step 1: Publish SC_4K[curStart..curStart+paddedCur) and zero any padding rows (<0.02 ms!)
    float invScArr[HostWorkspace::kMaxSubStrip];
    {
        u32 r = 0;
#if PF70_HAS_NEON
        const float32x4_t vEps = vdupq_n_f32(1.e-6f);
        const float32x4_t vInv127 = vdupq_n_f32(1.f / 127.f);
        const float32x4_t v127 = vdupq_n_f32(127.f);
        for (; r + 4u <= curValid; r += 4u) {
            float32x4_t pk = vEps;
            if (kNpuG > 0u) pk = vmaxq_f32(pk, vld1q_f32(npuPeak + r));
            if (kGpuG > 0u) pk = vmaxq_f32(pk, vld1q_f32(gpuPeak + r));
            if (hasCpu && cpuRowPeak) pk = vmaxq_f32(pk, vld1q_f32(cpuRowPeak + r));
            vst1q_f32(scDst + curStart + r, vmulq_f32(pk, vInv127));
            vst1q_f32(invScArr + r, vdivq_f32(v127, pk));
        }
#endif
        for (; r < curValid; ++r) {
            float pk = 1.e-6f;
            if (kNpuG > 0u) pk = std::max(pk, npuPeak[r]);
            if (kGpuG > 0u) pk = std::max(pk, gpuPeak[r]);
            if (hasCpu && cpuRowPeak) pk = std::max(pk, cpuRowPeak[r]);
            scDst[curStart + r] = pk / 127.f;
            invScArr[r] = 127.f / pk;
        }
        if (curValid < paddedCur) std::memset(scDst + curStart + curValid, 0, size_t(paddedCur - curValid) * 4u);
    }
    if (doCacheSync) {
        cvacNoBar(workArena, 344ULL * MiB + 32ULL * KiB + size_t(curStart) * 4ULL, size_t(paddedCur) * 4ULL);
        civacBarrier();
    }

    // Step 2: Dynamic panel-tiled packing across 8 disjoint 2 MiB K-spans; schedule heavy isDev tiles FIRST!
    const u32 nPanels = paddedCur / 128u;
    u32 ksOrder[8];
    u32 nKsOrd = 0;
    for (u32 ks = 0; ks < 8u; ++ks) if (((ks * 4u) & 15u) < devHkHi) ksOrder[nKsOrd++] = ks;
    for (u32 ks = 0; ks < 8u; ++ks) if (((ks * 4u) & 15u) >= devHkHi) ksOrder[nKsOrd++] = ks;
    cpu12.parallelForTop(8u * nPanels, 1u, 8u, [&](u32 tLo, u32 tHi) {
#if PF70_HAS_NEON
        const int8x16_t vMinS8 = vdupq_n_s8(-127);
#endif
        for (u32 tile = tLo; tile < tHi; ++tile) {
            const u32 ks = ksOrder[tile / nPanels];
            const u32 panel = tile % nPanels;
            const u32 r0 = panel * 128u;
            const u32 m0 = curStart + r0;
            const size_t panelOff = (size_t(ks) * 32ULL + (m0 >> 7)) * 65536ULL;
            int8_t *panelBase = a8Dst + panelOff;
            const u32 hvBase = ks * 4u;
            const u32 rLive = (r0 < curValid) ? std::min(128u, curValid - r0) : 0u;

            if (doCacheSync && rLive > 0u) {
                const size_t rowBytes = wireHalf ? 512ULL : 1024ULL;
                bool invAny = false;
                if ((hvBase & 15u) < devHkHi) {
                    civacNoBar(workArena, 128ULL * MiB + (size_t(hvBase >> 1) * 4096ULL + m0) * rowBytes, size_t(rLive) * rowBytes);
                    invAny = true;
                }
                if (((hvBase + 2u) & 15u) < devHkHi) {
                    civacNoBar(workArena, 128ULL * MiB + (size_t((hvBase >> 1) + 1u) * 4096ULL + m0) * rowBytes, size_t(rLive) * rowBytes);
                    invAny = true;
                }
                if (invAny) civacBarrier();
            }

            // 2-row-paired full-cache-line (64B) stores + single sequential source read + 8-wide FP16 CPU quant!
            for (u32 q = 0; q < 4u; ++q) {
                const u32 hv = hvBase + q;
                const bool isDev = ((hv & 15u) < devHkHi);
                const u32 kbBase = q << 2;
                const float *invP = invScArr + r0;
                if (isDev) {
#if PF70_HAS_FP16_NEON
                    if (wireHalf) {
                        const float16_t *devBase = reinterpret_cast<const float16_t*>(rawOF) +
                            (size_t(hv / 2) * 4096ULL + m0) * 256ULL + (hv & 1u) * 128u;
                        u32 ri = 0;
#if PF70_HAS_NEON
                        for (; ri + 2u <= rLive; ri += 2u) {
                            const float16_t *sa = devBase + size_t(ri + 0u) * 256ULL;
                            const float16_t *sb = devBase + size_t(ri + 1u) * 256ULL;
                            if (ri + 4u < rLive) {
                                const float16_t *pf = devBase + size_t(ri + 4u) * 256ULL;
                                __builtin_prefetch(pf + 0u, 0, 0);
                                __builtin_prefetch(pf + 32u, 0, 0);
                                __builtin_prefetch(pf + 64u, 0, 0);
                                __builtin_prefetch(pf + 96u, 0, 0);
                            }
                            const float32x4_t vIa = vdupq_n_f32(invP[ri + 0u]);
                            const float32x4_t vIb = vdupq_n_f32(invP[ri + 1u]);
                            int8_t *rowA = panelBase + ri * 32u;
                            for (u32 b = 0; b < 4u; ++b) {
                                const float16_t *a32 = sa + b * 32u, *b32 = sb + b * 32u;
                                int8_t *dst64 = rowA + (kbBase + b) * 4096u;
                                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(a32 + 0u)),  vIa));
                                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(a32 + 4u)),  vIa));
                                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(a32 + 8u)),  vIa));
                                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(a32 + 12u)), vIa));
                                int32x4_t q4 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(a32 + 16u)), vIa));
                                int32x4_t q5 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(a32 + 20u)), vIa));
                                int32x4_t q6 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(a32 + 24u)), vIa));
                                int32x4_t q7 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(a32 + 28u)), vIa));
                                int8x16_t aLo = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                                                                     vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))), vMinS8);
                                int8x16_t aHi = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                                                                     vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))), vMinS8);
                                int32x4_t p0 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(b32 + 0u)),  vIb));
                                int32x4_t p1 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(b32 + 4u)),  vIb));
                                int32x4_t p2 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(b32 + 8u)),  vIb));
                                int32x4_t p3 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(b32 + 12u)), vIb));
                                int32x4_t p4 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(b32 + 16u)), vIb));
                                int32x4_t p5 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(b32 + 20u)), vIb));
                                int32x4_t p6 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(b32 + 24u)), vIb));
                                int32x4_t p7 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vld1_f16(b32 + 28u)), vIb));
                                int8x16_t bLo = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(p0), vqmovn_s32(p1))),
                                                                     vqmovn_s16(vcombine_s16(vqmovn_s32(p2), vqmovn_s32(p3)))), vMinS8);
                                int8x16_t bHi = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(p4), vqmovn_s32(p5))),
                                                                     vqmovn_s16(vcombine_s16(vqmovn_s32(p6), vqmovn_s32(p7)))), vMinS8);
#if defined(__aarch64__)
                                csr::stnp32S8(dst64 + 0,  aLo, aHi);
                                csr::stnp32S8(dst64 + 32, bLo, bHi);
#else
                                vst1q_s8(dst64 + 0,  aLo); vst1q_s8(dst64 + 16, aHi);
                                vst1q_s8(dst64 + 32, bLo); vst1q_s8(dst64 + 48, bHi);
#endif
                            }
                        }
#endif
                        for (; ri < rLive; ++ri) {
                            const float16_t *src128 = devBase + size_t(ri) * 256ULL;
                            int8_t *rowBase = panelBase + ri * 32u;
                            const float invSc = invP[ri];
                            for (u32 b = 0; b < 4u; ++b) {
                                const float16_t *s32 = src128 + b * 32u;
                                int8_t *dst32 = rowBase + (kbBase + b) * 4096u;
                                for (u32 c = 0; c < 32u; ++c)
                                    dst32[c] = int8_t(std::nearbyint(std::clamp(float(s32[c]) * invSc, -127.f, 127.f)));
                            }
                        }
                    } else
#endif
                    {
                    const float *devBase = rawOF + (size_t(hv / 2) * 4096ULL + m0) * 256ULL + (hv & 1u) * 128u;
                    u32 ri = 0;
#if PF70_HAS_NEON
                    for (; ri + 2u <= rLive; ri += 2u) {
                        const float *sa = devBase + size_t(ri + 0u) * 256ULL;
                        const float *sb = devBase + size_t(ri + 1u) * 256ULL;
                        if (ri + 4u < rLive) {
                            const float *pf = devBase + size_t(ri + 4u) * 256ULL;
                            __builtin_prefetch(pf + 0u, 0, 0);
                            __builtin_prefetch(pf + 32u, 0, 0);
                            __builtin_prefetch(pf + 64u, 0, 0);
                            __builtin_prefetch(pf + 96u, 0, 0);
                        }
                        const float32x4_t vIa = vdupq_n_f32(invP[ri + 0u]);
                        const float32x4_t vIb = vdupq_n_f32(invP[ri + 1u]);
                        int8_t *rowA = panelBase + ri * 32u;
                        for (u32 b = 0; b < 4u; ++b) {
                            const float *a32 = sa + b * 32u, *b32 = sb + b * 32u;
                            int8_t *dst64 = rowA + (kbBase + b) * 4096u;
                            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a32 + 0u),  vIa));
                            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a32 + 4u),  vIa));
                            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a32 + 8u),  vIa));
                            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a32 + 12u), vIa));
                            int32x4_t q4 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a32 + 16u), vIa));
                            int32x4_t q5 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a32 + 20u), vIa));
                            int32x4_t q6 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a32 + 24u), vIa));
                            int32x4_t q7 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a32 + 28u), vIa));
                            int8x16_t aLo = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                                                                 vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))), vMinS8);
                            int8x16_t aHi = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                                                                 vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))), vMinS8);
                            int32x4_t p0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(b32 + 0u),  vIb));
                            int32x4_t p1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(b32 + 4u),  vIb));
                            int32x4_t p2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(b32 + 8u),  vIb));
                            int32x4_t p3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(b32 + 12u), vIb));
                            int32x4_t p4 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(b32 + 16u), vIb));
                            int32x4_t p5 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(b32 + 20u), vIb));
                            int32x4_t p6 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(b32 + 24u), vIb));
                            int32x4_t p7 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(b32 + 28u), vIb));
                            int8x16_t bLo = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(p0), vqmovn_s32(p1))),
                                                                 vqmovn_s16(vcombine_s16(vqmovn_s32(p2), vqmovn_s32(p3)))), vMinS8);
                            int8x16_t bHi = vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(p4), vqmovn_s32(p5))),
                                                                 vqmovn_s16(vcombine_s16(vqmovn_s32(p6), vqmovn_s32(p7)))), vMinS8);
#if defined(__aarch64__)
                            csr::stnp32S8(dst64 + 0,  aLo, aHi);
                            csr::stnp32S8(dst64 + 32, bLo, bHi);
#else
                            vst1q_s8(dst64 + 0,  aLo); vst1q_s8(dst64 + 16, aHi);
                            vst1q_s8(dst64 + 32, bLo); vst1q_s8(dst64 + 48, bHi);
#endif
                        }
                    }
#endif
                    for (; ri < rLive; ++ri) {
                        const float *src128 = devBase + size_t(ri) * 256ULL;
                        int8_t *rowBase = panelBase + ri * 32u;
                        const float invSc = invP[ri];
                        for (u32 b = 0; b < 4u; ++b) {
                            const float *s32 = src128 + b * 32u;
                            int8_t *dst32 = rowBase + (kbBase + b) * 4096u;
                            for (u32 c = 0; c < 32u; ++c)
                                dst32[c] = int8_t(std::nearbyint(std::clamp(s32[c] * invSc, -127.f, 127.f)));
                        }
                    }
                    }
                } else {
#if PF70_HAS_FP16_NEON
                    const float16_t *cpuBase = gatedCpuH + (size_t(hv) * stride + r0 + stageStart) * 128ULL;
                    u32 ri = 0;
                    for (; ri + 2u <= rLive; ri += 2u) {
                        const float invA = invP[ri + 0u], invB = invP[ri + 1u];
                        const float16_t *sa = cpuBase + size_t(ri + 0u) * 128ULL;
                        const float16_t *sb = cpuBase + size_t(ri + 1u) * 128ULL;
                        if (ri + 4u < rLive) {
                            const float16_t *pf = cpuBase + size_t(ri + 4u) * 128ULL;
                            __builtin_prefetch(pf + 0u, 0, 0);
                            __builtin_prefetch(pf + 64u, 0, 0);
                        }
                        int8_t *rowA = panelBase + ri * 32u;
                        if (invA <= 32768.f && invB <= 32768.f) {
                            const float16x8_t vIaH = vdupq_n_f16(float16_t(invA));
                            const float16x8_t vIbH = vdupq_n_f16(float16_t(invB));
                            for (u32 b = 0; b < 4u; ++b) {
                                const float16_t *a32 = sa + b * 32u, *b32 = sb + b * 32u;
                                int8_t *dst64 = rowA + (kbBase + b) * 4096u;
                                int16x8_t q0 = vcvtnq_s16_f16(vmulq_f16(vld1q_f16(a32 + 0u),  vIaH));
                                int16x8_t q1 = vcvtnq_s16_f16(vmulq_f16(vld1q_f16(a32 + 8u),  vIaH));
                                int16x8_t q2 = vcvtnq_s16_f16(vmulq_f16(vld1q_f16(a32 + 16u), vIaH));
                                int16x8_t q3 = vcvtnq_s16_f16(vmulq_f16(vld1q_f16(a32 + 24u), vIaH));
                                int8x16_t aLo = vmaxq_s8(vcombine_s8(vqmovn_s16(q0), vqmovn_s16(q1)), vMinS8);
                                int8x16_t aHi = vmaxq_s8(vcombine_s8(vqmovn_s16(q2), vqmovn_s16(q3)), vMinS8);
                                int16x8_t p0 = vcvtnq_s16_f16(vmulq_f16(vld1q_f16(b32 + 0u),  vIbH));
                                int16x8_t p1 = vcvtnq_s16_f16(vmulq_f16(vld1q_f16(b32 + 8u),  vIbH));
                                int16x8_t p2 = vcvtnq_s16_f16(vmulq_f16(vld1q_f16(b32 + 16u), vIbH));
                                int16x8_t p3 = vcvtnq_s16_f16(vmulq_f16(vld1q_f16(b32 + 24u), vIbH));
                                int8x16_t bLo = vmaxq_s8(vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)), vMinS8);
                                int8x16_t bHi = vmaxq_s8(vcombine_s8(vqmovn_s16(p2), vqmovn_s16(p3)), vMinS8);
#if defined(__aarch64__)
                                csr::stnp32S8(dst64 + 0,  aLo, aHi);
                                csr::stnp32S8(dst64 + 32, bLo, bHi);
#else
                                vst1q_s8(dst64 + 0,  aLo); vst1q_s8(dst64 + 16, aHi);
                                vst1q_s8(dst64 + 32, bLo); vst1q_s8(dst64 + 48, bHi);
#endif
                            }
                        } else {
                            for (u32 b = 0; b < 4u; ++b) {
                                const float16_t *a32 = sa + b * 32u, *b32 = sb + b * 32u;
                                int8_t *dst64 = rowA + (kbBase + b) * 4096u;
                                for (u32 c = 0; c < 32u; ++c) {
                                    dst64[c]      = int8_t(std::nearbyint(std::clamp(float(a32[c]) * invA, -127.f, 127.f)));
                                    dst64[32 + c] = int8_t(std::nearbyint(std::clamp(float(b32[c]) * invB, -127.f, 127.f)));
                                }
                            }
                        }
                    }
                    for (; ri < rLive; ++ri) {
                        const float invA = invP[ri];
                        const float16_t *src128 = cpuBase + size_t(ri) * 128ULL;
                        int8_t *rowBase = panelBase + ri * 32u;
                        for (u32 b = 0; b < 4u; ++b) {
                            const float16_t *a32 = src128 + b * 32u;
                            int8_t *dst32 = rowBase + (kbBase + b) * 4096u;
                            for (u32 c = 0; c < 32u; ++c)
                                dst32[c] = int8_t(std::nearbyint(std::clamp(float(a32[c]) * invA, -127.f, 127.f)));
                        }
                    }
#else
                    const float *cpuBase = gatedCpu + (size_t(hv) * stride + r0 + stageStart) * 128ULL;
                    for (u32 ri = 0; ri < rLive; ++ri) {
                        const float *src128 = cpuBase + size_t(ri) * 128ULL;
                        int8_t *rowBase = panelBase + ri * 32u;
                        const float invSc = invP[ri];
                        for (u32 b = 0; b < 4u; ++b) {
                            const float *s32 = src128 + b * 32u;
                            int8_t *dst32 = rowBase + (kbBase + b) * 4096u;
                            for (u32 c = 0; c < 32u; ++c)
                                dst32[c] = int8_t(std::nearbyint(std::clamp(s32[c] * invSc, -127.f, 127.f)));
                        }
                    }
#endif
                }
                if (rLive < 128u) {
                    for (u32 b = 0; b < 4u; ++b)
                        std::memset(panelBase + (kbBase + b) * 4096u + rLive * 32u, 0, size_t(128u - rLive) * 32u);
                }
            }
            if (doCacheSync) cvacNoBar(workArena, 232ULL * MiB + panelOff, 65536ULL);
        }
        if (doCacheSync) civacBarrier();
    });
}

// Backward-compatible 2-IP (NPU + CPU, kGpuG=0) overload
inline void mergeAndPackA8TriIp(csr::Cpu12 &cpu12, u32 kNpuG, u32 curStart, u32 curValid,
                                const HostWorkspace &ws, uint8_t *workArena,
                                const float *cpuRowPeak, bool doCacheSync = false) {
    mergeAndPackA8TriIp(cpu12, kNpuG, 0u, curStart, curValid, ws, workArena, cpuRowPeak, doCacheSync);
}
