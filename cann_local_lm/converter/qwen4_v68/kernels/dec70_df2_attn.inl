    __aicore__ __attribute__((noinline)) void VecRmsNorm2048(
            uint32_t srcOff, uint32_t dstOff, uint32_t auxWOff, uint32_t rows) {
        int64_t tv0 = GetSystemCycle();
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        DataCopy(metaF[0], gAux[auxWOff], 2048u);
        for (uint32_t r0 = 0u; r0 < rows; r0 += 4u) {
            uint32_t nr = (rows - r0 < 4u) ? (rows - r0) : 4u;
            DataCopy(workF[0], gSt[srcOff + r0 * 2048u], nr * 2048u);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            // Preserve the 64-then-32 reduction tree before scaling all rows.
            LocalTensor<float> sq = smUb.Get<float>();
            Mul(sq, workF, workF, static_cast<int32_t>(nr * 2048u));
            PipeBarrier<PIPE_V>();
            WholeReduceSum(metaF[2048], sq, 64, nr * 32u, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(metaF[2176], metaF[2048], 32, nr, 1, 1, 4);
            PipeBarrier<PIPE_V>();
            VfRmsNorm2048_F32(
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(metaF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(metaF[2176].GetPhyAddr()), nr);
#endif
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(gSt[dstOff + r0 * 2048u], workF[0], nr * 2048u);
            if (r0 + nr < rows) {
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_MTE2>(0);
                WaitFlag<HardEvent::MTE3_MTE2>(0);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        pmu[3] += GetSystemCycle() - tv0;
    }

    __aicore__ __attribute__((noinline)) void PrecomputeRopeTable(uint32_t rows, uint32_t posStart) {
        int64_t tv0 = GetSystemCycle();
        // UpdateCtx can still be streaming ctx_h from workF. MTE3_MTE2
        // alone does not order the VF that reuses that UB range.
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        // Scalar MADD and VMULA round differently in the range reduction.
        // Generate the small shared table once; the per-head work stays VF.
        PipeBarrier<PIPE_ALL>();
        for (uint32_t d = 0u; d < 64u; ++d) {
            workF.SetValue(1024u + d, -0.25184524454622375f * static_cast<float>(d));
        }
        PipeBarrier<PIPE_ALL>();
        Exp(workF[1088], workF[1024], 64);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t d = 0u; d < 64u; ++d) {
                float s, c;
                FastSinCos(static_cast<float>(posStart + r) * workF.GetValue(1088u + d), s, c);
                workF.SetValue(r * 128u + d, c);
                workF.SetValue(r * 128u + 64u + d, s);
            }
        }
        PipeBarrier<PIPE_ALL>();
#endif
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(gSt[DF2_SCR_ROPE], workF[0], rows * 128u);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        pmu[3] += GetSystemCycle() - tv0;
    }

    // Fused Single-Pass Head-128 RMSNorm + NeoX RoPE (0 V_S barriers, -50% Q/K GM traffic!)
    __aicore__ __attribute__((noinline)) void VecNormRope128InPlace(
            uint32_t bufOff, uint32_t auxWOff, uint32_t rows, uint32_t nHeads, bool writeBack = true) {
        int64_t tv0 = GetSystemCycle();
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        DataCopy(metaF[0],   gAux[auxWOff],     128u);
        DataCopy(metaF[128], gSt[DF2_SCR_ROPE], rows * 128u);
        uint32_t rowElems = nHeads * 128u;
        uint32_t maxBatch = (nHeads <= 2u) ? 8u : 4u;
        for (uint32_t r0 = 0u; r0 < rows; r0 += maxBatch) {
            uint32_t nr = (rows - r0 < maxBatch) ? (rows - r0) : maxBatch;
            DataCopy(workF[0], gSt[bufOff + r0 * rowElems], nr * rowElems);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfNormRope128_F32(
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(metaF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(metaF.GetPhyAddr()) + 128u + r0 * 128u,
                nr, nHeads);
#endif
            if (writeBack) {
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gSt[bufOff + r0 * rowElems], workF[0], nr * rowElems);
                if (r0 + nr < rows) {
                    SetFlag<HardEvent::MTE3_V>(0);
                    WaitFlag<HardEvent::MTE3_V>(0);
                    SetFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                }
            }
        }
        if (writeBack) {
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            PipeBarrier<PIPE_V>();
        }
        pmu[3] += GetSystemCycle() - tv0;
    }

    __aicore__ __attribute__((noinline)) void VecGroupedConv(
            uint32_t xOff, uint32_t coefOff, uint32_t auxBaseOff, uint32_t outOff,
            uint32_t B, uint32_t phase, bool addToOut) {
        if (!inUpdateCtx) XraySwitch(XRAY_GROUPED_CONV);
        int64_t tv0 = GetSystemCycle();
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        LocalTensor<float> smF   = smUb.Get<float>();
        LocalTensor<float> coefF = partialUb.Get<float>();
        // Load b0[2048] + b1[2048] into metaF[0..4095], coef[B*512] into partialUb, and first 3..4 rows of x!
        DataCopy(metaF[0], gAux[auxBaseOff + phase * 4096u], 4096u);
        DataCopy(coefF[0], gSt[coefOff], B * 512u);

        BrcbRepeatParams brcb2{2, 16};
        // Process in 3-row batches (3 * 2048 = 6144 floats <= 6912 safe prefix of smF; workF[6144..8191] holds carry prevRow!)
        for (uint32_t r0 = 0u; r0 < B; r0 += 3u) {
            uint32_t nr = (B - r0 < 3u) ? (B - r0) : 3u;
            DataCopy(workF[0], gSt[xOff + r0 * 2048u], nr * 2048u);
            if (addToOut) {
                DataCopy(smF[0], gSt[outOff + r0 * 2048u], nr * 2048u);
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            for (uint32_t lr = 0u; lr < nr; ++lr) {
                uint32_t r = r0 + lr;
                uint32_t curOff  = lr * 2048u;
                uint32_t prevOff = (lr > 0u) ? ((lr - 1u) * 2048u) : 6144u;
                uint32_t dpOff   = r * 512u + phase * 256u;

                Brcb(accF[0], coefF[dpOff], 16u, brcb2);
                Brcb(accF[8], coefF[dpOff], 16u, brcb2);
                if (r >= 1u) {
                    Brcb(accF[2048], coefF[dpOff + 128u], 16u, brcb2);
                    Brcb(accF[2056], coefF[dpOff + 128u], 16u, brcb2);
                }
                PipeBarrier<PIPE_V>();
                Add(accF[0], accF[0], metaF[0], 2048);
                if (r >= 1u) {
                    Add(accF[2048], accF[2048], metaF[2048], 2048);
                }
                PipeBarrier<PIPE_V>();
                if (addToOut) {
                    Mul(accF[0], accF[0], workF[curOff], 2048);
                    if (r >= 1u) {
                        Mul(accF[2048], accF[2048], workF[prevOff], 2048);
                    }
                    PipeBarrier<PIPE_V>();
                    if (r >= 1u) {
                        Add(accF[0], accF[0], accF[2048], 2048);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(smF[curOff], accF[0], smF[curOff], 2048);
                    PipeBarrier<PIPE_V>();
                } else {
                    Mul(smF[curOff], accF[0], workF[curOff], 2048);
                    if (r >= 1u) {
                        Mul(accF[2048], accF[2048], workF[prevOff], 2048);
                        PipeBarrier<PIPE_V>();
                        Add(smF[curOff], smF[curOff], accF[2048], 2048);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            if (r0 + nr < B) {
                // Save last row of this batch into carry slot workF[6144..8191] before next batch overwrites workF[0..6143]
                Adds(workF[6144], workF[(nr - 1u) * 2048u], 0.0f, 2048);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(gSt[outOff + r0 * 2048u], smF[0], nr * 2048u);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        pmu[3] += GetSystemCycle() - tv0;
        if (!inUpdateCtx) XraySwitch(XRAY_FFN_SILU_NORM);
    }

    // ========================================================================
    // Cube FP16 sliding-window online attention.
    //   Build ring, local and mask descriptors once for all five layers.
    //   - 1-shot M_TOT FP16 Softmax + FP32 m/l/wo/wn (NaN-proof all-masked wn guard!)
    //   - Vectorized branchless FP16 sliding-window + causal mask (ZERO PIPE_ALL / SetValue)
    //   - 8-call hardware MTE3 FRACTAL_ZN P upload overlapped with WholeReduceSum
    //   - Single M=M_TOT PV Mmad (head_dim=128 -> 64x128 FP16 = 16 KiB <= 32 KiB L0C!)
    //   - 100% UB-resident normalized O_acc (accH[kh=0] + workH[kh=1], ZERO L1<->UB RMW!)
    //     overlapped directly behind Cube QK[next]!
    //   - Uses ONLY bBufL1 (344 KiB / 640 KiB) -> preserves aL1 zero-padding!

    // ========================================================================
    __aicore__ inline void BuildKvChunkTable(uint32_t B, uint32_t ctxLen, uint32_t posStart) {
        uint32_t effCtx = (ctxLen < DF2_KV_WIN) ? ctxLen : DF2_KV_WIN;
        if (effCtx > posStart) effCtx = posStart;
        uint32_t ctxBasePos = posStart - effCtx;
        uint32_t maxWinStart = (posStart + B - 1u >= DF2_KV_WIN) ? (posStart + B - 1u - DF2_KV_WIN + 1u) : 0u;

        uint32_t nc = 0u;
        for (uint32_t cp = ctxBasePos; cp < posStart && nc < 19u; ) {
            uint32_t slot0   = cp & DF2_KV_MASK;
            uint32_t remPos  = posStart - cp;
            uint32_t remWrap = DF2_KV_WIN - slot0;
            uint32_t cl      = 128u;
            if (remPos  < cl) cl = remPos;
            if (remWrap < cl) cl = remWrap;
            kvChunks[nc].cPos     = cp;
            kvChunks[nc].slot0    = slot0;
            kvChunks[nc].cLen     = static_cast<uint16_t>(cl);
            kvChunks[nc].isLoc    = 0u;
            kvChunks[nc].needMask = ((cl < 128u) || (cp < maxWinStart)) ? 1u : 0u;
            ++nc;
            cp += cl;
        }
        kvChunks[nc].cPos     = posStart;
        kvChunks[nc].slot0    = 0u;
        kvChunks[nc].cLen     = static_cast<uint16_t>(B);
        kvChunks[nc].isLoc    = 1u;
        kvChunks[nc].needMask = 1u;
        ++nc;
        nKvChunks = nc;
    }

    __aicore__ __attribute__((noinline)) void CubeGqaAttn(
            uint32_t layer, uint32_t B, uint32_t ctxLen, uint32_t posStart) {
        if (!inUpdateCtx) XraySwitch(XRAY_SLIDING_ATTN);
        int64_t ta0 = GetSystemCycle();
        constexpr float kScale = 0.08838834764831845f;
        (void)ctxLen;
        aL0ValidTag = 0u;

        uint32_t kvLayerK = (layer * 2u + 0u) * DF2_KV_WIN * 256u;
        uint32_t kvLayerV = (layer * 2u + 1u) * DF2_KV_WIN * 256u;
        uint32_t M_TILES  = (B + 1u) >> 1u; // 1..4
        uint32_t M_TOT    = M_TILES * 16u;  // 16..64
        const uint32_t nChunks = nKvChunks;

        constexpr uint32_t L1_V_BASE_H   = 65536u;
        constexpr uint32_t L1_Q_BASE_H   = 131072u;
        constexpr uint32_t L1_P_BASE_H   = 147456u;
        constexpr uint32_t L1_OUT_BASE_H = 155648u;
        constexpr uint32_t L1_DO_BASE_H  = 163840u;

        LocalTensor<half>  aL0H  = aBufL0.Get<half>();
        LocalTensor<half>  bL0H  = bBufL0.Get<half>();
        LocalTensor<half>  cL0H  = cBufL0.Get<half>();
        LocalTensor<float> auxF  = metaUb.Get<float>();
        LocalTensor<half>  auxH  = metaUb.Get<half>();
        LocalTensor<float> smF   = smUb.Get<float>();
        LocalTensor<half>  workH = workUb.Get<half>();

        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        // 0) Cast local B<=8 K & V (FP32 -> FP16) into gKvH scratch + prepare 8 KiB lazy partial-zero block in smH[8192..12287]
        DataCopy(workF[0],    gSt[DF2_SCR_K], B * 256u);
        DataCopy(workF[2048], gSt[DF2_SCR_V], B * 256u);
        Duplicate(smH[8192], static_cast<half>(0.0f), 4096);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(smH[0],    workF[0],    RoundMode::CAST_NONE, static_cast<int32_t>(B * 256u));
        Cast(smH[2048], workF[2048], RoundMode::CAST_NONE, static_cast<int32_t>(B * 256u));
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(gKvH[DF2_SCR_LOC_K_H], smH[0],    B * 256u);
        DataCopy(gKvH[DF2_SCR_LOC_V_H], smH[2048], B * 256u);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

#define DF2_LOAD_KV_CHUNK(SLOT, CH_IDX) do { \
    const KvChunkDesc& _ck = kvChunks[(CH_IDX)]; \
    uint32_t _kOffH = _ck.isLoc ? DF2_SCR_LOC_K_H : (kvLayerK + _ck.slot0 * 256u); \
    uint32_t _vOffH = _ck.isLoc ? DF2_SCR_LOC_V_H : (kvLayerV + _ck.slot0 * 256u); \
    if (_ck.cLen < 128u) { \
        for (uint32_t _z = 0u; _z < 8u; ++_z) { \
            copy_ubuf_to_cbuf( \
                reinterpret_cast<__cbuf__ void*>(bL1Half[(SLOT) * 32768u + _z * 4096u].GetPhyAddr()), \
                reinterpret_cast<__ubuf__ void*>(smH[8192].GetPhyAddr()), 0, 1, 256u, 0, 0); \
            copy_ubuf_to_cbuf( \
                reinterpret_cast<__cbuf__ void*>(bL1Half[L1_V_BASE_H + (SLOT) * 32768u + _z * 4096u].GetPhyAddr()), \
                reinterpret_cast<__ubuf__ void*>(smH[8192].GetPhyAddr()), 0, 1, 256u, 0, 0); \
        } \
        SetFlag<HardEvent::MTE3_MTE2>(2); \
        WaitFlag<HardEvent::MTE3_MTE2>(2); \
    } \
    copy_gm_to_cbuf_multi_nd2nz_b16( \
        reinterpret_cast<__cbuf__ half*>(bL1Half[(SLOT) * 32768u].GetPhyAddr()), \
        reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(_kOffH) * 2ULL), \
        0, 1u, _ck.cLen, 256u, 0u, 256u, 128u, 1u, 0u); \
    copy_gm_to_cbuf_multi_nd2nz_b16( \
        reinterpret_cast<__cbuf__ half*>(bL1Half[L1_V_BASE_H + (SLOT) * 32768u].GetPhyAddr()), \
        reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(_vOffH) * 2ULL), \
        0, 1u, _ck.cLen, 256u, 0u, 256u, 128u, 1u, 0u); \
} while (0)

        // 1) Batched Q scale + FP16 cast + FRACTAL_ZZ pack overlapped with KV[0..1] DRAM prefetch (ZERO PIPE_ALL!)
        for (uint32_t mt0 = 0u; mt0 < M_TILES; mt0 += 2u) {
            uint32_t nMt  = (M_TILES - mt0 < 2u) ? (M_TILES - mt0) : 2u;
            uint32_t t0   = mt0 * 2u;
            uint32_t nTok = (B - t0 < 4u) ? (B - t0) : 4u;
            DataCopy(workF[0], gSt[DF2_SCR_Q + t0 * 2048u], nTok * 2048u);
            SetFlag<HardEvent::MTE2_V>(0);

            if (mt0 == 0u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                DF2_LOAD_KV_CHUNK(0u, 0u);
#endif
                SetFlag<HardEvent::MTE2_MTE1>(0);
                if (M_TILES <= 2u && nChunks > 1u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    DF2_LOAD_KV_CHUNK(1u, 1u);
#endif
                    SetFlag<HardEvent::MTE2_MTE1>(1);
                }
            } else if (nChunks > 1u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                DF2_LOAD_KV_CHUNK(1u, 1u);
#endif
                SetFlag<HardEvent::MTE2_MTE1>(1);
            }

            WaitFlag<HardEvent::MTE2_V>(0);
            Muls(workF[0], workF[0], kScale, static_cast<int32_t>(nTok * 2048u));
            PipeBarrier<PIPE_V>();
            Cast(smH[0], workF[0], RoundMode::CAST_NONE, static_cast<int32_t>(nTok * 2048u));
            PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            for (uint32_t lm = 0u; lm < nMt; ++lm) {
                uint32_t hasT1 = ((lm * 2u + 1u) < nTok) ? 1u : 0u;
                VfPackQ1TileBothKh_F16(
                    reinterpret_cast<__ubuf__ half*>(partialH[lm * 2048u].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half*>(partialH[4096u + lm * 2048u].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half*>(smH[lm * 4096u].GetPhyAddr()),
                    hasT1);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_cbuf(
                reinterpret_cast<__cbuf__ void*>(bL1Half[L1_Q_BASE_H + mt0 * 2048u].GetPhyAddr()),
                reinterpret_cast<__ubuf__ void*>(partialH[0].GetPhyAddr()),
                0, 1, static_cast<uint16_t>(nMt * 128u), 0, 0);
            copy_ubuf_to_cbuf(
                reinterpret_cast<__cbuf__ void*>(bL1Half[L1_Q_BASE_H + 8192u + mt0 * 2048u].GetPhyAddr()),
                reinterpret_cast<__ubuf__ void*>(partialH[4096].GetPhyAddr()),
                0, 1, static_cast<uint16_t>(nMt * 128u), 0, 0);
#endif
            if (mt0 + nMt < M_TILES) {
                // MTE2 reuses workF; MTE3_V only protects partialH.
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(0);

        LoadData2DParams lpQ{};
        lpQ.startIndex = 0; lpQ.repeatTimes = static_cast<uint8_t>(M_TILES * 8u);
        lpQ.srcStride  = 1; lpQ.dstGap = 0; lpQ.ifTranspose = false;
        LoadData(aL0H[0],               bL1Half[L1_Q_BASE_H],         lpQ);
        LoadData(aL0H[M_TILES * 2048u], bL1Half[L1_Q_BASE_H + 8192u], lpQ);

        LoadData2DParams lpPm{};
        lpPm.startIndex  = 0;
        lpPm.repeatTimes = 8u;
        lpPm.srcStride   = static_cast<uint16_t>(M_TILES);
        lpPm.dstGap      = 0;
        lpPm.ifTranspose = false;

        // 2) Vectorized FlashAttention state & causalRampH[0..127] init (ZERO scalar SetValue, ZERO 256 KiB unconditional L1 clear!)
        Duplicate(auxF[0],  -1e30f, 128);
        Duplicate(auxF[128], 0.0f,  128);
        Duplicate(accH[0],   static_cast<half>(0.0f), 8192);
        Duplicate(workH[0],  static_cast<half>(0.0f), 8192);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfBuildRamp128_F32(reinterpret_cast<__ubuf__ float*>(auxF[1024].GetPhyAddr()));
        PipeBarrier<PIPE_V>();
        Cast(auxH[1792], auxF[1024], RoundMode::CAST_RINT, 128);
        PipeBarrier<PIPE_V>();
        set_loop3_para(1ULL);
        set_fmatrix_b(static_cast<uint64_t>(128u) | (1ULL << 16));
#endif

#define DF2_LAUNCH_QK(PP_SLOT, KH_IDX) do { \
    uint32_t _khQ = (KH_IDX); \
    load_cbuf_to_cb( \
        reinterpret_cast<__cb__ half*>(bL0H[0].GetPhyAddr()), \
        reinterpret_cast<__cbuf__ half*>(bL1Half[(PP_SLOT) * 32768u + _khQ * 16384u].GetPhyAddr()), \
        0, 64u, 1u, 0u, 0u, inc); \
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0); \
    Mmad(cL0H[0], aL0H[_khQ * M_TILES * 2048u], bL0H[0], mmS); \
    SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0); \
    copy_matrix_cc_to_cbuf( \
        reinterpret_cast<__cbuf__ half*>(bL1Half[L1_OUT_BASE_H].GetPhyAddr()), \
        reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()), \
        0, 128u, static_cast<uint16_t>(M_TOT), 128u, static_cast<uint16_t>(M_TOT), \
        0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false); \
    SetFlag<HardEvent::FIX_MTE1>(0); \
    SetFlag<HardEvent::FIX_M>(0); \
} while (0)

        MmadParams mmS{}; mmS.m = M_TOT; mmS.k = 128u; mmS.n = 128u; mmS.cmatrixInitVal = true;
        MmadParams mmO{}; mmO.m = M_TOT; mmO.k = 128u; mmO.n = 128u; mmO.cmatrixInitVal = true;

        SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        DF2_LAUNCH_QK(0u, 0u);
#endif

        // 3) Full interior chunks skip both boundary masks. The scale and
        // probability consumers are VFs, so they only need vector ordering.
        for (uint32_t c = 0u; c < nChunks; ++c) {
            uint32_t pp = c & 1u;
            const KvChunkDesc& ck = kvChunks[c];
            const bool needMask = (ck.needMask != 0u);

            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                uint32_t qMxOff  = kh * 64u;
                uint32_t qSumOff = 128u + kh * 64u;

                WaitFlag<HardEvent::FIX_MTE1>(0);
                CopyL1ToUb_Fast(partialH[0], bL1Half[L1_OUT_BASE_H], static_cast<uint16_t>(M_TOT * 8u));
                SetFlag<HardEvent::MTE1_V>(0);
                SetFlag<HardEvent::MTE1_FIX>(0);
                WaitFlag<HardEvent::MTE1_V>(0);

                if (needMask) {
                    __ubuf__ half* _ramp = reinterpret_cast<__ubuf__ half*>(auxH[1792].GetPhyAddr());
                    for (uint32_t t = 0u; t < B; ++t) {
                        uint32_t posQ = posStart + t;
                        uint32_t jLo = 0u, jHi = ck.cLen;
                        if (ck.isLoc) {
                            jHi = t + 1u;
                        } else {
                            uint32_t wSt = (posQ >= DF2_KV_WIN) ? (posQ - DF2_KV_WIN + 1u) : 0u;
                            if (wSt > ck.cPos) {
                                uint32_t d = wSt - ck.cPos;
                                jLo = (d < ck.cLen) ? d : ck.cLen;
                            }
                        }
                        if (jLo > 0u || jHi < 128u) {
                            half negHi1 = static_cast<half>(1.0f - static_cast<float>(jHi));
                            __ubuf__ half* _ph = reinterpret_cast<__ubuf__ half*>(partialH[t * 1024u].GetPhyAddr());
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                            if (jLo == 0u) {
                                VfAttnPreMaskLo0_F16(_ph, _ramp, negHi1);
                            } else {
                                VfAttnPreMaskWin_F16(_ph, _ramp, negHi1, static_cast<half>(static_cast<float>(jLo)));
                            }
#endif
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }

                // Same value-only 128-wide reduction without WholeReduceMax's
                // implicit PopStackBuffer for the unused GetReduceMaxMinCount.
                ReduceTemplate<true, false, Reg::ReduceMax<half, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<half>>>(
                    reinterpret_cast<__ubuf__ half*>(auxH[1920].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()),
                    M_TOT, 1, 1, 1, 8, 128, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Cast(auxF[256], auxH[1920], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                VfAttnAlphaBeta_F32(
                    reinterpret_cast<__ubuf__ float*>(auxF[qMxOff].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(auxF[256].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(auxF[320].GetPhyAddr()));
#endif
                PipeBarrier<PIPE_V>();
                Cast(auxH[1536], auxF[448], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                PipeBarrier<PIPE_V>();

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                    VfAttnExp128_F16(
                        reinterpret_cast<__ubuf__ half*>(partialH[mt * 2048u].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ half*>(auxH[1536u + mt * 16u].GetPhyAddr()));
                }
#endif
                PipeBarrier<PIPE_V>();

                if (needMask) {
                    __ubuf__ half* _ramp = reinterpret_cast<__ubuf__ half*>(auxH[1792].GetPhyAddr());
                    for (uint32_t t = 0u; t < B; ++t) {
                        uint32_t posQ = posStart + t;
                        uint32_t jLo = 0u, jHi = ck.cLen;
                        if (ck.isLoc) {
                            jHi = t + 1u;
                        } else {
                            uint32_t wSt = (posQ >= DF2_KV_WIN) ? (posQ - DF2_KV_WIN + 1u) : 0u;
                            if (wSt > ck.cPos) {
                                uint32_t d = wSt - ck.cPos;
                                jLo = (d < ck.cLen) ? d : ck.cLen;
                            }
                        }
                        if (jLo > 0u || jHi < 128u) {
                            half negHi1 = static_cast<half>(1.0f - static_cast<float>(jHi));
                            __ubuf__ half* _ph = reinterpret_cast<__ubuf__ half*>(partialH[t * 1024u].GetPhyAddr());
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                            if (jLo == 0u) {
                                VfAttnPostMaskLo0_F16(_ph, _ramp, negHi1);
                            } else {
                                VfAttnPostMaskWin_F16(_ph, _ramp, negHi1, static_cast<half>(static_cast<float>(jLo)));
                            }
#endif
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }

                SetFlag<HardEvent::V_MTE3>(0);
                WholeReduceSum(auxH[1920], partialH[0], 128, static_cast<int32_t>(M_TOT), 1, 1, 8);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (uint32_t k1 = 0u; k1 < 8u; ++k1) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_ubuf_to_cbuf(
                        reinterpret_cast<__cbuf__ void*>(bL1Half[L1_P_BASE_H + k1 * M_TOT * 16u].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ void*>(partialH[k1 * 16u].GetPhyAddr()),
                        0, static_cast<uint16_t>(M_TOT), 1u, 7u, 0u);
#endif
                }
                SetFlag<HardEvent::MTE3_MTE1>(0);
                SetFlag<HardEvent::MTE3_V>(0);

                PipeBarrier<PIPE_V>();
                Cast(auxF[512], auxH[1920], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                VfAttnWeights_F32(
                    reinterpret_cast<__ubuf__ float*>(auxF[qSumOff].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(auxF[320].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(auxF[512].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(auxF[576].GetPhyAddr()));
#endif
                PipeBarrier<PIPE_V>();
                Cast(auxH[1600], auxF[576], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                Cast(auxH[1664], auxF[640], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                PipeBarrier<PIPE_V>();

                WaitFlag<HardEvent::MTE3_MTE1>(0);
                for (uint32_t m1 = 0u; m1 < M_TILES; ++m1) {
                    LoadData(aL0H[16384u + m1 * 2048u], bL1Half[L1_P_BASE_H + m1 * 256u], lpPm);
                }
                {
                    LoadData3DParamsV2Pro lpV3d{};
                    lpV3d.channelSize = 128u;
                    lpV3d.extConfig   = (128ULL << 16) | 128ULL;
                    lpV3d.fMatrixCtrl = true;
                    LoadData(bL0H[0], bL1Half[L1_V_BASE_H + pp * 32768u + kh * 16384u], lpV3d);
                }
                SetFlag<HardEvent::MTE1_M>(1);

                if (kh == 1u && c + 2u < nChunks) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(pp));
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(pp));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    if (kvChunks[c + 2u].cLen < 128u) {
                        // The partial-slot clear uses MTE3, not the MTE2 load pipe.
                        SetFlag<HardEvent::MTE1_MTE3>(1); WaitFlag<HardEvent::MTE1_MTE3>(1);
                    }
                    DF2_LOAD_KV_CHUNK(pp, c + 2u);
#endif
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(pp));
                }

                WaitFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(0);
                Mmad(cL0H[0], aL0H[16384], bL0H[0], mmO);
                SetFlag<HardEvent::M_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
                WaitFlag<HardEvent::MTE1_FIX>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_matrix_cc_to_cbuf(
                    reinterpret_cast<__cbuf__ half*>(bL1Half[L1_DO_BASE_H].GetPhyAddr()),
                    reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()),
                    0, 128u, static_cast<uint16_t>(M_TOT), 128u, static_cast<uint16_t>(M_TOT),
                    0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
#endif
                SetFlag<HardEvent::FIX_MTE1>(1);
                SetFlag<HardEvent::FIX_M>(1);
                WaitFlag<HardEvent::FIX_MTE1>(1);
                WaitFlag<HardEvent::FIX_M>(1);
                WaitFlag<HardEvent::V_MTE1>(1);
                CopyL1ToUb_Fast(smH[0], bL1Half[L1_DO_BASE_H], static_cast<uint16_t>(M_TOT * 8u));
                SetFlag<HardEvent::MTE1_V>(1);
                SetFlag<HardEvent::MTE1_FIX>(1);

                WaitFlag<HardEvent::MTE1_FIX>(0);
                if (kh == 0u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    DF2_LAUNCH_QK(pp, 1u);
#endif
                } else if (c + 1u < nChunks) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(pp ^ 1u));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    DF2_LAUNCH_QK(pp ^ 1u, 0u);
#endif
                }

                WaitFlag<HardEvent::MTE1_V>(1);
                WaitFlag<HardEvent::MTE3_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                {
                    __ubuf__ half* _oBase = reinterpret_cast<__ubuf__ half*>(((kh == 0u) ? accH[0] : workH[0]).GetPhyAddr());
                    if (c == 0u) {
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            VfAttnInitO128_F16(
                                _oBase + mt * 2048u,
                                reinterpret_cast<__ubuf__ half*>(smH[mt * 2048u].GetPhyAddr()),
                                reinterpret_cast<__ubuf__ half*>(auxH[1664u + mt * 16u].GetPhyAddr()));
                        }
                    } else {
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            VfAttnUpdateO128_F16(
                                _oBase + mt * 2048u,
                                reinterpret_cast<__ubuf__ half*>(smH[mt * 2048u].GetPhyAddr()),
                                reinterpret_cast<__ubuf__ half*>(auxH[1600u + mt * 16u].GetPhyAddr()),
                                reinterpret_cast<__ubuf__ half*>(auxH[1664u + mt * 16u].GetPhyAddr()));
                        }
                    }
                }
#endif
                SetFlag<HardEvent::V_MTE1>(1);
            }
        }
        WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::MTE1_FIX>(1);
#undef DF2_LAUNCH_QK
#undef DF2_LOAD_KV_CHUNK

        // 4) Batched finalization: cast 4 tokens at a time into smF[0..8191] -> 32 KiB coalesced GM store!
        PipeBarrier<PIPE_V>();
        for (uint32_t t0 = 0u; t0 < B; t0 += 4u) {
            uint32_t nt = (B - t0 < 4u) ? (B - t0) : 4u;
            for (uint32_t lt = 0u; lt < nt; ++lt) {
                uint32_t t = t0 + lt;
                Cast(smF[lt * 2048u],         accH[t * 1024u],  RoundMode::CAST_NONE, 1024);
                Cast(smF[lt * 2048u + 1024u], workH[t * 1024u], RoundMode::CAST_NONE, 1024);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(gSt[DF2_SCR_ATTNO + t0 * 2048u], smF[0], nt * 2048u);
            if (t0 + nt < B) {
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        pmu[2] += GetSystemCycle() - ta0;
        if (!inUpdateCtx) XraySwitch(XRAY_FFN_SILU_NORM);
    }

    // ========================================================================
    // Fused SymW4_B128 LM: smF[0..1023] is the double-buffered scale tile;
    // smF[1024..8191] stages four 256-wide tiles for at most 4 + 3 rows.
    // workF[8192] holds 4*4*256 pairs; accUb[4096] fits even all-hit indices.
    // Two [4,16] value/ID blocks live at metaF[2048..2303] across all 970 tiles.
    // SUB0 first flushes tile 0; SUB1 flushes tiles 0..2. Staggering
    // the streams leaves two GEMMs in flight before collecting each count.
    static constexpr uint32_t LM_TILES = 970u;
