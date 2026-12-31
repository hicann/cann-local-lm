    __aicore__ __attribute__((noinline)) void GemmAW4_G256(
            uint64_t byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t B, bool reuse_a = false, uint32_t upBase = 0u) {
        int64_t tg0 = GetSystemCycle();
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u, C_ELEMS = 4096u, RING_N = 4u;
        uint32_t nBursts      = k_spans * 2u;
        uint32_t total_spans  = n_tiles * k_spans;
        uint32_t total_chunks = total_spans >> 1u;
        uint32_t total_bursts = total_spans * 2u;
        pmu[4] += static_cast<int64_t>(total_chunks);
        GM_ADDR gWBase = w_bank_gm + byte_off;
        uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        uint32_t expTag = (1u << 28u) | (k_spans << 20u) | (B << 16u) | (xBase & 0xFFFFu);
        bool aPreloaded = (nBursts <= 16u);

        EnsureFbuf(256u);
        if (!reuse_a) {
            if (upBase != 0u) {
                LoadActSiluQuant_Dense_G256(xBase, upBase, xStride, k_spans, B, gWBase, preN, 1u);
            } else {
                LoadX_Dense_G256(xBase, xStride, k_spans, B, gWBase, preN, 1u);
            }
            if (!inUpdateCtx) XraySwitch(XRAY_LINEAR_GEMMS);
            if (aPreloaded) {
                LoadData2DParams lpAll{};
                lpAll.startIndex  = 0;
                lpAll.repeatTimes = static_cast<uint8_t>(nBursts * 8u);
                lpAll.srcStride   = 1;
                lpAll.dstGap      = 0;
                lpAll.ifTranspose = false;
                LoadData(aL0[0], aL1[0], lpAll);
                SetFlag<HardEvent::MTE1_M>(2);
                WaitFlag<HardEvent::MTE1_M>(2);
                aL0ValidTag = expTag;
            } else {
                aL0ValidTag = 0u;
            }
        } else {
            if (!inUpdateCtx) XraySwitch(XRAY_LINEAR_GEMMS);
            for (uint32_t p = 0u; p < preN; ++p) {
                CopyGmToL1_W4(bL1[p * L1_SLOT_BYTES], gWBase + static_cast<uint64_t>(p) * DF2_W4_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) {
                SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
            }
            if (aPreloaded && aL0ValidTag != expTag) {
                LoadData2DParams lpAll{};
                lpAll.startIndex  = 0;
                lpAll.repeatTimes = static_cast<uint8_t>(nBursts * 8u);
                lpAll.srcStride   = 1;
                lpAll.dstGap      = 0;
                lpAll.ifTranspose = false;
                LoadData(aL0[0], aL1[0], lpAll);
                SetFlag<HardEvent::MTE1_M>(2);
                WaitFlag<HardEvent::MTE1_M>(2);
                aL0ValidTag = expTag;
            }
        }

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        bool mte3Pending[2] = {false, false};

        // Single-VF-launch fused AW4 FP16 drain (1 VF launch instead of 24 per burst!)
#define DF2_DRAIN_W4(PREV_BI) do { \
            uint32_t _pbi  = (PREV_BI); \
            uint32_t _ppp  = _pbi & 1u; \
            uint8_t  _pe   = static_cast<uint8_t>(_ppp); \
            uint8_t  _se   = static_cast<uint8_t>(2u + _ppp); \
            uint32_t _pbId = _pbi % nBursts; \
            uint32_t _pnt  = _pbi / nBursts; \
            uint32_t _asH  = (_pnt & 1u) * 2048u; \
            uint8_t  _ae   = static_cast<uint8_t>(_pnt & 1u); \
            uint32_t _pOff = _ppp * 4096u; \
            uint32_t _sOff = _ppp * 512u; \
            wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
            wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
            FixL0cToUb_Direct(partialH[_pOff], cL0[_ppp * C_ELEMS], 16u); \
            set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
            set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
            wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
            WaitFlag<HardEvent::MTE1_V>(_se); \
            VfDrainAW4_F16(reinterpret_cast<__ubuf__ half*>(accH.GetPhyAddr()) + _asH, \
                           reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()) + _pOff, \
                           reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + _sOff, \
                           reinterpret_cast<__ubuf__ half*>(burstGsumH.GetPhyAddr()) + _pbId * 8u, \
                           reinterpret_cast<__ubuf__ half*>(burstScaleH.GetPhyAddr()) + _pbId * 8u, \
                           B, (_pbId == 0u) ? 1u : 0u); \
            PipeBarrier<PIPE_V>(); \
            SetFlag<HardEvent::V_MTE1>(_se); \
            set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
            if (_pbId == nBursts - 1u) { \
                if (mte3Pending[_ae]) { \
                    WaitFlag<HardEvent::MTE3_V>(_ae); \
                    mte3Pending[_ae] = false; \
                } \
                uint32_t _outF = (_pnt & 1u) * 2048u; \
                Cast(tmpF[_outF], accH[_asH], RoundMode::CAST_NONE, static_cast<int32_t>(B * 256u)); \
                SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
                if (yStride == N_TILE) { \
                    DataCopy(gSt[yBase], tmpF[_outF], B * N_TILE); \
                } else { \
                    DataCopyParams _op{static_cast<uint16_t>(B), 32u, 0u, static_cast<uint16_t>((yStride - N_TILE) / 8u)}; \
                    DataCopy(gSt[yBase + _pnt * N_TILE], tmpF[_outF], _op); \
                } \
                SetFlag<HardEvent::MTE3_V>(_ae); \
                mte3Pending[_ae] = true; \
            } \
        } while (0)

        for (uint32_t ch = 0u; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_W4(bL1[l1pf * L1_SLOT_BYTES],
                              gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * DF2_W4_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));

            for (uint32_t q = 0u; q < 4u; ++q) {
                uint32_t bi   = ch * 4u + q;
                uint32_t bId  = bi % nBursts;
                uint32_t pp   = bi & 1u;
                uint8_t  pEvt = static_cast<uint8_t>(pp);
                uint8_t  sEvt = static_cast<uint8_t>(2u + pp);

                // Transitive V_MTE1(sEvt) guarantees M(bi-2) -> FIX(bi-2) -> V(Cast smH[pp]) all finished!
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(l1pp * L1_SLOT_BYTES + 131072u + q * 1024u) >> 1u], 32u);
                SetFlag<HardEvent::MTE1_V>(sEvt);

                LoadL1ToL0B_32K(bL0[pp * B_BYTES], bL1[l1pp * L1_SLOT_BYTES + q * B_BYTES]);
                uint32_t aL0Off = bId * 4096u;
                if (!aPreloaded) {
                    LoadData2DParams lp1{};
                    lp1.startIndex  = 0;
                    lp1.repeatTimes = 8u;
                    lp1.srcStride   = 1;
                    lp1.dstGap      = 0;
                    lp1.ifTranspose = false;
                    LoadData(aL0[pp * 4096u], aL1[bId * 4096u], lp1);
                    aL0Off = pp * 4096u;
                }
                SetFlag<HardEvent::MTE1_M>(pEvt);

                WaitFlag<HardEvent::MTE1_M>(pEvt);
                WaitFlag<HardEvent::FIX_M>(pEvt);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aL0Off),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + pp * B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);

                if (bi > 0u) {
                    DF2_DRAIN_W4(bi - 1u);
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DF2_DRAIN_W4(total_bursts - 1u);

        WaitFlag<HardEvent::FIX_M>(0);  WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3);
        for (uint32_t e = 0u; e < 2u; ++e) {
            if (mte3Pending[e]) WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>(e));
        }
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
#undef DF2_DRAIN_W4
        pmu[1] += GetSystemCycle() - tg0;
        if (!inUpdateCtx) XraySwitch(XRAY_FFN_SILU_NORM);
    }

    // ========================================================================
    // Paired M=16, K=256 AW4_G128.
    //   - Packs 2 consecutive G=128 groups (g0, g1) of ALL B<=8 tokens into ONE M=16, K=256
    //     mad_s8s4: row 2*t = [q(t,g0), 0], row 2*t+1 = [0, q(t,g1)]!
    //   - Read 32 KiB [g0, g1] FRACTAL_ZN blocks without repacking.
    //   - Each batch quantizes up to 8 groups per token. The first weight
    //     copy is issued after the activation DMA, before the VF runs.
    //   - Wait for MTE3 before reusing the shared qI8 scatter source.
    // ========================================================================
    template <bool kFp32Acc = false>
    __aicore__ __attribute__((noinline)) void LoadX_Paired_G128(
            uint32_t xBase, uint32_t xStride, uint32_t k_spans, uint32_t B,
            bool zeroLow32K, GM_ADDR gWBase, uint32_t preN) {
        if (!inUpdateCtx) XraySwitch(XRAY_ACT_QUANT);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        LocalTensor<half>   qH  = smUb.Get<half>()[0];
        LocalTensor<int8_t> qI8 = smUb.Get<int8_t>()[16384];
        DataCopyParams dP4{4, 1, 0, 15};

        if (zeroLow32K) {
            LocalTensor<int8_t> zI8 = metaUb.Get<int8_t>()[0];
            Duplicate(metaF[0], 0.0f, 2048);
            SetFlag<HardEvent::V_MTE3>(2);
            WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t b = 0u; b < 4u; ++b) {
                UploadPanel(aL1[b * 8192u], zI8, 256u);
            }
            PipeBarrier<PIPE_MTE3>();
        }

        for (uint32_t sp0 = 0u; sp0 < k_spans; sp0 += 2u) {
            uint32_t nsp    = (k_spans - sp0 < 2u) ? (k_spans - sp0) : 2u;
            uint32_t kl     = nsp * 512u;
            uint32_t ng     = nsp * 4u;
            uint32_t np     = nsp * 2u;
            bool     isLast = (sp0 + nsp >= k_spans);

            LoadActRows(0u, xBase + sp0 * 512u, xStride, kl, B);
            SetFlag<HardEvent::MTE2_V>(0);

            if (sp0 == 0u && preN > 0u) {
                CopyGmToL1_AW4G128(bL1[0], gWBase);
                SetFlag<HardEvent::MTE2_MTE1>(0);
                if (isLast) {
                    for (uint32_t p = 1u; p < preN; ++p) {
                        CopyGmToL1_AW4G128(bL1[p * L1_SLOT_BYTES], gWBase + static_cast<uint64_t>(p) * DF2_AW4G128_CHUNK);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
                    }
                }
            } else if (isLast) {
                for (uint32_t p = 1u; p < preN; ++p) {
                    CopyGmToL1_AW4G128(bL1[p * L1_SLOT_BYTES], gWBase + static_cast<uint64_t>(p) * DF2_AW4G128_CHUNK);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
                }
            }

            WaitFlag<HardEvent::MTE2_V>(0);
            uint32_t gOff = sp0 * 4u;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfQuantScaleG128_F32(
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + gOff * 8u,
                reinterpret_cast<__ubuf__ float*>(burstGsumF.GetPhyAddr())  + gOff * 8u,
                ng, B);
#endif
            PipeBarrier<PIPE_V>();
            Cast(qH[0], workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(B * kl));
            if (!isLast) SetFlag<HardEvent::V_MTE2>(0);
            PipeBarrier<PIPE_V>();
            Cast(qI8[0], qH[0], RoundMode::CAST_RINT, static_cast<int32_t>(B * kl));
            SetFlag<HardEvent::V_MTE3>(2);
            WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t t = 0u; t < B; ++t) {
                uint32_t tOff = t * kl;
                for (uint32_t lp = 0u; lp < np; ++lp) {
                    uint32_t pIdx = sp0 * 2u + lp;
                    uint32_t lg0  = lp * 2u;
                    DataCopy(aL1[pIdx * 4096u + (2u * t) * 32u],              qI8[tOff + lg0 * 128u],        dP4);
                    DataCopy(aL1[pIdx * 4096u + 2048u + (2u * t + 1u) * 32u], qI8[tOff + (lg0 + 1u) * 128u], dP4);
                }
            }
            if (!isLast) {
                SetFlag<HardEvent::MTE3_V>(2);
                WaitFlag<HardEvent::MTE3_V>(2);
                WaitFlag<HardEvent::V_MTE2>(0);
            }
        }
        if constexpr (!kFp32Acc) {
            uint32_t totScaleElems = k_spans * 4u * 8u;
            Cast(burstScaleH[0], burstScaleF[0], RoundMode::CAST_RINT, static_cast<int32_t>(totScaleElems));
            Cast(burstGsumH[0],  burstGsumF[0],  RoundMode::CAST_RINT, static_cast<int32_t>(totScaleElems));
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE3_MTE1>(2);
        WaitFlag<HardEvent::MTE3_MTE1>(2);
        for (uint32_t p = preN; p < 4u; ++p) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }
    }

    template <bool kFp32Acc = false>
    __aicore__ __attribute__((noinline)) void LoadActSiluQuant_Paired_G128(
            uint32_t gateBase, uint32_t upBase, uint32_t xStride, uint32_t k_spans, uint32_t B,
            bool zeroLow32K, GM_ADDR gWBase, uint32_t preN) {
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        LocalTensor<half>   qH  = smUb.Get<half>()[0];
        LocalTensor<int8_t> qI8 = smUb.Get<int8_t>()[16384];
        DataCopyParams dP4{4, 1, 0, 15};

        if (zeroLow32K) {
            LocalTensor<int8_t> zI8 = metaUb.Get<int8_t>()[0];
            Duplicate(metaF[0], 0.0f, 2048);
            SetFlag<HardEvent::V_MTE3>(2);
            WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t b = 0u; b < 4u; ++b) {
                UploadPanel(aL1[b * 8192u], zI8, 256u);
            }
            PipeBarrier<PIPE_MTE3>();
        }

        for (uint32_t sp0 = 0u; sp0 < k_spans; ++sp0) {
            if (!inUpdateCtx) XraySwitch(XRAY_FFN_SILU_NORM);
            bool isLast = (sp0 + 1u >= k_spans);
            LoadActRows(0u, gateBase + sp0 * 512u, xStride, 512u, B);
            LoadActRows(4096u, upBase + sp0 * 512u, xStride, 512u, B);
            SetFlag<HardEvent::MTE2_V>(0);

            if (sp0 == 0u && preN > 0u) {
                CopyGmToL1_AW4G128(bL1[0], gWBase);
                SetFlag<HardEvent::MTE2_MTE1>(0);
                if (isLast) {
                    for (uint32_t p = 1u; p < preN; ++p) {
                        CopyGmToL1_AW4G128(bL1[p * L1_SLOT_BYTES], gWBase + static_cast<uint64_t>(p) * DF2_AW4G128_CHUNK);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
                    }
                }
            } else if (isLast) {
                for (uint32_t p = 1u; p < preN; ++p) {
                    CopyGmToL1_AW4G128(bL1[p * L1_SLOT_BYTES], gWBase + static_cast<uint64_t>(p) * DF2_AW4G128_CHUNK);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
                }
            }

            WaitFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfSiluMulInPlace_F32(
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()) + 4096u,
                B * 8u);
#endif
            PipeBarrier<PIPE_V>();
            if (!inUpdateCtx) XraySwitch(XRAY_ACT_QUANT);
            uint32_t gOff = sp0 * 4u;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfQuantScaleG128_F32(
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + gOff * 8u,
                reinterpret_cast<__ubuf__ float*>(burstGsumF.GetPhyAddr())  + gOff * 8u,
                4u, B);
#endif
            PipeBarrier<PIPE_V>();
            Cast(qH[0], workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(B * 512u));
            if (!isLast) SetFlag<HardEvent::V_MTE2>(0);
            PipeBarrier<PIPE_V>();
            Cast(qI8[0], qH[0], RoundMode::CAST_RINT, static_cast<int32_t>(B * 512u));
            SetFlag<HardEvent::V_MTE3>(2);
            WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t t = 0u; t < B; ++t) {
                uint32_t tOff = t * 512u;
                for (uint32_t lp = 0u; lp < 2u; ++lp) {
                    uint32_t pIdx = sp0 * 2u + lp;
                    uint32_t lg0  = lp * 2u;
                    DataCopy(aL1[pIdx * 4096u + (2u * t) * 32u],              qI8[tOff + lg0 * 128u],        dP4);
                    DataCopy(aL1[pIdx * 4096u + 2048u + (2u * t + 1u) * 32u], qI8[tOff + (lg0 + 1u) * 128u], dP4);
                }
            }
            if (!isLast) {
                SetFlag<HardEvent::MTE3_V>(2);
                WaitFlag<HardEvent::MTE3_V>(2);
                WaitFlag<HardEvent::V_MTE2>(0);
            }
        }
        if constexpr (!kFp32Acc) {
            uint32_t totScaleElems = k_spans * 4u * 8u;
            Cast(burstScaleH[0], burstScaleF[0], RoundMode::CAST_RINT, static_cast<int32_t>(totScaleElems));
            Cast(burstGsumH[0],  burstGsumF[0],  RoundMode::CAST_RINT, static_cast<int32_t>(totScaleElems));
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE3_MTE1>(2);
        WaitFlag<HardEvent::MTE3_MTE1>(2);
        for (uint32_t p = preN; p < 4u; ++p) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }
    }

    template <bool kFp32Acc = false>
    __aicore__ __attribute__((noinline)) void GemmAW4_G128(
            uint64_t byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t B, bool reuse_a = false, bool zeroLow32K = true, uint32_t upBase = 0u) {
        int64_t tg0 = GetSystemCycle();
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES_32K = 32768u, C_ELEMS = 4096u, RING_N = 4u;
        uint32_t nPairs       = k_spans * 2u;
        uint32_t total_spans  = n_tiles * k_spans;
        uint32_t total_chunks = total_spans >> 1u;
        uint32_t total_pairs  = total_chunks * 4u;
        pmu[4] += static_cast<int64_t>(total_chunks);
        GM_ADDR gWBase = w_bank_gm + byte_off;
        uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        const uint16_t mFix = static_cast<uint16_t>(2u * B);
        uint32_t expTag = (2u << 28u) | (k_spans << 20u) | (B << 16u) | (xBase & 0xFFFFu);

        EnsureFbuf(2048u);
        bool aPreloaded = (nPairs <= 16u);
        if (!reuse_a) {
            if (upBase != 0u) {
                LoadActSiluQuant_Paired_G128<kFp32Acc>(xBase, upBase, xStride, k_spans, B, zeroLow32K, gWBase, preN);
            } else {
                LoadX_Paired_G128<kFp32Acc>(xBase, xStride, k_spans, B, zeroLow32K, gWBase, preN);
            }
            if (!inUpdateCtx) XraySwitch(XRAY_LINEAR_GEMMS);
            if (aPreloaded) {
                LoadData2DParams lpAll{};
                lpAll.startIndex  = 0;
                lpAll.repeatTimes = static_cast<uint8_t>(nPairs * 8u);
                lpAll.srcStride   = 1;
                lpAll.dstGap      = 0;
                lpAll.ifTranspose = false;
                LoadData(aL0[0], aL1[0], lpAll);
                SetFlag<HardEvent::MTE1_M>(2);
                WaitFlag<HardEvent::MTE1_M>(2);
                aL0ValidTag = expTag;
            } else {
                aL0ValidTag = 0u;
            }
        } else {
            if (!inUpdateCtx) XraySwitch(XRAY_LINEAR_GEMMS);
            for (uint32_t p = 0u; p < preN; ++p) {
                CopyGmToL1_AW4G128(bL1[p * L1_SLOT_BYTES], gWBase + static_cast<uint64_t>(p) * DF2_AW4G128_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) {
                SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
            }
            if (aPreloaded && aL0ValidTag != expTag) {
                LoadData2DParams lpAll{};
                lpAll.startIndex  = 0;
                lpAll.repeatTimes = static_cast<uint8_t>(nPairs * 8u);
                lpAll.srcStride   = 1;
                lpAll.dstGap      = 0;
                lpAll.ifTranspose = false;
                LoadData(aL0[0], aL1[0], lpAll);
                SetFlag<HardEvent::MTE1_M>(2);
                WaitFlag<HardEvent::MTE1_M>(2);
                aL0ValidTag = expTag;
            }
        }

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        bool mte3Pending[2] = {false, false};

#define DF2_DRAIN_AW4G128_PAIR(PREV_BI) do { \
    uint32_t _pbi   = (PREV_BI); \
    uint32_t _ppp   = _pbi & 1u; \
    uint8_t  _pe    = static_cast<uint8_t>(_ppp); \
    uint32_t _aff   = (_pbi >> 2u) & 1u; \
    uint32_t _ppId  = _pbi % nPairs; \
    uint32_t _pnt   = _pbi / nPairs; \
    uint32_t _as    = (_pnt & 1u) * 2048u; \
    uint8_t  _ae    = static_cast<uint8_t>(_pnt & 1u); \
    uint32_t _pOff  = _ppp * 4096u; \
    uint32_t _sOff  = (_pbi & 7u) * 1024u; \
    uint32_t _mOff  = _sOff + 512u; \
    uint32_t _gId0  = _ppId * 2u; \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pOff], cL0[_ppp * C_ELEMS], mFix); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
    if constexpr (kFp32Acc) { \
        if (_ppId == 0u && mte3Pending[_ae]) { \
            WaitFlag<HardEvent::MTE3_V>(_ae); \
            mte3Pending[_ae] = false; \
        } \
        if (_ppId == 0u) { \
            VfAccumAW4G128_Pair_H<0u>(reinterpret_cast<__ubuf__ float*>(accF.GetPhyAddr()) + _as, \
                                      reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()) + _pOff, \
                                      reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + _sOff, \
                                      reinterpret_cast<__ubuf__ float*>(burstGsumF.GetPhyAddr()) + _gId0 * 8u, \
                                      reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + _gId0 * 8u, B); \
        } else if (_ppId + 1u < nPairs) { \
            VfAccumAW4G128_Pair_H<1u>(reinterpret_cast<__ubuf__ float*>(accF.GetPhyAddr()) + _as, \
                                      reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()) + _pOff, \
                                      reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + _sOff, \
                                      reinterpret_cast<__ubuf__ float*>(burstGsumF.GetPhyAddr()) + _gId0 * 8u, \
                                      reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + _gId0 * 8u, B); \
        } else { \
            VfAccumAW4G128_Pair_H<2u>(reinterpret_cast<__ubuf__ float*>(accF.GetPhyAddr()) + _as, \
                                      reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()) + _pOff, \
                                      reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + _sOff, \
                                      reinterpret_cast<__ubuf__ float*>(burstGsumF.GetPhyAddr()) + _gId0 * 8u, \
                                      reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + _gId0 * 8u, B); \
        } \
        PipeBarrier<PIPE_V>(); \
        if ((_pbi & 3u) == 3u) SetFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(2u + _aff)); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
        if (_ppId == nPairs - 1u) { \
            SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
            if (yStride == N_TILE) { \
                DataCopy(gSt[yBase], accF[_as], B * N_TILE); \
            } else { \
                DataCopyParams _op{static_cast<uint16_t>(B), 32u, 0u, static_cast<uint16_t>((yStride - N_TILE) / 8u)}; \
                DataCopy(gSt[yBase + _pnt * N_TILE], accF[_as], _op); \
            } \
            SetFlag<HardEvent::MTE3_V>(_ae); \
            mte3Pending[_ae] = true; \
        } \
    } else { \
        VfDrainAW4G128_Pair_F16(reinterpret_cast<__ubuf__ half*>(accH.GetPhyAddr()) + _as, \
                                reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()) + _pOff, \
                                reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + _sOff, \
                                reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + _mOff, \
                                reinterpret_cast<__ubuf__ half*>(burstGsumH.GetPhyAddr()) + _gId0 * 8u, \
                                reinterpret_cast<__ubuf__ half*>(burstScaleH.GetPhyAddr()) + _gId0 * 8u, \
                                B, (_ppId == 0u) ? 1u : 0u); \
        PipeBarrier<PIPE_V>(); \
        if ((_pbi & 3u) == 3u) SetFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(2u + _aff)); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
        if (_ppId == nPairs - 1u) { \
            if (mte3Pending[_ae]) { \
                WaitFlag<HardEvent::MTE3_V>(_ae); \
                mte3Pending[_ae] = false; \
            } \
            uint32_t _outF = (_pnt & 1u) * 2048u; \
            Cast(tmpF[_outF], accH[_as], RoundMode::CAST_NONE, static_cast<int32_t>(B * 256u)); \
            SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
            if (yStride == N_TILE) { \
                DataCopy(gSt[yBase], tmpF[_outF], B * N_TILE); \
            } else { \
                DataCopyParams _op{static_cast<uint16_t>(B), 32u, 0u, static_cast<uint16_t>((yStride - N_TILE) / 8u)}; \
                DataCopy(gSt[yBase + _pnt * N_TILE], tmpF[_outF], _op); \
            } \
            SetFlag<HardEvent::MTE3_V>(_ae); \
            mte3Pending[_ae] = true; \
        } \
    } \
} while (0)

        for (uint32_t ch = 0u; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;

            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_AW4G128(bL1[l1pf * L1_SLOT_BYTES],
                                   gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * DF2_AW4G128_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));

            // Two 8 KiB affine panels in the retired qH region of smUb, below
            // qI8 at byte 16384 and burstScaleH at 24576. Each transfer joins
            // S[q] and M[q]: 1024 B + a 3072 B gap = 4096 B source pitch.
            const uint32_t aff = ch & 1u;
            WaitFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(2u + aff));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            #pragma unroll 4
            for (uint32_t q = 0u; q < 4u; ++q) {
                copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(smH[aff * 4096u + q * 1024u].GetPhyAddr()),
                                  reinterpret_cast<__cbuf__ void*>(bL1[l1pp * L1_SLOT_BYTES + 131072u + q * 1024u].GetPhyAddr()),
                                  0, 2u, 32u, 96u, 0u);
            }
#endif
            // Serialize the UB write port with the pending FIX. Its FIX->V
            // chain also makes the panel visible before the first pair VF.
            set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
            wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint32_t bi   = ch * 4u + q;
                uint32_t pId  = bi % nPairs;
                uint32_t pp   = bi & 1u;
                uint8_t  pEvt = static_cast<uint8_t>(pp);

                // FIX(bi-2)->V->MTE1(7) already retired this A/B slot. The
                // load need not wait for VF(bi-2) to finish accumulating.
                LoadL1ToL0B_32K(bL0[pp * B_BYTES_32K], bL1[l1pp * L1_SLOT_BYTES + q * B_BYTES_32K]);
                uint32_t aL0Off = pId * 4096u;
                if (!aPreloaded) {
                    LoadData2DParams lp8{};
                    lp8.startIndex  = 0;
                    lp8.repeatTimes = 8u;
                    lp8.srcStride   = 1;
                    lp8.dstGap      = 0;
                    lp8.ifTranspose = false;
                    LoadData(aL0[pp * 4096u], aL1[pId * 4096u], lp8);
                    aL0Off = pp * 4096u;
                }
                SetFlag<HardEvent::MTE1_M>(pEvt);

                WaitFlag<HardEvent::MTE1_M>(pEvt);
                WaitFlag<HardEvent::FIX_M>(pEvt);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aL0Off),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + pp * B_BYTES_32K),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);

                if (bi > 0u) {
                    DF2_DRAIN_AW4G128_PAIR(bi - 1u);
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DF2_DRAIN_AW4G128_PAIR(total_pairs - 1u);

        WaitFlag<HardEvent::FIX_M>(0);  WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3);
        for (uint32_t e = 0u; e < 2u; ++e) {
            if (mte3Pending[e]) WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>(e));
        }
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
#undef DF2_DRAIN_AW4G128_PAIR
        pmu[1] += GetSystemCycle() - tg0;
        if (!inUpdateCtx) XraySwitch(XRAY_FFN_SILU_NORM);
    }

    // ========================================================================

    // ========================================================================
