    __aicore__ inline uint32_t LmSlot(uint32_t nt, uint32_t sub) {
        uint32_t head = 1u + 2u * sub;
        return nt < head ? nt : ((nt - head) & 3u);
    }

    __aicore__ inline uint32_t LmPhase(uint32_t nt, uint32_t sub) {
        uint32_t head = 1u + 2u * sub;
        return nt < head ? 0u : ((1u + ((nt - head) >> 2u)) & 1u);
    }

    __aicore__ inline __ubuf__ float* LmBuf(uint32_t nt, uint32_t sub) {
        uint32_t ph = LmPhase(nt, sub);
        if (ph == 0u) {
            return reinterpret_cast<__ubuf__ float*>(smH.GetPhyAddr()) + 1024u + sub * 4096u;
        }
        return reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()) + sub * 4096u;
    }

    // AR belongs to the last Squeeze/StoreUnAlign stream. The ping-pong
    // tiles buffer stays untouched until the next MergeLmTiles consumes it.
    __aicore__ inline void CollectLm(uint32_t& pending, float pendingFirst, __ubuf__ float* pendingTiles) {
        if (!pending) return;
        uint32_t count = static_cast<uint32_t>(get_ar()) / sizeof(int32_t);
        if (count) {
            PipeBarrier<PIPE_V>();
            VfLmMerge<true>(reinterpret_cast<__ubuf__ float*>(metaF.GetPhyAddr()) + pending,
                            pendingTiles,
                            reinterpret_cast<__ubuf__ int32_t*>(accF.GetPhyAddr()), count,
                            pendingFirst, reinterpret_cast<__ubuf__ float*>(metaF.GetPhyAddr()));
            PipeBarrier<PIPE_V>();
        }
        pending = 0u;
    }

    __aicore__ inline void MergeLmTiles(uint32_t nt, uint32_t rows, uint32_t sub,
                                      uint32_t& pending, float& pendingFirst,
                                      __ubuf__ float*& pendingTiles, int64_t& cycles) {
        if ((nt & 3u) != sub * 2u && nt + 1u != LM_TILES) return;
        int64_t start = GetSystemCycle();
        CollectLm(pending, pendingFirst, pendingTiles);
        uint32_t slot = LmSlot(nt, sub);
        pending = 2048u + sub * 128u;
        pendingFirst = static_cast<float>((nt - slot) * 256u);
        auto tiles = LmBuf(nt, sub);
        pendingTiles = tiles;
        auto best = reinterpret_cast<__ubuf__ float*>(metaF.GetPhyAddr()) + pending;
        auto pairs = reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()) + 7168u;
        auto hits = reinterpret_cast<__ubuf__ int32_t*>(accF.GetPhyAddr());
        if (nt == slot) {
            VfLmSeed(tiles, pairs, rows);
            PipeBarrier<PIPE_V>();
            VfLmMerge<false>(best, pairs, hits, rows * 64u);
            PipeBarrier<PIPE_V>();
        }
        VfLmCandidates(tiles, best, hits, rows, slot + 1u);
        PipeBarrier<PIPE_V>();
        if (nt + 1u == LM_TILES) CollectLm(pending, pendingFirst, pendingTiles);
        cycles += GetSystemCycle() - start;
    }

    // Read back once, after the weight ring and both Cube slots have drained.
    //   - Exports to y_out[18448..18719]:
    //       [18448..18575] int32[8][16] : top16_tok
    //       [18576..18703] float[8][16] : top16_logit
    //       [18704..18711] int32[8]     : top1_tok
    //       [18712..18719] float[8]     : top1_logit
    // ========================================================================
    __aicore__ __attribute__((noinline)) void ExportLmTop16(uint32_t rows) {
        LocalTensor<int32_t> ids = workUb.Get<int32_t>();
        for (uint32_t t = 0; t < 8u; ++t) {
            uint32_t base = 2048u + (t / 4u) * 128u + (t % 4u) * 16u;
            float scale = t < rows ? metaF.GetValue(3008u + t * 8u) : 0.0f;
            for (uint32_t k = 0; k < 16u; ++k) {
                int32_t id = t < rows ? static_cast<int32_t>(metaF.GetValue(base + 64u + k)) : -1;
                float v = t < rows ? metaF.GetValue(base + k) * scale : -1e30f;
                ids.SetValue(t * 16u + k, id);
                workF.SetValue(128u + t * 16u + k, v);
                if (k == 0u) {
                    ids.SetValue(256u + t, id);
                    workF.SetValue(264u + t, v);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gY[18448u], workF[0], 272u);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_FusedLmTop16_Dual8(
            uint64_t lmByteOff, uint32_t xBase, uint32_t K_draft) {
        XraySwitch(XRAY_DRAFT_LM_GEMM);
        int64_t tlm0 = GetSystemCycle();
        int64_t lmTop16Cyc = 0;
        aL0ValidTag = 0u;
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, PACK_CHUNK = 135168u;
        uint32_t pending = 0u;
        float    pendingFirst = 0.0f;
        __ubuf__ float* pendingTiles = nullptr;
        constexpr uint32_t RING_N = 5u, K_SPANS = 4u, N_TILES = LM_TILES;
        constexpr uint32_t TOTAL_SPANS = N_TILES * K_SPANS;   // 3,880
        constexpr uint32_t TOTAL_CHUNKS = TOTAL_SPANS >> 1u;  // 1,940
        constexpr uint32_t A_SUB0_L1 = 675840u;               // 5 * 135168 = 675,840 (+32KiB = 708,608)
        constexpr uint32_t A_SUB1_L1 = 708608u;               // +32KiB = 741,376 <= 800 KiB!
        constexpr uint32_t C_ELEMS = M * N_TILE;              // 4,096
        constexpr uint32_t OUT_ELEMS = 4096u;
        constexpr uint32_t SM_STRIDE = 1024u;

        const uint32_t S0 = 4u;
        const uint32_t S1 = K_draft - 4u; // 1..3
        const uint16_t mFix0 = 16u;
        const uint16_t mFix1 = static_cast<uint16_t>(4u * S1);
        GM_ADDR gWBase = lm_bank_gm + lmByteOff;

        LocalTensor<float> tiles = smUb.Get<float>()[1024];

        EnsureFbuf(512u);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        // 1) Batched 0-V_S activation quant for SUB0 (4 tok) & SUB1 (S1 tok) overlapped with W0..W2 prefetch!
        LocalTensor<half>   qH  = smUb.Get<half>()[0];
        LocalTensor<int8_t> qI8 = smUb.Get<int8_t>()[16384];
        LocalTensor<int8_t> zI8 = metaUb.Get<int8_t>()[0];
        Duplicate(metaF[0], 0.0f, 2048);
        DataCopy(workF[0], gSt[xBase], S0 * 2048u);
        SetFlag<HardEvent::MTE2_V>(0);

        for (uint32_t p = 0u; p < (RING_N - 1u); ++p) {
            CopyGmToL1_W4(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));

        SetFlag<HardEvent::V_MTE3>(2);
        WaitFlag<HardEvent::V_MTE3>(2);
        for (uint32_t s = 0u; s < 4u; ++s) {
            UploadPanel(bL1[A_SUB0_L1 + s * 8192u], zI8, 256u);
            UploadPanel(bL1[A_SUB1_L1 + s * 8192u], zI8, 256u);
        }
        PipeBarrier<PIPE_MTE3>();

        WaitFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfQuantSymPerTok2048_F32(
            reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(metaF[3008].GetPhyAddr()),
            S0);
#endif
        PipeBarrier<PIPE_V>();
        Cast(qH[0], workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(S0 * 2048u));
        SetFlag<HardEvent::V_MTE2>(0);
        PipeBarrier<PIPE_V>();
        Cast(qI8[0], qH[0], RoundMode::CAST_RINT, static_cast<int32_t>(S0 * 2048u));
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(workF[0], gSt[xBase + S0 * 2048u], S1 * 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        SetFlag<HardEvent::V_MTE3>(2);
        WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        for (uint32_t lt = 0u; lt < S0; ++lt) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                for (uint32_t g = 0u; g < 4u; ++g) {
                    copy_ubuf_to_cbuf(
                        reinterpret_cast<__cbuf__ void*>(bL1[A_SUB0_L1 + s * 8192u + g * 2048u + (lt * 4u + g) * 32u].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ void*>(qI8[lt * 2048u + s * 512u + g * 128u].GetPhyAddr()),
                        0, 4, 1, 0, 15);
                }
            }
        }
#endif
        SetFlag<HardEvent::MTE3_V>(2);
        WaitFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfQuantSymPerTok2048_F32(
            reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(metaF[3008u + S0 * 8u].GetPhyAddr()),
            S1);
#endif
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(2);
        Cast(qH[0], workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(S1 * 2048u));
        PipeBarrier<PIPE_V>();
        Cast(qI8[0], qH[0], RoundMode::CAST_RINT, static_cast<int32_t>(S1 * 2048u));
        Duplicate(metaF[2048], -1e30f, 64);
        Duplicate(metaF[2112], -1.0f, 64);
        Duplicate(metaF[2176], -1e30f, 64);
        Duplicate(metaF[2240], -1.0f, 64);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfLmInitColTable(reinterpret_cast<__ubuf__ float*>(metaF.GetPhyAddr()));
#endif
        SetFlag<HardEvent::V_MTE3>(2);
        WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        for (uint32_t lt = 0u; lt < S1; ++lt) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                for (uint32_t g = 0u; g < 4u; ++g) {
                    copy_ubuf_to_cbuf(
                        reinterpret_cast<__cbuf__ void*>(bL1[A_SUB1_L1 + s * 8192u + g * 2048u + (lt * 4u + g) * 32u].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ void*>(qI8[lt * 2048u + s * 512u + g * 128u].GetPhyAddr()),
                        0, 4, 1, 0, 15);
                }
            }
        }
#endif
        SetFlag<HardEvent::MTE3_MTE1>(2);
        WaitFlag<HardEvent::MTE3_MTE1>(2);

        {
            LoadData2DParams lpA{};
            lpA.startIndex = 0; lpA.repeatTimes = 64u; lpA.srcStride = 1; lpA.dstGap = 0; lpA.ifTranspose = false;
            LoadData(aL0[0],      bL1[A_SUB0_L1], lpA);
            LoadData(aL0[32768u], bL1[A_SUB1_L1], lpA);
            SetFlag<HardEvent::MTE1_M>(2);
            WaitFlag<HardEvent::MTE1_M>(2);
        }

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);

#define DRAIN_LM_SUB0(CUR_SPAN) do { \
    uint32_t _spIdx = (CUR_SPAN); uint32_t _spPP = _spIdx & 1u; \
    uint32_t _sp = _spIdx & 3u;   uint32_t _nt = _spIdx >> 2u; \
    uint8_t  _se = static_cast<uint8_t>(2u + _spPP); \
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); \
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); \
    FixL0cToUb_Direct(partialH[0], cL0[0], mFix0); \
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); \
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); \
    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0); \
    SetFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    { \
        auto _p = reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr()); \
        auto _s = reinterpret_cast<__ubuf__ half*>(smH[_spPP * SM_STRIDE].GetPhyAddr()); \
        auto _o = LmBuf(_nt, 0u) + LmSlot(_nt, 0u) * N_TILE; \
        if (_sp == 0u)      VfLmSpanReduce_F16<0u>(_p, _s, _o, S0); \
        else if (_sp < 3u)  VfLmSpanReduce_F16<1u>(_p, _s, _o, S0); \
        else                VfLmSpanReduce_F16<2u>(_p, _s, _o, S0); \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); \
    if (_sp == 3u) MergeLmTiles(_nt, S0, 0u, pending, pendingFirst, pendingTiles, lmTop16Cyc); \
} while (0)

#define DRAIN_LM_SUB1(PREV_SPAN, LOAD_OPS) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _spPP = _spIdx & 1u; \
    uint32_t _sp = _spIdx & 3u;    uint32_t _nt = _spIdx >> 2u; \
    uint8_t  _se = static_cast<uint8_t>(2u + _spPP); \
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); \
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1); \
    FixL0cToUb_Direct(partialH[OUT_ELEMS], cL0[C_ELEMS], mFix1); \
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1); \
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); \
    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1); \
    SetFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::V_MTE1>(7); \
    { LOAD_OPS; } \
    { \
        auto _p = reinterpret_cast<__ubuf__ half*>(partialH[OUT_ELEMS].GetPhyAddr()); \
        auto _s = reinterpret_cast<__ubuf__ half*>(smH[_spPP * SM_STRIDE].GetPhyAddr()); \
        auto _o = LmBuf(_nt, 1u) + LmSlot(_nt, 1u) * N_TILE; \
        if (_sp == 0u)      VfLmSpanReduce_F16<0u>(_p, _s, _o, S1); \
        else if (_sp < 3u)  VfLmSpanReduce_F16<1u>(_p, _s, _o, S1); \
        else                VfLmSpanReduce_F16<2u>(_p, _s, _o, S1); \
    } \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1); \
    if (_sp == 3u) MergeLmTiles(_nt, S1, 1u, pending, pendingFirst, pendingTiles, lmTop16Cyc); \
} while (0)

        for (uint32_t ch = 0u; ch < TOTAL_CHUNKS; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < TOTAL_CHUNKS) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_W4(bL1[l1pf * PACK_CHUNK], gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t sp_loc  = spanIdx & 3u;
                uint32_t spPP    = spanIdx & 1u;
                uint8_t  sEvt    = static_cast<uint8_t>(2u + spPP);
#define LM_LOAD_SPAN_OPS() do { \
                WaitFlag<HardEvent::V_MTE1>(sEvt); \
                CopyL1ToUb_Fast(smH[spPP * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) >> 1u], 64u); \
                SetFlag<HardEvent::MTE1_V>(sEvt); \
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]); \
                SetFlag<HardEvent::MTE1_M>(0); \
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]); \
                SetFlag<HardEvent::MTE1_M>(1); \
            } while (0)
                if (spanIdx > 0u) {
                    DRAIN_LM_SUB1(spanIdx - 1u, LM_LOAD_SPAN_OPS());
                } else {
                    LM_LOAD_SPAN_OPS();
                }
#undef LM_LOAD_SPAN_OPS
                uint64_t a0Base = static_cast<uint64_t>(sp_loc) * 8192ULL;
                uint64_t a1Base = 32768ULL + static_cast<uint64_t>(sp_loc) * 8192ULL;
                WaitFlag<HardEvent::FIX_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a0Base),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a0Base + 4096ULL),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::FIX_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a1Base),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a1Base + 4096ULL),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(1);
                DRAIN_LM_SUB0(spanIdx);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DRAIN_LM_SUB1(TOTAL_SPANS - 1u, (void)0);
#undef DRAIN_LM_SUB0
#undef DRAIN_LM_SUB1

        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t _e = 0u; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        PipeBarrier<PIPE_ALL>();

        int64_t tExp0 = GetSystemCycle();
        ExportLmTop16(K_draft);
        lmTop16Cyc += (GetSystemCycle() - tExp0);
        pmu[6] += GetSystemCycle() - tlm0;
        XraySwitch(XRAY_FFN_SILU_NORM);
        xray[XRAY_DRAFT_LM_GEMM]  -= lmTop16Cyc;
        xray[XRAY_DRAFT_LM_TOP16] += lmTop16Cyc;
    }

    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_FusedLmTop16_Sub4(
            uint64_t lmByteOff, uint32_t xBase, uint32_t K_draft) {
        XraySwitch(XRAY_DRAFT_LM_GEMM);
        int64_t tlm0 = GetSystemCycle();
        int64_t lmTop16Cyc = 0;
        aL0ValidTag = 0u;
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, PACK_CHUNK = 135168u;
        uint32_t pending = 0u;
        float    pendingFirst = 0.0f;
        __ubuf__ float* pendingTiles = nullptr;
        constexpr uint32_t RING_N = 5u, K_SPANS = 4u, N_TILES = LM_TILES;
        constexpr uint32_t TOTAL_SPANS = N_TILES * K_SPANS;
        constexpr uint32_t TOTAL_CHUNKS = TOTAL_SPANS >> 1u;
        constexpr uint32_t A_SUB0_L1 = 675840u;
        constexpr uint32_t C_ELEMS = M * N_TILE;
        constexpr uint32_t OUT_ELEMS = 4096u;
        constexpr uint32_t SM_STRIDE = 1024u;

        const uint16_t mFix = static_cast<uint16_t>(4u * K_draft);
        GM_ADDR gWBase = lm_bank_gm + lmByteOff;

        LocalTensor<float> tiles = smUb.Get<float>()[1024];

        EnsureFbuf(512u);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        LocalTensor<half>   qH  = smUb.Get<half>()[0];
        LocalTensor<int8_t> qI8 = smUb.Get<int8_t>()[16384];
        LocalTensor<int8_t> zI8 = metaUb.Get<int8_t>()[0];
        Duplicate(metaF[0], 0.0f, 2048);
        DataCopy(workF[0], gSt[xBase], K_draft * 2048u);
        SetFlag<HardEvent::MTE2_V>(0);

        for (uint32_t p = 0u; p < (RING_N - 1u); ++p) {
            CopyGmToL1_W4(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));

        SetFlag<HardEvent::V_MTE3>(2);
        WaitFlag<HardEvent::V_MTE3>(2);
        for (uint32_t s = 0u; s < 4u; ++s) {
            UploadPanel(bL1[A_SUB0_L1 + s * 8192u], zI8, 256u);
        }
        PipeBarrier<PIPE_MTE3>();

        WaitFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfQuantSymPerTok2048_F32(
            reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(metaF[3008].GetPhyAddr()),
            K_draft);
#endif
        PipeBarrier<PIPE_V>();
        Cast(qH[0], workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(K_draft * 2048u));
        PipeBarrier<PIPE_V>();
        Cast(qI8[0], qH[0], RoundMode::CAST_RINT, static_cast<int32_t>(K_draft * 2048u));
        Duplicate(metaF[2048], -1e30f, 64);
        Duplicate(metaF[2112], -1.0f, 64);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfLmInitColTable(reinterpret_cast<__ubuf__ float*>(metaF.GetPhyAddr()));
#endif
        SetFlag<HardEvent::V_MTE3>(2);
        WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        for (uint32_t t = 0u; t < K_draft; ++t) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                for (uint32_t g = 0u; g < 4u; ++g) {
                    copy_ubuf_to_cbuf(
                        reinterpret_cast<__cbuf__ void*>(bL1[A_SUB0_L1 + s * 8192u + g * 2048u + (t * 4u + g) * 32u].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ void*>(qI8[t * 2048u + s * 512u + g * 128u].GetPhyAddr()),
                        0, 4, 1, 0, 15);
                }
            }
        }
#endif
        SetFlag<HardEvent::MTE3_MTE1>(2);
        WaitFlag<HardEvent::MTE3_MTE1>(2);

        {
            LoadData2DParams lpA{};
            lpA.startIndex = 0; lpA.repeatTimes = 64u; lpA.srcStride = 1; lpA.dstGap = 0; lpA.ifTranspose = false;
            LoadData(aL0[0], bL1[A_SUB0_L1], lpA);
            SetFlag<HardEvent::MTE1_M>(2);
            WaitFlag<HardEvent::MTE1_M>(2);
        }

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);

#define DRAIN_LM_S4(PREV_SPAN, LOAD_OPS) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _pp = _spIdx & 1u; \
    uint32_t _sp = _spIdx & 3u;    uint32_t _nt = _spIdx >> 2u; \
    event_t  _ev = static_cast<event_t>(_pp); \
    uint8_t  _se = static_cast<uint8_t>(2u + _pp); \
    wait_flag(PIPE_M, PIPE_FIX, _ev); \
    wait_flag(PIPE_V, PIPE_FIX, _ev); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], mFix); \
    set_flag(PIPE_FIX, PIPE_M, _ev); \
    set_flag(PIPE_FIX, PIPE_V, _ev); \
    wait_flag(PIPE_FIX, PIPE_V, _ev); \
    SetFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::V_MTE1>(7); \
    { LOAD_OPS; } \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    { \
        auto _p = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
        auto _s = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
        auto _o = LmBuf(_nt, 0u) + LmSlot(_nt, 0u) * N_TILE; \
        if (_sp == 0u)      VfLmSpanReduce_F16<0u>(_p, _s, _o, K_draft); \
        else if (_sp < 3u)  VfLmSpanReduce_F16<1u>(_p, _s, _o, K_draft); \
        else                VfLmSpanReduce_F16<2u>(_p, _s, _o, K_draft); \
    } \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    set_flag(PIPE_V, PIPE_FIX, _ev); \
    if (_sp == 3u) MergeLmTiles(_nt, K_draft, 0u, pending, pendingFirst, pendingTiles, lmTop16Cyc); \
} while (0)

        for (uint32_t ch = 0u; ch < TOTAL_CHUNKS; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < TOTAL_CHUNKS) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_W4(bL1[l1pf * PACK_CHUNK], gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t sp_loc  = spanIdx & 3u;
                uint32_t spPP    = spanIdx & 1u;
                uint8_t  cEvt    = static_cast<uint8_t>(spPP);
                uint8_t  sEvt    = static_cast<uint8_t>(2u + spPP);
#define LM_S4_LOAD_OPS() do { \
                WaitFlag<HardEvent::V_MTE1>(sEvt); \
                CopyL1ToUb_Fast(smH[spPP * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) >> 1u], 64u); \
                SetFlag<HardEvent::MTE1_V>(sEvt); \
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]); \
                SetFlag<HardEvent::MTE1_M>(0); \
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]); \
                SetFlag<HardEvent::MTE1_M>(1); \
            } while (0)
                if (spanIdx > 0u) {
                    DRAIN_LM_S4(spanIdx - 1u, LM_S4_LOAD_OPS());
                } else {
                    LM_S4_LOAD_OPS();
                }
#undef LM_S4_LOAD_OPS
                uint64_t a0Base = static_cast<uint64_t>(sp_loc) * 8192ULL;
                WaitFlag<HardEvent::FIX_M>(cEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + spPP * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a0Base),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + spPP * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a0Base + 4096ULL),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(cEvt);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DRAIN_LM_S4(TOTAL_SPANS - 1u, (void)0);
#undef DRAIN_LM_S4

        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t _e = 0u; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        PipeBarrier<PIPE_ALL>();

        int64_t tExp0 = GetSystemCycle();
        ExportLmTop16(K_draft);
        lmTop16Cyc += (GetSystemCycle() - tExp0);
        pmu[6] += GetSystemCycle() - tlm0;
        XraySwitch(XRAY_FFN_SILU_NORM);
        xray[XRAY_DRAFT_LM_GEMM]  -= lmTop16Cyc;
        xray[XRAY_DRAFT_LM_TOP16] += lmTop16Cyc;
    }

    __aicore__ inline void RunFusedLmTop16(uint64_t lmByteOff, uint32_t xBase, uint32_t K_draft) {
        if (K_draft == 0u) return;
        if (K_draft > 7u) K_draft = 7u;
        if (K_draft > 4u) {
            GemvSymW4_B128_FusedLmTop16_Dual8(lmByteOff, xBase, K_draft);
        } else {
            GemvSymW4_B128_FusedLmTop16_Sub4(lmByteOff, xBase, K_draft);
        }
    }

    // ========================================================================
    // Context Ingestion: W8 fc.weight (FP32 acc!) + enc.output_norm -> 5L K/V -> state_kv
    // ========================================================================
