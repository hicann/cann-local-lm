    // Lossless t00574080 W3_G128_MTAIL S=2..8 BatchUnique GU + SwiGLU + Down
    //   Cross-Expert Continuous DirectUb PipeCracker (RING-4 12.8K GM->UB, g==1 Fix overlap,
    //   ZERO L1-ring port wall, ZERO per-expert PIPE_ALL, ZERO per-expert MTE2 drain, In-UB Accumulators!)
    __aicore__ __attribute__((noinline)) void GemvW3G128_BatchUnique_GUDown(uint32_t eb, uint32_t expBaseOff, uint32_t expStride, uint32_t expDnOff, uint32_t nUniq, uint32_t S, bool initFromBlk, bool reuse_router_q8 = false, const float* reuseSc = nullptr) {
        if (nUniq == 0u) return;
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t C_ELEMS   = M * N_TILE;
        constexpr uint32_t W3_GRP_B  = 12800u;   // 12,288B W3 + 512B inline S
        constexpr uint32_t W3_SPAN_B = 51200u;   // 4 x 12,800B
        constexpr uint32_t W3_MT_OFF = 1228800u; // 819,200 GU + 409,600 Down

        // L1 Map (bL1 = 860,160 B; ONLY 273 KiB used -> ZERO L1 port wall!)
        constexpr uint32_t W3_S4_L1       = 0u;      // 2 x 65,536 = 131,072 B (unpacked s4 ping-pong)
        constexpr uint32_t W3_MT_L1       = 131072u; // 2 x 32,768 =  65,536 B (M_Gate/Up 32K or M_Down 16K ping-pong)
        constexpr uint32_t W3_OUT_HI_L1   = 196608u; // 8 x  8,192 =  65,536 B (Down FP32 for tokens t>=3)
        constexpr uint32_t W3_GSUM_IN_L1  = 262144u; // 512 B ([16,16] FP16 gsum16_in)
        constexpr uint32_t W3_PEAK_L1     = 262656u; // 64 x 32  =   2,048 B (raw maxima, ZERO packing!)
        constexpr uint32_t W3_GSUM_ACT_L1 = 264704u; // 64 x 128 =   8,192 B (raw 4x32B fTmp, ZERO packing!)
        constexpr uint32_t X_Q8_RAW_L1    = 819200u; // 16,384 B (fixed for reuse_router_q8!)

        // UB Map — GU (strictly < 122,880 B; cmdHdr..ropeSin at [125,952..126,591]; w3SOff at 122880/126720/128768)
        constexpr uint32_t GU_RING_UB  = 0u;      // 4 x 12,800 = 51,200 B (ALWAYS LIVE across M_Gate/Up + SwiGLU!)
        constexpr uint32_t GU_WK_UB    = 51200u;  // 2 x 16,384 = 32,768 B (unpack ping-pong; dead during M_Gate/Up+SwiGLU)
        constexpr uint32_t GU_MCORR_UB = 51200u;  // <=8 x 2,048 = 16,384 B (1x1024 FP16 MTAIL corr; [51200..67584), ML-fenced!)
        // The second unpack tile retires at the same MTE3 fence as the first.
        // It can hold the next expert's compact Q8 rows without waiting for GU_GU_UB.
        constexpr uint32_t GU_NEXT_UB  = GU_WK_UB + 16384u;
        constexpr uint32_t GU_PART0_UB = 83968u;  // 8,192 B (2xK256 G0,G1 FixL0cToUb_Direct; dead during SwiGLU!)
        constexpr uint32_t GU_PART1_UB = 92160u;  // 8,192 B (2xK256 G2,G3 FixL0cToUb_Direct, contiguous +4096 half; dead during SwiGLU!)
        constexpr uint32_t SW_OUT_UB   = 83968u;  // <=4 x 2,048 =  8,192 B (per-4-tok slice SwiGLU output)
        constexpr uint32_t SW_MAX_UB   = 92160u;  // <=4 x    32 =    128 B (per-4-tok slice maxima -> W3_PEAK_L1)
        constexpr uint32_t SW_QH_UB    = 92416u;  // <=4 x 1,024 =  4,096 B (qSwH / gH)
        constexpr uint32_t SW_QU_UB    = 83968u;  // <=4 x   512 =  2,048 B (qSwU, reuses dead SW_OUT_UB)
        constexpr uint32_t GU_GU_UB    = 100352u; // 4 x 4,096  = 16,384 B (ALL 4 GU N-tiles x 8 tok resident! ends at 116,736 < 122,880!)

        constexpr uint32_t SW_FTMP_UB  = GU_GU_UB + 16384u; // 16 x 32 B gsum scratch
        static_assert(GU_NEXT_UB + 8u * 2048u == GU_PART0_UB && SW_FTMP_UB + 512u <= 122880u,
                      "GU lookahead overlaps SwiGLU or scale slots");

        // UB Map — Down (DN_RING_UB == GU_RING_UB == 0 -> ZERO-DRAIN GU->Down Bridge!)
        constexpr uint32_t DN_RING_UB   = 0u;      // 4 x 12,800 = 51,200 B (hot from GU sp=15!)
        constexpr uint32_t DN_WK_UB     = 51200u;  // 2 x 16,384 = 32,768 B (unpack ping-pong)
        constexpr uint32_t DN_OUT_UB    = 83968u;  // 3 x 8,192  = 24,576 B (tokens t=0,1,2 resident! == hF[512]!)
        constexpr uint32_t DN_PART_UB   = 108544u; // 8,192 B (FixL0cToUb_Direct)
        constexpr uint32_t DN_M_UB      = 116736u; // 2,048 B (M_Down [4,256] FP16)
        constexpr uint32_t DN_ACC_UB    = 118784u; // 2,048 B (4 x 256 FP16 S*P group drain)
        // Heavy: keep all three resident outputs. Use [116736,120832) for 8 accumulators,
        // then load M_Down into the retired FIX tile after both K256 drains.
        constexpr uint32_t DN_PAIR_ACC  = DN_M_UB;
        static_assert(DN_PAIR_ACC + 8u * 512u == 120832u, "Down accumulators overlap qDn");
        constexpr uint32_t DN_QDN_UB    = 120832u; // 2,048 B (4-tok qDn staging; ends at 122,880!)
        constexpr uint32_t DN_OUT_HI0   = 120832u; // 1,024 B (t>=3 ping-pong slot 0; disjoint in time from Step B2!)
        constexpr uint32_t DN_OUT_HI1   = 121856u; // 1,024 B (t>=3 ping-pong slot 1; ends at 122,880!)

        const uint32_t TOTAL_DN_SP = nUniq * 8u;

#define W3PC_EXP_GM(U) (banks[eb] + static_cast<uint64_t>(expBaseOff) + static_cast<uint64_t>(bUniqE[(U)]) * expStride)

        // 0) Setup aL1 zero, X_Q8_RAW_L1 (if not reused), and [16,16] FP16 gsum16_in -> bL1[W3_GSUM_IN_L1]
        PipeBarrier<PIPE_ALL>();
        LoadFbufOnce(sDiv512);
        // Prefetch M_Gate/Up[0,1] immediately into W3_MT_L1 while setting up aL1 & gsum16_in!
        CopyGmToL1_Fast(bL1[W3_MT_L1], W3PC_EXP_GM(0u) + W3_MT_OFF, 32768u);
        SetFlag<HardEvent::MTE2_MTE1>(5);
        if (nUniq > 1u) {
            CopyGmToL1_Fast(bL1[W3_MT_L1 + 32768u], W3PC_EXP_GM(1u) + W3_MT_OFF, 32768u);
            SetFlag<HardEvent::MTE2_MTE1>(6);
        } else {
            SetFlag<HardEvent::MTE1_MTE2>(6);
        }

        float bSc[8];
        {
            LocalTensor<int8_t> zU = rawUb[0].ReinterpretCast<int8_t>();
            Duplicate(zU, static_cast<int8_t>(0), 8192);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            for (uint32_t s = 0u; s < 8u; ++s) {
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u].GetPhyAddr()),
                                  w3Ub8(0u), 0, 1u, 256u, 0u, 0u);
            }
#endif
            PipeBarrier<PIPE_MTE3>();
            SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
        }
        if (reuse_router_q8 && reuseSc != nullptr) {
            for (uint32_t t = 0u; t < S; ++t) bSc[t] = reuseSc[t];
        } else {
            for (uint32_t t = 0u; t < S; ++t) {
                CopyL1ToUb_Fast(rawUb[16384].ReinterpretCast<float>(), bLoL1[t * 8192u], 256u);
                SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                LocalTensor<float> xF  = rawUb[16384].ReinterpretCast<float>();
                LocalTensor<float> xAb = rawUb[24576].ReinterpretCast<float>();
                Abs(xAb, xF, 2048);
                PipeBarrier<PIPE_V>();
                ReduceMax(rawUb[32768].ReinterpretCast<float>(), xAb, rawUb[36864].ReinterpretCast<float>(), 2048, false);
                PipeBarrier<PIPE_ALL>();
                float mx = rawUb[32768].ReinterpretCast<float>().GetValue(0); if (mx < 1e-6f) mx = 1e-6f;
                bSc[t] = mx / 127.0f;
                Muls(xF, xF, 1.0f / bSc[t], 2048);
                PipeBarrier<PIPE_V>();
                Cast(rawUb[24576].ReinterpretCast<half>(), xF, RoundMode::CAST_RINT, 2048);
                PipeBarrier<PIPE_V>();
                Cast(rawUb[0].ReinterpretCast<int8_t>(), rawUb[24576].ReinterpretCast<half>(), RoundMode::CAST_RINT, 2048);
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[X_Q8_RAW_L1 + t * 2048u].GetPhyAddr()),
                                  w3Ub8(0u), 0, 1, 64u, 0, 0);
#endif
                SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
        CopyL1ToUb_Fast(workUb.Get<int8_t>()[16384], bL1[X_Q8_RAW_L1], static_cast<uint16_t>(S * 64u));
        SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);

        // Compute [16, 16] FP16 gsum16_in for ALL S tokens -> bL1[W3_GSUM_IN_L1] (1 PIPE_ALL total!)
        Duplicate(rawUb[24576].ReinterpretCast<half>(), static_cast<half>(0.0f), 256);
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0u; t < S; ++t) {
            LocalTensor<int8_t> qRow = workUb.Get<int8_t>()[16384u + t * 2048u];
            LocalTensor<half>   gH   = rawUb[0].ReinterpretCast<half>();
            LocalTensor<float>  gF   = rawUb[4096].ReinterpretCast<float>();
            Cast(gH, qRow, RoundMode::CAST_NONE, 2048);
            PipeBarrier<PIPE_V>();
            Cast(gF, gH, RoundMode::CAST_NONE, 2048);
            PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            {
                __ubuf__ float* fIn  = w3UbF(4096u);
                __ubuf__ float* fTmp = w3UbF(12288u + t * 512u);
                __VEC_SCOPE__ {
                    uint32_t c64 = 64u, c1 = 1u;
                    Reg::MaskReg m64 = Reg::UpdateMask<float>(c64), m1 = Reg::UpdateMask<float>(c1);
                    Reg::RegTensor<float> v0, v1, sm;
                    #pragma nounroll
                    for (uint16_t g = 0u; g < 16u; ++g) {
                        uint32_t go = static_cast<uint32_t>(g) * 128u;
                        Reg::LoadAlign(v0, fIn + go);
                        Reg::LoadAlign(v1, fIn + go + 64u);
                        Reg::Add(v0, v0, v1, m64);
                        Reg::Reduce<Reg::ReduceType::SUM>(sm, v0, m64);
                        Reg::Muls(sm, sm, 0.0625f, m1);
                        Reg::StoreAlign(fTmp + static_cast<uint32_t>(g) * 8u, sm, m1);
                    }
                }
            }
#endif
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        {
            LocalTensor<float> tf = rawUb[12288].ReinterpretCast<float>();
            LocalTensor<float> pf = rawUb[16384].ReinterpretCast<float>();
            for (uint32_t t = 0u; t < S; ++t) {
                for (uint32_t g = 0u; g < 16u; ++g) pf.SetValue(t * 16u + g, tf.GetValue(t * 128u + g * 8u));
            }
        }
        PipeBarrier<PIPE_ALL>();
        Cast(rawUb[24576].ReinterpretCast<half>(), rawUb[16384].ReinterpretCast<float>(), RoundMode::CAST_RINT, static_cast<int32_t>(S * 16u));
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_GSUM_IN_L1].GetPhyAddr()),
                          w3Ub8(24576u), 0, 1, 16u, 0, 0);
        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
        SetFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(0);

        uint32_t actT[8], nxtActT[8];
        uint32_t nAct = 0u, nGrps = 1u, nxtNAct = 0u, nxtNGrps = 1u;
        uint32_t pairCursor = 0u;

        // Stage expert 0 into aL0[0..32767] using 2xK256 layout (ALL T=1..8 fit in M=16, 32 KiB aL0!)
        for (uint32_t t = 0u; t < S; ++t) if (bUniqMask[0] & (1u << t)) actT[nAct++] = t;
        nGrps = (nAct + 3u) >> 2u;
        {
            LocalTensor<int8_t> raw = workUb.Get<int8_t>()[16384];
            for (uint32_t i = 0u; i < nAct; ++i) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        uint32_t dst = s * 8192u + (g >> 1u) * 4096u + (g & 1u) * 2080u + i * 64u;
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[dst].GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ void*>(raw[actT[i] * 2048u + s * 512u + g * 128u].GetPhyAddr()),
                                          0, 4, 1, 0, 15);
                    }
                }
            }
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpA64{}; lpA64.repeatTimes = 64u; lpA64.srcStride = 1;
            LoadData(aL0[0], aL1[0], lpA64);
            SetFlag<HardEvent::MTE1_M>(2);
        }
        SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);

        GM_ADDR exp0Gm = W3PC_EXP_GM(0u);
        for (uint32_t g = 0u; g < 4u; ++g) {
            copy_gm_to_ubuf(w3Ub8(GU_RING_UB + g * W3_GRP_B), exp0Gm + static_cast<uint64_t>(g) * W3_GRP_B, 0, 1, 400u, 0, 0);
            SetFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(g));
        }

        // Persistent PipeCracker event pre-sets (ZERO per-expert drain/re-init!)
        SetFlag<HardEvent::MTE1_MTE3>(0); SetFlag<HardEvent::MTE1_MTE3>(1);
        SetFlag<HardEvent::MTE3_V>(2);    SetFlag<HardEvent::MTE3_V>(3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        const uint32_t TOTAL_GU_SP = nUniq * 16u;
        // Stage D13 (NF4/MO6/MW8): Pre-unpack expert 0 spans 0 & 1 into W3_S4_L1[0..1] BEFORE expert loop,
        // then every expert u overlaps expert u+1 spans 0 & 1 during u's sp=16..17 drain window!
        for (uint32_t preSp = 0u; preSp < 2u; ++preSp) {
            const uint32_t sOffPre = w3SOff(preSp);
            const uint32_t s4Pre   = W3_S4_L1 + preSp * 65536u;
            const GM_ADDR  refill  = exp0Gm + static_cast<uint64_t>(preSp + 1u) * W3_SPAN_B;
            w3WaitEv3<HardEvent::MTE1_MTE3>(preSp);
            #pragma unroll 4
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t gPP  = g & 1u;
                const uint8_t  slot = static_cast<uint8_t>(g);
                const uint8_t  vEvt = static_cast<uint8_t>(2u + gPP);
                WaitFlag<HardEvent::MTE2_V>(slot);
                WaitFlag<HardEvent::MTE3_V>(vEvt);
                VfUnpackW3_16K_S(w3Ub8(GU_WK_UB + gPP * 16384u),
                                 w3Ub8(GU_RING_UB + g * W3_GRP_B),
                                 w3UbH(sOffPre + g * 512u));
                SetFlag<HardEvent::V_MTE2>(slot); WaitFlag<HardEvent::V_MTE2>(slot);
                copy_gm_to_ubuf(w3Ub8(GU_RING_UB + g * W3_GRP_B), refill + static_cast<uint64_t>(g) * W3_GRP_B, 0, 1, 400u, 0, 0);
                SetFlag<HardEvent::MTE2_V>(slot);
                SetFlag<HardEvent::V_MTE3>(vEvt); WaitFlag<HardEvent::V_MTE3>(vEvt);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Pre + g * 16384u].GetPhyAddr()),
                                  w3Ub8(GU_WK_UB + gPP * 16384u), 0, 1, 512u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(vEvt);
            }
            w3SetEv3<HardEvent::MTE3_MTE1>(preSp);
        }

        // 1) Cross-Expert Continuous DirectUb PipeCracker GU (Stage D25: 2xK256 layout -> ALL T=1..8 single M=16,
        //    immediate MAD-0 M_FIX split, 32 KiB aL0, unconditional sameA early-Cube for T=1..8!)
        bool cube0Ready = false;
        for (uint32_t u = 0u; u < nUniq; ++u) {
            if (u > 0u) {
                nAct  = nxtNAct;
                nGrps = nxtNGrps;
                for (uint32_t i = 0u; i < nAct; ++i) actT[i] = nxtActT[i];
            }
            const uint32_t expBaseSp = u * 16u;
            const uint8_t  mtEv      = static_cast<uint8_t>(5u + (u & 1u));
            const uint32_t mtOff     = W3_MT_L1 + (u & 1u) * 32768u;
            const uint16_t mFixGu    = (S <= 4u) ? 4u : 8u;
            const bool     sameA     = (u + 1u < nUniq) && (bUniqMask[u + 1u] == bUniqMask[u]);

            // Launch Cube(u, sp=0) immediately from pre-unpacked W3_S4_L1[0] (unless already launched behind u-1 SwiGLU!)
            if (!cube0Ready) {
                WaitFlag<HardEvent::MTE1_M>(2);
                w3WaitEv3<HardEvent::MTE3_MTE1>(0u);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                LoadL1ToL0B_32K(bL0[0],       bL1[W3_S4_L1]);          SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[W3_S4_L1 + 32768u]); w3SetEv3<HardEvent::MTE1_MTE3>(0u); SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_M>(0);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr()),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(1);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + 4096u,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + 4096u),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
            } else {
                cube0Ready = false;
            }

#define W3PC_GU_STEP(SP_EXPR, SP_PP, PREV_PP, P_EV, P_EV2, PREV_EV, PREV_EV2, IS_ODD) do { \
                const uint32_t _sp     = (SP_EXPR); \
                constexpr uint32_t _s4Span = W3_S4_L1 + (SP_PP) * 65536u; \
                constexpr uint32_t _prevS4 = W3_S4_L1 + (PREV_PP) * 65536u; \
                const uint32_t _guSp   = expBaseSp + _sp; \
                /* Step A: Launch Fix0 (G0,G1 immediately on MAD-0 ready!) + Fix1 (G2,G3 on MAD-1 ready!) */ \
                wait_flag(PIPE_M, PIPE_FIX, P_EV); \
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); \
                FixL0cToUb_Direct(rawUb[GU_PART0_UB].ReinterpretCast<half>(), cL0[(SP_PP) * 8192u], static_cast<uint16_t>(2u * nAct)); \
                set_flag(PIPE_FIX, PIPE_V, P_EV); \
                wait_flag(PIPE_M, PIPE_FIX, P_EV2); \
                FixL0cToUb_Direct(rawUb[GU_PART1_UB].ReinterpretCast<half>(), cL0[(SP_PP) * 8192u + 4096u], static_cast<uint16_t>(2u * nAct)); \
                set_flag(PIPE_FIX, PIPE_M, P_EV); \
                set_flag(PIPE_FIX, PIPE_V, P_EV2); \
                /* Step B: DirectUb PipeCracker Unpack(_guSp) + refill(_guSp+1); sp=16..17 pre-unpacks u+1 sp=0..1! */ \
                if (_guSp < TOTAL_GU_SP) { \
                    const uint32_t _sOffSp = w3SOff(_guSp % 3u); \
                    const uint32_t _nGuSp  = _guSp + 1u; \
                    const GM_ADDR  _refill = (_nGuSp < TOTAL_GU_SP) \
                        ? (W3PC_EXP_GM(_nGuSp >> 4u) + static_cast<uint64_t>(_nGuSp & 15u) * W3_SPAN_B) \
                        : (W3PC_EXP_GM(0u) + expDnOff); \
                    w3WaitEv3<HardEvent::MTE1_MTE3>(SP_PP); \
                    for (uint32_t _g = 0u; _g < 4u; ++_g) { \
                        const uint32_t _gPP  = _g & 1u; \
                        const uint8_t  _slot = static_cast<uint8_t>(_g); \
                        const uint8_t  _vEvt = static_cast<uint8_t>(2u + _gPP); \
                        WaitFlag<HardEvent::MTE2_V>(_slot); \
                        WaitFlag<HardEvent::MTE3_V>(_vEvt); \
                        VfUnpackW3_16K_S(w3Ub8(GU_WK_UB + _gPP * 16384u), \
                                         w3Ub8(GU_RING_UB + _g * W3_GRP_B), \
                                         w3UbH(_sOffSp + _g * 512u)); \
                        SetFlag<HardEvent::V_MTE2>(_slot); WaitFlag<HardEvent::V_MTE2>(_slot); \
                        copy_gm_to_ubuf(w3Ub8(GU_RING_UB + _g * W3_GRP_B), _refill + static_cast<uint64_t>(_g) * W3_GRP_B, 0, 1, 400u, 0, 0); \
                        SetFlag<HardEvent::MTE2_V>(_slot); \
                        SetFlag<HardEvent::V_MTE3>(_vEvt); WaitFlag<HardEvent::V_MTE3>(_vEvt); \
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[_s4Span + _g * 16384u].GetPhyAddr()), \
                                          w3Ub8(GU_WK_UB + _gPP * 16384u), 0, 1, 512u, 0, 0); \
                        SetFlag<HardEvent::MTE3_V>(_vEvt); \
                        if (_g == 1u) { \
                            wait_flag(PIPE_FIX, PIPE_V, P_EV); \
                            wait_flag(PIPE_FIX, PIPE_V, P_EV2); \
                            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
                        } \
                    } \
                    w3SetEv3<HardEvent::MTE3_MTE1>(SP_PP); \
                } else { \
                    wait_flag(PIPE_FIX, PIPE_V, P_EV); \
                    wait_flag(PIPE_FIX, PIPE_V, P_EV2); \
                    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
                } \
                /* Step C: Cube(u, _sp - 1) 2xK256; on _sp == 17 launch M_Gate/M_Up Mmad using caH[32256] */ \
                if (!(IS_ODD) || _sp <= 16u) { \
                    const uint32_t _aSpan = (_sp - 1u) & 3u; \
                    w3WaitEv3<HardEvent::MTE3_MTE1>(PREV_PP); \
                    wait_flag(PIPE_FIX, PIPE_M, PREV_EV); \
                    LoadL1ToL0B_32K(bL0[0],       bL1[_prevS4]);          SetFlag<HardEvent::MTE1_M>(0); \
                    LoadL1ToL0B_32K(bL0[B_BYTES], bL1[_prevS4 + 32768u]); w3SetEv3<HardEvent::MTE1_MTE3>(PREV_PP); SetFlag<HardEvent::MTE1_M>(1); \
                    WaitFlag<HardEvent::MTE1_M>(0); \
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + (PREV_PP) * 8192u, \
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + _aSpan * 8192u), \
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()), \
                             0, M, K_BURST, N_TILE, 0, false, false, true); \
                    set_flag(PIPE_M, PIPE_FIX, PREV_EV); \
                    WaitFlag<HardEvent::MTE1_M>(1); \
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + (PREV_PP) * 8192u + 4096u, \
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + _aSpan * 8192u + 4096u), \
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES), \
                             0, M, K_BURST, N_TILE, 0, false, false, true); \
                    set_flag(PIPE_M, PIPE_FIX, PREV_EV2); \
                } else { \
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); \
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1); \
                    WaitFlag<HardEvent::MTE2_MTE1>(mtEv); \
                    auto caH = aBufL0.Get<half>(); \
                    auto cbH = bBufL0.Get<half>(); \
                    auto ccH = cBufL0.Get<half>(); \
                    constexpr uint32_t caOff = 32256u; \
                    LoadData2DParams lp1{};  lp1.srcStride  = 1; lp1.repeatTimes  = 1; \
                    LoadData2DParams lp32{}; lp32.srcStride = 1; lp32.repeatTimes = 32; \
                    MmadParams mmGu1024{}; mmGu1024.m = 16u; mmGu1024.k = 16u; mmGu1024.n = 1024u; mmGu1024.cmatrixInitVal = true; \
                    LoadData(caH[caOff], bL1Half[W3_GSUM_IN_L1 / 2u], lp1); \
                    LoadData(cbH[0], bL1Half[mtOff / 2u], lp32); \
                    SetFlag<HardEvent::MTE1_MTE2>(mtEv); WaitFlag<HardEvent::MTE1_MTE2>(mtEv); \
                    if (u + 2u < nUniq) { \
                        CopyGmToL1_Fast(bL1[mtOff], W3PC_EXP_GM(u + 2u) + W3_MT_OFF, 16384u); \
                    } \
                    LoadData(cbH[8192], bL1Half[(mtOff + 16384u) / 2u], lp32); \
                    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0); \
                    Mmad(ccH[0], caH[caOff], cbH[0], mmGu1024); \
                    SetFlag<HardEvent::M_FIX>(0); \
                    SetFlag<HardEvent::MTE1_MTE2>(mtEv); \
                    if (u + 2u < nUniq) { \
                        WaitFlag<HardEvent::MTE1_MTE2>(mtEv); \
                        CopyGmToL1_Fast(bL1[mtOff + 16384u], W3PC_EXP_GM(u + 2u) + W3_MT_OFF + 16384u, 16384u); \
                        SetFlag<HardEvent::MTE2_MTE1>(mtEv); \
                    } \
                } \
                /* Step D: PairDrain(u, _sp - 2) -> resident GU_GU_UB[nt2 * 4096] (ALL T=1..8 in one VF!) */ \
                { \
                    const uint32_t _sp2    = _sp - 2u, _ks2 = _sp2 & 3u, _nt2 = _sp2 >> 2u; \
                    const uint32_t _sOff2  = w3SOff((expBaseSp + _sp2) % 3u); \
                    const uint32_t _accOff = GU_GU_UB + _nt2 * 4096u; \
                    if (_ks2 == 0u) VfPairDrainW3_F16_Init(w3UbH(_accOff), w3UbH(GU_PART0_UB), w3UbH(_sOff2), nAct); \
                    else            VfPairDrainW3_F16_Acc (w3UbH(_accOff), w3UbH(GU_PART0_UB), w3UbH(_sOff2), nAct); \
                    PipeBarrier<PIPE_V>(); \
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); \
                } \
            } while (0)

            // 2x-unrolled with compile-time EVENT_ID0/1/2/3 (eliminates Bisheng SEL.b64 branch-bypass bug & runtime event mux)
            for (uint32_t sp = 2u; sp < 18u; sp += 2u) {
                W3PC_GU_STEP(sp,      0u, 1u, EVENT_ID0, EVENT_ID2, EVENT_ID1, EVENT_ID3, 0);
                W3PC_GU_STEP(sp + 1u, 1u, 0u, EVENT_ID1, EVENT_ID3, EVENT_ID0, EVENT_ID2, 1);
            }
#undef W3PC_GU_STEP

            // ML safety fence: guarantee last unpack MTE3 reads of GU_WK_UB ([51,200..83,967]) finish
            // strictly BEFORE M_Gate/M_Up FixL0cToUb_F16_N1024 writes GU_MCORR_UB ([51,200..67,583])!
            WaitFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(3);
            SetFlag<HardEvent::MTE3_V>(2);  SetFlag<HardEvent::MTE3_V>(3);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID4); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(0);
            FixL0cToUb_F16_N1024(w3UbH(GU_MCORR_UB), 0u, mFixGu);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

            // The MTAIL FIX->V->MTE1 fence above retires both unpack buffers.
            // Refresh only changed diagonal rows. MTAIL uses ca[64512..65024),
            // so even on mask transitions the next Cube can run during SwiGLU.
            if (u + 1u < nUniq) {
                if (sameA) {
                    nxtNAct = nAct;
                    nxtNGrps = nGrps;
                    for (uint32_t i = 0u; i < nAct; ++i) nxtActT[i] = actT[i];
                } else {
                    nxtNAct = 0u;
                    for (uint32_t t = 0u; t < S; ++t) if (bUniqMask[u + 1u] & (1u << t)) nxtActT[nxtNAct++] = t;
                    nxtNGrps = (nxtNAct + 3u) >> 2u;
                    for (uint32_t i = 0u; i < nxtNAct; ++i) {
                        if (i < nAct && actT[i] == nxtActT[i]) continue;
                        CopyL1ToUb_Fast(rawUb[GU_NEXT_UB + i * 2048u], bL1[X_Q8_RAW_L1 + nxtActT[i] * 2048u], 64u);
                    }
                    SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2);
                    for (uint32_t i = 0u; i < nxtNAct; ++i) {
                        if (i < nAct && actT[i] == nxtActT[i]) continue;
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            for (uint32_t g = 0u; g < 4u; ++g) {
                                uint32_t dst = s * 8192u + (g >> 1u) * 4096u + (g & 1u) * 2080u + i * 64u;
                                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[dst].GetPhyAddr()),
                                                  w3Ub8(GU_NEXT_UB + i * 2048u + s * 512u + g * 128u), 0, 4, 1, 0, 15);
                            }
                        }
                    }
                    SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
                    LoadData2DParams lpA64{}; lpA64.repeatTimes = 64u; lpA64.srcStride = 1;
                    LoadData(aL0[0], aL1[0], lpA64); // ordered before B0's MTE1_M(0)
                }
                w3WaitEv3<HardEvent::MTE3_MTE1>(0u);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                LoadL1ToL0B_32K(bL0[0],       bL1[W3_S4_L1]);          SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[W3_S4_L1 + 32768u]); w3SetEv3<HardEvent::MTE1_MTE3>(0u); SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_M>(0);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr()),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(1);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + 4096u,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + 4096u),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
                cube0Ready = true;
            }

            // Fused Merge+SwiGLU+AbsMax (dual-issued g0/g1) + Fused Scale+F16 (D24b 0-spill!) + INT8 -> bLoL1 + gsum16_act!
            for (uint32_t grp = 0u; grp < nGrps; ++grp) {
                const uint32_t gBase = grp * 4u;
                const uint32_t gCnt  = (gBase + 4u <= nAct) ? 4u : (nAct - gBase);
                const uint32_t gGrps = gCnt * 4u;
                for (uint32_t j = 0u; j < gCnt; ++j) {
                    const uint32_t i = gBase + j;
                    VfMergeSwiGluRow(w3UbH(GU_GU_UB + i * 512u),
                                     w3UbH(GU_MCORR_UB + actT[i] * 2048u),
                                     w3UbF(SW_OUT_UB + j * 2048u),
                                     w3UbF(SW_MAX_UB + j * 32u), bSc[actT[i]]);
                }
                PipeBarrier<PIPE_V>();
                VfExpertScaleCastF16(w3UbF(SW_OUT_UB), w3UbF(SW_MAX_UB), w3UbH(SW_QH_UB), static_cast<uint16_t>(gCnt));
                PipeBarrier<PIPE_V>();
                LocalTensor<half>   qSwH = rawUb[SW_QH_UB].ReinterpretCast<half>();
                LocalTensor<int8_t> qSwU = rawUb[SW_QU_UB].ReinterpretCast<int8_t>();
                Cast(qSwU, qSwH, RoundMode::CAST_RINT, static_cast<int32_t>(gCnt * 512u));
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bLoL1[(pairCursor + gBase) * 512u].GetPhyAddr()),
                                  w3Ub8(SW_QU_UB), 0, 1, static_cast<uint16_t>(gCnt * 16u), 0, 0);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_PEAK_L1 + (pairCursor + gBase) * 32u].GetPhyAddr()),
                                  w3Ub8(SW_MAX_UB), 0, 1, static_cast<uint16_t>(gCnt), 0, 0);
                SetFlag<HardEvent::MTE3_V>(0);

                // Direct FP16(exact int8 in qSwU) -> FP32 gsum16_act (bit-exact integer sum, ZERO SW_GF_UB!)
                Cast(qSwH, qSwU, RoundMode::CAST_NONE, static_cast<int32_t>(gCnt * 512u));
                PipeBarrier<PIPE_V>();
                {
                    __ubuf__ half*  hIn  = w3UbH(SW_QH_UB);
                    __ubuf__ float* fTmp = w3UbF(SW_FTMP_UB);
                    __VEC_SCOPE__ {
                        uint32_t c128 = 128u, c64 = 64u, c1 = 1u;
                        Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
                        Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
                        Reg::MaskReg m1   = Reg::UpdateMask<float>(c1);
                        Reg::RegTensor<half>  hv;
                        Reg::RegTensor<float> e0, o0, sm;
                        #pragma nounroll
                        for (uint16_t g = 0u; g < static_cast<uint16_t>(gGrps); ++g) {
                            Reg::LoadAlign(hv, hIn + static_cast<uint32_t>(g) * 128u);
                            Reg::Cast<float, half, kF16ToF32Even>(e0, hv, m128);
                            Reg::Cast<float, half, kF16ToF32Odd>(o0, hv, m128);
                            Reg::Add(e0, e0, o0, m64);
                            Reg::Reduce<Reg::ReduceType::SUM>(sm, e0, m64);
                            Reg::Muls(sm, sm, 0.0625f, m1);
                            Reg::StoreAlign(fTmp + static_cast<uint32_t>(g) * 8u, sm, m1);
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_GSUM_ACT_L1 + (pairCursor + gBase) * 128u].GetPhyAddr()),
                                  w3Ub8(SW_FTMP_UB), 0, 1, static_cast<uint16_t>(gGrps), 0, 0);
                SetFlag<HardEvent::MTE3_V>(1);
                WaitFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(1);
            }
            // Release SW_OUT_UB/SW_MAX_UB/SW_QH_UB ([83,968..96,511]) back to PIPE_FIX (GU_PART0_UB/GU_PART1_UB)
            // strictly AFTER SwiGLU + MTE3 finish, preventing sameA early-Cube Fix0/Fix1 from clobbering SwiGLU!
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            pairCursor += nAct;

        }

        // GU -> Down Transition (DN_RING_UB [0..51,199] ALREADY holds Down exp(0) sp=0 hot from GU sp=15!)
        WaitFlag<HardEvent::MTE1_MTE2>(5); WaitFlag<HardEvent::MTE1_MTE2>(6);
        CopyGmToL1_Fast(bL1[W3_MT_L1], W3PC_EXP_GM(0u) + W3_MT_OFF + 32768u, 16384u);
        SetFlag<HardEvent::MTE2_MTE1>(5);
        if (nUniq > 1u) {
            CopyGmToL1_Fast(bL1[W3_MT_L1 + 16384u], W3PC_EXP_GM(1u) + W3_MT_OFF + 32768u, 16384u);
            SetFlag<HardEvent::MTE2_MTE1>(6);
        } else {
            SetFlag<HardEvent::MTE1_MTE2>(6);
        }

        // Pull ALL <=64 pairs' raw peaks & fTmp ONCE into UB[51,200..61,439] (GU_RING_UB [0..51,199] untouched!)
        SetFlag<HardEvent::MTE3_MTE1>(3); WaitFlag<HardEvent::MTE3_MTE1>(3);
        CopyL1ToUb_Fast(rawUb[51200], bL1[W3_PEAK_L1],     static_cast<uint16_t>(pairCursor));
        CopyL1ToUb_Fast(rawUb[53248], bL1[W3_GSUM_ACT_L1], static_cast<uint16_t>(pairCursor * 4u));
        SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
        PipeBarrier<PIPE_ALL>();
        float bW3RowSc[64];
        half  bW3GAct[64][4];
        {
            LocalTensor<float> pkAll = rawUb[51200].ReinterpretCast<float>();
            LocalTensor<float> gsAll = rawUb[53248].ReinterpretCast<float>();
            uint32_t pIdx = 0u;
            for (uint32_t u = 0u; u < nUniq; ++u) {
                for (uint32_t t = 0u; t < S; ++t) {
                    if (bUniqMask[u] & (1u << t)) {
                        uint32_t slot = (bUniqSlot[u] >> (4u * t)) & 15u;
                        float mx = pkAll.GetValue(pIdx * 8u); if (mx < 1e-6f) mx = 1e-6f;
                        bW3RowSc[pIdx] = bTopW[t][slot] * (mx / 127.0f);
                        for (uint32_t g = 0u; g < 4u; ++g) {
                            bW3GAct[pIdx][g] = static_cast<half>(gsAll.GetValue(pIdx * 32u + g * 8u));
                        }
                        ++pIdx;
                    }
                }
            }
        }
        int64_t tGudMid = GetSystemCycle();

        // 2) Initialize Down FP32 outputs: t=0..min(S,3)-1 resident in DN_OUT_UB (hF[512] == ub[83,968]), t>=3 in W3_OUT_HI_L1
        const uint32_t nUbTok = (S < 3u) ? S : 3u;
        if (initFromBlk) {
            DataCopy(hF[512], gSt[SCR_B_BLK], nUbTok * 2048u);
            SetFlag<HardEvent::MTE2_V>(4); WaitFlag<HardEvent::MTE2_V>(4);
            if (S > 3u) {
                CopyGmToL1_Fast(bL1[W3_OUT_HI_L1], state_gm + static_cast<uint64_t>(SCR_B_BLK + 3u * 2048u) * 4ULL, (S - 3u) * 8192u);
                SetFlag<HardEvent::MTE2_MTE1>(7); WaitFlag<HardEvent::MTE2_MTE1>(7);
            }
        } else {
            Duplicate(hF[512], 0.0f, static_cast<int32_t>(nUbTok * 2048u));
            PipeBarrier<PIPE_V>();
            if (S > 3u) {
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                for (uint32_t t = 3u; t < S; ++t) {
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_OUT_HI_L1 + (t - 3u) * 8192u].GetPhyAddr()),
                                      w3Ub8(DN_OUT_UB), 0, 1, 256u, 0, 0);
                }
                SetFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_MTE1>(3); WaitFlag<HardEvent::MTE3_MTE1>(3);
            }
        }

        // 3) ONE Continuous Cross-Expert DirectUb PipeCracker Down Loop (TOTAL_DN_SP + 2 spans, ZERO expert drains!)
        struct DnMeta {
            uint32_t nAct, nLow, pairBase;
            uint8_t  actT[8];
        };
        DnMeta dm[2];
        LoadData2DParams lpA16{}; lpA16.startIndex = 0; lpA16.repeatTimes = 16u; lpA16.srcStride = 1; lpA16.dstGap = 0; lpA16.ifTranspose = false;
        uint32_t dnPairCur = 0u;

#define W3PC_STAGE_DN_EXPERT(UIDX, ASLOT, DSTM) do { \
    uint32_t _u = (UIDX); uint32_t _as = (ASLOT); DnMeta& _dm = (DSTM); \
    _dm.nAct = 0u; \
    _dm.pairBase = dnPairCur; \
    for (uint32_t _t = 0u; _t < S; ++_t) if (bUniqMask[_u] & (1u << _t)) _dm.actT[_dm.nAct++] = static_cast<uint8_t>(_t); \
    _dm.nLow = 0u; \
    while (_dm.nLow < _dm.nAct && _dm.actT[_dm.nLow] < 3u) ++_dm.nLow; \
    const bool _heavy = _dm.nAct > 4u; \
    /* Distinct zero-padded L1 templates: never inherit a different diagonal on slot reuse. */ \
    const uint32_t _aBase = 32768u + _as + (_heavy ? 8192u : 0u); \
    for (uint32_t _grp = 0u; _grp < (_heavy ? 2u : 1u); ++_grp) { \
        uint32_t _gBase = _grp * 4u, _gCnt = (_gBase + 4u <= _dm.nAct) ? 4u : (_dm.nAct - _gBase); \
        CopyL1ToUb_Fast(rawUb[DN_QDN_UB], bLoL1[(dnPairCur + _gBase) * 512u], static_cast<uint16_t>(_gCnt * 16u)); \
        SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2); \
        for (uint32_t _gt = 0u; _gt < _gCnt; ++_gt) { \
            for (uint32_t _g = 0u; _g < 4u; ++_g) { \
                const uint32_t _diag = _heavy \
                    ? (_g >> 1u) * 4096u + (_g & 1u) * 2080u + (_gBase + _gt) * 64u \
                    : _g * 2080u + _gt * 128u; \
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[_aBase + _diag].GetPhyAddr()), \
                                  w3Ub8(DN_QDN_UB + _gt * 512u + _g * 128u), 0, 4, 1, 0, 15); \
            } \
        } \
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2); \
    } \
    LoadData(aL0[_as], aL1[_aBase], lpA16); \
    SetFlag<HardEvent::MTE1_M>(2); \
    dnPairCur += _dm.nAct; \
} while (0)

        W3PC_STAGE_DN_EXPERT(0u, 0u, dm[0]);
        SetFlag<HardEvent::V_MTE1>(0); // DN_M_UB free
        bool hiPendV = false, hiPendM = false;

        for (uint32_t sp = 0u; sp < TOTAL_DN_SP + 2u; ++sp) {
            const uint32_t spPP   = sp & 1u, prevPP = spPP ^ 1u;
            const event_t  pEv    = (spPP == 0u) ? EVENT_ID0 : EVENT_ID1;
            const event_t  prevEv = (prevPP == 0u) ? EVENT_ID0 : EVENT_ID1;
            const uint32_t s4Span = W3_S4_L1 + spPP * 65536u;
            const uint32_t prevS4 = W3_S4_L1 + prevPP * 65536u;

            // Step A: G0,G1 can start FIX immediately on the first heavy MAD.
            const uint32_t sp2 = sp >= 2u ? sp - 2u : 0u, u2 = sp2 >> 3u;
            const DnMeta& m2 = dm[u2 & 1u];
            const bool heavy = m2.nAct > 4u;
            const uint32_t sOff2 = w3SOff(sp2 % 3u);
            if (sp >= 2u) {
                wait_flag(PIPE_M, PIPE_FIX, pEv);
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                FixL0cToUb_Direct(rawUb[DN_PART_UB].ReinterpretCast<half>(), cL0[spPP * C_ELEMS],
                                  static_cast<uint16_t>((heavy ? 2u : 4u) * m2.nAct));
                if (!heavy) set_flag(PIPE_FIX, PIPE_M, pEv);
                set_flag(PIPE_FIX, PIPE_V, pEv);
            }

            // Step B: DirectUb PipeCracker Unpack(sp) + immediate slot refill (last span does NOT refill!)
            const uint32_t sOffSp = w3SOff(sp % 3u);
            const bool hasRefill = sp + 1u < TOTAL_DN_SP;
            GM_ADDR refill = nullptr;
            if (hasRefill) {
                const uint32_t nSp = sp + 1u;
                refill = W3PC_EXP_GM(nSp >> 3u) + expDnOff + static_cast<uint64_t>(nSp & 7u) * W3_SPAN_B;
            }
            if (sp < TOTAL_DN_SP) w3WaitEv3<HardEvent::MTE1_MTE3>(spPP);
            #pragma unroll 4
            for (uint32_t g = 0u; g < 4u; ++g) {
                if (sp < TOTAL_DN_SP) {
                    const uint32_t gPP  = g & 1u;
                    const uint8_t  slot = static_cast<uint8_t>(g);
                    const uint8_t  vEvt = static_cast<uint8_t>(2u + gPP);
                    WaitFlag<HardEvent::MTE2_V>(slot);
                    WaitFlag<HardEvent::MTE3_V>(vEvt);
                    VfUnpackW3_16K_S(w3Ub8(DN_WK_UB + gPP * 16384u),
                                     w3Ub8(DN_RING_UB + g * W3_GRP_B),
                                     w3UbH(sOffSp + g * 512u));
                    if (hasRefill) {
                        SetFlag<HardEvent::V_MTE2>(slot); WaitFlag<HardEvent::V_MTE2>(slot);
                        copy_gm_to_ubuf(w3Ub8(DN_RING_UB + g * W3_GRP_B), refill + static_cast<uint64_t>(g) * W3_GRP_B, 0, 1, 400u, 0, 0);
                        SetFlag<HardEvent::MTE2_V>(slot);
                    }
                    SetFlag<HardEvent::V_MTE3>(vEvt); WaitFlag<HardEvent::V_MTE3>(vEvt);
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Span + g * 16384u].GetPhyAddr()),
                                      w3Ub8(DN_WK_UB + gPP * 16384u), 0, 1, 512u, 0, 0);
                    SetFlag<HardEvent::MTE3_V>(vEvt);
                }
                if (g == 1u && sp >= 2u) {
                    wait_flag(PIPE_FIX, PIPE_V, pEv);
                    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                    if (heavy) {
                        VfDownK256W3<true>(w3UbH(DN_PAIR_ACC), w3UbH(DN_PART_UB), w3UbH(sOff2), m2.nAct);
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID4); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID4);
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                        FixL0cToUb_Direct(rawUb[DN_PART_UB].ReinterpretCast<half>(), cL0[(2u + spPP) * C_ELEMS],
                                          static_cast<uint16_t>(2u * m2.nAct));
                        set_flag(PIPE_FIX, PIPE_M, pEv);
                        set_flag(PIPE_FIX, PIPE_V, EVENT_ID4);
                    }
                }
            }
            if (sp < TOTAL_DN_SP) w3SetEv3<HardEvent::MTE3_MTE1>(spPP);
            if (sp >= 2u && heavy) {
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID4);
                VfDownK256W3<false>(w3UbH(DN_PAIR_ACC), w3UbH(DN_PART_UB), w3UbH(sOff2 + 1024u), m2.nAct);
                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
            }

            // Step B2: Pre-stage Down expert u+1 into alternate aL0 slot at locSp == 4 (u-1 retired at locSp == 1!)
            if (sp < TOTAL_DN_SP && (sp & 7u) == 4u && ((sp >> 3u) + 1u) < nUniq) {
                if (hiPendV) { WaitFlag<HardEvent::MTE3_V>(0);    hiPendV = false; }
                if (hiPendM) { WaitFlag<HardEvent::MTE3_MTE1>(3); hiPendM = false; }
                const uint32_t nu = (sp >> 3u) + 1u;
                W3PC_STAGE_DN_EXPERT(nu, (nu & 1u) * 16384u, dm[nu & 1u]);
            }

            // Step C: Cube(sp - 1) (overlaps with Drain(sp - 2)!)
            if (sp >= 1u && sp <= TOTAL_DN_SP) {
                const uint32_t sp1 = sp - 1u, u1 = sp1 >> 3u, loc1 = sp1 & 7u;
                const DnMeta&  m1  = dm[u1 & 1u];
                const uint32_t aSlot1 = (u1 & 1u) * 16384u;
                if (loc1 == 0u) WaitFlag<HardEvent::MTE1_M>(2);
                w3WaitEv3<HardEvent::MTE3_MTE1>(prevPP);
                wait_flag(PIPE_FIX, PIPE_M, prevEv);
                LoadL1ToL0B_32K(bL0[0],       bL1[prevS4]);          SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[prevS4 + 32768u]); w3SetEv3<HardEvent::MTE1_MTE3>(prevPP); SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_M>(0);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + prevPP * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aSlot1),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                if (m1.nAct > 4u) {
                    // One outstanding second block: Step B consumes event 4 before the next Step C.
                    set_flag(PIPE_M, PIPE_FIX, prevEv);
                    WaitFlag<HardEvent::MTE1_M>(1);
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + (2u + prevPP) * C_ELEMS,
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aSlot1 + 4096u),
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                             0, M, K_BURST, N_TILE, 0, false, false, true);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                } else {
                    // T<=4 already fits four rows per token; retain one FIX and one VF.
                    WaitFlag<HardEvent::MTE1_M>(1);
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + prevPP * C_ELEMS,
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aSlot1 + 4096u),
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                             0, M, K_BURST, N_TILE, 0, false, false, false);
                    set_flag(PIPE_M, PIPE_FIX, prevEv);
                }
            }

            // Step D: Drain(sp - 2) -> IN-UB DN_OUT_UB (t<3) or async-pipelined L1 W3_OUT_HI_L1 (t>=3)
            if (sp >= 2u) {
                const uint32_t nt2 = sp2 & 7u;
                const uint32_t accOff = heavy ? DN_PAIR_ACC : DN_ACC_UB;
                const uint32_t mOff = heavy ? DN_PART_UB : DN_M_UB;
                const uint8_t  mtEv2 = static_cast<uint8_t>(5u + (u2 & 1u));
                const uint32_t mtOff2 = W3_MT_L1 + (u2 & 1u) * 16384u;
                if (nt2 == 0u) WaitFlag<HardEvent::MTE2_MTE1>(mtEv2);
                WaitFlag<HardEvent::V_MTE1>(0);
                CopyL1ToUb_Fast(rawUb[mOff], bL1[mtOff2 + nt2 * 2048u], 64u);
                if (m2.nLow < m2.nAct) {
                    if (hiPendM) { WaitFlag<HardEvent::MTE3_MTE1>(3); hiPendM = false; }
                    if (hiPendV) { WaitFlag<HardEvent::MTE3_V>(0);    hiPendV = false; }
                    const uint32_t hiOff0 = W3_OUT_HI_L1 + (m2.actT[m2.nLow] - 3u) * 8192u + nt2 * 1024u;
                    CopyL1ToUb_Fast(rawUb[DN_OUT_HI0], bL1[hiOff0], 32u);
                }
                SetFlag<HardEvent::MTE1_V>(0);
                if (nt2 == 7u) {
                    SetFlag<HardEvent::MTE1_MTE2>(mtEv2);
                    if (u2 + 2u < nUniq) {
                        WaitFlag<HardEvent::MTE1_MTE2>(mtEv2);
                        CopyGmToL1_Fast(bL1[mtOff2], W3PC_EXP_GM(u2 + 2u) + W3_MT_OFF + 32768u, 16384u);
                        SetFlag<HardEvent::MTE2_MTE1>(mtEv2);
                    }
                }
                if (!heavy) VfDrainW3_F16_Init(w3UbH(accOff), w3UbH(DN_PART_UB), w3UbH(sOff2), m2.nAct);
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE1_V>(0);
                for (uint32_t i = 0u; i < m2.nAct; ++i) {
                    const uint32_t t = m2.actT[i], pi = m2.pairBase + i;
                    if (t < 3u) {
                        VfAddMDownAxpyF32(w3UbH(accOff + i * 512u), w3UbH(mOff),
                                          w3UbF(DN_OUT_UB + t * 8192u + nt2 * 1024u),
                                          bW3GAct[pi][0], bW3GAct[pi][1], bW3GAct[pi][2], bW3GAct[pi][3], bW3RowSc[pi]);
                    } else {
                        const uint32_t hiOff = W3_OUT_HI_L1 + (t - 3u) * 8192u + nt2 * 1024u;
                        // actT is sorted, so all remaining rows use the high-token ping-pong.
                        const uint32_t hiSeen = i - m2.nLow;
                        const uint32_t curUb = (hiSeen & 1u) ? DN_OUT_HI1 : DN_OUT_HI0;
                        if (hiSeen > 0u) WaitFlag<HardEvent::MTE1_V>(1);
                        const uint32_t nxtHi = i + 1u;
                        if (nxtHi < m2.nAct) {
                            if (hiPendM) { WaitFlag<HardEvent::MTE3_MTE1>(3); hiPendM = false; }
                            if (hiPendV) { WaitFlag<HardEvent::MTE3_V>(0);    hiPendV = false; }
                            const uint32_t nxtUb  = (hiSeen & 1u) ? DN_OUT_HI0 : DN_OUT_HI1;
                            const uint32_t nxtOff = W3_OUT_HI_L1 + (m2.actT[nxtHi] - 3u) * 8192u + nt2 * 1024u;
                            CopyL1ToUb_Fast(rawUb[nxtUb], bL1[nxtOff], 32u);
                            SetFlag<HardEvent::MTE1_V>(1);
                        }
                        VfAddMDownAxpyF32(w3UbH(accOff + i * 512u), w3UbH(mOff), w3UbF(curUb),
                                          bW3GAct[pi][0], bW3GAct[pi][1], bW3GAct[pi][2], bW3GAct[pi][3], bW3RowSc[pi]);
                        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[hiOff].GetPhyAddr()), w3Ub8(curUb), 0, 1, 32u, 0, 0);
                        if (hiPendV) { WaitFlag<HardEvent::MTE3_V>(0);    hiPendV = false; }
                        if (hiPendM) { WaitFlag<HardEvent::MTE3_MTE1>(3); hiPendM = false; }
                        SetFlag<HardEvent::MTE3_V>(0);    hiPendV = true;
                        SetFlag<HardEvent::MTE3_MTE1>(3); hiPendM = true;
                    }
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE1>(0);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            }
        }

        // Drain ALL hardware event flags cleanly (ZERO dangling flags across RunSync!)
        if (hiPendV) { WaitFlag<HardEvent::MTE3_V>(0);    hiPendV = false; }
        if (hiPendM) { WaitFlag<HardEvent::MTE3_MTE1>(3); hiPendM = false; }
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(1);
        WaitFlag<HardEvent::MTE3_V>(2);    WaitFlag<HardEvent::MTE3_V>(3);
        WaitFlag<HardEvent::V_MTE1>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(5); WaitFlag<HardEvent::MTE1_MTE2>(6);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);

        // 4) Publish [S, 2048] FP32 output -> gSt[SCR_B_BLK] (hF[512] & workF[0] preserve VECCALC -> MOV_UB_TO_OUT!)
        DataCopy(gSt[SCR_B_BLK], hF[512], nUbTok * 2048u);
        if (S > 3u) {
            const uint32_t nHi   = S - 3u;
            const uint32_t nHiLo = (nHi < 4u) ? nHi : 4u;
            SetFlag<HardEvent::MTE3_MTE1>(3); WaitFlag<HardEvent::MTE3_MTE1>(3);
            CopyL1ToUb_Fast(workF[0], bL1[W3_OUT_HI_L1], static_cast<uint16_t>(nHiLo * 256u));
            SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2);
            DataCopy(gSt[SCR_B_BLK + 3u * 2048u], workF[0], nHiLo * 2048u);
            if (nHi > 4u) {
                SetFlag<HardEvent::MTE3_MTE1>(3); WaitFlag<HardEvent::MTE3_MTE1>(3);
                CopyL1ToUb_Fast(workF[0], bL1[W3_OUT_HI_L1 + 4u * 8192u], static_cast<uint16_t>((nHi - 4u) * 256u));
                SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2);
                DataCopy(gSt[SCR_B_BLK + 7u * 2048u], workF[0], (nHi - 4u) * 2048u);
            }
        }
        PipeBarrier<PIPE_ALL>();
        xray24[23] += GetSystemCycle() - tGudMid;
#undef W3PC_EXP_GM
#undef W3PC_STAGE_DN_EXPERT
#endif
    }
