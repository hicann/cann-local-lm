    // Lossless t00574080 W3_G128_MTAIL S=1 Fused 8-Expert GU + SwiGLU + Down (DirectUb Inline-S RING-3 25.6K!)
    __aicore__ __attribute__((noinline)) void GemvW3G128_Fused8Exp_GUDown(uint32_t eb, uint32_t expBaseOff, uint32_t expStride, uint32_t expDnOff, uint32_t xBaseOff, bool initFromLoL1) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t C_ELEMS = M * N_TILE;
        constexpr uint32_t W3_HALF_B = 25600u, W3_SPAN_B = 51200u, W3_MT_OFF = 1228800u;
        constexpr uint32_t W3_WK_UB   = 76800u;
        constexpr uint32_t W3_PART_UB = 109568u;
        constexpr uint32_t W3_ACC_UB  = 117760u;
        constexpr uint32_t W3_TMP_UB  = 121856u;
        constexpr uint32_t W3_S4_L1      = 0u;
        constexpr uint32_t W3_MTAIL_L1   = 131072u;
        constexpr uint32_t W3_S1_GSUM_IN_L1 = 524288u;
        constexpr uint32_t W3_GU_L1      = 540672u;
        constexpr uint32_t W3_OUT_L1     = 573440u;
        constexpr uint32_t W3_H_SAVE_L1  = 700416u;

        uint32_t eGuOffs[8], eDnOffs[8];
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t eid = static_cast<uint32_t>(topE[k]);
            eGuOffs[k] = expBaseOff + eid * expStride;
            eDnOffs[k] = eGuOffs[k] + expDnOff;
        }
#define W3S1_GU_HADDR(H) (banks[eb] + static_cast<uint64_t>(eGuOffs[((H) >> 5u)]) + \
                          static_cast<uint64_t>((((H) >> 1u) & 15u)) * W3_SPAN_B + static_cast<uint64_t>((H) & 1u) * W3_HALF_B)
#define W3S1_DN_HADDR(H) (banks[eb] + static_cast<uint64_t>(eDnOffs[((H) >> 4u)]) + \
                          static_cast<uint64_t>((((H) >> 1u) & 7u)) * W3_SPAN_B + static_cast<uint64_t>((H) & 1u) * W3_HALF_B)

        // 0) Save live 4-stream hF (32 KiB) to bL1 so all 120.375 KiB of UB below cmdHdr is free for DirectUb!
        PipeBarrier<PIPE_ALL>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_H_SAVE_L1].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(hF[0].GetPhyAddr()), 0, 2, 512u, 0, 0);
#endif
        PipeBarrier<PIPE_ALL>();

        // Load x (2048 floats), quantize to int8, compute gsum16_in, pack aL1 -> aL0
        DataCopy(rawUb[16384].ReinterpretCast<float>(), gSt[xBaseOff], 2048u);
        PipeBarrier<PIPE_ALL>();
        LocalTensor<float> xF  = rawUb[16384].ReinterpretCast<float>();
        LocalTensor<float> xAb = rawUb[24576].ReinterpretCast<float>();
        Abs(xAb, xF, 2048);
        PipeBarrier<PIPE_V>();
        ReduceMax(rawUb[32768].ReinterpretCast<float>(), xAb, rawUb[36864].ReinterpretCast<float>(), 2048, false);
        PipeBarrier<PIPE_ALL>();
        float mx = rawUb[32768].ReinterpretCast<float>().GetValue(0); if (mx < 1e-6f) mx = 1e-6f;
        const float finalScale = mx / 127.0f;
        cachedXScale = finalScale;
        Muls(xF, xF, 1.0f / finalScale, 2048);
        PipeBarrier<PIPE_V>();
        LocalTensor<half>   qH = rawUb[24576].ReinterpretCast<half>();
        LocalTensor<int8_t> qU = rawUb[0].ReinterpretCast<int8_t>();
        Cast(qH, xF, RoundMode::CAST_RINT, 2048);
        PipeBarrier<PIPE_V>();
        Cast(qU, qH, RoundMode::CAST_RINT, 2048);
        PipeBarrier<PIPE_ALL>();

        // Compute [16, 16] FP16 gsum16_in (row 0 = gsum16_in[0..15], rows 1..15 = 0) -> bL1[W3_S1_GSUM_IN_L1]
        Duplicate(rawUb[2048].ReinterpretCast<half>(), static_cast<half>(0.0f), 256);
        PipeBarrier<PIPE_ALL>();
        ComputeGsum16IntoUb(w3Ub8(0u), 16u, w3UbH(2048u));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_S1_GSUM_IN_L1].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(w3Ub8(2048u)), 0, 1, 16u, 0, 0);
#endif
        PipeBarrier<PIPE_ALL>();

        // Zero aL1[0..65536) and scatter qU into aL1[0..32768) -> aL0
        LocalTensor<int8_t> zU = rawUb[4096].ReinterpretCast<int8_t>();
        Duplicate(zU, static_cast<int8_t>(0), 8192);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t s = 0u; s < 8u; ++s) UploadPanel(aL1[s * 8192u], zU, 256u);
        PipeBarrier<PIPE_MTE3>();
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t g = 0u; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u + g * 2080u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qU[s * 512u + g * 128u].GetPhyAddr()),
                                  0, 4, 1, 0, 15);
#endif
            }
        }
        PipeBarrier<PIPE_ALL>();
        LoadData2DParams lpA64{}; lpA64.startIndex = 0; lpA64.repeatTimes = 64u; lpA64.srcStride = 1; lpA64.dstGap = 0; lpA64.ifTranspose = false;
        LoadData(aL0, aL1, lpA64);
        LoadFbufOnce(sDiv512);
        PipeBarrier<PIPE_ALL>();

        // 1) GU: 128 spans (8 experts x 16 spans) continuous DirectUb Inline-S RING-3 (25.6K)
        constexpr uint32_t GU_SPANS = 128u, GU_HALVES = 256u;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_gm_to_ubuf(w3Ub8(0u),         W3S1_GU_HADDR(0u), 0, 1, W3_HALF_B / 32u, 0, 0); SetFlag<HardEvent::MTE2_V>(0);
        copy_gm_to_ubuf(w3Ub8(W3_HALF_B),  W3S1_GU_HADDR(1u), 0, 1, W3_HALF_B / 32u, 0, 0); SetFlag<HardEvent::MTE2_V>(1);
        SetFlag<HardEvent::V_MTE2>(2);
        SetFlag<HardEvent::MTE1_MTE3>(0); SetFlag<HardEvent::MTE1_MTE3>(1);
        SetFlag<HardEvent::MTE3_V>(2);    SetFlag<HardEvent::MTE3_V>(3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        for (uint32_t sp = 0u; sp < GU_SPANS; ++sp) {
            uint32_t spPP = sp & 1u, prevPP = spPP ^ 1u;
            uint32_t s4Span = W3_S4_L1 + spPP * 65536u, prevS4 = W3_S4_L1 + prevPP * 65536u;
            uint32_t sOffSp = w3SOff(sp % 3u);

            if (sp >= 2u) {
                uint32_t p2 = (sp - 2u) & 1u;
                event_t p2Ev = (p2 == 0u) ? EVENT_ID0 : EVENT_ID1;
                wait_flag(PIPE_M, PIPE_FIX, p2Ev);
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[p2 * C_ELEMS], 4u);
                set_flag(PIPE_FIX, PIPE_M, p2Ev);
                set_flag(PIPE_FIX, PIPE_V, p2Ev); wait_flag(PIPE_FIX, PIPE_V, p2Ev);
                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
            }

            w3WaitEv3<HardEvent::MTE1_MTE3>(spPP);
            for (uint32_t hLoc = 0u; hLoc < 2u; ++hLoc) {
                uint32_t hIdx = sp * 2u + hLoc, slot = hIdx % 3u, pfIdx = hIdx + 2u;
                if (pfIdx < GU_HALVES) {
                    uint32_t pfSlot = pfIdx % 3u;
                    w3WaitEv3<HardEvent::V_MTE2>(pfSlot);
                    copy_gm_to_ubuf(w3Ub8(pfSlot * W3_HALF_B), W3S1_GU_HADDR(pfIdx), 0, 1, W3_HALF_B / 32u, 0, 0);
                    w3SetEv3<HardEvent::MTE2_V>(pfSlot);
                }
                w3WaitEv3<HardEvent::MTE2_V>(slot);
                WaitFlag<HardEvent::MTE3_V>(2);
                VfUnpackW3_16K_S(w3Ub8(W3_WK_UB), w3Ub8(slot * W3_HALF_B), w3UbH(sOffSp + (hLoc * 2u) * 512u));
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Span + (hLoc * 2u) * 16384u].GetPhyAddr()),
                                  w3Ub8(W3_WK_UB), 0, 1, 512u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(2);

                WaitFlag<HardEvent::MTE3_V>(3);
                VfUnpackW3_16K_S(w3Ub8(W3_WK_UB + 16384u), w3Ub8(slot * W3_HALF_B + 12800u), w3UbH(sOffSp + (hLoc * 2u + 1u) * 512u));
                w3SetEv3<HardEvent::V_MTE2>(slot);
                SetFlag<HardEvent::V_MTE3>(3); WaitFlag<HardEvent::V_MTE3>(3);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Span + (hLoc * 2u + 1u) * 16384u].GetPhyAddr()),
                                  w3Ub8(W3_WK_UB + 16384u), 0, 1, 512u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(3);
            }
            w3SetEv3<HardEvent::MTE3_MTE1>(spPP);

            if (sp >= 1u) {
                uint32_t sp1 = sp - 1u, p1 = sp1 & 1u, aSpan = sp1 & 3u;
                event_t p1Ev = (p1 == 0u) ? EVENT_ID0 : EVENT_ID1;
                w3WaitEv3<HardEvent::MTE3_MTE1>(prevPP);
                wait_flag(PIPE_FIX, PIPE_M, p1Ev);
                LoadL1ToL0B_32K(bL0[0],       bL1[prevS4]);          SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[prevS4 + 32768u]); w3SetEv3<HardEvent::MTE1_MTE3>(prevPP); SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_M>(0);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + p1 * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (aSpan * 2u + 0u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                WaitFlag<HardEvent::MTE1_M>(1);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + p1 * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (aSpan * 2u + 1u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
                set_flag(PIPE_M, PIPE_FIX, p1Ev);
            }

            if (sp >= 2u) {
                uint32_t sp2 = sp - 2u, p2 = sp2 & 1u, loc2 = sp2 & 15u;
                event_t p2Ev = (p2 == 0u) ? EVENT_ID0 : EVENT_ID1;
                uint32_t sOff2 = w3SOff(sp2 % 3u);
                if ((loc2 & 3u) == 0u) VfDrainW3_F16_Init(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbH(sOff2), 1u);
                else                   VfDrainW3_F16_Acc (w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbH(sOff2), 1u);
                PipeBarrier<PIPE_V>();
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                if ((loc2 & 3u) == 3u) {
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_GU_L1 + ((sp2 >> 4u) * 4u + (loc2 >> 2u)) * 512u].GetPhyAddr()),
                                      w3Ub8(W3_ACC_UB), 0, 1, 16u, 0, 0);
                    SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
                }
            }
        }
        // GU Epilogue: spA = 126 (pA = 0, aSpan = 2), spB = 127 (pB = 1, aSpan = 3 -> ek=7, nt=3)
        {
            uint32_t spA = GU_SPANS - 2u, spB = GU_SPANS - 1u;
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[0], 4u);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

            WaitFlag<HardEvent::MTE3_MTE1>(1); wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            LoadL1ToL0B_32K(bL0[0],       bL1[W3_S4_L1 + 65536u]); SetFlag<HardEvent::MTE1_M>(0);
            LoadL1ToL0B_32K(bL0[B_BYTES], bL1[W3_S4_L1 + 98304u]); SetFlag<HardEvent::MTE1_MTE3>(1); SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::MTE1_M>(0);
            mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                     reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (3u * 2u + 0u) * (M * K_BURST)),
                     reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                     0, M, K_BURST, N_TILE, 0, false, false, true);
            WaitFlag<HardEvent::MTE1_M>(1);
            mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                     reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (3u * 2u + 1u) * (M * K_BURST)),
                     reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                     0, M, K_BURST, N_TILE, 0, false, false, false);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

            VfDrainW3_F16_Acc(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbH(w3SOff(spA % 3u)), 1u);
            PipeBarrier<PIPE_V>(); set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[C_ELEMS], 4u);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
            VfDrainW3_F16_Acc(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbH(w3SOff(spB % 3u)), 1u);
            PipeBarrier<PIPE_V>(); set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_GU_L1 + 31u * 512u].GetPhyAddr()),
                              w3Ub8(W3_ACC_UB), 0, 1, 16u, 0, 0);
            SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
        }
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1); WaitFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(1);
        WaitFlag<HardEvent::MTE3_V>(2);    WaitFlag<HardEvent::MTE3_V>(3);
        PipeBarrier<PIPE_ALL>();

        // 2) Post-GU M_Gate/M_Up MMAD.f162f16 + SwiGLU + AbsMax + int8 quant + gsum16_act
        {
            auto caH = aBufL0.Get<half>();
            auto cbH = bBufL0.Get<half>();
            auto ccH = cBufL0.Get<half>();
            LoadData2DParams lp1{}; lp1.srcStride = 1; lp1.repeatTimes = 1;
            LoadData(caH, bL1Half[W3_S1_GSUM_IN_L1 / 2u], lp1);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t ek = 0u; ek < 8u; ++ek) {
                CopyGmToL1_Fast(bL1[W3_MTAIL_L1], banks[eb] + static_cast<uint64_t>(eGuOffs[ek]) + W3_MT_OFF, 32768u);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    LoadData2DParams lp16{}; lp16.srcStride = 1; lp16.repeatTimes = 16;
                    LoadData(cbH, bL1Half[(W3_MTAIL_L1 + nt * 8192u) / 2u], lp16);
                    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
                    MmadParams mm{}; mm.m = 16u; mm.k = 16u; mm.n = 256u; mm.cmatrixInitVal = true;
                    Mmad(ccH, caH, cbH, mm);
                    SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
                    FixL0cToUb_F16(w3UbH(W3_PART_UB), 0u, 16u);
                    CopyL1ToUb_Fast(rawUb[W3_ACC_UB], bL1[W3_GU_L1 + (ek * 4u + nt) * 512u], 16u);
                    SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                    VfAddMGuScaleF32(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbF((ek * 1024u + nt * 256u) * 4u), finalScale);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        VfExpertSwiGlu(w3UbF(0u), w3UbF(32768u), w3UbF(65536u), 8u);
        PipeBarrier<PIPE_V>();
        VfExpertScale(w3UbF(32768u), w3UbF(65536u), 8u);
        PipeBarrier<PIPE_ALL>();
        float expScales[8];
        LocalTensor<float> pkF = rawUb[65536].ReinterpretCast<float>();
        for (uint32_t ek = 0u; ek < 8u; ++ek) {
            float m = pkF.GetValue(ek * 8u); if (m < 1e-6f) m = 1e-6f;
            expScales[ek] = topW[ek] * (m / 127.0f);
        }
        LocalTensor<half>   qSwH = rawUb[49152].ReinterpretCast<half>();
        LocalTensor<int8_t> qAll = rawUb[65536].ReinterpretCast<int8_t>();
        Cast(qSwH, rawUb[32768].ReinterpretCast<float>(), RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_V>();
        Cast(qAll, qSwH, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_ALL>();

        half gAct[8][4];
        for (uint32_t ek = 0u; ek < 8u; ++ek) {
            ComputeGsum16IntoUb(w3Ub8(65536u + ek * 512u), 4u, w3UbH(70016u));
            LocalTensor<half> gh = rawUb[70016].ReinterpretCast<half>();
            for (uint32_t g = 0u; g < 4u; ++g) gAct[ek][g] = gh.GetValue(g);
        }
        for (uint32_t ek = 0u; ek < 8u; ++ek) {
            for (uint32_t g = 0u; g < 4u; ++g) {
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[ek * 8192u + g * 2080u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qAll[ek * 512u + g * 128u].GetPhyAddr()),
                                  0, 4, 1, 0, 15);
            }
        }
        PipeBarrier<PIPE_ALL>();
        LoadData2DParams lpADn{}; lpADn.startIndex = 0; lpADn.repeatTimes = 128u; lpADn.srcStride = 1; lpADn.dstGap = 0; lpADn.ifTranspose = false;
        LoadData(aL0, aL1, lpADn);

        // Initialize Down FP32 output accumulator in bL1[W3_OUT_L1..+8192] & preload all 8x16K M_Down
        if (initFromLoL1) {
            CopyL1ToUb_Fast(rawUb[0], bLoL1[0], 256u);
            PipeBarrier<PIPE_ALL>();
        } else {
            Duplicate(rawUb[0].ReinterpretCast<float>(), 0.0f, 2048);
            PipeBarrier<PIPE_ALL>();
        }
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_OUT_L1].GetPhyAddr()), w3Ub8(0u), 0, 1, 256u, 0, 0);
        for (uint32_t ek = 0u; ek < 8u; ++ek) {
            CopyGmToL1_Fast(bL1[W3_MTAIL_L1 + ek * 16384u], banks[eb] + static_cast<uint64_t>(eGuOffs[ek]) + W3_MT_OFF + 32768u, 16384u);
        }
        LoadFbufOnce(sDiv512);
        PipeBarrier<PIPE_ALL>();

        // 3) Down: 64 spans (8 experts x 8 nt) continuous DirectUb Inline-S RING-3 (25.6K)
        constexpr uint32_t DN_SPANS = 64u, DN_HALVES = 128u;
        copy_gm_to_ubuf(w3Ub8(0u),        W3S1_DN_HADDR(0u), 0, 1, W3_HALF_B / 32u, 0, 0); SetFlag<HardEvent::MTE2_V>(0);
        copy_gm_to_ubuf(w3Ub8(W3_HALF_B), W3S1_DN_HADDR(1u), 0, 1, W3_HALF_B / 32u, 0, 0); SetFlag<HardEvent::MTE2_V>(1);
        SetFlag<HardEvent::V_MTE2>(2);
        SetFlag<HardEvent::MTE1_MTE3>(0); SetFlag<HardEvent::MTE1_MTE3>(1);
        SetFlag<HardEvent::MTE3_V>(2);    SetFlag<HardEvent::MTE3_V>(3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        for (uint32_t sp = 0u; sp < DN_SPANS; ++sp) {
            uint32_t spPP = sp & 1u, prevPP = spPP ^ 1u;
            uint32_t s4Span = W3_S4_L1 + spPP * 65536u, prevS4 = W3_S4_L1 + prevPP * 65536u;
            uint32_t sOffSp = w3SOff(sp % 3u);

            if (sp >= 2u) {
                uint32_t p2 = (sp - 2u) & 1u;
                event_t p2Ev = (p2 == 0u) ? EVENT_ID0 : EVENT_ID1;
                wait_flag(PIPE_M, PIPE_FIX, p2Ev);
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[p2 * C_ELEMS], 4u);
                set_flag(PIPE_FIX, PIPE_M, p2Ev);
                set_flag(PIPE_FIX, PIPE_V, p2Ev); wait_flag(PIPE_FIX, PIPE_V, p2Ev);
                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
            }

            w3WaitEv3<HardEvent::MTE1_MTE3>(spPP);
            for (uint32_t hLoc = 0u; hLoc < 2u; ++hLoc) {
                uint32_t hIdx = sp * 2u + hLoc, slot = hIdx % 3u, pfIdx = hIdx + 2u;
                if (pfIdx < DN_HALVES) {
                    uint32_t pfSlot = pfIdx % 3u;
                    w3WaitEv3<HardEvent::V_MTE2>(pfSlot);
                    copy_gm_to_ubuf(w3Ub8(pfSlot * W3_HALF_B), W3S1_DN_HADDR(pfIdx), 0, 1, W3_HALF_B / 32u, 0, 0);
                    w3SetEv3<HardEvent::MTE2_V>(pfSlot);
                }
                w3WaitEv3<HardEvent::MTE2_V>(slot);
                WaitFlag<HardEvent::MTE3_V>(2);
                VfUnpackW3_16K_S(w3Ub8(W3_WK_UB), w3Ub8(slot * W3_HALF_B), w3UbH(sOffSp + (hLoc * 2u) * 512u));
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Span + (hLoc * 2u) * 16384u].GetPhyAddr()),
                                  w3Ub8(W3_WK_UB), 0, 1, 512u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(2);

                WaitFlag<HardEvent::MTE3_V>(3);
                VfUnpackW3_16K_S(w3Ub8(W3_WK_UB + 16384u), w3Ub8(slot * W3_HALF_B + 12800u), w3UbH(sOffSp + (hLoc * 2u + 1u) * 512u));
                w3SetEv3<HardEvent::V_MTE2>(slot);
                SetFlag<HardEvent::V_MTE3>(3); WaitFlag<HardEvent::V_MTE3>(3);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Span + (hLoc * 2u + 1u) * 16384u].GetPhyAddr()),
                                  w3Ub8(W3_WK_UB + 16384u), 0, 1, 512u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(3);
            }
            w3SetEv3<HardEvent::MTE3_MTE1>(spPP);

            if (sp >= 1u) {
                uint32_t sp1 = sp - 1u, p1 = sp1 & 1u, ek1 = sp1 >> 3u;
                event_t p1Ev = (p1 == 0u) ? EVENT_ID0 : EVENT_ID1;
                w3WaitEv3<HardEvent::MTE3_MTE1>(prevPP);
                wait_flag(PIPE_FIX, PIPE_M, p1Ev);
                LoadL1ToL0B_32K(bL0[0],       bL1[prevS4]);          SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[prevS4 + 32768u]); w3SetEv3<HardEvent::MTE1_MTE3>(prevPP); SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_M>(0);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + p1 * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (ek1 * 2u + 0u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                WaitFlag<HardEvent::MTE1_M>(1);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + p1 * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (ek1 * 2u + 1u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
                set_flag(PIPE_M, PIPE_FIX, p1Ev);
            }

            if (sp >= 2u) {
                uint32_t sp2 = sp - 2u, p2 = sp2 & 1u, ek2 = sp2 >> 3u, nt2 = sp2 & 7u;
                event_t p2Ev = (p2 == 0u) ? EVENT_ID0 : EVENT_ID1;
                uint32_t sOff2 = w3SOff(sp2 % 3u);
                VfDrainW3_F16_Init(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbH(sOff2), 1u);
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                CopyL1ToUb_Fast(rawUb[W3_PART_UB], bL1[W3_MTAIL_L1 + ek2 * 16384u + nt2 * 2048u], 64u);
                CopyL1ToUb_Fast(rawUb[W3_TMP_UB],  bL1[W3_OUT_L1 + nt2 * 1024u], 32u);
                SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                VfAddMDownAxpyF32(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbF(W3_TMP_UB),
                                  gAct[ek2][0], gAct[ek2][1], gAct[ek2][2], gAct[ek2][3], expScales[ek2]);
                PipeBarrier<PIPE_V>();
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_OUT_L1 + nt2 * 1024u].GetPhyAddr()),
                                  w3Ub8(W3_TMP_UB), 0, 1, 32u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
            }
        }
        // Down Epilogue: spA = 62 (ek=7, nt=6), spB = 63 (ek=7, nt=7)
        {
            uint32_t spA = DN_SPANS - 2u, spB = DN_SPANS - 1u;
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[0], 4u);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

            WaitFlag<HardEvent::MTE3_MTE1>(1); wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            LoadL1ToL0B_32K(bL0[0],       bL1[W3_S4_L1 + 65536u]); SetFlag<HardEvent::MTE1_M>(0);
            LoadL1ToL0B_32K(bL0[B_BYTES], bL1[W3_S4_L1 + 98304u]); SetFlag<HardEvent::MTE1_MTE3>(1); SetFlag<HardEvent::MTE1_M>(1);
            WaitFlag<HardEvent::MTE1_M>(0);
            mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                     reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (7u * 2u + 0u) * (M * K_BURST)),
                     reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                     0, M, K_BURST, N_TILE, 0, false, false, true);
            WaitFlag<HardEvent::MTE1_M>(1);
            mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                     reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (7u * 2u + 1u) * (M * K_BURST)),
                     reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                     0, M, K_BURST, N_TILE, 0, false, false, false);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

            VfDrainW3_F16_Init(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbH(w3SOff(spA % 3u)), 1u);
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            CopyL1ToUb_Fast(rawUb[W3_PART_UB], bL1[W3_MTAIL_L1 + 7u * 16384u + 6u * 2048u], 64u);
            CopyL1ToUb_Fast(rawUb[W3_TMP_UB],  bL1[W3_OUT_L1 + 6u * 1024u], 32u);
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
            VfAddMDownAxpyF32(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbF(W3_TMP_UB),
                              gAct[7][0], gAct[7][1], gAct[7][2], gAct[7][3], expScales[7]);
            PipeBarrier<PIPE_V>(); set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_OUT_L1 + 6u * 1024u].GetPhyAddr()),
                              w3Ub8(W3_TMP_UB), 0, 1, 32u, 0, 0);
            SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);

            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[C_ELEMS], 4u);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
            VfDrainW3_F16_Init(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbH(w3SOff(spB % 3u)), 1u);
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            CopyL1ToUb_Fast(rawUb[W3_PART_UB], bL1[W3_MTAIL_L1 + 7u * 16384u + 7u * 2048u], 64u);
            CopyL1ToUb_Fast(rawUb[W3_TMP_UB],  bL1[W3_OUT_L1 + 7u * 1024u], 32u);
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
            VfAddMDownAxpyF32(w3UbH(W3_ACC_UB), w3UbH(W3_PART_UB), w3UbF(W3_TMP_UB),
                              gAct[7][0], gAct[7][1], gAct[7][2], gAct[7][3], expScales[7]);
            PipeBarrier<PIPE_V>(); set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_OUT_L1 + 7u * 1024u].GetPhyAddr()),
                              w3Ub8(W3_TMP_UB), 0, 1, 32u, 0, 0);
            SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
        }
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1); WaitFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(1);
        WaitFlag<HardEvent::MTE3_V>(2);    WaitFlag<HardEvent::MTE3_V>(3);
        PipeBarrier<PIPE_ALL>();
#endif
#undef W3S1_GU_HADDR
#undef W3S1_DN_HADDR

        // 4) Publish SCR_BLK & restore 4-stream hF (32 KiB)
        CopyL1ToUb_Fast(auxF[0], bL1[W3_OUT_L1], 256u);
        CopyL1ToUb_Fast(hF[0],   bL1[W3_H_SAVE_L1], 1024u);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gSt[SCR_BLK], auxF[0], 2048u);
        PipeBarrier<PIPE_ALL>();
    }

    //   - Preserves hF[0..8191] (safe for S=1 RunLayer1Ple & GemvQuant(10u)!).
    //   - Supports K <= 4096 (k_spans <= 8 -> nBursts <= 16 -> 100% preloaded in aL0[0..65535]!).
    //   - mode_out == 0u: write gSt[yBase + t*yStride + nt*256] (S = 1..8).
    //   - mode_out == 1u: accumulate weight_acc * out into auxF[nt*256] (S == 1 only).
    __aicore__ __attribute__((noinline)) void GemvW8_G256_Batch(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t mode_out = 0u, float weight_acc = 1.0f) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 128u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, W8_CHUNK = 132096u, C_ELEMS = 4096u, RING_N = 6u;
        const uint32_t nBursts      = k_spans * 2u;
        const uint32_t total_chunks = n_tiles * k_spans;
        const uint32_t total_bursts = total_chunks * 2u;
        const uint32_t kLen         = k_spans * 512u;
        const uint32_t preN         = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        GM_ADDR gWBase              = banks[bank_id] + w_byte_off;

        PipeBarrier<PIPE_ALL>();
        LoadFbufOnce(sDiv512);

        // Launch initial weight ring prefetch immediately so MTE2 overlaps with activation quant!
        for (uint32_t p = 0u; p < preN; ++p) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[p * W8_CHUNK].GetPhyAddr()),
                            reinterpret_cast<__gm__ void*>(gWBase + static_cast<uint64_t>(p) * W8_CHUNK),
                            0, 8u, 516u, 0, 0, PAD_NONE);
#endif
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        for (uint32_t p = preN; p < RING_N; ++p) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }

        float xSc[8];
        if (!reuse_a) {
            LocalTensor<int8_t> zU = smUb.Get<int8_t>()[4096];
            Duplicate(zU, static_cast<int8_t>(0), 4096);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            DataCopyParams zP{1, 128, 0, 0};
            for (uint32_t b = 0u; b < nBursts; ++b) DataCopy(aL1[b * 4096u], zU, zP);
            PipeBarrier<PIPE_MTE3>();
            SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);

            DataCopyParams dP8{8, 1, 0, 15};
            LocalTensor<half>   qH = workUb.Get<half>()[8192];
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
            for (uint32_t t = 0u; t < S; ++t) {
                DataCopy(workF[0], gSt[xBase + t * xStride], kLen);
                SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                Abs(smF[0], workF[0], static_cast<int32_t>(kLen));
                PipeBarrier<PIPE_V>();
                ReduceMax(auxF[3008], smF[0], partialF[0], static_cast<int32_t>(kLen), false);
                PipeBarrier<PIPE_ALL>();
                float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
                xSc[t] = (mx / 127.0f) * ((mode_out == 1u) ? weight_acc : 1.0f);
                if (t == 0u) { cachedXScale = mx / 127.0f; }
                Muls(workF[0], workF[0], 127.0f / mx, static_cast<int32_t>(kLen));
                PipeBarrier<PIPE_V>();
                Cast(qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(kLen));
                // MTE2 can issue the next row before V finishes reading workF.
                // MTE3_V below only protects qU; it does not order MTE2.
                if (t + 1u < S) { SetFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(3); }
                PipeBarrier<PIPE_V>();
                Cast(qU, qH, RoundMode::CAST_RINT, static_cast<int32_t>(kLen));
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                for (uint32_t b = 0u; b < nBursts; ++b) {
                    DataCopy(aL1[b * 4096u + t * 32u], qU[b * 256u], dP8);
                }
                SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
            }
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpAll{};
            lpAll.startIndex = 0; lpAll.repeatTimes = static_cast<uint8_t>(nBursts * 8u);
            lpAll.srcStride = 1; lpAll.dstGap = 0; lpAll.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpAll);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        } else {
            // reuse_a == true: aL1[0..nBursts*4096-1] ALREADY holds quantized A (reload aL0 in case sh_down touched aL0!)
            LoadData2DParams lpAll{};
            lpAll.startIndex = 0; lpAll.repeatTimes = static_cast<uint8_t>(nBursts * 8u);
            lpAll.srcStride = 1; lpAll.dstGap = 0; lpAll.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpAll);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
            xSc[0] = cachedXScale * ((mode_out == 1u) ? weight_acc : 1.0f);
        }

        // Accumulate completed tiles in workF[0..2047] (slot 0) and workF[2048..4095] (slot 1) -> hF & auxF untouched!
        // Scratch during V drain: workF[4096..6143] (cast partialH), workF[6144..6399] (cast smH)!
        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);
        bool mte3Pend[2] = {false, false};

#define W8B_FIX(PREV_BI) do { \
    uint32_t _pbi = (PREV_BI); uint32_t _ppp = _pbi & 1u; uint8_t _pe = static_cast<uint8_t>(_ppp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_ppp * 4096u], cL0[_ppp * C_ELEMS], 16u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define W8B_VEC(PREV_BI) do { \
    uint32_t _pbi = (PREV_BI); uint32_t _ppp = _pbi & 1u; uint8_t _pe = static_cast<uint8_t>(_ppp); \
    uint8_t _se = static_cast<uint8_t>(2u + _ppp); \
    uint32_t _bId = _pbi % nBursts; uint32_t _nt = _pbi / nBursts; \
    uint32_t _as = (_nt & 1u) * 2048u; uint8_t _ae = static_cast<uint8_t>(_nt & 1u); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    Cast(workF[4096], partialH[_ppp * 4096u], RoundMode::CAST_NONE, static_cast<int32_t>(S * N_TILE)); \
    Cast(workF[6144], smH[_ppp * 512u],       RoundMode::CAST_NONE, N_TILE); \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_bId == 0u && mte3Pend[_ae]) { WaitFlag<HardEvent::MTE3_V>(_ae); mte3Pend[_ae] = false; } \
    { \
        __ubuf__ float* _pf = reinterpret_cast<__ubuf__ float*>(workF[4096].GetPhyAddr()); \
        __ubuf__ float* _sf = reinterpret_cast<__ubuf__ float*>(workF[6144].GetPhyAddr()); \
        __ubuf__ float* _af = reinterpret_cast<__ubuf__ float*>(workF[_as].GetPhyAddr()); \
        uint16_t _S16 = static_cast<uint16_t>(S); \
        if (_bId == 0u) { \
            VfInitW8(_pf, _sf, _af, _S16); \
        } else { \
            VfAccW8(_pf, _sf, _af, _S16); \
        } \
    } \
    PipeBarrier<PIPE_V>(); \
    if (_bId + 1u == nBursts) { \
        if (mode_out == 1u) { \
            Axpy(auxF[_nt * N_TILE], workF[_as], xSc[0], N_TILE); \
            PipeBarrier<PIPE_V>(); \
        } else if (mode_out == 2u) { \
            for (uint32_t _t = 0u; _t < S; ++_t) { \
                Muls(workF[_as + _t * N_TILE], workF[_as + _t * N_TILE], xSc[_t], N_TILE); \
            } \
            SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
            for (uint32_t _t = 0u; _t < S; ++_t) { \
                copy_ubuf_to_cbuf( \
                    reinterpret_cast<__cbuf__ void*>(bL1[yBase + (_t * yStride + _nt * N_TILE) * 4u].GetPhyAddr()), \
                    reinterpret_cast<__ubuf__ void*>(workF[_as + _t * N_TILE].GetPhyAddr()), \
                    0, 1u, static_cast<uint16_t>(N_TILE >> 3u), 0u, 0u); \
            } \
            SetFlag<HardEvent::MTE3_V>(_ae); \
            mte3Pend[_ae] = true; \
        } else { \
            for (uint32_t _t = 0u; _t < S; ++_t) { \
                Muls(workF[_as + _t * N_TILE], workF[_as + _t * N_TILE], xSc[_t], N_TILE); \
            } \
            SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
            for (uint32_t _t = 0u; _t < S; ++_t) { \
                DataCopy(gSt[yBase + _t * yStride + _nt * N_TILE], workF[_as + _t * N_TILE], N_TILE); \
            } \
            SetFlag<HardEvent::MTE3_V>(_ae); \
            mte3Pend[_ae] = true; \
        } \
    } \
} while (0)

        for (uint32_t ch = 0u; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[l1pf * W8_CHUNK].GetPhyAddr()),
                                reinterpret_cast<__gm__ void*>(gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * W8_CHUNK),
                                0, 8u, 516u, 0, 0, PAD_NONE);
#endif
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi = ch * 2u + b;
                uint32_t bId = bi % nBursts;
                uint32_t pp = bi & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (bi > 0u) { W8B_FIX(bi - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * W8_CHUNK + (b * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * W8_CHUNK + (b * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(l1pp * W8_CHUNK + W_BYTES + b * 512u) >> 1u], 16u);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bId * 4096u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bId * 4096u + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (bi > 0u) { W8B_VEC(bi - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (total_bursts > 0u) {
            W8B_FIX(total_bursts - 1u);
            W8B_VEC(total_bursts - 1u);
        }
#undef W8B_FIX
#undef W8B_VEC
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        for (uint32_t e = 0u; e < 2u; ++e) {
            if (mte3Pend[e]) { WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>(e)); }
        }
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        PipeBarrier<PIPE_ALL>();
    }

    //   - 8ch sh_gate + 8ch sh_up -> bridge-prefetch sh_down[0..4] -> in-UB SwiGLU -> 8ch sh_down -> bLoL1[0..8191]!
    __aicore__ __attribute__((noinline)) void RunSharedExpert_W8_G256_S1(
            uint32_t tb, uint32_t shGateOff, uint32_t shGOff, uint32_t shUOff, uint32_t shDOff,
            float& shGateValOut) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 128u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, W8_CHUNK = 132096u, C_ELEMS = 4096u, RING_N = 6u;
        GM_ADDR gGu0 = banks[tb] + shGOff;
        GM_ADDR gGu1 = banks[tb] + shUOff;
        GM_ADDR gDn  = banks[tb] + shDOff;
        GlobalTensor<float> gShG;
        gShG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + shGateOff), 2048u);
#define SH1_W8_ADDR(CH) (((CH) < 8u)  ? (gGu0 + static_cast<uint64_t>(CH) * W8_CHUNK) : \
                        (((CH) < 16u) ? (gGu1 + static_cast<uint64_t>((CH) - 8u) * W8_CHUNK) : \
                                        (gDn  + static_cast<uint64_t>((CH) - 16u) * W8_CHUNK)))

        DataCopy(workF[0],    gSt[SCR_X], 2048u);
        DataCopy(workF[2048], gShG[0],    2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        for (uint32_t p = 0u; p < RING_N - 1u; ++p) {
            CopyGmToL1_Fast(bL1[p * W8_CHUNK], SH1_W8_ADDR(p), W8_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));
        LoadFbufOnce(sDiv512);

        WaitFlag<HardEvent::MTE2_V>(0);
        Mul(workF[4096], workF[0], workF[2048], 2048);
        Abs(smF[0], workF[0], 2048);
        PipeBarrier<PIPE_V>();
        ReduceToUb(auxF[3008], workF[4096], smF[2048], 2048);
        ReduceMax(auxF[3016], smF[0], partialF[0], 2048, false);
        PipeBarrier<PIPE_V>();
        PipeBarrier<PIPE_ALL>();
        float shGateVal = ScalarSigmoid(auxF.GetValue(3008));
        shGateValOut = shGateVal;
        float mx = auxF.GetValue(3016); if (mx < 1e-6f) mx = 1e-6f;
        const float xScGu = mx / 127.0f;
        cachedXScale = xScGu;
        Muls(workF[0], workF[0], 127.0f / mx, 2048);
        PipeBarrier<PIPE_V>();
        {
            LocalTensor<half>   qH = workUb.Get<half>()[8192];
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
            LocalTensor<int8_t> zU = smUb.Get<int8_t>()[4096];
            Cast(qH, workF[0], RoundMode::CAST_RINT, 2048);
            PipeBarrier<PIPE_V>();
            Cast(qU, qH, RoundMode::CAST_RINT, 2048);
            Duplicate(zU, static_cast<int8_t>(0), 4096);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            DataCopyParams zP{1, 128, 0, 0};
            for (uint32_t b = 0u; b < 8u; ++b) DataCopy(aL1[b * 4096u], zU, zP);
            PipeBarrier<PIPE_MTE3>();
            DataCopyParams dP8{8, 1, 0, 15};
            for (uint32_t b = 0u; b < 8u; ++b) DataCopy(aL1[b * 4096u], qU[b * 256u], dP8);
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpA64{}; lpA64.startIndex = 0; lpA64.repeatTimes = 64u; lpA64.srcStride = 1; lpA64.dstGap = 0; lpA64.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpA64);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        }

        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);

        // Phase 1: sh_gate + sh_up (16 chunks = 32 bursts = 4 tiles x 8 bursts) -> auxF[0..1023]
#define SH1_W8_GU_FIX(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 4096u], cL0[_pp * C_ELEMS], 16u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define SH1_W8_GU_VEC(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    uint32_t _bId = _p & 7u; uint32_t _nt = _p >> 3u; \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    Cast(workF[0],   partialH[_pp * 4096u], RoundMode::CAST_NONE, N_TILE); \
    Cast(workF[256], smH[_pp * 512u],       RoundMode::CAST_NONE, N_TILE); \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    Mul(workF[0], workF[0], workF[256], N_TILE); \
    PipeBarrier<PIPE_V>(); \
    if (_bId == 0u) { Muls(auxF[_nt * N_TILE], workF[0], xScGu, N_TILE); } \
    else            { Axpy(auxF[_nt * N_TILE], workF[0], xScGu, N_TILE); } \
    PipeBarrier<PIPE_V>(); \
} while (0)

        for (uint32_t ch = 0u; ch < 16u; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
            CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], SH1_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi = ch * 2u + b;
                uint32_t bId = bi & 7u;
                uint32_t pp = bi & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (bi > 0u) { SH1_W8_GU_FIX(bi - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * W8_CHUNK + (b * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * W8_CHUNK + (b * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(l1pp * W8_CHUNK + W_BYTES + b * 512u) >> 1u], 16u);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bId * 4096u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bId * 4096u + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (bi > 0u) { SH1_W8_GU_VEC(bi - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        SH1_W8_GU_FIX(31u);
        SH1_W8_GU_VEC(31u);
#undef SH1_W8_GU_FIX
#undef SH1_W8_GU_VEC

        // Phase 1.5: In-UB SwiGLU(auxF[0..511], auxF[512..1023]) -> quant 512 -> aL0[0..8191] (while sh_dn[0..4] flies!)
        VecSilu(workF[0], auxF[0], smF[0], 512);
        Mul(workF[0], workF[0], auxF[512], 512);
        PipeBarrier<PIPE_V>();
        Abs(smF[0], workF[0], 512);
        PipeBarrier<PIPE_V>();
        ReduceMax(auxF[3008], smF[0], partialF[0], 512, false);
        PipeBarrier<PIPE_ALL>();
        float mxDn = auxF.GetValue(3008); if (mxDn < 1e-6f) mxDn = 1e-6f;
        const float dnScale = (mxDn / 127.0f) * shGateVal;
        Muls(workF[0], workF[0], 127.0f / mxDn, 512);
        PipeBarrier<PIPE_V>();
        {
            LocalTensor<half>   qH = workUb.Get<half>()[2048];
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
            LocalTensor<int8_t> zU = smUb.Get<int8_t>()[4096];
            Cast(qH, workF[0], RoundMode::CAST_RINT, 512);
            PipeBarrier<PIPE_V>();
            Cast(qU, qH, RoundMode::CAST_RINT, 512);
            Duplicate(zU, static_cast<int8_t>(0), 4096);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            DataCopyParams zP{1, 128, 0, 0};
            DataCopy(aL1[32768u], zU, zP); DataCopy(aL1[36864u], zU, zP);
            PipeBarrier<PIPE_MTE3>();
            DataCopyParams dP8{8, 1, 0, 15};
            DataCopy(aL1[32768u], qU[0],   dP8);
            DataCopy(aL1[36864u], qU[256], dP8);
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(0);  SetFlag<HardEvent::FIX_M>(1);
            LoadData2DParams lpA16{}; lpA16.startIndex = 0; lpA16.repeatTimes = 16u; lpA16.srcStride = 1; lpA16.dstGap = 0; lpA16.ifTranspose = false;
            LoadData(aL0[0], aL1[32768u], lpA16);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        }

        // Phase 2: sh_down (8 chunks = 16 bursts = 8 tiles x 2 bursts) -> auxF[0..2047] -> bLoL1[0..8191]!
#define SH1_W8_DN_FIX(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 4096u], cL0[_pp * C_ELEMS], 16u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define SH1_W8_DN_VEC(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    uint32_t _bId = _p & 1u; uint32_t _nt = _p >> 1u; \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    Cast(workF[0],   partialH[_pp * 4096u], RoundMode::CAST_NONE, N_TILE); \
    Cast(workF[256], smH[_pp * 512u],       RoundMode::CAST_NONE, N_TILE); \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    Mul(workF[0], workF[0], workF[256], N_TILE); \
    PipeBarrier<PIPE_V>(); \
    if (_bId == 0u) { Muls(auxF[_nt * N_TILE], workF[0], dnScale, N_TILE); } \
    else            { Axpy(auxF[_nt * N_TILE], workF[0], dnScale, N_TILE); } \
    PipeBarrier<PIPE_V>(); \
} while (0)

        for (uint32_t ch = 16u; ch < 24u; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < 24u) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], SH1_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi = (ch - 16u) * 2u + b;
                uint32_t pp = bi & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (bi > 0u) { SH1_W8_DN_FIX(bi - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * W8_CHUNK + (b * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * W8_CHUNK + (b * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(l1pp * W8_CHUNK + W_BYTES + b * 512u) >> 1u], 16u);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + b * 4096u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + b * 4096u + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (bi > 0u) { SH1_W8_DN_VEC(bi - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        SH1_W8_DN_FIX(15u);
        SH1_W8_DN_VEC(15u);
#undef SH1_W8_DN_FIX
#undef SH1_W8_DN_VEC
#undef SH1_W8_ADDR
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bLoL1[0].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(auxF[0].GetPhyAddr()), 0, 1, 256u, 0, 0);
#endif
        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
    }

    __aicore__ inline void GemvQuant(uint32_t fmt, uint32_t bank_id, uint32_t w_byte_off,
                                     uint32_t N, uint32_t K, uint32_t x_off_f32, uint32_t y_off_f32,
                                     uint32_t mode_out = 0u, float weight_acc = 1.0f, bool reuse_a = false,
                                     int32_t* best_id_out = nullptr, float* best_val_out = nullptr) {
        uint32_t n_tiles = N >> 8u;
        if (fmt == 7u) {
            GemvSymW4_B128(bank_id, w_byte_off, n_tiles, K >> 9u, x_off_f32, y_off_f32, mode_out, weight_acc, reuse_a, best_id_out, best_val_out);
        } else if (fmt == 9u) {
            GemvFlexW4_B128(bank_id, w_byte_off, n_tiles, K >> 9u, x_off_f32, y_off_f32, mode_out, weight_acc, reuse_a, best_id_out, best_val_out);
        } else {
            GemvW8_G256_Batch(bank_id, w_byte_off, n_tiles, K >> 9u, x_off_f32, K, y_off_f32, N, 1u, reuse_a, mode_out, weight_acc);
        }
    }
