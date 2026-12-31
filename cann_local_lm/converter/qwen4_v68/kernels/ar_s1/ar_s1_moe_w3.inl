    // Lossless t00574080 W3_G128_MTAIL S=1 Fused 8-Expert GU + SwiGLU + Down (DirectUb Inline-S RING-3 25.6K!)
    __aicore__ __attribute__((noinline)) void GemvW3G128_Fused8Exp_GUDown(uint32_t eb, uint32_t expBaseOff, uint32_t expStride, uint32_t expDnOff, uint32_t xBaseOff, bool initFromLoL1) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t C_ELEMS = M * N_TILE;
        constexpr uint32_t W3_HALF_B = 25600u, W3_SPAN_B = 51200u, W3_MT_OFF = 1228800u;
        constexpr uint32_t W3_WK_UB     = 76800u;  // 32,768 B (2x16 KiB unpack)
        constexpr uint32_t W3_PART_UB   = 109568u; //  2,048 B in GU/Down (8,192 B in M_GU FixL0cToUb_F16 mSize=16)
        constexpr uint32_t W3_MDOWN_UB  = 111616u; //  2,048 B M_Down tile (Down only)
        constexpr uint32_t W3_DN_ACC_UB = 113664u; //    512 B Down accH (Down only)
        constexpr uint32_t W3_OUT_UB    = 114688u; //  8,192 B UB-resident Down FP32 acc (Down only!)
        constexpr uint32_t W3_ACC_UB    = 117760u; //  2x512 B GU & M_GU accH (before W3_OUT_UB is live!)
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
#define W3S1_GU_QADDR(Q) (banks[eb] + static_cast<uint64_t>(eGuOffs[((Q) >> 6u)]) + \
                          static_cast<uint64_t>((((Q) >> 2u) & 15u)) * W3_SPAN_B + static_cast<uint64_t>((Q) & 3u) * 12800u)
#define W3S1_DN_QADDR(Q) (banks[eb] + static_cast<uint64_t>(eDnOffs[((Q) >> 5u)]) + \
                          static_cast<uint64_t>((((Q) >> 2u) & 7u)) * W3_SPAN_B + static_cast<uint64_t>((Q) & 3u) * 12800u)

        // 0) Overlap 4-stream hF save (32 KiB UB->L1) with x load (8 KiB GM->UB)!
        DataCopy(rawUb[16384].ReinterpretCast<float>(), gSt[xBaseOff], 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_H_SAVE_L1].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(hF[0].GetPhyAddr()), 0, 2, 512u, 0, 0);
#endif
        SetFlag<HardEvent::MTE3_V>(0);

        WaitFlag<HardEvent::MTE2_V>(0);
        LocalTensor<float> xF  = rawUb[16384].ReinterpretCast<float>();
        LocalTensor<float> xAb = rawUb[24576].ReinterpretCast<float>();
        Abs(xAb, xF, 2048);
        PipeBarrier<PIPE_V>();
        ReduceMax(rawUb[32768].ReinterpretCast<float>(), xAb, rawUb[36864].ReinterpretCast<float>(), 2048, false);
        WaitFlag<HardEvent::MTE3_V>(0);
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
        PipeBarrier<PIPE_V>();

        // Compute [16, 16] FP16 gsum16_in (pure vector, 0 PIPE_ALL, 100% bit-exact!) -> bL1[W3_S1_GSUM_IN_L1]
        Duplicate(rawUb[2048].ReinterpretCast<half>(), static_cast<half>(0.0f), 256);
        Cast(rawUb[8192].ReinterpretCast<half>(), qU, RoundMode::CAST_NONE, 2048);
        PipeBarrier<PIPE_V>();
        Cast(rawUb[12288].ReinterpretCast<float>(), rawUb[8192].ReinterpretCast<half>(), RoundMode::CAST_NONE, 2048);
        PipeBarrier<PIPE_V>();
        VfGrpSum128ToF16Scaled(w3UbF(12288u), w3UbH(2048u), 16u, 0.0625f);
        LocalTensor<int8_t> zU = rawUb[4096].ReinterpretCast<int8_t>();
        Duplicate(zU, static_cast<int8_t>(0), 8192);
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_S1_GSUM_IN_L1].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(w3Ub8(2048u)), 0, 1, 16u, 0, 0);
#endif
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
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        SetFlag<HardEvent::MTE3_MTE2>(2); WaitFlag<HardEvent::MTE3_MTE2>(2);
        constexpr uint32_t GU_SPANS = 128u, GU_QUARTERS = 512u, W3_GU_QB = 12800u;
        constexpr uint32_t W3_WK_GU_UB   = 102400u; // 2x8 KiB ping-pong
        constexpr uint32_t W3_PART_GU_UB = 118784u; // 2 KiB
        constexpr uint32_t W3_ACC_GU_UB  = 120832u; // 2x512 B
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        for (uint32_t pq = 0u; pq < 7u; ++pq) {
            copy_gm_to_ubuf(w3Ub8(pq * W3_GU_QB), W3S1_GU_QADDR(pq), 0, 1, W3_GU_QB / 32u, 0, 0);
            SetFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(pq));
        }
        LoadData2DParams lpA64{}; lpA64.startIndex = 0; lpA64.repeatTimes = 64u; lpA64.srcStride = 1; lpA64.dstGap = 0; lpA64.ifTranspose = false;
        LoadData(aL0, aL1, lpA64);
        SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        LoadFbufOnce(sDiv512);
        SetFlag<HardEvent::V_MTE2>(7);
        SetFlag<HardEvent::MTE1_MTE3>(0); SetFlag<HardEvent::MTE1_MTE3>(1);
        SetFlag<HardEvent::MTE3_V>(0);    SetFlag<HardEvent::MTE3_V>(1);
        SetFlag<HardEvent::MTE3_V>(2);    SetFlag<HardEvent::MTE3_V>(3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        for (uint32_t sp = 0u; sp < GU_SPANS; ++sp) {
            uint32_t spPP = sp & 1u, prevPP = spPP ^ 1u;
            uint32_t s4Span = W3_S4_L1 + spPP * 65536u, prevS4 = W3_S4_L1 + prevPP * 65536u;
            uint32_t sOffSp = w3SOff(sp % 3u);

            if (sp * 4u + 7u < GU_QUARTERS) {
                uint32_t pfQ0 = sp * 4u + 7u;
                uint8_t pfS0 = static_cast<uint8_t>(pfQ0 & 7u);
                WaitFlag<HardEvent::V_MTE2>(pfS0);
                copy_gm_to_ubuf(w3Ub8(static_cast<uint32_t>(pfS0) * W3_GU_QB), W3S1_GU_QADDR(pfQ0), 0, 1, W3_GU_QB / 32u, 0, 0);
                SetFlag<HardEvent::MTE2_V>(pfS0);
            }

            if (sp >= 2u) {
                uint32_t sp2 = sp - 2u, p2 = sp2 & 1u, loc2 = sp2 & 15u;
                event_t p2Ev = (p2 == 0u) ? EVENT_ID0 : EVENT_ID1;
                wait_flag(PIPE_M, PIPE_FIX, p2Ev);
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                FixL0cToUb_Direct(rawUb[W3_PART_GU_UB].ReinterpretCast<half>(), cL0[p2 * C_ELEMS], 4u);
                set_flag(PIPE_FIX, PIPE_M, p2Ev);
                set_flag(PIPE_FIX, PIPE_V, p2Ev); wait_flag(PIPE_FIX, PIPE_V, p2Ev);
                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

                uint32_t gSlot = (loc2 >> 2u) & 1u;
                uint8_t  gEv   = static_cast<uint8_t>(gSlot);
                uint32_t accOff = W3_ACC_GU_UB + gSlot * 512u;
                uint32_t sOff2 = w3SOff(sp2 % 3u);
                if ((loc2 & 3u) == 0u) {
                    WaitFlag<HardEvent::MTE3_V>(gEv);
                    VfDrainW3_F16_Init(w3UbH(accOff), w3UbH(W3_PART_GU_UB), w3UbH(sOff2), 1u);
                } else {
                    VfDrainW3_F16_Acc (w3UbH(accOff), w3UbH(W3_PART_GU_UB), w3UbH(sOff2), 1u);
                }
                PipeBarrier<PIPE_V>();
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                if ((loc2 & 3u) == 3u) {
                    SetFlag<HardEvent::V_MTE3>(gEv); WaitFlag<HardEvent::V_MTE3>(gEv);
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_GU_L1 + ((sp2 >> 4u) * 4u + (loc2 >> 2u)) * 512u].GetPhyAddr()),
                                      w3Ub8(accOff), 0, 1, 16u, 0, 0);
                    SetFlag<HardEvent::MTE3_V>(gEv);
                }
            }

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

            w3WaitEv3<HardEvent::MTE1_MTE3>(spPP);
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint32_t qIdx = sp * 4u + q;
                uint8_t slot = static_cast<uint8_t>(qIdx & 7u);
                if (q > 0u && (qIdx + 7u) < GU_QUARTERS) {
                    uint32_t pfQ = qIdx + 7u;
                    uint8_t pfS = static_cast<uint8_t>(pfQ & 7u);
                    WaitFlag<HardEvent::V_MTE2>(pfS);
                    copy_gm_to_ubuf(w3Ub8(static_cast<uint32_t>(pfS) * W3_GU_QB), W3S1_GU_QADDR(pfQ), 0, 1, W3_GU_QB / 32u, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(pfS);
                }
                WaitFlag<HardEvent::MTE2_V>(slot);
                uint32_t qSrc = static_cast<uint32_t>(slot) * W3_GU_QB;
                WaitFlag<HardEvent::MTE3_V>(2);
                VfUnpackW3_8K<false>(w3Ub8(W3_WK_GU_UB), w3Ub8(qSrc), w3UbH(sOffSp + q * 512u));
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Span + q * 16384u].GetPhyAddr()),
                                  w3Ub8(W3_WK_GU_UB), 0, 1, 256u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(2);

                WaitFlag<HardEvent::MTE3_V>(3);
                VfUnpackW3_8K<true>(w3Ub8(W3_WK_GU_UB + 8192u), w3Ub8(qSrc + 6144u), w3UbH(sOffSp + q * 512u));
                SetFlag<HardEvent::V_MTE2>(slot);
                SetFlag<HardEvent::V_MTE3>(3); WaitFlag<HardEvent::V_MTE3>(3);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Span + q * 16384u + 8192u].GetPhyAddr()),
                                  w3Ub8(W3_WK_GU_UB + 8192u), 0, 1, 256u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(3);
            }
            w3SetEv3<HardEvent::MTE3_MTE1>(spPP);

            if (sp >= 112u && sp < 120u) {
                uint32_t mek = sp - 112u;
                CopyGmToL1_Fast(bL1[W3_MTAIL_L1 + mek * 32768u], banks[eb] + static_cast<uint64_t>(eGuOffs[mek]) + W3_MT_OFF, 32768u);
                if (mek == 7u) SetFlag<HardEvent::MTE2_MTE1>(5);
            }
        }
        {
            uint32_t spA = GU_SPANS - 2u, spB = GU_SPANS - 1u;
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            FixL0cToUb_Direct(rawUb[W3_PART_GU_UB].ReinterpretCast<half>(), cL0[0], 4u);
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

            VfDrainW3_F16_Acc(w3UbH(W3_ACC_GU_UB + 512u), w3UbH(W3_PART_GU_UB), w3UbH(w3SOff(spA % 3u)), 1u);
            PipeBarrier<PIPE_V>(); set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            FixL0cToUb_Direct(rawUb[W3_PART_GU_UB].ReinterpretCast<half>(), cL0[C_ELEMS], 4u);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
            VfDrainW3_F16_Acc(w3UbH(W3_ACC_GU_UB + 512u), w3UbH(W3_PART_GU_UB), w3UbH(w3SOff(spB % 3u)), 1u);
            PipeBarrier<PIPE_V>(); set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[W3_GU_L1 + 31u * 512u].GetPhyAddr()),
                              w3Ub8(W3_ACC_GU_UB + 512u), 0, 1, 16u, 0, 0);
            SetFlag<HardEvent::MTE3_V>(1);
        }
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        for (uint8_t _e = 0u; _e < 8u; ++_e) WaitFlag<HardEvent::V_MTE2>(_e);
        WaitFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(1);
        WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::MTE3_V>(2);    WaitFlag<HardEvent::MTE3_V>(3);
        SetFlag<HardEvent::MTE3_MTE1>(0);  WaitFlag<HardEvent::MTE3_MTE1>(0);

        // 2) Post-GU M_Gate/M_Up double-buffered pipelined MMAD.f162f16 (0 GM stalls! 100% bit-exact!)
        WaitFlag<HardEvent::MTE2_MTE1>(5);
        {
            auto caH = aBufL0.Get<half>();
            auto cbH = bBufL0.Get<half>();
            auto ccH = cBufL0.Get<half>();
            LoadData2DParams lp1{}; lp1.srcStride = 1; lp1.repeatTimes = 1;
            LoadData(caH, bL1Half[W3_S1_GSUM_IN_L1 >> 1u], lp1);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
            LoadData2DParams lp16{}; lp16.srcStride = 1; lp16.repeatTimes = 16;
            MmadParams mm{}; mm.m = 16u; mm.k = 16u; mm.n = 256u; mm.cmatrixInitVal = true;
            SetFlag<HardEvent::FIX_M>(0);  SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::V_MTE1>(2); SetFlag<HardEvent::V_MTE1>(3);
            for (uint32_t t = 0u; t < 32u; ++t) {
                uint32_t pp = t & 1u;
                uint8_t pe = static_cast<uint8_t>(pp);
                uint8_t se = static_cast<uint8_t>(2u + pp);
                uint32_t ek = t >> 2u, nt = t & 3u;
                if (t > 0u) {
                    uint32_t p = t - 1u, ppp = p & 1u;
                    uint8_t ppe = static_cast<uint8_t>(ppp);
                    uint8_t pse = static_cast<uint8_t>(2u + ppp);
                    WaitFlag<HardEvent::M_FIX>(ppe);
                    FixL0cToUb_F16(w3UbH(W3_PART_UB), ppp * C_ELEMS, 4u);
                    SetFlag<HardEvent::FIX_M>(ppe);
                    WaitFlag<HardEvent::MTE1_V>(pse);
                    VfAddMGuScaleF32(w3UbH(W3_ACC_UB + ppp * 512u), w3UbH(W3_PART_UB), w3UbF(p * 256u * 4u), finalScale);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE1>(pse);
                }
                LoadData(cbH[pp * 16384u], bL1Half[(W3_MTAIL_L1 + ek * 32768u + nt * 8192u) >> 1u], lp16);
                SetFlag<HardEvent::MTE1_M>(pe);
                WaitFlag<HardEvent::V_MTE1>(se);
                CopyL1ToUb_Fast(rawUb[W3_ACC_UB + pp * 512u], bL1[W3_GU_L1 + t * 512u], 16u);
                SetFlag<HardEvent::MTE1_V>(se);
                WaitFlag<HardEvent::FIX_M>(pe);
                WaitFlag<HardEvent::MTE1_M>(pe);
                Mmad(ccH[pp * C_ELEMS], caH, cbH[pp * 16384u], mm);
                SetFlag<HardEvent::M_FIX>(pe);
            }
            {
                WaitFlag<HardEvent::M_FIX>(1);
                FixL0cToUb_F16(w3UbH(W3_PART_UB), C_ELEMS, 4u);
                SetFlag<HardEvent::FIX_M>(1);
                WaitFlag<HardEvent::MTE1_V>(3);
                VfAddMGuScaleF32(w3UbH(W3_ACC_UB + 512u), w3UbH(W3_PART_UB), w3UbF(31u * 256u * 4u), finalScale);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE1>(3);
            }
            WaitFlag<HardEvent::FIX_M>(0);  WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3);
            SetFlag<HardEvent::MTE1_MTE2>(5); WaitFlag<HardEvent::MTE1_MTE2>(5);
        }
        // Launch all 8x16K M_Down preloads NOW (100% hidden behind SwiGLU + quant + gAct + aL1 scatter!)
        for (uint32_t ek = 0u; ek < 8u; ++ek) {
            CopyGmToL1_Fast(bL1[W3_MTAIL_L1 + ek * 16384u], banks[eb] + static_cast<uint64_t>(eGuOffs[ek]) + W3_MT_OFF + 32768u, 16384u);
        }
        SetFlag<HardEvent::MTE2_MTE1>(5);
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
        PipeBarrier<PIPE_V>();

        // Pure-vector 1-VF gAct[8][4] (1 PIPE_ALL total, 0 scalar pack loop, 100% bit-exact!)
        {
            LocalTensor<half>  hAll = rawUb[8192].ReinterpretCast<half>();
            LocalTensor<float> fAll = rawUb[16384].ReinterpretCast<float>();
            Cast(hAll, qAll, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            Cast(fAll, hAll, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            VfGrpSum128ToF16Scaled(w3UbF(16384u), w3UbH(5632u), 32u, 0.0625f);
            PipeBarrier<PIPE_ALL>();
        }
        half gAct[8][4];
        {
            LocalTensor<half> ph = rawUb[5632].ReinterpretCast<half>();
            for (uint32_t ek = 0u; ek < 8u; ++ek)
                for (uint32_t g = 0u; g < 4u; ++g) gAct[ek][g] = ph.GetValue(ek * 4u + g);
        }

        for (uint32_t ek = 0u; ek < 8u; ++ek) {
            for (uint32_t g = 0u; g < 4u; ++g) {
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[ek * 8192u + g * 2080u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qAll[ek * 512u + g * 128u].GetPhyAddr()),
                                  0, 4, 1, 0, 15);
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        SetFlag<HardEvent::MTE3_MTE2>(2); WaitFlag<HardEvent::MTE3_MTE2>(2);
        constexpr uint32_t DN_SPANS = 64u, DN_QUARTERS = 256u, W3_Q_B = 12800u;
        for (uint32_t pq = 0u; pq < 5u; ++pq) {
            copy_gm_to_ubuf(w3Ub8(pq * W3_Q_B), W3S1_DN_QADDR(pq), 0, 1, W3_Q_B / 32u, 0, 0);
            SetFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(pq));
        }
        LoadData2DParams lpADn{}; lpADn.startIndex = 0; lpADn.repeatTimes = 128u; lpADn.srcStride = 1; lpADn.dstGap = 0; lpADn.ifTranspose = false;
        LoadData(aL0, aL1, lpADn);
        SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);

        if (initFromLoL1) {
            CopyL1ToUb_Fast(rawUb[W3_OUT_UB], bLoL1[0], 256u);
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
        } else {
            Duplicate(rawUb[W3_OUT_UB].ReinterpretCast<float>(), 0.0f, 2048);
            PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::MTE2_MTE1>(5);
        LoadFbufOnce(sDiv512);
        SetFlag<HardEvent::V_MTE2>(5);
        SetFlag<HardEvent::MTE1_MTE3>(0); SetFlag<HardEvent::MTE1_MTE3>(1);
        SetFlag<HardEvent::MTE3_V>(2);    SetFlag<HardEvent::MTE3_V>(3);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        for (uint32_t sp = 0u; sp < DN_SPANS; ++sp) {
            uint32_t spPP = sp & 1u, prevPP = spPP ^ 1u;
            uint32_t s4Span = W3_S4_L1 + spPP * 65536u, prevS4 = W3_S4_L1 + prevPP * 65536u;
            uint32_t sOffSp = w3SOff(sp % 3u);

            if (sp * 4u + 5u < DN_QUARTERS) {
                uint32_t pfQ0 = sp * 4u + 5u;
                uint8_t pfS0 = static_cast<uint8_t>(pfQ0 % 6u);
                WaitFlag<HardEvent::V_MTE2>(pfS0);
                copy_gm_to_ubuf(w3Ub8(static_cast<uint32_t>(pfS0) * W3_Q_B), W3S1_DN_QADDR(pfQ0), 0, 1, W3_Q_B / 32u, 0, 0);
                SetFlag<HardEvent::MTE2_V>(pfS0);
            }

            if (sp >= 2u) {
                uint32_t sp2 = sp - 2u, p2 = sp2 & 1u, ek2 = sp2 >> 3u, nt2 = sp2 & 7u;
                event_t p2Ev = (p2 == 0u) ? EVENT_ID0 : EVENT_ID1;
                wait_flag(PIPE_M, PIPE_FIX, p2Ev);
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[p2 * C_ELEMS], 4u);
                set_flag(PIPE_FIX, PIPE_M, p2Ev);
                set_flag(PIPE_FIX, PIPE_V, p2Ev); wait_flag(PIPE_FIX, PIPE_V, p2Ev);
                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                CopyL1ToUb_Fast(rawUb[W3_MDOWN_UB], bL1[W3_MTAIL_L1 + ek2 * 16384u + nt2 * 2048u], 64u);
                SetFlag<HardEvent::MTE1_V>(4);
                uint32_t sOff2 = w3SOff(sp2 % 3u);
                VfDrainW3_F16_Init(w3UbH(W3_DN_ACC_UB), w3UbH(W3_PART_UB), w3UbH(sOff2), 1u);
                WaitFlag<HardEvent::MTE1_V>(4);
                PipeBarrier<PIPE_V>();
                VfAddMDownAxpyF32(w3UbH(W3_DN_ACC_UB), w3UbH(W3_MDOWN_UB), w3UbF(W3_OUT_UB + nt2 * 1024u),
                                  gAct[ek2][0], gAct[ek2][1], gAct[ek2][2], gAct[ek2][3], expScales[ek2]);
                PipeBarrier<PIPE_V>();
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            }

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

            w3WaitEv3<HardEvent::MTE1_MTE3>(spPP);
            for (uint32_t qLoc = 0u; qLoc < 4u; ++qLoc) {
                uint32_t qIdx = sp * 4u + qLoc;
                uint8_t slot = static_cast<uint8_t>(qIdx % 6u);
                if (qLoc > 0u && (qIdx + 5u) < DN_QUARTERS) {
                    uint32_t pfQ = qIdx + 5u;
                    uint8_t pfS = static_cast<uint8_t>(pfQ % 6u);
                    WaitFlag<HardEvent::V_MTE2>(pfS);
                    copy_gm_to_ubuf(w3Ub8(static_cast<uint32_t>(pfS) * W3_Q_B), W3S1_DN_QADDR(pfQ), 0, 1, W3_Q_B / 32u, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(pfS);
                }
                WaitFlag<HardEvent::MTE2_V>(slot);
                uint32_t wkOff = W3_WK_UB + (qLoc & 1u) * 16384u;
                uint8_t wkEv = static_cast<uint8_t>(2u + (qLoc & 1u));
                WaitFlag<HardEvent::MTE3_V>(wkEv);
                VfUnpackW3_16K_S(w3Ub8(wkOff), w3Ub8(static_cast<uint32_t>(slot) * W3_Q_B), w3UbH(sOffSp + qLoc * 512u));
                SetFlag<HardEvent::V_MTE2>(slot);
                SetFlag<HardEvent::V_MTE3>(wkEv); WaitFlag<HardEvent::V_MTE3>(wkEv);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[s4Span + qLoc * 16384u].GetPhyAddr()),
                                  w3Ub8(wkOff), 0, 1, 512u, 0, 0);
                SetFlag<HardEvent::MTE3_V>(wkEv);
            }
            w3SetEv3<HardEvent::MTE3_MTE1>(spPP);
        }
        // Down Epilogue: spA = 62 (ek=7, nt=6), spB = 63 (ek=7, nt=7)
        {
            uint32_t spA = DN_SPANS - 2u, spB = DN_SPANS - 1u;
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[0], 4u);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
            CopyL1ToUb_Fast(rawUb[W3_MDOWN_UB], bL1[W3_MTAIL_L1 + 7u * 16384u + 6u * 2048u], 64u);
            SetFlag<HardEvent::MTE1_V>(4);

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

            VfDrainW3_F16_Init(w3UbH(W3_DN_ACC_UB), w3UbH(W3_PART_UB), w3UbH(w3SOff(spA % 3u)), 1u);
            WaitFlag<HardEvent::MTE1_V>(4);
            PipeBarrier<PIPE_V>();
            VfAddMDownAxpyF32(w3UbH(W3_DN_ACC_UB), w3UbH(W3_MDOWN_UB), w3UbF(W3_OUT_UB + 6u * 1024u),
                              gAct[7][0], gAct[7][1], gAct[7][2], gAct[7][3], expScales[7]);
            PipeBarrier<PIPE_V>(); set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            FixL0cToUb_Direct(rawUb[W3_PART_UB].ReinterpretCast<half>(), cL0[C_ELEMS], 4u);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
            CopyL1ToUb_Fast(rawUb[W3_MDOWN_UB], bL1[W3_MTAIL_L1 + 7u * 16384u + 7u * 2048u], 64u);
            SetFlag<HardEvent::MTE1_V>(4);
            VfDrainW3_F16_Init(w3UbH(W3_DN_ACC_UB), w3UbH(W3_PART_UB), w3UbH(w3SOff(spB % 3u)), 1u);
            WaitFlag<HardEvent::MTE1_V>(4);
            PipeBarrier<PIPE_V>();
            VfAddMDownAxpyF32(w3UbH(W3_DN_ACC_UB), w3UbH(W3_MDOWN_UB), w3UbF(W3_OUT_UB + 7u * 1024u),
                              gAct[7][0], gAct[7][1], gAct[7][2], gAct[7][3], expScales[7]);
            PipeBarrier<PIPE_V>(); set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        }
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        for (uint8_t _e = 0u; _e < 6u; ++_e) WaitFlag<HardEvent::V_MTE2>(_e);
        WaitFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(1);
        WaitFlag<HardEvent::MTE3_V>(2);    WaitFlag<HardEvent::MTE3_V>(3);
#endif
#undef W3S1_GU_HADDR
#undef W3S1_DN_HADDR
#undef W3S1_GU_QADDR
#undef W3S1_DN_QADDR

        // 4) Publish SCR_BLK directly from W3_OUT_UB & restore 4-stream hF (32 KiB) in parallel!
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(gSt[SCR_BLK], rawUb[W3_OUT_UB].ReinterpretCast<float>(), 2048u);
        CopyL1ToUb_Fast(hF[0], bL1[W3_H_SAVE_L1], 1024u);
        SetFlag<HardEvent::MTE1_V>(0);    WaitFlag<HardEvent::MTE1_V>(0);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    //   - 8ch sh_gate + 8ch sh_up -> bridge-prefetch sh_down[0..4] -> in-UB SwiGLU -> 8ch sh_down -> bLoL1[0..8191]!
    __aicore__ __attribute__((noinline)) void RunSharedExpert_W8_G256_S1(
            uint32_t tb, uint32_t shGateOff, uint32_t shGOff, uint32_t shUOff, uint32_t shDOff,
            float& shGateValOut, uint32_t routerOff = 0xFFFFFFFFu) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 128u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, W8_CHUNK = 132096u, C_ELEMS = 4096u, RING_N = 6u;
        const bool fuseRtr = (routerOff != 0xFFFFFFFFu);
        const uint32_t totalEndCh = fuseRtr ? 28u : 24u;
        GM_ADDR gGu0 = banks[tb] + shGOff;
        GM_ADDR gGu1 = banks[tb] + shUOff;
        GM_ADDR gDn  = banks[tb] + shDOff;
        GM_ADDR gRtr = fuseRtr ? (banks[tb] + routerOff) : gDn;
        GlobalTensor<float> gShG;
        gShG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + shGateOff), 2048u);
#define SH1_W8_ADDR(CH) (((CH) < 8u)  ? (gGu0 + static_cast<uint64_t>(CH) * W8_CHUNK) : \
                        (((CH) < 16u) ? (gGu1 + static_cast<uint64_t>((CH) - 8u) * W8_CHUNK) : \
                        (((CH) < 24u) ? (gDn  + static_cast<uint64_t>((CH) - 16u) * W8_CHUNK) : \
                                        (gRtr + static_cast<uint64_t>((CH) - 24u) * W8_CHUNK))))

        DataCopy(workF[0],    gSt[SCR_X], 2048u);
        DataCopy(workF[2048], gShG[0],    2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        CopyGmToL1_Fast(bL1[0u], SH1_W8_ADDR(0u), W8_CHUNK);
        SetFlag<HardEvent::MTE2_MTE1>(0);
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
        for (uint32_t p = 1u; p < RING_N - 1u; ++p) {
            CopyGmToL1_Fast(bL1[p * W8_CHUNK], SH1_W8_ADDR(p), W8_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));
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
    FixL0cToUb_Direct(partialH[_pp * 1024u], cL0[_pp * C_ELEMS], 4u); \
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
    __ubuf__ half*  _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 1024u].GetPhyAddr()); \
    __ubuf__ half*  _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()); \
    __ubuf__ float* _ac = reinterpret_cast<__ubuf__ float*>(auxF[_nt * N_TILE].GetPhyAddr()); \
    if      (_bId == 0u) { VfDrainW8_S1_Axpy<0u>(_pb, _sb, _ac, xScGu); } \
    else if (_bId == 7u) { VfDrainW8_S1_Axpy<2u>(_pb, _sb, _ac, xScGu); } \
    else                 { VfDrainW8_S1_Axpy<1u>(_pb, _sb, _ac, xScGu); } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
} while (0)

        for (uint32_t ch = 0u; ch < 16u; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch <= 11u) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], SH1_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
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
        for (uint32_t dnP = 1u; dnP < RING_N - 1u; ++dnP) {
            uint32_t dCh = 16u + dnP;
            uint32_t dSlot = dCh % RING_N;
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(dSlot));
            CopyGmToL1_Fast(bL1[dSlot * W8_CHUNK], SH1_W8_ADDR(dCh), W8_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(dSlot));
        }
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
    FixL0cToUb_Direct(partialH[_pp * 1024u], cL0[_pp * C_ELEMS], 4u); \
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
    __ubuf__ half*  _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 1024u].GetPhyAddr()); \
    __ubuf__ half*  _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()); \
    __ubuf__ float* _ac = reinterpret_cast<__ubuf__ float*>(auxF[_nt * N_TILE].GetPhyAddr()); \
    if (_bId == 0u) { VfDrainW8_S1_Axpy<0u>(_pb, _sb, _ac, dnScale); } \
    else            { VfDrainW8_S1_Axpy<2u>(_pb, _sb, _ac, dnScale); } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
} while (0)

        for (uint32_t ch = 16u; ch < 24u; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < totalEndCh) {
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

        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bLoL1[0].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(auxF[0].GetPhyAddr()), 0, 1, 256u, 0, 0);
#endif
        SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);

        if (fuseRtr) {
            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(0);  SetFlag<HardEvent::FIX_M>(1);
            LoadData2DParams lpA64R{}; lpA64R.startIndex = 0; lpA64R.repeatTimes = 64u; lpA64R.srcStride = 1; lpA64R.dstGap = 0; lpA64R.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpA64R);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
#define SH1_RTR_FIX(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 1024u], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)
#define SH1_RTR_VEC(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half*  _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 1024u].GetPhyAddr()); \
    __ubuf__ half*  _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()); \
    __ubuf__ float* _ac = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr()); \
    if      (_p == 0u) { VfDrainW8_S1_Router<0u>(_pb, _sb, _ac, xScGu); } \
    else if (_p == 7u) { VfDrainW8_S1_Router<2u>(_pb, _sb, _ac, xScGu); } \
    else               { VfDrainW8_S1_Router<1u>(_pb, _sb, _ac, xScGu); } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
} while (0)
            for (uint32_t ch = 24u; ch < 28u; ++ch) {
                uint32_t l1pp = ch % RING_N;
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
                for (uint32_t b = 0u; b < 2u; ++b) {
                    uint32_t bi = (ch - 24u) * 2u + b;
                    uint32_t pp = bi & 1u;
                    uint8_t pEvt = static_cast<uint8_t>(pp);
                    uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                    if (bi > 0u) { SH1_RTR_FIX(bi - 1u); }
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
                        reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bi * 4096u),
                        reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                        M, K_BURST, N_TILE, 0, 0, 0, false, false, true);
#endif
                    WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                        reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bi * 4096u + 2048u),
                        reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                        M, K_BURST, N_TILE, 0, 0, 0, false, false, false);
#endif
                    SetFlag<HardEvent::M_FIX>(pEvt);
                    if (bi > 0u) { SH1_RTR_VEC(bi - 1u); }
                }
                SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
            }
            SH1_RTR_FIX(7u);
            SH1_RTR_VEC(7u);
#undef SH1_RTR_FIX
#undef SH1_RTR_VEC
        }
#undef SH1_W8_ADDR
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
    }

    __aicore__ __attribute__((noinline)) void RunMoe(uint32_t tb, uint32_t eb, uint32_t shFmt, uint32_t rFmt,
                                                     uint32_t eGuFmt, uint32_t eDnFmt,
                                                     uint32_t shGateOff, uint32_t shGOff, uint32_t shUOff, uint32_t shDOff,
                                                     uint32_t routerOff, uint32_t expBaseOff, uint32_t expStride,
                                                     uint32_t expUpOff, uint32_t expDnOff) {
        int64_t tMoeSh0 = GetSystemCycle();
        const bool kidlvMbEarly = (cmdHdr.GetValue(19) & 128) != 0;
        float shGateVal = 0.0f;
        if (!kidlvMbEarly) {
            RunSharedExpert_W8_G256_S1(tb, shGateOff, shGOff, shUOff, shDOff, shGateVal, routerOff);
        } else {
            GemvW8_G256_Batch(tb, routerOff, 1u, 4u, SCR_X, 2048u, SCR_Y_TMP, 256u, 1u, false, 0u, 1.0f);
            DataCopy(auxF[0], gSt[SCR_Y_TMP], 256u);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        }
        int64_t tR0 = GetSystemCycle();
        if (cmdHdr.GetValue(18) == 0) pmu[5] += GetSystemCycle() - tR0;

        int64_t t1 = GetSystemCycle();
        bool kidlvMb = kidlvMbEarly;
        if (kidlvMb) {
            GlobalTensor<float>   gYF; gYF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), 11264u);
            GlobalTensor<int32_t> gYI; gYI.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y_out), 11264u);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gYF[8256u], auxF[0], 256u);
            PipeBarrier<PIPE_ALL>();
            uint32_t seqK = MbSend(13, 0, 1, cmdHdr.GetValue(1), 1u);
            RunSharedExpert_W8_G256_S1(tb, shGateOff, shGOff, shUOff, shDOff, shGateVal);
            if (!MbWait(seqK)) { pmu[5] = -1; return; }
            PipeBarrier<PIPE_ALL>();
            LocalTensor<int32_t> rxI = auxUb.Get<int32_t>()[2992];
            LocalTensor<float>   rxF = auxF[2992];
            DataCopy(rxI, gYI[9280u], 16u);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t k = 0; k < 8u; ++k) {
                topE[k] = rxI.GetValue(k);
                if (topE[k] < 0 || topE[k] >= layerCmd.GetValue(18) / static_cast<int32_t>(expStride)) {
                    pmu[5] = -1;
                    return;
                }
                topW[k] = rxF.GetValue(8u + k);
            }
            { int64_t txRtE = GetSystemCycle(); if (cmdHdr.GetValue(18) == 0) pmu[5] += txRtE - t1; if (cmdHdr.GetValue(18) == 2) xray[12] += txRtE - tR0; }
        } else {
        {
            __ubuf__ float* scores  = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
            __ubuf__ float* winners = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t n = 64u, one = 1u;
                Reg::MaskReg all   = Reg::UpdateMask<float>(n);
                Reg::MaskReg first = Reg::UpdateMask<float>(one);
                Reg::RegTensor<float> v0, v1, v2, v3, id0, id1, id2, id3;
                Reg::RegTensor<float> left, right, peak, peakAll, idx, idxAll, sentinel, removed;
                Reg::MaskReg m0, m1, m2, m3;
                Reg::LoadAlign(v0, scores);        Reg::LoadAlign(v1, scores + 64u);
                Reg::LoadAlign(v2, scores + 128u); Reg::LoadAlign(v3, scores + 192u);
                Reg::Max(left, v0, v1, all); Reg::Max(right, v2, v3, all); Reg::Max(left, left, right, all);
                Reg::Reduce<Reg::ReduceType::MAX>(peak, left, all);
                Reg::Duplicate(peakAll, peak, all);
                Reg::Sub(v0, v0, peakAll, all); Reg::Sub(v1, v1, peakAll, all);
                Reg::Sub(v2, v2, peakAll, all); Reg::Sub(v3, v3, peakAll, all);
                Reg::Exp(v0, v0, all); Reg::Exp(v1, v1, all); Reg::Exp(v2, v2, all); Reg::Exp(v3, v3, all);
                Reg::Arange<float>(id0, 0.0f);
                Reg::Adds(id1, id0, 64.0f, all); Reg::Adds(id2, id0, 128.0f, all); Reg::Adds(id3, id0, 192.0f, all);
                Reg::Duplicate(sentinel, 256.0f, all);
                Reg::Duplicate(removed, -2.0f, all);
                #pragma nounroll
                for (uint16_t rank = 0; rank < 8u; ++rank) {
                    Reg::Max(left, v0, v1, all); Reg::Max(right, v2, v3, all); Reg::Max(left, left, right, all);
                    Reg::Reduce<Reg::ReduceType::MAX>(peak, left, all);
                    Reg::Duplicate(peakAll, peak, all);
                    Reg::Compare<float, CMPMODE::EQ>(m0, v0, peakAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m1, v1, peakAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m2, v2, peakAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m3, v3, peakAll, all);
                    Reg::Select(left, id3, sentinel, m3);
                    Reg::Select(left, id2, left, m2);
                    Reg::Select(left, id1, left, m1);
                    Reg::Select(left, id0, left, m0);
                    Reg::Reduce<Reg::ReduceType::MIN>(idx, left, all);
                    Reg::StoreAlign(winners + rank * 16u,      idx,  first);
                    Reg::StoreAlign(winners + rank * 16u + 8u, peak, first);
                    Reg::Duplicate(idxAll, idx, all);
                    Reg::Compare<float, CMPMODE::EQ>(m0, id0, idxAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m1, id1, idxAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m2, id2, idxAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m3, id3, idxAll, all);
                    Reg::Select(v0, removed, v0, m0); Reg::Select(v1, removed, v1, m1);
                    Reg::Select(v2, removed, v2, m2); Reg::Select(v3, removed, v3, m3);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        float wSum = 0.0f;
        for (uint32_t k = 0; k < 8u; ++k) {
            int32_t eid = static_cast<int32_t>(smF.GetValue(k * 16u));
            if (eid < 0 || eid >= 256) { pmu[5] = -1; return; }
            topE[k] = eid;
            topW[k] = smF.GetValue(k * 16u + 8u);
            wSum += topW[k];
        }
        float invWSum = (wSum > 1e-12f) ? (1.0f / wSum) : 0.125f;
        for (uint32_t k = 0; k < 8u; ++k) topW[k] *= invWSum;
        { int64_t txRtE = GetSystemCycle(); if (cmdHdr.GetValue(18) == 0) pmu[5] += txRtE - t1; }
        }
        int64_t tMoeW30 = GetSystemCycle();
        if (cmdHdr.GetValue(18) == 2) xray[11] += tMoeW30 - tMoeSh0;
        if (eGuFmt == 11u && eDnFmt == 11u) {
            GemvW3G128_Fused8Exp_GUDown(eb, expBaseOff, expStride, expDnOff, SCR_X, true);
        } else {
            GemvSymW4_B128_Fused8Exp_GUDown(eb, expBaseOff, expStride, expDnOff, SCR_X,
                                            8u, tb, shGOff, shDOff, shGateVal, true);
        }
        if (cmdHdr.GetValue(18) == 2) xray[12] += GetSystemCycle() - tMoeW30;
    }
