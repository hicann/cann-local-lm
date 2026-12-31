    //     and PLE_V[S,2048] into SCR_B_QKVZ (stride 12288), hoists gNk/gNq/gNc/gCw (224 KiB) ONCE into
    //     bL1F, and keeps causal norm/gate/pleHist/dilated-conv/snapshot 100% sequential & bit-exact!
    __aicore__ __attribute__((noinline)) void RunLayer1Ple_Batch(uint32_t startPos, uint32_t S) {
        const uint32_t pleTicket = static_cast<uint32_t>(cmdHdr.GetValue(30));
        if (pleTicket != 0u && !WaitPleReady(pleTicket)) return;
        uint32_t pb     = static_cast<uint32_t>(cmdHdr.GetValue(13));
        uint32_t pOff   = static_cast<uint32_t>(cmdHdr.GetValue(14));
        uint32_t hOff   = static_cast<uint32_t>(cmdHdr.GetValue(15));

        if (S == 1u) {
            for (uint32_t t = 0; t < S; ++t) {
                DataCopy(hF[0],    gSt[SCR_B_H     + t * 8192u], 8192u);
                DataCopy(workF[0], gSt[SCR_B_PLE_E + t * 2048u], 2048u);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gSt[SCR_PLE_E], workF[0], 2048u);
                PipeBarrier<PIPE_ALL>();
                RunLayer1Ple(startPos + t);
                DataCopy(gSt[SCR_B_H + t * 8192u], hF[0], 8192u);
                DataCopy(workF[0], gSt[hOff + ((startPos + t) % 10u) * 8192u], 8192u);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gSt[SCR_B_PLE_RPL + t * 8192u], workF[0], 8192u);
                if (t == 0u) {
                    for (uint32_t sl = 0u; sl < 10u; ++sl) {
                        DataCopy(workF[0], gSt[hOff + sl * 8192u], 8192u);
                        PipeBarrier<PIPE_ALL>();
                        DataCopy(gSt[SCR_B_PLE_SNAP + sl * 8192u], workF[0], 8192u);
                        PipeBarrier<PIPE_ALL>();
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }

        //    Output: SCR_B_QKVZ + t*12288 + [0..8191]=PLE_K[t], [8192..10239]=PLE_V[t] (1x DRAM!)
        int64_t tPle0 = GetSystemCycle();
            GemvW8_G256_Batch(pb, pOff, 40u, 4u, SCR_B_PLE_E, 2048u, SCR_B_QKVZ, 12288u, S, false, 0u, 1.0f);

        // 2) Hoist gNk (32 KiB) + gNq (32 KiB) + gNc (32 KiB) + gCw (128 KiB) = 224 KiB AND 10-slot pleHist (320 KiB) ONCE into bL1F!
        //    bL1F[0..8191]=Nk, [8192..16383]=Nq, [16384..24575]=Nc, [24576..57343]=Cw, [57344..139263]=pleHist[0..9]!
        constexpr uint32_t pleNormBase = 160u * 132096u;
        LocalTensor<float> bL1F = bBufL1.Get<float>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_gm_to_cbuf(
            reinterpret_cast<__cbuf__ void*>(bL1[0].GetPhyAddr()),
            reinterpret_cast<__gm__ void*>(banks[pb] + pOff + pleNormBase),
            0, 7u, 1024u, 0, 0, PAD_NONE);
        copy_gm_to_cbuf(
            reinterpret_cast<__cbuf__ void*>(bL1[229376u].GetPhyAddr()),
            reinterpret_cast<__gm__ void*>(state_gm + static_cast<uint64_t>(hOff) * 4ULL),
            0, 10u, 1024u, 0, 0, PAD_NONE);
#endif
        SetFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::MTE2_MTE1>(0);
        int64_t tPle1 = GetSystemCycle();
        xray24[3] += tPle1 - tPle0;

        for (uint32_t t = 0u; t < S; ++t) {
            uint32_t pos = startPos + t;
            uint32_t sl  = pos % 10u;
            uint32_t histSlotOff = hOff + sl * 8192u;
            DataCopy(hF[0],    gSt[SCR_B_H    + t * 8192u],          8192u);
            DataCopy(workF[0], gSt[SCR_B_QKVZ + t * 12288u],         8192u);
            DataCopy(auxF[0],  gSt[SCR_B_QKVZ + t * 12288u + 8192u], 2048u);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);

            // Sub-phase A: Single-VF RMSNorm(K) + RMSNorm(h) + dot + signed_sqrt + sigmoid + PLE_G (in-place workF!) + RMSNorm(PLE_G)
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t c0 = s * 2048u;
                CopyL1ToUb_Fast(partialF[0],    bL1F[0u     + c0], 256u);
                CopyL1ToUb_Fast(partialF[2048], bL1F[8192u  + c0], 256u);
                CopyL1ToUb_Fast(smF[0],         bL1F[16384u + c0], 256u);
                SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                {
                    __ubuf__ float* _k  = reinterpret_cast<__ubuf__ float*>(workF[c0].GetPhyAddr());
                    __ubuf__ float* _h  = reinterpret_cast<__ubuf__ float*>(hF[c0].GetPhyAddr());
                    __ubuf__ float* _v  = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
                    __ubuf__ float* _w  = reinterpret_cast<__ubuf__ float*>(partialF[0].GetPhyAddr());
                    __ubuf__ float* _sm = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                        Reg::MaskReg ge0;
                        Reg::RegTensor<float> x0, h0, sk, sq, r0v, scK, scQ, w0, w1, dot, dv, adv, sqv, nsq, sdv, gv0, gvV, vZero, vOne;
                        Reg::Duplicate(vZero, 0.0f, m1);
                        Reg::Duplicate(vOne,  1.0f, m1);
                        Reg::LoadAlign(x0, _k); Reg::Mul(sk, x0, x0, m64);
                        Reg::LoadAlign(h0, _h); Reg::Mul(sq, h0, h0, m64);
                        #pragma nounroll
                        for (uint16_t i = 1; i < 32u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _k + o); Reg::Mula(sk, x0, x0, m64);
                            Reg::LoadAlign(h0, _h + o); Reg::Mula(sq, h0, h0, m64);
                        }
                        Reg::Reduce<Reg::ReduceType::SUM>(r0v, sk, m64);
                        Reg::Muls(r0v, r0v, 1.0f / 2048.0f, m1); Reg::Adds(r0v, r0v, 1e-6f, m1);
                        Reg::Sqrt(r0v, r0v, m1); Reg::Div(r0v, vOne, r0v, m1); Reg::Duplicate(scK, r0v, m64);

                        Reg::Reduce<Reg::ReduceType::SUM>(r0v, sq, m64);
                        Reg::Muls(r0v, r0v, 1.0f / 2048.0f, m1); Reg::Adds(r0v, r0v, 1e-6f, m1);
                        Reg::Sqrt(r0v, r0v, m1); Reg::Div(r0v, vOne, r0v, m1); Reg::Duplicate(scQ, r0v, m64);

                        Reg::Duplicate(dot, 0.0f, m64);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 32u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _k + o); Reg::LoadAlign(w0, _w + o);
                            Reg::Mul(x0, x0, scK, m64); Reg::Mul(x0, x0, w0, m64);
                            Reg::LoadAlign(h0, _h + o); Reg::LoadAlign(w1, _w + 2048u + o);
                            Reg::Mul(h0, h0, scQ, m64); Reg::Mul(h0, h0, w1, m64);
                            Reg::Mula(dot, x0, h0, m64);
                        }
                        Reg::Reduce<Reg::ReduceType::SUM>(dv, dot, m64);
                        Reg::Muls(dv, dv, 0.0220970869f, m1);
                        Reg::Abs(adv, dv, m1);
                        Reg::Maxs(adv, adv, 1e-6f, m1);
                        Reg::Sqrt(sqv, adv, m1);
                        Reg::Neg(nsq, sqv, m1);
                        Reg::Compare<float, CMPMODE::GE>(ge0, dv, vZero, m1);
                        Reg::Select(sdv, sqv, nsq, ge0);
                        Reg::Maxs(sdv, sdv, -40.0f, m1); Reg::Mins(sdv, sdv, 40.0f, m1);
                        Reg::Neg(sdv, sdv, m1);          Reg::Exp(sdv, sdv, m1);
                        Reg::Adds(sdv, sdv, 1.0f, m1);   Reg::Div(gv0, vOne, sdv, m1);
                        Reg::Duplicate(gvV, gv0, m64);

                        Reg::LoadAlign(x0, _v); Reg::Mul(x0, x0, gvV, m64);
                        Reg::StoreAlign(_k, x0, m64);
                        Reg::Mul(sk, x0, x0, m64);
                        #pragma nounroll
                        for (uint16_t i = 1; i < 32u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _v + o); Reg::Mul(x0, x0, gvV, m64);
                            Reg::StoreAlign(_k + o, x0, m64);
                            Reg::Mula(sk, x0, x0, m64);
                        }
                        Reg::Reduce<Reg::ReduceType::SUM>(r0v, sk, m64);
                        Reg::Muls(r0v, r0v, 1.0f / 2048.0f, m1); Reg::Adds(r0v, r0v, 1e-6f, m1);
                        Reg::Sqrt(r0v, r0v, m1); Reg::Div(r0v, vOne, r0v, m1); Reg::Duplicate(scK, r0v, m64);

                        #pragma nounroll
                        for (uint16_t i = 0; i < 32u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _k + o); Reg::LoadAlign(w0, _sm + o);
                            Reg::Mul(x0, x0, scK, m64); Reg::Mul(x0, x0, w0, m64);
                            Reg::StoreAlign(_sm + 2048u + o, x0, m64);
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(
                    reinterpret_cast<__cbuf__ void*>(bL1[229376u + (sl * 8192u + c0) * 4u].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ void*>(smF[2048].GetPhyAddr()), 0, 1u, 256u, 0u, 0u);
#endif
                DataCopy(gSt[histSlotOff           + c0], smF[2048], 2048u);
                DataCopy(gSt[SCR_B_PLE_RPL + t * 8192u + c0], smF[2048], 2048u);
                SetFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
            }

            // Post-t=0 10-slot pleHist snapshot straight from on-chip bL1F[57344..139263] -> SCR_B_PLE_SNAP (ZERO DRAM reads!)
            if (t == 0u) {
                for (uint32_t k = 0u; k < 10u; ++k) {
                    CopyL1ToUb_Fast(smF[0], bL1F[57344u + k * 8192u], 1024u);
                    SetFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(0);
                    DataCopy(gSt[SCR_B_PLE_SNAP + k * 8192u], smF[0], 8192u);
                    SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
                }
            }

            // Sub-phase B: On-chip 4-tap dilated conv + Single-VF SiLU + PLE_G (already in workF!) + h_wide
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t c0 = s * 2048u;
                CopyL1ToUb_Fast(partialF[0],    bL1F[24576u + 0u * 8192u + c0], 256u);
                CopyL1ToUb_Fast(partialF[2048], bL1F[24576u + 1u * 8192u + c0], 256u);
                for (int32_t k = 0; k < 4; ++k) {
                    int32_t srcT = static_cast<int32_t>(pos) - (3 - k) * 3;
                    if (srcT >= 0) {
                        CopyL1ToUb_Fast(smF[static_cast<uint32_t>(k) * 2048u],
                                        bL1F[57344u + static_cast<uint32_t>(srcT % 10) * 8192u + c0], 256u);
                    }
                }
                SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                for (int32_t k = 0; k < 4; ++k) {
                    int32_t srcT = static_cast<int32_t>(pos) - (3 - k) * 3;
                    if (srcT < 0) {
                        Duplicate(smF[static_cast<uint32_t>(k) * 2048u], 0.0f, 2048);
                    }
                }
                PipeBarrier<PIPE_V>();
                Mul(smF[0], smF[0], partialF[0], 4096);
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                CopyL1ToUb_Fast(partialF[0],    bL1F[24576u + 2u * 8192u + c0], 256u);
                CopyL1ToUb_Fast(partialF[2048], bL1F[24576u + 3u * 8192u + c0], 256u);
                SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                {
                    __ubuf__ float* _sm   = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                    __ubuf__ float* _cw23 = reinterpret_cast<__ubuf__ float*>(partialF[0].GetPhyAddr());
                    __ubuf__ float* _g    = reinterpret_cast<__ubuf__ float*>(workF[c0].GetPhyAddr());
                    __ubuf__ float* _h    = reinterpret_cast<__ubuf__ float*>(hF[c0].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::RegTensor<float> a0, a1, c2, h2, sg, vOne, gv;
                        Reg::Duplicate(vOne, 1.0f, m64);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 32u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(a0, _sm + o);          Reg::LoadAlign(a1, _sm + 2048u + o);
                            Reg::Add(a0, a0, a1, m64);
                            Reg::LoadAlign(c2, _cw23 + o);        Reg::LoadAlign(h2, _sm + 4096u + o);
                            Reg::Mula(a0, c2, h2, m64);
                            Reg::LoadAlign(c2, _cw23 + 2048u + o); Reg::LoadAlign(h2, _sm + 6144u + o);
                            Reg::Mula(a0, c2, h2, m64);
                            Reg::Maxs(sg, a0, -40.0f, m64); Reg::Mins(sg, sg, 40.0f, m64);
                            Reg::Neg(sg, sg, m64);          Reg::Exp(sg, sg, m64);
                            Reg::Adds(sg, sg, 1.0f, m64);   Reg::Div(sg, vOne, sg, m64);
                            Reg::Mul(a0, a0, sg, m64);
                            Reg::LoadAlign(gv, _g + o);     Reg::Add(a0, a0, gv, m64);
                            Reg::LoadAlign(h2, _h + o);     Reg::Add(h2, h2, a0, m64);
                            Reg::StoreAlign(_h + o, h2, m64);
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            }
            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(gSt[SCR_B_H + t * 8192u], hF[0], 8192u);
            SetFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        PipeBarrier<PIPE_ALL>();
        xray24[4] += GetSystemCycle() - tPle1;
    }
