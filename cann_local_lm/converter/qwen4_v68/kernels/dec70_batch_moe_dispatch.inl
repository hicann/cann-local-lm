    __aicore__ __attribute__((noinline)) void RunMoe_Batch(uint32_t tb, uint32_t eb, uint32_t shFmt, uint32_t rFmt, uint32_t eGuFmt, uint32_t eDnFmt, uint32_t shGateOff, uint32_t shGOff, uint32_t shUOff, uint32_t shDOff, uint32_t routerOff, uint32_t expBaseOff, uint32_t expStride, uint32_t expUpOff, uint32_t expDnOff, uint32_t S) {
        int64_t tR0 = GetSystemCycle();
        float rSc[8];
        GlobalTensor<float> gShG;
        gShG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + shGateOff), 2048u);
        DataCopy(workF[2048], gShG[0], 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        CopyGmToL1_Fast(bLoL1[0], state_gm + static_cast<uint64_t>(SCR_B_X) * 4ULL, S * 8192u);
        SetFlag<HardEvent::MTE2_MTE1>(1);

        {

            constexpr uint32_t W8_CHUNK_RT = 132096u, W_BYTES_RT = 131072u, B_BYTES_RT = 32768u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                CopyGmToL1_Fast(bL1[c * W8_CHUNK_RT], banks[tb] + routerOff + c * W8_CHUNK_RT, W8_CHUNK_RT);
            }
            SetFlag<HardEvent::MTE2_MTE1>(0);
            LoadFbufOnce(sDiv512);
            WaitFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            // Single-shot S-token shGate + AbsMax + scale + quant (1 MTE1_V, 1 pipeline fence, 1 V_MTE3 -> eliminates 32 per-token stalls!)
            {
                const uint32_t c0 = (S <= 4u) ? S : 4u;
                CopyL1ToUb_Fast(hF[0], bLoL1[0], static_cast<uint16_t>(c0 * 256u));
                if (S > 4u) {
                    CopyL1ToUb_Fast(smF[0], bLoL1[32768u], static_cast<uint16_t>((S - 4u) * 256u));
                }
                SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                __ubuf__ float* _gw = reinterpret_cast<__ubuf__ float*>(workF[2048].GetPhyAddr());
                for (uint32_t t = 0u; t < S; ++t) {
                    __ubuf__ float* _xt = reinterpret_cast<__ubuf__ float*>(
                        ((t < 4u) ? hF[t * 2048u] : smF[(t - 4u) * 2048u]).GetPhyAddr());
                    __ubuf__ float* _gs = reinterpret_cast<__ubuf__ float*>(auxF[3008u + t * 8u].GetPhyAddr());
                    __ubuf__ float* _mx = reinterpret_cast<__ubuf__ float*>(auxF[2944u + t * 8u].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> x0, w0, dot, mxv, ax, r0v, vOne, v127, inv;
                        Reg::Duplicate(vOne, 1.0f, m1);
                        Reg::Duplicate(v127, 127.0f, m1);
                        Reg::LoadAlign(x0, _xt); Reg::LoadAlign(w0, _gw);
                        Reg::Mul(dot, x0, w0, m64);
                        Reg::Abs(mxv, x0, m64);
                        #pragma nounroll
                        for (uint16_t i = 1; i < 32u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _xt + o); Reg::LoadAlign(w0, _gw + o);
                            Reg::Mula(dot, x0, w0, m64);
                            Reg::Abs(ax, x0, m64);
                            Reg::Max(mxv, mxv, ax, m64);
                        }
                        Reg::Reduce<Reg::ReduceType::SUM>(r0v, dot, m64);
                        Reg::Maxs(r0v, r0v, -40.0f, m1); Reg::Mins(r0v, r0v, 40.0f, m1);
                        Reg::Neg(r0v, r0v, m1);          Reg::Exp(r0v, r0v, m1);
                        Reg::Adds(r0v, r0v, 1.0f, m1);   Reg::Div(r0v, vOne, r0v, m1);
                        Reg::StoreAlign(_gs, r0v, m1);
                        Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                        Reg::Maxs(r0v, r0v, 1e-6f, m1);
                        Reg::StoreAlign(_mx, r0v, m1);
                        Reg::Div(r0v, v127, r0v, m1);
                        Reg::Duplicate(inv, r0v, m64);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 32u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _xt + o);
                            Reg::Mul(x0, x0, inv, m64);
                            Reg::StoreAlign(_xt + o, x0, m64);
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                LocalTensor<int8_t> qUAll = workUb.Get<int8_t>()[0];
                Cast(partialH[0], hF[0], RoundMode::CAST_RINT, static_cast<int32_t>(c0 * 2048u));
                PipeBarrier<PIPE_V>();
                Cast(qUAll[0], partialH[0], RoundMode::CAST_RINT, static_cast<int32_t>(c0 * 2048u));
                if (S > 4u) {
                    PipeBarrier<PIPE_V>();
                    Cast(partialH[0], smF[0], RoundMode::CAST_RINT, static_cast<int32_t>((S - 4u) * 2048u));
                    PipeBarrier<PIPE_V>();
                    Cast(qUAll[8192], partialH[0], RoundMode::CAST_RINT, static_cast<int32_t>((S - 4u) * 2048u));
                }
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                for (uint32_t t = 0u; t < S; ++t) {
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[b * 4096u + t * 32u].GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ void*>(qUAll[t * 2048u + b * 256u].GetPhyAddr()),
                                          0, 8u, 1u, 0u, 15u);
                    }
                }

                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[819200u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qUAll[0].GetPhyAddr()),
                                  0, 1u, static_cast<uint16_t>(S * 64u), 0u, 0u);
#endif
                SetFlag<HardEvent::MTE3_MTE1>(2);
                SetFlag<HardEvent::MTE3_V>(2);
                SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
                for (uint32_t t = 0u; t < S; ++t) {
                    bShGate[t] = auxF.GetValue(3008u + t * 8u);
                    rSc[t]     = auxF.GetValue(2944u + t * 8u) / 127.0f;
                }
                WaitFlag<HardEvent::MTE3_MTE1>(2);
                WaitFlag<HardEvent::MTE3_V>(2);
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            }
            LoadData2DParams lpA64{}; lpA64.startIndex = 0; lpA64.repeatTimes = 64u; lpA64.srcStride = 1; lpA64.dstGap = 0; lpA64.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpA64);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
            WaitFlag<HardEvent::MTE2_MTE1>(0);

            SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);
#define RT_W8_FIX(PBI) do {     uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp);     wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe));     wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe));     FixL0cToUb_Direct(partialH[_pp * 4096u], cL0[_pp * 4096u], 16u);     set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe));     set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe));     wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe));     SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); } while (0)
#define RT_W8_VEC(PBI) do {     uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp);     uint8_t _se = static_cast<uint8_t>(2u + _pp);     WaitFlag<HardEvent::MTE1_V>(_se);     {         __ubuf__ half*  _ph = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 4096u].GetPhyAddr());         __ubuf__ half*  _sh = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr());         __ubuf__ float* _af = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());         uint16_t _S16 = static_cast<uint16_t>(S);         if (_p == 0u) VfInitW8H(_ph, _sh, _af, _S16); else VfAccW8H(_ph, _sh, _af, _S16);     }     PipeBarrier<PIPE_V>();     set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe));     SetFlag<HardEvent::V_MTE1>(_se); } while (0)
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                uint32_t ch = bi >> 1u, b = bi & 1u, pp = bi & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (bi > 0u) { RT_W8_FIX(bi - 1u); }
                LoadL1ToL0B_32K(bL0[0],          bL1[ch * W8_CHUNK_RT + (b * 2u + 0u) * B_BYTES_RT]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES_RT], bL1[ch * W8_CHUNK_RT + (b * 2u + 1u) * B_BYTES_RT]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(ch * W8_CHUNK_RT + W_BYTES_RT + b * 512u) >> 1u], 16u);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * 4096u,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bi * 4096u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    16u, 128u, 256u, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * 4096u,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bi * 4096u + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES_RT),
                    16u, 128u, 256u, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (bi > 0u) { RT_W8_VEC(bi - 1u); }
            }
            RT_W8_FIX(7u);
            RT_W8_VEC(7u);
#undef RT_W8_FIX
#undef RT_W8_VEC
            WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        }

        for (uint32_t t = 0u; t < S; ++t) {
            float sc = rSc[t];
            __ubuf__ float* _ax = reinterpret_cast<__ubuf__ float*>(auxF[t * 256u].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t c64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(c64);
                Reg::RegTensor<float> e0, o0, q0, q1;
                Reg::LoadAlign(e0, _ax);        Reg::LoadAlign(o0, _ax + 64u);
                Reg::Muls(e0, e0, sc, m64);     Reg::Muls(o0, o0, sc, m64);
                Reg::Interleave(q0, q1, e0, o0);
                Reg::StoreAlign(_ax, q0, m64);  Reg::StoreAlign(_ax + 64u, q1, m64);
                Reg::LoadAlign(e0, _ax + 128u); Reg::LoadAlign(o0, _ax + 192u);
                Reg::Muls(e0, e0, sc, m64);     Reg::Muls(o0, o0, sc, m64);
                Reg::Interleave(q0, q1, e0, o0);
                Reg::StoreAlign(_ax + 128u, q0, m64); Reg::StoreAlign(_ax + 192u, q1, m64);
            }
        }
        PipeBarrier<PIPE_V>();
        const uint32_t mipBEarly = static_cast<uint32_t>(cmdHdr.GetValue(19));
        const uint32_t cpuMoeWord = static_cast<uint32_t>(cmdHdr.GetValue(22));
        const bool cpuCoExec = (mipBEarly == 0u && eGuFmt == 11u && eDnFmt == 11u && S >= 2u && (cpuMoeWord >> 24u) == 0x5cu);
        // Local W32 routing needs only UB and scalar storage after the last
        // router load. Stream the shared gate during Top-8 and deduplication (also safe with cpuCoExec!).
        const bool prefetchGate = mipBEarly == 0u && rFmt == 10u && shFmt == 10u &&
                                  (eGuFmt == 7u || eGuFmt == 11u) && (eDnFmt == 7u || eDnFmt == 11u) && S >= 2u;
        if (prefetchGate) {
            SetFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(0);
            PrefetchSharedGate(banks[tb] + shGOff);
        }
        bool kidlvShPreDone = false;
        int64_t kidlvShCycles = 0;
        if ((mipBEarly & 128u) != 0u) {
            // Phase A: publish all S*256 logits, then ring the doorbell after full read-back.
            PipeBarrier<PIPE_ALL>();
            DataCopy(gSt[SCR_B_KIDLV_TX], auxF[0], S * 256u);
            PipeBarrier<PIPE_ALL>();
            uint32_t seqK = MbSendSt(14, static_cast<int32_t>(S), static_cast<int32_t>(curLayerIdx), cmdHdr.GetValue(1), 1u);

            // Phase B: Overlap SharedExpert on NPU AI Core while Host executes KidlvStepBatchFast!

            {
                int64_t tShB0 = GetSystemCycle();
                    RunSharedExpert_W8_G256_Batch(tb, shGOff, shUOff, shDOff, S, (rFmt == 10u), rSc);
                kidlvShCycles = GetSystemCycle() - tShB0;
                kidlvShPreDone = true;
            }

            // Phase C: MbWaitSt(seqK) (accumulates remaining wait cycles into bpmu[7]) + unpack SCR_B_KIDLV_RX!
            if (!MbWaitSt(seqK)) return;
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<int32_t> gStI32K;
            gStI32K.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_gm), STATE_MAX_FLOATS);
            LocalTensor<int32_t> rxI = workUb.Get<int32_t>();
            DataCopy(rxI[0],    gStI32K[SCR_B_KIDLV_RX], 64u);
            DataCopy(workF[64], gSt[SCR_B_KIDLV_RX + 64u], 64u);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t t = 0; t < S; ++t) {
                for (uint32_t k = 0; k < 8u; ++k) {
                    int32_t slotId = rxI.GetValue(t * 8u + k);
                    if (slotId < 0 || slotId >= layerCmd.GetValue(18) / static_cast<int32_t>(expStride)) {
                        bpmu[5] = -1;
                        return;
                    }
                    bTopE[t][k] = static_cast<int16_t>(slotId);
                    bTopW[t][k] = workF.GetValue(64u + t * 8u + k);
                }
            }
            PipeBarrier<PIPE_ALL>();
        } else {
            {
                __ubuf__ float* scoresBase  = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
                __ubuf__ float* winnersBase = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                uint16_t _S16 = static_cast<uint16_t>(S);
                __VEC_SCOPE__ {
                    uint32_t n = 64u, one = 1u;
                    Reg::MaskReg all   = Reg::UpdateMask<float>(n);
                    Reg::MaskReg first = Reg::UpdateMask<float>(one);
                    Reg::RegTensor<float> v0, v1, v2, v3, id0, id1, id2, id3;
                    Reg::RegTensor<float> left, right, peak, peakAll, peak0, wExp, idx, idxAll, sentinel, removed;
                    Reg::MaskReg m0, m1, m2, m3;
                    Reg::Arange<float>(id0, 0.0f);
                    Reg::Adds(id1, id0, 64.0f, all); Reg::Adds(id2, id0, 128.0f, all); Reg::Adds(id3, id0, 192.0f, all);
                    Reg::Duplicate(sentinel, 256.0f, all);
                    Reg::Duplicate(removed, -1e30f, all);
                    #pragma nounroll
                    for (uint16_t t = 0; t < _S16; ++t) {
                        __ubuf__ float* scores  = scoresBase  + static_cast<uint32_t>(t) * 256u;
                        __ubuf__ float* winners = winnersBase + static_cast<uint32_t>(t) * 128u;
                        Reg::LoadAlign(v0, scores);        Reg::LoadAlign(v1, scores + 64u);
                        Reg::LoadAlign(v2, scores + 128u); Reg::LoadAlign(v3, scores + 192u);
                        Reg::Max(left, v0, v1, all); Reg::Max(right, v2, v3, all); Reg::Max(left, left, right, all);
                        Reg::Reduce<Reg::ReduceType::MAX>(peak0, left, all);
                        #pragma nounroll
                        for (uint16_t rank = 0; rank < 8u; ++rank) {
                            Reg::Max(left, v0, v1, all); Reg::Max(right, v2, v3, all); Reg::Max(left, left, right, all);
                            Reg::Reduce<Reg::ReduceType::MAX>(peak, left, all);
                            Reg::Duplicate(peakAll, peak, all);
                            Reg::Sub(wExp, peak, peak0, first);
                            Reg::Maxs(wExp, wExp, -60.0f, first);
                            Reg::Exp(wExp, wExp, first);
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
                            Reg::StoreAlign(winners + rank * 16u + 8u, wExp, first);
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
            }
            SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
            for (uint32_t t = 0u; t < S; ++t) {
                float wSum = 0.0f;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    int32_t eid = static_cast<int32_t>(smF.GetValue(t * 128u + k * 16u));
                    bTopE[t][k] = static_cast<int16_t>((eid < 256) ? eid : static_cast<int32_t>(k));
                    bTopW[t][k] = smF.GetValue(t * 128u + k * 16u + 8u);
                    wSum += bTopW[t][k];
                }
                float invWSum = (wSum > 1e-12f) ? (1.0f / wSum) : 0.125f;
                for (uint32_t k = 0u; k < 8u; ++k) bTopW[t][k] *= invWSum;
            }
        }

        uint8_t eid2u[256];
        for (uint32_t i = 0; i < 256u; ++i) eid2u[i] = 255u;
        uint32_t nUniq = 0u;
        for (uint32_t t = 0; t < S; ++t) {
            uint8_t tBit = static_cast<uint8_t>(1u << t);
            for (uint32_t k = 0; k < 8u; ++k) {
                int32_t eidI = static_cast<int32_t>(bTopE[t][k]);
                if (eidI < 0 || eidI >= 256) continue;
                uint32_t eid = static_cast<uint32_t>(eidI);
                uint32_t u = static_cast<uint32_t>(eid2u[eid]);
                if (u == 255u) {
                    u = nUniq++;
                    eid2u[eid]   = static_cast<uint8_t>(u);
                    bUniqE[u]    = static_cast<uint8_t>(eid);
                    bUniqMask[u] = 0u;
                    bUniqSlot[u] = 0u;
                }
                bUniqMask[u] |= tBit;
                const uint32_t shift = 4u * t;
                bUniqSlot[u] = (bUniqSlot[u] & ~(15u << shift)) | (k << shift);
            }
        }

        uint32_t nNpuU = nUniq;
        uint32_t nMulti = 0u;

        {
            uint32_t w = 0u;
            for (uint32_t r = 0; r < nNpuU; ++r) {
                uint32_t m = bUniqMask[r];
                if ((m & (m - 1u)) != 0u) {
                    if (w != r) {
                        int16_t te = bUniqE[w]; bUniqE[w] = bUniqE[r]; bUniqE[r] = te;
                        uint8_t tm = bUniqMask[w]; bUniqMask[w] = bUniqMask[r]; bUniqMask[r] = tm;
                        uint32_t ts = bUniqSlot[w]; bUniqSlot[w] = bUniqSlot[r]; bUniqSlot[r] = ts;
                    }
                    ++w;
                }
            }
            nMulti = w;
            for (uint32_t tKey = 0; tKey < S && w < nNpuU; ++tKey) {
                uint8_t kBit = static_cast<uint8_t>(1u << tKey);
                for (uint32_t r = w; r < nNpuU; ++r) {
                    if (bUniqMask[r] == kBit) {
                        if (w != r) {
                            int16_t te = bUniqE[w]; bUniqE[w] = bUniqE[r]; bUniqE[r] = te;
                            uint8_t tm = bUniqMask[w]; bUniqMask[w] = bUniqMask[r]; bUniqMask[r] = tm;
                            uint32_t ts = bUniqSlot[w]; bUniqSlot[w] = bUniqSlot[r]; bUniqSlot[r] = ts;
                        }
                        ++w;
                    }
                }
            }
        }
        uint32_t nCpuU = 0u;
        uint32_t cpuKickWord = 0u;
        if (cpuCoExec) {
            const uint32_t cpuPct = (cpuMoeWord >> 16u) & 0xFFu;
            const uint32_t nSingle = nUniq - nMulti;
            uint32_t wantCpu = (nUniq * cpuPct) / 100u;
            nCpuU = (wantCpu < nSingle) ? wantCpu : nSingle;
            if (nCpuU > 28u) nCpuU = 28u;
            if (nUniq > 1u && nCpuU >= nUniq) nCpuU = nUniq - 1u;
            if (nUniq <= 1u) nCpuU = 0u;
            nNpuU = nUniq - nCpuU;
            // Single atomic 32-bit kick word: [31:20]=stepTag(12b), [19:14]=layer(6b), [13:9]=nCpu(5b), [8:5]=S(4b), [4:0]=0x15
            cpuKickWord = ((cpuMoeWord & 0xFFFu) << 20u) | ((curLayerIdx & 0x3Fu) << 14u) |
                          ((nCpuU & 0x1Fu) << 9u) | ((S & 0xFu) << 5u) | 0x15u;

            GlobalTensor<int32_t> gStI32C;
            gStI32C.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_gm), STATE_MAX_FLOATS);
            LocalTensor<int32_t> metaI = workUb.Get<int32_t>()[0];
            LocalTensor<float>   metaF = workUb.Get<float>()[0];
            if (nCpuU > 0u) {
                metaI.SetValue(0, static_cast<int32_t>(cpuKickWord));
                metaI.SetValue(1, static_cast<int32_t>(curLayerIdx));
                metaI.SetValue(2, static_cast<int32_t>(nCpuU));
                metaI.SetValue(3, static_cast<int32_t>(S));
                for (uint32_t j = 0u; j < nCpuU; ++j) {
                    const uint32_t u = nNpuU + j;
                    uint32_t tok = 0u;
                    for (uint32_t t = 0u; t < S; ++t) {
                        if (bUniqMask[u] == static_cast<uint8_t>(1u << t)) { tok = t; break; }
                    }
                    const uint32_t slot = (bUniqSlot[u] >> (4u * tok)) & 15u;
                    metaI.SetValue(12u + j, static_cast<int32_t>(bUniqE[u]));
                    metaI.SetValue(40u + j, static_cast<int32_t>(tok));
                    metaF.SetValue(68u + j, bTopW[tok][slot]);
                }
            }
            LocalTensor<int32_t> mbTx = auxUb.Get<int32_t>()[2976];
            mbTx.SetValue(0, static_cast<int32_t>(cpuKickWord));
            for (uint32_t k = 1u; k < 8u; ++k) mbTx.SetValue(k, 0);
            PipeBarrier<PIPE_ALL>(); // Single fence for BOTH metaI + mbTx scalar->UB writes (Pitfall #60)
            if (nCpuU > 0u) {
                DataCopy(gStI32C[SCR_B_MOE_META], metaI[0], 96u);
                SetFlag<HardEvent::MTE3_MTE2>(7); WaitFlag<HardEvent::MTE3_MTE2>(7);
                // Multi-channel read-back fence before ringing SCR_B_MB_TX.
                DataCopy(metaI[96], gStI32C[SCR_B_MOE_META], 96u);
                SetFlag<HardEvent::MTE2_MTE3>(7); WaitFlag<HardEvent::MTE2_MTE3>(7);
            }
            DataCopy(gStI32C[SCR_B_MB_TX], mbTx, 8u);
            PipeBarrier<PIPE_MTE3>();
        }
        bUniqE[nNpuU]    = 0u; // end record is never used for an address
        bUniqMask[nNpuU] = static_cast<uint8_t>((1u << S) - 1u);
        bUniqSlot[nNpuU] = 0x88888888u;
        {
            int64_t routerCycles = GetSystemCycle() - tR0 - kidlvShCycles;
            pmu[5] += routerCycles;
            xray24[20] += routerCycles;
        }

        int64_t t2 = GetSystemCycle();
        bpmu[6] += static_cast<int64_t>(nUniq);
        // One-token batches also use the W8 shared path; never reinterpret a W8 trunk as W4.
        {
            const bool fuseSh = false;
            if (!kidlvShPreDone) {
                    RunSharedExpert_W8_G256_Batch(tb, shGOff, shUOff, shDOff, S, (rFmt == 10u), rSc, prefetchGate);
            }
            const bool shPreDone = true;
            int64_t tGdn0 = GetSystemCycle();
            const int64_t sharedCycles = tGdn0 - t2 + kidlvShCycles;
            xray24[21] += sharedCycles;
            int64_t dnBefore = xray24[23];
            if (eGuFmt == 11u && eDnFmt == 11u) {
                GemvW3G128_BatchUnique_GUDown(eb, expBaseOff, expStride, expDnOff,
                                              nNpuU, S, shPreDone, (rFmt == 10u), rSc);
            } else {
                GemvSymW4_B128_BatchUnique_GUDown(eb, expBaseOff, expStride, expDnOff,
                                                  tb, shGOff, shDOff, nNpuU, S, fuseSh, shPreDone,
                                                  (rFmt == 10u), rSc);
            }
            if (cpuCoExec && nCpuU > 0u) {
                int64_t tw0 = GetSystemCycle();
                GlobalTensor<int32_t> gStI32C;
                gStI32C.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_gm), STATE_MAX_FLOATS);
                LocalTensor<int32_t> mbRx = auxUb.Get<int32_t>()[2984];
                bool ok = false;
                uint32_t tokMask = 0u;
                const uint32_t wantPrefix = ((cpuMoeWord & 0xFFFu) << 20u) | ((curLayerIdx & 0x3Fu) << 14u);
                const int64_t waitLimit = tw0 + 320000LL; // 50 ms hard cap (20x below 1.0s HWTS watchdog, ZERO DCCI!)
                for (int32_t sp = 0; sp < 4000000; ++sp) {
                    DataCopy(mbRx, gStI32C[SCR_B_MB_RX], 8u);
                    PipeBarrier<PIPE_ALL>();
                    const uint32_t got = static_cast<uint32_t>(mbRx.GetValue(0));
                    if ((got & 0xFFFFC03Fu) == (wantPrefix | 0x2Au)) {
                        tokMask = (got >> 6u) & 0xFFu;
                        ok = true;
                        break;
                    }
                    if (got == 0xDEADBEEFu) break;
                    if ((sp & 255) == 255 && GetSystemCycle() > waitLimit) break;
                }
                // Keep WaitPleReady exclusively on bpmu[7]; record CpuMoe wait in bpmu[3] (unused when !profGdn).
                bpmu[3] += GetSystemCycle() - tw0;
                if (!ok) {
                    bpmu[5] = -999997LL;
                    bpmu[6] = static_cast<int64_t>(mbRx.GetValue(0));
                    return;
                }
                // 2-burst coalesced 32 KiB add of SCR_B_MOE_CPU[0..S*2048-1] -> SCR_B_BLK (ZERO 8x serialized stalls!)
                const uint32_t c0 = (S <= 4u) ? S : 4u;
                DataCopy(workF[0], gSt[SCR_B_BLK], c0 * 2048u);
                DataCopy(smF[0],   gSt[SCR_B_MOE_CPU], c0 * 2048u);
                SetFlag<HardEvent::MTE2_V>(0);
                if (S > 4u) {
                    DataCopy(hF[0], gSt[SCR_B_BLK + 4u * 2048u], (S - 4u) * 2048u);
                    SetFlag<HardEvent::MTE2_V>(1);
                }
                WaitFlag<HardEvent::MTE2_V>(0);
                Add(workF[0], workF[0], smF[0], static_cast<int32_t>(c0 * 2048u));
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gSt[SCR_B_BLK], workF[0], c0 * 2048u);
                if (S > 4u) {
                    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                    DataCopy(smF[0], gSt[SCR_B_MOE_CPU + 4u * 2048u], (S - 4u) * 2048u);
                    SetFlag<HardEvent::MTE2_V>(2);
                    WaitFlag<HardEvent::MTE2_V>(1); WaitFlag<HardEvent::MTE2_V>(2);
                    Add(hF[0], hF[0], smF[0], static_cast<int32_t>((S - 4u) * 2048u));
                    SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
                    DataCopy(gSt[SCR_B_BLK + 4u * 2048u], hF[0], (S - 4u) * 2048u);
                }
                SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
            }
            int64_t dtRouted = GetSystemCycle() - tGdn0;
            bpmu[2] += sharedCycles;
            bpmu[4] += dtRouted;
            xray24[22] += dtRouted - (xray24[23] - dnBefore);
        }
    }

    // Guard the live v4 specializations before using any layer weight address.
    // The session verifies the exact trunk offsets against the canonical TOC.
    __aicore__ inline bool ValidLayer(uint32_t l) {
        const int32_t gdn = (l & 3u) != 3u;
        const int32_t base = layerCmd.GetValue(18);
        const bool routed = cmdHdr.GetValue(19) == 128;
        const bool isW3 = layerCmd.GetValue(9) == 11 && layerCmd.GetValue(10) == 11;
        const int32_t expStr = isW3 ? 1277952 : 1622016;
        const int32_t expUp  = isW3 ? 409600  : 540672;
        const int32_t expDn  = isW3 ? 819200  : 1081344;
        const int32_t aFmt   = layerCmd.GetValue(5);
        const int32_t bFmt   = layerCmd.GetValue(6);
        const int32_t kvFmt  = layerCmd.GetValue(8);
        const bool attnOk    = (aFmt == 7 && bFmt == 7 && kvFmt == (gdn ? 1 : 7)) ||
                               (aFmt == 9 && bFmt == 9 && kvFmt == (gdn ? 1 : 9));
        return layerCmd.GetValue(0) == gdn && layerCmd.GetValue(1) == static_cast<int32_t>(l) &&
               layerCmd.GetValue(2) == static_cast<int32_t>(l) && layerCmd.GetValue(4) == 2570 &&
               attnOk && layerCmd.GetValue(7) == 10 &&
               ((layerCmd.GetValue(9) == 7 && layerCmd.GetValue(10) == 7) || isW3) &&
               !layerCmd.GetValue(11) && layerCmd.GetValue(12) == expStr && layerCmd.GetValue(13) == expUp &&
               layerCmd.GetValue(14) == expDn && layerCmd.GetValue(33) == 10 &&
               (routed ? (base >= (isW3 ? 128 : 192) * expStr && base <= 224 * expStr && base % expStr == 0)
                       : base == 256 * expStr);
    }
