#include "dec70_isa_prelude.inl"
#include "dec70_df2_vfs_gemm.inl"
#include "dec70_df2_vfs_attn_lm.inl"

struct MegaHandoff {
    uint32_t runDf2; // 0=none, 1=mode4(UpdateCtx+WaitAnchor+Draft), 2=mode5(DF2-only)
    uint32_t newCtx;
    uint32_t ctxPosStart;
    uint32_t df2Flags;
    uint32_t lmByteOff;
    uint32_t stepTag;
    uint32_t endTicket;
    uint32_t draftB;
};

struct Q4StageCtx {
#include "dec70_ctx_core.inl"
#include "dec70_s1_gemv.inl"
#include "dec70_s1_moe_w3.inl"
#include "dec70_s1_hcmix.inl"
#include "dec70_s1_gdn.inl"
#include "dec70_s1_qsa_flash.inl"
#include "dec70_s1_qsa_moe.inl"
#include "dec70_batch_gemv_sub4_dual8.inl"
#include "dec70_batch_gemv_fast.inl"
#include "dec70_batch_gemv_aw4.inl"
#include "dec70_batch_hcmix.inl"
#include "dec70_batch_ple.inl"
#include "dec70_batch_gdn.inl"
#include "dec70_batch_qsa.inl"
#include "dec70_batch_moe_sym.inl"
#include "dec70_batch_moe_w3.inl"
#include "dec70_batch_moe_dispatch.inl"
    __aicore__ __attribute__((noinline)) void RunBatchVerify(GM_ADDR df2StateGm = nullptr,
                                                             MegaHandoff* megaOut = nullptr)
    {
        mbSeq = 0u;
        for (uint32_t _i = 0; _i < 8u; ++_i)
            bpmu[_i] = 0;
        for (uint32_t _i = 0; _i < 24u; ++_i)
            xray24[_i] = 0;
        for (uint32_t i = 0; i < 4u; ++i)
            moeDetail[i] = 0;
        int64_t cycStart = GetSystemCycle();
        uint32_t nLayers = static_cast<uint32_t>(cmdHdr.GetValue(0));
        uint32_t startPos = static_cast<uint32_t>(cmdHdr.GetValue(1));
        uint32_t maxCtx = static_cast<uint32_t>(cmdHdr.GetValue(2));
        uint32_t flags = static_cast<uint32_t>(cmdHdr.GetValue(3));
        uint32_t S = static_cast<uint32_t>(cmdHdr.GetValue(28));

        int32_t prevNAcc = cmdHdr.GetValue(25);
        if (prevNAcc)
            RunGdnRollback(true); // validated before any state write

        GlobalTensor<int32_t> gCmd;
        gCmd.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cmd_gm), 4096u);
        df2_state_gm = df2StateGm;
        flStepTag = 0u;
        if (df2StateGm != nullptr) {
            LocalTensor<int32_t> mCmdInit = auxUb.Get<int32_t>()[0];
            DataCopy(mCmdInit[0], gCmd[2592u], 16u);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            const uint32_t tag0 = static_cast<uint32_t>(mCmdInit.GetValue(0));
            const uint32_t df2Fl = static_cast<uint32_t>(mCmdInit.GetValue(2));
            if (tag0 != 0u && (df2Fl & DF2_FLAG_FREELONG_TRUNC) != 0u) {
                flStepTag = tag0;
            }
        }
        uint32_t gdnIdx = 0u;
        bool prevCombined = true;

        for (uint32_t l = 0; l < nLayers; ++l) {
            curLayerIdx = l;
            if (l == 1u) {
                int64_t tp0 = GetSystemCycle();
                RunLayer1Ple_Batch(startPos, S);
                pmu[1] += GetSystemCycle() - tp0;
                if (bpmu[5] < 0) {
                    Reject();
                    return;
                }
            }
            DataCopy(layerCmd, gCmd[32u + l * 64u], 64u);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            if (!ValidLayer(l)) {
                Reject();
                return;
            }

            uint32_t isGdn = static_cast<uint32_t>(layerCmd.GetValue(0));
            uint32_t tb = static_cast<uint32_t>(layerCmd.GetValue(1));
            uint32_t eb = static_cast<uint32_t>(layerCmd.GetValue(2));
            uint32_t stOff = static_cast<uint32_t>(layerCmd.GetValue(3));
            uint32_t hcFmt = static_cast<uint32_t>(layerCmd.GetValue(4));
            uint32_t aFmt = static_cast<uint32_t>(layerCmd.GetValue(5));
            uint32_t bFmt = static_cast<uint32_t>(layerCmd.GetValue(6));
            uint32_t shFmt = static_cast<uint32_t>(layerCmd.GetValue(7));
            uint32_t kvRFmt = static_cast<uint32_t>(layerCmd.GetValue(8));
            uint32_t eGuFmt = static_cast<uint32_t>(layerCmd.GetValue(9));
            uint32_t eDnFmt = static_cast<uint32_t>(layerCmd.GetValue(10));
            uint32_t expBaseOff = static_cast<uint32_t>(layerCmd.GetValue(11));
            uint32_t expStride = static_cast<uint32_t>(layerCmd.GetValue(12));
            uint32_t expUpOff = static_cast<uint32_t>(layerCmd.GetValue(13));
            uint32_t expDnOff = static_cast<uint32_t>(layerCmd.GetValue(14));
            uint32_t hcAttnFmt = hcFmt & 0xFFu;
            uint32_t hcFfnFmt = ((hcFmt >> 8u) != 0u) ? (hcFmt >> 8u) : hcAttnFmt;

            int64_t th0 = GetSystemCycle();
            int32_t hcTapSlot = GetDf2HcMixTapSlot(l, flags);
            HcMix_Batch(tb, static_cast<uint32_t>(layerCmd.GetValue(15)), static_cast<uint32_t>(layerCmd.GetValue(16)),
                        static_cast<uint32_t>(layerCmd.GetValue(17)), hcAttnFmt, true, S,
                        (!prevCombined) ? SCR_B_BLK : 0xFFFFFFFFu, hcTapSlot);
            pmu[1] += GetSystemCycle() - th0;

            if (isGdn) {
                RunGdn_Batch(tb, stOff, gdnIdx, startPos, aFmt, bFmt, static_cast<uint32_t>(layerCmd.GetValue(18)),
                             static_cast<uint32_t>(layerCmd.GetValue(19)), static_cast<uint32_t>(layerCmd.GetValue(20)),
                             static_cast<uint32_t>(layerCmd.GetValue(21)), static_cast<uint32_t>(layerCmd.GetValue(22)),
                             static_cast<uint32_t>(layerCmd.GetValue(23)), static_cast<uint32_t>(layerCmd.GetValue(24)),
                             S);
                ++gdnIdx;
            } else {
                RunQsa_Batch(tb, stOff, startPos, maxCtx, aFmt, bFmt, kvRFmt,
                             static_cast<uint32_t>(layerCmd.GetValue(18)), static_cast<uint32_t>(layerCmd.GetValue(19)),
                             static_cast<uint32_t>(layerCmd.GetValue(20)), static_cast<uint32_t>(layerCmd.GetValue(21)),
                             static_cast<uint32_t>(layerCmd.GetValue(22)), static_cast<uint32_t>(layerCmd.GetValue(23)),
                             S);
            }

            int64_t th1 = GetSystemCycle();
            HcMix_Batch(tb, static_cast<uint32_t>(layerCmd.GetValue(25)), static_cast<uint32_t>(layerCmd.GetValue(26)),
                        static_cast<uint32_t>(layerCmd.GetValue(27)), hcFfnFmt, true, S, SCR_B_BLK);
            pmu[1] += GetSystemCycle() - th1;

            RunMoe_Batch(tb, eb, shFmt, 10u, eGuFmt, eDnFmt, static_cast<uint32_t>(layerCmd.GetValue(28)),
                         static_cast<uint32_t>(layerCmd.GetValue(29)), static_cast<uint32_t>(layerCmd.GetValue(30)),
                         static_cast<uint32_t>(layerCmd.GetValue(31)), static_cast<uint32_t>(layerCmd.GetValue(32)),
                         expBaseOff, expStride, expUpOff, expDnOff, S);
            if (bpmu[5] < 0) {
                Reject();
                return;
            }

            bool needCombineNow = (l == 0u && (flags & 2u)) || (l + 1u == nLayers);
            if (needCombineNow) {
                int64_t th2 = GetSystemCycle();
                HcCombine_Batch(SCR_B_BLK, S);
                pmu[1] += GetSystemCycle() - th2;

                prevCombined = true;
            } else {
                prevCombined = false;
            }
        }

        int64_t tl0 = GetSystemCycle();
        {
            uint32_t ohBank = static_cast<uint32_t>(cmdHdr.GetValue(4));
            uint32_t ohNorm = static_cast<uint32_t>(cmdHdr.GetValue(5));
            uint32_t ohDown = static_cast<uint32_t>(cmdHdr.GetValue(6));
            uint32_t ohUp = static_cast<uint32_t>(cmdHdr.GetValue(7));
            uint32_t ohFmt = static_cast<uint32_t>(cmdHdr.GetValue(8));
            HcMix_Batch(ohBank, ohNorm, ohDown, ohUp, ohFmt, false, S);
        }

        uint32_t lmBank = static_cast<uint32_t>(cmdHdr.GetValue(9));
        uint32_t lmOff = static_cast<uint32_t>(cmdHdr.GetValue(10));
        uint32_t lmNT = static_cast<uint32_t>(cmdHdr.GetValue(11));
        int32_t bestTokArr[8];
        float bestValArr[8];
        for (uint32_t t = 0; t < 8u; ++t) {
            bestTokArr[t] = -1;
            bestValArr[t] = -1e30f;
        }
        bool wroteExactArgmax = false;
        curLayerIdx = 40u;
        if (S > 4u && (flags & 131072u) == 0u && lmNT == 970u) {
            GemvSymW4_B128_Batch_Dual8_Fast(lmBank, lmOff, lmNT, 4u, SCR_B_X, 2048u, SCR_B_YOUT, 3072u, S, false, 3u,
                                            bestTokArr, bestValArr);
            wroteExactArgmax = true;
        } else {
            GemvSymW4_B128_Batch(lmBank, lmOff, lmNT, 4u, SCR_B_X, 2048u, SCR_B_YOUT, 3072u, S, false, 2u);
            constexpr uint32_t tileBytes = 2u * 135168u;
            if ((flags & 131072u) != 0u) {
                //   Writes per token t to SCR_B_YOUT + t*3072: [0..15]=int32 top16Tok, [16..31]=float top16Logit!
                GlobalTensor<int32_t> gStI32Loc;
                gStI32Loc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_gm), STATE_MAX_FLOATS);
                uint32_t kLim = (lmNT < 16u) ? lmNT : 16u;
                for (uint32_t t = 0; t < S; ++t) {
                    uint32_t topNt[16];
                    float topNtVal[16];
                    for (uint32_t k = 0; k < 16u; ++k) {
                        topNt[k] = 0u;
                        topNtVal[k] = -1e30f;
                    }
                    for (uint32_t nt = 0; nt < lmNT; ++nt) {
                        float v = hF.GetValue(t * 1024u + nt);
                        if (v > topNtVal[15]) {
                            uint32_t ins = 15u;
                            while (ins > 0u && v > topNtVal[ins - 1u]) {
                                topNtVal[ins] = topNtVal[ins - 1u];
                                topNt[ins] = topNt[ins - 1u];
                                --ins;
                            }
                            topNtVal[ins] = v;
                            topNt[ins] = nt;
                        }
                    }
                    int32_t topTok[16];
                    float topVal[16];
                    for (uint32_t k = 0; k < 16u; ++k) {
                        topTok[k] = -1;
                        topVal[k] = -1e30f;
                    }
                    for (uint32_t ti = 0; ti < kLim; ++ti) {
                        if (topNtVal[ti] <= topVal[15])
                            break; // Exact branch-and-bound pruning!
                        uint32_t bnt = topNt[ti];
                        GemvSymW4_B128(lmBank, lmOff + bnt * tileBytes, 1u, 4u, SCR_B_X + t * 2048u, SCR_Y_TMP, 3u,
                                       1.0f, false);
                        PipeBarrier<PIPE_ALL>();
                        for (uint32_t j = 0; j < 256u; ++j) {
                            uint32_t tid = bnt * 256u + j;
                            if (tid >= 248320u)
                                break;
                            float v = workF.GetValue(j);
                            if (v > topVal[15]) {
                                uint32_t ins = 15u;
                                while (ins > 0u && v > topVal[ins - 1u]) {
                                    topVal[ins] = topVal[ins - 1u];
                                    topTok[ins] = topTok[ins - 1u];
                                    --ins;
                                }
                                topVal[ins] = v;
                                topTok[ins] = static_cast<int32_t>(tid);
                            }
                        }
                    }
                    bestTokArr[t] = topTok[0];
                    bestValArr[t] = topVal[0];
                    LocalTensor<int32_t> t16I = auxUb.Get<int32_t>()[64];
                    for (uint32_t k = 0; k < 16u; ++k) {
                        t16I.SetValue(k, topTok[k]);
                        auxF.SetValue(80u + k, topVal[k]);
                    }
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(gStI32Loc[SCR_B_YOUT + t * 3072u], t16I, 16u);
                    DataCopy(gSt[SCR_B_YOUT + t * 3072u + 16u], auxF[80], 16u);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                uint32_t bestNtArr[8];
                for (uint32_t t = 0; t < S; ++t) {
                    uint32_t bnt = 0u;
                    float bv = -1e30f;
                    for (uint32_t nt = 0; nt < lmNT; ++nt) {
                        float v = hF.GetValue(t * 1024u + nt);
                        if (v > bv) {
                            bv = v;
                            bnt = nt;
                        }
                    }
                    bestNtArr[t] = bnt;
                }
                for (uint32_t t = 0; t < S; ++t) {
                    uint32_t bnt = bestNtArr[t];
                    GemvSymW4_B128(lmBank, lmOff + bnt * tileBytes, 1u, 4u, SCR_B_X + t * 2048u, SCR_Y_TMP, 3u, 1.0f,
                                   false);
                    PipeBarrier<PIPE_ALL>();
                    int32_t btok = static_cast<int32_t>(bnt * 256u);
                    float bval = -1e30f;
                    for (uint32_t j = 0; j < 256u; ++j) {
                        uint32_t tid = bnt * 256u + j;
                        if (tid >= 248320u)
                            break;
                        float v = workF.GetValue(j);
                        if (v > bval) {
                            bval = v;
                            btok = static_cast<int32_t>(tid);
                        }
                    }
                    bestTokArr[t] = btok;
                    bestValArr[t] = bval;
                }
            }
            wroteExactArgmax = true;
        }
        pmu[7] += GetSystemCycle() - tl0;

        if (megaOut && df2StateGm && wroteExactArgmax) {
            // Ring DF2_MEGA_TX IMMEDIATELY after LM argmax (BEFORE gY writes!) + 16-word readback fence
            // so Host fetches the 1 anchor embedding while NPU writes gY + runs UpdateCtx(E) -> aw ~0.00 ms!
            LocalTensor<int32_t> mCmd = auxUb.Get<int32_t>()[0];
            DataCopy(mCmd[0], gCmd[2592u], 16u);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            const uint32_t stepTag = static_cast<uint32_t>(mCmd.GetValue(0));
            const uint32_t df2CtxLen = static_cast<uint32_t>(mCmd.GetValue(1));
            const uint32_t df2Flags = static_cast<uint32_t>(mCmd.GetValue(2));
            const uint32_t lmByteOff = static_cast<uint32_t>(mCmd.GetValue(3));
            const uint32_t eosId = static_cast<uint32_t>(mCmd.GetValue(4));
            const uint32_t remainGen = static_cast<uint32_t>(mCmd.GetValue(5));
            const uint32_t endTicket = static_cast<uint32_t>(mCmd.GetValue(6));
            uint32_t matched = 0u;
            while (matched + 1u < S && static_cast<uint32_t>(mCmd.GetValue(8u + matched + 1u)) ==
                                           static_cast<uint32_t>(bestTokArr[matched])) {
                ++matched;
            }
            uint32_t effE = matched + 1u;
            for (uint32_t i = 0u; i < effE; ++i) {
                if (static_cast<uint32_t>(bestTokArr[i]) == eosId || (i + 1u) >= remainGen) {
                    effE = i + 1u;
                    break;
                }
            }
            const uint32_t npuE = effE;
            const uint32_t npuAnchor = static_cast<uint32_t>(bestTokArr[effE - 1u]);

            GlobalTensor<uint32_t> gDf2U;
            gDf2U.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(df2StateGm), DF2_STATE_FLOATS);
            LocalTensor<uint32_t> tx = auxUb.Get<uint32_t>()[32];
            tx.SetValue(0, stepTag);
            tx.SetValue(1, npuE);
            tx.SetValue(2, npuAnchor);
            tx.SetValue(3, S);
            for (uint32_t t = 0u; t < 8u; ++t)
                tx.SetValue(4u + t, static_cast<uint32_t>(bestTokArr[t]));
            for (uint32_t t = 12u; t < 16u; ++t)
                tx.SetValue(t, 0u);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gDf2U[DF2_MEGA_TX], tx[0], 16u);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(tx[0], gDf2U[DF2_MEGA_TX], 16u);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);

            megaOut->runDf2 = 1u;
            megaOut->newCtx = npuE;
            megaOut->ctxPosStart = df2CtxLen;
            megaOut->df2Flags = df2Flags;
            megaOut->lmByteOff = lmByteOff;
            megaOut->stepTag = stepTag;
            megaOut->endTicket = endTicket;
            megaOut->draftB = 0u;
        }

        pmu[0] = GetSystemCycle() - cycStart;
        GlobalTensor<float> gY;
        gY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), 11264u);
        GlobalTensor<int32_t> gYI32;
        gYI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y_out), 11264u);
        LocalTensor<int64_t> pmuOut = auxUb.Get<int64_t>()[0];
        for (uint32_t i = 0; i < 8u; ++i) {
            pmuOut.SetValue(i, pmu[i]);
            pmuOut.SetValue(8u + i, bpmu[i]);
        }
        for (uint32_t i = 0; i < 24u; ++i) {
            pmuOut.SetValue(32u + i, xray24[i]);
        }
        if (cmdHdr.GetValue(18) == 4) {
            for (uint32_t i = 0; i < 4u; ++i)
                pmuOut.SetValue(56u + i, moeDetail[i]);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gY[10304], auxF[0], 32u);
        DataCopy(gY[10432], auxF[64], 48u);
        if (cmdHdr.GetValue(18) == 4)
            DataCopy(gY[10488], auxF[112], 8u);
        if (startPos >= 4096u)
            WriteSparseStatus(gY, startPos, S);
        if (wroteExactArgmax) {
            LocalTensor<int32_t> tokOut = auxUb.Get<int32_t>()[32];
            for (uint32_t t = 0; t < 8u; ++t) {
                tokOut.SetValue(t, bestTokArr[t]);
                auxF.SetValue(40u + t, bestValArr[t]);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(gYI32[10336], tokOut, 8u);
            DataCopy(gY[10344], auxF[40], 8u);
        }
        PipeBarrier<PIPE_ALL>();
        if (megaOut && megaOut->runDf2 != 0u)
            return;
        // In Mode 2 only, cmd[29] can carry a tagged W32 dispatch ticket.
        // Drain both GM regions before publishing on a dedicated output line.
        const uint32_t ticket = static_cast<uint32_t>(cmdHdr.GetValue(29));
        if (wroteExactArgmax && (ticket >> 24) == 0x5au) {
            DataCopy(workF[0], gY[9984u], 512u);
            DataCopy(workF[512], gSt[SCR_DF2_TAP], 512u);
            PipeBarrier<PIPE_ALL>();
            LocalTensor<uint32_t> bell = auxUb.Get<uint32_t>();
            bell.SetValue(0, ticket);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[10496u], auxF[0], 8u);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // Mode 3 (V67b): Low-Rank Cube Pass-2 GDN + Deduplicated Conv + PLE Rollback (1 <= nAcc <= 7)
    //   - ZERO Pass-1 Mmad, ZERO KK dots, ZERO WY solve, ZERO kRep, ZERO PIPE_V outer product, ZERO inner PIPE_ALL!
    //   - Directly applies S_acc = cDec * S_0 + sum_{t=0..nAcc-1} (dRat[t] * u_t) @ k_t^T via Cube Mmad(128,128,16)
    //     overlapped with 256 KiB S_0 DMA and one-head pipelined DRAIN_S_NEW.
    __aicore__ inline void CommitGdnHalf(LocalTensor<half> state, LocalTensor<half> delta, half decay)
    {
        __ubuf__ half* s = reinterpret_cast<__ubuf__ half*>(state.GetPhyAddr());
        __ubuf__ half* d = reinterpret_cast<__ubuf__ half*>(delta.GetPhyAddr());
        __VEC_SCOPE__
        {
            uint32_t count = 128u;
            Reg::MaskReg m = Reg::UpdateMask<half>(count);
            Reg::RegTensor<half> a, b;
#pragma nounroll
            for (uint16_t i = 0; i < 64u; ++i) {
                uint32_t o = i * 128u;
                Reg::LoadAlign(a, s + o);
                Reg::LoadAlign(b, d + o);
                // Separate FP16 operations preserve the original two rounding points.
                Reg::Muls(a, a, decay, m);
                Reg::Add(a, a, b, m);
                Reg::StoreAlign(s + o, a, m);
            }
        }
    }

    __aicore__ __attribute__((noinline)) void RunGdnRollback(bool folded = false)
    {
        int64_t cycStart = GetSystemCycle();
        uint32_t nLayers = static_cast<uint32_t>(cmdHdr.GetValue(0));
        uint32_t startPos = static_cast<uint32_t>(cmdHdr.GetValue(folded ? 26 : 1));
        uint32_t nAcc = static_cast<uint32_t>(cmdHdr.GetValue(folded ? 25 : 28)); // 1..7
        uint32_t hOff = static_cast<uint32_t>(cmdHdr.GetValue(15));
        const bool full = (nAcc & 16u) != 0u;
        nAcc &= 15u;

        // Full acceptance keeps the live PLE ring. Otherwise restore the row-0
        // snapshot plus accepted rows only.
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        for (uint32_t sl = 0u; !full && sl < 10u; ++sl) {
            int32_t bestT = -1;
            for (uint32_t t = 1u; t < nAcc; ++t) {
                if (((startPos + t) % 10u) == sl)
                    bestT = static_cast<int32_t>(t);
            }
            uint32_t srcOff = (bestT >= 0) ? (SCR_B_PLE_RPL + static_cast<uint32_t>(bestT) * 8192u) :
                                             (SCR_B_PLE_SNAP + sl * 8192u);
            uint32_t pp = sl & 1u;
            uint8_t ev = static_cast<uint8_t>(pp);
            LocalTensor<float> buf = (pp == 0u) ? hF[0] : workF[0];
            WaitFlag<HardEvent::MTE3_MTE2>(ev);
            DataCopy(buf, gSt[srcOff], 8192u);
            SetFlag<HardEvent::MTE2_MTE3>(ev);
            WaitFlag<HardEvent::MTE2_MTE3>(ev);
            DataCopy(gSt[hOff + sl * 8192u], buf, 8192u);
            SetFlag<HardEvent::MTE3_MTE2>(ev);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);

        // 2) Low-Rank Cube Pass-2 GDN + Deduplicated 3-slot Conv restore across all 30 GDN layers!
        constexpr uint32_t RB_L1H_UALL = 262144u;    // bL1[524288..589823] (64 KiB)
        constexpr uint32_t RB_L1H_DS0 = 294912u;     // bL1[589824..622591] (32 KiB)
        constexpr uint32_t RB_L1H_DS1 = 311296u;     // bL1[622592..655359] (32 KiB)
        constexpr uint32_t RB_L1H_A2_BASE = 327680u; // bL1[655360..786431] (128 KiB: all 32 heads pre-transposed!)

        GlobalTensor<int32_t> gCmd;
        gCmd.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cmd_gm), 4096u);
        LocalTensor<int32_t> allCmd = workUb.Get<int32_t>();
        DataCopy(allCmd[0], gCmd[32u], nLayers * 64u);
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        uint32_t gdnStOff[32];
        uint32_t nGdn = 0u;
        for (uint32_t l = 0u; l < nLayers; ++l) {
            if (static_cast<uint32_t>(allCmd.GetValue(l * 64u)) != 0u) {
                gdnStOff[nGdn++] = static_cast<uint32_t>(allCmd.GetValue(l * 64u + 3u));
            }
        }
        LocalTensor<half> workH = workUb.Get<half>();
        LocalTensor<half> aL1H = aBufL1.Get<half>();
        LocalTensor<half> aL0H = aBufL0.Get<half>();
        LocalTensor<half> bL0H = bBufL0.Get<half>();
        LocalTensor<half> cL0H = cBufL0.Get<half>();
        LocalTensor<half> a2Ub = workH[2048];
        // Pass 1 interleaves K and Q. Transpose directly from eight compact
        // U rows and eight zero rows, advancing one block per 16 columns.
        // nAcc is constant across all layers: inactive rows stay zero too.
        Duplicate(partialH[0], static_cast<half>(0.0f), 2048);
        SetFlag<HardEvent::V_MTE1>(2);
        WaitFlag<HardEvent::V_MTE1>(2);
        uint64_t trSrcList[16], trDstList[16];
        for (uint32_t r = 0; r < 16u; ++r) {
            uint32_t srcRow = (r >> 1u) + (r & 1u) * 8u;
            trSrcList[r] = static_cast<uint64_t>(partialH[srcRow * 128u].GetPhyAddr());
            trDstList[r] = static_cast<uint64_t>(a2Ub[r * 16u].GetPhyAddr());
        }
        TransDataTo5HDParams trP{false, false, 8u, 16u, 1u};
        LoadData2DParams lpA8{};
        lpA8.startIndex = 0;
        lpA8.repeatTimes = 8;
        lpA8.srcStride = 1;
        lpA8.dstGap = 0;
        lpA8.ifTranspose = false;
        LoadData3DParamsV2Pro lpK;
        InitGdnKeys(lpK);
        MmadParams mmP2{};
        mmP2.m = 128;
        mmP2.n = 128;
        mmP2.k = 16;
        mmP2.cmatrixInitVal = true;
        FixpipeParamsV220 fpP2{};
        fpP2.mSize = 128;
        fpP2.nSize = 128;
        fpP2.srcStride = 128;
        fpP2.dstStride = 2048;
        fpP2.ndNum = 0;
        fpP2.quantPre = QuantMode_t::NoQuant;

        uint32_t gdnBank = (static_cast<uint32_t>(cmdHdr.GetValue(23)) & 1u) ^ (folded ? 1u : 0u);
        for (uint32_t gdnIdx = 0u; gdnIdx < nGdn; ++gdnIdx) {
            uint32_t stOff = gdnStOff[gdnIdx];
            uint32_t sBaseH = (stOff + 24576u) * 2u;
            uint32_t snapBaseH = SCR_B_GDN_SNAP * 2u + gdnIdx * 524288u;
            uint32_t rdBaseH = gdnBank ? snapBaseH : sBaseH;
            uint32_t wrBaseH = gdnBank ? sBaseH : snapBaseH;
            uint32_t lrBaseF = SCR_B_GDN_RPL + gdnIdx * GDN_LR_STRIDE_F;

            // Deferred verification never dirtied the ring; merge only
            // accepted rows, including on full acceptance. Legacy verification
            // instead needs its saved pre-step rows on rejection.
            const bool deferred = folded && DeferConv();
            const bool commitConv = deferred || !full;
            bool convDirty[3] = {false, false, false};
            if (commitConv) {
                uint32_t cSrc[3];
                for (uint32_t rr = 0u; rr < 3u; ++rr) {
                    cSrc[rr] = deferred ? stOff + rr * 8192u : SCR_B_CONV_SNAP + (gdnIdx * 3u + rr) * 8192u;
                }
                for (uint32_t t = 0u; t < nAcc; ++t) {
                    cSrc[(startPos + t) % 3u] = SCR_B_CONV_RPL + (gdnIdx * 8u + t) * 8192u;
                }
                for (uint32_t rr = 0u; rr < 3u; ++rr)
                    convDirty[rr] = (cSrc[rr] != stOff + rr * 8192u);
                if (convDirty[0])
                    DataCopy(hF[0], gSt[cSrc[0]], 8192u);
                if (convDirty[1])
                    DataCopy(workF[0], gSt[cSrc[1]], 8192u);
                if (convDirty[2])
                    DataCopy(smF[0], gSt[cSrc[2]], 8192u);
                SetFlag<HardEvent::MTE2_MTE3>(0);
            }
            DataCopy(auxF[0], gSt[lrBaseF + 32768u], 256u);
            SetFlag<HardEvent::MTE2_V>(0);
            CopyGmToL1_Fast(aL1[0], state_gm + static_cast<uint64_t>(lrBaseF) * 4ULL, 65536u);
            const uint32_t uOff = full ? SCR_B_GDN_FULL + gdnIdx * 16384u : lrBaseF + 16384u;
            CopyGmToL1_Fast(bL1[524288u], state_gm + static_cast<uint64_t>(uOff) * 4ULL, 65536u);
            SetFlag<HardEvent::MTE2_MTE1>(2);
            CopyGmToL1_Fast(bL1[0], state_gm + static_cast<uint64_t>(rdBaseH) * 2ULL, 262144u);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            CopyGmToL1_Fast(bL1[262144u], state_gm + static_cast<uint64_t>(rdBaseH + 8u * 16384u) * 2ULL, 262144u);
            SetFlag<HardEvent::MTE2_MTE1>(1);

            if (commitConv) {
                WaitFlag<HardEvent::MTE2_MTE3>(0);
                if (convDirty[0])
                    DataCopy(gSt[stOff], hF[0], 8192u);
                if (convDirty[1])
                    DataCopy(gSt[stOff + 8192u], workF[0], 8192u);
                if (convDirty[2])
                    DataCopy(gSt[stOff + 16384u], smF[0], 8192u);
                SetFlag<HardEvent::MTE3_V>(3);
                SetFlag<HardEvent::MTE3_MTE1>(3);
            }

            // 2b) 1-VF cDec[hv] -> auxF[256..287] & dRat[t->nAcc-1][hv] -> auxF[512 + t*32 + hv] (ALL 32 heads!)
            WaitFlag<HardEvent::MTE2_V>(0);
            {
                __ubuf__ float* _dc = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
                __ubuf__ float* _cd = reinterpret_cast<__ubuf__ float*>(auxF[256u].GetPhyAddr());
                __ubuf__ float* _dr = reinterpret_cast<__ubuf__ float*>(auxF[512u].GetPhyAddr());
                uint16_t _nA = static_cast<uint16_t>(nAcc);
                __VEC_SCOPE__
                {
                    uint32_t cnt32 = 32u;
                    Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
                    Reg::RegTensor<float> prod, v;
                    Reg::Duplicate(prod, 1.0f, m32);
#pragma nounroll
                    for (uint16_t rev = 0; rev < _nA; ++rev) {
                        uint32_t t = full ? rev : static_cast<uint32_t>(_nA - 1u - rev);
                        Reg::StoreAlign(_dr + t * 32u, prod, m32);
                        Reg::LoadAlign(v, _dc + t * 32u);
                        Reg::Mul(prod, prod, v, m32);
                    }
                    Reg::StoreAlign(_cd, prod, m32);
                }
            }
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
            if (commitConv) {
                WaitFlag<HardEvent::MTE3_V>(3);
                WaitFlag<HardEvent::MTE3_MTE1>(3);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(2);

            // Pre-transpose all 32 heads' a2 into bL1Half[RB_L1H_A2_BASE] while S_0 (512 KiB) streams on MTE2!
            // Eliminates all copy_ubuf_to_cbuf from the 32-head loop so PIPE_MTE3 streams gStH writes nonstop.
            SetFlag<HardEvent::V_MTE1>(2);
            SetFlag<HardEvent::MTE3_V>(2);
            for (uint32_t hv = 0u; hv < 32u; ++hv) {
                WaitFlag<HardEvent::V_MTE1>(2);
                CopyL1ToUb_Fast(partialH[0], bL1Half[RB_L1H_UALL + hv * 1024u], static_cast<uint16_t>(nAcc * 8u));
                SetFlag<HardEvent::MTE1_V>(2);
                WaitFlag<HardEvent::MTE1_V>(2);
                for (uint32_t t = 0u; !full && t + 1u < nAcc; ++t) {
                    Muls(partialH[t * 128u], partialH[t * 128u], static_cast<half>(auxF.GetValue(512u + t * 32u + hv)),
                         128);
                }
                if (!full && nAcc > 1u)
                    PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(2);
                TransDataTo5HD<half>(trDstList, trSrcList, trP);
                SetFlag<HardEvent::V_MTE1>(2);
                SetFlag<HardEvent::V_MTE3>(2);
                WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1Half[RB_L1H_A2_BASE + hv * 2048u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(a2Ub[0].GetPhyAddr()), 0, 1, 128u, 0, 0);
#endif
                SetFlag<HardEvent::MTE3_V>(2);
            }
            WaitFlag<HardEvent::V_MTE1>(2);
            WaitFlag<HardEvent::MTE3_V>(2);
            SetFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::MTE3_MTE1>(2);

            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::MTE3_MTE1>(0);
            SetFlag<HardEvent::MTE3_MTE1>(1);
            SetFlag<HardEvent::V_MTE1>(0);
            SetFlag<HardEvent::V_MTE1>(1);
            SetFlag<HardEvent::MTE1_FIX>(2);
            SetFlag<HardEvent::MTE1_FIX>(3);
            // Conv writeback is complete. hUb fits both delta halves. Each
            // shares the V->MTE1 lifetime of the corresponding smH slice.
            LocalTensor<half> deltaH = hUb.Get<half>();

#define RB_DRAIN_S_NEW(PHV, PL1OFF)                                                                                    \
    do {                                                                                                               \
        uint32_t _phv = (PHV);                                                                                         \
        uint32_t _pl1 = (PL1OFF);                                                                                      \
        uint32_t _p2p = _phv & 1u;                                                                                     \
        uint8_t _evDs = static_cast<uint8_t>(2u + _p2p);                                                               \
        uint32_t _dsOff = _p2p ? RB_L1H_DS1 : RB_L1H_DS0;                                                              \
        WaitFlag<HardEvent::V_MTE1>(0);                                                                                \
        WaitFlag<HardEvent::MTE3_MTE1>(0);                                                                             \
        CopyL1ToUb_Fast(smH[0], bL1Half[_pl1], 512u);                                                                  \
        SetFlag<HardEvent::MTE1_V>(0);                                                                                 \
        WaitFlag<HardEvent::V_MTE1>(1);                                                                                \
        WaitFlag<HardEvent::MTE3_MTE1>(1);                                                                             \
        CopyL1ToUb_Fast(smH[8192], bL1Half[_pl1 + 8192u], 512u);                                                       \
        SetFlag<HardEvent::MTE1_V>(1);                                                                                 \
        if ((_phv & 7u) == 7u) {                                                                                       \
            uint32_t _pb = _phv >> 3u;                                                                                 \
            uint32_t _pbp = _pb & 1u;                                                                                  \
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_pbp));                                                 \
            if (_pb + 2u < 4u) {                                                                                       \
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_pbp));                                            \
                CopyGmToL1_Fast(bL1[_pbp * 262144u],                                                                   \
                                state_gm + static_cast<uint64_t>(rdBaseH + (_pb + 2u) * 8u * 16384u) * 2ULL, 262144u); \
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(_pbp));                                             \
            }                                                                                                          \
        }                                                                                                              \
        half _cDecFinH = static_cast<half>(auxF.GetValue(256u + _phv));                                                \
        WaitFlag<HardEvent::FIX_MTE1>(_evDs);                                                                          \
        CopyL1ToUb_Fast(deltaH[0], bL1Half[_dsOff], 512u);                                                             \
        SetFlag<HardEvent::MTE1_V>(4);                                                                                 \
        CopyL1ToUb_Fast(deltaH[8192], bL1Half[_dsOff + 8192u], 512u);                                                  \
        SetFlag<HardEvent::MTE1_V>(5);                                                                                 \
        SetFlag<HardEvent::MTE1_FIX>(_evDs);                                                                           \
        WaitFlag<HardEvent::MTE1_V>(0);                                                                                \
        WaitFlag<HardEvent::MTE1_V>(4);                                                                                \
        CommitGdnHalf(smH[0], deltaH[0], _cDecFinH);                                                                   \
        SetFlag<HardEvent::V_MTE1>(0);                                                                                 \
        SetFlag<HardEvent::V_MTE3>(0);                                                                                 \
        WaitFlag<HardEvent::V_MTE3>(0);                                                                                \
        DataCopy(gStH[wrBaseH + _phv * 16384u], smH[0], 8192u);                                                        \
        SetFlag<HardEvent::MTE3_MTE1>(0);                                                                              \
        WaitFlag<HardEvent::MTE1_V>(1);                                                                                \
        WaitFlag<HardEvent::MTE1_V>(5);                                                                                \
        CommitGdnHalf(smH[8192], deltaH[8192], _cDecFinH);                                                             \
        SetFlag<HardEvent::V_MTE1>(1);                                                                                 \
        SetFlag<HardEvent::V_MTE3>(1);                                                                                 \
        WaitFlag<HardEvent::V_MTE3>(1);                                                                                \
        DataCopy(gStH[wrBaseH + _phv * 16384u + 8192u], smH[8192], 8192u);                                             \
        SetFlag<HardEvent::MTE3_MTE1>(1);                                                                              \
    } while (0)

            uint32_t prevL1HeadOff = 0u;
            for (uint32_t batch = 0u; batch < 4u; ++batch) {
                uint32_t bp = batch & 1u;
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(bp));
                for (uint32_t loc = 0u; loc < 8u; ++loc) {
                    uint32_t hv = batch * 8u + loc;
                    uint32_t hk = hv & 15u;
                    uint32_t p2c = hv & 1u;
                    uint8_t evDsCur = static_cast<uint8_t>(2u + p2c);
                    uint32_t dsCurOff = p2c ? RB_L1H_DS1 : RB_L1H_DS0;
                    uint32_t l1HeadOff = bp * 131072u + loc * 16384u;

                    // Launch Cube Pass 2(hv): dS = sum_{t=0..nAcc-1} (dRat[t]*u_t) @ k_t^T -> bL1Half[dsCurOff]!
                    WaitFlag<HardEvent::MTE1_FIX>(evDsCur);
                    LoadData(aL0H[2048u + p2c * 2048u], bL1Half[RB_L1H_A2_BASE + hv * 2048u], lpA8);
                    LoadData(bL0H[16384u + p2c * 2048u], aL1H[hk * 2048u], lpK);
                    SetFlag<HardEvent::MTE1_M>(1);
                    WaitFlag<HardEvent::MTE1_M>(1);
                    WaitFlag<HardEvent::FIX_M>(0);
                    Mmad(cL0H, aL0H[2048u + p2c * 2048u], bL0H[16384u + p2c * 2048u], mmP2);
                    SetFlag<HardEvent::M_FIX>(0);
                    WaitFlag<HardEvent::M_FIX>(0);
                    Fixpipe<half, half, CFG_NZ>(bL1Half[dsCurOff], cL0H, fpP2);
                    SetFlag<HardEvent::FIX_M>(0);
                    SetFlag<HardEvent::FIX_MTE1>(evDsCur);

                    // 1-Head Pipelined Drain of hv-1 IN PARALLEL with Cube Pass 2(hv) + next S_0 batch DMA!
                    if (hv > 0u) {
                        RB_DRAIN_S_NEW(hv - 1u, prevL1HeadOff);
                    }
                    prevL1HeadOff = l1HeadOff;
                }
            }
            RB_DRAIN_S_NEW(31u, prevL1HeadOff);
#undef RB_DRAIN_S_NEW
            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::V_MTE1>(0);
            WaitFlag<HardEvent::V_MTE1>(1);
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            WaitFlag<HardEvent::MTE3_MTE1>(1);
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::MTE1_FIX>(2);
            WaitFlag<HardEvent::MTE1_FIX>(3);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        int64_t rbCyc = GetSystemCycle() - cycStart;
        xray24[12] += rbCyc;
        if (folded) {
            pmu[3] += rbCyc;
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            return;
        }
        pmu[0] = rbCyc;
        GlobalTensor<float> gY;
        gY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), 11264u);
        LocalTensor<int64_t> pmuOut = auxUb.Get<int64_t>()[0];
        pmuOut.SetValue(0, pmu[0]);
        for (uint32_t i = 1; i < 8u; ++i)
            pmuOut.SetValue(i, 0);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gY[10304], auxF[0], 32u);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Reject()
    {
        // Invalidate the full int64 completion, including any stale high word.
        GlobalTensor<int32_t> completionGm;
        completionGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y_out), 11264u);
        LocalTensor<int32_t> failure = auxUb.Get<int32_t>();
        for (uint32_t i = 0; i < 8u; ++i)
            failure.SetValue(i, -1);
        PipeBarrier<PIPE_ALL>();
        DataCopy(completionGm[10304], failure, 8u);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Run(GM_ADDR df2StateGm = nullptr, MegaHandoff* megaOut = nullptr)
    {
        if (megaOut)
            megaOut->runDf2 = 0u;
        const int32_t mode31 = cmdHdr.GetValue(31), rows = cmdHdr.GetValue(28);
        if (mode31 == 5 && megaOut && df2StateGm) {
            // Mode 5: DF2-only bootstrap/drain inside Mega-OMC (0 separate draftExec needed).
            GlobalTensor<int32_t> gCmdM;
            gCmdM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cmd_gm), 4096u);
            LocalTensor<int32_t> mCmd = auxUb.Get<int32_t>()[0];
            DataCopy(mCmd[0], gCmdM[2592u], 16u);
            PipeBarrier<PIPE_ALL>();
            const uint32_t newCtx = static_cast<uint32_t>(cmdHdr.GetValue(24));
            const uint32_t stepTag = static_cast<uint32_t>(mCmd.GetValue(0));
            const uint32_t df2CtxLen = static_cast<uint32_t>(mCmd.GetValue(1));
            const uint32_t df2Flags = static_cast<uint32_t>(mCmd.GetValue(2));
            const uint32_t lmByteOff = static_cast<uint32_t>(mCmd.GetValue(3));
            const uint32_t endTicket = static_cast<uint32_t>(mCmd.GetValue(6));
            const uint32_t draftB = static_cast<uint32_t>(mCmd.GetValue(7));
            if (newCtx > 8u || draftB > 8u || (!newCtx && draftB < 2u) || (lmByteOff != 0u && lmByteOff != 16777216u) ||
                df2CtxLen > 18432u - newCtx) {
                Reject();
                return;
            }
            megaOut->runDf2 = 2u;
            megaOut->newCtx = newCtx;
            megaOut->ctxPosStart = df2CtxLen;
            megaOut->df2Flags = df2Flags;
            megaOut->lmByteOff = lmByteOff;
            megaOut->stepTag = stepTag;
            megaOut->endTicket = endTicket;
            megaOut->draftB = draftB;
            return;
        }
        const uint32_t bits = static_cast<uint32_t>(cmdHdr.GetValue(3));
        const uint32_t core = 1u | 2u | 2048u | 4096u | 65536u;
        const uint32_t policy = bits & ~131072u;
        const int32_t pos = cmdHdr.GetValue(1), route = cmdHdr.GetValue(19);
        if (cmdHdr.GetValue(0) != 40 || cmdHdr.GetValue(2) != 18432 || pos < 0 || pos > 18424 ||
            (policy != core && policy != (core | 524288u | 1048576u)) || (route != 0 && route != 128) ||
            cmdHdr.GetValue(4) != 40 || cmdHdr.GetValue(8) != 10 || cmdHdr.GetValue(9) != 40 ||
            cmdHdr.GetValue(10) != (route ? 16777216 : 0) || cmdHdr.GetValue(11) != 970 || cmdHdr.GetValue(12) != 7 ||
            cmdHdr.GetValue(13) != 3 || cmdHdr.GetValue(15) != 16465920 || cmdHdr.GetValue(16) != 2 ||
            cmdHdr.GetValue(17) != 10 || cmdHdr.GetValue(18) || cmdHdr.GetValue(20) || cmdHdr.GetValue(21) != 970 ||
            cmdHdr.GetValue(24) || cmdHdr.GetValue(27)) {
            Reject();
            return;
        }
        const uint32_t cpuMoeWord = static_cast<uint32_t>(cmdHdr.GetValue(22));
        const int32_t bank = cmdHdr.GetValue(23), prev = cmdHdr.GetValue(25), start = cmdHdr.GetValue(26);
        const uint32_t ticket = static_cast<uint32_t>(cmdHdr.GetValue(29));
        const uint32_t pleTicket = static_cast<uint32_t>(cmdHdr.GetValue(30));
        if (mode31 == 2 || (mode31 == 4 && megaOut && df2StateGm)) {
            const bool replay = (prev >= 1 && prev <= 7) || ((bank & 2) && prev >= 18 && prev <= 24);
            if (rows < 1 || rows > 8 || bank < 0 || bank > 3 || (mode31 == 4 && (route || rows < 2)) ||
                (cpuMoeWord &&
                 (route || rows <= 1 || (cpuMoeWord >> 24u) != 0x5cu || ((cpuMoeWord >> 16u) & 0xFFu) > 80u)) ||
                (ticket && (route || (ticket >> 24u) != 0x5au)) ||
                (pleTicket && (rows <= 1 || (pleTicket >> 24u) != 0x5bu)) ||
                (prev ? (!replay || start < 0 || start != pos - (prev & 15)) : start != 0)) {
                Reject();
                return;
            }
            RunBatchVerify(df2StateGm, (mode31 == 4) ? megaOut : nullptr);
            return;
        }
        if (cpuMoeWord || prev || start || ticket || pleTicket || bank < 0 || bank > 1) {
            Reject();
            return;
        }
        if (mode31 == 3 && ((rows >= 1 && rows <= 7) || (rows >= 18 && rows <= 24))) {
            RunGdnRollback(false);
            return;
        }
        if (mode31 == 0 && !bank && !rows) {
            RunSingle();
            return;
        }
        Reject();
    }

    __aicore__ inline void WriteSparseStatus(GlobalTensor<float> y, uint32_t pos, uint32_t rows)
    {
        LocalTensor<uint32_t> status = auxUb.Get<uint32_t>()[128];
        status.SetValue(0, pos);
        status.SetValue(1, rows);
        status.SetValue(2, sparseLayers);
        status.SetValue(3, (pos + (rows == 1u ? 1u : 0u)) >> 2u);
        for (uint32_t i = 4; i < 8; ++i)
            status.SetValue(i, 0u);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[10480], auxF[128], 8u);
    }

    __aicore__ __attribute__((noinline)) void RunSingle()
    {
        int64_t cycStart = GetSystemCycle();
        uint32_t nLayers = static_cast<uint32_t>(cmdHdr.GetValue(0));
        uint32_t pos = static_cast<uint32_t>(cmdHdr.GetValue(1));
        uint32_t maxCtx = static_cast<uint32_t>(cmdHdr.GetValue(2));
        uint32_t flags = static_cast<uint32_t>(cmdHdr.GetValue(3));

        GlobalTensor<int32_t> gCmd;
        gCmd.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cmd_gm), 4096u);

        for (uint32_t l = 0; l < nLayers; ++l) {
            curLayerIdx = l;
            if (l == 1u) {
                int64_t tp0 = GetSystemCycle();
                RunLayer1Ple(pos);
                pmu[1] += GetSystemCycle() - tp0;
            }
            DataCopy(layerCmd, gCmd[32u + l * 64u], 64u);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            if (!ValidLayer(l)) {
                Reject();
                return;
            }

            uint32_t isGdn = static_cast<uint32_t>(layerCmd.GetValue(0));
            uint32_t tb = static_cast<uint32_t>(layerCmd.GetValue(1));
            uint32_t eb = static_cast<uint32_t>(layerCmd.GetValue(2));
            uint32_t stOff = static_cast<uint32_t>(layerCmd.GetValue(3));
            uint32_t hcFmt = static_cast<uint32_t>(layerCmd.GetValue(4));
            uint32_t aFmt = static_cast<uint32_t>(layerCmd.GetValue(5));
            uint32_t bFmt = static_cast<uint32_t>(layerCmd.GetValue(6));
            uint32_t shFmt = static_cast<uint32_t>(layerCmd.GetValue(7));
            uint32_t kvRFmt = static_cast<uint32_t>(layerCmd.GetValue(8));
            uint32_t eGuFmt = static_cast<uint32_t>(layerCmd.GetValue(9));
            uint32_t eDnFmt = static_cast<uint32_t>(layerCmd.GetValue(10));
            uint32_t expBaseOff = static_cast<uint32_t>(layerCmd.GetValue(11));
            uint32_t expStride = static_cast<uint32_t>(layerCmd.GetValue(12));
            uint32_t expUpOff = static_cast<uint32_t>(layerCmd.GetValue(13));
            uint32_t expDnOff = static_cast<uint32_t>(layerCmd.GetValue(14));
            uint32_t hcAttnFmt = hcFmt & 0xFFu;
            uint32_t hcFfnFmt = ((hcFmt >> 8u) != 0u) ? (hcFmt >> 8u) : hcAttnFmt;

            int64_t th0 = GetSystemCycle();
            hcPhase = 0u;
            HcMix(tb, static_cast<uint32_t>(layerCmd.GetValue(15)), static_cast<uint32_t>(layerCmd.GetValue(16)),
                  static_cast<uint32_t>(layerCmd.GetValue(17)), hcAttnFmt, true);
            pmu[1] += GetSystemCycle() - th0;
            {
                int32_t hcTapSlot = GetDf2HcMixTapSlot(l, flags);
                if (hcTapSlot >= 0) {
                    DataCopy(workF[0], gSt[SCR_X], 2048u);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(gSt[SCR_DF2_TAP + static_cast<uint32_t>(hcTapSlot) * 2048u], workF[0], 2048u);
                    PipeBarrier<PIPE_ALL>();
                }
            }

            if (isGdn) {
                RunGdn(tb, stOff, pos, aFmt, bFmt, static_cast<uint32_t>(layerCmd.GetValue(18)),
                       static_cast<uint32_t>(layerCmd.GetValue(19)), static_cast<uint32_t>(layerCmd.GetValue(20)),
                       static_cast<uint32_t>(layerCmd.GetValue(21)), static_cast<uint32_t>(layerCmd.GetValue(22)),
                       static_cast<uint32_t>(layerCmd.GetValue(23)), static_cast<uint32_t>(layerCmd.GetValue(24)));
            } else {
                RunQsa(tb, stOff, pos, maxCtx, aFmt, bFmt, kvRFmt, static_cast<uint32_t>(layerCmd.GetValue(18)),
                       static_cast<uint32_t>(layerCmd.GetValue(19)), static_cast<uint32_t>(layerCmd.GetValue(20)),
                       static_cast<uint32_t>(layerCmd.GetValue(21)), static_cast<uint32_t>(layerCmd.GetValue(22)),
                       static_cast<uint32_t>(layerCmd.GetValue(23)));
            }

            int64_t th1 = GetSystemCycle();
            hcPhase = 1u;
            HcMix(tb, static_cast<uint32_t>(layerCmd.GetValue(25)), static_cast<uint32_t>(layerCmd.GetValue(26)),
                  static_cast<uint32_t>(layerCmd.GetValue(27)), hcFfnFmt, true, SCR_BLK);
            pmu[1] += GetSystemCycle() - th1;

            RunMoe(tb, eb, shFmt, 10u, eGuFmt, eDnFmt, static_cast<uint32_t>(layerCmd.GetValue(28)),
                   static_cast<uint32_t>(layerCmd.GetValue(29)), static_cast<uint32_t>(layerCmd.GetValue(30)),
                   static_cast<uint32_t>(layerCmd.GetValue(31)), static_cast<uint32_t>(layerCmd.GetValue(32)),
                   expBaseOff, expStride, expUpOff, expDnOff);
            if (pmu[5] < 0) {
                Reject();
                return;
            }
            {
                int64_t th2 = GetSystemCycle();
                HcCombine(SCR_BLK);
                int64_t dtH2 = GetSystemCycle() - th2;
                pmu[1] += dtH2;
                if (cmdHdr.GetValue(18) == 2)
                    xray[15] += dtH2;
            }
        }

        int32_t bestTok = -1;
        float bestLogit = -1e30f;
        curLayerIdx = 40u;
        if (flags & 1u) {
            int64_t tl0 = GetSystemCycle();
            {
                uint32_t ohBank = static_cast<uint32_t>(cmdHdr.GetValue(4));
                uint32_t ohNorm = static_cast<uint32_t>(cmdHdr.GetValue(5));
                uint32_t ohDown = static_cast<uint32_t>(cmdHdr.GetValue(6));
                uint32_t ohUp = static_cast<uint32_t>(cmdHdr.GetValue(7));
                uint32_t ohFmt = static_cast<uint32_t>(cmdHdr.GetValue(8));
                HcMix(ohBank, ohNorm, ohDown, ohUp, ohFmt, false);
            }

            uint32_t lmBank = static_cast<uint32_t>(cmdHdr.GetValue(9));
            uint32_t lmOff = static_cast<uint32_t>(cmdHdr.GetValue(10));
            uint32_t lmNT = static_cast<uint32_t>(cmdHdr.GetValue(11));
            uint32_t lmFmt = static_cast<uint32_t>(cmdHdr.GetValue(12));
            {
                int32_t bestNt = 0;
                float dummyMax = -1e30f;
                GemvQuant(lmFmt, lmBank, lmOff, lmNT * 256u, 2048u, SCR_X, 0u, 2u, 1.0f, false, &bestNt, &dummyMax);
                constexpr uint32_t chunkSz = 135168u;
                uint32_t tileByteOff = static_cast<uint32_t>(bestNt) * 2u * chunkSz;
                GemvQuant(lmFmt, lmBank, lmOff + tileByteOff, 256u, 2048u, SCR_X, SCR_Y_TMP, 0u, 1.0f, true);
                DataCopy(acc, gSt[SCR_Y_TMP], 256u);
                PipeBarrier<PIPE_ALL>();
                bestTok = bestNt * 256;
                bestLogit = acc.GetValue(0);
                for (int32_t j = 1; j < 256; ++j) {
                    float v = acc.GetValue(j);
                    if (v > bestLogit) {
                        bestLogit = v;
                        bestTok = bestNt * 256 + j;
                    }
                }
            }
            if (cmdHdr.GetValue(18) == 0)
                pmu[7] += GetSystemCycle() - tl0;
        }

        pmu[0] = GetSystemCycle() - cycStart;

        GlobalTensor<float> gY;
        gY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), 11264u);
        LocalTensor<int64_t> pmuOut = auxUb.Get<int64_t>()[0];
        for (uint32_t i = 0; i < 8u; ++i)
            pmuOut.SetValue(i, pmu[i]);
        LocalTensor<int32_t> tokOut = auxUb.Get<int32_t>()[16];
        tokOut.SetValue(0, bestTok);
        auxF.SetValue(17, bestLogit);
        for (uint32_t k = 0; k < 8u; ++k)
            tokOut.SetValue(2u + k, topE[k]);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gY[10304], auxF[0], 32u);
        if (pos >= 4096u)
            WriteSparseStatus(gY, pos, 1u);
        PipeBarrier<PIPE_ALL>();
        if (cmdHdr.GetValue(18) == 2) {
            LocalTensor<int64_t> xrOut = auxUb.Get<int64_t>()[0];
            for (uint32_t i = 0; i < 16u; ++i)
                xrOut.SetValue(i, xray[i]);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[10432], auxF[0], 32u);
            PipeBarrier<PIPE_ALL>();
        }
    }
};

struct Df2NativeCtx {
#include "dec70_df2_gemm_w8.inl"
#include "dec70_df2_gemm_aw4.inl"
#include "dec70_df2_attn.inl"
#include "dec70_df2_lm.inl"
#include "dec70_df2_phase.inl"
};

__aicore__ __attribute__((noinline)) void RunTargetPhase(
    GM_ADDR w0, GM_ADDR w1, GM_ADDR w2, GM_ADDR w3, GM_ADDR w4, GM_ADDR w5, GM_ADDR w6, GM_ADDR w7, GM_ADDR w8,
    GM_ADDR w9, GM_ADDR w10, GM_ADDR w11, GM_ADDR w12, GM_ADDR w13, GM_ADDR w14, GM_ADDR w15, GM_ADDR w16, GM_ADDR w17,
    GM_ADDR w18, GM_ADDR w19, GM_ADDR w20, GM_ADDR w21, GM_ADDR w22, GM_ADDR w23, GM_ADDR w24, GM_ADDR w25, GM_ADDR w26,
    GM_ADDR w27, GM_ADDR w28, GM_ADDR w29, GM_ADDR w30, GM_ADDR w31, GM_ADDR w32, GM_ADDR w33, GM_ADDR w34, GM_ADDR w35,
    GM_ADDR w36, GM_ADDR w37, GM_ADDR w38, GM_ADDR w39, GM_ADDR w40, GM_ADDR state, GM_ADDR cmd, GM_ADDR x_in,
    GM_ADDR df2_state, GM_ADDR y_out, MegaHandoff& handoff)
{
    Q4StageCtx ctx;
    ctx.Init(w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21, w22,
             w23, w24, w25, w26, w27, w28, w29, w30, w31, w32, w33, w34, w35, w36, w37, w38, w39, w40, state, cmd, x_in,
             y_out);
    ctx.Run(df2_state, &handoff);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ __attribute__((noinline)) void RunDf2Phase(GM_ADDR df2_bank, GM_ADDR df2_aux, GM_ADDR df2_state, GM_ADDR w40,
                                                      GM_ADDR state, const MegaHandoff& handoff)
{
    int64_t tDf0 = GetSystemCycle();
    Df2NativeCtx df2;
    df2.InitMega(df2_bank, df2_aux, df2_state, w40, state + static_cast<uint64_t>(SCR_DF2_TAP) * 4ULL, tDf0);
    df2.RunMegaPhase(handoff.runDf2, handoff.newCtx, handoff.ctxPosStart, handoff.df2Flags, handoff.lmByteOff,
                     handoff.stepTag, handoff.endTicket, handoff.draftB);
    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void emoe_q4_full41(
    GM_ADDR w0, GM_ADDR w1, GM_ADDR w2, GM_ADDR w3, GM_ADDR w4, GM_ADDR w5, GM_ADDR w6, GM_ADDR w7, GM_ADDR w8,
    GM_ADDR w9, GM_ADDR w10, GM_ADDR w11, GM_ADDR w12, GM_ADDR w13, GM_ADDR w14, GM_ADDR w15, GM_ADDR w16, GM_ADDR w17,
    GM_ADDR w18, GM_ADDR w19, GM_ADDR w20, GM_ADDR w21, GM_ADDR w22, GM_ADDR w23, GM_ADDR w24, GM_ADDR w25, GM_ADDR w26,
    GM_ADDR w27, GM_ADDR w28, GM_ADDR w29, GM_ADDR w30, GM_ADDR w31, GM_ADDR w32, GM_ADDR w33, GM_ADDR w34, GM_ADDR w35,
    GM_ADDR w36, GM_ADDR w37, GM_ADDR w38, GM_ADDR w39, GM_ADDR w40, GM_ADDR state, GM_ADDR cmd, GM_ADDR x_in,
    GM_ADDR df2_bank, GM_ADDR df2_aux, GM_ADDR df2_state, GM_ADDR y_out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling; // Static layout; no ATC-generated tiling decoder required.
    MegaHandoff handoff{};
    RunTargetPhase(w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21,
                   w22, w23, w24, w25, w26, w27, w28, w29, w30, w31, w32, w33, w34, w35, w36, w37, w38, w39, w40, state,
                   cmd, x_in, df2_state, y_out, handoff);
    if (handoff.runDf2 != 0u) {
        RunDf2Phase(df2_bank, df2_aux, df2_state, w40, state, handoff);
    }
}
