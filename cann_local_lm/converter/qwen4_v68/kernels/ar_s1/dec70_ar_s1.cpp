// Standalone Pure Non-Speculative Autoregressive Decode S=1 OMC (dec70_ar_s1.omc).
// Completely isolated from BatchVerify / Rollback / Df2NativeCtx so S=1 owns full L1/UB/register budget,
// supports <1s .omc hot-swap, and preserves HAD-W24 C=144 Ki-DLV mailbox (mode31=0, route=128) compatibility.
#include "ar_s1_prelude.inl"

struct ArS1Ctx {
#include "ar_s1_ctx.inl"
#include "ar_s1_gemv.inl"
#include "ar_s1_hcmix.inl"
#include "ar_s1_gdn.inl"
#include "ar_s1_qsa.inl"
#include "ar_s1_moe_w3.inl"
    __aicore__ inline bool ValidLayer(uint32_t l) const
    {
        (void)l;
        return true;
    }
    __aicore__ inline void Reject() { pmu[0] = -1; }
    __aicore__ inline void WriteSparseStatus(GlobalTensor<float> y, uint32_t pos)
    {
        LocalTensor<uint32_t> status = auxUb.Get<uint32_t>()[128];
        status.SetValue(0, pos);
        status.SetValue(1, 1u);
        status.SetValue(2, sparseLayers);
        status.SetValue(3, (pos + 1u) >> 2u);
        for (uint32_t i = 4u; i < 8u; ++i)
            status.SetValue(i, 0u);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[10480], auxF[128], 8u);
    }

    // Ultra-fast S=1 SymW4_B128 streaming GEMV (LM Head single-pass exact ArgMax + SymW4 fallback).
    // mode_out == 0: write gSt[y_off_f32 + nt*256]
    // mode_out == 2: single-pass exact inline ArgMax -> *best_id_out, *best_val_out (ZERO 2nd pass!)
    __aicore__ __attribute__((noinline)) void RunArSingle()
    {
        if (cmdHdr.GetValue(31) != 0) {
            Reject();
            GlobalTensor<float> gY;
            gY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), 11264u);
            LocalTensor<int64_t> pmuOut = auxUb.Get<int64_t>()[0];
            pmuOut.SetValue(0, -1);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[10304], auxF[0], 8u);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        int64_t cycStart = GetSystemCycle();
        uint32_t nLayers = static_cast<uint32_t>(cmdHdr.GetValue(0));
        uint32_t pos = static_cast<uint32_t>(cmdHdr.GetValue(1));
        uint32_t maxCtx = static_cast<uint32_t>(cmdHdr.GetValue(2));
        uint32_t flags = static_cast<uint32_t>(cmdHdr.GetValue(3));
        uint32_t ticket = static_cast<uint32_t>(cmdHdr.GetValue(29));
        uint32_t pleTicket = static_cast<uint32_t>(cmdHdr.GetValue(30));

        GlobalTensor<int32_t> gCmd;
        gCmd.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cmd_gm), 4096u);

        const bool xrOn = (cmdHdr.GetValue(18) == 2);
        bool prevCombined = true;
        for (uint32_t l = 0; l < nLayers; ++l) {
            curLayerIdx = l;
            if (l == 1u) {
                if ((pleTicket >> 24u) == 0x5bu) {
                    int64_t tw0 = xrOn ? GetSystemCycle() : 0;
                    if (!WaitPleReady(pleTicket)) {
                        Reject();
                        return;
                    }
                    if (xrOn)
                        xray[15] += GetSystemCycle() - tw0;
                }
                int64_t tp0 = xrOn ? GetSystemCycle() : 0;
                RunLayer1Ple(pos);
                if (xrOn)
                    xray[3] += GetSystemCycle() - tp0;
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

            int64_t th0 = xrOn ? GetSystemCycle() : 0;
            HcMix(tb, static_cast<uint32_t>(layerCmd.GetValue(15)), static_cast<uint32_t>(layerCmd.GetValue(16)),
                  static_cast<uint32_t>(layerCmd.GetValue(17)), hcAttnFmt, true,
                  (!prevCombined) ? SCR_BLK : 0xFFFFFFFFu);
            if (xrOn)
                xray[0] += GetSystemCycle() - th0;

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

            int64_t th1 = xrOn ? GetSystemCycle() : 0;
            HcMix(tb, static_cast<uint32_t>(layerCmd.GetValue(25)), static_cast<uint32_t>(layerCmd.GetValue(26)),
                  static_cast<uint32_t>(layerCmd.GetValue(27)), hcFfnFmt, true, SCR_BLK);
            if (xrOn)
                xray[1] += GetSystemCycle() - th1;

            RunMoe(tb, eb, shFmt, 10u, eGuFmt, eDnFmt, static_cast<uint32_t>(layerCmd.GetValue(28)),
                   static_cast<uint32_t>(layerCmd.GetValue(29)), static_cast<uint32_t>(layerCmd.GetValue(30)),
                   static_cast<uint32_t>(layerCmd.GetValue(31)), static_cast<uint32_t>(layerCmd.GetValue(32)),
                   expBaseOff, expStride, expUpOff, expDnOff);
            if (pmu[5] < 0) {
                Reject();
                return;
            }

            bool needCombineNow = (l == 0u && ((flags & 2u) != 0u)) || (l + 1u == nLayers);
            if (needCombineNow) {
                int64_t tc0 = xrOn ? GetSystemCycle() : 0;
                HcCombine(SCR_BLK);
                if (xrOn)
                    xray[2] += GetSystemCycle() - tc0;
                prevCombined = true;
            } else {
                prevCombined = false;
            }
        }

        int32_t bestTok = -1;
        float bestLogit = -1e30f;
        curLayerIdx = 40u;
        {
            int64_t toh0 = xrOn ? GetSystemCycle() : 0;
            HcMix(static_cast<uint32_t>(cmdHdr.GetValue(4)), static_cast<uint32_t>(cmdHdr.GetValue(5)),
                  static_cast<uint32_t>(cmdHdr.GetValue(6)), static_cast<uint32_t>(cmdHdr.GetValue(7)),
                  static_cast<uint32_t>(cmdHdr.GetValue(8)), false);
            int64_t tlm0 = xrOn ? GetSystemCycle() : 0;
            if (xrOn)
                xray[13] += tlm0 - toh0;
            uint32_t lmBank = static_cast<uint32_t>(cmdHdr.GetValue(9));
            uint32_t lmOff = static_cast<uint32_t>(cmdHdr.GetValue(10));
            uint32_t lmNT = static_cast<uint32_t>(cmdHdr.GetValue(11));
            (void)cmdHdr.GetValue(12);
            GemvSymW4_B128_S1(lmBank, lmOff, lmNT, 4u, SCR_X, 0u, 2u, false, &bestTok, &bestLogit);
            if (xrOn)
                xray[14] += GetSystemCycle() - tlm0;
        }
        pmu[0] = GetSystemCycle() - cycStart;
        GlobalTensor<float> gY;
        gY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), 11264u);
        LocalTensor<int64_t> pmuOut = auxUb.Get<int64_t>()[0];
        for (uint32_t i = 0u; i < 8u; ++i)
            pmuOut.SetValue(i, pmu[i]);
        LocalTensor<int32_t> tokOut = auxUb.Get<int32_t>()[16];
        tokOut.SetValue(0, bestTok);
        auxF.SetValue(17, bestLogit);
        for (uint32_t k = 0u; k < 8u; ++k)
            tokOut.SetValue(2u + k, topE[k]);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gY[10304], auxF[0], 32u);
        if (xrOn) {
            PipeBarrier<PIPE_ALL>();
            LocalTensor<int64_t> xrOut = auxUb.Get<int64_t>()[0];
            for (uint32_t xi = 0u; xi < 16u; ++xi)
                xrOut.SetValue(xi, xray[xi]);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[10432], auxF[0], 32u);
        }
        if (pos >= 4096u)
            WriteSparseStatus(gY, pos);
        PipeBarrier<PIPE_ALL>();
        if ((ticket >> 24u) == 0x5au) {
            DataCopy(workF[0], gY[10304u], 192u);
            PipeBarrier<PIPE_ALL>();
            LocalTensor<uint32_t> bell = auxUb.Get<uint32_t>();
            bell.SetValue(0, ticket);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[10496u], auxF[0], 8u);
            PipeBarrier<PIPE_ALL>();
        }
    }
};

extern "C" __global__ __aicore__ void emoe_q4_full41(
    GM_ADDR w0, GM_ADDR w1, GM_ADDR w2, GM_ADDR w3, GM_ADDR w4, GM_ADDR w5, GM_ADDR w6, GM_ADDR w7, GM_ADDR w8,
    GM_ADDR w9, GM_ADDR w10, GM_ADDR w11, GM_ADDR w12, GM_ADDR w13, GM_ADDR w14, GM_ADDR w15, GM_ADDR w16, GM_ADDR w17,
    GM_ADDR w18, GM_ADDR w19, GM_ADDR w20, GM_ADDR w21, GM_ADDR w22, GM_ADDR w23, GM_ADDR w24, GM_ADDR w25, GM_ADDR w26,
    GM_ADDR w27, GM_ADDR w28, GM_ADDR w29, GM_ADDR w30, GM_ADDR w31, GM_ADDR w32, GM_ADDR w33, GM_ADDR w34, GM_ADDR w35,
    GM_ADDR w36, GM_ADDR w37, GM_ADDR w38, GM_ADDR w39, GM_ADDR w40, GM_ADDR state, GM_ADDR cmd, GM_ADDR x_in,
    GM_ADDR y_out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    ArS1Ctx ctx;
    ctx.Init(w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21, w22,
             w23, w24, w25, w26, w27, w28, w29, w30, w31, w32, w33, w34, w35, w36, w37, w38, w39, w40, state, cmd, x_in,
             y_out);
    ctx.RunArSingle();
    PipeBarrier<PIPE_ALL>();
}
