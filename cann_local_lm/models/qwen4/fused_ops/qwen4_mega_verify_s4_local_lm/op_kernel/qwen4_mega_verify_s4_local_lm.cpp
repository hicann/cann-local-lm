// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef QWEN4_MEGA_GATE_SLOTS
#define QWEN4_MEGA_GATE_SLOTS 5
#endif
#include "qwen4_mega_verify_s4_tiling.h"
#include "qwen4_mega_gdn_layer.h"
#include "qsa_full_layer_mega.h"
#include "ple_and_lm_head_mega.h"

namespace {
using namespace AscendC;
using namespace qwen4_mega;

__aicore__ inline void CopyBytesGmToGm(GM_ADDR dstAddr, GM_ADDR srcAddr, uint32_t bytes)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<TPosition::VECCALC, half, 32768U>(); // 64 KiB
    const uint32_t elems = bytes / 2U;
    GlobalTensor<half> srcGm, dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(srcAddr), elems);
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dstAddr), elems);
    DataCopy(buf, srcGm, elems);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    DataCopy(dstGm, buf, elems);
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void WriteScalarI32(GM_ADDR dstAddr, int32_t val)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<TPosition::VECCALC, int32_t, 8U>();
    buf.SetValue(0, val);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    GlobalTensor<int32_t> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dstAddr), 1U);
    DataCopyPad(dstGm, buf, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline void LoadWordsFromGm(uint32_t* dst, GM_ADDR cmdAddr, uint32_t wordOff, uint32_t count)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<TPosition::VECCALC, uint32_t, 64U>();
    GlobalTensor<uint32_t> cmdGm;
    cmdGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(cmdAddr), kCmdInt32Count);
    DataCopy(buf, cmdGm[wordOff], count);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    for (uint32_t i = 0U; i < count; ++i) {
        dst[i] = buf.GetValue(i);
    }
}
} // namespace

// NOLINTNEXTLINE(cpp/function-metrics) AscendC kernel ABI requires flat GM_ADDR arguments (54 inputs, 1 output)
extern "C" __global__ __aicore__ void qwen4_mega_verify_s4_local_lm(
    GM_ADDR w0, GM_ADDR w1, GM_ADDR w2, GM_ADDR w3, GM_ADDR w4, GM_ADDR w5, GM_ADDR w6, GM_ADDR w7, GM_ADDR w8,
    GM_ADDR w9, GM_ADDR k0, GM_ADDR k1, GM_ADDR k2, GM_ADDR k3, GM_ADDR k4, GM_ADDR k5, GM_ADDR k6, GM_ADDR k7,
    GM_ADDR k8, GM_ADDR k9, GM_ADDR v0, GM_ADDR v1, GM_ADDR v2, GM_ADDR v3, GM_ADDR v4, GM_ADDR v5, GM_ADDR v6,
    GM_ADDR v7, GM_ADDR v8, GM_ADDR v9, GM_ADDR qsaScale0, GM_ADDR qsaScale1, GM_ADDR qsaScale2, GM_ADDR qsaScale3,
    GM_ADDR qsaScale4, GM_ADDR qsaScale5, GM_ADDR qsaScale6, GM_ADDR qsaScale7, GM_ADDR qsaScale8, GM_ADDR qsaScale9,
    GM_ADDR qsaIndex0, GM_ADDR qsaIndex1, GM_ADDR qsaIndex2, GM_ADDR qsaIndex3, GM_ADDR qsaIndex4, GM_ADDR qsaIndex5,
    GM_ADDR qsaIndex6, GM_ADDR qsaIndex7, GM_ADDR qsaIndex8, GM_ADDR qsaIndex9, GM_ADDR ropeTable, GM_ADDR state,
    GM_ADDR cmd, GM_ADDR xIn, GM_ADDR yOut, GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4MegaVerifyS4Tiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(plan);
    static_cast<void>(workspace);

    GM_ADDR wSegs[kMaxWeightSegs] = {w0, w1, w2, w3, w4, w5, w6, w7, w8, w9};
    GM_ADDR kSegs[kNumQsaLayers] = {k0, k1, k2, k3, k4, k5, k6, k7, k8, k9};
    GM_ADDR vSegs[kNumQsaLayers] = {v0, v1, v2, v3, v4, v5, v6, v7, v8, v9};
    GM_ADDR qsaScaleSegs[kNumQsaLayers] = {qsaScale0, qsaScale1, qsaScale2, qsaScale3, qsaScale4,
                                           qsaScale5, qsaScale6, qsaScale7, qsaScale8, qsaScale9};
    GM_ADDR qsaIndexSegs[kNumQsaLayers] = {qsaIndex0, qsaIndex1, qsaIndex2, qsaIndex3, qsaIndex4,
                                           qsaIndex5, qsaIndex6, qsaIndex7, qsaIndex8, qsaIndex9};

    MegaCmdHeader hdr{};
    LoadWordsFromGm(reinterpret_cast<uint32_t*>(&hdr), cmd, 0U, kCmdHdrWords);
    if (hdr.magic != kMegaMagic || hdr.liveTokens < 1U || hdr.liveTokens > kMaxLiveTokens ||
        hdr.startLayer >= kNumLayers || hdr.endLayer > kNumLayers || hdr.startLayer >= hdr.endLayer) {
        return;
    }

    int64_t pmu[16] = {};
    const int64_t cycStart = GetSystemCycle();

    // Stage 0: Read defer replay meta, copy x_in -> state[kStActHWideOff], seed GDN scalars
    MegaDeferMeta meta{};
    LoadWordsFromGm(reinterpret_cast<uint32_t*>(&meta), PtrAt(state, kStDeferMetaOff), 0U, 8U);
    const uint32_t prevAccepted = (hdr.committedSlot < 4U) ? (hdr.committedSlot + 1U) : 4U;
    const bool allowRollback = ((hdr.flags & kFlagRunGdnRollback) != 0U);
    const bool doReplay = allowRollback && (meta.magic == kDeferMetaMagic) && (hdr.gdnBank != meta.lastCmdBank) &&
                          (hdr.pos == meta.lastPos + prevAccepted);
    const uint32_t step1Diag = hdr.reserved[1]; // bit0=skip GDN commit, bit1=skip PLE 4-slot, bit2=skip Conv flip
    const bool doGdnReplay = doReplay && ((step1Diag & (1U << 0)) == 0U);
    const bool doPleReplay = doReplay && ((step1Diag & (1U << 1)) == 0U);
    const uint32_t gdnRdBank = doGdnReplay ? (meta.gdnActiveBank & 1U) : 0U;
    const uint32_t gdnWrBank = doGdnReplay ? (gdnRdBank ^ 1U) : 0U;
    pmu[12] = doReplay ? 1 : 0;
    pmu[13] = static_cast<int64_t>(meta.magic);
    pmu[14] = static_cast<int64_t>(gdnRdBank);
    pmu[15] = static_cast<int64_t>(gdnWrBank);

    CopyBytesGmToGm(PtrAt(state, kStActHWideOff), xIn, hdr.liveTokens * kWideHiddenSize * 2U);
    WriteScalarI32(PtrAt(state, kStActSeqLenOff), static_cast<int32_t>(hdr.liveTokens));
    WriteScalarI32(PtrAt(state, kStActPrevAccOff), static_cast<int32_t>(prevAccepted));
    WriteScalarI32(PtrAt(state, kStActCommitSlotOff), 0);
    PipeBarrier<PIPE_ALL>();

    uint32_t hWidePing = 0U;
    bool pendingMoeResidual = false;
    for (uint32_t l = hdr.startLayer; l < hdr.endLayer; ++l) {
        LayerOffsetDesc desc{};
        LoadWordsFromGm(reinterpret_cast<uint32_t*>(&desc), cmd, kCmdLayersBaseWord + l * kLayerDescWords,
                        kLayerDescWords);
        const bool hasPreResidual = pendingMoeResidual;
        const bool isLastLayer = (l + 1U == hdr.endLayer);
        const bool applyFinal = isLastLayer && ((hdr.flags & kFlagDumpHiddenYout) != 0U) &&
                                ((hdr.flags & kFlagRunLmHead) == 0U);
        if (desc.layerType == kLayerTypeGdn) {
            RunGdnFullLayerMega(wSegs, state, hdr, desc, hasPreResidual, applyFinal, hWidePing, pmu, doGdnReplay,
                                gdnRdBank, gdnWrBank);
            pendingMoeResidual = !applyFinal;
        } else if (desc.layerType == kLayerTypeQsa) {
            // QSA reads/writes canonical kStActHWideOff; sync if GDN left h_wide in alt ping-pong slot
            if (hWidePing != 0U) {
                CopyBytesGmToGm(PtrAt(state, kStActHWideOff), PtrAt(state, kStActHWideAltOff),
                                hdr.liveTokens * kWideHiddenSize * 2U);
                hWidePing = 0U;
            }
            const int64_t tq0 = ((hdr.flags & kFlagEnablePmu) != 0U) ? GetSystemCycle() : 0;
            const uint32_t qIdx = desc.subLayerIdx;
            qsa_mega::RunQsaFullLayerMega(hdr, desc, wSegs[desc.weightSeg], wSegs[desc.moeSeg], kSegs[qIdx],
                                          vSegs[qIdx], qsaScaleSegs[qIdx], qsaIndexSegs[qIdx], ropeTable, state,
                                          hasPreResidual, plan.modeFlags, doReplay, prevAccepted, wSegs);
            PipeBarrier<PIPE_ALL>();
            if ((hdr.flags & kFlagEnablePmu) != 0U) {
                pmu[8] += (GetSystemCycle() - tq0);
            }
            pendingMoeResidual = true;
        }
        // PLE injection after Layer 0: FIRST fold Layer 0 MoE residual into h_wide (matching
        // build_qwen4_single_omc.py), then run ColdPle in-place on h_wide, leaving pendingMoeResidual=false for Layer 1
        // mHC1!
        if (l == 0U && ((hdr.flags & kFlagRunPle) != 0U)) {
            PleDesc ple{};
            LoadWordsFromGm(reinterpret_cast<uint32_t*>(&ple), cmd, kCmdPleBaseWord, 64U);
            if (ple.pleGateOff != 0xFFFFFFFFU && ple.pleProjOff != 0xFFFFFFFFU && ple.pleNormOff != 0xFFFFFFFFU) {
                if (pendingMoeResidual) {
                    GM_ADDR hNow = PtrAt(state, (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff);
                    GM_ADDR hDst = PtrAt(state, (hWidePing == 0U) ? kStActHWideAltOff : kStActHWideOff);
                    mega_ab::RunFinalResidualAdd(hNow, PtrAt(state, kStActMoeOutOff), PtrAt(state, kStActGates2Off),
                                                 hDst, hdr.liveTokens);
                    hWidePing ^= 1U;
                    pendingMoeResidual = false;
                    PipeBarrier<PIPE_ALL>();
                }
                GM_ADDR pleBase = wSegs[hdr.pleSeg];
                GM_ADDR hCur = PtrAt(state, (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff);
                GM_ADDR pleKeyW = (ple.reserved[0] != 0xFFFFFFFFU && ple.reserved[0] != 0U) ?
                                      PtrAt(pleBase, ple.reserved[0]) :
                                      nullptr;
                GM_ADDR pleValW = (ple.reserved[1] != 0xFFFFFFFFU && ple.reserved[1] != 0U) ?
                                      PtrAt(pleBase, ple.reserved[1]) :
                                      nullptr;
                GM_ADDR pleKeyTmp = PtrAt(state, kStActQsaTmpOff + 524288ULL); // 64 KiB scratch
                GM_ADDR pleValTmp = PtrAt(state, kStActQsaTmpOff + 589824ULL); // 16 KiB scratch
                const int64_t tp0 = ((hdr.flags & kFlagEnablePmu) != 0U) ? GetSystemCycle() : 0;
                const bool pleUseZn128 = ((ple.reserved[2] & 1U) != 0U);
                qwen4_mega_tail::RunPleInjectMega(
                    hCur, PtrAt(state, kStPleHistOff + 262144ULL), PtrAt(state, kStPleHistOff),
                    PtrAt(pleBase, ple.pleNormOff), PtrAt(pleBase, ple.pleNormOff + 8192U * 2U),
                    PtrAt(pleBase, ple.pleGateOff), PtrAt(pleBase, ple.pleProjOff), pleKeyW, pleValW, pleKeyTmp,
                    pleValTmp, hdr.liveTokens, 1.0e-6f, doPleReplay, hdr.committedSlot, pleUseZn128);
                PipeBarrier<PIPE_ALL>();
                if ((hdr.flags & kFlagEnablePmu) != 0U) {
                    pmu[9] += (GetSystemCycle() - tp0);
                }
            }
        }
    }

    // Final Output Head + RMSNorm + TK=1 LM-Head + In-Kernel Streaming Top-1 Argmax
    if ((hdr.flags & kFlagRunLmHead) != 0U) {
        LmHeadDesc lm{};
        LoadWordsFromGm(reinterpret_cast<uint32_t*>(&lm), cmd, kCmdLmHeadBaseWord, 64U);
        if (lm.lmWeightOff != 0xFFFFFFFFU) {
            GM_ADDR lmBase = wSegs[hdr.lmSeg];
            GM_ADDR hCur = PtrAt(state, (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff);
            GM_ADDR hNxt = PtrAt(state, (hWidePing == 0U) ? kStActHWideAltOff : kStActHWideOff);
            GM_ADDR xNorm = PtrAt(state, kStActXNormOff);
            GM_ADDR xA8 = PtrAt(state, kStActXA8Off);
            GM_ADDR xScale = PtrAt(state, kStActXScaleOff);
            GM_ADDR gates1 = PtrAt(state, kStActGates1Off);
            GM_ADDR gates2 = PtrAt(state, kStActGates2Off);
            GM_ADDR moeOut = PtrAt(state, kStActMoeOutOff);
            const float eps = BitsToFloat(lm.epsBits != 0U ? lm.epsBits : 0x358637BDU);
            const int64_t tl0 = ((hdr.flags & kFlagEnablePmu) != 0U) ? GetSystemCycle() : 0;
            bool lmA8Ready = false;
            if (lm.mhcNormOff != 0xFFFFFFFFU && lm.mhcDownOff != 0xFFFFFFFFU && lm.mhcUpOff != 0xFFFFFFFFU) {
                Qwen4HcTiling lmMhc{};
                lmMhc.rows = hdr.liveTokens;
                lmMhc.epsilon = eps;
                lmMhc.reserved = 0U; // hasResidual=true (fold last MoE), emitA8=true (no double RMSNorm!)
                GM_ADDR lmMhcNormBase = PickTierASegBase(wSegs, lmBase, lm.reserved[1], 16U);
                if (hdr.lmMhcFmt == kMhcFmtW8a8Pc) {
                    mega_mhc::RunMhcDecodeW8a8(
                        hCur, moeOut, gates2, PtrAt(lmMhcNormBase, lm.mhcNormOff), PtrAt(lmBase, lm.mhcDownOff),
                        PtrAt(lmBase, lm.mhcUpOff), PtrAt(lmBase, lm.mhcInjectOff), PtrAt(lmBase, lm.mhcDownScaleOff),
                        PtrAt(lmBase, lm.mhcUpScaleOff), hNxt, xNorm, gates1, xA8, xScale, lmMhc);
                } else {
                    mega_mhc::RunMhcDecode(hCur, moeOut, gates2, PtrAt(lmMhcNormBase, lm.mhcNormOff),
                                           PtrAt(lmBase, lm.mhcDownOff), PtrAt(lmBase, lm.mhcUpOff), hNxt, xNorm,
                                           gates1, xA8, xScale, lmMhc);
                }
                hWidePing ^= 1U;
                lmA8Ready = true;
                PipeBarrier<PIPE_ALL>();
            }
            if (!lmA8Ready && lm.finalNormOff != 0xFFFFFFFFU) {
                qwen4_mega_tail::RunFinalRmsNormQuantMega(xNorm, PtrAt(lmBase, lm.finalNormOff), xA8, xScale,
                                                          hdr.liveTokens, eps);
                PipeBarrier<PIPE_ALL>();
            }
            const uint32_t vocab = (hdr.vocabSize > 0U) ? hdr.vocabSize : 248320U;
            if (hdr.lmWeightFmt == 1U && lm.reserved[0] != 0xFFFFFFFFU) {
                GM_ADDR lmWBase = PickTierASegBase(wSegs, lmBase, lm.reserved[1], 0U);
                GM_ADDR lmScBase = PickTierASegBase(wSegs, lmWBase, lm.reserved[1], 8U);
                qwen4_mega_tail::RunLmHeadTk0ArgmaxMega(xA8, PtrAt(lmWBase, lm.lmWeightOff),
                                                        PtrAt(lmScBase, lm.reserved[0]), xScale, yOut, hdr.liveTokens,
                                                        kHiddenSize, vocab);
            } else {
                GM_ADDR lmWBase = PickTierASegBase(wSegs, lmBase, lm.reserved[1], 0U);
                qwen4_mega_tail::RunLmHeadTk1ArgmaxMega(xA8, PtrAt(lmWBase, lm.lmWeightOff), xScale, yOut,
                                                        hdr.liveTokens, kHiddenSize, vocab);
            }
            PipeBarrier<PIPE_ALL>();
            if ((hdr.flags & kFlagEnablePmu) != 0U) {
                pmu[10] += (GetSystemCycle() - tl0);
            }
        }
    }

    // Persist defer replay meta for next step (only on full 40L decode)
    // CRITICAL (dav-l300): Wait MTE3->S before reusing UB[0] for PMU, otherwise PIPE_S clobbers UB[0..31]
    // before MTE3 finishes DMAing metaUb to GM!
    if (hdr.startLayer == 0U && hdr.endLayer == kNumLayers) {
        LocalTensor<uint32_t> metaUb(TPosition::VECCALC, 0U, 8U);
        metaUb.SetValue(0, kDeferMetaMagic);
        metaUb.SetValue(1, hdr.pos);
        metaUb.SetValue(2, hdr.gdnBank);
        metaUb.SetValue(3, gdnWrBank);
        metaUb.SetValue(4, 0U);
        metaUb.SetValue(5, 0U);
        metaUb.SetValue(6, 0U);
        metaUb.SetValue(7, 0U);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        GlobalTensor<uint32_t> metaGm;
        metaGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(PtrAt(state, kStDeferMetaOff)), 8U);
        DataCopy(metaGm, metaUb, 8U);
        PipeBarrier<PIPE_MTE3>();
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
    }

    pmu[0] = GetSystemCycle() - cycStart;

    // Write PMU counters -> y_out[kYOutPmuOff] (non-overlapping UB offset 256 B)
    {
        LocalTensor<int64_t> pmuUb(TPosition::VECCALC, 256U, 16U);
        for (uint32_t i = 0U; i < 16U; ++i) {
            pmuUb.SetValue(i, pmu[i]);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        GlobalTensor<int64_t> yPmuGm;
        yPmuGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(PtrAt(yOut, kYOutPmuOff)), 16U);
        DataCopy(yPmuGm, pmuUb, 16U);
        PipeBarrier<PIPE_MTE3>();
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }

    // Emit final post-L39 h_wide [live, 8192] FP16 (<= 64 KiB):
    // - LM-Head disabled: dump to yOut[0] for layer-by-layer bisection.
    // - LM-Head enabled: ALWAYS dump target_hidden to yOut[kYOutHiddenDumpOff=4096] for draft_s3 refresh!
    if ((hdr.flags & kFlagRunLmHead) == 0U) {
        if (pendingMoeResidual) {
            GM_ADDR hNow = PtrAt(state, (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff);
            GM_ADDR hDst = PtrAt(state, (hWidePing == 0U) ? kStActHWideAltOff : kStActHWideOff);
            mega_ab::RunFinalResidualAdd(hNow, PtrAt(state, kStActMoeOutOff), PtrAt(state, kStActGates2Off), hDst,
                                         hdr.liveTokens);
            hWidePing ^= 1U;
            pendingMoeResidual = false;
            PipeBarrier<PIPE_ALL>();
        }
        GM_ADDR hFinal = PtrAt(state, (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff);
        CopyBytesGmToGm(yOut, hFinal, hdr.liveTokens * kWideHiddenSize * 2U);
    } else {
        GM_ADDR hFinal = PtrAt(state, (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff);
        CopyBytesGmToGm(PtrAt(yOut, kYOutHiddenDumpOff), hFinal, hdr.liveTokens * kWideHiddenSize * 2U);
    }
}
