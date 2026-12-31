// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
#include "mhc_block_quant_decode_helpers.h"

namespace mega_mhc {

namespace detail {
using namespace AscendC;
using namespace qwen4_hc;
using namespace mhc_decode_nz;

__aicore__ inline void SigmoidFp32Dyn(LocalTensor<float> value, LocalTensor<half> logits, float scale, uint32_t width)
{
    Cast(value, logits, RoundMode::CAST_NONE, width);
    PipeBarrier<PIPE_V>();
    Muls(value, value, -scale, width);
    PipeBarrier<PIPE_V>();
    Exp(value, value, width);
    PipeBarrier<PIPE_V>();
    Adds(value, value, 1.0f, width);
    PipeBarrier<PIPE_V>();
    Reciprocal(value, value, width);
    PipeBarrier<PIPE_V>();
}
} // namespace detail

__aicore__ __attribute__((noinline)) static void RunMhcDecode(GM_ADDR residualAddr, GM_ADDR layerAddr,
                                                              GM_ADDR gatesInAddr, GM_ADDR gainAddr,
                                                              GM_ADDR downInjectAddr, GM_ADDR upAddr,
                                                              GM_ADDR updatedAddr, GM_ADDR mixedAddr,
                                                              GM_ADDR gatesOutAddr, GM_ADDR codesAddr,
                                                              GM_ADDR scaleAddr, const Qwen4HcTiling& data)
{
    using namespace AscendC;
    using namespace qwen4_hc;
    using namespace mhc_decode_nz;
    using namespace detail;
    set_nd_para(1ULL);

    const uint32_t rows = data.rows;
    if (rows < 1U || rows > MAX_NARROW_ROWS || (residualAddr == nullptr) || (gainAddr == nullptr) ||
        (downInjectAddr == nullptr) || (upAddr == nullptr) || (mixedAddr == nullptr) || (gatesOutAddr == nullptr)) {
        return;
    }
    const bool hasResidual = (data.reserved & 1U) == 0U;
    const bool emitA8 = (data.reserved & 2U) == 0U;
    if (hasResidual && ((layerAddr == nullptr) || (gatesInAddr == nullptr) || (updatedAddr == nullptr))) {
        return;
    }
    if (emitA8 && ((codesAddr == nullptr) || (scaleAddr == nullptr))) {
        return;
    }

    auto residualGm = HalfTensor(residualAddr, static_cast<uint64_t>(rows) * kResidual);
    auto layerGm = HalfTensor(layerAddr, static_cast<uint64_t>(rows) * kHidden);
    auto gatesInGm = HalfTensor(gatesInAddr, static_cast<uint64_t>(rows) * kGateStride);
    auto gainGm = HalfTensor(gainAddr, kResidual);
    auto downInjectGm = HalfTensor(downInjectAddr, static_cast<uint64_t>(DOWN_KTILES) * DOWN_KTILE_ELEMS);
    auto upGm = HalfTensor(upAddr, static_cast<uint64_t>(kRank) * kResidual);
    auto updatedGm = HalfTensor(updatedAddr, static_cast<uint64_t>(rows) * kResidual);
    auto mixedGm = HalfTensor(mixedAddr, static_cast<uint64_t>(rows) * kHidden);
    auto gatesOutGm = HalfTensor(gatesOutAddr, static_cast<uint64_t>(rows) * kGateStride);
    GlobalTensor<int8_t> codesGm;
    GlobalTensor<float> scaleGm;
    codesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codesAddr), static_cast<uint64_t>(rows) * kHidden);
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scaleAddr), rows);

    // Static local views (0 TPipe -> 0 reg-WAIT / 0 reg-SET).
    LocalTensor<half> a1Act(TPosition::A1, kOffA1Act, kFractal * kRank);
    LocalTensor<half> a1Norm(TPosition::A1, kOffA1Norm, kFractal * kResidual);
    LocalTensor<half> b1Down(TPosition::B1, kOffB1Down, DOWN_B1_SLOTS * DOWN_KTILE_ELEMS);
    LocalTensor<half> b1Up(TPosition::B1, kOffB1Up, UP_B1_SLOTS * UP_WIDE_BLK_ELEMS);
    LocalTensor<half> a2(TPosition::A2, 0U, 2U * kDownL0AChunkElems);
    LocalTensor<half> b2(TPosition::B2, 0U, 2U * kL0BSlotElems);
    LocalTensor<half> accL0(TPosition::CO1, 0U, 2U * kL0CSlotElems);

    LocalTensor<half> ubNorm(TPosition::VECCALC, kOffUbNorm, MAX_NARROW_ROWS * kResidual);
    LocalTensor<half> ubLayer(TPosition::VECCALC, kOffUbLayer, MAX_NARROW_ROWS * kHidden);
    LocalTensor<half> ubGain(TPosition::VECCALC, kOffUbGain, kResidual);
    LocalTensor<half> ubGateIn(TPosition::VECCALC, kOffUbGateIn, MAX_NARROW_ROWS * kGateStride);
    LocalTensor<float> ubFloatGate(TPosition::VECCALC, kOffUbFloatGate, MAX_NARROW_ROWS * kGateStride);

    LocalTensor<half> ubDown0(TPosition::VECCALC, kOffUbDown0, MAX_NARROW_ROWS * DOWN_N0);
    LocalTensor<half> ubDown1(TPosition::VECCALC, kOffUbDown1, MAX_NARROW_ROWS * DOWN_N1);
    LocalTensor<half> ubUp(TPosition::VECCALC, kOffUbUp, 2U * kUbUpSlotElems);
    LocalTensor<float> ubAcc(TPosition::VECCALC, kOffUbAcc, MAX_NARROW_ROWS * UP_NWIDE);
    LocalTensor<float> ubProb(TPosition::VECCALC, kOffUbProb, UP_NWIDE);
    LocalTensor<float> ubProduct(TPosition::VECCALC, kOffUbProd, UP_NWIDE);

    LocalTensor<half> ubQHalf(TPosition::VECCALC, kOffUbQHalf, kHidden);
    LocalTensor<int8_t> ubQCode(TPosition::VECCALC, kOffUbQCode, 2U * kHidden);
    LocalTensor<float> ubQScale(TPosition::VECCALC, kOffUbQScale, 8U);
    LocalTensor<float> ubPartialMax(TPosition::VECCALC, kOffUbPartialMax, MAX_NARROW_ROWS * kLanes);

    // Stage 1: Row-pipelined AddResidual + updatedGm store + RMSNorm + ubToA1Norm behind 5x b1Down prime (680 KiB)
    DataCopy(ubNorm, residualGm, rows * kResidual);
    if (hasResidual) {
        DataCopy(ubLayer, layerGm, rows * kHidden);
        DataCopy(ubGateIn, gatesInGm, rows * kGateStride);
    }
    DataCopy(ubGain, gainGm, kResidual);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    for (uint32_t kt = 0U; kt < DOWN_B1_SLOTS; ++kt) {
        CopyWDownKTile(b1Down, downInjectGm, kt);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    if (hasResidual) {
        Cast(ubFloatGate, ubGateIn, RoundMode::CAST_NONE, rows * kGateStride);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0U; r < rows; ++r) {
            AddResidual<kStreams>(ubNorm[r * kResidual], ubLayer[r * kHidden], ubFloatGate[r * kGateStride]);
            SetEv03<PIPE_V, PIPE_MTE3>(r);
            WaitEv03<PIPE_V, PIPE_MTE3>(r);
            DataCopy(updatedGm[static_cast<uint64_t>(r) * kResidual], ubNorm[r * kResidual], kResidual);
            SetEv03<PIPE_MTE3, PIPE_V>(r);
        }
    }
    const DataCopyParams ubToA1Norm{static_cast<uint16_t>(kResidual / kFractal), 1U, 0U,
                                    static_cast<uint16_t>(kFractal - 1U)};
    for (uint32_t r = 0U; r < rows; ++r) {
        if (hasResidual) {
            WaitEv03<PIPE_MTE3, PIPE_V>(r);
        }
        GroupedRmsNorm4Row(ubNorm[r * kResidual], ubGain, data.epsilon);
        SetEv03<PIPE_V, PIPE_MTE3>(r);
        WaitEv03<PIPE_V, PIPE_MTE3>(r);
        DataCopy(a1Norm[r * kFractal], ubNorm[r * kResidual], ubToA1Norm);
    }
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);

    // Stage 2: Single-pass Down[0:144] + Down[144:256]+Inject[0:16] directly from Prefill pack_w_down_nz
    // L0A: 2 x 32 KiB chunks (8 loads total vs 256); L0B: 3 x 17 KiB ring with DEFER_B=2 (0 M->MTE1 bubbles).
    LoadData2DParams loadAChunk{};
    loadAChunk.repeatTimes = kDownL0AChunkElems / (kFractal * kFractal); // 64
    loadAChunk.srcStride = 1U;
    LoadData2DParams loadB0{};
    loadB0.repeatTimes = DOWN_BSTEP0 / (kFractal * kFractal); // 18
    loadB0.srcStride = 1U;
    LoadData2DParams loadB1{};
    loadB1.repeatTimes = DOWN_BSTEP1 / (kFractal * kFractal); // 16
    loadB1.srcStride = 1U;
    MmadParams mul0{};
    mul0.m = kFractal;
    mul0.n = DOWN_N0;
    mul0.k = DOWN_KSUB;
    MmadParams mul1{};
    mul1.m = kFractal;
    mul1.n = DOWN_N1;
    mul1.k = DOWN_KSUB;

    LoadData(a2[0U], a1Norm[0U], loadAChunk);
    SetEv34<PIPE_MTE1, PIPE_M>(0U);
    LoadData(a2[kDownL0AChunkElems], a1Norm[kDownL0AChunkElems], loadAChunk);
    SetEv34<PIPE_MTE1, PIPE_M>(1U);

    WaitEv04<PIPE_MTE2, PIPE_MTE1>(0U);
    LoadData(b2[0U], b1Down[0U], loadB0);
    LoadData(b2[DOWN_BSTEP0], b1Down[DOWN_W0_TILE], loadB1);
    SetEv02<PIPE_MTE1, PIPE_M>(0U);
    LoadData(b2[kDownL0BSlotElems], b1Down[DOWN_BSTEP0], loadB0);
    LoadData(b2[kDownL0BSlotElems + DOWN_BSTEP0], b1Down[DOWN_W0_TILE + DOWN_BSTEP1], loadB1);
    SetEv02<PIPE_MTE1, PIPE_M>(1U);

    uint32_t curB = 0U;
    uint32_t nxtB2 = 2U;
    for (uint32_t gStep = 0U; gStep < DOWN_TOTAL_STEPS; ++gStep) {
        if (gStep + 2U < DOWN_TOTAL_STEPS) {
            const uint32_t nextStep = gStep + 2U;
            const uint32_t nKt = nextStep >> 3U;
            const uint32_t nSub = nextStep & 7U;
            const uint32_t nRing = nKt % DOWN_B1_SLOTS;
            if ((nextStep & 31U) == 0U && nextStep >= 64U) {
                const uint32_t nAChunk = nextStep >> 5U;
                const uint32_t nASlot = nAChunk & 1U;
                WaitEv34<PIPE_M, PIPE_MTE1>(nASlot);
                LoadData(a2[nASlot * kDownL0AChunkElems], a1Norm[nAChunk * kDownL0AChunkElems], loadAChunk);
                SetEv34<PIPE_MTE1, PIPE_M>(nASlot);
            }
            if (nSub == 0U) {
                WaitEv04<PIPE_MTE2, PIPE_MTE1>(nRing);
            }
            if (gStep >= 1U) {
                WaitEv02<PIPE_M, PIPE_MTE1>(nxtB2);
            }
            LoadData(b2[nxtB2 * kDownL0BSlotElems], b1Down[nRing * DOWN_KTILE_ELEMS + nSub * DOWN_BSTEP0], loadB0);
            LoadData(b2[nxtB2 * kDownL0BSlotElems + DOWN_BSTEP0],
                     b1Down[nRing * DOWN_KTILE_ELEMS + DOWN_W0_TILE + nSub * DOWN_BSTEP1], loadB1);
            SetEv02<PIPE_MTE1, PIPE_M>(nxtB2);
            if (nSub == (DOWN_SUBS - 1U)) {
                if (nKt + DOWN_B1_SLOTS < DOWN_KTILES) {
                    SetEv04<PIPE_MTE1, PIPE_MTE2>(nRing);
                    WaitEv04<PIPE_MTE1, PIPE_MTE2>(nRing);
                    CopyWDownKTile(b1Down, downInjectGm, nKt + DOWN_B1_SLOTS);
                } else if (nKt == 27U) {
                    // a1Norm[0..224 KiB) (bytes [8..232 KiB)) is dead after aChunk=6 -> prefetch b1Up[0] NOW!
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    CopyWUpBlock0Early(b1Up, upGm);
                } else if (nKt == (DOWN_KTILES - 1U)) {
                    // All b1Down & a1Norm L1->L0 loads issued -> prefetch b1Up[1..3] behind final 2 Mmad steps!
                    SyncEv6<PIPE_MTE1, PIPE_MTE2>();
                    for (uint32_t blk = 1U; blk < UP_B1_SLOTS; ++blk) {
                        CopyWUpBlock(b1Up, upGm, blk);
                    }
                }
            }
        }
        const uint32_t aSlot = (gStep >> 5U) & 1U;
        const uint32_t aOff = aSlot * kDownL0AChunkElems + (gStep & 31U) * DOWN_ASTEP;
        if ((gStep & 31U) == 0U) {
            WaitEv34<PIPE_MTE1, PIPE_M>(aSlot);
        }
        WaitEv02<PIPE_MTE1, PIPE_M>(curB);
        const bool isFirst = (gStep == 0U);
        mul0.cmatrixInitVal = isFirst;
        mul1.cmatrixInitVal = isFirst;
        Mmad(accL0[0U], a2[aOff], b2[curB * kDownL0BSlotElems], mul0);
        Mmad(accL0[kL0CSlotElems], a2[aOff], b2[curB * kDownL0BSlotElems + DOWN_BSTEP0], mul1);
        if (gStep + 3U < DOWN_TOTAL_STEPS) {
            SetEv02<PIPE_M, PIPE_MTE1>(curB);
        }
        if ((gStep & 31U) == 31U && gStep + 33U < DOWN_TOTAL_STEPS) {
            SetEv34<PIPE_M, PIPE_MTE1>(aSlot);
        }
        curB = (curB == 2U) ? 0U : (curB + 1U);
        nxtB2 = (nxtB2 == 2U) ? 0U : (nxtB2 + 1U);
    }

    // Direct L0C -> UB writeback (0 C1 buffer, 0 MTE1 hop)
    SyncEv6<PIPE_M, PIPE_FIX>();
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ubDown0.GetPhyAddr()),
                         reinterpret_cast<__cc__ half*>(accL0[0U].GetPhyAddr()), MakeCcToUbGeom(rows, DOWN_N0),
                         kConv16);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ubDown1.GetPhyAddr()),
                         reinterpret_cast<__cc__ half*>(accL0[kL0CSlotElems].GetPhyAddr()),
                         MakeCcToUbGeom(rows, DOWN_N1), kConv16);
    SyncEv6<PIPE_FIX, PIPE_V>();
    SyncEv6<PIPE_FIX, PIPE_M>();
    SyncEv6<PIPE_M, PIPE_MTE1>();

    // Stage 3: In-place SiLU + GateSigmoid, copy activation -> a1Act -> a2, store gatesOutGm
    for (uint32_t r = 0U; r < rows; ++r) {
        ApplySiluDownRow(ubDown0[r * DOWN_N0], ubDown1[r * DOWN_N1]);
        auto gates = ubDown1[r * DOWN_N1 + 112U];
        if (data.fp32Mix) {
            SigmoidFp32<kGateStride>(ubProb, gates, 1.0f / kStreams);
            Muls(ubProb, ubProb, 2.0f, kGateStride);
            PipeBarrier<PIPE_V>();
            Cast(gates, ubProb, RoundMode::CAST_RINT, kGateStride);
            PipeBarrier<PIPE_V>();
        } else {
            ApplyGatesRow(gates);
        }
    }
    SyncEv6<PIPE_V, PIPE_MTE3>();
    const DataCopyParams part0ToA1{static_cast<uint16_t>(DOWN_N0 / kFractal), 1U, 0U,
                                   static_cast<uint16_t>(kFractal - 1U)};
    const DataCopyParams part1ToA1{static_cast<uint16_t>(112U / kFractal), 1U, 0U,
                                   static_cast<uint16_t>(kFractal - 1U)};
    for (uint32_t r = 0U; r < rows; ++r) {
        DataCopy(gatesOutGm[static_cast<uint64_t>(r) * kGateStride], ubDown1[r * DOWN_N1 + 112U], kGateStride);
        DataCopy(a1Act[r * kFractal], ubDown0[r * DOWN_N0], part0ToA1);
        DataCopy(a1Act[DOWN_N0 * kFractal + r * kFractal], ubDown1[r * DOWN_N1], part1ToA1);
    }
    SyncEv6<PIPE_MTE3, PIPE_MTE1>();
    SyncEv6<PIPE_MTE3, PIPE_FIX>();

    LoadData2DParams loadAAct{};
    loadAAct.repeatTimes = kRank / kFractal; // 16
    loadAAct.srcStride = 1U;
    LoadData(a2[0U], a1Act[0U], loadAAct);
    SyncEv6<PIPE_MTE1, PIPE_M>();

    // Stage 4: Up + Mix directly from Prefill pack_w_up_ninner_fp16 (5 strips x 4 streams)
    // True 1-step lookahead bL0[0/1] ping-pong across all 160 steps (eliminates all 20 cross-block cold stalls)
    // + fused AccumStreamSliceRows + final-stream StoreMixed!
    LoadData2DParams loadBUpWide{};
    loadBUpWide.repeatTimes = static_cast<uint8_t>(UP_WIDE_STEP_ELEMS / (kFractal * kFractal));
    loadBUpWide.srcStride = 1U;
    LoadData2DParams loadBUpTail{};
    loadBUpTail.repeatTimes = static_cast<uint8_t>(UP_TAIL_STEP_ELEMS / (kFractal * kFractal));
    loadBUpTail.srcStride = 1U;

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    LoadData(b2[0U], b1Up[0U], loadBUpWide);
    SetEv45<PIPE_MTE1, PIPE_M>(0U);

    constexpr uint32_t kUpTotalSteps = UP_BLOCKS * UP_KSTEPS; // 160
    uint32_t bStep = 0U;
    for (uint32_t blk = 0U; blk <= UP_BLOCKS; ++blk) {
        if (blk < UP_BLOCKS) {
            const uint32_t strip = blk >> 2U;
            const bool isWide = (strip < 4U);
            const uint32_t curN = isWide ? UP_NWIDE : UP_NTAIL;
            const uint32_t stepElems = isWide ? UP_WIDE_STEP_ELEMS : UP_TAIL_STEP_ELEMS;
            const uint32_t ring = blk & 3U;
            const uint32_t cSlot = blk & 1U;

            MmadParams mulUp{};
            mulUp.m = kFractal;
            mulUp.n = static_cast<uint16_t>(curN);
            mulUp.k = UP_KSUB;

            for (uint32_t ks = 0U; ks < UP_KSTEPS; ++ks, ++bStep) {
                const uint32_t curB = bStep & 1U;
                const uint32_t nxtB = curB ^ 1U;
                if (bStep + 1U < kUpTotalSteps) {
                    if (bStep >= 1U) {
                        WaitEv45<PIPE_M, PIPE_MTE1>(nxtB);
                    }
                    if (ks + 1U < UP_KSTEPS) {
                        LoadData(b2[nxtB * kL0BSlotElems], b1Up[ring * UP_WIDE_BLK_ELEMS + (ks + 1U) * stepElems],
                                 isWide ? loadBUpWide : loadBUpTail);
                    } else {
                        if (blk + UP_B1_SLOTS < UP_BLOCKS) {
                            SetEv03<PIPE_MTE1, PIPE_MTE2>(ring);
                            WaitEv03<PIPE_MTE1, PIPE_MTE2>(ring);
                            CopyWUpBlock(b1Up, upGm, blk + UP_B1_SLOTS);
                        }
                        const uint32_t nextBlk = blk + 1U;
                        const uint32_t nextRing = nextBlk & 3U;
                        const bool nextWide = ((nextBlk >> 2U) < 4U);
                        WaitEv03<PIPE_MTE2, PIPE_MTE1>(nextRing);
                        LoadData(b2[nxtB * kL0BSlotElems], b1Up[nextRing * UP_WIDE_BLK_ELEMS],
                                 nextWide ? loadBUpWide : loadBUpTail);
                    }
                    SetEv45<PIPE_MTE1, PIPE_M>(nxtB);
                }
                WaitEv45<PIPE_MTE1, PIPE_M>(curB);
                mulUp.cmatrixInitVal = (ks == 0U);
                Mmad(accL0[cSlot * kL0CSlotElems], a2[ks * DOWN_ASTEP], b2[curB * kL0BSlotElems], mulUp);
                if (bStep + 2U < kUpTotalSteps) {
                    SetEv45<PIPE_M, PIPE_MTE1>(curB);
                }
            }
            SetEv67<PIPE_M, PIPE_FIX>(cSlot);
            if (blk >= 2U) {
                WaitEv67<PIPE_V, PIPE_FIX>(cSlot);
            }
            WaitEv67<PIPE_M, PIPE_FIX>(cSlot);
            copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ubUp[cSlot * kUbUpSlotElems].GetPhyAddr()),
                                 reinterpret_cast<__cc__ half*>(accL0[cSlot * kL0CSlotElems].GetPhyAddr()),
                                 MakeCcToUbGeom(rows, curN), kConv16);
            // Prevent Kirin X90 AIC_ERROR 0x40000 L0C bank conflict on small mFrac (mFrac == 16 <= 32).
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            SetEv67<PIPE_FIX, PIPE_V>(cSlot);
        }
        if (blk == 0U) {
            continue;
        }
        const uint32_t prev = blk - 1U;
        const uint32_t pStrip = prev >> 2U;
        const uint32_t pStream = prev & 3U;
        const uint32_t pSlot = prev & 1U;
        const uint32_t pN = (pStrip < 4U) ? UP_NWIDE : UP_NTAIL;
        const uint32_t pCol = pStrip * UP_NWIDE;
        WaitEv67<PIPE_FIX, PIPE_V>(pSlot);
        if (data.fp32Mix) {
            for (uint32_t r = 0U; r < rows; ++r) {
                auto norm = ubNorm[r * kResidual + pStream * kHidden + pCol];
                auto up = ubUp[pSlot * kUbUpSlotElems + r * pN];
                auto acc = ubAcc[r * UP_NWIDE];
                if (pStream == 0U) {
                    Duplicate(acc, 0.0f, pN);
                }
                Cast(ubProduct, norm, RoundMode::CAST_NONE, pN);
                SigmoidFp32Dyn(ubProb, up, 1.0f, pN);
                Mul(ubProduct, ubProduct, ubProb, pN);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, ubProduct, pN);
                PipeBarrier<PIPE_V>();
            }
            if (pStream == kStreams - 1U) {
                PipeBarrier<PIPE_V>();
                for (uint32_t r = 0U; r < rows; ++r) {
                    StoreMixedSlice(ubLayer[r * kHidden + pCol], ubAcc[r * UP_NWIDE], pN);
                }
            }
        } else {
            AccumStreamSliceRows(ubNorm, ubUp[pSlot * kUbUpSlotElems], ubAcc, ubLayer, pStream, pCol, pN, rows);
        }
        if (prev + 2U < UP_BLOCKS) {
            SetEv67<PIPE_V, PIPE_FIX>(pSlot);
        }
        // Precompute exact AbsMax[0..1791] behind blk=17/18 MTE2 tail so Stage 5 only scans [1792..2047]!
        if (emitA8 && blk == 17U) {
            PipeBarrier<PIPE_V>();
            const uint32_t rEnd = (rows < 2U) ? rows : 2U;
            for (uint32_t r = 0U; r < rEnd; ++r) {
                auto* rowPtr = reinterpret_cast<__ubuf__ half*>(ubLayer[r * kHidden].GetPhyAddr());
                auto* maxPtr = reinterpret_cast<__ubuf__ float*>(ubPartialMax[r * kLanes].GetPhyAddr());
                VF_CALL<AbsMaxPrefix1792VF>(rowPtr, maxPtr);
            }
        } else if (emitA8 && blk == 18U && rows > 2U) {
            for (uint32_t r = 2U; r < rows; ++r) {
                auto* rowPtr = reinterpret_cast<__ubuf__ half*>(ubLayer[r * kHidden].GetPhyAddr());
                auto* maxPtr = reinterpret_cast<__ubuf__ float*>(ubPartialMax[r * kLanes].GetPhyAddr());
                VF_CALL<AbsMaxPrefix1792VF>(rowPtr, maxPtr);
            }
        }
    }

    // Stage 5: Store mixed + optional A8 quantize all rows (using precomputed exact AbsMax[0..1791])
    PipeBarrier<PIPE_V>();
    SyncEv6<PIPE_V, PIPE_MTE3>();
    DataCopy(mixedGm, ubLayer, rows * kHidden);
    if (emitA8) {
        for (uint32_t r = 0U; r < rows; ++r) {
            const uint32_t slot = r & 1U;
            auto codes = ubQCode[slot * kHidden];
            if (r >= 2U) {
                WaitEv01<PIPE_MTE3, PIPE_V>(slot);
            }
            auto* rowPtr = reinterpret_cast<__ubuf__ half*>(ubLayer[r * kHidden].GetPhyAddr());
            auto* maxPtr = reinterpret_cast<__ubuf__ float*>(ubPartialMax[r * kLanes].GetPhyAddr());
            auto* outPtr = reinterpret_cast<__ubuf__ half*>(ubQHalf.GetPhyAddr());
            auto* stepPtr = reinterpret_cast<__ubuf__ float*>(ubQScale[r].GetPhyAddr());
            VF_CALL<QuantizeRowFromPrefix1792VF>(rowPtr, maxPtr, outPtr, stepPtr);
            PipeBarrier<PIPE_V>();
            Cast(codes, ubQHalf, RoundMode::CAST_TRUNC, kHidden);
            SetEv01<PIPE_V, PIPE_MTE3>(slot);
            WaitEv01<PIPE_V, PIPE_MTE3>(slot);
            DataCopy(codesGm[static_cast<uint64_t>(r) * kHidden], codes, kHidden);
            if (r + 2U < rows) {
                SetEv01<PIPE_MTE3, PIPE_V>(slot);
            }
        }
        DataCopyPad(scaleGm, ubQScale, {1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U});
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}

__aicore__ __attribute__((noinline)) static void RunMhcDecodeW8a8(
    GM_ADDR residualAddr, GM_ADDR layerAddr, GM_ADDR gatesInAddr, GM_ADDR gainAddr, GM_ADDR downAddr, GM_ADDR upAddr,
    GM_ADDR injectAddr, GM_ADDR downScaleAddr, GM_ADDR upScaleAddr, GM_ADDR updatedAddr, GM_ADDR mixedAddr,
    GM_ADDR gatesOutAddr, GM_ADDR codesAddr, GM_ADDR scaleAddr, const Qwen4HcTiling& data)
{
    using namespace AscendC;
    using namespace qwen4_hc;
    using namespace mhc_decode_nz;
    using namespace mhc_decode_w8;
    using namespace detail;
    set_nd_para(1ULL);
    const uint32_t rows = data.rows;
    if (rows < 1U || rows > MAX_NARROW_ROWS || (residualAddr == nullptr) || (gainAddr == nullptr) ||
        (downAddr == nullptr) || (upAddr == nullptr) || (injectAddr == nullptr) || (downScaleAddr == nullptr) ||
        (upScaleAddr == nullptr) || (mixedAddr == nullptr) || (gatesOutAddr == nullptr)) {
        return;
    }
    const bool hasResidual = (data.reserved & 1U) == 0U;
    const bool emitA8 = (data.reserved & 2U) == 0U;
    if (hasResidual && ((layerAddr == nullptr) || (gatesInAddr == nullptr) || (updatedAddr == nullptr))) {
        return;
    }
    if (emitA8 && ((codesAddr == nullptr) || (scaleAddr == nullptr))) {
        return;
    }

    auto residualGm = HalfTensor(residualAddr, static_cast<uint64_t>(rows) * kResidual);
    auto layerGm = HalfTensor(layerAddr, static_cast<uint64_t>(rows) * kHidden);
    auto gatesInGm = HalfTensor(gatesInAddr, static_cast<uint64_t>(rows) * kGateStride);
    auto gainGm = HalfTensor(gainAddr, kResidual);
    auto injectGm = HalfTensor(injectAddr, 4ULL * kResidual);
    GlobalTensor<int8_t> downGm;
    GlobalTensor<int8_t> upGm;
    GlobalTensor<uint64_t> downScaleGm;
    GlobalTensor<uint64_t> upScaleGm;
    downGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(downAddr),
                           static_cast<uint64_t>(W8_DOWN_KTILES) * W8_DOWN_KTILE_BYTES);
    upGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(upAddr),
                         static_cast<uint64_t>(W8_UP_BLOCKS) * W8_UP_BLK_BYTES);
    downScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(downScaleAddr), W8_DOWN_N);
    upScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(upScaleAddr), kResidual);

    auto updatedGm = HalfTensor(updatedAddr, static_cast<uint64_t>(rows) * kResidual);
    auto mixedGm = HalfTensor(mixedAddr, static_cast<uint64_t>(rows) * kHidden);
    auto gatesOutGm = HalfTensor(gatesOutAddr, static_cast<uint64_t>(rows) * kGateStride);
    GlobalTensor<int8_t> codesGm;
    GlobalTensor<float> scaleGm;
    codesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codesAddr), static_cast<uint64_t>(rows) * kHidden);
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scaleAddr), rows);

    // Static L1/L0/UB views (0 TPipe -> 0 reg-WAIT / 0 reg-SET).
    LocalTensor<uint64_t> downScaleL1(TPosition::A1, kW8OffDownScaleL1, W8_DOWN_N);
    LocalTensor<uint64_t> upScaleL1(TPosition::A1, kW8OffUpScaleL1, kResidual);
    LocalTensor<int8_t> a1Act(TPosition::A1, kW8OffA1Act, W8_FRAC_M * kRank);
    LocalTensor<int8_t> a1Norm(TPosition::A1, kW8OffA1Norm, W8_FRAC_M * kResidual);
    LocalTensor<int8_t> b1Down(TPosition::B1, kW8OffB1Down, W8_DOWN_B1_SLOTS * W8_DOWN_KTILE_BYTES);
    LocalTensor<int8_t> b1Up(TPosition::B1, kW8OffB1Up, W8_UP_B1_SLOTS * W8_UP_BLK_BYTES);

    LocalTensor<int8_t> a2(TPosition::A2, 0U, W8_FRAC_M * kRank);
    LocalTensor<int8_t> b2(TPosition::B2, 0U, 2U * kW8L0BSlotBytes);
    LocalTensor<int32_t> accL0(TPosition::CO1, 0U, 2U * kW8L0CSlotElems);

    LocalTensor<half> ubNorm(TPosition::VECCALC, kOffUbNorm, MAX_NARROW_ROWS * kResidual);
    LocalTensor<half> ubLayer(TPosition::VECCALC, kOffUbLayer, MAX_NARROW_ROWS * kHidden);
    LocalTensor<half> ubGain(TPosition::VECCALC, kOffUbGain, kResidual);
    LocalTensor<int8_t> ubNormI8(TPosition::VECCALC, kW8OffUbNormI8, 2U * kResidual);
    LocalTensor<half> ubGateIn(TPosition::VECCALC, kW8OffUbGateIn, MAX_NARROW_ROWS * kGateStride);
    LocalTensor<float> ubFloatGate(TPosition::VECCALC, kW8OffUbFloatGate, MAX_NARROW_ROWS * kGateStride);
    LocalTensor<half> ubInjectOut(TPosition::VECCALC, kW8OffUbInjectOut, MAX_NARROW_ROWS * kGateStride);
    LocalTensor<float> ubNormScale(TPosition::VECCALC, kW8OffUbNormScale, MAX_NARROW_ROWS * 8U);
    LocalTensor<float> ubActScale(TPosition::VECCALC, kW8OffUbActScale, MAX_NARROW_ROWS * 8U);
    LocalTensor<float> ubDotTmp(TPosition::VECCALC, kW8OffUbDotTmp, MAX_NARROW_ROWS * 8U);

    LocalTensor<half> ubDown(TPosition::VECCALC, kW8OffUbDown, MAX_NARROW_ROWS * W8_DOWN_N);
    LocalTensor<int8_t> ubActI8(TPosition::VECCALC, kW8OffUbActI8, MAX_NARROW_ROWS * kRank);
    LocalTensor<half> ubUp(TPosition::VECCALC, kW8OffUbUp, 2U * kW8UbUpSlotElems);
    LocalTensor<float> ubAcc(TPosition::VECCALC, kW8OffUbAcc, MAX_NARROW_ROWS * W8_UP_N);
    LocalTensor<half> ubQHalf(TPosition::VECCALC, kW8OffUbQHalf, kHidden);
    LocalTensor<int8_t> ubQCode(TPosition::VECCALC, kW8OffUbQCode, 2U * kHidden);
    LocalTensor<float> ubQScale(TPosition::VECCALC, kW8OffUbQScale, 8U);
    LocalTensor<float> ubPartialMax(TPosition::VECCALC, kW8OffUbPartialMax, MAX_NARROW_ROWS * kLanes);

    __fbuf__ uint64_t* fbuf = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, W8_DOWN_N);
    const uint64_t fpcSlot0 = (reinterpret_cast<uint64_t>(fbuf) >> 7U) << 8U;
    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    set_fpc(fpcSlot0);
    PipeBarrier<PIPE_FIX>();

    // Stage 1: Load residual/layer/gates/gain/scales + prime 6x 64 KiB b1Down (384 KiB)
    DataCopy(ubNorm, residualGm, rows * kResidual);
    if (hasResidual) {
        DataCopy(ubLayer, layerGm, rows * kHidden);
        DataCopy(ubGateIn, gatesInGm, rows * kGateStride);
    }
    DataCopy(ubGain, gainGm, kResidual);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    // Load FixPipe scales into L1 (66 KiB total) + prime b1Down[0..5]
    DataCopy(downScaleL1, downScaleGm, DataCopyParams{1U, 64U, 0U, 0U});
    DataCopy(upScaleL1, upScaleGm, DataCopyParams{2U, 1024U, 0U, 0U});
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID7);
    for (uint32_t kt = 0U; kt < W8_DOWN_B1_SLOTS; ++kt) {
        CopyW8DownKTile(b1Down, downGm, kt);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    if (hasResidual) {
        Cast(ubFloatGate, ubGateIn, RoundMode::CAST_NONE, rows * kGateStride);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0U; r < rows; ++r) {
            AddResidual<kStreams>(ubNorm[r * kResidual], ubLayer[r * kHidden], ubFloatGate[r * kGateStride]);
            SetEv03<PIPE_V, PIPE_MTE3>(r);
            WaitEv03<PIPE_V, PIPE_MTE3>(r);
            DataCopy(updatedGm[static_cast<uint64_t>(r) * kResidual], ubNorm[r * kResidual], kResidual);
            SetEv03<PIPE_MTE3, PIPE_V>(r);
        }
    }
    // ubLayer (16 KiB) is now free -> compute RMSNorm + quantize ubNorm -> a1Norm (INT8 FRACTAL_NZ)
    const DataCopyParams ubToA1NormI8{static_cast<uint16_t>(kResidual / W8_FRAC_K), 1U, 0U,
                                      static_cast<uint16_t>(W8_FRAC_M - 1U)};
    for (uint32_t r = 0U; r < rows; ++r) {
        if (hasResidual) {
            WaitEv03<PIPE_MTE3, PIPE_V>(r);
        }
        for (uint32_t s = 0U; s < kStreams; ++s) {
            NormalizeRms<kHidden>(ubNorm[r * kResidual + s * kHidden], ubGain[s * kHidden], data.epsilon);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t slot = r & 1U;
        if (r >= 2U) {
            WaitEv67<PIPE_MTE3, PIPE_V>(slot);
        }
        VF_CALL<QuantizeHalf8192ToI8VF>(reinterpret_cast<__ubuf__ half*>(ubNorm[r * kResidual].GetPhyAddr()),
                                        reinterpret_cast<__ubuf__ int8_t*>(ubNormI8[slot * kResidual].GetPhyAddr()),
                                        reinterpret_cast<__ubuf__ float*>(ubNormScale[r * 8U].GetPhyAddr()));
        SetEv67<PIPE_V, PIPE_MTE3>(slot);
        WaitEv67<PIPE_V, PIPE_MTE3>(slot);
        DataCopy(a1Norm[r * W8_FRAC_K], ubNormI8[slot * kResidual], ubToA1NormI8);
        if (r + 2U < rows) {
            SetEv67<PIPE_MTE3, PIPE_V>(slot);
        }
    }
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);

    // Wave 2.7B: Prime Inject (g=0,1 into ubLayer/ubInjAlt) and IMMEDIATELY start Stage 2 Down Cube!
    // All 4x16 KiB DotHalf8192VF + ApplyGatesRow + gatesOutGm overlap 100% inside the 128-step Down Cube loop!
    Duplicate(ubInjectOut, static_cast<half>(0.0f), rows * kGateStride);
    PipeBarrier<PIPE_V>();
    auto ubInjAlt = ubNormI8.ReinterpretCast<half>();
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
    SyncEv6<PIPE_V, PIPE_MTE2>();
    DataCopy(ubLayer, injectGm[0U], kResidual);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DataCopy(ubInjAlt, injectGm[static_cast<uint64_t>(kResidual)], kResidual);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);

    // Stage 2: Down256 W8A8 mad_s8s8 ([16, 8192] x [8192, 256], 32 K-tiles x 4 steps of K=64)
    LoadData2DParams loadADown{};
    loadADown.repeatTimes = W8_DOWN_KSUB / W8_FRAC_K; // 2
    loadADown.srcStride = 1U;
    LoadData2DParams loadBDown{};
    loadBDown.repeatTimes = W8_DOWN_BSTEP / (W8_FRAC_N * W8_FRAC_K); // 32
    loadBDown.srcStride = 1U;
    MmadParams mulDown{};
    mulDown.m = W8_FRAC_M;
    mulDown.n = W8_DOWN_N;
    mulDown.k = W8_DOWN_KSUB;

    WaitEv05<PIPE_MTE2, PIPE_MTE1>(0U);
    LoadData(a2[0U], a1Norm[0U], loadADown);
    LoadData(b2[0U], b1Down[0U], loadBDown);
    SetEv67<PIPE_MTE1, PIPE_M>(0U);

    for (uint32_t gStep = 0U; gStep < W8_DOWN_TOTAL_STEPS; ++gStep) {
        const uint32_t cur = gStep & 1U;
        const uint32_t nxt = cur ^ 1U;
        if (gStep + 1U < W8_DOWN_TOTAL_STEPS) {
            const uint32_t nextStep = gStep + 1U;
            const uint32_t nKt = nextStep >> 2U;
            const uint32_t nSub = nextStep & 3U;
            const uint32_t nRing = nKt % W8_DOWN_B1_SLOTS;
            if (nSub == 0U) {
                WaitEv05<PIPE_MTE2, PIPE_MTE1>(nRing);
            }
            if (gStep >= 1U) {
                WaitEv67<PIPE_M, PIPE_MTE1>(nxt);
            }
            LoadData(a2[nxt * W8_DOWN_ASTEP], a1Norm[nextStep * W8_DOWN_ASTEP], loadADown);
            LoadData(b2[nxt * kW8L0BSlotBytes], b1Down[nRing * W8_DOWN_KTILE_BYTES + nSub * W8_DOWN_BSTEP], loadBDown);
            SetEv67<PIPE_MTE1, PIPE_M>(nxt);
            if ((nSub == (W8_DOWN_SUBS - 1U)) && (nKt + W8_DOWN_B1_SLOTS < W8_DOWN_KTILES)) {
                SetEv05<PIPE_MTE1, PIPE_MTE2>(nRing);
                WaitEv05<PIPE_MTE1, PIPE_MTE2>(nRing);
                CopyW8DownKTile(b1Down, downGm, nKt + W8_DOWN_B1_SLOTS);
            }
        }
        WaitEv67<PIPE_MTE1, PIPE_M>(cur);
        mulDown.cmatrixInitVal = (gStep == 0U);
        Mmad(accL0[0U], a2[cur * W8_DOWN_ASTEP], b2[cur * kW8L0BSlotBytes], mulDown);
        if (gStep + 2U < W8_DOWN_TOTAL_STEPS) {
            SetEv67<PIPE_M, PIPE_MTE1>(cur);
        }

        // Overlapped Inject stages spaced across Down's 128 Cube steps (strictly 32B-aligned ubAcc[(g*4+r)*8U]!)
        if (gStep == 8U || gStep == 32U || gStep == 56U || gStep == 80U) {
            const uint32_t g = (gStep - 8U) / 24U;
            const uint32_t slot = g & 1U;
            WaitEv01<PIPE_MTE2, PIPE_V>(slot);
            auto* injPtr = reinterpret_cast<__ubuf__ half*>((slot == 0U ? ubLayer : ubInjAlt).GetPhyAddr());
            for (uint32_t r = 0U; r < rows; ++r) {
                VF_CALL<DotHalf8192VF>(reinterpret_cast<__ubuf__ half*>(ubNorm[r * kResidual].GetPhyAddr()), injPtr,
                                       reinterpret_cast<__ubuf__ float*>(ubAcc[(g * 4U + r) * 8U].GetPhyAddr()));
            }
            PipeBarrier<PIPE_V>();
            if (g + 2U < 4U) {
                SetEv01<PIPE_V, PIPE_MTE2>(slot);
                WaitEv01<PIPE_V, PIPE_MTE2>(slot);
                DataCopy((slot == 0U ? ubLayer : ubInjAlt), injectGm[static_cast<uint64_t>(g + 2U) * kResidual],
                         kResidual);
                SetEv01<PIPE_MTE2, PIPE_V>(slot);
            } else if (g == 3U) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            }
        } else if (gStep == 104U) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
            for (uint32_t r = 0U; r < rows; ++r) {
                for (uint32_t g = 0U; g < 4U; ++g) {
                    ubInjectOut.SetValue(r * kGateStride + g, static_cast<half>(ubAcc.GetValue((g * 4U + r) * 8U)));
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
            for (uint32_t r = 0U; r < rows; ++r) {
                ApplyGatesRow(ubInjectOut[r * kGateStride]);
            }
            SyncEv6<PIPE_V, PIPE_MTE3>();
            DataCopy(gatesOutGm, ubInjectOut, rows * kGateStride);
        }
    }

    // b1Down is dead -> immediately prefetch b1Up[0..3] (4 x 128 KiB = 512 KiB) overlapped with Stage 3!
    SyncEv6<PIPE_MTE1, PIPE_MTE2>();
    for (uint32_t blk = 0U; blk < W8_UP_B1_SLOTS; ++blk) {
        CopyW8UpBlock(b1Up, upGm, blk);
    }

    // FixPipe VDEQF16 direct L0C -> UB (256 cols = 16 FBUF bursts = 2 KiB)
    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID7);
    SyncEv6<PIPE_M, PIPE_FIX>();
    PipeBarrier<PIPE_FIX>();
    copy_cbuf_to_fbuf(fbuf, reinterpret_cast<__cbuf__ uint64_t*>(downScaleL1.GetPhyAddr()), 1U, 16U, 0U, 0U);
    PipeBarrier<PIPE_FIX>();
    set_fpc(fpcSlot0);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ubDown.GetPhyAddr()),
                         reinterpret_cast<__cc__ int32_t*>(accL0[0U].GetPhyAddr()), 0, W8_DOWN_N, rows, W8_DOWN_N,
                         W8_FRAC_M, 0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false,
                         false, 0, 0, false, false, false);
    SyncEv6<PIPE_FIX, PIPE_V>();
    SyncEv6<PIPE_FIX, PIPE_M>();
    SyncEv6<PIPE_M, PIPE_MTE1>();

    // Stage 3: Scale by normScale + SiLU + A8 quantize act[rows, 256] -> a1Act -> a2 (all K=256 resident!)
    for (uint32_t r = 0U; r < rows; ++r) {
        VF_CALL<ScaleSiluQuant256VF>(reinterpret_cast<__ubuf__ half*>(ubDown[r * W8_DOWN_N].GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(ubNormScale[r * 8U].GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ int8_t*>(ubActI8[r * kRank].GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(ubActScale[r * 8U].GetPhyAddr()));
    }
    SyncEv6<PIPE_V, PIPE_MTE3>();
    const DataCopyParams actToA1I8{static_cast<uint16_t>(kRank / W8_FRAC_K), 1U, 0U,
                                   static_cast<uint16_t>(W8_FRAC_M - 1U)};
    for (uint32_t r = 0U; r < rows; ++r) {
        DataCopy(a1Act[r * W8_FRAC_K], ubActI8[r * kRank], actToA1I8);
    }
    SyncEv6<PIPE_MTE3, PIPE_MTE1>();
    SyncEv6<PIPE_MTE3, PIPE_FIX>();

    LoadData2DParams loadAAct{};
    loadAAct.repeatTimes = kRank / W8_FRAC_K; // 8 (all 256 cols -> 4 KiB in a2!)
    loadAAct.srcStride = 1U;
    LoadData(a2[0U], a1Act[0U], loadAAct);
    SyncEv6<PIPE_MTE1, PIPE_M>();

    // Stage 4: Up8192 W8A8 mad_s8s8 + Mix (16 blocks = 4 strips of 512 cols x 4 streams)
    LoadData2DParams loadBUp{};
    loadBUp.repeatTimes = W8_UP_STEP_BYTES / (W8_FRAC_N * W8_FRAC_K); // 32
    loadBUp.srcStride = 1U;
    MmadParams mulUp{};
    mulUp.m = W8_FRAC_M;
    mulUp.n = W8_UP_N;
    mulUp.k = W8_UP_KSUB;

    bool bL0Busy[2] = {false, false};
    uint32_t bStep = 0U;
    auto* upScaleL1Ptr = reinterpret_cast<__cbuf__ uint64_t*>(upScaleL1.GetPhyAddr());
    for (uint32_t blk = 0U; blk <= W8_UP_BLOCKS; ++blk) {
        if (blk < W8_UP_BLOCKS) {
            const uint32_t ring = blk & 3U;
            const uint32_t cSlot = blk & 1U;
            if (blk >= 2U) {
                WaitEv01<PIPE_FIX, PIPE_M>(cSlot);
            }
            WaitEv03<PIPE_MTE2, PIPE_MTE1>(ring);
            for (uint32_t ks = 0U; ks < W8_UP_KSTEPS; ++ks, ++bStep) {
                const uint32_t bSlot = bStep & 1U;
                if (bL0Busy[bSlot]) {
                    WaitEv45<PIPE_M, PIPE_MTE1>(bSlot);
                    bL0Busy[bSlot] = false;
                }
                LoadData(b2[bSlot * kW8L0BSlotBytes], b1Up[ring * W8_UP_BLK_BYTES + ks * W8_UP_STEP_BYTES], loadBUp);
                SetEv45<PIPE_MTE1, PIPE_M>(bSlot);
                if ((ks == (W8_UP_KSTEPS - 1U)) && (blk + W8_UP_B1_SLOTS < W8_UP_BLOCKS)) {
                    SetEv03<PIPE_MTE1, PIPE_MTE2>(ring);
                    WaitEv03<PIPE_MTE1, PIPE_MTE2>(ring);
                    CopyW8UpBlock(b1Up, upGm, blk + W8_UP_B1_SLOTS);
                }
                WaitEv45<PIPE_MTE1, PIPE_M>(bSlot);
                mulUp.cmatrixInitVal = (ks == 0U);
                Mmad(accL0[cSlot * kW8L0CSlotElems], a2[ks * (W8_FRAC_M * W8_UP_KSUB)], b2[bSlot * kW8L0BSlotBytes],
                     mulUp);
                SetEv45<PIPE_M, PIPE_MTE1>(bSlot);
                bL0Busy[bSlot] = true;
            }
            SetEv67<PIPE_M, PIPE_FIX>(cSlot);
            if (blk >= 2U) {
                WaitEv67<PIPE_V, PIPE_FIX>(cSlot);
            }
            WaitEv67<PIPE_M, PIPE_FIX>(cSlot);
            // FixPipe VDEQF16 in 2 x 256-col halves overlapped with next cSlot Mmad via SetEv01<FIX, M>(cSlot)
            const uint32_t strip = blk >> 2U;
            const uint32_t stream = blk & 3U;
            const uint32_t scaleBase = stream * kHidden + strip * W8_UP_N;
            auto* ubDst = reinterpret_cast<__ubuf__ half*>(ubUp[cSlot * kW8UbUpSlotElems].GetPhyAddr());
            auto* l0cSrc = reinterpret_cast<__cc__ int32_t*>(accL0[cSlot * kW8L0CSlotElems].GetPhyAddr());
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf, upScaleL1Ptr + scaleBase, 1U, 16U, 0U, 0U);
            PipeBarrier<PIPE_FIX>();
            set_fpc(fpcSlot0);
            copy_matrix_cc_to_ub(ubDst, l0cSrc, 0, 256U, rows, W8_UP_N, W8_FRAC_M, 0, 0,
                                 static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false, 0, 0,
                                 false, false, false);
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf, upScaleL1Ptr + scaleBase + 256U, 1U, 16U, 0U, 0U);
            PipeBarrier<PIPE_FIX>();
            set_fpc(fpcSlot0);
            copy_matrix_cc_to_ub(ubDst + 256U, l0cSrc + 256U * W8_FRAC_M, 0, 256U, rows, W8_UP_N, W8_FRAC_M, 0, 0,
                                 static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false, 0, 0,
                                 false, false, false);
            SetEv01<PIPE_FIX, PIPE_M>(cSlot);
            SetEv67<PIPE_FIX, PIPE_V>(cSlot);
        }
        if (blk == 0U) {
            continue;
        }
        const uint32_t prev = blk - 1U;
        const uint32_t pStrip = prev >> 2U;
        const uint32_t pStream = prev & 3U;
        const uint32_t pSlot = prev & 1U;
        const uint32_t pCol = pStrip * W8_UP_N;
        WaitEv67<PIPE_FIX, PIPE_V>(pSlot);
        for (uint32_t r = 0U; r < rows; ++r) {
            ScaleAccumStreamSliceW8(ubNorm[r * kResidual + pStream * kHidden + pCol],
                                    ubUp[pSlot * kW8UbUpSlotElems + r * W8_UP_N], ubActScale[r * 8U],
                                    ubAcc[r * W8_UP_N], W8_UP_N, pStream == 0U);
        }
        if (pStream == kStreams - 1U) {
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0U; r < rows; ++r) {
                StoreMixedSlice(ubLayer[r * kHidden + pCol], ubAcc[r * W8_UP_N], W8_UP_N);
            }
        }
        if (prev + 2U < W8_UP_BLOCKS) {
            SetEv67<PIPE_V, PIPE_FIX>(pSlot);
        }
    }
    if (bL0Busy[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    if (bL0Busy[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    }
    WaitEv01<PIPE_FIX, PIPE_M>(0U);
    WaitEv01<PIPE_FIX, PIPE_M>(1U);

    // Stage 5: Store mixed + optional A8 quantize all rows
    PipeBarrier<PIPE_V>();
    SyncEv6<PIPE_V, PIPE_MTE3>();
    DataCopy(mixedGm, ubLayer, rows * kHidden);
    if (emitA8) {
        for (uint32_t r = 0U; r < rows; ++r) {
            auto* rowPtr = reinterpret_cast<__ubuf__ half*>(ubLayer[r * kHidden].GetPhyAddr());
            auto* maxPtr = reinterpret_cast<__ubuf__ float*>(ubPartialMax[r * kLanes].GetPhyAddr());
            VF_CALL<AbsMaxPrefix1792VF>(rowPtr, maxPtr);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0U; r < rows; ++r) {
            const uint32_t slot = r & 1U;
            auto codes = ubQCode[slot * kHidden];
            if (r >= 2U) {
                WaitEv01<PIPE_MTE3, PIPE_V>(slot);
            }
            auto* rowPtr = reinterpret_cast<__ubuf__ half*>(ubLayer[r * kHidden].GetPhyAddr());
            auto* maxPtr = reinterpret_cast<__ubuf__ float*>(ubPartialMax[r * kLanes].GetPhyAddr());
            auto* outPtr = reinterpret_cast<__ubuf__ half*>(ubQHalf.GetPhyAddr());
            auto* stepPtr = reinterpret_cast<__ubuf__ float*>(ubQScale[r].GetPhyAddr());
            VF_CALL<QuantizeRowFromPrefix1792VF>(rowPtr, maxPtr, outPtr, stepPtr);
            PipeBarrier<PIPE_V>();
            Cast(codes, ubQHalf, RoundMode::CAST_TRUNC, kHidden);
            SetEv01<PIPE_V, PIPE_MTE3>(slot);
            WaitEv01<PIPE_V, PIPE_MTE3>(slot);
            DataCopy(codesGm[static_cast<uint64_t>(r) * kHidden], codes, kHidden);
            if (r + 2U < rows) {
                SetEv01<PIPE_MTE3, PIPE_V>(slot);
            }
            PipeBarrier<PIPE_V>();
        }
        DataCopyPad(scaleGm, ubQScale, {1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U});
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    PipeBarrier<PIPE_ALL>();
}

} // namespace mega_mhc
