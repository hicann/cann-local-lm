// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "mhc_block_quant_decode_helpers.h"

namespace {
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
} // namespace

extern "C" __global__ __aicore__ void mhc_block_quant_decode_local_lm(
    GM_ADDR residualAddr, GM_ADDR layerAddr, GM_ADDR gatesInAddr, GM_ADDR gainAddr, GM_ADDR downInjectAddr,
    GM_ADDR upAddr, GM_ADDR updatedAddr, GM_ADDR mixedAddr, GM_ADDR gatesOutAddr, GM_ADDR codesAddr, GM_ADDR scaleAddr,
    GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4HcTiling);
    GET_TILING_DATA(data, tiling);
    static_cast<void>(workspace);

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
