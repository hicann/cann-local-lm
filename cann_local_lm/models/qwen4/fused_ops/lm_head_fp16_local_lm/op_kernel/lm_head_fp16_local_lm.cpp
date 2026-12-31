// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_lm_head_fp16_contract.h"

namespace {
using namespace AscendC;
using namespace qwen4_lm_head_fp16;
namespace Reg = MicroAPI;

// 3-slot x 128 KiB L1 ring = 384 KiB (pure sequential linear 128 KiB DMA)
constexpr uint32_t kB1Slots = 3U;
constexpr uint32_t kTileK = 128U;
constexpr uint32_t kB1SlotElems = kTileK * kNTile; // 65536 halfs = 128 KiB
constexpr uint32_t kSubN = 128U;
constexpr uint32_t kSubNCount = kNTile / kSubN; // 4
constexpr uint32_t kLanes = 64U;

// L0B: double-buffered 2 x 32 KiB = 64 KiB
constexpr uint32_t kL0bSlotElems = kTileK * kSubN; // 16384 halfs = 32 KiB

// L0C: double-buffered 2 x 32 KiB = 64 KiB (overlaps Fixpipe with next N-tile)
constexpr uint32_t kL0cTileElems = 2U * kFractal * kNTile; // 16384 half-views = 32 KiB
constexpr uint32_t kL0cSubElems = 2U * kFractal * kSubN;   // 4096 half-views = 8 KiB

// Double-buffered L1 / UB tile staging for fused greedy ArgMax (2 x 16 KiB = 32 KiB)
constexpr uint32_t kLogitsSlotElems = kMaxRows * kNTile; // 8192 halfs = 16 KiB

constexpr Reg::CastTrait kRound{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_RINT};

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1>
__aicore__ inline void SetFlag2(uint32_t sel)
{
    if (sel == 0U) {
        set_flag(Src, Dst, E0);
    } else {
        set_flag(Src, Dst, E1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1>
__aicore__ inline void WaitFlag2(uint32_t sel)
{
    if (sel == 0U) {
        wait_flag(Src, Dst, E0);
    } else {
        wait_flag(Src, Dst, E1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1, event_t E2>
__aicore__ inline void SetFlag3(uint32_t sel)
{
    if (sel == 0U) {
        set_flag(Src, Dst, E0);
    } else if (sel == 1U) {
        set_flag(Src, Dst, E1);
    } else {
        set_flag(Src, Dst, E2);
    }
}

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1, event_t E2>
__aicore__ inline void WaitFlag3(uint32_t sel)
{
    if (sel == 0U) {
        wait_flag(Src, Dst, E0);
    } else if (sel == 1U) {
        wait_flag(Src, Dst, E1);
    } else {
        wait_flag(Src, Dst, E2);
    }
}

__aicore__ inline Nd2NzParams MakePack(uint16_t rows, uint16_t cols, uint16_t srcStride, uint16_t alignedRows)
{
    Nd2NzParams p{};
    p.ndNum = 1U;
    p.nValue = rows;
    p.dValue = cols;
    p.srcDValue = srcStride;
    p.dstNzC0Stride = alignedRows;
    p.dstNzNStride = 1U;
    return p;
}

__aicore__ inline uint32_t MapLogicalTile(uint32_t logicalNt, uint32_t prefixTiles, uint32_t midStartTile,
                                          uint32_t midLenTiles, uint32_t tailStartTile)
{
    if (logicalNt < prefixTiles) {
        return logicalNt;
    }
    const uint32_t afterPrefix = logicalNt - prefixTiles;
    if (afterPrefix < midLenTiles) {
        return midStartTile + afterPrefix;
    }
    return tailStartTile + (afterPrefix - midLenTiles);
}

__aicore__ inline uint64_t SrcBlockElemOffset(uint32_t logicalBlk, uint32_t kTiles, uint32_t prefixTiles,
                                              uint32_t midStartTile, uint32_t midLenTiles, uint32_t tailStartTile)
{
    const uint32_t logicalNt = logicalBlk / kTiles;
    const uint32_t kt = logicalBlk - logicalNt * kTiles;
    const uint32_t srcNt = MapLogicalTile(logicalNt, prefixTiles, midStartTile, midLenTiles, tailStartTile);
    const uint64_t srcBlk = static_cast<uint64_t>(srcNt) * static_cast<uint64_t>(kTiles) + static_cast<uint64_t>(kt);
    return srcBlk * static_cast<uint64_t>(kB1SlotElems);
}

// Exact bit-for-bit match to LogitsArgmaxLocalLM:
// - FP16 bits -> monotonic signed int32 key (-0.0 == +0.0 == 0)
// - NaN / +Inf / -Inf map to key >= 0x7c00 (caught in FinishRow -> -1)
// - Strictly ascending token ID order with strict GT -> lowest-index tie-breaking
__simd_vf__ inline void AccumulateTileRow(__ubuf__ uint16_t* rowBasePtr, uint32_t subStride, __ubuf__ int32_t* best,
                                          __ubuf__ int32_t* ids, uint32_t colBase)
{
    auto all = Reg::CreateMask<int32_t>();
    Reg::RegTensor<int32_t> maxKey;
    Reg::RegTensor<int32_t> token;
    Reg::RegTensor<int32_t> lane;
    Reg::RegTensor<int32_t> zero;
    Reg::RegTensor<int32_t> magnitudeMask;
    Reg::RegTensor<int32_t> signMask;
    Reg::LoadAlign(maxKey, best);
    Reg::LoadAlign(token, ids);
    Reg::Duplicate(zero, int32_t(0), all);
    Reg::Duplicate(magnitudeMask, int32_t(0x7fff), all);
    Reg::Duplicate(signMask, int32_t(0x8000), all);
    Reg::Arange(lane, int32_t(0));
    Reg::Adds(lane, lane, static_cast<int32_t>(colBase), all);

    for (uint32_t sIdx = 0U; sIdx < kSubNCount; ++sIdx) {
        __ubuf__ uint16_t* src = rowBasePtr + sIdx * subStride;
        for (uint32_t i = 0U; i < kSubN; i += kLanes) {
            Reg::RegTensor<uint16_t> words;
            Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_UNPACK_B16>(words, src + i);
            auto& bits = reinterpret_cast<Reg::RegTensor<int32_t>&>(words);
            Reg::RegTensor<int32_t> magnitude;
            Reg::RegTensor<int32_t> sign;
            Reg::RegTensor<int32_t> negated;
            Reg::RegTensor<int32_t> key;
            Reg::MaskReg negative;
            Reg::MaskReg finite;
            Reg::MaskReg better;
            Reg::And(magnitude, bits, magnitudeMask, all);
            Reg::And(sign, bits, signMask, all);
            Reg::Compares<int32_t, CMPMODE::NE>(negative, sign, int32_t(0), all);
            Reg::Compares<int32_t, CMPMODE::LT>(finite, magnitude, int32_t(0x7c00), all);
            Reg::And(negative, negative, finite, all);
            Reg::Sub(negated, zero, magnitude, all);
            Reg::Select(key, negated, magnitude, negative);
            Reg::Compare<int32_t, CMPMODE::GT>(better, key, maxKey, all);
            Reg::Select(maxKey, key, maxKey, better);
            Reg::Select(token, lane, token, better);
            Reg::Adds(lane, lane, static_cast<int32_t>(kLanes), all);
        }
    }
    Reg::StoreAlign(best, maxKey, all);
    Reg::StoreAlign(ids, token, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void FinishRow(__ubuf__ int32_t* best, __ubuf__ int32_t* ids, __ubuf__ int32_t* out,
                                  float sentinelVal)
{
    auto all = Reg::CreateMask<float>();
    auto all16 = Reg::CreateMask<uint16_t>();
    auto first = Reg::CreateMask<int32_t, Reg::MaskPattern::VL1>();
    Reg::RegTensor<int32_t> keys;
    Reg::RegTensor<int32_t> tokens;
    Reg::LoadAlign(keys, best);
    Reg::LoadAlign(tokens, ids);
    Reg::RegTensor<float> scores;
    Reg::RegTensor<float> index;
    Reg::RegTensor<float> maximum;
    Reg::RegTensor<float> broadcast;
    Reg::RegTensor<float> sentinel;
    Reg::RegTensor<float> candidates;
    Reg::RegTensor<float> minimum;
    Reg::Cast<float, int32_t, kRound>(scores, keys, all);
    Reg::Cast<float, int32_t, kRound>(index, tokens, all);
    Reg::ReduceMax(maximum, scores, all);
    Reg::RegTensor<int16_t> lanes;
    Reg::RegTensor<uint16_t> brc;
    Reg::RegTensor<uint16_t> one;
    Reg::Arange(lanes, int16_t(0));
    Reg::Duplicate(one, uint16_t(1), all16);
    Reg::And(brc, reinterpret_cast<Reg::RegTensor<uint16_t>&>(lanes), one, all16);
    Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(broadcast),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(maximum), brc);
    Reg::MaskReg equal;
    Reg::MaskReg invalid;
    Reg::Compare<float, CMPMODE::EQ>(equal, scores, broadcast, all);
    Reg::Duplicate(sentinel, sentinelVal, all);
    Reg::Select(candidates, index, sentinel, equal);
    Reg::ReduceMin(minimum, candidates, all);
    Reg::RegTensor<int32_t> winner;
    Reg::RegTensor<int32_t> failure;
    Reg::RegTensor<int32_t> token;
    Reg::Cast<int32_t, float, kRound>(winner, minimum, first);
    Reg::Compares<float, CMPMODE::GE>(invalid, broadcast, float(0x7c00), all);
    Reg::Duplicate(failure, int32_t(-1), first);
    Reg::Select(token, failure, winner, invalid);
    Reg::StoreAlign(out, token, first);
}

template <bool GreedyArgmax>
__aicore__ inline void RunLmHead(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR yAddr, uint32_t rows, uint32_t vocab,
                                 uint32_t hidden, uint32_t prefixTiles, uint32_t midStartTile, uint32_t midLenTiles,
                                 uint32_t tailStartTile, uint32_t scanNTiles, uint32_t compactIdx)
{
    const uint32_t kTiles = hidden / kTileK;
    const uint32_t totalBlocks = scanNTiles * kTiles;
    const uint32_t outCols = scanNTiles * kNTile;

    GlobalTensor<half> xGm;
    GlobalTensor<half> wGm;
    GlobalTensor<half> yLogitsGm;
    GlobalTensor<int32_t> yTokenGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr),
                        static_cast<uint64_t>(rows) * static_cast<uint64_t>(hidden));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wAddr),
                        static_cast<uint64_t>(hidden) * static_cast<uint64_t>(vocab));
    if constexpr (GreedyArgmax) {
        yTokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(yAddr), static_cast<uint64_t>(rows));
    } else {
        yLogitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr),
                                  static_cast<uint64_t>(rows) * static_cast<uint64_t>(outCols));
    }

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;

    // L1: 128 + 384 (+ 32 in greedy mode) = 512..544 KiB <= 1024 KiB
    auto a1X = l1.Alloc<TPosition::A1, half, kFractal * kMaxHidden>();
    auto b1Ring = l1.Alloc<TPosition::B1, half, kB1Slots * kB1SlotElems>();
    auto a2 = l0a.Alloc<TPosition::A2, half, kFractal * kTileK>();
    auto b2Buf = l0b.Alloc<TPosition::B2, half, 2U * kL0bSlotElems>();
    auto accL0 = l0c.Alloc<TPosition::CO1, half, 2U * kL0cTileElems>();

    // Greedy-only buffers: L1 staging (32 KiB) + UB (44 KiB <= 128 KiB)
    LocalTensor<half> fixL1;
    LocalMemAllocator<Hardware::UB> ub;
    LocalTensor<half> ubLogits;
    LocalTensor<int32_t> ubBest;
    LocalTensor<int32_t> ubIds;
    LocalTensor<int32_t> ubResult;
    __ubuf__ int32_t* bestPtr = nullptr;
    __ubuf__ int32_t* idsPtr = nullptr;
    __ubuf__ int32_t* resPtr = nullptr;
    if constexpr (GreedyArgmax) {
        fixL1 = l1.Alloc<TPosition::A1, half, 2U * kLogitsSlotElems>();
        ubLogits = ub.Alloc<half>(2U * kLogitsSlotElems);
        ubBest = ub.Alloc<int32_t>(kMaxRows * kLanes);
        ubIds = ub.Alloc<int32_t>(kMaxRows * kLanes);
        ubResult = ub.Alloc<int32_t>(kMaxRows * kLanes);
        bestPtr = reinterpret_cast<__ubuf__ int32_t*>(ubBest.GetPhyAddr());
        idsPtr = reinterpret_cast<__ubuf__ int32_t*>(ubIds.GetPhyAddr());
        resPtr = reinterpret_cast<__ubuf__ int32_t*>(ubResult.GetPhyAddr());
        Duplicate(ubBest, int32_t(-32768), rows * kLanes);
        Duplicate(ubIds, int32_t(0), rows * kLanes);
        PipeBarrier<PIPE_V>();
    }

    const auto packX = MakePack(static_cast<uint16_t>(rows), static_cast<uint16_t>(hidden),
                                static_cast<uint16_t>(hidden), static_cast<uint16_t>(kFractal));
    DataCopyParams copy64k{};
    copy64k.blockCount = 128U;
    copy64k.blockLen = 32U; // 128 * 32 * 32B = 128 KiB
    copy64k.srcStride = 0U;
    copy64k.dstStride = 0U;

    // Load x into L1 once, and prime 3 weight slots immediately with compile-time event IDs.
    DataCopy(a1X, xGm[0], packX);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    DataCopy(b1Ring[0U * kB1SlotElems],
             wGm[SrcBlockElemOffset(0U, kTiles, prefixTiles, midStartTile, midLenTiles, tailStartTile)], copy64k);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    DataCopy(b1Ring[1U * kB1SlotElems],
             wGm[SrcBlockElemOffset(1U, kTiles, prefixTiles, midStartTile, midLenTiles, tailStartTile)], copy64k);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    DataCopy(b1Ring[2U * kB1SlotElems],
             wGm[SrcBlockElemOffset(2U, kTiles, prefixTiles, midStartTile, midLenTiles, tailStartTile)], copy64k);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    LoadData2DParams loadA{};
    loadA.repeatTimes = kTileK / kFractal; // 8
    loadA.srcStride = 1U;

    LoadData2dTransposeParams loadB{};
    loadB.repeatTimes = kSubN / kFractal; // 8
    loadB.srcStride = kTileK / kFractal;  // 8

    MmadParams mul{};
    mul.m = kFractal;
    mul.n = kSubN;
    mul.k = kTileK;

    FixpipeParamsV220 storeOut{};
    storeOut.mSize = static_cast<uint16_t>(rows);
    storeOut.nSize = static_cast<uint16_t>(kSubN);
    storeOut.srcStride = static_cast<uint16_t>(kFractal);
    storeOut.dstStride = GreedyArgmax ? kSubN : outCols;
    storeOut.ndNum = 1U;

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    uint32_t b2Ping = 0U;
    bool b2Busy[2] = {false, false};
    bool fixBusy[2] = {false, false};
    bool fixL1Busy[2] = {false, false};
    bool ubBusy[2] = {false, false};
    uint32_t slot = 0U;

    for (uint32_t nt = 0U; nt < scanNTiles; ++nt) {
        const uint32_t cPing = nt & 1U;
        const uint32_t cBase = cPing * kL0cTileElems;

        if (fixBusy[cPing]) {
            WaitFlag2<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1>(cPing);
            fixBusy[cPing] = false;
        }

        for (uint32_t kt = 0U; kt < kTiles; ++kt) {
            const uint32_t blk = nt * kTiles + kt;
            auto b1Slot = b1Ring[slot * kB1SlotElems];

            if (blk > 0U) {
                const uint32_t prevPing = b2Ping ^ 1U;
                if (b2Busy[prevPing]) {
                    WaitFlag2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(prevPing);
                    b2Busy[prevPing] = false;
                }
            }
            LoadData(a2, a1X[kt * kFractal * kTileK], loadA);
            WaitFlag3<PIPE_MTE2, PIPE_MTE1, EVENT_ID2, EVENT_ID3, EVENT_ID4>(slot);

            for (uint32_t sIdx = 0U; sIdx < kSubNCount; ++sIdx) {
                const uint32_t b1Base = sIdx * kTileK * kSubN;
                const uint32_t accOff = cBase + sIdx * kL0cSubElems;
                auto b2Cur = b2Buf[b2Ping * kL0bSlotElems];

                if (b2Busy[b2Ping]) {
                    WaitFlag2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(b2Ping);
                }
                for (uint32_t inner = 0U; inner < kTileK; inner += kFractal) {
                    LoadDataWithTranspose(b2Cur[inner * kSubN], b1Slot[b1Base + inner * kFractal], loadB);
                }
                if (sIdx == kSubNCount - 1U && blk + kB1Slots < totalBlocks) {
                    const uint32_t nextBlk = blk + kB1Slots;
                    SetFlag3<PIPE_MTE1, PIPE_MTE2, EVENT_ID2, EVENT_ID3, EVENT_ID4>(slot);
                    WaitFlag3<PIPE_MTE1, PIPE_MTE2, EVENT_ID2, EVENT_ID3, EVENT_ID4>(slot);
                    DataCopy(
                        b1Slot,
                        wGm[SrcBlockElemOffset(nextBlk, kTiles, prefixTiles, midStartTile, midLenTiles, tailStartTile)],
                        copy64k);
                    SetFlag3<PIPE_MTE2, PIPE_MTE1, EVENT_ID2, EVENT_ID3, EVENT_ID4>(slot);
                }
                SetFlag2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(b2Ping);
                WaitFlag2<PIPE_MTE1, PIPE_M, EVENT_ID0, EVENT_ID1>(b2Ping);
                mul.cmatrixInitVal = (kt == 0U);
                Mmad(accL0[accOff], a2, b2Cur, mul);
                SetFlag2<PIPE_M, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(b2Ping);
                b2Busy[b2Ping] = true;
                b2Ping ^= 1U;
            }
            slot = (slot == kB1Slots - 1U) ? 0U : (slot + 1U);
        }

        SetFlag2<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1>(cPing);
        WaitFlag2<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1>(cPing);
        if constexpr (GreedyArgmax) {
            if (fixL1Busy[cPing]) {
                WaitFlag2<PIPE_MTE1, PIPE_FIX, EVENT_ID0, EVENT_ID1>(cPing);
                fixL1Busy[cPing] = false;
            }
            const uint32_t slotBase = cPing * kLogitsSlotElems;
            const uint32_t subStride = rows * kSubN;
            for (uint32_t sIdx = 0U; sIdx < kSubNCount; ++sIdx) {
                Fixpipe<half, half, CFG_ROW_MAJOR>(fixL1[slotBase + sIdx * subStride],
                                                   accL0[cBase + sIdx * kL0cSubElems], storeOut);
            }
            SetFlag2<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1>(cPing);
            fixBusy[cPing] = true;
            SetFlag2<PIPE_FIX, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cPing);

            if (ubBusy[cPing]) {
                WaitFlag2<PIPE_V, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cPing);
                ubBusy[cPing] = false;
            }
            WaitFlag2<PIPE_FIX, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cPing);
            DataCopy(ubLogits[slotBase], fixL1[slotBase], rows * kNTile);
            SetFlag2<PIPE_MTE1, PIPE_FIX, EVENT_ID0, EVENT_ID1>(cPing);
            fixL1Busy[cPing] = true;
            SetFlag2<PIPE_MTE1, PIPE_V, EVENT_ID0, EVENT_ID1>(cPing);

            WaitFlag2<PIPE_MTE1, PIPE_V, EVENT_ID0, EVENT_ID1>(cPing);
            const uint32_t srcNt = MapLogicalTile(nt, prefixTiles, midStartTile, midLenTiles, tailStartTile);
            const uint32_t colBase = (compactIdx != 0U) ? (nt * kNTile) : (srcNt * kNTile);
            auto* ubSlotPtr = reinterpret_cast<__ubuf__ uint16_t*>(ubLogits[slotBase].GetPhyAddr());
            for (uint32_t r = 0U; r < rows; ++r) {
                VF_CALL<AccumulateTileRow>(ubSlotPtr + r * kSubN, subStride, bestPtr + r * kLanes, idsPtr + r * kLanes,
                                           colBase);
            }
            SetFlag2<PIPE_V, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cPing);
            ubBusy[cPing] = true;
        } else {
            const uint64_t yColBase = static_cast<uint64_t>(nt) * static_cast<uint64_t>(kNTile);
            for (uint32_t sIdx = 0U; sIdx < kSubNCount; ++sIdx) {
                Fixpipe<half, half, CFG_ROW_MAJOR>(
                    yLogitsGm[yColBase + static_cast<uint64_t>(sIdx) * static_cast<uint64_t>(kSubN)],
                    accL0[cBase + sIdx * kL0cSubElems], storeOut);
            }
            SetFlag2<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1>(cPing);
            fixBusy[cPing] = true;
        }
    }

    if (b2Busy[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    }
    if (b2Busy[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
    if (fixBusy[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }
    if (fixBusy[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }

    if constexpr (GreedyArgmax) {
        if (fixL1Busy[0]) {
            wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
        }
        if (fixL1Busy[1]) {
            wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID1);
        }
        if (ubBusy[0]) {
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
        }
        if (ubBusy[1]) {
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID1);
        }
        PipeBarrier<PIPE_V>();
        const float sentinelVal = static_cast<float>((compactIdx != 0U) ? outCols : vocab);
        for (uint32_t r = 0U; r < rows; ++r) {
            VF_CALL<FinishRow>(bestPtr + r * kLanes, idsPtr + r * kLanes, resPtr + r * kLanes, sentinelVal);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (uint32_t r = 0U; r < rows; ++r) {
            DataCopyPad(yTokenGm[static_cast<uint64_t>(r)], ubResult[r * kLanes],
                        DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
        }
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    } else {
        set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    }
}
} // namespace

extern "C" __global__ __aicore__ void lm_head_fp16_local_lm(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR vocabRangeAddr,
                                                            GM_ADDR yAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4LmHeadFp16Tiling);
    GET_TILING_DATA(data, tiling);
    (void)workspace;

    const uint32_t rows = data.rows;
    const uint32_t vocab = data.vocab;
    const uint32_t hidden = data.hidden;
    if (xAddr == nullptr || wAddr == nullptr || yAddr == nullptr || rows == 0U || rows > kMaxRows || vocab < kNTile ||
        vocab > kVocab || (vocab % kNTile != 0U) || (hidden != kHidden && hidden != kMaxHidden)) {
        return;
    }

    uint32_t prefixEnd = data.prefixEnd;
    uint32_t midStart = data.midStart;
    uint32_t midEnd = data.midEnd;
    uint32_t tailStart = data.tailStart;
    if (data.greedyArgmax != 0U && data.hasVocabRange != 0U && vocabRangeAddr != nullptr) {
        GlobalTensor<int32_t> rangeGm;
        rangeGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(vocabRangeAddr), 2U);
        LocalMemAllocator<Hardware::UB> ubInit;
        auto ubRange = ubInit.Alloc<int32_t>(8U);
        DataCopyExtParams ext{1U, static_cast<uint32_t>(2U * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0};
        DataCopyPad(ubRange, rangeGm, ext, pad);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        const int32_t r0 = ubRange.GetValue(0);
        const int32_t r1 = ubRange.GetValue(1);
        if (r0 >= 0 && r1 > r0 && static_cast<uint32_t>(r1) <= vocab && (static_cast<uint32_t>(r0) % kNTile == 0U) &&
            (static_cast<uint32_t>(r1) % kNTile == 0U) && (r0 > 0 || static_cast<uint32_t>(r1) < vocab)) {
            prefixEnd = static_cast<uint32_t>(r0);
            tailStart = static_cast<uint32_t>(r1);
            if (!(midStart < midEnd && prefixEnd <= midStart && midEnd <= tailStart)) {
                midStart = 0U;
                midEnd = 0U;
            }
        } else {
            prefixEnd = 0U;
            midStart = 0U;
            midEnd = 0U;
            tailStart = 0U;
        }
    }

    const uint32_t fullNTiles = vocab / kNTile;
    uint32_t prefixTiles = fullNTiles;
    uint32_t midStartTile = fullNTiles;
    uint32_t midLenTiles = 0U;
    uint32_t tailStartTile = fullNTiles;
    const bool hasMid = (midStart < midEnd) && (midEnd <= vocab) && (midStart % kNTile == 0U) &&
                        (midEnd % kNTile == 0U);
    if (hasMid) {
        if (prefixEnd <= midStart && midEnd <= tailStart && tailStart <= vocab && (prefixEnd % kNTile == 0U) &&
            (tailStart % kNTile == 0U)) {
            prefixTiles = prefixEnd / kNTile;
            midStartTile = midStart / kNTile;
            midLenTiles = (midEnd - midStart) / kNTile;
            tailStartTile = tailStart / kNTile;
        }
    } else if (prefixEnd < tailStart && tailStart <= vocab && (prefixEnd % kNTile == 0U) &&
               (tailStart % kNTile == 0U) && (prefixEnd > 0U || tailStart < vocab)) {
        prefixTiles = prefixEnd / kNTile;
        midStartTile = prefixTiles;
        midLenTiles = 0U;
        tailStartTile = tailStart / kNTile;
    }
    const uint32_t scanNTiles = prefixTiles + midLenTiles + (fullNTiles - tailStartTile);
    if (scanNTiles == 0U) {
        return;
    }

    if (data.greedyArgmax != 0U) {
        RunLmHead<true>(xAddr, wAddr, yAddr, rows, vocab, hidden, prefixTiles, midStartTile, midLenTiles, tailStartTile,
                        scanNTiles, data.compactIdx);
    } else {
        RunLmHead<false>(xAddr, wAddr, yAddr, rows, vocab, hidden, prefixTiles, midStartTile, midLenTiles,
                         tailStartTile, scanNTiles, 0U);
    }
}
