// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_expert_ranges.h"
#include "qwen4_down_list_tiling.h"
#include "kernel_operator.h"

namespace down {
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = AscendC::MicroAPI;

constexpr uint32_t kInput = 512;
constexpr uint32_t kOutput = 2048;
constexpr uint16_t kTileN = 256;
constexpr uint16_t kCubeM = 16;
constexpr uint16_t kGroupK = 128;
constexpr uint16_t kGroups = kInput / kGroupK;
constexpr uint16_t kSlabK = 256;
constexpr uint16_t kSlabs = kInput / kSlabK;
constexpr uint16_t kFractalK = 64;
constexpr uint16_t kFractalN = 16;
constexpr uint32_t kFractalBytes = kFractalK * kFractalN / 2;
constexpr uint32_t kWeightTile = kGroupK * kTileN / 2;
constexpr uint32_t kDotTile = kCubeM * kTileN;
constexpr uint32_t kColumnPanels = 1;
constexpr uint32_t kColumnSpan = kColumnPanels * kTileN;
constexpr uint32_t kPanels = kOutput / kColumnSpan;
constexpr uint32_t kFoldSlots = 2;
constexpr uint32_t kAccumSlots = 4;
constexpr uint32_t kAccumSlotElements = 4 * kColumnSpan;
constexpr uint32_t kAccumElements = 2 * kDotTile;
constexpr uint32_t kDotSlotElements = 2 * 4 * kTileN;
constexpr uint32_t kResultSlotElements = 4 * kColumnSpan;
static_assert(kOutput % kColumnSpan == 0 && kGroups == 4 && kSlabs == 2 && kColumnPanels == 1 && kPanels == 8);
static_assert(kAccumSlots * kAccumSlotElements == 4 * 1024);
constexpr uint32_t kSlabBytes = kSlabK * kOutput / 2;
constexpr uint32_t kGroupBytes = kGroupK * kOutput / 2;
static_assert(kSlabBytes == 2 * kGroupBytes && 2 * kWeightTile <= 32 * 1024);

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv67(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv67(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv47(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else if (slot == 1U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else if (slot == 2U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv47(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else if (slot == 1U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else if (slot == 2U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}

__aicore__ inline void CopyL0CToUbI32(LocalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t batch)
{
    constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
    const uint64_t geom = (static_cast<uint64_t>(kTileN) << 32) | (static_cast<uint64_t>(batch) << 16) |
                          (static_cast<uint64_t>(kTileN) << 4);
    constexpr uint64_t conv = (kNoQuantNz2Nd << 32) | static_cast<uint64_t>(kCubeM);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                         reinterpret_cast<__cc__ int32_t*>(src.GetPhyAddr()), geom, conv);
}

__aicore__ inline void ReadSlab(LocalTensor<int8_t> dst, const GlobalTensor<int8_t>& source, uint32_t expert,
                                uint32_t slab)
{
    using namespace AscendC;
    const auto base = (uint64_t(expert) * kSlabs + slab) * kSlabBytes;
    const DataCopyParams kSlabCopy{static_cast<uint16_t>(kSlabBytes / (32 * 1024)), 1024, 0, 0};
    static_assert(kSlabBytes % (32 * 1024) == 0);
    DataCopy(dst, source[base], kSlabCopy);
}

__aicore__ inline void LoadWeights(LocalTensor<int8_t> tile, LocalTensor<int8_t> source, uint32_t column)
{
    using namespace AscendC;
    LoadData2DParams copy{};
    copy.repeatTimes = kTileN / kFractalN;
    copy.srcStride = 1;
    for (uint32_t part = 0; part < kGroupK / kFractalK; ++part) {
        const auto block = part * (kOutput / kFractalN) + column / kFractalN;
        LoadData(tile[part * kTileN * kFractalK / 2], source[static_cast<uint64_t>(block) * kFractalBytes], copy);
    }
}

constexpr MicroAPI::CastTrait kDotToFloat = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kHalfToFloat = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                              MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

__aicore__ inline void AccumPanelF32(LocalTensor<float> accumPanel, LocalTensor<half> expertPanel, float prob)
{
    auto* acc = reinterpret_cast<__ubuf__ float*>(accumPanel.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ half*>(expertPanel.GetPhyAddr());
    constexpr uint16_t lanes = 64;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t col = 0; col < kColumnSpan; col += lanes) {
            MicroAPI::RegTensor<half> raw;
            MicroAPI::RegTensor<float> val, cur;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(raw, src + col);
            MicroAPI::Cast<float, half, kHalfToFloat>(val, raw, all);
            MicroAPI::DataCopy(cur, acc + col);
            MicroAPI::Muls(val, val, prob, all);
            MicroAPI::Add(cur, cur, val, all);
            MicroAPI::DataCopy(acc + col, cur, all);
        }
    }
}

__aicore__ inline void FoldPhaseA(LocalTensor<float> downSums, LocalTensor<int32_t> dotPair,
                                  LocalTensor<float> groupScales, uint32_t batch, uint32_t group, uint32_t n0)
{
    auto* sums = reinterpret_cast<__ubuf__ float*>(downSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotPair.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ float*>(groupScales.GetPhyAddr()) + group * kOutput + n0;
    const auto rows = static_cast<uint16_t>(batch);
    const auto tileStride = batch * kTileN;
    constexpr uint16_t lanes = 64;
    if (group == 0U) {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t tile = 0; tile < 2U; ++tile) {
                for (uint16_t row = 0; row < rows; ++row) {
                    for (uint16_t col = 0; col < kTileN; col += lanes) {
                        const uint32_t localCol = static_cast<uint32_t>(tile) * kTileN + col;
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> value, scale;
                        MicroAPI::DataCopy(dot, dots + tile * tileStride + row * kTileN + col);
                        MicroAPI::DataCopy(scale, scales + localCol);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scale, all);
                        MicroAPI::DataCopy(sums + row * kOutput + n0 + localCol, value, all);
                    }
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t tile = 0; tile < 2U; ++tile) {
                for (uint16_t row = 0; row < rows; ++row) {
                    for (uint16_t col = 0; col < kTileN; col += lanes) {
                        const uint32_t localCol = static_cast<uint32_t>(tile) * kTileN + col;
                        const uint32_t dstOff = row * kOutput + n0 + localCol;
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> sum, value, scale;
                        MicroAPI::DataCopy(dot, dots + tile * tileStride + row * kTileN + col);
                        MicroAPI::DataCopy(scale, scales + localCol);
                        MicroAPI::DataCopy(sum, sums + dstOff);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scale, all);
                        MicroAPI::Add(sum, sum, value, all);
                        MicroAPI::DataCopy(sums + dstOff, sum, all);
                    }
                }
            }
        }
    }
}

__aicore__ inline void FoldPhaseB(LocalTensor<half> output, LocalTensor<float> downSums, LocalTensor<int32_t> dotPair,
                                  LocalTensor<float> groupScales, LocalTensor<float> tokenScales, uint32_t batch,
                                  uint32_t n0)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr());
    auto* sums = reinterpret_cast<__ubuf__ float*>(downSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotPair.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ float*>(groupScales.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    const auto groupStride = batch * kTileN;
    constexpr uint16_t lanes = 64;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0; row < rows; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8);
            for (uint16_t column = 0; column < kColumnSpan; column += lanes) {
                MicroAPI::RegTensor<float> sum;
                MicroAPI::DataCopy(sum, sums + row * kOutput + n0 + column);
                {
                    MicroAPI::RegTensor<int32_t> dot;
                    MicroAPI::RegTensor<float> value, scale;
                    MicroAPI::DataCopy(dot, dots + row * kTileN + column);
                    MicroAPI::DataCopy(scale, scales + 2 * kOutput + n0 + column);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                    MicroAPI::Mul(value, value, scale, all);
                    MicroAPI::Add(sum, sum, value, all);
                }
                {
                    MicroAPI::RegTensor<int32_t> dot;
                    MicroAPI::RegTensor<float> value, scale;
                    MicroAPI::DataCopy(dot, dots + groupStride + row * kTileN + column);
                    MicroAPI::DataCopy(scale, scales + 3 * kOutput + n0 + column);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                    MicroAPI::Mul(value, value, scale, all);
                    MicroAPI::Add(sum, sum, value, all);
                }
                MicroAPI::Mul(sum, sum, token, all);
                MicroAPI::RegTensor<half> y;
                MicroAPI::Cast<half, float, kToHalf>(y, sum, all);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + row * kColumnSpan + column, y, all);
            }
        }
    }
}

__simd_vf__ inline void FoldPhaseBAndAccumF32VF(__ubuf__ float* acc, __ubuf__ float* sums, __ubuf__ int32_t* dots,
                                                __ubuf__ float* scales, __ubuf__ float* tokens, __ubuf__ float* probs,
                                                uint16_t rows, uint32_t groupStride, uint32_t n0)
{
    constexpr uint16_t lanes = 64;
    auto all = MicroAPI::CreateMask<float>();
    for (uint16_t row = 0; row < rows; ++row) {
        MicroAPI::RegTensor<float> token, prob;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(prob, probs + row);
        for (uint16_t column = 0; column < kColumnSpan; column += lanes) {
            MicroAPI::RegTensor<float> sum, cur, val;
            MicroAPI::DataCopy(sum, sums + row * kOutput + n0 + column);
            {
                MicroAPI::RegTensor<int32_t> dot;
                MicroAPI::RegTensor<float> value, scale;
                MicroAPI::DataCopy(dot, dots + row * kTileN + column);
                MicroAPI::DataCopy(scale, scales + 2 * kOutput + n0 + column);
                MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                MicroAPI::Mul(value, value, scale, all);
                MicroAPI::Add(sum, sum, value, all);
            }
            {
                MicroAPI::RegTensor<int32_t> dot;
                MicroAPI::RegTensor<float> value, scale;
                MicroAPI::DataCopy(dot, dots + groupStride + row * kTileN + column);
                MicroAPI::DataCopy(scale, scales + 3 * kOutput + n0 + column);
                MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                MicroAPI::Mul(value, value, scale, all);
                MicroAPI::Add(sum, sum, value, all);
            }
            MicroAPI::Mul(sum, sum, token, all);
            MicroAPI::RegTensor<half> y;
            MicroAPI::Cast<half, float, kToHalf>(y, sum, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(val, y, all);
            MicroAPI::DataCopy(cur, acc + row * kColumnSpan + column);
            MicroAPI::Mul(val, val, prob, all);
            MicroAPI::Add(cur, cur, val, all);
            MicroAPI::DataCopy(acc + row * kColumnSpan + column, cur, all);
        }
    }
}

// Fused FoldPhaseB + exact FP16 rounding + prob * val + acc directly in registers.
__aicore__ inline void FoldPhaseBAndAccumF32(LocalTensor<float> accumPanel, LocalTensor<float> downSums,
                                             LocalTensor<int32_t> dotPair, LocalTensor<float> groupScales,
                                             LocalTensor<float> tokenScales, LocalTensor<float> routeWeightsUb,
                                             uint32_t rowBase, uint32_t batch, uint32_t n0)
{
    auto* acc = reinterpret_cast<__ubuf__ float*>(accumPanel.GetPhyAddr());
    auto* sums = reinterpret_cast<__ubuf__ float*>(downSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotPair.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ float*>(groupScales.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    auto* probs = reinterpret_cast<__ubuf__ float*>(routeWeightsUb.GetPhyAddr()) + rowBase;
    AscendC::VF_CALL<FoldPhaseBAndAccumF32VF>(acc, sums, dots, scales, tokens, probs, static_cast<uint16_t>(batch),
                                              batch * kTileN, n0);
}

__aicore__ inline void PrefetchAccumPanel(LocalTensor<float> accumSlotUb, LocalTensor<float> accumL1,
                                          const uint8_t* routeToken, uint32_t rowBase, uint32_t batch, uint32_t n0)
{
    using namespace AscendC;
    for (uint32_t b = 0U; b < batch; ++b) {
        const uint32_t tok = static_cast<uint32_t>(routeToken[rowBase + b]);
        DataCopy(accumSlotUb[b * kColumnSpan], accumL1[tok * kOutput + n0], kColumnSpan);
    }
}

__aicore__ inline void StoreAccumPanel(LocalTensor<float> accumL1, LocalTensor<float> accumSlotUb,
                                       const uint8_t* routeToken, uint32_t rowBase, uint32_t batch, uint32_t n0)
{
    using namespace AscendC;
    for (uint32_t b = 0U; b < batch; ++b) {
        const uint32_t tok = static_cast<uint32_t>(routeToken[rowBase + b]);
        DataCopy(accumL1[tok * kOutput + n0], accumSlotUb[b * kColumnSpan], kColumnSpan);
    }
}

__aicore__ inline void PackLocalA8(LocalTensor<int8_t> target, LocalTensor<int8_t> input, LocalTensor<int32_t> clear,
                                   uint32_t rows)
{
    using namespace AscendC;
    (void)clear;
    constexpr uint32_t block = 32;
    static_assert(kInput == 512 && kCubeM == 16);
    SyncPipe<PIPE_V, PIPE_MTE3>();
    const DataCopyParams writeRow{kInput / block, 1, 0, kCubeM - 1};
    for (uint32_t row = 0; row < rows; ++row) {
        DataCopy(target[row * block], input[row * kInput], writeRow);
    }
    SyncPipe<PIPE_MTE3, PIPE_MTE1>();
}

__aicore__ inline void FoldIssuedPanelB(GlobalTensor<half> output, LocalTensor<float> tokens,
                                        LocalTensor<float> downSums, LocalTensor<int32_t> dotSlot,
                                        LocalTensor<float> factors, LocalTensor<half> result,
                                        const DataCopyParams& outputCopy, uint32_t row, uint32_t batch, uint32_t n0,
                                        bool downResultPending, LocalTensor<float> accumL1,
                                        LocalTensor<float> accumRingUb, LocalTensor<float> routeWeightsUb,
                                        const uint8_t* routeToken, const float* routeWeight, uint32_t combineTokens,
                                        bool combineFast)
{
    using namespace AscendC;
    const uint32_t panelIdx = n0 / kColumnSpan;
    const uint32_t slot = panelIdx & 1U;
    if (panelIdx == 0U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    WaitEv67<PIPE_FIX, PIPE_V>(slot);
    if (combineFast) {
        const uint32_t accSlot = panelIdx & 3U;
        auto accumSlotUb = accumRingUb[accSlot * kAccumSlotElements];
        WaitEv47<PIPE_MTE1, PIPE_V>(accSlot);
        FoldPhaseBAndAccumF32(accumSlotUb, downSums, dotSlot, factors, tokens, routeWeightsUb, row, batch, n0);
        if (panelIdx + kFoldSlots < kPanels) {
            SetEv67<PIPE_V, PIPE_FIX>(slot);
        }
        SetEv47<PIPE_V, PIPE_MTE3>(accSlot);
        WaitEv47<PIPE_V, PIPE_MTE3>(accSlot);
        StoreAccumPanel(accumL1, accumSlotUb, routeToken, row, batch, n0);
        if (panelIdx + kAccumSlots < kPanels) {
            SetEv47<PIPE_MTE3, PIPE_MTE1>(accSlot);
        }
    } else if (combineTokens == 0U) {
        auto slotResult = result[slot * kResultSlotElements];
        if (downResultPending || panelIdx >= kFoldSlots) {
            WaitEv67<PIPE_MTE3, PIPE_V>(slot);
        }
        FoldPhaseB(slotResult, downSums, dotSlot, factors, tokens, batch, n0);
        if (panelIdx + kFoldSlots < kPanels) {
            SetEv67<PIPE_V, PIPE_FIX>(slot);
        }
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(output[uint64_t(row) * kOutput + n0], slotResult, outputCopy);
        SetEv67<PIPE_MTE3, PIPE_V>(slot);
    } else {
        auto slotResult = result[slot * kResultSlotElements];
        FoldPhaseB(slotResult, downSums, dotSlot, factors, tokens, batch, n0);
        if (panelIdx + kFoldSlots < kPanels) {
            SetEv67<PIPE_V, PIPE_FIX>(slot);
        }
        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
        for (uint32_t b = 0U; b < batch; ++b) {
            const uint32_t tok = static_cast<uint32_t>(routeToken[row + b]);
            if (tok >= combineTokens) {
                continue;
            }
            const float prob = routeWeight[row + b];
            DataCopy(accumRingUb, accumL1[tok * kOutput + n0], kColumnSpan);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
            AccumPanelF32(accumRingUb, slotResult[b * kColumnSpan], prob);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            DataCopy(accumL1[tok * kOutput + n0], accumRingUb, kColumnSpan);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
        }
    }
}

__aicore__ inline void Project(GlobalTensor<half> output, LocalTensor<float> tokens, LocalTensor<int8_t> a1,
                               LocalTensor<int8_t> a2, LocalTensor<int8_t> bank, LocalTensor<int8_t> b,
                               LocalTensor<int32_t> c, LocalTensor<int32_t> scratch, uint32_t row, uint32_t batch,
                               GlobalTensor<int8_t> gateWeights, LocalTensor<int8_t> gateBank, uint32_t nextExpert,
                               bool hasNext, GlobalTensor<int8_t> activation, GlobalTensor<float> gateFactors,
                               LocalTensor<int8_t> gateA1, LocalTensor<int32_t> gateScratch, uint32_t nextRow,
                               uint32_t nextBatch, bool downResultPending, LocalTensor<float> accumL1,
                               LocalTensor<float> routeWeightsUb, const uint8_t* routeToken, const float* routeWeight,
                               uint32_t combineTokens)
{
    using namespace AscendC;
    auto downDots0 = scratch;
    auto downDots1 = scratch[kDotSlotElements];
    auto factors = scratch[kColumnPanels * kGroups * 4 * kTileN].ReinterpretCast<float>();
    auto result = factors[kGroups * kOutput].ReinterpretCast<half>();
    auto accumRingUb = gateScratch.ReinterpretCast<float>();
    auto downSums = gateScratch[8 * 1024].ReinterpretCast<float>();
    const auto groupSize = batch * kTileN;
    LoadData2DParams loadA{};
    loadA.repeatTimes = kInput / 32;
    loadA.srcStride = 1;
    const DataCopyParams outputCopy{static_cast<uint16_t>(batch), kColumnSpan * sizeof(half) / 32, 0,
                                    (kOutput - kColumnSpan) * sizeof(half) / 32};

    bool combineFast = (combineTokens > 0U);
    if (combineFast) {
        for (uint32_t b = 0U; b < batch; ++b) {
            const uint32_t tok = static_cast<uint32_t>(routeToken[row + b]);
            if (tok >= combineTokens) {
                combineFast = false;
                break;
            }
            for (uint32_t prev = 0U; prev < b; ++prev) {
                if (routeToken[row + prev] == routeToken[row + b]) {
                    combineFast = false;
                    break;
                }
            }
            if (!combineFast) {
                break;
            }
        }
    }

    SyncPipe<PIPE_V, PIPE_FIX>();
    if (hasNext) {
        Nd2NzParams nextConvert{};
        nextConvert.ndNum = 1;
        nextConvert.nValue = static_cast<uint16_t>(nextBatch);
        nextConvert.dValue = 2048;
        nextConvert.srcDValue = 2048;
        nextConvert.dstNzC0Stride = 16;
        nextConvert.dstNzNStride = 1;
        DataCopy(gateA1, activation[uint64_t(nextRow) * 2048], nextConvert);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        SyncPipe<PIPE_V, PIPE_MTE2>();
        auto nextGroupScales = gateScratch[4 * 1024].ReinterpretCast<float>();
        DataCopy(nextGroupScales, gateFactors[uint64_t(nextExpert) * 16 * 1024], 4 * 1024);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    LoadData(a2, a1, loadA);
    SyncPipe<PIPE_MTE1, PIPE_M>();
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    const auto a2G0Addr = a2.GetPhyAddr();
    const auto a2G1Addr = a2.GetPhyAddr() + kGroupK * kCubeM;
    auto bankG0 = bank;
    auto bankG1 = bank[kGroupBytes];
    LoadWeights(b, bankG0, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    LoadWeights(b[kWeightTile], bankG0, kTileN);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    for (uint32_t pair = 0; pair < 8U; ++pair) {
        const uint32_t g = pair >> 2;
        const uint32_t foldSlot = pair & 1U;
        const auto a2Addr = g == 0U ? a2G0Addr : a2G1Addr;
        auto dotSlot = (foldSlot == 0U) ? downDots0 : downDots1;

        if (pair > 0U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2Addr),
                 reinterpret_cast<__cb__ void*>(b.GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

        if (pair > 0U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[kDotTile].GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2Addr),
                 reinterpret_cast<__cb__ void*>(b[kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false,
                 false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

        if (pair + 1U < 8U) {
            const uint32_t nextPair = pair + 1U;
            const uint32_t nextG = nextPair >> 2;
            const uint32_t nextT0 = 2U * (nextPair & 3U);
            auto nextBank = nextG == 0U ? bankG0 : bankG1;
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            LoadWeights(b, nextBank, nextT0 * kTileN);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        }
        if (pair >= kFoldSlots) {
            WaitEv67<PIPE_V, PIPE_FIX>(foldSlot);
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        CopyL0CToUbI32(dotSlot[0], c, batch);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

        if (pair + 1U < 8U) {
            const uint32_t nextPair = pair + 1U;
            const uint32_t nextG = nextPair >> 2;
            const uint32_t nextT1 = 2U * (nextPair & 3U) + 1U;
            auto nextBank = nextG == 0U ? bankG0 : bankG1;
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            LoadWeights(b[kWeightTile], nextBank, nextT1 * kTileN);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
            if (pair == 6U && hasNext) {
                SyncPipe<PIPE_MTE1, PIPE_MTE2>();
                const auto nextBase = uint64_t(nextExpert) * gate_dma::kWeightsPerExpert;
                gate_dma::PrefetchGroup(gateBank[2 * gate_dma::kWeightGroup], gateWeights,
                                        nextBase + 2 * gate_dma::kWeightGroup);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                gate_dma::PrefetchGroup(gateBank[3 * gate_dma::kWeightGroup], gateWeights,
                                        nextBase + 3 * gate_dma::kWeightGroup);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            }
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        CopyL0CToUbI32(dotSlot[groupSize], c[kDotTile], batch);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        SetEv67<PIPE_FIX, PIPE_V>(foldSlot);

        if (pair > 0U) {
            const uint32_t prevPair = pair - 1U;
            const uint32_t prevSlot = prevPair & 1U;
            auto prevDots = (prevSlot == 0U) ? downDots0 : downDots1;
            if (prevPair == 0U) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            }
            WaitEv67<PIPE_FIX, PIPE_V>(prevSlot);
            FoldPhaseA(downSums, prevDots, factors, batch, prevPair >> 2, 2U * (prevPair & 3U) * kTileN);
            if (prevPair == 3U) {
                PipeBarrier<PIPE_V>();
            }
            SetEv67<PIPE_V, PIPE_FIX>(prevSlot);
        }
    }
    WaitEv67<PIPE_FIX, PIPE_V>(1U);
    FoldPhaseA(downSums, downDots1, factors, batch, 1U, 6U * kTileN);
    PipeBarrier<PIPE_V>();
    SetEv67<PIPE_V, PIPE_FIX>(1U);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    const auto a2G2Addr = a2.GetPhyAddr() + 2 * kGroupK * kCubeM;
    const auto a2G3Addr = a2.GetPhyAddr() + 3 * kGroupK * kCubeM;
    auto bankG2 = bank[kSlabBytes];
    auto bankG3 = bank[kSlabBytes + kGroupBytes];
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    LoadWeights(b, bankG2, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    LoadWeights(b[kWeightTile], bankG3, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    if (combineFast) {
        PrefetchAccumPanel(accumRingUb[0], accumL1, routeToken, row, batch, 0U);
        SetEv47<PIPE_MTE1, PIPE_V>(0U);
    }
    for (uint32_t p = 0; p < kPanels; ++p) {
        const uint32_t n0 = p * kColumnSpan;
        const uint32_t foldSlot = p & 1U;
        auto dotSlot = (foldSlot == 0U) ? downDots0 : downDots1;

        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2G2Addr),
                 reinterpret_cast<__cb__ void*>(b.GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[kDotTile].GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(a2G3Addr),
                 reinterpret_cast<__cb__ void*>(b[kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false,
                 false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

        if (p + 1U < kPanels) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            LoadWeights(b, bankG2, (p + 1U) * kColumnSpan);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        }
        WaitEv67<PIPE_V, PIPE_FIX>(foldSlot);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        CopyL0CToUbI32(dotSlot[0], c, batch);
        if (p + 1U < kPanels) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }

        if (p + 1U < kPanels) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            LoadWeights(b[kWeightTile], bankG3, (p + 1U) * kColumnSpan);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
            if (p + 2U == kPanels && hasNext) {
                SyncPipe<PIPE_MTE1, PIPE_MTE2>();
                const auto nextBase = uint64_t(nextExpert) * gate_dma::kWeightsPerExpert;
                gate_dma::PrefetchGroup(gateBank[4 * gate_dma::kWeightGroup], gateWeights,
                                        nextBase + 4 * gate_dma::kWeightGroup);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                gate_dma::PrefetchGroup(gateBank[5 * gate_dma::kWeightGroup], gateWeights,
                                        nextBase + 5 * gate_dma::kWeightGroup);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            }
            if (combineFast) {
                const uint32_t nextP = p + 1U;
                const uint32_t nextAccSlot = nextP & 3U;
                if (nextP >= kAccumSlots) {
                    WaitEv47<PIPE_MTE3, PIPE_MTE1>(nextAccSlot);
                }
                PrefetchAccumPanel(accumRingUb[nextAccSlot * kAccumSlotElements], accumL1, routeToken, row, batch,
                                   nextP * kColumnSpan);
                SetEv47<PIPE_MTE1, PIPE_V>(nextAccSlot);
            }
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        CopyL0CToUbI32(dotSlot[groupSize], c[kDotTile], batch);
        if (p + 1U < kPanels) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }

        SetEv67<PIPE_FIX, PIPE_V>(foldSlot);
        if (p > 0U) {
            auto prevDots = (foldSlot == 0U) ? downDots1 : downDots0;
            FoldIssuedPanelB(output, tokens, downSums, prevDots, factors, result, outputCopy, row, batch,
                             n0 - kColumnSpan, downResultPending, accumL1, accumRingUb, routeWeightsUb, routeToken,
                             routeWeight, combineTokens, combineFast);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    FoldIssuedPanelB(output, tokens, downSums, downDots1, factors, result, outputCopy, row, batch,
                     kOutput - kColumnSpan, downResultPending, accumL1, accumRingUb, routeWeightsUb, routeToken,
                     routeWeight, combineTokens, combineFast);
    if (hasNext) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        if (combineTokens > 0U) {
            set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID4);
        }
    }
}
} // namespace down
