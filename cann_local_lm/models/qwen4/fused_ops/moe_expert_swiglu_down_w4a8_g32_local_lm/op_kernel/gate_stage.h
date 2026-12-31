// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_expert_ranges.h"
#include "kernel_operator.h"
#include "qwen4_gate_list_tiling.h"

namespace gate {
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = AscendC::MicroAPI;

constexpr uint16_t kInput = 2048;
constexpr uint16_t kHidden = 512;
constexpr uint16_t kGateUp = 2 * kHidden;
constexpr uint16_t kTileN = 256;
constexpr uint16_t kGroupK = 32;
constexpr uint16_t kGroups = kInput / kGroupK;
constexpr uint16_t kCubeK = 128;
constexpr uint16_t kCubeBlocks = kInput / kCubeK;
constexpr uint16_t kSubPerCube = kCubeK / kGroupK;
constexpr uint16_t kCubeM = 16;
constexpr uint16_t kBatch = 4;
constexpr uint16_t kMaxRoutedRows = 64;
constexpr uint16_t kFractalK = 64;
constexpr uint16_t kFractalN = 16;
constexpr uint32_t kFractalBytes = kFractalK * kFractalN / 2;
constexpr uint32_t kWeightTile = kCubeK * kTileN / 2;
constexpr uint32_t kWeightCube = kCubeK * kGateUp / 2;
static_assert(kCubeM == g32::kRows && kCubeK == g32::kCubeK && kSubPerCube == g32::kSubgroups);
static_assert(kCubeBlocks % g32::kDepth == 0 && kCubeM >= 4 * kSubPerCube);
constexpr uint32_t kA2SlotBytes = kCubeM * kCubeK;
constexpr uint32_t kDotTile = kCubeM * kTileN;
constexpr uint32_t kTileElements = kBatch * kGateUp;
constexpr uint32_t kScaleChunkGroups = kSubPerCube;
static_assert(kGroups == kCubeBlocks * kSubPerCube && 2 * kWeightTile <= 32 * 1024);

#include "local_gate_quant.h"

__aicore__ inline void LoadTile(LocalTensor<int8_t> tile, LocalTensor<int8_t> weightCube, uint32_t column)
{
    using namespace AscendC;
    LoadData2DParams copy{};
    copy.repeatTimes = kTileN / kFractalN;
    copy.srcStride = 1;
    for (uint32_t part = 0; part < kCubeK / kFractalK; ++part) {
        const auto sourceBlock = part * (kGateUp / kFractalN) + column / kFractalN;
        LoadData(tile[part * kTileN * kFractalK / 2], weightCube[sourceBlock * kFractalBytes], copy);
    }
}

constexpr MicroAPI::CastTrait kDotToFloat = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline void AccumulateTile4Sub(LocalTensor<float> sums, LocalTensor<int32_t> dotTile,
                                          LocalTensor<float> groupScales, uint32_t batch, uint32_t tile, bool firstCube)
{
    auto* accumulated = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotTile.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ float*>(groupScales.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    const uint32_t subStride = batch * kTileN;
    const uint32_t nBase = tile * kTileN;
    constexpr uint16_t lanes = 64;
    if (firstCube) {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t row = 0; row < rows; ++row) {
                for (uint16_t column = 0; column < kTileN; column += lanes) {
                    const uint32_t n = nBase + column;
                    MicroAPI::RegTensor<float> sum;
                    {
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> scale;
                        MicroAPI::DataCopy(dot, dots + row * kTileN + column);
                        MicroAPI::DataCopy(scale, scales + n);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(sum, dot, all);
                        MicroAPI::Mul(sum, sum, scale, all);
                    }
                    for (uint16_t sub = 1U; sub < kSubPerCube; ++sub) {
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> value, scale;
                        MicroAPI::DataCopy(dot, dots + sub * subStride + row * kTileN + column);
                        MicroAPI::DataCopy(scale, scales + sub * kGateUp + n);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scale, all);
                        MicroAPI::Add(sum, sum, value, all);
                    }
                    MicroAPI::DataCopy(accumulated + row * kGateUp + n, sum, all);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t row = 0; row < rows; ++row) {
                for (uint16_t column = 0; column < kTileN; column += lanes) {
                    const uint32_t n = nBase + column;
                    const uint32_t pos = row * kGateUp + n;
                    MicroAPI::RegTensor<float> sum;
                    MicroAPI::DataCopy(sum, accumulated + pos);
                    for (uint16_t sub = 0U; sub < kSubPerCube; ++sub) {
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> value, scale;
                        MicroAPI::DataCopy(dot, dots + sub * subStride + row * kTileN + column);
                        MicroAPI::DataCopy(scale, scales + sub * kGateUp + n);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scale, all);
                        MicroAPI::Add(sum, sum, value, all);
                    }
                    MicroAPI::DataCopy(accumulated + pos, sum, all);
                }
            }
        }
    }
}

__aicore__ inline void Finish(LocalTensor<half> gateAndUp, LocalTensor<float> sums, LocalTensor<float> tokenScales,
                              uint32_t batch)
{
    auto* output = reinterpret_cast<__ubuf__ half*>(gateAndUp.GetPhyAddr());
    auto* source = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    constexpr uint16_t lanes = 64;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0; row < rows; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row);
            for (uint16_t projection = 0; projection < 2; ++projection) {
                for (uint16_t column = 0; column < kHidden; column += lanes) {
                    MicroAPI::RegTensor<float> value;
                    MicroAPI::RegTensor<half> halfValue;
                    MicroAPI::DataCopy(value, source + row * kGateUp + projection * kHidden + column);
                    MicroAPI::Mul(value, value, token, all);
                    MicroAPI::Cast<half, float, kToHalf>(halfValue, value, all);
                    MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                        output + (projection * kBatch + row) * kHidden + column, halfValue, all);
                }
            }
        }
    }
}

__aicore__ inline void Produce(GlobalTensor<int8_t> activation, GlobalTensor<int8_t> packed,
                               GlobalTensor<float> factors, LocalTensor<float> tokenScale, LocalTensor<int8_t> a1,
                               LocalTensor<int8_t> a1Cube, LocalTensor<int8_t> a2, LocalTensor<int8_t> b1,
                               LocalTensor<int8_t> b2, LocalTensor<int32_t> c, LocalTensor<int32_t> scratch,
                               LocalTensor<int32_t> tempUb, uint32_t row, uint32_t expert, uint32_t batch,
                               LocalTensor<int8_t>& codes, LocalTensor<float>& scales, GlobalTensor<int8_t> downPacked,
                               GlobalTensor<float> downFactors)
{
    using namespace AscendC;
    constexpr uint32_t partialElements = kTileElements;
    constexpr uint32_t scaleChunkElements = kScaleChunkGroups * kGateUp;
    auto dotSlot0 = scratch;
    auto floats = scratch.ReinterpretCast<float>();
    auto groupScales = floats[partialElements];
    auto dotSlot1 = scratch[partialElements + scaleChunkElements];
    auto sums = floats[partialElements + 2 * scaleChunkElements];
    auto gate = groupScales.ReinterpretCast<half>();
    auto up = gate[kBatch * kHidden];
    auto reductionScratch = groupScales[kBatch * kGateUp];
    const uint32_t mFix = batch * kSubPerCube;

    Nd2NzParams convert{};
    convert.ndNum = 1;
    convert.nValue = static_cast<uint16_t>(batch);
    convert.dValue = kInput;
    convert.srcDValue = kInput;
    convert.dstNzC0Stride = kCubeM;
    convert.dstNzNStride = 1;

    DataCopy(a1, activation[uint64_t(row) * kInput], convert);
    g32::SyncPipe<PIPE_MTE2, PIPE_MTE1>();

    const uint64_t first = uint64_t(expert) * kCubeBlocks;
    for (uint32_t slot = 0; slot < g32::kDepth; ++slot) {
        g32::Queue<kGateUp>(b1, packed, factors, slot, first + slot);
    }
    constexpr uint32_t kNumTiles = kGateUp / kTileN;
    for (uint32_t g128 = 0; g128 < kCubeBlocks; ++g128) {
        const uint32_t slot = g128 % g32::kDepth;
        auto weightCube = b1[slot * g32::kSlotBytes];
        auto scaleRows = weightCube[kWeightCube].ReinterpretCast<float>();
        g32::WaitEv12<PIPE_MTE2, PIPE_MTE1>(slot);
        DataCopy(groupScales, scaleRows, scaleChunkElements);
        g32::SyncPipe<PIPE_MTE1, PIPE_V>();
        g32::PackSubgroups(a2, a1Cube, a1, tempUb, g128, batch);
        g32::SyncPipe<PIPE_V, PIPE_FIX>();

        LoadTile(b2, weightCube, 0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
        for (uint32_t tile = 0; tile < kNumTiles; ++tile) {
            const uint32_t tSlot = tile & 1U;
            auto bCur = (tSlot == 0U) ? b2 : b2[kWeightTile];
            auto cCur = (tSlot == 0U) ? c : c[kDotTile];
            auto dCur = (tSlot == 0U) ? dotSlot0 : dotSlot1;
            if (tile >= 2U) {
                g32::WaitEv45<PIPE_FIX, PIPE_M>(tSlot);
            }
            if (tSlot == 0U) {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
            } else {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
            }
            mad_s8s4(
                reinterpret_cast<__cc__ int32_t*>(cCur.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2.GetPhyAddr()),
                reinterpret_cast<__cb__ void*>(bCur.GetPhyAddr()), 0, kCubeM, kCubeK, kTileN, 0, false, false, true);
            g32::SetEv45<PIPE_M, PIPE_FIX>(tSlot);
            if (tSlot == 0U) {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
            } else {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
            }

            if (tile + 1U < kNumTiles) {
                const uint32_t nxt = (tile + 1U) & 1U;
                auto bNxt = (nxt == 0U) ? b2 : b2[kWeightTile];
                if (tile >= 1U) {
                    if (nxt == 0U) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                    } else {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
                    }
                }
                LoadTile(bNxt, weightCube, (tile + 1U) * kTileN);
                if (nxt == 0U) {
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
                } else {
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
                }
            }

            if (tile >= 2U) {
                g32::WaitEv45<PIPE_V, PIPE_FIX>(tSlot);
            }
            g32::WaitEv45<PIPE_M, PIPE_FIX>(tSlot);
            g32::CopyL0CToUbI32(dCur, cCur, mFix, kTileN, kCubeM);
            if (tile + 2U < kNumTiles) {
                g32::SetEv45<PIPE_FIX, PIPE_M>(tSlot);
            }
            g32::SetEv45<PIPE_FIX, PIPE_V>(tSlot);

            if (tile > 0U) {
                const uint32_t prev = tile - 1U;
                const uint32_t pSlot = prev & 1U;
                auto dPrev = (pSlot == 0U) ? dotSlot0 : dotSlot1;
                g32::WaitEv45<PIPE_FIX, PIPE_V>(pSlot);
                AccumulateTile4Sub(sums, dPrev, groupScales, batch, prev, g128 == 0U);
                if (prev + 2U < kNumTiles) {
                    g32::SetEv45<PIPE_V, PIPE_FIX>(pSlot);
                }
            }
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        g32::WaitEv45<PIPE_FIX, PIPE_V>(1U);
        AccumulateTile4Sub(sums, dotSlot1, groupScales, batch, kNumTiles - 1U, g128 == 0U);
        g32::SyncPipe<PIPE_V, PIPE_MTE1>();
        g32::SyncPipe<PIPE_MTE1, PIPE_MTE2>();
        if (g128 + g32::kDepth < kCubeBlocks) {
            g32::Queue<kGateUp>(b1, packed, factors, slot, first + g128 + g32::kDepth);
        } else {
            const uint64_t next = uint64_t(expert) * down::kCubeBlocks + slot;
            g32::Queue<down::kOutput>(b1, downPacked, downFactors, slot, next);
        }
    }

    PipeBarrier<PIPE_V>();
    Finish(gate, sums, tokenScale, batch);
    PipeBarrier<PIPE_V>();
    QuantizeRows(gate, up, dotSlot0.ReinterpretCast<float>(), sums, reductionScratch, codes, scales, batch);
}
} // namespace gate
