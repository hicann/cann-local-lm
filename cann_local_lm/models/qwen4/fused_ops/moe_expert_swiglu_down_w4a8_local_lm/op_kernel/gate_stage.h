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
constexpr uint16_t kGroupK = 128;
constexpr uint16_t kGroups = kInput / kGroupK;
constexpr uint16_t kSlabK = 256;
constexpr uint16_t kSlabs = kInput / kSlabK;
constexpr uint16_t kSubGroupsPerSlab = kSlabK / kGroupK;
constexpr uint16_t kScaleChunkGroups = 4;
constexpr uint16_t kScaleSlots = 2;
constexpr uint16_t kCubeM = 16;
constexpr uint16_t kBatch = 4;
constexpr uint16_t kMaxRoutedRows = 64;
constexpr uint16_t kFractalK = 64;
constexpr uint16_t kFractalN = 16;
constexpr uint32_t kFractalBytes = kFractalK * kFractalN / 2;
constexpr uint32_t kWeightTile = kGroupK * kTileN / 2;
constexpr uint32_t kWeightGroup = kGroupK * kGateUp / 2;
constexpr uint32_t kWeightSlab = kSlabK * kGateUp / 2;
constexpr uint32_t kDotTile = kCubeM * kTileN;
constexpr uint32_t kTileElements = kBatch * kGateUp;
constexpr uint32_t kFoldSlots = 2;
constexpr uint32_t kScaleBufGroups = kScaleChunkGroups * kScaleSlots;
static_assert(kGroups == 16 && kSlabs == 8 && kSubGroupsPerSlab == 2);
static_assert(kScaleBufGroups == 8 && kWeightSlab == kSubGroupsPerSlab * kWeightGroup);
static_assert(2 * kWeightTile <= 32 * 1024);

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv45(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv45(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv13(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv13(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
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

using gate_dma::PrefetchGroup;
static_assert(kWeightSlab == gate_dma::kWeightGroup && kGateUp * kInput / 2 == gate_dma::kWeightsPerExpert);

__aicore__ inline void LoadTile(LocalTensor<int8_t> tile, LocalTensor<int8_t> group, uint32_t column)
{
    using namespace AscendC;
    LoadData2DParams copy{};
    copy.repeatTimes = kTileN / kFractalN;
    copy.srcStride = 1;
    for (uint32_t part = 0; part < kGroupK / kFractalK; ++part) {
        const auto sourceBlock = part * (kGateUp / kFractalN) + column / kFractalN;
        LoadData(tile[part * kTileN * kFractalK / 2], group[sourceBlock * kFractalBytes], copy);
    }
}

constexpr MicroAPI::CastTrait kDotToFloat = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kHalfToFloat = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                              MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kFloatToInt16 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                               MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kInt16ToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                              MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr MicroAPI::CastTrait kHalfToInt8 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline void Accumulate(LocalTensor<float> sums, LocalTensor<int32_t> partials, LocalTensor<float> factors,
                                  uint32_t batch, uint32_t group)
{
    auto* accumulated = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(partials.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    constexpr uint16_t lanes = 64;
    if (group == 0U) {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t tile = 0; tile < kGateUp / kTileN; ++tile) {
                for (uint16_t row = 0; row < rows; ++row) {
                    for (uint16_t column = 0; column < kTileN; column += lanes) {
                        const auto n = tile * kTileN + column;
                        const auto position = row * kGateUp + n;
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> value, scale;
                        MicroAPI::DataCopy(dot, dots + (tile * rows + row) * kTileN + column);
                        MicroAPI::DataCopy(scale, scales + n);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scale, all);
                        MicroAPI::DataCopy(accumulated + position, value, all);
                    }
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t tile = 0; tile < kGateUp / kTileN; ++tile) {
                for (uint16_t row = 0; row < rows; ++row) {
                    for (uint16_t column = 0; column < kTileN; column += lanes) {
                        const auto n = tile * kTileN + column;
                        const auto position = row * kGateUp + n;
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> sum, value, scale;
                        MicroAPI::DataCopy(dot, dots + (tile * rows + row) * kTileN + column);
                        MicroAPI::DataCopy(scale, scales + n);
                        MicroAPI::DataCopy(sum, accumulated + position);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scale, all);
                        MicroAPI::Add(sum, sum, value, all);
                        MicroAPI::DataCopy(accumulated + position, sum, all);
                    }
                }
            }
        }
    }
}

__aicore__ inline void FoldIssuedGroup(LocalTensor<float> sums, LocalTensor<int32_t> dotSlot, LocalTensor<float> scales,
                                       uint32_t batch, uint32_t group)
{
    const uint32_t slot = group & 1U;
    const uint32_t scaleSlot = (group / kScaleChunkGroups) & 1U;
    const uint32_t localGroup = group % kScaleChunkGroups;
    WaitEv45<PIPE_FIX, PIPE_V>(slot);
    if (localGroup == 0U) {
        WaitEv13<PIPE_MTE2, PIPE_V>(scaleSlot);
    }
    Accumulate(sums, dotSlot, scales[(scaleSlot * kScaleChunkGroups + localGroup) * kGateUp], batch, group);
    if (localGroup == kScaleChunkGroups - 1U && group + kScaleBufGroups < kGroups) {
        SetEv13<PIPE_V, PIPE_MTE2>(scaleSlot);
    }
    if (group + kFoldSlots < kGroups) {
        SetEv45<PIPE_V, PIPE_FIX>(slot);
    }
}

__simd_vf__ inline void FinishAndQuantizeRowsVF(__ubuf__ float* srcSums, __ubuf__ float* tokens, __ubuf__ float* tmpF32,
                                                __ubuf__ half* tmpHalf, __ubuf__ int8_t* dstCodes,
                                                __ubuf__ float* dstScales, uint16_t rows)
{
    constexpr uint16_t lanes = 64;
    constexpr uint16_t halfLanes = 128;
    auto all = MicroAPI::CreateMask<float>();
    auto first = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
    auto allHalf = MicroAPI::CreateMask<half>();
    MicroAPI::RegTensor<float> ones;
    MicroAPI::Duplicate(ones, 1.0f, all);

    for (uint16_t row = 0; row < rows; ++row) {
        MicroAPI::RegTensor<float> token, maxVec, reduced, stepVec;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row);
        MicroAPI::Duplicate(maxVec, 0.0f, all);
        const uint32_t sumRowOff = static_cast<uint32_t>(row) * kGateUp;
        const uint32_t hiddenRowOff = static_cast<uint32_t>(row) * kHidden;

        for (uint16_t col = 0; col < kHidden; col += lanes) {
            MicroAPI::RegTensor<float> gF, uF, sF, expF, sigF, prodF, absF;
            MicroAPI::RegTensor<half> tmpH;
            MicroAPI::DataCopy(gF, srcSums + sumRowOff + col);
            MicroAPI::DataCopy(uF, srcSums + sumRowOff + kHidden + col);
            MicroAPI::Mul(gF, gF, token, all);
            MicroAPI::Mul(uF, uF, token, all);
            // Round gate and up to FP16 (exact Finish rounding).
            MicroAPI::Cast<half, float, kToHalf>(tmpH, gF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(gF, tmpH, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, uF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(uF, tmpH, all);
            // FP32 Sigmoid -> FP16 round #1.
            MicroAPI::Muls(sF, gF, -1.0f, all);
            MicroAPI::Exp(expF, sF, all);
            MicroAPI::Adds(expF, expF, 1.0f, all);
            MicroAPI::Div(sigF, ones, expF, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, sigF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(sigF, tmpH, all);
            // Exact FP16 SiLU & gate*up (exact 22b product in FP32 -> FP16 round #2 & #3).
            MicroAPI::Mul(gF, gF, sigF, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, gF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(gF, tmpH, all);
            MicroAPI::Mul(prodF, gF, uF, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, prodF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(prodF, tmpH, all);
            MicroAPI::DataCopy(tmpF32 + hiddenRowOff + col, prodF, all);
            MicroAPI::Abs(absF, prodF, all);
            MicroAPI::Max(maxVec, maxVec, absF, all);
        }

        MicroAPI::ReduceMax(reduced, maxVec, all);
        MicroAPI::Muls(reduced, reduced, 1.0f / 127.0f, first);
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dstScales + static_cast<uint32_t>(row) * 8U, reduced, first);
        MicroAPI::Duplicate(stepVec, reduced, all);
        MicroAPI::Maxs(stepVec, stepVec, 1e-30f, all);
        MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();

        for (uint16_t col = 0; col < kHidden; col += lanes) {
            MicroAPI::RegTensor<float> val;
            MicroAPI::RegTensor<int16_t> i16;
            MicroAPI::RegTensor<half> h16;
            MicroAPI::DataCopy(val, tmpF32 + hiddenRowOff + col);
            MicroAPI::Div(val, val, stepVec, all);
            MicroAPI::Cast<int16_t, float, kFloatToInt16>(i16, val, all);
            MicroAPI::Cast<half, int16_t, kInt16ToHalf>(h16, i16, all);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(tmpHalf + hiddenRowOff + col, h16, all);
        }

        MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();

        for (uint16_t col = 0; col < kHidden; col += halfLanes) {
            MicroAPI::RegTensor<half> h128;
            MicroAPI::RegTensor<int8_t> c128;
            MicroAPI::DataCopy(h128, tmpHalf + hiddenRowOff + col);
            MicroAPI::Cast<int8_t, half, kHalfToInt8>(c128, h128, allHalf);
            MicroAPI::DataCopy<int8_t, MicroAPI::StoreDist::DIST_PACK_B16>(dstCodes + hiddenRowOff + col, c128,
                                                                           allHalf);
        }
    }
}

// Single-VF fused Finish + SwiGLU (exact 3x FP16 roundings) + per-row dynamic INT8 quantizer.
// Writes quantized INT8 rows to scratch[3072..3583] and 32B-strided row scales directly to scaledOut,
// eliminating 17 PipeBarrier<PIPE_V> walls and CopyScales per expert while keeping bit-exact math.
__aicore__ inline void FinishAndQuantizeRows(LocalTensor<float> sums, LocalTensor<float> tokenScales,
                                             LocalTensor<float> scratchBase, LocalTensor<float> scaledOut,
                                             LocalTensor<int8_t>& codesOut, uint32_t batch)
{
    constexpr uint32_t kScratchF32Elems = kBatch * kHidden;                       // 2048 floats (8 KiB)
    constexpr uint32_t kScratchHalfF32Off = kScratchF32Elems;                     // [2048..3071] (4 KiB)
    constexpr uint32_t kCodesF32Off = kScratchHalfF32Off + kBatch * kHidden / 2U; // [3072..3583] (2 KiB)
    static_assert((kCodesF32Off + kBatch * kHidden / 4U) <= kTileElements);

    auto scratchF32 = scratchBase;
    auto scratchHalf = scratchBase[kScratchHalfF32Off].ReinterpretCast<half>();
    auto quantized = scratchBase[kCodesF32Off].ReinterpretCast<int8_t>();

    auto* srcSums = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    auto* tmpF32 = reinterpret_cast<__ubuf__ float*>(scratchF32.GetPhyAddr());
    auto* tmpHalf = reinterpret_cast<__ubuf__ half*>(scratchHalf.GetPhyAddr());
    auto* dstCodes = reinterpret_cast<__ubuf__ int8_t*>(quantized.GetPhyAddr());
    auto* dstScales = reinterpret_cast<__ubuf__ float*>(scaledOut.GetPhyAddr());

    AscendC::VF_CALL<FinishAndQuantizeRowsVF>(srcSums, tokens, tmpF32, tmpHalf, dstCodes, dstScales,
                                              static_cast<uint16_t>(batch));
    codesOut = quantized;
}

__aicore__ inline void Produce(GlobalTensor<int8_t> activation, GlobalTensor<int8_t> packed,
                               GlobalTensor<float> factors, LocalTensor<float> tokenScale, LocalTensor<int8_t> a1,
                               LocalTensor<int8_t> a2, LocalTensor<int8_t> b1, LocalTensor<int8_t> b2,
                               LocalTensor<int32_t> c, LocalTensor<int32_t> scratch, uint32_t row, uint32_t expert,
                               uint32_t batch, LocalTensor<int8_t>& codes, LocalTensor<float> scaledOut,
                               GlobalTensor<int8_t> downWeights, LocalTensor<int8_t> downBank,
                               GlobalTensor<float> downFactors, LocalTensor<int32_t> downScratch, bool prefetched,
                               bool firstSlabsReady, uint32_t nextExpert, bool hasNext)
{
    using namespace AscendC;
    constexpr uint32_t partialElements = kTileElements;
    constexpr uint32_t scaleChunkElements = kScaleChunkGroups * kGateUp;
    constexpr uint32_t groupElements = kScaleBufGroups * kGateUp;
    auto floats = scratch.ReinterpretCast<float>();
    auto groupScales = floats[partialElements];
    auto sums = groupScales[groupElements];
    const uint32_t tileSize = batch * kTileN;
    Nd2NzParams convert{};
    convert.ndNum = 1;
    convert.dValue = kInput;
    convert.srcDValue = kInput;
    convert.dstNzC0Stride = kCubeM;
    convert.dstNzNStride = 1;
    LoadData2DParams loadA{};
    loadA.repeatTimes = kInput / 32;
    loadA.srcStride = 1;
    convert.nValue = static_cast<uint16_t>(batch);

    SyncPipe<PIPE_V, PIPE_FIX>();

    const auto base = uint64_t(expert) * kGateUp * kInput / 2;
    const auto factorBase = uint64_t(expert) * kGroups * kGateUp;
    if (!prefetched && !firstSlabsReady) {
        DataCopy(a1, activation[uint64_t(row) * kInput], convert);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        gate_dma::PrefetchFirst(b1, packed, expert);
        DataCopy(groupScales, factors[factorBase], scaleChunkElements);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    LoadData(a2, a1, loadA);
    SyncPipe<PIPE_MTE1, PIPE_M>();
    for (uint32_t group = 0; group < kGroups; ++group) {
        const uint32_t slab = group >> 1;
        const uint32_t sub = group & 1U;
        const uint32_t foldSlot = group & 1U;
        const uint32_t b1Slot = slab < 6U ? slab : (slab - 6U);
        auto weightGroup = b1[b1Slot * kWeightSlab + sub * kWeightGroup];
        auto dotGroup = (foldSlot == 0U) ? scratch : downScratch;

        if (group == 0U) {
            if (!prefetched) {
                PrefetchGroup(b1[2 * kWeightSlab], packed, base + 2 * kWeightSlab);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                PrefetchGroup(b1[3 * kWeightSlab], packed, base + 3 * kWeightSlab);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            } else {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            }
            DataCopy(groupScales[scaleChunkElements], factors[factorBase + scaleChunkElements], scaleChunkElements);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        } else if (group == 2U) {
            if (!prefetched) {
                PrefetchGroup(b1[4 * kWeightSlab], packed, base + 4 * kWeightSlab);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                PrefetchGroup(b1[5 * kWeightSlab], packed, base + 5 * kWeightSlab);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            }
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            PrefetchGroup(b1[0 * kWeightSlab], packed, base + 6 * kWeightSlab);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        } else if (group == 4U) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            PrefetchGroup(b1[1 * kWeightSlab], packed, base + 7 * kWeightSlab);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        } else if (group == 5U) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            DataCopy(groupScales, factors[factorBase + static_cast<uint64_t>(2) * scaleChunkElements],
                     scaleChunkElements);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        } else if (group == 8U) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            down::ReadSlab(downBank, downWeights, expert, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            auto downFactorsUb = downScratch[down::kColumnPanels * down::kGroups * 4 * down::kTileN]
                                     .ReinterpretCast<float>();
            DataCopy(downFactorsUb, downFactors[uint64_t(expert) * down::kGroups * down::kOutput], 2 * down::kOutput);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        } else if (group == 9U) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            DataCopy(groupScales[scaleChunkElements],
                     factors[factorBase + static_cast<uint64_t>(3) * scaleChunkElements], scaleChunkElements);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        } else if (group == 12U) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            down::ReadSlab(downBank[down::kSlabBytes], downWeights, expert, 1);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            auto downFactorsUb = downScratch[down::kColumnPanels * down::kGroups * 4 * down::kTileN]
                                     .ReinterpretCast<float>();
            DataCopy(downFactorsUb[2 * down::kOutput],
                     downFactors[uint64_t(expert) * down::kGroups * down::kOutput + 2 * down::kOutput],
                     2 * down::kOutput);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        if (sub == 0U) {
            if (slab == 0U || slab == 6U) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            } else if (slab == 1U || slab == 7U) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            } else if (slab == 2U) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            } else if (slab == 3U) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            } else if (slab == 4U) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            } else {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            }
        }

        if (group != 0U) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        }
        LoadTile(b2, weightGroup, 0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        if (group != 0U) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
        LoadTile(b2[kWeightTile], weightGroup, kTileN);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

        const auto a2GroupAddr = a2.GetPhyAddr() + group * kGroupK * kCubeM;

        if (group != 0U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2GroupAddr),
                 reinterpret_cast<__cb__ void*>(b2.GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

        if (group != 0U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[kDotTile].GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(a2GroupAddr),
                 reinterpret_cast<__cb__ void*>(b2[kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false,
                 false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        LoadTile(b2, weightGroup, 2 * kTileN);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        if (group >= kFoldSlots) {
            WaitEv45<PIPE_V, PIPE_FIX>(foldSlot);
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        CopyL0CToUbI32(dotGroup[0], c, batch);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2GroupAddr),
                 reinterpret_cast<__cb__ void*>(b2.GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        LoadTile(b2[kWeightTile], weightGroup, 3 * kTileN);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        if (sub == 1U) {
            if (slab == 0U || slab == 1U || slab == 3U || slab == 5U) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            } else if (slab == 7U && hasNext) {
                SyncPipe<PIPE_MTE1, PIPE_MTE2>();
                gate_dma::PrefetchFirst(b1, packed, nextExpert);
            }
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        CopyL0CToUbI32(dotGroup[tileSize], c[kDotTile], batch);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[kDotTile].GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(a2GroupAddr),
                 reinterpret_cast<__cb__ void*>(b2[kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false,
                 false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        CopyL0CToUbI32(dotGroup[2 * tileSize], c, batch);
        if (group + 1U < kGroups) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        CopyL0CToUbI32(dotGroup[3 * tileSize], c[kDotTile], batch);
        if (group + 1U < kGroups) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }

        SetEv45<PIPE_FIX, PIPE_V>(foldSlot);
        if (group != 0U) {
            auto prevDots = (foldSlot == 0U) ? downScratch : scratch;
            FoldIssuedGroup(sums, prevDots, groupScales, batch, group - 1U);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    FoldIssuedGroup(sums, downScratch, groupScales, batch, kGroups - 1U);
    PipeBarrier<PIPE_V>();
    FinishAndQuantizeRows(sums, tokenScale, floats, scaledOut, codes, batch);
}
} // namespace gate
