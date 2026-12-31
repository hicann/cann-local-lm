// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Fused narrow-decode (rows = 1..4) Qwen4 MoE Prologue:
 *   DynamicQuantLocalLM + MoeRouterDispatchDecodeLocalLM + SwigluFfnFp16DecodeLocalLM -> 1 launch.
 *
 * Zero extra weight bytes (consumes exact prefill/decode shared ND router/shared-gate and NZ shared FFN weights):
 * - L0A-resident x (64 KiB) loaded ONCE in prologue and reused across Router+SharedGate AND Shared Gate+Up.
 * - On-chip UB dynamic INT8 quantization overlapped with initial 6-slot L1 ring priming.
 * - Continuous 6-slot L1 ring (408 KiB) streams Router -> Shared Gate/Up -> Shared Down with zero drain gap.
 * - Double-buffered L0B (2 x 18 KiB = 36 KiB <= 64 KiB FP16) across all 3 Cube stages.
 * - 16/32 KiB L0C slot spacing + explicit PIPE_FIX->PIPE_M guards (mFrac == 16 <= 32, prevents AIC_ERROR 0x40000).
 * - Zero TPipe/TBuf, zero GetBlockNum(), compile-time literal EVENT_IDs (0 regWAIT / 0 regSET / 0 BAR_ALL).
 */
#include "moe_router_dispatch_shared_decode_tiling.h"
#include "qwen4_a8_quant.h"
#include "qwen4_expert_ranges.h"
#include "qwen4_hc_common.h"
#include "qwen4_hc_projection_cube.h"

namespace {
using namespace AscendC;
using namespace qwen4_moe_router_shared_decode;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kLanes = qwen4_hc::kLanes;
constexpr uint32_t kMaxRoutes = kMaxRows * kTopK;
constexpr uint32_t kTotalCols = kExperts + kSharedCols; // 272
constexpr uint32_t kCols0 = 128U;
constexpr uint32_t kCols1 = 128U + kSharedCols; // 144

// Stage 1 (Router + SharedGate): 16 K-tiles of 128, sub-stepped at k=64 in double-buffered L0B.
constexpr uint32_t kRouterTileK = 128U;
constexpr uint32_t kRouterSubK = 64U;
constexpr uint32_t kRouterKTiles = kHidden / kRouterTileK; // 16

// Stage 2 (Shared Gate + Up): 32 K-tiles of 64 x {gate, up} = 64 blocks of 64 KiB.
constexpr uint32_t kTileK1 = 64U;
constexpr uint32_t kKTiles1 = kHidden / kTileK1;  // 32
constexpr uint32_t kStage2Blocks = kKTiles1 * 2U; // 64
constexpr uint32_t kSubN1 = 128U;
constexpr uint32_t kSubN1Count = kInter / kSubN1; // 4
constexpr uint32_t kSharedBlockElems = 32768U;    // 64 KiB in halfs

// Stage 3 (Shared Down): 32 K-tiles of 16 x 2048 = 32 blocks of 64 KiB.
constexpr uint32_t kTileK3 = 16U;
constexpr uint32_t kKTiles3 = kInter / kTileK3; // 32
constexpr uint32_t kSubN3 = 512U;
constexpr uint32_t kSubN3Count = kHidden / kSubN3; // 4

// 6-slot L1 ring (each slot = 68 KiB = 128 * 272 halfs; holds both 68 KiB router tiles & 64 KiB shared tiles).
constexpr uint32_t kRingSlots = 6U;
constexpr uint32_t kB1SlotElems = kRouterTileK * kTotalCols;                    // 34,816 halfs = 69,632 B
constexpr uint32_t kStage2SlotBase = (kRouterKTiles - kRingSlots) % kRingSlots; // 4
constexpr uint32_t kStage3SlotBase = (kStage2SlotBase + kStage2Blocks - kRingSlots) % kRingSlots; // 2

// Static L1 layout (496 KiB <= 1024 KiB):
constexpr uint32_t kOffL1A1X = 0U;
constexpr uint32_t kOffL1B1Ring = kFractal * kHidden * sizeof(half);                    // 64 KiB
constexpr uint32_t kOffL1Fix = kOffL1B1Ring + kRingSlots * kB1SlotElems * sizeof(half); // 472 KiB
constexpr uint32_t kOffL1A1Mid = kOffL1Fix + 8192U;                                     // 480 KiB
constexpr uint32_t kL1TotalBytes = kOffL1A1Mid + kFractal * kInter * sizeof(half);      // 496 KiB
static_assert(kL1TotalBytes <= 1024U * 1024U, "L1 exceeds 1024 KiB");

// Static L0A (64 KiB), L0B (36 KiB <= 64 KiB FP16), L0C (128 KiB, 16/32 KiB slot spacing):
constexpr uint32_t kL0AElems = kFractal * kHidden;       // 64 KiB
constexpr uint32_t kL0BSlotElems = kRouterSubK * kCols1; // 9,216 halfs = 18 KiB (512B-aligned)
constexpr uint32_t kL0CElems = 65536U;                   // 128 KiB in halfs
constexpr uint32_t kL0CSlot16kElems = 8192U;             // 16 KiB slot spacing (for N=128/144)
constexpr uint32_t kL0CSlot32kElems = 16384U;            // 32 KiB slot spacing (for N=512)
static_assert(kL0AElems * sizeof(half) <= 64U * 1024U, "L0A exceeds 64 KiB");
static_assert(2U * kL0BSlotElems * sizeof(half) <= 64U * 1024U, "L0B exceeds 64 KiB");
static_assert(8U * kL0CSlot16kElems * sizeof(half) <= 128U * 1024U, "L0C stage2 exceeds 128 KiB");
static_assert(4U * kL0CSlot32kElems * sizeof(half) <= 128U * 1024U, "L0C stage3 exceeds 128 KiB");

// Static UB layout (93.25 KiB <= 128 KiB, all 256B-aligned, zero aliasing hazards):
constexpr uint32_t kOffUbX = 0U;              // 16,384 B (4 * 2048 half)
constexpr uint32_t kOffUbQHalf = 16384U;      //  4,096 B (2048 half)
constexpr uint32_t kOffUbXInt8 = 20480U;      //  8,192 B (4 * 2048 int8)
constexpr uint32_t kOffUbScaleIn = 28672U;    //    256 B (4 * 8 float, 32B-aligned/row)
constexpr uint32_t kOffUbFix0 = 28928U;       //  1,024 B (4 * 128 half)
constexpr uint32_t kOffUbFix1 = 29952U;       //  1,280 B (4 * 144 + 64 half)
constexpr uint32_t kOffUbLogitsFp32 = 31232U; //  1,024 B (256 float)
constexpr uint32_t kOffUbBestAll = 32256U;    //  1,024 B (4 * 64 float)
constexpr uint32_t kOffUbScoresAll = 34304U;  //  1,024 B (4 * 64 float)
constexpr uint32_t kOffUbProbAll = 35328U;    //    512 B (4 * 64 half)
constexpr uint32_t kOffUbIdsAll = 35840U;     //  1,024 B (4 * 64 int32)
constexpr uint32_t kOffUbFiniteFlag = 36864U; //    256 B (4 * 64 uint8)
constexpr uint32_t kOffUbSharedOut = 37120U;  //    256 B (4 * 16 half)
constexpr uint32_t kOffUbHist = 37376U;       //  1,024 B (256 u32)
constexpr uint32_t kOffUbNext = 38400U;       //  1,024 B (256 u32)
#ifdef QWEN4_ONCHIP_MOE
constexpr uint32_t kOffUbCountOut = 126 * 1024;
#else
constexpr uint32_t kOffUbCountOut = 39424U; //  2,048 B (512 u32)
#endif
constexpr uint32_t kOffUbRowOut = 41728U; //    256 B (32 u32)
#ifdef QWEN4_ONCHIP_MOE
constexpr uint32_t kOffUbScaleOut = 124 * 1024;
#else
constexpr uint32_t kOffUbScaleOut = 41984U; //    256 B (32 float)
#endif
constexpr uint32_t kOffUbGate = 42240U;                                           //  4,096 B (4 * 512 half)
constexpr uint32_t kOffUbUp = 46336U;                                             //  4,096 B (4 * 512 half)
constexpr uint32_t kOffUbMid = 50432U;                                            //  4,096 B (4 * 512 half)
constexpr uint32_t kOffUbMidNz = 54528U;                                          // 16,384 B (16 * 512 half)
constexpr uint32_t kOffUbG32 = 70912U;                                            //  8,192 B (4 * 512 float)
constexpr uint32_t kOffUbU32 = 79104U;                                            //  8,192 B (4 * 512 float)
constexpr uint32_t kOffUbTmp = 87296U;                                            //  8,192 B (4 * 512 float)
constexpr uint32_t kUbTotalBytes = kOffUbTmp + kMaxRows * kInter * sizeof(float); // 95,488 B
static_assert(kUbTotalBytes <= 128U * 1024U, "UB exceeds 128 KiB");

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetRingEv(uint32_t ring)
{
    if (ring == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (ring == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (ring == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else if (ring == 3U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else if (ring == 4U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitRingEv(uint32_t ring)
{
    if (ring == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (ring == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (ring == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else if (ring == 3U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else if (ring == 4U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetPingEv(uint32_t ping)
{
    if (ping == 0U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitPingEv(uint32_t ping)
{
    if (ping == 0U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void FenceEv6()
{
    set_flag(Src, Dst, EVENT_ID6);
    wait_flag(Src, Dst, EVENT_ID6);
}

__aicore__ inline void DrainB2Ping(bool (&b2Busy)[2])
{
    if (b2Busy[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        b2Busy[0] = false;
    }
    if (b2Busy[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        b2Busy[1] = false;
    }
}

#include "qwen4_router_top8.inc"
// Single non-templated Cast + Finite check + Top-8 register rank (avoids 2x .text duplication).
__attribute__((noinline)) __aicore__ void CastCheckRankRow(__ubuf__ half* fix0Row, __ubuf__ half* fix1Row,
                                                           __ubuf__ float* valuesOut, __ubuf__ int32_t* indicesOut,
                                                           __ubuf__ uint8_t* flagOut)
{
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<float>();
        Reg::RegTensor<float> values[kExperts / kLanes];
        Reg::RegTensor<int32_t> indices[kExperts / kLanes];

        qwen4_hc::Load(values[0], fix0Row, all);
        qwen4_hc::Load(values[1], fix0Row + kLanes, all);
        qwen4_hc::Load(values[2], fix1Row, all);
        qwen4_hc::Load(values[3], fix1Row + kLanes, all);

        Reg::RegTensor<float> absVal;
        Reg::MaskReg nonFinite;
        Reg::MaskReg isInf;
        Reg::MaskReg isNan;
        Reg::Abs(absVal, values[0], all);
        Reg::Compares<float, CMPMODE::GT>(nonFinite, absVal, 65504.0f, all);
        Reg::Compare<float, CMPMODE::NE>(isNan, values[0], values[0], all);
        Reg::Or(nonFinite, nonFinite, isNan, all);
#pragma unroll
        for (uint16_t part = 1U; part < kExperts / kLanes; ++part) {
            Reg::Abs(absVal, values[part], all);
            Reg::Compares<float, CMPMODE::GT>(isInf, absVal, 65504.0f, all);
            Reg::Compare<float, CMPMODE::NE>(isNan, values[part], values[part], all);
            Reg::Or(nonFinite, nonFinite, isInf, all);
            Reg::Or(nonFinite, nonFinite, isNan, all);
        }
        Reg::StoreAlign<uint8_t>(flagOut, nonFinite);

        Reg::RegTensor<float> floor;
        Reg::RegTensor<int32_t> invalid;
        Reg::Duplicate(floor, -__builtin_inff(), all);
        Reg::Duplicate(invalid, static_cast<int32_t>(kExperts), all);
        Reg::Arange(indices[0], int32_t{0});
#pragma unroll
        for (uint16_t part = 1U; part < kExperts / kLanes; ++part) {
            Reg::Adds(indices[part], indices[0], static_cast<int32_t>(part * kLanes), all);
        }

        Reg::UnalignReg packedValues;
        Reg::UnalignReg packedIndices;
        for (uint16_t rank = 0U; rank < kTopK; ++rank) {
            Reg::RegTensor<float> columnMax = values[0];
            Reg::RegTensor<int32_t> columnIndex = indices[0];
            Reg::MaskReg better;
#pragma unroll
            for (uint16_t part = 1U; part < kExperts / kLanes; ++part) {
                Reg::Compare<float, CMPMODE::GT>(better, values[part], columnMax, all);
                Reg::Select(columnMax, values[part], columnMax, better);
                Reg::Select(columnIndex, indices[part], columnIndex, better);
            }
            Reg::RegTensor<float> maximum;
            Reg::ReduceMax(maximum, columnMax, all);
            Reg::DataCopyUnAlign(valuesOut, maximum, packedValues, 1);
            Reg::Duplicate(maximum, maximum, all);
            Reg::Compare<float, CMPMODE::EQ>(better, columnMax, maximum, all);
            Reg::Select(columnIndex, columnIndex, invalid, better);
            Reg::RegTensor<int32_t> winner;
            Reg::ReduceMin(winner, columnIndex, all);
            Reg::DataCopyUnAlign(indicesOut, winner, packedIndices, 1);
            Reg::Duplicate(winner, winner, all);
#pragma unroll
            for (uint16_t part = 0U; part < kExperts / kLanes; ++part) {
                Reg::Compare<int32_t, CMPMODE::EQ>(better, indices[part], winner, all);
                Reg::Select(values[part], floor, values[part], better);
            }
        }
        Reg::DataCopyUnAlignPost(valuesOut, packedValues, 0);
        Reg::DataCopyUnAlignPost(indicesOut, packedIndices, 0);
    }
}

__aicore__ inline void SharedSigmoidRow(__ubuf__ half* fix1Row, __ubuf__ half* sharedDst)
{
    __VEC_SCOPE__
    {
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> logit;
        V::RegTensor<float> probability;
        qwen4_hc::Load(logit, fix1Row + 128U, first);
        qwen4_hc::Sigmoid(probability, logit, first);
        qwen4_hc::Store(sharedDst, probability, first);
    }
}

__aicore__ inline void ZeroCountOutVec(__ubuf__ uint32_t* dst)
{
    __VEC_SCOPE__
    {
        auto all = Reg::CreateMask<int32_t>();
        Reg::RegTensor<int32_t> zero;
        Reg::Duplicate(zero, int32_t{0}, all);
#pragma unroll
        for (uint16_t p = 0U; p < (kExperts * 2U) / kLanes; ++p) {
            Reg::StoreAlign(reinterpret_cast<__ubuf__ int32_t*>(dst + p * kLanes), zero, all);
        }
    }
}
} // namespace

#ifdef QWEN4_ONCHIP_MOE
__aicore__ inline void RouteAndShare(GM_ADDR xAddr, GM_ADDR routerWeightAddr, GM_ADDR sharedGateWeightAddr,
                                     GM_ADDR gateWeightAddr, GM_ADDR upWeightAddr, GM_ADDR downWeightAddr,
                                     uint32_t rows, LocalTensor<int8_t> firstGate, GlobalTensor<int8_t> lo,
                                     GlobalTensor<int8_t> hi)
{
    const MoeRouterDispatchSharedDecodeTiling data{rows, 1U};
    const uint32_t routes = rows * kTopK;
    LocalTensor<half> sharedOutGm(TPosition::A1, 936U * 1024, kMaxRows * kHidden);
#else
extern "C" __global__ __aicore__ void moe_router_dispatch_shared_decode_local_lm(
    GM_ADDR xAddr, GM_ADDR routerWeightAddr, GM_ADDR sharedGateWeightAddr, GM_ADDR gateWeightAddr, GM_ADDR upWeightAddr,
    GM_ADDR downWeightAddr, GM_ADDR probAddr, GM_ADDR sharedGateOutAddr, GM_ADDR expandedAddr, GM_ADDR rowIdxAddr,
    GM_ADDR countsAddr, GM_ADDR expandedScaleAddr, GM_ADDR sharedOutAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();
    REGISTER_TILING_DEFAULT(MoeRouterDispatchSharedDecodeTiling);
    GET_TILING_DATA(data, tiling);
    static_cast<void>(workspace);

    const uint32_t rows = data.rows;
    if (rows < 1U || rows > kMaxRows || (xAddr == nullptr) || (routerWeightAddr == nullptr) ||
        (sharedGateWeightAddr == nullptr) || (gateWeightAddr == nullptr) || (upWeightAddr == nullptr) ||
        (downWeightAddr == nullptr) || (probAddr == nullptr) || (sharedGateOutAddr == nullptr) ||
        (expandedAddr == nullptr) || (rowIdxAddr == nullptr) || (countsAddr == nullptr) ||
        (expandedScaleAddr == nullptr) || (sharedOutAddr == nullptr)) {
        return;
    }
    const uint32_t routes = rows * kTopK;
    const uint32_t sgOutStride = data.applySharedSigmoid ? 1U : kSharedCols;

#endif
    auto xGm = qwen4_hc::HalfTensor(xAddr, static_cast<uint64_t>(rows) * kHidden);
    auto routerGm = qwen4_hc::HalfTensor(routerWeightAddr, static_cast<uint64_t>(kHidden) * kExperts);
    auto sharedGateWGm = qwen4_hc::HalfTensor(sharedGateWeightAddr, static_cast<uint64_t>(kHidden) * kSharedCols);
    auto gateGm = qwen4_hc::HalfTensor(gateWeightAddr, static_cast<uint64_t>(kHidden) * kInter);
    auto upGm = qwen4_hc::HalfTensor(upWeightAddr, static_cast<uint64_t>(kHidden) * kInter);
    auto downGm = qwen4_hc::HalfTensor(downWeightAddr, static_cast<uint64_t>(kInter) * kHidden);

#ifndef QWEN4_ONCHIP_MOE
    auto probGm = qwen4_hc::HalfTensor(probAddr, routes);
    auto sharedGateOutGm = qwen4_hc::HalfTensor(sharedGateOutAddr, static_cast<uint64_t>(rows) * sgOutStride);
    auto sharedOutGm = qwen4_hc::HalfTensor(sharedOutAddr, static_cast<uint64_t>(rows) * kHidden);

    GlobalTensor<int8_t> expandedGm;
    GlobalTensor<uint32_t> rowIdxGm;
    GlobalTensor<uint32_t> countsGm;
    GlobalTensor<float> expandedScaleGm;
    expandedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(expandedAddr), static_cast<uint64_t>(routes) * kHidden);
    rowIdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rowIdxAddr), routes);
    countsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(countsAddr), static_cast<uint64_t>(kExperts) * 2U);
    expandedScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expandedScaleAddr), routes);

#endif
    // Static local memory views (0 TPipe / 0 TBuf).
    LocalTensor<half> a1X(TPosition::A1, kOffL1A1X, kFractal * kHidden);
    LocalTensor<half> b1Ring(TPosition::B1, kOffL1B1Ring, kRingSlots * kB1SlotElems);
    LocalTensor<half> fixGateL1(TPosition::A1, kOffL1Fix, kMaxRows * kInter);
    LocalTensor<half> fixUpL1(TPosition::A1, kOffL1Fix + 4096U, kMaxRows * kInter);
    LocalTensor<half> a1Mid(TPosition::A1, kOffL1A1Mid, kFractal * kInter);

    LocalTensor<half> a2(TPosition::A2, 0U, kL0AElems);
    LocalTensor<half> b2Buf(TPosition::B2, 0U, 2U * kL0BSlotElems);
    LocalTensor<half> accL0(TPosition::CO1, 0U, kL0CElems);

    LocalTensor<half> ubX(TPosition::VECCALC, kOffUbX, kMaxRows * kHidden);
    LocalTensor<half> ubQHalf(TPosition::VECCALC, kOffUbQHalf, kHidden);
    LocalTensor<int8_t> ubXInt8(TPosition::VECCALC, kOffUbXInt8, kMaxRows * kHidden);
    LocalTensor<float> ubScaleIn(TPosition::VECCALC, kOffUbScaleIn, kMaxRows * 8U);
    LocalTensor<half> ubFix0(TPosition::VECCALC, kOffUbFix0, kMaxRows * kCols0);
    LocalTensor<half> ubFix1(TPosition::VECCALC, kOffUbFix1, kMaxRows * kCols1 + kLanes);
    LocalTensor<float> ubLogitsFp32(TPosition::VECCALC, kOffUbLogitsFp32, kExperts);
    LocalTensor<float> ubBestAll(TPosition::VECCALC, kOffUbBestAll, kMaxRows * kLanes);
    LocalTensor<float> ubScoresAll(TPosition::VECCALC, kOffUbScoresAll, kMaxRows * kLanes);
    LocalTensor<half> ubProbAll(TPosition::VECCALC, kOffUbProbAll, kMaxRows * kLanes);
    LocalTensor<int32_t> ubIdsAll(TPosition::VECCALC, kOffUbIdsAll, kMaxRows * kLanes);
    LocalTensor<uint8_t> ubFiniteFlag(TPosition::VECCALC, kOffUbFiniteFlag, kMaxRows * 64U);
    LocalTensor<half> ubSharedOut(TPosition::VECCALC, kOffUbSharedOut, kMaxRows * kSharedCols);
    LocalTensor<uint32_t> ubHist(TPosition::VECCALC, kOffUbHist, kExperts);
    LocalTensor<uint32_t> ubNext(TPosition::VECCALC, kOffUbNext, kExperts);
    LocalTensor<uint32_t> ubCountOut(TPosition::VECCALC, kOffUbCountOut, kExperts * 2U);
    LocalTensor<uint32_t> ubRowOut(TPosition::VECCALC, kOffUbRowOut, kMaxRoutes);
    LocalTensor<float> ubScaleOut(TPosition::VECCALC, kOffUbScaleOut, kMaxRoutes);
    LocalTensor<half> ubGate(TPosition::VECCALC, kOffUbGate, kMaxRows * kInter);
    LocalTensor<half> ubUp(TPosition::VECCALC, kOffUbUp, kMaxRows * kInter);
    LocalTensor<half> ubMid(TPosition::VECCALC, kOffUbMid, kMaxRows * kInter);
    LocalTensor<half> ubMidNz(TPosition::VECCALC, kOffUbMidNz, kFractal * kInter);
    LocalTensor<float> ubG32(TPosition::VECCALC, kOffUbG32, kMaxRows * kInter);
    LocalTensor<float> ubU32(TPosition::VECCALC, kOffUbU32, kMaxRows * kInter);
    LocalTensor<float> ubTmp(TPosition::VECCALC, kOffUbTmp, kMaxRows * kInter);

    const auto packX = qwen4_hc::ProjectionPack(static_cast<uint16_t>(rows), kHidden, kHidden, kFractal);
    const auto packRouter = qwen4_hc::ProjectionPack(kRouterTileK, kExperts, kExperts, kRouterTileK);
    const auto packShared = qwen4_hc::ProjectionPack(kRouterTileK, kSharedCols, kSharedCols, kRouterTileK);
    DataCopyParams copy64k{};
    copy64k.blockCount = 64U;
    copy64k.blockLen = 32U;
    copy64k.srcStride = 0U;
    copy64k.dstStride = 0U;

    // =========================================================================
    // Prologue: load x -> a1X & ubX, immediately prime 6-slot router ring on MTE2,
    // zero ubCountOut & ubMidNz on V, load L0A (reused across Stage 1 + Stage 2),
    // and quantize x in UB overlapped behind the 408 KiB router ring prime.
    // =========================================================================
    DataCopy(a1X, xGm[0], packX);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    DataCopy(ubX, xGm[0], rows * kHidden);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    for (uint32_t t = 0U; t < kRingSlots; ++t) {
        auto b1Slot = b1Ring[t * kB1SlotElems];
        DataCopy(b1Slot[0], routerGm[static_cast<uint64_t>(t) * kRouterTileK * kExperts], packRouter);
        DataCopy(b1Slot[kRouterTileK * kExperts], sharedGateWGm[static_cast<uint64_t>(t) * kRouterTileK * kSharedCols],
                 packShared);
        SetRingEv<PIPE_MTE2, PIPE_MTE1>(t);
    }

    ZeroCountOutVec(reinterpret_cast<__ubuf__ uint32_t*>(ubCountOut.GetPhyAddr()));
    Duplicate(ubMidNz, static_cast<half>(0.0f), kFractal * kInter);

    LoadData2DParams loadAX{};
    loadAX.repeatTimes = kHidden / kFractal; // 128
    loadAX.srcStride = 1U;
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    LoadData(a2[0], a1X[0], loadAX);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    for (uint32_t r = 0U; r < rows; ++r) {
        qwen4_a8::QuantizeRow<kHidden>(ubX[r * kHidden], ubQHalf, ubXInt8[r * kHidden], ubScaleIn[r * 8U]);
        PipeBarrier<PIPE_V>();
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);

    // =========================================================================
    // Stage 1: Router [rows, 256] + SharedGate [rows, 16] Cube GEMM
    // Double-buffered L0B (SUB_K=64), tail prefetches Shared Gate/Up blocks 0..5!
    // =========================================================================
    LoadData2dTransposeParams loadB0{};
    loadB0.repeatTimes = kCols0 / kFractal;     // 8
    loadB0.srcStride = kRouterTileK / kFractal; // 8

    LoadData2dTransposeParams loadB1{};
    loadB1.repeatTimes = kCols1 / kFractal;     // 9
    loadB1.srcStride = kRouterTileK / kFractal; // 8

    MmadParams mulR0{};
    mulR0.m = kFractal;
    mulR0.n = kCols0;
    mulR0.k = kRouterSubK;

    MmadParams mulR1{};
    mulR1.m = kFractal;
    mulR1.n = kCols1;
    mulR1.k = kRouterSubK;

    uint32_t b2Ping = 0U;
    bool b2Busy[2] = {false, false};

#pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < kRouterKTiles; ++t) {
        const uint32_t ring = t % kRingSlots;
        auto b1Slot = b1Ring[ring * kB1SlotElems];
        WaitRingEv<PIPE_MTE2, PIPE_MTE1>(ring);

        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            const uint32_t kOff = sub * kRouterSubK;
            const uint32_t aOff = (t * kRouterTileK + kOff) * kFractal;
            const bool initAcc = (t == 0U && sub == 0U);

            if (b2Busy[b2Ping]) {
                WaitPingEv<PIPE_M, PIPE_MTE1>(b2Ping);
            }
            auto b2Cur0 = b2Buf[b2Ping * kL0BSlotElems];
            for (uint32_t inner = 0U; inner < kRouterSubK; inner += kFractal) {
                LoadDataWithTranspose(b2Cur0[inner * kCols0], b1Slot[(kOff + inner) * kFractal], loadB0);
            }
            SetPingEv<PIPE_MTE1, PIPE_M>(b2Ping);
            WaitPingEv<PIPE_MTE1, PIPE_M>(b2Ping);
            mulR0.cmatrixInitVal = initAcc;
            Mmad(accL0[0], a2[aOff], b2Cur0, mulR0);
            SetPingEv<PIPE_M, PIPE_MTE1>(b2Ping);
            b2Busy[b2Ping] = true;
            b2Ping ^= 1U;

            if (b2Busy[b2Ping]) {
                WaitPingEv<PIPE_M, PIPE_MTE1>(b2Ping);
            }
            auto b2Cur1 = b2Buf[b2Ping * kL0BSlotElems];
            for (uint32_t inner = 0U; inner < kRouterSubK; inner += kFractal) {
                LoadDataWithTranspose(b2Cur1[inner * kCols1], b1Slot[kRouterTileK * kCols0 + (kOff + inner) * kFractal],
                                      loadB1);
            }
            if (sub == 1U) {
                const uint32_t nt = t + kRingSlots;
                SetRingEv<PIPE_MTE1, PIPE_MTE2>(ring);
                WaitRingEv<PIPE_MTE1, PIPE_MTE2>(ring);
                if (nt < kRouterKTiles) {
                    DataCopy(b1Slot[0], routerGm[static_cast<uint64_t>(nt) * kRouterTileK * kExperts], packRouter);
                    DataCopy(b1Slot[kRouterTileK * kExperts],
                             sharedGateWGm[static_cast<uint64_t>(nt) * kRouterTileK * kSharedCols], packShared);
                } else {
                    const uint32_t sBlk = nt - kRouterKTiles;
                    const uint32_t sKt = sBlk >> 1U;
                    const uint32_t sIsUp = sBlk & 1U;
                    DataCopy(b1Slot[0], (sIsUp ? upGm : gateGm)[static_cast<uint64_t>(sKt) * kSharedBlockElems],
                             copy64k);
                }
                SetRingEv<PIPE_MTE2, PIPE_MTE1>(ring);
            }
            SetPingEv<PIPE_MTE1, PIPE_M>(b2Ping);
            WaitPingEv<PIPE_MTE1, PIPE_M>(b2Ping);
            mulR1.cmatrixInitVal = initAcc;
            Mmad(accL0[kL0CSlot16kElems], a2[aOff], b2Cur1, mulR1);
            SetPingEv<PIPE_M, PIPE_MTE1>(b2Ping);
            b2Busy[b2Ping] = true;
            b2Ping ^= 1U;
        }
    }
    DrainB2Ping(b2Busy);

    // Direct L0C -> UB writeback (0 L1 hop, 0 MTE1 stall) -> Stage 2 starts IMMEDIATELY while
    // Stage 1.5 (Top-8 Router + Softmax + SharedGate + Sparse Dispatch) overlaps inside Stage 2!
    constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
    constexpr uint64_t kConv16 = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(kFractal);
    const uint64_t geomR0 = (static_cast<uint64_t>(kCols0) << 32U) | (static_cast<uint64_t>(rows) << 16U) |
                            (static_cast<uint64_t>(kCols0) << 4U);
    const uint64_t geomR1 = (static_cast<uint64_t>(kCols1) << 32U) | (static_cast<uint64_t>(rows) << 16U) |
                            (static_cast<uint64_t>(kCols1) << 4U);

    FenceEv6<PIPE_M, PIPE_FIX>();
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ubFix0.GetPhyAddr()),
                         reinterpret_cast<__cc__ half*>(accL0[0].GetPhyAddr()), geomR0, kConv16);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ubFix1.GetPhyAddr()),
                         reinterpret_cast<__cc__ half*>(accL0[kL0CSlot16kElems].GetPhyAddr()), geomR1, kConv16);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID5);

    auto* fix0Ptr = reinterpret_cast<__ubuf__ half*>(ubFix0.GetPhyAddr());
    auto* fix1Ptr = reinterpret_cast<__ubuf__ half*>(ubFix1.GetPhyAddr());
    auto* bestPtr = reinterpret_cast<__ubuf__ float*>(ubBestAll.GetPhyAddr());
    auto* idsPtr = reinterpret_cast<__ubuf__ int32_t*>(ubIdsAll.GetPhyAddr());
    auto* flagPtr = reinterpret_cast<__ubuf__ uint8_t*>(ubFiniteFlag.GetPhyAddr());
    auto* sharedPtr = reinterpret_cast<__ubuf__ half*>(ubSharedOut.GetPhyAddr());
    const uint32_t scorePad = ((routes + 15U) / 16U) * 16U;

    // =========================================================================
    // Stage 2: Shared Expert Gate/Up Cube (64 blocks, a2 RESIDENT in L0A!)
    // Interleaves Stage 1.5 (V/S/MTE3) at blk = 6, 16, 24, 32 behind the 4 MiB MTE2 stream!
    // =========================================================================
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);

    LoadData2dTransposeParams loadB2{};
    loadB2.repeatTimes = kSubN1 / kFractal; // 8
    loadB2.srcStride = kTileK1 / kFractal;  // 4

    MmadParams mul2{};
    mul2.m = kFractal;
    mul2.n = kSubN1;
    mul2.k = kTileK1;

    b2Ping = 0U;
#pragma clang loop unroll(disable)
    for (uint32_t blk = 0U; blk < kStage2Blocks; ++blk) {
        if (blk == 6U) {
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID5);
            for (uint32_t row = 0U; row < rows; ++row) {
                CastCheckRankRow(fix0Ptr + row * kCols0, fix1Ptr + row * kCols1, bestPtr + row * kLanes,
                                 idsPtr + row * kLanes, flagPtr + row * 64U);
                if (data.applySharedSigmoid != 0U) {
                    SharedSigmoidRow(fix1Ptr + row * kCols1, sharedPtr + row * kSharedCols);
                }
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        } else if (blk == 16U) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
#ifndef QWEN4_ONCHIP_MOE
            Duplicate(ubScoresAll, 0.0f, scorePad);
            PipeBarrier<PIPE_V>();
            const auto flagWords = ubFiniteFlag.ReinterpretCast<uint32_t>();
            for (uint32_t row = 0U; row < rows; ++row) {
                uint32_t bits = 0U;
                for (uint32_t w = 0U; w < kExperts / 32U; ++w) {
                    bits |= flagWords.GetValue(row * 16U + w);
                }
                if (bits != 0U) {
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    Cast(ubLogitsFp32[0], ubFix0[row * kCols0], RoundMode::CAST_NONE, kCols0);
                    Cast(ubLogitsFp32[kCols0], ubFix1[row * kCols1], RoundMode::CAST_NONE, kCols0);
                    PipeBarrier<PIPE_V>();
                    RankExceptional(reinterpret_cast<__ubuf__ float*>(ubLogitsFp32.GetPhyAddr()),
                                    bestPtr + row * kLanes, idsPtr + row * kLanes);
                    PipeBarrier<PIPE_V>();
                }
            }
#endif
            for (uint32_t row = 0; row < rows; ++row) {
                NormalizeTop8(bestPtr + row * kLanes,
                              reinterpret_cast<__ubuf__ float*>(ubScoresAll.GetPhyAddr()) + row * kTopK);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        } else if (blk == 24U) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
            if (data.applySharedSigmoid != 0U) {
                for (uint32_t row = 1U; row < rows; ++row) {
                    ubSharedOut.SetValue(row, ubSharedOut.GetValue(row * kSharedCols));
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            Cast(ubProbAll, ubScoresAll, RoundMode::CAST_RINT, scorePad);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        } else if (blk == 32U) {
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
#ifndef QWEN4_ONCHIP_MOE
            DataCopyPad(probGm[0], ubProbAll, {1U, static_cast<uint32_t>(routes * sizeof(half)), 0U, 0U, 0U});
            if (data.applySharedSigmoid != 0U) {
                DataCopyPad(sharedGateOutGm[0], ubSharedOut,
                            {1U, static_cast<uint32_t>(rows * sizeof(half)), 0U, 0U, 0U});
            } else {
                for (uint32_t row = 0U; row < rows; ++row) {
                    DataCopy(sharedGateOutGm[static_cast<uint64_t>(row) * kSharedCols], ubFix1[row * kCols1 + 128U],
                             kSharedCols);
                }
            }

#endif
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            float scales[kMaxRows];
            for (uint32_t row = 0U; row < rows; ++row) {
                scales[row] = ubScaleIn.GetValue(row * 8U);
            }

            uint32_t routeExp[kMaxRoutes];
            uint32_t order[kMaxRoutes];
            uint64_t masks[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            for (uint32_t r = 0U; r < routes; ++r) {
                const uint32_t rawE = static_cast<uint32_t>(ubIdsAll.GetValue((r / kTopK) * kLanes + (r % kTopK)));
                const uint32_t e = (rawE < kExperts) ? rawE : 0U;
                routeExp[r] = e;
                const uint64_t bit = 1ULL << (e & 63U);
                uint64_t& m = masks[e >> 6U];
                if ((m & bit) == 0ULL) {
                    m |= bit;
                    ubHist.SetValue(e, 1U);
                } else {
                    ubHist.SetValue(e, ubHist.GetValue(e) + 1U);
                }
            }

            uint32_t prefix = 0U;
            uint32_t active = 0U;
            for (uint32_t word = 0U; word < 4U; ++word) {
                uint64_t w = masks[word];
                const uint32_t base = word * 64U;
                while (w != 0ULL) {
                    const uint32_t tz = static_cast<uint32_t>(__builtin_ctzll(w));
                    w &= (w - 1ULL);
                    const uint32_t e = base + tz;
                    const uint32_t n = ubHist.GetValue(e);
                    ubNext.SetValue(e, prefix);
                    ubCountOut.SetValue(2U * e, n);
                    ubCountOut.SetValue(2U * active + 1U, qwen4_expert_ranges::Pack(e, prefix, n));
                    ++active;
                    prefix += n;
                }
            }

            for (uint32_t r = 0U; r < routes; ++r) {
                const uint32_t e = routeExp[r];
                const uint32_t dst = ubNext.GetValue(e);
                ubNext.SetValue(e, dst + 1U);
                order[dst] = r;
                const uint32_t columnMajor = (r / kTopK) + (r % kTopK) * rows;
                ubRowOut.SetValue(columnMajor, dst);
            }
            for (uint32_t dst = 0U; dst < routes; ++dst) {
                const uint32_t token = order[dst] / kTopK;
                ubScaleOut.SetValue(dst, scales[token]);
            }
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
#ifdef QWEN4_ONCHIP_MOE
            // Preserve one copy per token. The expert loop reuses this after the UB changes owners.
            LocalTensor<int8_t> inputs(TPosition::A1, 960U * 1024, kMaxRows * kHidden);
            DataCopy(inputs, ubXInt8, rows * kHidden);
#else
            DataCopy(rowIdxGm, ubRowOut, routes);
            DataCopy(countsGm, ubCountOut, kExperts * 2U);
            DataCopy(expandedScaleGm, ubScaleOut, routes);
            for (uint32_t dst = 0U; dst < routes; ++dst) {
                const uint32_t token = order[dst] / kTopK;
                DataCopy(expandedGm[static_cast<uint64_t>(dst) * kHidden], ubXInt8[token * kHidden], kHidden);
            }
#endif
        }

        const uint32_t kt = blk >> 1U;
        const uint32_t isUp = blk & 1U;
        const uint32_t slot = (kStage2SlotBase + blk) % kRingSlots;
        auto b1Slot = b1Ring[slot * kB1SlotElems];
        const uint32_t aOff = kt * kFractal * kTileK1;

        WaitRingEv<PIPE_MTE2, PIPE_MTE1>(slot);
        for (uint32_t sIdx = 0U; sIdx < kSubN1Count; ++sIdx) {
            const uint32_t b1Base = sIdx * kTileK1 * kSubN1;
            const uint32_t accOff = (isUp * kSubN1Count + sIdx) * kL0CSlot16kElems;
            if (b2Busy[b2Ping]) {
                WaitPingEv<PIPE_M, PIPE_MTE1>(b2Ping);
            }
            auto b2Cur = b2Buf[b2Ping * kL0BSlotElems];
            for (uint32_t inner = 0U; inner < kTileK1; inner += kFractal) {
                LoadDataWithTranspose(b2Cur[inner * kSubN1], b1Slot[b1Base + inner * kFractal], loadB2);
            }
            if (sIdx == kSubN1Count - 1U) {
                const uint32_t nblk = blk + kRingSlots;
                SetRingEv<PIPE_MTE1, PIPE_MTE2>(slot);
                WaitRingEv<PIPE_MTE1, PIPE_MTE2>(slot);
                if (nblk < kStage2Blocks) {
                    const uint32_t nkt = nblk >> 1U;
                    const uint32_t nIsUp = nblk & 1U;
                    DataCopy(b1Slot[0], (nIsUp ? upGm : gateGm)[static_cast<uint64_t>(nkt) * kSharedBlockElems],
                             copy64k);
                } else {
                    const uint32_t dIdx = nblk - kStage2Blocks;
                    DataCopy(b1Slot[0], downGm[static_cast<uint64_t>(dIdx) * kSharedBlockElems], copy64k);
                }
                SetRingEv<PIPE_MTE2, PIPE_MTE1>(slot);
            }
            SetPingEv<PIPE_MTE1, PIPE_M>(b2Ping);
            WaitPingEv<PIPE_MTE1, PIPE_M>(b2Ping);
            mul2.cmatrixInitVal = (kt == 0U);
            Mmad(accL0[accOff], a2[aOff], b2Cur, mul2);
            SetPingEv<PIPE_M, PIPE_MTE1>(b2Ping);
            b2Busy[b2Ping] = true;
            b2Ping ^= 1U;
        }
    }
    DrainB2Ping(b2Busy);

    // =========================================================================
    // Stage 2.5: On-chip FP32 SwiGLU -> a1Mid -> resident L0A a2 (16 KiB ONCE)
    // =========================================================================
    FixpipeParamsV220 storeStage2{};
    storeStage2.mSize = static_cast<uint16_t>(rows);
    storeStage2.nSize = kSubN1;
    storeStage2.srcStride = kFractal;
    storeStage2.dstStride = kInter;
    storeStage2.ndNum = 1U;

    FenceEv6<PIPE_M, PIPE_FIX>();
    for (uint32_t s = 0U; s < kSubN1Count; ++s) {
        Fixpipe<half, half, CFG_ROW_MAJOR>(fixGateL1[s * kSubN1], accL0[s * kL0CSlot16kElems], storeStage2);
        Fixpipe<half, half, CFG_ROW_MAJOR>(fixUpL1[s * kSubN1], accL0[(kSubN1Count + s) * kL0CSlot16kElems],
                                           storeStage2);
    }
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    FenceEv6<PIPE_FIX, PIPE_MTE1>();

    const uint32_t totalInter = rows * kInter;
    DataCopy(ubGate, fixGateL1, totalInter);
    DataCopy(ubUp, fixUpL1, totalInter);
    FenceEv6<PIPE_MTE1, PIPE_V>();

    Cast(ubG32, ubGate, RoundMode::CAST_NONE, totalInter);
    Cast(ubU32, ubUp, RoundMode::CAST_NONE, totalInter);
    PipeBarrier<PIPE_V>();
    Muls(ubTmp, ubG32, -1.0f, totalInter);
    PipeBarrier<PIPE_V>();
    Exp(ubTmp, ubTmp, totalInter);
    PipeBarrier<PIPE_V>();
    Adds(ubTmp, ubTmp, 1.0f, totalInter);
    PipeBarrier<PIPE_V>();
    Div(ubG32, ubG32, ubTmp, totalInter);
    PipeBarrier<PIPE_V>();
    Mul(ubG32, ubG32, ubU32, totalInter);
    PipeBarrier<PIPE_V>();
    Cast(ubMid, ubG32, RoundMode::CAST_RINT, totalInter);
    PipeBarrier<PIPE_V>();

    DataCopyParams toNz{};
    toNz.blockCount = kInter / kFractal; // 32
    toNz.blockLen = 1U;
    toNz.srcStride = 0U;
    toNz.dstStride = kFractal - 1U;
    for (uint32_t r = 0U; r < rows; ++r) {
        DataCopy(ubMidNz[r * kFractal], ubMid[r * kInter], toNz);
    }
    PipeBarrier<PIPE_V>();

    FenceEv6<PIPE_V, PIPE_MTE3>();
    DataCopy(a1Mid, ubMidNz, kFractal * kInter);
    FenceEv6<PIPE_MTE3, PIPE_MTE1>();

    LoadData2DParams loadAMid{};
    loadAMid.repeatTimes = kInter / kFractal; // 32
    loadAMid.srcStride = 1U;
    LoadData(a2[0], a1Mid[0], loadAMid);
    FenceEv6<PIPE_MTE1, PIPE_M>();

    // =========================================================================
    // Stage 3: Shared Expert Down Cube (32 K-tiles, a2 RESIDENT in L0A!)
    // =========================================================================
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);

    LoadData2dTransposeParams loadB3{};
    loadB3.repeatTimes = kSubN3 / kFractal; // 32
    loadB3.srcStride = 1U;

    MmadParams mul3{};
    mul3.m = kFractal;
    mul3.n = kSubN3;
    mul3.k = kTileK3;

    b2Ping = 0U;
#pragma clang loop unroll(disable)
    for (uint32_t t = 0U; t < kKTiles3; ++t) {
        const uint32_t slot = (kStage3SlotBase + t) % kRingSlots;
        auto b1Slot = b1Ring[slot * kB1SlotElems];
        const uint32_t aOff = t * kFractal * kTileK3;
        WaitRingEv<PIPE_MTE2, PIPE_MTE1>(slot);
#ifdef QWEN4_ONCHIP_MOE
        // Slots 1..4 are disjoint from the shared ring. Slot 0 aliases
        // shared slots 4/5, last read on tiles 26/27. Fence before reuse.
        if (t >= kKTiles3 - 5U) {
            const auto slab = (t + 1U - (kKTiles3 - 5U)) % 5U;
            if (slab == 0)
                FenceEv6<PIPE_MTE1, PIPE_MTE2>();
            const auto first = qwen4_expert_ranges::Read(ubCountOut.ReinterpretCast<int64_t>(), 0);
            gate_w3::PrefetchSlab(firstGate[slab * gate_w3::kSlabBytes], lo, hi, first.expert, slab);
        }
#endif
        for (uint32_t sub = 0U; sub < kSubN3Count; ++sub) {
            const uint32_t b1Base = sub * kTileK3 * kSubN3;
            const uint32_t accOff = sub * kL0CSlot32kElems;
            if (b2Busy[b2Ping]) {
                WaitPingEv<PIPE_M, PIPE_MTE1>(b2Ping);
            }
            auto b2Cur = b2Buf[b2Ping * kL0BSlotElems];
            LoadDataWithTranspose(b2Cur, b1Slot[b1Base], loadB3);
            if (sub == kSubN3Count - 1U && t + kRingSlots < kKTiles3) {
                const uint32_t nt = t + kRingSlots;
                SetRingEv<PIPE_MTE1, PIPE_MTE2>(slot);
                WaitRingEv<PIPE_MTE1, PIPE_MTE2>(slot);
                DataCopy(b1Slot[0], downGm[static_cast<uint64_t>(nt) * kSharedBlockElems], copy64k);
                SetRingEv<PIPE_MTE2, PIPE_MTE1>(slot);
            }
            SetPingEv<PIPE_MTE1, PIPE_M>(b2Ping);
            WaitPingEv<PIPE_MTE1, PIPE_M>(b2Ping);
            mul3.cmatrixInitVal = (t == 0U);
            Mmad(accL0[accOff], a2[aOff], b2Cur, mul3);
            SetPingEv<PIPE_M, PIPE_MTE1>(b2Ping);
            b2Busy[b2Ping] = true;
            b2Ping ^= 1U;
        }
    }
    DrainB2Ping(b2Busy);

    FixpipeParamsV220 storeOut{};
    storeOut.mSize = static_cast<uint16_t>(rows);
    storeOut.nSize = kSubN3;
    storeOut.srcStride = kFractal;
    storeOut.dstStride = kHidden;
    storeOut.ndNum = 1U;

    FenceEv6<PIPE_M, PIPE_FIX>();
    for (uint32_t s = 0U; s < kSubN3Count; ++s) {
        Fixpipe<half, half, CFG_ROW_MAJOR>(sharedOutGm[static_cast<uint64_t>(s) * kSubN3], accL0[s * kL0CSlot32kElems],
                                           storeOut);
    }

    // Unconditional GM writeback drains for both PIPE_MTE3 (router/dispatch) and PIPE_FIX (shared FFN).
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    PipeBarrier<PIPE_FIX>();
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
}
