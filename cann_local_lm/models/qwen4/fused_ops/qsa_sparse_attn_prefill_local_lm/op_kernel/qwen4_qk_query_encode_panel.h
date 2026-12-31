// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cce_aicore_intrinsics.h>
#include "qwen4_fold64_register_max.h"
#include "qwen4_qk_int8_cube_tiling.h"

namespace qwen4_qk {
using AscendC::CMPMODE;
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::Nd2NzParams;
using AscendC::PipeBarrier;
using AscendC::RoundMode;
using AscendC::VF_CALL;
namespace Reg = AscendC::Reg;

constexpr uint32_t kQueryHeads = 8U;
constexpr uint32_t kQueryPositions = kMaxQueries / kQueryHeads;
constexpr uint32_t kQueryInt8Bytes = kMaxQueries * kWidth;
constexpr uint32_t kQueryInputBytes = kQueryInt8Bytes * sizeof(half);
constexpr uint32_t kQueryCodeBytes = kPlanes * kQueryInt8Bytes;
constexpr uint32_t kQueryScaleOffset = kQueryInputBytes + kQueryCodeBytes;
constexpr uint32_t kQueryInvScaleOffset = kQueryScaleOffset + kMaxQueries * sizeof(float);
constexpr uint32_t kQueryEncodeWorkspaceBytes = kQueryInvScaleOffset + kMaxQueries * sizeof(float);
static_assert(kPlanes == 2U && kQueryPositions == 8U && kWidth == 256U);
static_assert(kQueryEncodeWorkspaceBytes <= 128U * 1024U);

constexpr Reg::CastTrait kQeHalfToFloat{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::CAST_NONE};
constexpr Reg::CastTrait kQeHalfToFloatEven{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::UNKNOWN};
constexpr Reg::CastTrait kQeHalfToFloatOdd{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                           RoundMode::UNKNOWN};
constexpr Reg::CastTrait kQeFloatToHalfRint{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
constexpr Reg::CastTrait kQeHalfToInt8Rint{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                           RoundMode::CAST_RINT};
constexpr Reg::CastTrait kQeFloatToInt32Rint{Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                             RoundMode::CAST_RINT};
constexpr Reg::CastTrait kQeInt32ToFloat{Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                         RoundMode::CAST_RINT};

template <HardEvent Event>
__aicore__ inline void SyncQueryEncode()
{
    if constexpr (Event == HardEvent::MTE2_V) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else if constexpr (Event == HardEvent::V_MTE2) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    } else if constexpr (Event == HardEvent::V_MTE3) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else if constexpr (Event == HardEvent::MTE3_MTE1) {
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    }
}

// Single-pass 64-row max-abs scale + 64-lane invScale VF (<=10 live VREGs, 0-ULP exact to original!).
__simd_vf__ inline void QueryEncodeScale64VF(__ubuf__ half* panelPtr, __ubuf__ float* scalePtr,
                                             __ubuf__ float* invScalePtr, uint32_t posStride, uint32_t headStride)
{
    auto allF = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto oneF = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<float> zero, oneV, inv127;
    Reg::Duplicate(zero, 0.0f, allF);
    Reg::Duplicate(oneV, 1.0f, allF);
    Reg::Duplicate(inv127, 1.0f / 127.0f, allF);

    for (uint32_t pos = 0U; pos < kQueryPositions; ++pos) {
        const uint32_t posBase = pos * posStride;
        const uint32_t rowBase = pos * kQueryHeads;
        for (uint32_t head = 0U; head < kQueryHeads; ++head) {
            const uint32_t srcOff = posBase + head * headStride;
            Reg::RegTensor<half> h0, h1;
            Reg::RegTensor<float> v0, v1, v2, v3, rmax, sc;
            Reg::MaskReg gtZero;
            Reg::LoadAlign(h0, panelPtr + srcOff);
            Reg::LoadAlign(h1, panelPtr + srcOff + 128U);
            Reg::Cast<float, half, kQeHalfToFloatEven>(v0, h0, allH);
            Reg::Cast<float, half, kQeHalfToFloatOdd>(v1, h0, allH);
            Reg::Cast<float, half, kQeHalfToFloatEven>(v2, h1, allH);
            Reg::Cast<float, half, kQeHalfToFloatOdd>(v3, h1, allH);
            Reg::Abs(v0, v0, allF);
            Reg::Abs(v1, v1, allF);
            Reg::Abs(v2, v2, allF);
            Reg::Abs(v3, v3, allF);
            Reg::Max(v0, v0, v1, allF);
            Reg::Max(v2, v2, v3, allF);
            Reg::Max(v0, v0, v2, allF);
            Reg::ReduceMax(rmax, v0, allF);
            Reg::Compare<float, CMPMODE::GT>(gtZero, rmax, zero, allF);
            Reg::Mul(sc, rmax, inv127, allF);
            Reg::Select<float>(sc, sc, oneV, gtZero);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scalePtr + rowBase + head, sc, oneF);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<float> scV, invV;
    Reg::LoadAlign(scV, scalePtr);
    Reg::Div(invV, oneV, scV, allF);
    Reg::StoreAlign(invScalePtr, invV, allF);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Single-pass 64-row two-plane INT8 residual encoder (<=10 live VREGs, zero halfBuf UB round-trip, 0-ULP exact!).
__simd_vf__ inline void QueryEncodeCodes64VF(__ubuf__ half* panelPtr, __ubuf__ float* invScalePtr,
                                             __ubuf__ int8_t* highCodePtr, __ubuf__ int8_t* lowCodePtr,
                                             uint32_t posStride, uint32_t headStride)
{
    auto allF = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    for (uint32_t pos = 0U; pos < kQueryPositions; ++pos) {
        const uint32_t posBase = pos * posStride;
        const uint32_t rowBase = pos * kQueryHeads;
        for (uint32_t head = 0U; head < kQueryHeads; ++head) {
            const uint32_t row = rowBase + head;
            const uint32_t srcOff = posBase + head * headStride;
            const uint32_t dstOff = row * kWidth;
            Reg::RegTensor<float> inv;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, invScalePtr + row);
            for (uint32_t halfIdx = 0U; halfIdx < 2U; ++halfIdx) {
                const uint32_t cOff = halfIdx * 128U;
                Reg::RegTensor<half> h0, h1, q0, q1, q01, dummy;
                Reg::RegTensor<float> v0, v1, r0, r1;
                Reg::RegTensor<int32_t> i0, i1;
                Reg::RegTensor<int8_t> c01;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, panelPtr + srcOff + cOff);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, panelPtr + srcOff + cOff + 64U);
                Reg::Cast<float, half, kQeHalfToFloat>(v0, h0, allF);
                Reg::Cast<float, half, kQeHalfToFloat>(v1, h1, allF);
                Reg::Mul(v0, v0, inv, allF);
                Reg::Mul(v1, v1, inv, allF);
                Reg::Cast<int32_t, float, kQeFloatToInt32Rint>(i0, v0, allF);
                Reg::Cast<int32_t, float, kQeFloatToInt32Rint>(i1, v1, allF);
                Reg::Cast<float, int32_t, kQeInt32ToFloat>(r0, i0, allF);
                Reg::Cast<float, int32_t, kQeInt32ToFloat>(r1, i1, allF);
                Reg::Cast<half, float, kQeFloatToHalfRint>(q0, r0, allF);
                Reg::Cast<half, float, kQeFloatToHalfRint>(q1, r1, allF);
                Reg::DeInterleave<half>(q01, dummy, q0, q1);
                Reg::Cast<int8_t, half, kQeHalfToInt8Rint>(c01, q01, allH);
                Reg::StoreAlign<int8_t, Reg::StoreDist::DIST_PACK_B16>(highCodePtr + dstOff + cOff, c01, allH);
                Reg::Sub(v0, v0, r0, allF);
                Reg::Sub(v1, v1, r1, allF);
                Reg::Muls(v0, v0, 128.0f, allF);
                Reg::Muls(v1, v1, 128.0f, allF);
                Reg::Cast<half, float, kQeFloatToHalfRint>(q0, v0, allF);
                Reg::Cast<half, float, kQeFloatToHalfRint>(q1, v1, allF);
                Reg::DeInterleave<half>(q01, dummy, q0, q1);
                Reg::Cast<int8_t, half, kQeHalfToInt8Rint>(c01, q01, allH);
                Reg::StoreAlign<int8_t, Reg::StoreDist::DIST_PACK_B16>(lowCodePtr + dstOff + cOff, c01, allH);
            }
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

class QueryEncodePanel {
public:
    __aicore__ inline void Init(GM_ADDR query, uint32_t parentRows, uint32_t headBase, bool tokenMajor = false)
    {
        parentRows_ = parentRows;
        headBase_ = headBase;
        tokenMajor_ = tokenMajor;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(query),
                               static_cast<uint64_t>(2U) * kQueryHeads * parentRows * kWidth);
    }

    __aicore__ inline void SetHeadBase(uint32_t headBase) { headBase_ = headBase; }

    // Encodes 64 rows (8 tokens x 8 heads) into L1 in ZZ contiguous-pair order:
    //   [plane=0..1][pair=0..3][kBlock=0..7][16x32B int8 fractal]
    // so LaunchQkCube loads contiguous active pairs with srcStride=1 in 1..2 load_cbuf_to_ca calls!
    __aicore__ inline LocalTensor<float> Pack(LocalTensor<float> work, LocalTensor<int8_t> zzL1, uint32_t firstPosition)
    {
        auto panel = work.ReinterpretCast<half>();
        auto codes = work.ReinterpretCast<int8_t>()[kQueryInputBytes];
        auto scales = work[kQueryScaleOffset / sizeof(float)];
        auto invScales = work[kQueryInvScaleOffset / sizeof(float)];

        if (tokenMajor_) {
            constexpr uint16_t kKvGroupBlocks = static_cast<uint16_t>((kQueryHeads * kWidth * sizeof(half)) / 32U);
            const DataCopyParams cpTok{static_cast<uint16_t>(kQueryPositions), kKvGroupBlocks, kKvGroupBlocks, 0U};
            const uint64_t qOff = (static_cast<uint64_t>(firstPosition) * (2U * kQueryHeads) + headBase_) * kWidth;
            DataCopy(panel, input_[qOff], cpTok);
        } else {
            for (uint32_t head = 0U; head < kQueryHeads; ++head) {
                const uint32_t row = (headBase_ + head) * parentRows_ + firstPosition;
                DataCopy(panel[head * kQueryPositions * kWidth], input_[static_cast<uint64_t>(row) * kWidth],
                         kQueryPositions * kWidth);
            }
        }
        SyncQueryEncode<HardEvent::MTE2_V>();

        auto* panelPtr = reinterpret_cast<__ubuf__ half*>(panel.GetPhyAddr());
        auto* highCodePtr = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
        auto* lowCodePtr = highCodePtr + kQueryInt8Bytes;
        auto* scalePtr = reinterpret_cast<__ubuf__ float*>(scales.GetPhyAddr());
        auto* invScalePtr = reinterpret_cast<__ubuf__ float*>(invScales.GetPhyAddr());
        const uint32_t posStride = tokenMajor_ ? (kQueryHeads * kWidth) : kWidth;
        const uint32_t headStride = tokenMajor_ ? kWidth : (kQueryPositions * kWidth);

        VF_CALL<QueryEncodeScale64VF>(panelPtr, scalePtr, invScalePtr, posStride, headStride);
        PipeBarrier<PIPE_V>();
        VF_CALL<QueryEncodeCodes64VF>(panelPtr, invScalePtr, highCodePtr, lowCodePtr, posStride, headStride);

        SyncQueryEncode<HardEvent::V_MTE2>();
        SyncQueryEncode<HardEvent::V_MTE3>();

        // Pack each 16x256 int8 pair (== 16x128 half) into 8 contiguous 16x32B fractals (4 KiB) via Nd2Nz!
        auto zzHalf = zzL1.ReinterpretCast<half>();
        auto codesHalf = codes.ReinterpretCast<half>();
        Nd2NzParams qPairNd2Nz{};
        qPairNd2Nz.ndNum = 1U;
        qPairNd2Nz.nValue = 16U;
        qPairNd2Nz.dValue = kWidth / 2U; // 128 half == 256 int8 (8 x 32B C0 columns)
        qPairNd2Nz.srcDValue = kWidth / 2U;
        qPairNd2Nz.dstNzC0Stride = 16U; // 16 rows per 512B fractal -> contiguous [kBlock=0..7][16x32B]
        qPairNd2Nz.dstNzNStride = 1U;
        constexpr uint32_t kPlaneHalfs = kQueryInt8Bytes / sizeof(half); // 8192 halfs = 16 KiB
        constexpr uint32_t kPairHalfs = (16U * kWidth) / sizeof(half);   // 2048 halfs =  4 KiB
        for (uint32_t plane = 0U; plane < kPlanes; ++plane) {
            const uint32_t planeBase = plane * kPlaneHalfs;
            for (uint32_t pair = 0U; pair < 4U; ++pair) {
                const uint32_t off = planeBase + pair * kPairHalfs;
                DataCopy(zzHalf[off], codesHalf[off], qPairNd2Nz);
            }
        }
        SyncQueryEncode<HardEvent::MTE3_MTE1>();
        return scales;
    }

private:
    uint32_t parentRows_ = 0U;
    uint32_t headBase_ = 0U;
    bool tokenMajor_ = false;
    GlobalTensor<half> input_;
};
} // namespace qwen4_qk
