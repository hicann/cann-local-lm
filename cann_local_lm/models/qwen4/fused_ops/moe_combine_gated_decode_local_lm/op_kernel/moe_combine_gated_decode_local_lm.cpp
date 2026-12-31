// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_moe_finalize_narrow_gated_tiling.h"

namespace {
using namespace AscendC;
constexpr uint32_t kTopK = 8;
constexpr uint32_t kWidth = 2048;
constexpr uint32_t kSlab = 1024;
constexpr uint32_t kMaxRows = 4;
constexpr uint16_t kLanes = 128;
constexpr uint16_t kSlabBlocks = kSlab * sizeof(half) / 32;
static_assert(kMaxRows * kSlab * (kTopK + 3) * sizeof(half) + 256 <= 128 * 1024);

template <HardEvent Event>
__aicore__ inline void Sync(uint16_t id)
{
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
}

__aicore__ inline void ReduceSlab(LocalTensor<half> result, LocalTensor<half> expanded, LocalTensor<half> shared,
                                  LocalTensor<half> residual, LocalTensor<half> scales, LocalTensor<half> gate,
                                  const uint32_t* routedOffsets)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(result.GetPhyAddr());
    auto* rows = reinterpret_cast<__ubuf__ half*>(expanded.GetPhyAddr());
    auto* add = reinterpret_cast<__ubuf__ half*>(shared.GetPhyAddr());
    auto* skip = reinterpret_cast<__ubuf__ half*>(residual.GetPhyAddr());
    auto* weight = reinterpret_cast<__ubuf__ half*>(scales.GetPhyAddr());
    auto* multiplier = reinterpret_cast<__ubuf__ half*>(gate.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = MicroAPI::CreateMask<half>();
        MicroAPI::RegTensor<half> coeff[kTopK], sharedScale;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(sharedScale, multiplier);
#pragma unroll
        for (uint16_t rank = 0; rank < kTopK; ++rank) {
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(coeff[rank], weight + rank);
        }
        for (uint16_t col = 0; col < kSlab; col += kLanes) {
            MicroAPI::RegTensor<half> total, value;
            MicroAPI::Duplicate(total, static_cast<half>(0), mask);
#pragma unroll
            for (uint16_t rank = 0; rank < kTopK; ++rank) {
                MicroAPI::DataCopy(value, rows + routedOffsets[rank] + col);
                MicroAPI::Mul(value, value, coeff[rank], mask);
                MicroAPI::Add(total, total, value, mask);
            }
            MicroAPI::DataCopy(value, add + col);
            MicroAPI::Mul(value, sharedScale, value, mask);
            MicroAPI::Add(total, total, value, mask);
            MicroAPI::DataCopy(value, skip + col);
            MicroAPI::Add(total, value, total, mask);
            MicroAPI::DataCopy(dst + col, total, mask);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void moe_combine_gated_decode_local_lm(GM_ADDR expanded, GM_ADDR inverse,
                                                                        GM_ADDR scales, GM_ADDR shared,
                                                                        GM_ADDR sharedGate, GM_ADDR residual,
                                                                        GM_ADDR output, GM_ADDR workspace,
                                                                        GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4MoeFinalizeNarrowGatedTiling);
    GET_TILING_DATA(plan, tiling);
    (void)workspace;
    const uint32_t rows = plan.rows;
    const uint32_t routes = rows * kTopK;
    GlobalTensor<half> expandedGm, scalesGm, sharedGm, gateGm, residualGm, resultGm;
    GlobalTensor<int32_t> indexGm;
    expandedGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(expanded), static_cast<uint64_t>(routes) * kWidth);
    indexGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inverse), routes);
    scalesGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scales), routes);
    sharedGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shared), static_cast<uint64_t>(rows) * kWidth);
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedGate), rows);
    residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual), static_cast<uint64_t>(rows) * kWidth);
    resultGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), static_cast<uint64_t>(rows) * kWidth);

    TPipe pipe;
    TBuf<TPosition::VECCALC> expandedBuf, sharedBuf, residualBuf, resultBuf, indexBuf, scalesBuf, gateBuf;
    pipe.InitBuffer(expandedBuf, routes * kSlab * sizeof(half));
    pipe.InitBuffer(sharedBuf, rows * kSlab * sizeof(half));
    pipe.InitBuffer(residualBuf, rows * kSlab * sizeof(half));
    pipe.InitBuffer(resultBuf, rows * kSlab * sizeof(half));
    pipe.InitBuffer(indexBuf, routes * sizeof(int32_t));
    pipe.InitBuffer(scalesBuf, kMaxRows * kTopK * sizeof(half));
    pipe.InitBuffer(gateBuf, 32);
    auto indices = indexBuf.Get<int32_t>();
    auto weights = scalesBuf.Get<half>();
    auto gates = gateBuf.Get<half>();
    const DataCopyPadExtParams<half> noPadding{false, 0, 0, 0};
    DataCopy(indices, indexGm, routes);
    DataCopyPad(weights, scalesGm, {1, routes * static_cast<uint32_t>(sizeof(half)), 0, 0, 0}, noPadding);
    DataCopyPad(gates, gateGm, {1, rows * static_cast<uint32_t>(sizeof(half)), 0, 0, 0}, noPadding);
    Sync<HardEvent::MTE2_S>(EVENT_ID1);
    uint32_t offsets[kMaxRows][kTopK];
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t rank = 0; rank < kTopK; ++rank) {
            const auto route = static_cast<uint32_t>(indices.GetValue(rank * rows + row));
            if (route >= routes)
                return;
            offsets[row][rank] = route * kSlab;
        }
    }

    auto expandedTile = expandedBuf.Get<half>();
    auto sharedTile = sharedBuf.Get<half>();
    auto residualTile = residualBuf.Get<half>();
    auto out = resultBuf.Get<half>();
    const DataCopyParams routedCopy{static_cast<uint16_t>(routes), kSlabBlocks, kSlabBlocks, 0};
    const DataCopyParams tokenCopy{static_cast<uint16_t>(rows), kSlabBlocks, kSlabBlocks, 0};
    const DataCopyParams resultCopy{static_cast<uint16_t>(rows), kSlabBlocks, 0, kSlabBlocks};
    for (uint32_t col = 0; col < kWidth; col += kSlab) {
        DataCopy(expandedTile, expandedGm[col], routedCopy);
        DataCopy(sharedTile, sharedGm[col], tokenCopy);
        DataCopy(residualTile, residualGm[col], tokenCopy);
        Sync<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t point = row * kSlab;
            ReduceSlab(out[point], expandedTile, sharedTile[point], residualTile[point], weights[row * kTopK],
                       gates[row], offsets[row]);
        }
        Sync<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(resultGm[col], out, resultCopy);
        Sync<HardEvent::MTE3_V>(EVENT_ID0);
        Sync<HardEvent::V_MTE2>(EVENT_ID0);
    }
}
