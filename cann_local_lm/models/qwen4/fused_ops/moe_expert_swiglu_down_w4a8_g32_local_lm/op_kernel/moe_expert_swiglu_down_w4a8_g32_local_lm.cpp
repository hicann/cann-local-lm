// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_expert_ranges.h"
#include "qwen4_gate_list_tiling.h"
#include "g32_pipeline.h"
#include "down_stage.h"
#include "gate_stage.h"

namespace {
using namespace AscendC;

constexpr uint32_t kExpertCapacity = 256;
constexpr uint32_t kRouteCapacity = gate::kMaxRoutedRows;
constexpr uint32_t kExpertBatch = gate::kBatch;
constexpr uint32_t kGateA1Bytes = gate::kInput * gate::kCubeM; // 32 KiB
constexpr uint32_t kDownA1Bytes = down::kInput * down::kCubeM; // 8 KiB
constexpr uint32_t kA1CubeBytes = gate::kA2SlotBytes;          // 2 KiB
constexpr uint32_t kSharedA2Bytes = gate::kA2SlotBytes;        // 2 KiB L0A
constexpr uint32_t kWeightBytes = g32::kDepth * g32::kSlotBytes;
constexpr uint32_t kSharedAccumElements = 2 * down::kDotTile; // 32 KiB L0C (double-buffered)
constexpr uint32_t kGateUbBytes = 64 * 1024;
constexpr uint32_t kDownUbBytes = down::kDownUbBytes; // 48 KiB
static_assert(gate::kWeightTile == down::kWeightTile && gate::kA2SlotBytes == down::kA2SlotBytes);
static_assert(gate::kGroups == 64 && down::kGroups == 16 && kExpertBatch == 4);
static_assert(kGateA1Bytes + kDownA1Bytes + kA1CubeBytes + kWeightBytes <= 1024 * 1024);
static_assert(kSharedA2Bytes <= 64 * 1024);
static_assert(2 * gate::kWeightTile <= 32 * 1024);
static_assert(kSharedAccumElements * sizeof(int32_t) <= 128 * 1024);
static_assert(kGateUbBytes + kDownUbBytes + kExpertCapacity * sizeof(int64_t) + 2 * kRouteCapacity * sizeof(float) <=
              128 * 1024);

__aicore__ inline void CopyScales(LocalTensor<float> target, LocalTensor<float> source, uint32_t rows)
{
    auto* dst = reinterpret_cast<__ubuf__ float*>(target.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ float*>(source.GetPhyAddr());
    uint32_t count = rows * 8;
    __VEC_SCOPE__
    {
        auto mask = AscendC::MicroAPI::UpdateMask<float>(count);
        AscendC::MicroAPI::RegTensor<float> value;
        AscendC::MicroAPI::DataCopy(value, src);
        AscendC::MicroAPI::DataCopy(dst, value, mask);
    }
}
} // namespace

extern "C" __global__ __aicore__ void moe_expert_swiglu_down_w4a8_g32_local_lm(GM_ADDR x, GM_ADDR gateWeights,
                                                                               GM_ADDR gateScales, GM_ADDR inputScales,
                                                                               GM_ADDR routes, GM_ADDR downWeights,
                                                                               GM_ADDR downScales, GM_ADDR y,
                                                                               GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4GateListTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (plan.rows == 0 || plan.rows > kRouteCapacity || plan.experts == 0 || plan.experts > kExpertCapacity)
        return;
    InitSocState();

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;
    const auto gateA1 = l1.Alloc<TPosition::A1, int8_t, kGateA1Bytes>();
    const auto downA1 = l1.Alloc<TPosition::A1, int8_t, kDownA1Bytes>();
    const auto a1Cube = l1.Alloc<TPosition::A1, int8_t, kA1CubeBytes>();
    const auto bank = l1.Alloc<TPosition::B1, int8_t, kWeightBytes>();
    const auto sharedA2 = l0a.Alloc<TPosition::A2, int8_t, kSharedA2Bytes>();
    const auto b2 = l0b.Alloc<TPosition::B2, int8_t, 2 * gate::kWeightTile>();
    const auto accum = l0c.Alloc<TPosition::CO1, int32_t, kSharedAccumElements>();
    const auto gateScratch = ub.Alloc<TPosition::VECCALC, int32_t, kGateUbBytes / sizeof(int32_t)>();
    const auto downScratch = ub.Alloc<TPosition::VECCALC, int32_t, kDownUbBytes / sizeof(int32_t)>();
    const auto tokens = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto scaled = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto ranges = ub.Alloc<TPosition::VECCALC, int64_t, kExpertCapacity>();

    GlobalTensor<int8_t> activation, gatePacked, downPacked;
    GlobalTensor<float> gateFactors, downFactors, inputScale;
    GlobalTensor<int64_t> routeData;
    GlobalTensor<half> output;
    activation.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), static_cast<uint64_t>(plan.rows) * gate::kInput);
    gatePacked.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(gateWeights));
    downPacked.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(downWeights));
    gateFactors.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gateScales));
    downFactors.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(downScales));
    inputScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputScales), plan.rows);
    routeData.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes), plan.experts);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(plan.rows) * down::kOutput);
    const uint32_t listRows = plan.rows < plan.experts ? plan.rows : plan.experts;
    DataCopy(ranges, routeData, listRows);
    DataCopy(tokens, inputScale, plan.rows);
    Duplicate(downScratch, int32_t{0}, down::kCubeM * down::kInput / sizeof(int32_t));
    g32::SyncPipe<PIPE_V, PIPE_MTE3>();
    DataCopy(downA1, downScratch.ReinterpretCast<int8_t>(), down::kCubeM * down::kInput);
    g32::SyncPipe<PIPE_MTE3, PIPE_V>();
    g32::SyncPipe<PIPE_MTE2, PIPE_S>();

    uint32_t item = 0;
    auto range = qwen4_expert_ranges::Read(ranges, item);
    for (uint32_t row = 0; row < plan.rows;) {
        if (row == range.end && item + 1 < listRows)
            range = qwen4_expert_ranges::Read(ranges, ++item);
        if (row < range.begin || row >= range.end || range.end > plan.rows || range.expert >= plan.experts)
            break;
        const uint32_t count = range.end - row;
        const uint32_t batch = count < kExpertBatch ? count : kExpertBatch;
        const uint32_t following = row + batch;
        LocalTensor<int8_t> codes;
        LocalTensor<float> scales;
        gate::Produce(activation, gatePacked, gateFactors, tokens[row], gateA1, a1Cube, sharedA2, bank, b2, accum,
                      gateScratch, downScratch, row, range.expert, batch, codes, scales, downPacked, downFactors);
        CopyScales(scaled, scales, batch);
        down::PackLocalA8(downA1, codes, downScratch, batch);
        down::Project(output, scaled, downA1, a1Cube, sharedA2, bank, b2, accum, downScratch, gateScratch, downPacked,
                      downFactors, row, range.expert, batch);
        row = following;
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
