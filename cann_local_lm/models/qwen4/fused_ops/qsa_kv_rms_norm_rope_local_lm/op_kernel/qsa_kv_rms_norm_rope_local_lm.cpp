// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_prepare_common.h"

extern "C" __global__ __aicore__ void qsa_kv_rms_norm_rope_local_lm(GM_ADDR keys, GM_ADDR values, GM_ADDR index,
                                                                    GM_ADDR rotary, GM_ADDR gain, GM_ADDR lastLiveRow,
                                                                    GM_ADDR keyOut, GM_ADDR valueOut, GM_ADDR rawOut,
                                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    using namespace qwen4_qsa;
    using qwen4_hc::Fence;
    using qwen4_hc::HalfTensor;
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4QsaPrepareTiling);
    GET_TILING_DATA(plan, tiling);
    (void)workspace;
    if ((plan.rows == 0U) || (keys == nullptr) || (values == nullptr) || (index == nullptr) || (rotary == nullptr) ||
        (gain == nullptr) || (keyOut == nullptr) || (valueOut == nullptr) || (rawOut == nullptr)) {
        return;
    }

    LocalMemAllocator<Hardware::UB> ub;
    auto key = ub.Alloc<half>(kHeadWidth);
    auto value = ub.Alloc<half>(kHeadWidth);
    auto uncompressed = ub.Alloc<half>(kIndexWidth);
    auto rope = ub.Alloc<half>(2 * kRotaryWidth);
    auto localGain = ub.Alloc<half>(kHeadWidth);
    auto liveUb = ub.Alloc<int32_t>(8U);

    uint32_t liveRows = plan.rows;
    if ((plan.reserved != 0U) && (lastLiveRow != nullptr)) {
        GlobalTensor<int32_t> liveGm;
        liveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyExtParams liveParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(liveUb, liveGm, liveParams, DataCopyPadExtParams<int32_t>());
        Fence<HardEvent::MTE2_S>();
        const int32_t last = liveUb.GetValue(0);
        if ((last >= 0) && (static_cast<uint32_t>(last) < plan.rows)) {
            liveRows = static_cast<uint32_t>(last) + 1U;
        }
    }

    const uint32_t totalSlots = plan.rows * kKvHeads;
    const uint32_t liveSlots = liveRows * kKvHeads;
    auto k = HalfTensor(keys, static_cast<uint64_t>(totalSlots) * kHeadWidth);
    auto v = HalfTensor(values, static_cast<uint64_t>(totalSlots) * kHeadWidth);
    auto grouped = HalfTensor(index, static_cast<uint64_t>(plan.rows) * plan.indexStride);
    auto factors = HalfTensor(rotary, static_cast<uint64_t>(plan.rows) * 2 * kRotaryWidth);
    auto gamma = HalfTensor(gain, kHeadWidth);
    auto ko = HalfTensor(keyOut, static_cast<uint64_t>(totalSlots) * kHeadWidth);
    auto vo = HalfTensor(valueOut, static_cast<uint64_t>(totalSlots) * kHeadWidth);
    auto raw = HalfTensor(rawOut, static_cast<uint64_t>(plan.rows) * kIndexWidth);
    DataCopy(localGain, gamma, kHeadWidth);
    for (uint32_t i = GetBlockIdx(); i < liveSlots; i += GetBlockNum()) {
        const uint32_t row = i / kKvHeads;
        const uint32_t head = i % kKvHeads;
        const uint64_t out = (static_cast<uint64_t>(head) * plan.rows + row) * kHeadWidth;
        DataCopy(key, k[static_cast<uint64_t>(i) * kHeadWidth], kHeadWidth);
        DataCopy(value, v[static_cast<uint64_t>(i) * kHeadWidth], kHeadWidth);
        DataCopy(rope, factors[static_cast<uint64_t>(row) * 2 * kRotaryWidth], 2 * kRotaryWidth);
        if (head == 0) {
            DataCopy(uncompressed, grouped[static_cast<uint64_t>(row) * plan.indexStride + kIndexHeads * kIndexWidth],
                     kIndexWidth);
        }
        Fence<HardEvent::MTE2_V>();
        Normalize<kHeadWidth>(key, localGain, plan.epsilon);
        PipeBarrier<PIPE_V>();
        Rotate(key, rope);
        Fence<HardEvent::V_MTE3>();
        DataCopy(ko[out], key, kHeadWidth);
        DataCopy(vo[out], value, kHeadWidth);
        if (head == 0)
            DataCopy(raw[static_cast<uint64_t>(row) * kIndexWidth], uncompressed, kIndexWidth);
        Fence<HardEvent::MTE3_MTE2>();
    }
    PipeBarrier<PIPE_MTE3>();
}
