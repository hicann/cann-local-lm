// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cce_aicore_intrinsics.h>
#include "kernel_operator.h"

// Reads NPU-written control scalars (valid_kv_length[1] int64, anchor[2] int32) via MTE2 DataCopyPad into UB
// followed by immediate MTE2_S sync, bypassing the AI Core scalar D-cache to prevent stale scalar reads.
__aicore__ inline void Qwen4ReadControlScalars(GM_ADDR validKvLengthAddr, GM_ADDR anchorAddr, uint32_t capacity,
                                               uint32_t& validOut, uint32_t& prefixOut, uint32_t& liveOut)
{
    using namespace AscendC;
    LocalMemAllocator<Hardware::UB> ctrlUb;
    auto ctrlI32 = ctrlUb.Alloc<TPosition::VECCALC, int32_t, 16U>(); // 64B: [0..7] valid_kv_length, [8..15] anchor
    GlobalTensor<int64_t> validGm;
    validGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(validKvLengthAddr), 1);
    GlobalTensor<int32_t> anchorGm;
    anchorGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(anchorAddr), 2);
    const DataCopyExtParams cp8{1U, 8U, 0U, 0U, 0U};
    DataCopyPad(ctrlI32.ReinterpretCast<int64_t>(), validGm, cp8, DataCopyPadExtParams<int64_t>());
    DataCopyPad(ctrlI32[8U], anchorGm, cp8, DataCopyPadExtParams<int32_t>());
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t rawValid = ctrlI32.ReinterpretCast<int64_t>().GetValue(0);
    validOut = (rawValid <= 0) ?
                   0U :
                   (rawValid < static_cast<int64_t>(capacity) ? static_cast<uint32_t>(rawValid) : capacity);
    prefixOut = static_cast<uint32_t>(ctrlI32.GetValue(8));
    liveOut = static_cast<uint32_t>(ctrlI32.GetValue(9));
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline uint32_t Qwen4ValidKvLength(GM_ADDR address, uint32_t capacity)
{
    using namespace AscendC;
    LocalMemAllocator<Hardware::UB> ctrlUb;
    auto ctrlI64 = ctrlUb.Alloc<TPosition::VECCALC, int64_t, 4U>(); // 32B
    GlobalTensor<int64_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(address), 1);
    const DataCopyExtParams cp8{1U, 8U, 0U, 0U, 0U};
    DataCopyPad(ctrlI64, input, cp8, DataCopyPadExtParams<int64_t>());
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t value = ctrlI64.GetValue(0);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    return value <= 0 ? 0U : (value < static_cast<int64_t>(capacity) ? static_cast<uint32_t>(value) : capacity);
}
