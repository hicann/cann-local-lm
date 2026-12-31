// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_index_select.h"

extern "C" __global__ __aicore__ void qsa_index_top_k_prefill_local_lm(GM_ADDR q, GM_ADDR k, GM_ADDR valid_tokens,
                                                                       GM_ADDR last_live_row, GM_ADDR group_bits,
                                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    AscendC::InitSocState();
#ifdef __CCE_AICORE__
    // Keep the first vector region 32-byte aligned in the CANN 9.3.0 Release object.
    asm volatile("");
#endif
    REGISTER_TILING_DEFAULT(QsaIndexTopKPrefillTilingData);
    GET_TILING_DATA(plan, tiling);
    if (GetBlockIdx() != 0U) {
        return;
    }
    if (q == nullptr || k == nullptr || valid_tokens == nullptr || group_bits == nullptr) {
        return;
    }
    uint32_t liveRows = plan.rows;
    if (plan.hasLastLive != 0U && last_live_row != nullptr) {
        const int32_t lastIdx = ReadControlScalarI32(last_live_row);
        if (lastIdx < 0) {
            liveRows = 0U;
        } else {
            const uint32_t cap = static_cast<uint32_t>(lastIdx) + 1U;
            liveRows = (cap < plan.rows) ? cap : plan.rows;
        }
    }
    if (liveRows == 0U) {
        return;
    }
    static_cast<void>(workspace);
    Run(q, k, valid_tokens, group_bits, plan, liveRows,
        ScanMaxCompleteGroups(valid_tokens, plan.rows, plan.groups, liveRows));
}
