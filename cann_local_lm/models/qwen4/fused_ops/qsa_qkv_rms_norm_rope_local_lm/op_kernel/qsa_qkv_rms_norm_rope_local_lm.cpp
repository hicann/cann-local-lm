// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_prepare.h"

extern "C" __global__ __aicore__ void qsa_qkv_rms_norm_rope_local_lm(
    GM_ADDR qAndGate, GM_ADDR kProjection, GM_ADDR vProjection, GM_ADDR indexProjection, GM_ADDR rotary, GM_ADDR qGain,
    GM_ADDR kGain, GM_ADDR indexGain, GM_ADDR lastLiveRow, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate,
    GM_ADDR indexQuery, GM_ADDR rawKey, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4QsaPrepareTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    qwen4_prepare::Prepare<true>(qAndGate, kProjection, vProjection, indexProjection, rotary, qGain, kGain, indexGain,
                                 lastLiveRow, query, key, value, gate, indexQuery, rawKey, plan);
}
