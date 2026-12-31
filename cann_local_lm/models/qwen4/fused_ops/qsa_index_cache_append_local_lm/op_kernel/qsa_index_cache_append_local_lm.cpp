// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_decode_contract.h"
#include "qwen4_hc_common.h"
#include "qsa_index_cache_append_tiling.h"

#include "qwen4_index_append.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void qsa_index_cache_append_local_lm(GM_ADDR update, GM_ADDR history, GM_ADDR extent,
                                                                      GM_ADDR lastLiveRow, GM_ADDR valid,
                                                                      GM_ADDR kvRange, GM_ADDR length,
                                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(QsaIndexCacheAppendTilingData);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    qwen4_index_append::Append(update, history, extent, lastLiveRow, valid, kvRange, length, plan);
}
