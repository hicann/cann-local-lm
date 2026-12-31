// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_compress.h"

extern "C" __global__ __aicore__ void qsa_index_key_compress_local_lm(GM_ADDR raw, GM_ADDR tail, GM_ADDR rotary,
                                                                      GM_ADDR gain, GM_ADDR extent, GM_ADDR lastLiveRow,
                                                                      GM_ADDR patches, GM_ADDR checkpoints,
                                                                      GM_ADDR appendInfo, GM_ADDR workspace,
                                                                      GM_ADDR tiling)
{
    using namespace AscendC;
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4QsaCompressTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    qwen4_compress::Compress(raw, tail, rotary, gain, extent, lastLiveRow, patches, checkpoints, appendInfo, plan);
}
