// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_gemv_rows_impl.h"
#include "qwen4_gemv_m1_l1_burst.h"

// NOLINTNEXTLINE(cpp/function-metrics) AscendC kernel ABI requires flat GM_ADDR arguments
extern "C" __global__ __aicore__ void gemv_w4a8_local_lm(GM_ADDR x1, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                         GM_ADDR x2_scale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4GemvRowsTiling);
    GET_TILING_DATA(tiling_data, tiling);
    static_cast<void>(workspace);
    if (tiling_data.m < 1 || tiling_data.m > 4 || tiling_data.k < 256 || tiling_data.k > 4096 ||
        tiling_data.k % 256 != 0 || tiling_data.n < 512 || tiling_data.n > 248320 || tiling_data.n % TILE_N != 0 ||
        tiling_data.groupSize != 128) {
        return;
    }
    if (TILING_KEY_IS(1)) {
        if (gemv_m1_burst::CanUseMultiRowContiguousBurst(tiling_data.m, tiling_data.k, tiling_data.n,
                                                         tiling_data.groupSize)) {
            AscendC::InitSocState();
            gemv_m1_burst::RunMultiRowInterleavedInlineScale(x1, packed_x2, bias, x1_scale, y, tiling_data.m,
                                                             tiling_data.k, tiling_data.n, tiling_data.hasBias);
        }
        return;
    }
    if (TILING_KEY_IS(0)) {
        if (gemv_m1_burst::CanUseMultiRowContiguousBurst(tiling_data.m, tiling_data.k, tiling_data.n,
                                                         tiling_data.groupSize)) {
            AscendC::InitSocState();
            gemv_m1_burst::RunMultiRowContiguousL1Burst(x1, packed_x2, bias, x1_scale, x2_scale, y, tiling_data.m,
                                                        tiling_data.k, tiling_data.n, tiling_data.hasBias);
            return;
        }
        QuantBatchMatmulV4M1Kernel op;
        op.Init(x1, packed_x2, bias, x1_scale, x2_scale, y, tiling_data);
        op.Process();
    }
}
