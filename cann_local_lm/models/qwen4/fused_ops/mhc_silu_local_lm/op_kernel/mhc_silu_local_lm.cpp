// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_common.h"

namespace {
using namespace AscendC;
using namespace qwen4_hc;

__simd_vf__ inline void ApplyMhcSiluVf(__ubuf__ half* x)
{
    auto mask = V::CreateMask<float>();
    for (uint16_t col = 0; col < kRank; col += kLanes) {
        V::RegTensor<float> scaled;
        V::RegTensor<float> sigmoid;
        Load(scaled, x + col, mask);
        V::Muls(scaled, scaled, 1.0f / kStreams, mask);
        RoundHalf(scaled, mask);
        Sigmoid(sigmoid, scaled, mask);
        V::Mul(scaled, scaled, sigmoid, mask);
        Store(x + col, scaled, mask);
    }
}
} // namespace

extern "C" __global__ __aicore__ void mhc_silu_local_lm(GM_ADDR logits, GM_ADDR activation, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4HcProjectionTiling);
    GET_TILING_DATA(data, tiling);
    static_cast<void>(workspace);
    auto x = HalfTensor(logits, static_cast<uint64_t>(data.rows) * data.stride);
    auto y = HalfTensor(activation, static_cast<uint64_t>(data.rows) * kRank);
    LocalMemAllocator<Hardware::UB> ub;
    auto local = ub.Alloc<half>(kRank);
    auto* ptr = reinterpret_cast<__ubuf__ half*>(local.GetPhyAddr());
    for (uint32_t row = GetBlockIdx(); row < data.rows; row += GetBlockNum()) {
        DataCopy(local, x[static_cast<uint64_t>(row) * data.stride], kRank);
        Fence<HardEvent::MTE2_V>();
        VF_CALL<ApplyMhcSiluVf>(ptr);
        Fence<HardEvent::V_MTE3>();
        DataCopy(y[static_cast<uint64_t>(row) * kRank], local, kRank);
        Fence<HardEvent::MTE3_MTE2>();
    }
}
