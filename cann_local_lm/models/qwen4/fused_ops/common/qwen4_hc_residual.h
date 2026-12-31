// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_hc_common.h"

namespace qwen4_hc {
template <uint16_t Streams>
__aicore__ inline void AddResidual(AscendC::LocalTensor<half> residual, AscendC::LocalTensor<half> layer,
                                   AscendC::LocalTensor<float> gate)
{
    auto* x = reinterpret_cast<__ubuf__ half*>(residual.GetPhyAddr());
    auto* update = reinterpret_cast<__ubuf__ half*>(layer.GetPhyAddr());
    auto* g = reinterpret_cast<__ubuf__ float*>(gate.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        for (uint16_t stream = 0; stream < Streams; ++stream) {
            V::RegTensor<float> weight;
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(weight, g + stream);
            for (uint16_t col = 0; col < kHidden; col += kLanes) {
                const auto offset = stream * kHidden + col;
                V::RegTensor<float> value, scaled;
                Load(value, x + offset, mask);
                Load(scaled, update + col, mask);
                V::Mul(scaled, scaled, weight, mask);
                RoundHalf(scaled, mask);
                V::Add(value, value, scaled, mask);
                Store(x + offset, value, mask);
            }
        }
    }
}
} // namespace qwen4_hc
