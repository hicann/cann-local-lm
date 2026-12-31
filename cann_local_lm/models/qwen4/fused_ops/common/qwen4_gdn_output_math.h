// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_hc_common.h"
#include "qwen4_gdn_post_tiling.h"

namespace qwen4_gdn {

__aicore__ inline void ApplyOutput(AscendC::LocalTensor<half> value, AscendC::LocalTensor<half> z,
                                   AscendC::LocalTensor<half> gamma, uint16_t heads, float epsilon)
{
    using namespace qwen4_hc;
    auto* x = reinterpret_cast<__ubuf__ half*>(value.GetPhyAddr());
    auto* gate = reinterpret_cast<__ubuf__ half*>(z.GetPhyAddr());
    auto* gain = reinterpret_cast<__ubuf__ half*>(gamma.GetPhyAddr());
    static_assert(kHeadWidth == 2 * kLanes);
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> scales[2], one;
        Load(scales[0], gain, full);
        Load(scales[1], gain + kLanes, full);
        V::Duplicate(one, 1.0f, first);
        for (uint16_t head = 0; head < heads; ++head) {
            const auto offset = head * kHeadWidth;
            V::RegTensor<float> low, high, mean, inverse, factor;
            Load(low, x + offset, full);
            Load(high, x + offset + kLanes, full);
            V::Mul(low, low, low, full);
            V::Mul(high, high, high, full);
            V::Add(low, low, high, full);
            V::ReduceSum(mean, low, full);
            V::Muls(mean, mean, 1.0f / kHeadWidth, first);
            V::Adds(mean, mean, epsilon, first);
            RefineInverse(inverse, mean, one, first);
            V::Duplicate(factor, inverse, full);
#pragma unroll
            for (uint16_t part = 0; part < 2; ++part) {
                const auto col = offset + part * kLanes;
                V::RegTensor<float> v, l, p;
                Load(v, x + col, full);
                Load(l, gate + col, full);
                V::Mul(v, v, factor, full);
                RoundHalf(v, full);
                V::Mul(v, v, scales[part], full);
                RoundHalf(v, full);
                Sigmoid(p, l, full);
                V::Mul(v, v, p, full);
                Store(x + col, v, full);
            }
        }
    }
}
} // namespace qwen4_gdn
