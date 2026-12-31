// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_qsa_rope.h"

namespace qwen4_qsa {
using qwen4_hc::RefineInverse;
inline constexpr uint32_t kLanes = 64;

template <uint32_t Width>
__aicore__ inline void Normalize(LocalTensor<half> local, LocalTensor<half> gain, float epsilon)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(local.GetPhyAddr());
    auto* w = reinterpret_cast<__ubuf__ half*>(gain.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> data[Width / kLanes], sum, x, mean, inverse, broadcast, one;
        V::Duplicate(sum, 0.0f, mask);
#pragma unroll
        for (uint16_t p = 0; p < Width / kLanes; ++p) {
            Load(data[p], dst + p * kLanes, mask);
            V::Mul(x, data[p], data[p], mask);
            V::Add(sum, sum, x, mask);
        }
        V::ReduceSum(mean, sum, mask);
        V::Muls(mean, mean, 1.0f / Width, first);
        V::Adds(mean, mean, epsilon, first);
        V::Duplicate(one, 1.0f, first);
        RefineInverse(inverse, mean, one, first);
        V::Duplicate(broadcast, inverse, mask);
#pragma unroll
        for (uint16_t p = 0; p < Width / kLanes; ++p) {
            V::RegTensor<float> scale;
            Load(scale, w + p * kLanes, mask);
            V::Adds(scale, scale, 1.0f, mask);
            V::Mul(x, data[p], broadcast, mask);
            V::Mul(x, x, scale, mask);
            Store(dst + p * kLanes, x, mask);
        }
    }
}
} // namespace qwen4_qsa
