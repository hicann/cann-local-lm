// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_hc_common.h"
#include "qwen4_qsa_prefill_contract.h"

namespace qwen4_qsa {
using AscendC::LocalTensor;
using qwen4_hc::Load;
using qwen4_hc::RoundHalf;
using qwen4_hc::Store;
namespace V = AscendC::MicroAPI;

__aicore__ inline void Rotate(LocalTensor<half> normalized, LocalTensor<half> rotary)
{
    static_assert(kRotaryWidth == 64);
    constexpr auto halfWidth = kRotaryWidth / 2;
    auto* dst = reinterpret_cast<__ubuf__ half*>(normalized.GetPhyAddr());
    auto* rope = reinterpret_cast<__ubuf__ half*>(rotary.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float, V::MaskPattern::VL32>();
        V::RegTensor<float> a, b, c, s, p, q;
        Load(a, dst, mask);
        Load(b, dst + halfWidth, mask);
        Load(c, rope, mask);
        Load(s, rope + kRotaryWidth, mask);
        V::Mul(p, a, c, mask);
        V::Mul(q, b, s, mask);
        RoundHalf(p, mask);
        RoundHalf(q, mask);
        V::Sub(p, p, q, mask);
        Store(dst, p, mask);
        Load(c, rope + halfWidth, mask);
        Load(s, rope + kRotaryWidth + halfWidth, mask);
        V::Mul(p, b, c, mask);
        V::Mul(q, a, s, mask);
        RoundHalf(p, mask);
        RoundHalf(q, mask);
        V::Add(p, p, q, mask);
        Store(dst + halfWidth, p, mask);
    }
}
} // namespace qwen4_qsa
