// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "qwen4_qsa_prefill_contract.h"

namespace qsa_gate {
using namespace AscendC;
namespace V = MicroAPI;
constexpr uint32_t kWidth = qwen4_qsa::kQueryHeads * qwen4_qsa::kHeadWidth;
constexpr uint32_t kRows = 2U;
constexpr uint32_t kTile = kRows * kWidth;
constexpr uint32_t kScaleRows = 32U;
constexpr V::CastTrait kEven{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kOdd{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kRound{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <uint32_t RowBatch>
__simd_vf__ inline void GateRows(__ubuf__ half* attention, __ubuf__ half* gate, __ubuf__ float* scales)
{
    auto hm = V::CreateMask<half>();
    auto fm = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();
    V::RegTensor<half> lower;
    V::RegTensor<half> one;
    V::RegTensor<half> high;
    V::RegTensor<half> low;
    V::Duplicate(lower, static_cast<half>(-10.5f), hm);
    V::Duplicate(one, static_cast<half>(1.0f), hm);
    V::Duplicate(high, static_cast<half>(127.0f), hm);
    V::Duplicate(low, static_cast<half>(-127.0f), hm);
    for (uint16_t row = 0U; row < static_cast<uint16_t>(RowBatch); ++row) {
        V::RegTensor<half> peak;
        V::RegTensor<half> x;
        V::RegTensor<half> g;
        V::RegTensor<half> d;
        V::RegTensor<half> sigmoid;
        V::RegTensor<half> magnitude;
        V::Duplicate(peak, static_cast<half>(0.0f), hm);
        for (uint16_t col = 0U; col < static_cast<uint16_t>(kWidth); col += 128U) {
            const uint32_t offset = static_cast<uint32_t>(row) * kWidth + col;
            V::LoadAlign(x, attention + offset);
            V::LoadAlign(g, gate + offset);
            V::Max(g, g, lower, hm);
            V::Muls(g, g, static_cast<half>(-1.0f), hm);
            V::Exp(d, g, hm);
            V::Add(d, d, one, hm);
            vrec(sigmoid, d, hm, __cce_simd::MODE_ZEROING);
            V::Mul(x, x, sigmoid, hm);
            V::StoreAlign(attention + offset, x, hm);
            V::Abs(magnitude, x, hm);
            V::Max(peak, peak, magnitude, hm);
        }
        V::RegTensor<float> even;
        V::RegTensor<float> odd;
        V::RegTensor<float> scale;
        V::RegTensor<float> divisor;
        V::RegTensor<float> inverse;
        V::Cast<float, half, kEven>(even, peak, hm);
        V::Cast<float, half, kOdd>(odd, peak, hm);
        V::Max(even, even, odd, fm);
        V::ReduceMax(scale, even, fm);
        V::Muls(scale, scale, 1.0f / 127.0f, first);
        V::StoreAlign<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(scales + row, scale, first);
        V::Duplicate(divisor, 1e-30f, first);
        V::Max(scale, scale, divisor, first);
        V::Duplicate(divisor, 1.0f, first);
        V::Div(inverse, divisor, scale, first);
        V::RegTensor<half> reciprocal;
        V::Cast<half, float, kRound>(reciprocal, inverse, first);
        V::Duplicate<half, V::HighLowPart::LOWEST>(reciprocal, reciprocal, hm);
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        for (uint16_t col = 0U; col < static_cast<uint16_t>(kWidth); col += 128U) {
            const uint32_t offset = static_cast<uint32_t>(row) * kWidth + col;
            V::LoadAlign(x, attention + offset);
            V::Mul(x, x, reciprocal, hm);
            V::Max(x, x, low, hm);
            V::Min(x, x, high, hm);
            V::StoreAlign(gate + offset, x, hm);
        }
    }
}
} // namespace qsa_gate
