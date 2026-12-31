// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_hc_common.h"

namespace qwen4_a8 {
namespace V = AscendC::MicroAPI;

inline constexpr uint32_t kRowsPerScaleBlock = 32 / sizeof(float);
inline constexpr V::CastTrait kInt16{V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING,
                                     AscendC::RoundMode::CAST_RINT};
inline constexpr V::CastTrait kHalfInteger{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING,
                                           AscendC::RoundMode::CAST_ROUND};

template <uint32_t Width>
__aicore__ inline void QuantizeRow(AscendC::LocalTensor<half> activation, AscendC::LocalTensor<half> integer,
                                   AscendC::LocalTensor<int8_t> codes, AscendC::LocalTensor<float> scale)
{
    using namespace AscendC;
    using namespace qwen4_hc;
    auto* row = reinterpret_cast<__ubuf__ half*>(activation.GetPhyAddr());
    auto* out = reinterpret_cast<__ubuf__ half*>(integer.GetPhyAddr());
    auto* step = reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> maximum;
        V::RegTensor<float> reduced;
        V::RegTensor<float> factor;
        V::Duplicate(maximum, 0.0f, all);
        for (uint16_t column = 0; column < Width; column += kLanes) {
            V::RegTensor<float> value;
            Load(value, row + column, all);
            V::Abs(value, value, all);
            V::Max(maximum, maximum, value, all);
        }
        V::ReduceMax(reduced, maximum, all);
        V::Muls(reduced, reduced, 1.0f / 127.0f, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(step, reduced, first);
        V::Duplicate(factor, reduced, all);
        V::Maxs(factor, factor, 1e-30f, all);
        V::RegTensor<float> ones;
        V::RegTensor<float> invFactor;
        V::Duplicate(ones, 1.0f, all);
        V::Div(invFactor, ones, factor, all);
        if constexpr (Width % (2 * kLanes) == 0) {
            for (uint16_t column = 0; column < Width; column += 2 * kLanes) {
                V::RegTensor<float> v0;
                V::RegTensor<float> v1;
                V::RegTensor<int16_t> i0;
                V::RegTensor<int16_t> i1;
                V::RegTensor<half> r0;
                V::RegTensor<half> r1;
                Load(v0, row + column, all);
                Load(v1, row + column + kLanes, all);
                V::Mul(v0, v0, invFactor, all);
                V::Mul(v1, v1, invFactor, all);
                V::Cast<int16_t, float, kInt16>(i0, v0, all);
                V::Cast<int16_t, float, kInt16>(i1, v1, all);
                V::Cast<half, int16_t, kHalfInteger>(r0, i0, all);
                V::Cast<half, int16_t, kHalfInteger>(r1, i1, all);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(out + column, r0, all);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(out + column + kLanes, r1, all);
            }
        } else {
            for (uint16_t column = 0; column < Width; column += kLanes) {
                V::RegTensor<float> value;
                V::RegTensor<int16_t> i16;
                V::RegTensor<half> rounded;
                Load(value, row + column, all);
                V::Mul(value, value, invFactor, all);
                V::Cast<int16_t, float, kInt16>(i16, value, all);
                V::Cast<half, int16_t, kHalfInteger>(rounded, i16, all);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(out + column, rounded, all);
            }
        }
    }
    PipeBarrier<PIPE_V>();
    Cast(codes, integer, RoundMode::CAST_TRUNC, Width);
}
} // namespace qwen4_a8
