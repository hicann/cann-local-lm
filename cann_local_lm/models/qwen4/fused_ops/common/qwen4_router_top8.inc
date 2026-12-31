// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


// FP32 quotient correction from v68 emoe_df2_5l_v64.cpp. Keep numerator
// and quotient distinct for the residual before rounding the route to FP16.
__simd_callee__ inline void DivideRoute(Reg::RegTensor<float>& q,
        Reg::RegTensor<float>& a, Reg::RegTensor<float>& b, Reg::MaskReg& m) {
    Reg::RegTensor<float> qh, ql, bh, bl, rem, prod;
    Reg::Div(q, a, b, m);
    Reg::Muls(qh, q, 4097.0f, m);
    Reg::Sub(ql, qh, q, m);
    Reg::Sub(qh, qh, ql, m);
    Reg::Sub(ql, q, qh, m);
    Reg::Muls(bh, b, 4097.0f, m);
    Reg::Sub(bl, bh, b, m);
    Reg::Sub(bh, bh, bl, m);
    Reg::Sub(bl, b, bh, m);
    Reg::Mul(prod, qh, bh, m);
    Reg::Sub(rem, a, prod, m);
    Reg::Mul(prod, ql, bh, m);
    Reg::Sub(rem, rem, prod, m);
    Reg::Mul(prod, qh, bl, m);
    Reg::Sub(rem, rem, prod, m);
    Reg::Mul(prod, ql, bl, m);
    Reg::Sub(rem, rem, prod, m);
    Reg::Div(rem, rem, b, m);
    Reg::Add(q, q, rem, m);
}

// Use the same left-to-right FP32 accumulation as the standalone router.
// Only eight live lanes are stored, so each row occupies one 32-byte block.
__aicore__ inline void NormalizeTop8(__ubuf__ float* values, __ubuf__ float* scores)
{
    __VEC_SCOPE__ {
        uint32_t count = 8;
        auto mask = Reg::UpdateMask<float>(count);
        Reg::RegTensor<float> x, maximum;
        Reg::LoadAlign(x, values);
        Reg::Duplicate(maximum, x, mask);
        Reg::Sub(x, x, maximum, mask);
        Reg::Exp(x, x, mask);
        Reg::StoreAlign(values, x, mask);
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__ {
        uint32_t count = 8;
        auto mask = Reg::UpdateMask<float>(count);
        Reg::RegTensor<float> x, total, term;
        Reg::LoadAlign(x, values);
        Reg::Duplicate(total, 0.0f, mask);
        #pragma unroll
        for (uint16_t i = 0; i < 8; ++i) {
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term, values + i);
            Reg::Add(total, total, term, mask);
        }
        Reg::RegTensor<float> quotient;
        DivideRoute(quotient, x, total, mask);
        Reg::StoreAlign(scores, quotient, mask);
    }
}
#ifndef QWEN4_ONCHIP_MOE
// Match the ordered scan for exceptional rows. A NaN wins only if it
// is the first unused input. Retiring indices separately preserves ties
// when all remaining logits are negative infinity.
__attribute__((noinline)) __aicore__ void RankExceptional(
    __ubuf__ float* logits, __ubuf__ float* best, __ubuf__ int32_t* ids)
{
    __VEC_SCOPE__ {
        auto all = Reg::CreateMask<float>();
        Reg::RegTensor<float> values[4], floor, nanValue;
        Reg::RegTensor<int32_t> index[4], invalid;
        Reg::MaskReg nan[4];
        Reg::Duplicate(floor, -__builtin_inff(), all);
        Reg::Duplicate(nanValue, __builtin_nanf(""), all);
        Reg::Duplicate(invalid, static_cast<int32_t>(kExperts), all);
#pragma unroll
        for (uint16_t part = 0; part < 4; ++part) {
            Reg::Arange(index[part], static_cast<int32_t>(part * kLanes));
            Reg::LoadAlign(values[part], logits + part * kLanes);
            Reg::Compare<float, CMPMODE::NE>(nan[part], values[part], values[part], all);
            Reg::Select(values[part], floor, values[part], nan[part]);
        }
        Reg::UnalignReg packedValues, packedIndices;
        for (uint16_t rank = 0; rank < kTopK; ++rank) {
            Reg::RegTensor<float> maximum = floor;
            Reg::RegTensor<int32_t> first = invalid, firstNan = invalid, winner = invalid;
            Reg::RegTensor<int32_t> candidate;
            Reg::MaskReg pick;
#pragma unroll
            for (uint16_t part = 0; part < 4; ++part) {
                Reg::Max(maximum, maximum, values[part], all);
                Reg::Min(first, first, index[part], all);
                Reg::Select(candidate, index[part], invalid, nan[part]);
                Reg::Min(firstNan, firstNan, candidate, all);
            }
            Reg::ReduceMax(maximum, maximum, all);
            Reg::Duplicate(maximum, maximum, all);
#pragma unroll
            for (uint16_t part = 0; part < 4; ++part) {
                Reg::Compare<float, CMPMODE::EQ>(pick, values[part], maximum, all);
                Reg::Select(candidate, index[part], invalid, pick);
                Reg::Min(winner, winner, candidate, all);
            }
            Reg::ReduceMin(first, first, all);
            Reg::ReduceMin(firstNan, firstNan, all);
            Reg::ReduceMin(winner, winner, all);
            Reg::Compare<int32_t, CMPMODE::EQ>(pick, first, firstNan, all);
            Reg::Select(winner, first, winner, pick);
            Reg::Select(maximum, nanValue, maximum, pick);
            Reg::DataCopyUnAlign(best, maximum, packedValues, 1);
            Reg::DataCopyUnAlign(ids, winner, packedIndices, 1);
            Reg::Duplicate(winner, winner, all);
#pragma unroll
            for (uint16_t part = 0; part < 4; ++part) {
                Reg::Compare<int32_t, CMPMODE::EQ>(pick, index[part], winner, all);
                Reg::Select(values[part], floor, values[part], pick);
                Reg::Select(index[part], invalid, index[part], pick);
            }
        }
        Reg::DataCopyUnAlignPost(best, packedValues, 0);
        Reg::DataCopyUnAlignPost(ids, packedIndices, 0);
    }
}
#endif
