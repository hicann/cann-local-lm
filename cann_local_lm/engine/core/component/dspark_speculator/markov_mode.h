// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <string>

namespace cann_local_lm::engine {

enum class MarkovMode { Int8, Fp16Full, Fp16Pruned };

template <class Json>
bool ReadMarkovMode(const Json& object, MarkovMode& mode)
{
    const auto field = object.find("markov_mode");
    if (field == object.end()) {
        return true;
    }
    if (!field->is_string()) {
        return false;
    }
    const auto value = field->template get<std::string>();
    if (value == "int8") {
        mode = MarkovMode::Int8;
    } else if (value == "fp16_full") {
        mode = MarkovMode::Fp16Full;
    } else if (value == "fp16_pruned") {
        mode = MarkovMode::Fp16Pruned;
    } else {
        return false;
    }
    return true;
}

inline bool ValidMarkovMode(MarkovMode mode, int rank, int threads)
{
    constexpr int FP16_RANK = 256;
    return rank > 0 && threads > 0 &&
           (mode == MarkovMode::Int8 || (rank == FP16_RANK && ((mode == MarkovMode::Fp16Full && threads <= 2) ||
                                                               (mode == MarkovMode::Fp16Pruned && threads <= 8))));
}

} // namespace cann_local_lm::engine
