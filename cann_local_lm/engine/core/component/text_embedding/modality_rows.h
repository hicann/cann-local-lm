// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "api/cpp/types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cann_local_lm::engine {

// Request-owned FP16 image rows, ordered like the image placeholders in the prompt.
struct ModalityRows {
    std::vector<std::size_t> positions;
    std::vector<std::uint8_t> bytes;
    std::vector<std::uint32_t> rotary_positions;

    bool Prepare(const Prompt& prompt, const std::vector<TokenId>& ids, int image_token_id, std::size_t hidden);
    bool Apply(void* target, std::size_t capacity, std::size_t hidden, std::size_t begin, std::size_t count) const;

private:
    bool CopyRotaryPositions(const ModalityEmbedding& item, std::size_t count);
};

} // namespace cann_local_lm::engine
