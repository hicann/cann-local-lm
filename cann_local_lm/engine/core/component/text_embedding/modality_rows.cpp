// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/text_embedding/modality_rows.h"
#include "securec.h"

#include <algorithm>
#include <limits>

namespace cann_local_lm::engine {

bool ModalityRows::CopyRotaryPositions(const ModalityEmbedding& item, std::size_t count)
{
    const auto& input = item.embedding;
    if (!input.data || !rotary_positions.empty() || count >= rotary_positions.max_size() ||
        input.size != (count + 1) * sizeof(std::uint32_t)) {
        return false;
    }
    rotary_positions.resize(count + 1);
    if (memcpy_s(rotary_positions.data(), input.size, input.data, input.size) != EOK) {
        return false;
    }
    constexpr auto MAX_POSITION = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
    return rotary_positions.back() <= count && std::all_of(rotary_positions.begin(), rotary_positions.end(),
                                                           [](auto position) { return position <= MAX_POSITION; });
}

bool ModalityRows::Prepare(const Prompt& prompt, const std::vector<TokenId>& ids, int image_token_id,
                           std::size_t hidden)
{
    positions.clear();
    bytes.clear();
    rotary_positions.clear();
    if (image_token_id < 0 || hidden == 0 || hidden > bytes.max_size() / sizeof(std::uint16_t)) {
        return false;
    }
    const std::size_t row_bytes = hidden * sizeof(std::uint16_t);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == static_cast<TokenId>(image_token_id)) {
            positions.push_back(i);
        }
    }
    if (positions.empty() || positions.size() > bytes.max_size() / row_bytes) {
        return false;
    }
    const std::size_t expected = positions.size() * row_bytes;
    for (const auto& item : prompt.embeddings) {
        if (item.tag == ModalityTag::RotaryPositions) {
            if (!CopyRotaryPositions(item, ids.size())) {
                return false;
            }
            continue;
        }
        const auto size = item.embedding.size;
        if (item.tag != ModalityTag::Image || !item.embedding.data || size == 0 || size % row_bytes != 0 ||
            size > expected - bytes.size()) {
            return false;
        }
        const auto* data = static_cast<const std::uint8_t*>(item.embedding.data);
        bytes.insert(bytes.end(), data, data + size);
    }
    return bytes.size() == expected;
}

bool ModalityRows::Apply(void* target, std::size_t capacity, std::size_t hidden, std::size_t begin,
                         std::size_t count) const
{
    if (!target || !hidden || hidden > capacity / sizeof(std::uint16_t)) {
        return false;
    }
    const std::size_t row_bytes = hidden * sizeof(std::uint16_t);
    if (count > capacity / row_bytes || positions.size() > bytes.size() / row_bytes) {
        return false;
    }
    auto* data = static_cast<std::uint8_t*>(target);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (positions[i] >= begin && positions[i] - begin < count) {
            const auto offset = (positions[i] - begin) * row_bytes;
            if (memcpy_s(data + offset, capacity - offset, bytes.data() + i * row_bytes, row_bytes) != EOK) {
                return false;
            }
        }
    }
    return true;
}

} // namespace cann_local_lm::engine
