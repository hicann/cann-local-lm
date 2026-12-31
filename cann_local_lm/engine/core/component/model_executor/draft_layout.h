// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cann_local_lm::engine {

struct DraftLayout {
    bool configured = false;
    bool trailing = true;
    int anchor_row = -1;
    int logits_row = -1;
    int32_t padding_token_id = -1;
};

struct DraftRows {
    int first = 0;
    int count = 0;
    int anchor = 0;
    int logits = 0;
};

template <class Json>
bool ReadDraftLayout(const Json& object, DraftLayout& layout)
{
    if (!object.is_object()) {
        return false;
    }
    for (const auto* key : {"valid_rows", "anchor_row", "logits_row", "padding_token_id"}) {
        if (!object.contains(key)) {
            return false;
        }
    }
    if (!object["valid_rows"].is_string()) {
        return false;
    }
    const auto rows = object["valid_rows"].template get<std::string>();
    if (rows != "leading" && rows != "trailing") {
        return false;
    }
    DraftLayout parsed;
    parsed.trailing = rows == "trailing";
    for (const auto& field : {std::pair<const char*, int*>{"anchor_row", &parsed.anchor_row},
                              {"logits_row", &parsed.logits_row},
                              {"padding_token_id", &parsed.padding_token_id}}) {
        const auto& value = object[field.first];
        if (!value.is_number_integer() || (value.is_number_unsigned() && value.template get<uint64_t>() > INT32_MAX)) {
            return false;
        }
        const auto number = value.template get<int64_t>();
        if (number < -1 || number > INT32_MAX) {
            return false;
        }
        *field.second = static_cast<int>(number);
    }
    if (parsed.padding_token_id < 0) {
        return false;
    }
    parsed.configured = true;
    layout = parsed;
    return true;
}

inline DraftRows CandidateDraftRows(const DraftLayout& layout, int rows, int count)
{
    const int first = layout.trailing ? rows - count : 0;
    const int anchor = layout.anchor_row < 0 ? first : layout.anchor_row;
    const int logits = layout.logits_row < 0 ? first : layout.logits_row;
    return {first, count, anchor, logits};
}

inline bool ResolveDraftRows(const DraftLayout& layout, int rows, int count, DraftRows& result)
{
    if (!layout.configured || count <= 0 || count > rows) {
        return false;
    }
    const auto candidate = CandidateDraftRows(layout, rows, count);
    const bool valid = candidate.anchor < rows && candidate.logits <= rows - count;
    result = valid ? candidate : result;
    return valid;
}

template <class Token>
bool AssembleDraftTokens(const DraftLayout& layout, int rows, int count, Token anchor,
                         std::pair<Token, std::vector<Token>*> mask_and_output)
{
    DraftRows plan;
    if (!mask_and_output.second || !ResolveDraftRows(layout, rows, count, plan)) {
        return false;
    }
    std::vector<Token> tokens(static_cast<std::size_t>(rows), static_cast<Token>(layout.padding_token_id));
    for (int row = plan.first; row < plan.first + plan.count; ++row) {
        tokens[static_cast<std::size_t>(row)] = mask_and_output.first;
    }
    tokens[static_cast<std::size_t>(plan.anchor)] = anchor;
    *mask_and_output.second = std::move(tokens);
    return true;
}

} // namespace cann_local_lm::engine
