// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

// tokenizer 模块内部工具（SR20260728001 v0.7）。仅 tokenizer 实现文件包含，
// 不进公共包含路径。提供：严格 UTF-8 校验/解码、wstring↔UTF-8 转换、
// BPE 合并模板（按 merges 优先级）、AddedToken 左最长原文提取。

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cann_local_lm::engine {
namespace tokenizer_detail {

// ── 严格 UTF-8 校验：拒绝空续字节、过长编码、代理对、>U+10FFFF ──────────────
bool ValidUtf8(std::string_view s);

// ── UTF-8 → wstring（码点级；调用方须先 ValidUtf8）─────────────────────────
bool Utf8ToWide(std::string_view s, std::wstring* out);

// ── wstring → UTF-8 ─────────────────────────────────────────────────────────
void WideToUtf8(const std::wstring& ws, std::string* out);

// ── BPE 合并（标准算法）：按 merges 优先级反复合并相邻符号对 ────────────────
// Symbol 为 std::string（BPE 原生字面量路径）或 std::wstring（ByteLevel 映射
// 后的 wtoken 路径，用户拍板口径）。rank 缺失的对不合并。
template <typename Symbol>
void BpeMerge(std::vector<Symbol>* word, const std::map<std::pair<Symbol, Symbol>, int>& ranks)
{
    while (word->size() >= 2) {
        // 每轮找最低秩对（同秩取先出现者）
        int best_rank = -1;
        std::pair<Symbol, Symbol> best;
        for (size_t i = 0; i + 1 < word->size(); ++i) {
            auto it = ranks.find({(*word)[i], (*word)[i + 1]});
            if (it != ranks.end() && (best_rank < 0 || it->second < best_rank)) {
                best_rank = it->second;
                best = it->first;
            }
        }
        if (best_rank < 0) {
            return;
        }
        // 标准 BPE 语义（GPT-2/tokenizers 参考）：一轮合并该对的全部
        // 非重叠出现（从左到右）——逐次合并会在特定 rank 序下分叉（自审发现）
        std::vector<Symbol> out;
        out.reserve(word->size());
        size_t i = 0;
        while (i < word->size()) {
            if (i + 1 < word->size() && (*word)[i] == best.first && (*word)[i + 1] == best.second) {
                Symbol merged = (*word)[i];
                merged += (*word)[i + 1];
                out.push_back(std::move(merged));
                i += 2;
            } else {
                out.push_back((*word)[i]);
                i += 1;
            }
        }
        *word = std::move(out);
    }
}

// ── AddedToken 提取（H-2）：左最长匹配，先于预切分，作用于原文 ──────────────
// added 按 literal 长度降序尝试；输出段落序列（added id 或 原文 span）。
struct AddedSegment {
    bool is_added = false;
    int added_id = 0;
    std::string_view text; // is_added==false 时的原文片段
};

void ExtractAddedTokens(std::string_view text, const std::vector<std::pair<std::string, int>>& added, // (literal, id)
                        std::vector<AddedSegment>* out);

} // namespace tokenizer_detail
} // namespace cann_local_lm::engine
