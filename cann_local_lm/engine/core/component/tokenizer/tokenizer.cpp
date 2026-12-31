// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/tokenizer/tokenizer.h"
#include "core/component/tokenizer/tokenizer_detail.h"

#include "infra/log.h"

#include <algorithm>
#include <array>
#include <unordered_map>

namespace cann_local_lm::engine {

// ── TokenizerBase 默认 batch_encode（REQ-05：单条失败标记不整批崩）──────────
Status TokenizerBase::batch_encode(const std::vector<std::string>& texts, const EncodeOptions& opts,
                                   std::vector<std::vector<int>>* out)
{
    if (!out) {
        return Status::INVALID_ARGUMENT;
    }
    out->clear();
    out->reserve(texts.size());
    Status first_err = Status::SUCCESS;
    for (const auto& t : texts) {
        std::vector<int> ids;
        const Status e = encode(t, opts, &ids);
        if (!e.ok()) {
            if (first_err.ok()) {
                first_err = e;
            }
            out->push_back({});
        } else {
            out->push_back(std::move(ids));
        }
    }
    // Longest 批量对齐：补 pad 至批内最长（pad id 经派生 special_token_id 取）。
    // 失败条目保持空向量、不参与 padding（外审 F-11：全 pad 行会掩盖"标记失败"）。
    if (opts.padding != EncodeOptions::Padding::Longest || texts.empty()) {
        return first_err;
    }
    const std::optional<int> pad = special_token_id("pad");
    size_t max_len = 0;
    for (const auto& ids : *out) {
        max_len = std::max(max_len, ids.size());
    }
    if (max_len == 0) {
        return first_err;
    }
    if (!pad) {
        return Status::INVALID_ARGUMENT;
    }
    for (auto& ids : *out) {
        if (!ids.empty() && ids.size() < max_len) {
            ids.resize(max_len, *pad);
        }
    }
    return first_err;
}

// ── M-02 Registrar / TokenizerFactory ───────────────────────────────────────
// 注册表为函数局部静态（首次 register_ 时构造，C++11 magic static 线程安全）——
// 注册宏与 create 同在本翻译单元（链接丢弃约束，外审 M2：静态库中未被引用的
// 注册对象可能被链接器丢弃，同 TU 可保证 create 被引用即整 TU 被拉入）。
namespace {

std::unordered_map<Algorithm, Registrar::Ctor>& Registry()
{
    static std::unordered_map<Algorithm, Registrar::Ctor> instance;
    return instance;
}

} // namespace

void Registrar::register_(Algorithm algo, Ctor ctor)
{
    auto& reg = Registry();
    if (reg.find(algo) != reg.end()) {
        // RegistrationConflict：拒绝后者 + WARN（无返回值），保留先注册者（REQ-07 不静默）
        CANN_LLM_LOGW("tokenizer.factory.register.conflict: duplicate algorithm registration rejected");
        return;
    }
    reg.emplace(algo, ctor);
}

Status TokenizerFactory::create(Algorithm algo, const TokenizerConfig& cfg, std::unique_ptr<TokenizerBase>* out)
{
    if (!out) {
        return Status::INVALID_ARGUMENT;
    }
    const auto& reg = Registry();
    if (reg.empty()) {
        // SIOF / 链接丢弃兜底：注册表空 → FATAL log + INVALID_ARGUMENT（不静默）
        CANN_LLM_LOGE("tokenizer.factory.create: empty registry (SIOF or linker dropped registration objects)");
        return Status::INVALID_ARGUMENT;
    }
    const auto it = reg.find(algo);
    if (it == reg.end()) {
        return Status::INVALID_ARGUMENT; // 未注册枚举
    }
    Status st = Status::SUCCESS;
    std::unique_ptr<TokenizerBase> tok = it->second(cfg, &st);
    if (!tok || !st.ok()) {
        return st.ok() ? Status::FAILURE : st; // 加载失败：不发布实例
    }
    *out = std::move(tok);
    return Status::SUCCESS;
}

std::vector<Algorithm> TokenizerFactory::list_registered()
{
    std::vector<Algorithm> algos;
    algos.reserve(Registry().size());
    for (const auto& [algo, _] : Registry()) {
        algos.push_back(algo);
    }
    return algos;
}

// ── M-07 SPMTokenizer 占位桩（sentencepiece 库路径预留，本期不实现）─────────
// create(SPM) 恒 FAILURE（占位加载失败，预期行为非缺陷，D-04）；空 LoadParams
// 直接构造的实例 not-ready，encode/decode 返回 FAILURE（stub 时代语义）。

SPMTokenizer::SPMTokenizer(const TokenizerConfig& cfg, Status* status)
{
    static_cast<void>(cfg);
    if (status) {
        *status = Status::FAILURE; // 占位：.model 加载未实现
    }
}

Status SPMTokenizer::encode(std::string_view text, const EncodeOptions& opts, std::vector<int>* out_ids)
{
    static_cast<void>(text);
    static_cast<void>(opts);
    if (!out_ids) {
        return Status::INVALID_ARGUMENT;
    }
    out_ids->clear();
    return Status::FAILURE; // 占位：not-ready
}

Status SPMTokenizer::decode(const std::vector<int>& ids, const DecodeOptions& opts, std::string* out_text)
{
    static_cast<void>(ids);
    static_cast<void>(opts);
    if (!out_text) {
        return Status::INVALID_ARGUMENT;
    }
    out_text->clear();
    return Status::FAILURE; // 占位：not-ready
}

size_t SPMTokenizer::vocab_size() const { return 0; }

std::optional<int> SPMTokenizer::special_token_id(std::string_view name) const
{
    static_cast<void>(name);
    return std::nullopt;
}

// ── 静态自注册（与 TokenizerFactory::create 同翻译单元——链接丢弃约束）──────
REGISTER_TOKENIZER(Algorithm::BPE, BPETokenizer);
REGISTER_TOKENIZER(Algorithm::Qwen, QwenTokenizer);
REGISTER_TOKENIZER(Algorithm::MiniCPM, MiniCPMTokenizer);
REGISTER_TOKENIZER(Algorithm::SPM, SPMTokenizer);

namespace tokenizer_detail {

bool ValidUtf8(std::string_view s)
{
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const auto* end = p + s.size();
    while (p < end) {
        const unsigned char c = *p;
        if (c < 0x80) {
            ++p;
            continue;
        }
        int len = 0;
        unsigned cp = 0;
        if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
        } else {
            return false;
        } // 0x80-0xBF 孤立续字节 / 0xF8+
        if (p + len > end) {
            return false;
        }
        for (int i = 1; i < len; ++i) {
            const unsigned char cc = p[i];
            if ((cc & 0xC0) != 0x80) {
                return false; // 非续字节
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        constexpr unsigned MIN_CODE_POINT[] = {0, 0, 0x80, 0x800, 0x10000};
        if (cp < MIN_CODE_POINT[len]) {
            return false; // 过长
        }
        if (cp >= 0xD800 && cp <= 0xDFFF) {
            return false; // 代理对
        }
        if (cp > 0x10FFFF) {
            return false;
        }
        p += len;
    }
    return true;
}

bool Utf8ToWide(std::string_view s, std::wstring* out)
{
    out->clear();
    out->reserve(s.size());
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const auto* end = p + s.size();
    while (p < end) {
        const unsigned char c = *p;
        if (c < 0x80) {
            out->push_back(static_cast<wchar_t>(c));
            ++p;
            continue;
        }
        int len = 0;
        unsigned cp = 0;
        if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
        } else {
            return false;
        }
        if (p + len > end) {
            return false;
        }
        for (int i = 1; i < len; ++i) {
            cp = (cp << 6) | (p[i] & 0x3F);
        }
        out->push_back(static_cast<wchar_t>(cp));
        p += len;
    }
    return true;
}

void WideToUtf8(const std::wstring& ws, std::string* out)
{
    out->clear();
    out->reserve(ws.size());
    for (const wchar_t wc : ws) {
        const unsigned cp = static_cast<unsigned>(wc);
        if (cp < 0x80) {
            out->push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
}

void ExtractAddedTokens(std::string_view text, const std::vector<std::pair<std::string, int>>& added, // (literal, id)
                        std::vector<AddedSegment>* out)
{
    out->clear();
    std::vector<size_t> order(added.size());
    for (size_t i = 0; i < added.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(),
              [&added](size_t a, size_t b) { return added[a].first.size() > added[b].first.size(); });

    // Keep the original longest-first tie order within each leading byte.
    std::array<std::vector<size_t>, 256> candidates;
    for (size_t index : order) {
        const auto& literal = added[index].first;
        if (!literal.empty()) {
            candidates[static_cast<unsigned char>(literal.front())].push_back(index);
        }
    }
    size_t start = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        const auto& bucket = candidates[static_cast<unsigned char>(text[pos])];
        const auto it = std::find_if(bucket.begin(), bucket.end(), [&added, text, pos](size_t index) {
            const auto& literal = added[index].first;
            return text.compare(pos, literal.size(), literal) == 0;
        });
        if (it == bucket.end()) {
            ++pos;
            continue;
        }
        if (start < pos) {
            out->push_back({false, 0, text.substr(start, pos - start)});
        }
        out->push_back({true, added[*it].second, {}});
        pos += added[*it].first.size();
        start = pos;
    }
    if (start < text.size()) {
        out->push_back({false, 0, text.substr(start)});
    }
}

} // namespace tokenizer_detail

} // namespace cann_local_lm::engine
