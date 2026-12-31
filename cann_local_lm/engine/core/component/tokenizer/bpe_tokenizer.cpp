// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/tokenizer/tokenizer.h"
#include "core/component/tokenizer/tokenizer_detail.h"
#include "infra/log.h" // CANN_LLM_LOGW（meta id 冲突告警）

#include <array>
#include <cstdio>

namespace cann_local_lm::engine {

// ── M-03 BPETokenizer（手写 BPE，服务 gemma4；不依赖 sentencepiece）──────────
// 流水线（按 tokenizer.json 实物语义，v0.7）：AddedToken Trie 提取（原文，先于
// 归一化/预切分）→ UTF-8 校验 → Replace 归一（实物 normalizer：" "→"▁"）→
// Split(" ", MergedWithPrevious) 预切分（归一后无空格，等效整段单 piece）→
// BPE 合并（原生 Unicode 字面量字符串域，无 ByteLevel 字节映射）→ id 查表
// （miss→byte_fallback "<0xXX>" / unk）→ special 注入（M-06 零注入缺省）。
// 解码：字面量拼接 + ▁→" " 还原 + ByteFallback(<0xXX>→字节) 展开。

namespace {

// "<0xXX>" 字节回退字面量（byte_fallback；XX 为两位大写十六进制）
std::string ByteFallbackLiteral(unsigned char b)
{
    std::array<char, 8> buf{};
    static const char* hex = "0123456789ABCDEF";
    buf[0] = '<';
    buf[1] = '0';
    buf[2] = 'x';
    buf[3] = hex[(b >> 4) & 0xF];
    buf[4] = hex[b & 0xF];
    buf[5] = '>';
    return std::string(buf.data(), 6);
}

bool ParseByteFallbackLiteral(std::string_view lit, unsigned char* out)
{
    if (lit.size() != 6 || lit[0] != '<' || lit[1] != '0' || lit[2] != 'x' || lit[5] != '>') {
        return false;
    }
    auto hexval = [](char c) -> int {
        if (c >= '0' && c <= '9') {
            return c - '0';
        }
        if (c >= 'A' && c <= 'F') {
            return c - 'A' + 10;
        }
        if (c >= 'a' && c <= 'f') {
            return c - 'a' + 10;
        }
        return -1;
    };
    const int hi = hexval(lit[3]);
    const int lo = hexval(lit[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    *out = static_cast<unsigned char>((hi << 4) | lo);
    return true;
}

std::string ReplaceAll(std::string_view s, std::string_view from, std::string_view to)
{
    if (from.empty()) {
        return std::string(s);
    }
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t hit = s.find(from, pos);
        if (hit == std::string_view::npos) {
            out.append(s.substr(pos));
            break;
        }
        out.append(s.substr(pos, hit - pos));
        out.append(to);
        pos = hit + from.size();
    }
    return out;
}

} // namespace

BPETokenizer::BPETokenizer(const TokenizerConfig& cfg, Status* status)
{
    VocabSource src;
    src.artifact = std::filesystem::path(cfg.tokenizer_file); // D-14：词表路径入配置
    // special 通道与词表可用性解耦（SR20260903001 4.1.4）：词表加载失败也保留注入配置，
    // 剥离集取已加载部分（失败时为空）
    const Status vocab_st = vocab_.load(src);
    specials_.configure(cfg, vocab_st.ok() ? vocab_.special_strip_ids() : std::vector<int>{});
    if (!vocab_st.ok()) {
        if (status) {
            *status = vocab_st;
        }
        return;
    }
    // model.type 校验：BPETokenizer 仅承载 BPE 型产物（Unigram 型 → 回议路线）
    if (vocab_.model_type() != "BPE") {
        if (status) {
            *status = Status::FAILURE;
        }
        return;
    }
    // 词表 added ∪ meta special_tokens 合并提取表（D-3：meta 优先 + WARN；
    // 构造期一次性，encode 热路径零额外查表）
    added_lookup_ = specials_.merged_added_tokens(vocab_.added_tokens());
    // id 冲突告警：meta id 撞词表已有字面量（decode 查序 meta 在前 = meta 赢；
    // 同字面量冲突已在 merged_added_tokens 内 WARN）
    for (const auto& [lit, tid] : cfg.special_tokens) {
        if (tid < 0) {
            continue;
        }
        if (auto vl = vocab_.id_to_token(tid); vl && *vl != lit) {
            CANN_LLM_LOGW("tokenizer.special.meta: id conflict, meta wins (id=%d, vocab=%s, meta=%s)", tid,
                          std::string(*vl).c_str(), lit.c_str());
        }
    }
    // merges → 字符串域 rank 表（构造期一次性）
    for (size_t i = 0; i < vocab_.merges().size(); ++i) {
        merge_ranks_.emplace(vocab_.merges()[i], static_cast<int>(i));
    }
    vocab_.ReleaseMerges();
    if (status) {
        *status = Status::SUCCESS;
    }
}

Status BPETokenizer::EncodePlainSegment(std::string_view text, std::optional<int> unk, std::vector<int>* outIds) const
{
    // ② Replace 归一（实物：" "→"▁"；NFKC 等归一化跳过 U-4）
    std::string normalized;
    if (vocab_.has_replace_normalizer()) {
        normalized = ReplaceAll(text, vocab_.replace_normalizer().first, vocab_.replace_normalizer().second);
    } else {
        normalized.assign(text);
    }
    // ③ Split(" ", MergedWithPrevious) 预切分：空格并入前段
    //   （归一后无空格 → 单 piece，与实物语义一致）
    std::vector<std::string> pieces;
    {
        std::string cur;
        for (const char c : normalized) {
            cur.push_back(c);
            if (c == ' ') { // 归一后理论上不出现；保真实现
                pieces.push_back(std::move(cur));
                cur.clear();
            }
        }
        if (!cur.empty()) {
            pieces.push_back(std::move(cur));
        }
    }
    for (const auto& piece : pieces) {
        const auto status = EncodePiece(piece, unk, outIds);
        if (!status.ok()) {
            return status;
        }
    }
    return Status::SUCCESS;
}

Status BPETokenizer::EncodePiece(const std::string& piece, std::optional<int> unk, std::vector<int>* outIds) const
{
    std::wstring wide;
    if (!tokenizer_detail::Utf8ToWide(piece, &wide)) {
        return Status::FAILURE;
    }
    std::vector<std::string> word;
    std::string ch;
    for (const wchar_t wc : wide) {
        tokenizer_detail::WideToUtf8(std::wstring(1, wc), &ch);
        word.push_back(ch);
    }
    tokenizer_detail::BpeMerge(&word, merge_ranks_);
    for (const auto& sub : word) {
        AppendSubword(sub, unk, outIds);
    }
    return Status::SUCCESS;
}

void BPETokenizer::AppendSubword(const std::string& sub, std::optional<int> unk, std::vector<int>* outIds) const
{
    if (const auto id = vocab_.token_to_id(sub)) {
        outIds->push_back(*id);
        return;
    }
    if (vocab_.byte_fallback() && AppendFallbackBytes(sub, outIds)) {
        return;
    }
    if (unk) {
        outIds->push_back(*unk);
    }
}

bool BPETokenizer::AppendFallbackBytes(const std::string& sub, std::vector<int>* outIds) const
{
    std::vector<int> byteIds;
    for (const unsigned char byte : sub) {
        const auto id = vocab_.token_to_id(ByteFallbackLiteral(byte));
        if (!id) {
            return false;
        }
        byteIds.push_back(*id);
    }
    outIds->insert(outIds->end(), byteIds.begin(), byteIds.end());
    return true;
}

Status BPETokenizer::encode(std::string_view text, const EncodeOptions& opts, std::vector<int>* out_ids)
{
    if (!out_ids) {
        return Status::INVALID_ARGUMENT;
    }
    out_ids->clear();
    if (vocab_.vocab_size() == 0) {
        return Status::FAILURE; // not-ready
    }

    if (!tokenizer_detail::ValidUtf8(text)) {
        return Status::INVALID_ARGUMENT;
    }

    // unk id：显式配置优先，缺省自产物 unk_token 推导
    std::optional<int> unk_id = specials_.id("unk");
    if (!unk_id && !vocab_.unk_token().empty()) {
        unk_id = vocab_.token_to_id(vocab_.unk_token());
    }

    // ① AddedToken 提取（左最长，先于归一化/预切分，作用于原文）；
    //   提取表 = 词表 added ∪ meta special_tokens（meta 命中 → 目标特殊 id，映射）
    std::vector<tokenizer_detail::AddedSegment> segments;
    tokenizer_detail::ExtractAddedTokens(text, added_lookup_, &segments);

    for (const auto& seg : segments) {
        if (seg.is_added) {
            out_ids->push_back(seg.added_id);
            continue;
        }
        const auto status = EncodePlainSegment(seg.text, unk_id, out_ids);
        if (!status.ok()) {
            return status;
        }
    }

    // ⑥ special 注入/截断/padding（M-06，零注入缺省）
    if (Status st = specials_.inject(out_ids, opts); !st.ok()) {
        return st;
    }
    return Status::SUCCESS;
}

Status BPETokenizer::decode(const std::vector<int>& ids, const DecodeOptions& opts, std::string* out_text)
{
    if (!out_text) {
        return Status::INVALID_ARGUMENT;
    }
    out_text->clear();
    if (vocab_.vocab_size() == 0) {
        return Status::FAILURE; // not-ready
    }

    std::vector<int> kept = ids;
    if (opts.skip_special_tokens) {
        if (Status st = specials_.strip(ids, &kept); !st.ok()) {
            return st;
        }
    }

    // id→字面量：meta 解映射优先（D-3：命中即字面量原样输出，不走 ▁ 归一/
    // ByteFallback——词表外 id 的出字面量通道）；其余 ByteFallback(<0xXX>)
    // 展开为字节；▁→" " 还原后拼接（decoder Sequence[Replace(▁→" "),
    // ByteFallback, Fuse] 语义）
    const bool has_replace = vocab_.has_replace_normalizer();
    for (const int id : kept) {
        if (auto meta_lit = specials_.literal(id)) {
            *out_text += std::string(*meta_lit);
            continue;
        }
        auto lit = vocab_.id_to_token(id);
        if (!lit) {
            continue; // 词表外且非 meta 映射 id：跳过（不中断）
        }
        unsigned char byte = 0;
        if (ParseByteFallbackLiteral(*lit, &byte)) {
            out_text->push_back(static_cast<char>(byte));
            continue;
        }
        if (has_replace) {
            *out_text += ReplaceAll(*lit, vocab_.replace_normalizer().second, vocab_.replace_normalizer().first);
        } else {
            *out_text += std::string(*lit);
        }
    }
    return Status::SUCCESS;
}

size_t BPETokenizer::vocab_size() const { return vocab_.vocab_size(); }

std::optional<int> BPETokenizer::special_token_id(std::string_view name) const { return specials_.id(name); }

} // namespace cann_local_lm::engine
