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

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <queue>
#include <unordered_map>

namespace cann_local_lm::engine {

// ── M-04 QwenTokenizer（手写 ByteLevel BPE，对齐 Qwen3.5）───────────────────
// 流水线（用户拍板口径，D-10）：AddedToken Trie 提取（原文，先于预切分）→
// UTF-8 校验 → D-10 正则预切分（字节级）→ 字节转 Unicode 映射（ByteLevel
// byte_encoder，逐 char 转 wchar_t 组成 wtoken）→ wtoken BPE 合并 →
// subword 转回 UTF-8 查 vocab 得 id（miss→unk）→ special 注入（M-06）。
// NFC 归一化跳过（U-4 豁免）；已知豁免分叉见 DESIGN D-10 §4。

namespace {

inline bool IsAsciiAlpha(unsigned char c) noexcept { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
inline bool IsAsciiDigit(unsigned char c) noexcept { return c >= '0' && c <= '9'; }
inline bool IsAsciiSpace(unsigned char c) noexcept { return c == ' ' || (c >= '\t' && c <= '\r'); }
inline bool IsNewline(unsigned char c) noexcept { return c == '\r' || c == '\n'; }
inline bool IsNonSpaceAlnum(unsigned char c) noexcept
{
    return !IsAsciiSpace(c) && !IsAsciiAlpha(c) && !IsAsciiDigit(c);
}

size_t MatchContraction(const unsigned char* s, size_t rem) noexcept
{
    if (s[0] != '\'' || rem < 2) {
        return 0;
    }
    const unsigned char c1 = s[1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2;
    }
    if (rem < 3) {
        return 0;
    }
    const unsigned char c2 = s[2];
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
        return 3;
    }
    return 0;
}

size_t MatchAlphaOrPrefix(const unsigned char* s, size_t n, size_t pos) noexcept
{
    const unsigned char c = s[pos];
    const size_t rem = n - pos;
    if (IsAsciiAlpha(c) && rem >= 3 && s[pos + 1] == 0xC3 && s[pos + 2] == 0xBC) {
        return 3;
    }
    if (IsAsciiAlpha(c)) {
        size_t j = pos + 1;
        while (j < n && IsAsciiAlpha(s[j])) {
            ++j;
        }
        return j - pos;
    }
    if (!IsNewline(c) && !IsAsciiDigit(c) && rem >= 2 && IsAsciiAlpha(s[pos + 1])) {
        size_t j = pos + 2;
        while (j < n && IsAsciiAlpha(s[j])) {
            ++j;
        }
        return j - pos;
    }
    return 0;
}

size_t MatchPunctOrWhitespace(const unsigned char* s, size_t n, size_t pos) noexcept
{
    const unsigned char c = s[pos];
    const size_t rem = n - pos;
    if (IsNonSpaceAlnum(c) || (c == ' ' && rem >= 2 && IsNonSpaceAlnum(s[pos + 1]))) {
        size_t j = pos + (c == ' ' ? 2 : 1);
        while (j < n && IsNonSpaceAlnum(s[j])) {
            ++j;
        }
        while (j < n && IsNewline(s[j])) {
            ++j;
        }
        return j - pos;
    }
    size_t ws_end = pos + 1;
    size_t last_nl = IsNewline(c) ? pos : n;
    while (ws_end < n && IsAsciiSpace(s[ws_end])) {
        if (IsNewline(s[ws_end])) {
            last_nl = ws_end;
        }
        ++ws_end;
    }
    if (last_nl != n) {
        return last_nl + 1 - pos;
    }
    if (ws_end < n && ws_end - pos > 1) {
        return ws_end - 1 - pos;
    }
    return ws_end - pos;
}

// Byte-level exact equivalent of D-10 pre-tokenizer regex under classic locale:
// 's|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]ü|[^\r\n[:alpha:][:digit:]]?[[:alpha:]]+|[[:digit:]]|
//  ?[^\s[:alpha:][:digit:]]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
size_t MatchNextPiece(const unsigned char* s, size_t n, size_t pos) noexcept
{
    if (const size_t len = MatchContraction(s + pos, n - pos); len > 0) {
        return len;
    }
    if (const size_t len = MatchAlphaOrPrefix(s, n, pos); len > 0) {
        return len;
    }
    if (IsAsciiDigit(s[pos])) {
        return 1;
    }
    return MatchPunctOrWhitespace(s, n, pos);
}

struct BpeNode {
    int prev;
    int next;
    uint32_t ver;
    bool alive;
};

struct BpeCandidate {
    int rank;
    int left;
    int right;
    int32_t merged_id;
    uint32_t left_ver;
    uint32_t right_ver;
    bool operator>(const BpeCandidate& o) const noexcept { return rank != o.rank ? rank > o.rank : left > o.left; }
};

using BpeQueue = std::priority_queue<BpeCandidate, std::vector<BpeCandidate>, std::greater<BpeCandidate>>;

uint64_t PackPairKey(int32_t a, int32_t b) noexcept
{
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32u) | static_cast<uint32_t>(b);
}

template <typename CompactMergeVec>
const typename CompactMergeVec::value_type* LookupCompactMerge(const CompactMergeVec& merges, int32_t a,
                                                               int32_t b) noexcept
{
    if (a < 0 || b < 0 || merges.empty()) {
        return nullptr;
    }
    const uint64_t key = PackPairKey(a, b);
    const auto it = std::lower_bound(merges.begin(), merges.end(), key,
                                     [](const auto& entry, uint64_t k) { return entry.pair_key < k; });
    return (it != merges.end() && it->pair_key == key) ? &(*it) : nullptr;
}

template <typename CompactMergeVec>
struct BpeMergeContext {
    std::vector<int32_t>* word = nullptr;
    const CompactMergeVec* merges = nullptr;
    std::vector<BpeNode> nodes;
    BpeQueue pq;
};

bool IsCandidateValid(const std::vector<BpeNode>& nodes, const BpeCandidate& c) noexcept
{
    return nodes[c.left].alive && nodes[c.right].alive && nodes[c.left].next == c.right &&
           nodes[c.left].ver == c.left_ver && nodes[c.right].ver == c.right_ver;
}

template <typename CompactMergeVec>
void PushBpePair(BpeMergeContext<CompactMergeVec>& ctx, int u, int v)
{
    if (u < 0 || v < 0 || !ctx.nodes[u].alive || !ctx.nodes[v].alive) {
        return;
    }
    const auto* rule = LookupCompactMerge(*ctx.merges, (*ctx.word)[u], (*ctx.word)[v]);
    if (rule != nullptr) {
        ctx.pq.push(BpeCandidate{rule->rank, u, v, rule->merged_id, ctx.nodes[u].ver, ctx.nodes[v].ver});
    }
}

template <typename CompactMergeVec>
void ApplyBpeMerge(BpeMergeContext<CompactMergeVec>& ctx, int u, int v, int32_t merged_id, std::vector<int>& touched)
{
    (*ctx.word)[u] = merged_id;
    ctx.nodes[v].alive = false;
    ++ctx.nodes[u].ver;
    const int nxt = ctx.nodes[v].next;
    ctx.nodes[u].next = nxt;
    if (nxt >= 0) {
        ctx.nodes[nxt].prev = u;
    }
    touched.push_back(u);
}

template <typename CompactMergeVec>
void ProcessRankBatch(BpeMergeContext<CompactMergeVec>& ctx, const BpeCandidate& first, std::vector<int>& touched)
{
    touched.clear();
    ApplyBpeMerge(ctx, first.left, first.right, first.merged_id, touched);
    while (!ctx.pq.empty() && ctx.pq.top().rank == first.rank) {
        const BpeCandidate c = ctx.pq.top();
        ctx.pq.pop();
        if (IsCandidateValid(ctx.nodes, c)) {
            ApplyBpeMerge(ctx, c.left, c.right, c.merged_id, touched);
        }
    }
    for (const int u : touched) {
        if (!ctx.nodes[u].alive) {
            continue;
        }
        PushBpePair(ctx, ctx.nodes[u].prev, u);
        PushBpePair(ctx, u, ctx.nodes[u].next);
    }
}

template <typename CompactMergeVec>
void FastBpeMerge(std::vector<int32_t>* word, const CompactMergeVec& merges)
{
    const size_t n = word->size();
    if (n < 2u) {
        return;
    }
    if (n == 2u) {
        if (const auto* rule = LookupCompactMerge(merges, (*word)[0], (*word)[1]); rule != nullptr) {
            (*word)[0] = rule->merged_id;
            word->pop_back();
        }
        return;
    }
    BpeMergeContext<CompactMergeVec> ctx{word, &merges, std::vector<BpeNode>(n), {}};
    for (size_t i = 0; i < n; ++i) {
        ctx.nodes[i] = {static_cast<int>(i) - 1, (i + 1 < n) ? static_cast<int>(i + 1) : -1, 0u, true};
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        PushBpePair(ctx, static_cast<int>(i), static_cast<int>(i + 1));
    }
    std::vector<int> touched;
    while (!ctx.pq.empty()) {
        const BpeCandidate first = ctx.pq.top();
        ctx.pq.pop();
        if (IsCandidateValid(ctx.nodes, first)) {
            ProcessRankBatch(ctx, first, touched);
        }
    }
    std::vector<int32_t> out;
    out.reserve(n);
    for (int cur = 0; cur >= 0; cur = ctx.nodes[cur].next) {
        if (ctx.nodes[cur].alive) {
            out.push_back((*word)[cur]);
        }
    }
    *word = std::move(out);
}

bool TryAppendCachedSpan(const std::unordered_map<std::string_view, std::pair<size_t, size_t>>& spans,
                         std::string_view piece, std::vector<int>* outIds)
{
    const auto hit = spans.find(piece);
    if (hit == spans.end()) {
        return false;
    }
    const auto [first, last] = hit->second;
    for (size_t i = first; i < last; ++i) {
        const int id = (*outIds)[i];
        outIds->push_back(id);
    }
    return true;
}

// ByteLevel byte→unicode 映射（GPT-2 标准）：可打印区间恒等，其余映射到
// U+0100 起的 68 个码点。byte_encoder[b] = 映射码点；byte_decoder 反查。
const std::array<unsigned, 256>& ByteEncoder()
{
    static const std::array<unsigned, 256> tbl = [] {
        std::array<unsigned, 256> t{};
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool identity = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            t[static_cast<size_t>(b)] = static_cast<unsigned>(b);
            if (!identity) {
                t[static_cast<size_t>(b)] = static_cast<unsigned>(256 + n);
                ++n;
            }
        }
        return t;
    }();
    return tbl;
}

const std::unordered_map<unsigned, unsigned>& ByteDecoder()
{
    static const std::unordered_map<unsigned, unsigned> tbl = [] {
        std::unordered_map<unsigned, unsigned> t;
        const auto& enc = ByteEncoder();
        for (int b = 0; b < 256; ++b) {
            t.emplace(enc[static_cast<size_t>(b)], static_cast<unsigned>(b));
        }
        return t;
    }();
    return tbl;
}

} // namespace

QwenTokenizer::QwenTokenizer(const TokenizerConfig& cfg, Status* status)
{
    VocabSource src;
    src.artifact = std::filesystem::path(cfg.tokenizer_file); // D-14：词表路径入配置
    // special 通道与词表可用性解耦（SR20260903001 4.1.4）
    const Status vocab_st = vocab_.load(src);
    specials_.configure(cfg, vocab_st.ok() ? vocab_.special_strip_ids() : std::vector<int>{});
    if (!vocab_st.ok()) {
        if (status != nullptr) {
            *status = vocab_st;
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
    BuildCompactMerges(status);
}

namespace {

int32_t ResolveCompactSym(const VocabStore& vocab, const std::string& tok,
                          std::unordered_map<std::string, int32_t>& extra_syms, int32_t* next_extra)
{
    if (auto id = vocab.token_to_id(tok)) {
        return static_cast<int32_t>(*id);
    }
    const auto [it, inserted] = extra_syms.emplace(tok, *next_extra);
    if (inserted) {
        ++(*next_extra);
    }
    return it->second;
}

void FillByteSymIds(const VocabStore& vocab, std::array<int32_t, 256>& byte_sym_ids,
                    std::unordered_map<std::string, int32_t>& extra_syms, int32_t* next_extra)
{
    const auto& byte_enc = ByteEncoder();
    for (size_t b = 0; b < 256u; ++b) {
        const std::wstring ws(1, static_cast<wchar_t>(byte_enc[b]));
        std::string utf8;
        tokenizer_detail::WideToUtf8(ws, &utf8);
        byte_sym_ids[b] = ResolveCompactSym(vocab, utf8, extra_syms, next_extra);
    }
}

} // namespace

void QwenTokenizer::BuildCompactMerges(Status* status)
{
    std::unordered_map<std::string, int32_t> extra_syms;
    int32_t next_extra = static_cast<int32_t>(vocab_.vocab_size());
    FillByteSymIds(vocab_, byte_sym_ids_, extra_syms, &next_extra);

    const auto& raw_merges = vocab_.merges();
    compact_merges_.reserve(raw_merges.size());
    std::wstring tmp_w;
    for (size_t i = 0; i < raw_merges.size(); ++i) {
        const auto& m = raw_merges[i];
        if (!tokenizer_detail::Utf8ToWide(m.first, &tmp_w) || !tokenizer_detail::Utf8ToWide(m.second, &tmp_w)) {
            if (status != nullptr) {
                *status = Status::FAILURE;
            }
            return;
        }
        const int32_t id_a = ResolveCompactSym(vocab_, m.first, extra_syms, &next_extra);
        const int32_t id_b = ResolveCompactSym(vocab_, m.second, extra_syms, &next_extra);
        const int32_t merged_id = ResolveCompactSym(vocab_, m.first + m.second, extra_syms, &next_extra);
        compact_merges_.push_back(CompactMerge{PackPairKey(id_a, id_b), static_cast<int32_t>(i), merged_id});
    }
    std::sort(compact_merges_.begin(), compact_merges_.end(), [](const CompactMerge& lhs, const CompactMerge& rhs) {
        return lhs.pair_key != rhs.pair_key ? lhs.pair_key < rhs.pair_key : lhs.rank < rhs.rank;
    });
    auto uniq_end = std::unique(
        compact_merges_.begin(), compact_merges_.end(),
        [](const CompactMerge& lhs, const CompactMerge& rhs) { return lhs.pair_key == rhs.pair_key; });
    compact_merges_.erase(uniq_end, compact_merges_.end());
    compact_merges_.shrink_to_fit();
    vocab_.ReleaseMerges();
    if (status != nullptr) {
        *status = Status::SUCCESS;
    }
}

void QwenTokenizer::EncodePlainSegment(std::string_view text, std::optional<int> unk, std::vector<int>* outIds) const
{
    // ② D-10 正则预切分（字节级；经虚函数 Pretokenize 分派以保留 MiniCPMTokenizer 覆写）
    const auto pieces = Pretokenize(text);
    // Views borrow `pieces` for this segment only. Offsets survive output reallocations.
    constexpr size_t maxPieces = 4096;
    const bool reuse = text.size() >= 256;
    const auto vocab_cap = static_cast<int32_t>(vocab_.vocab_size());
    std::unordered_map<std::string_view, std::pair<size_t, size_t>> spans;
    std::vector<int32_t> word;
    for (const auto& piece_str : pieces) {
        const std::string_view piece(piece_str);
        if (piece.empty()) {
            continue;
        }
        if (reuse && TryAppendCachedSpan(spans, piece, outIds)) {
            continue;
        }
        const size_t start = outIds->size();
        word.clear();
        word.reserve(piece.size());
        for (const unsigned char byte : piece) {
            word.push_back(byte_sym_ids_[byte]);
        }
        FastBpeMerge(&word, compact_merges_);
        for (const int32_t sym : word) {
            if (sym >= 0 && sym < vocab_cap) {
                outIds->push_back(sym);
            } else if (unk) {
                outIds->push_back(*unk);
            }
        }
        if (reuse && spans.size() < maxPieces) {
            spans.emplace(piece, std::make_pair(start, outIds->size()));
        }
    }
}

std::vector<std::string> QwenTokenizer::Pretokenize(std::string_view text) const
{
    std::vector<std::string> pieces;
    const auto* s = reinterpret_cast<const unsigned char*>(text.data());
    const size_t n = text.size();
    pieces.reserve(n / 4 + 1);
    size_t pos = 0;
    while (pos < n) {
        const size_t len = MatchNextPiece(s, n, pos);
        pieces.emplace_back(text.data() + pos, len);
        pos += len;
    }
    return pieces;
}

Status QwenTokenizer::encode(std::string_view text, const EncodeOptions& opts, std::vector<int>* out_ids)
{
    if (!out_ids) {
        return Status::INVALID_ARGUMENT;
    }
    out_ids->clear();
    if (vocab_.vocab_size() == 0) {
        return Status::FAILURE; // not-ready
    }

    // UTF-8 校验（非法 → 不产生半截结果）
    if (!tokenizer_detail::ValidUtf8(text)) {
        return Status::INVALID_ARGUMENT;
    }

    // ① AddedToken 提取（左最长，先于预切分，作用于原文）；
    //   提取表 = 词表 added ∪ meta special_tokens（meta 命中 → 目标特殊 id，映射）
    std::vector<tokenizer_detail::AddedSegment> segments;
    tokenizer_detail::ExtractAddedTokens(text, added_lookup_, &segments);

    const auto unk_id = specials_.id("unk");

    for (const auto& seg : segments) {
        if (seg.is_added) {
            out_ids->push_back(seg.added_id);
            continue;
        }
        EncodePlainSegment(seg.text, unk_id, out_ids);
    }

    // ⑥ special 注入/截断/padding（M-06，零注入缺省）
    if (Status st = specials_.inject(out_ids, opts); !st.ok()) {
        return st;
    }
    return Status::SUCCESS;
}

Status QwenTokenizer::decode(const std::vector<int>& ids, const DecodeOptions& opts, std::string* out_text)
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

    // id→字面量→ByteLevel 字节还原（映射码点 → 原字节；非映射码点按原样输出）；
    // meta 解映射优先（D-3：命中即字面量原样输出，不走字节还原——
    // 词表外 id 的出字面量通道）
    const auto& dec = ByteDecoder();
    std::wstring literal;
    for (const int id : kept) {
        if (auto meta_lit = specials_.literal(id)) {
            *out_text += std::string(*meta_lit);
            continue;
        }
        auto lit = vocab_.id_to_token(id);
        if (!lit) {
            continue; // 词表外且非 meta 映射 id：跳过（不中断）
        }
        if (!tokenizer_detail::Utf8ToWide(*lit, &literal)) {
            *out_text += std::string(*lit); // 非法 UTF-8 字面量：原样追加
            continue;
        }
        for (const wchar_t wc : literal) {
            auto it = dec.find(static_cast<unsigned>(wc));
            if (it != dec.end()) {
                out_text->push_back(static_cast<char>(it->second));
            } else {
                std::string utf8;
                tokenizer_detail::WideToUtf8(std::wstring(1, wc), &utf8);
                *out_text += utf8;
            }
        }
    }
    return Status::SUCCESS;
}

size_t QwenTokenizer::vocab_size() const { return vocab_.vocab_size(); }

std::optional<int> QwenTokenizer::special_token_id(std::string_view name) const { return specials_.id(name); }

} // namespace cann_local_lm::engine
