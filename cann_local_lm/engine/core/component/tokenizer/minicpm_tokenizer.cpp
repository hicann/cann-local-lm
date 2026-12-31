// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/tokenizer/tokenizer.h"

#include <algorithm>
#include <array>
#include <iterator>

#include "core/component/tokenizer/minicpm_unicode_ranges.h"

namespace cann_local_lm::engine {
namespace {

constexpr unsigned LETTER = 1;
constexpr unsigned NUMBER = 2;
constexpr unsigned SPACE = 3;
constexpr unsigned APOSTROPHE = '\'';
constexpr std::size_t MAX_DIGITS_PER_PIECE = 3;
constexpr std::array<std::string_view, 7> CONTRACTIONS = {"s", "t", "re", "ve", "m", "ll", "d"};

struct Character {
    unsigned codepoint;
    unsigned category;
    std::size_t begin;
    std::size_t end;
};

unsigned Category(unsigned codepoint)
{
    using tokenizer_detail::MINICPM_UNICODE;
    using tokenizer_detail::UnicodeRange;
    const auto it = std::lower_bound(std::begin(MINICPM_UNICODE), std::end(MINICPM_UNICODE), codepoint,
                                     [](const UnicodeRange& range, unsigned value) { return range.last < value; });
    return it != std::end(MINICPM_UNICODE) && it->first <= codepoint ? it->kind : 0;
}

bool IsNewline(const Character& character) { return character.codepoint == '\n' || character.codepoint == '\r'; }

bool IsSymbol(const Character& character)
{
    return character.category != LETTER && character.category != NUMBER && character.category != SPACE;
}

bool MatchesSuffix(const std::vector<Character>& chars, std::size_t first, std::size_t end, std::string_view suffix)
{
    if (suffix.size() > end - first) {
        return false;
    }
    return std::equal(suffix.begin(), suffix.end(), chars.begin() + first, [](char letter, const Character& ch) {
        const unsigned lower = ch.codepoint >= 'A' && ch.codepoint <= 'Z' ? ch.codepoint + ('a' - 'A') : ch.codepoint;
        return lower == static_cast<unsigned char>(letter);
    });
}

std::size_t MatchContraction(const std::vector<Character>& chars, std::size_t first, std::size_t end)
{
    if (chars[first].codepoint != APOSTROPHE) {
        return first;
    }
    for (const auto suffix : CONTRACTIONS) {
        if (MatchesSuffix(chars, first + 1, end, suffix)) {
            return first + 1 + suffix.size();
        }
    }
    return first;
}

std::size_t EndOfLetters(const std::vector<Character>& chars, std::size_t first, std::size_t end)
{
    const auto& initial = chars[first];
    std::size_t next = first;
    if (!IsNewline(initial) && initial.category != LETTER && initial.category != NUMBER) {
        ++next;
    }
    while (next < end && chars[next].category == LETTER) {
        ++next;
    }
    return next == first + 1 && initial.category != LETTER ? first : next;
}

std::size_t EndOfSymbols(const std::vector<Character>& chars, std::size_t first, std::size_t end)
{
    std::size_t next = first + (chars[first].codepoint == ' ' ? 1U : 0U);
    if (next == end || !IsSymbol(chars[next])) {
        return first;
    }
    while (next < end && IsSymbol(chars[next])) {
        ++next;
    }
    while (next < end && IsNewline(chars[next])) {
        ++next;
    }
    return next;
}

std::size_t EndOfWhitespace(const std::vector<Character>& chars, std::size_t first, std::size_t end)
{
    std::size_t before = first;
    std::size_t next = first;
    while (next < end && chars[next].category == SPACE) {
        if (IsNewline(chars[next])) {
            before = next + 1;
        }
        ++next;
    }
    if (before != first) {
        return before;
    }
    // Leave one space so it can be attached to the following word or symbol.
    return next == end || next - first <= 1 ? next : next - 1;
}

std::size_t NextPiece(const std::vector<Character>& chars, std::size_t first, std::size_t end)
{
    if (const auto next = MatchContraction(chars, first, end); next != first) {
        return next;
    }
    if (const auto next = EndOfLetters(chars, first, end); next != first) {
        return next;
    }
    if (const auto next = EndOfSymbols(chars, first, end); next != first) {
        return next;
    }
    const auto next = EndOfWhitespace(chars, first, end);
    return next == first ? first + 1 : next;
}

void AppendPiece(std::string_view text, const std::vector<Character>& chars, std::size_t first, std::size_t end,
                 std::vector<std::string>& output)
{
    output.emplace_back(text.substr(chars[first].begin, chars[end - 1].end - chars[first].begin));
}

Character ReadCharacter(std::string_view text, std::size_t first)
{
    constexpr unsigned UTF8_SINGLE_LIMIT = 0x80;
    constexpr unsigned UTF8_TWO_BYTE_LIMIT = 0xE0;
    constexpr unsigned UTF8_THREE_BYTE_LIMIT = 0xF0;
    constexpr unsigned UTF8_PAYLOAD_BITS = 6;
    constexpr unsigned UTF8_CONTINUATION_MASK = 0x3F;
    const auto lead = static_cast<unsigned char>(text[first]);
    unsigned codepoint = lead;
    if (lead < UTF8_SINGLE_LIMIT) {
        return {codepoint, Category(codepoint), first, first + 1};
    }
    const unsigned extra = lead < UTF8_TWO_BYTE_LIMIT ? 1 : (lead < UTF8_THREE_BYTE_LIMIT ? 2 : 3);
    codepoint &= (1U << (UTF8_PAYLOAD_BITS - extra)) - 1U;
    const auto end = first + extra + 1;
    for (auto i = first + 1; i < end; ++i) {
        codepoint = (codepoint << UTF8_PAYLOAD_BITS) | (static_cast<unsigned char>(text[i]) & UTF8_CONTINUATION_MASK);
    }
    return {codepoint, Category(codepoint), first, end};
}
} // namespace

std::vector<std::string> MiniCPMTokenizer::Pretokenize(std::string_view text) const
{
    // QwenTokenizer::encode validates UTF-8 before calling this method.
    std::vector<Character> chars;
    for (std::size_t i = 0; i < text.size(); i = chars.back().end) {
        chars.push_back(ReadCharacter(text, i));
    }

    std::vector<std::string> pieces;
    std::size_t first = 0;
    while (first < chars.size()) {
        std::size_t end = first;
        if (chars[first].category == NUMBER) {
            while (end < chars.size() && end - first < MAX_DIGITS_PER_PIECE && chars[end].category == NUMBER) {
                ++end;
            }
            AppendPiece(text, chars, first, end, pieces);
            first = end;
            continue;
        }
        while (end < chars.size() && chars[end].category != NUMBER) {
            ++end;
        }
        while (first < end) {
            const auto next = NextPiece(chars, first, end);
            AppendPiece(text, chars, first, next, pieces);
            first = next;
        }
    }
    return pieces;
}
} // namespace cann_local_lm::engine
