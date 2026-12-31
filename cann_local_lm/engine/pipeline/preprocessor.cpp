// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "pipeline/preprocessor.h"
#include "infra/log.h"
#include "utils/common_utils.h"
#include "utils/debug_tensor_dump.h"

#include <algorithm>
#include <cstddef>
#include <functional>

namespace cann_local_lm::engine {

namespace {

std::vector<int> NormalizeProfilesDescending(std::vector<int> profiles)
{
    std::vector<int> clean;
    clean.reserve(profiles.size());
    for (int p : profiles) {
        if (p > 0) {
            clean.push_back(p);
        }
    }
    std::sort(clean.begin(), clean.end(), std::greater<int>());
    clean.erase(std::unique(clean.begin(), clean.end()), clean.end());
    return clean;
}

std::size_t SmallestFittingProfile(std::size_t tokens, const std::vector<int>& sorted_desc)
{
    std::size_t chosen = static_cast<std::size_t>(sorted_desc.front());
    for (int p : sorted_desc) {
        const auto up = static_cast<std::size_t>(p);
        if (up >= tokens) {
            chosen = up;
        }
    }
    return chosen;
}

std::size_t ChooseNextTailChunk(std::size_t rem, const std::vector<int>& sorted_desc)
{
    const std::size_t single_pad = SmallestFittingProfile(rem, sorted_desc);
    std::size_t best_chunk = rem;
    std::size_t best_pad = single_pad;
    for (int p : sorted_desc) {
        const auto up = static_cast<std::size_t>(p);
        if (up >= rem || up >= single_pad) {
            continue;
        }
        const std::size_t tail_rem = rem - up;
        const std::size_t two_pad = up + SmallestFittingProfile(tail_rem, sorted_desc);
        if (two_pad < best_pad) {
            best_pad = two_pad;
            best_chunk = up;
        }
    }
    return best_chunk;
}

void AppendFixedChunks(std::size_t rem, std::size_t step, std::vector<std::size_t>& lengths)
{
    while (rem > 0) {
        const std::size_t take = std::min(rem, step);
        lengths.push_back(take);
        rem -= take;
    }
}

void AppendTailChunks(std::size_t rem, const std::vector<int>& sorted_desc, std::vector<std::size_t>& lengths)
{
    const auto max_p = static_cast<std::size_t>(sorted_desc.front());
    while (rem > max_p) {
        lengths.push_back(max_p);
        rem -= max_p;
    }
    while (rem > 0) {
        const std::size_t take = ChooseNextTailChunk(rem, sorted_desc);
        lengths.push_back(take);
        rem -= take;
    }
}

} // namespace

Preprocessor::Preprocessor(TokenizerBase* tokenizer, TextEmbedding* text_embedding, int default_chunk_size)
    : tokenizer_(tokenizer),
      text_embedding_(text_embedding),
      default_chunk_size_(default_chunk_size > 0 ? default_chunk_size : 1024)
{}

void Preprocessor::SetPrefillProfiles(std::vector<int> profiles, std::size_t min_large_threshold,
                                      bool early_exit_buckets)
{
    prefill_profiles_ = NormalizeProfilesDescending(std::move(profiles));
    min_large_threshold_ = min_large_threshold;
    early_exit_buckets_ = early_exit_buckets;
}

std::vector<std::size_t> Preprocessor::PlanChunkLengths(std::size_t rem_tokens, int default_chunk,
                                                        const std::vector<int>& profiles,
                                                        std::size_t min_large_threshold, bool early_exit_buckets)
{
    std::vector<std::size_t> lengths;
    if (rem_tokens == 0) {
        return lengths;
    }
    std::vector<int> sorted_desc = NormalizeProfilesDescending(profiles);
    std::size_t rem = rem_tokens;
    if (min_large_threshold > 0 && sorted_desc.size() >= 2) {
        const auto large_p = static_cast<std::size_t>(sorted_desc.front());
        while (rem >= min_large_threshold) {
            const std::size_t take = std::min(rem, large_p);
            lengths.push_back(take);
            rem -= take;
        }
        if (rem == 0) {
            return lengths;
        }
        sorted_desc.erase(sorted_desc.begin());
    }
    if (sorted_desc.size() <= 1) {
        const std::size_t step = sorted_desc.empty() ? static_cast<std::size_t>(
                                                           default_chunk > 0 ? default_chunk : static_cast<int>(rem)) :
                                                       static_cast<std::size_t>(sorted_desc[0]);
        AppendFixedChunks(rem, step, lengths);
        return lengths;
    }
    if (early_exit_buckets) {
        // Live-row early-exit graphs skip padded rows inside every op, so fixed weight-streaming
        // launch cost dominates. Minimize total launches ceil(rem / max_p); Scheduler dispatches
        // the final chunk to the smallest bucket >= take.
        AppendFixedChunks(rem, static_cast<std::size_t>(sorted_desc.front()), lengths);
        return lengths;
    }
    AppendTailChunks(rem, sorted_desc, lengths);
    return lengths;
}

int Preprocessor::SelectProfileForChunk(std::size_t chunk_len, const std::vector<int>& profiles)
{
    const std::vector<int> sorted_desc = NormalizeProfilesDescending(profiles);
    if (sorted_desc.empty()) {
        return 0;
    }
    return static_cast<int>(SmallestFittingProfile(chunk_len, sorted_desc));
}

Status Preprocessor::TokenizePrefill(const Prompt& prompt, std::vector<TokenId>* out_ids)
{
    if (!out_ids) {
        return Status::INVALID_ARGUMENT;
    }
    out_ids->clear();
    if (!tokenizer_) {
        CANN_LLM_LOGW("preprocess.prefill: tokenizer unavailable");
        return Status::INVALID_STATE;
    }
    EncodeOptions enc_opts;
    enc_opts.add_special_tokens = true;
    std::vector<int> ids;
    Status st = tokenizer_->encode(prompt.text, enc_opts, &ids);
    if (!st.ok()) {
        CANN_LLM_LOGE("preprocess.prefill: encode failed (st=%d)", st.code);
        return st;
    }
    CANN_LLM_LOGD("preprocess.prefill: prompt tokenized, count=%zu, ids=[%s]", ids.size(), CvtVectorToStr(ids).c_str());
    DebugDumpTokenizerIds("prefill", ids, "ids");

    out_ids->reserve(ids.size());
    for (int id : ids) {
        out_ids->push_back(static_cast<TokenId>(id));
    }
    return Status::SUCCESS;
}

Status Preprocessor::PreparePrefill(const Prompt& prompt, std::vector<std::vector<TokenId>>* out_chunks,
                                    std::size_t reusable, std::vector<TokenId>* out_ids)
{
    if (!out_chunks) {
        return Status::INVALID_ARGUMENT;
    }
    out_chunks->clear();
    if (out_ids != nullptr) {
        out_ids->clear();
    }
    std::vector<TokenId> token_ids;
    const Status st = TokenizePrefill(prompt, &token_ids);
    if (!st.ok()) {
        return st;
    }
    if (out_ids != nullptr) {
        *out_ids = token_ids;
    }
    if (reusable > token_ids.size()) {
        CANN_LLM_LOGE("preprocess.prefill: reusable=%zu > ids=%zu (caller bug)", reusable, token_ids.size());
        return Status::INVALID_ARGUMENT;
    }
    return SliceChunks(token_ids, reusable, out_chunks);
}

Status Preprocessor::SliceChunks(const std::vector<TokenId>& ids, std::size_t reusable,
                                 std::vector<std::vector<TokenId>>* out_chunks)
{
    if (!out_chunks) {
        return Status::INVALID_ARGUMENT;
    }
    out_chunks->clear();
    if (reusable > ids.size()) {
        CANN_LLM_LOGE("preprocess.slice: reusable=%zu > ids=%zu (caller bug)", reusable, ids.size());
        return Status::INVALID_ARGUMENT;
    }
    if (ids.empty() || reusable == ids.size()) {
        return Status::SUCCESS;
    }
    const auto lengths = PlanChunkLengths(ids.size() - reusable, default_chunk_size_, prefill_profiles_,
                                          min_large_threshold_, early_exit_buckets_);
    std::size_t offset = reusable;
    for (std::size_t len : lengths) {
        const std::size_t end = std::min(offset + len, ids.size());
        out_chunks->emplace_back(ids.begin() + static_cast<std::ptrdiff_t>(offset),
                                 ids.begin() + static_cast<std::ptrdiff_t>(end));
        offset = end;
    }
    return Status::SUCCESS;
}

Status Preprocessor::PrepareDecodeStep(TokenId id, std::vector<TokenId>* out_input)
{
    if (!out_input) {
        return Status::INVALID_ARGUMENT;
    }
    *out_input = {id};
    return Status::SUCCESS;
}

void AppendFixedChunks(std::size_t rem, std::size_t step, std::vector<std::size_t>& lengths)
{
    while (rem > 0) {
        const std::size_t take = std::min(rem, step);
        lengths.push_back(take);
        rem -= take;
    }
}

void AppendTailChunks(std::size_t rem, const std::vector<int>& sorted_desc, std::vector<std::size_t>& lengths)
{
    const auto max_p = static_cast<std::size_t>(sorted_desc.front());
    while (rem > max_p) {
        lengths.push_back(max_p);
        rem -= max_p;
    }
    while (rem > 0) {
        const std::size_t take = ChooseNextTailChunk(rem, sorted_desc);
        lengths.push_back(take);
        rem -= take;
    }
}

} // namespace cann_local_lm::engine
