// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "core/component/text_embedding/text_embedding.h"
#include "core/component/tokenizer/tokenizer.h"
#include "infra/status.h"
#include "api/cpp/types.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace cann_local_lm::engine {

class Preprocessor {
public:
    Preprocessor(TokenizerBase* tokenizer, TextEmbedding* text_embedding, int default_chunk_size);

    /// Tokenize `prompt` into `out_ids` without slicing chunks (avoids discarded chunk copies
    /// before prefix-cache alignment determines `reusable`).
    Status TokenizePrefill(const Prompt& prompt, std::vector<TokenId>* out_ids);

    Status PreparePrefill(const Prompt& prompt, std::vector<std::vector<TokenId>>* out_chunks, std::size_t reusable = 0,
                          std::vector<TokenId>* out_ids = nullptr);

    Status PrepareDecodeStep(TokenId id, std::vector<TokenId>* out_input);

    Status SliceChunks(const std::vector<TokenId>& ids, std::size_t reusable,
                       std::vector<std::vector<TokenId>>* out_chunks);

    void SetTokenizer(TokenizerBase* tokenizer) { tokenizer_ = tokenizer; }

    /// Configure sorted descending prefill profile lengths (e.g. `[512, 256]` or `[8192, 2048, 128]`).
    /// When `min_large_threshold > 0` and `profiles` has >= 2 distinct gears, the largest gear is only
    /// dispatched while remaining tokens >= `min_large_threshold`; below that threshold planning uses
    /// the remaining gears.
    /// When `early_exit_buckets` is true (all prefill buckets support live-row early exit so padded
    /// dead rows incur negligible compute compared to extra weight-streaming launches), the planner
    /// minimizes launch count `ceil(rem / max_bucket)` instead of splitting tail chunks to reduce padding.
    void SetPrefillProfiles(std::vector<int> profiles, std::size_t min_large_threshold = 0,
                            bool early_exit_buckets = false);

    /// Pure deterministic planner returning per-chunk token counts for `rem_tokens` under `profiles`.
    static std::vector<std::size_t> PlanChunkLengths(std::size_t rem_tokens, int default_chunk,
                                                     const std::vector<int>& profiles,
                                                     std::size_t min_large_threshold = 0,
                                                     bool early_exit_buckets = false);

    /// Return the smallest profile row width in `profiles` that fits `chunk_len`
    /// (or the largest if exceeded; 0 if empty).
    static int SelectProfileForChunk(std::size_t chunk_len, const std::vector<int>& profiles);

private:
    TokenizerBase* tokenizer_;
    TextEmbedding* text_embedding_;
    int default_chunk_size_;
    std::vector<int> prefill_profiles_;
    std::size_t min_large_threshold_ = 0;
    bool early_exit_buckets_ = false;
};

} // namespace cann_local_lm::engine
