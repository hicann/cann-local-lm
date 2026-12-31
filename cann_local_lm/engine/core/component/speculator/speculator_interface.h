// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "api/cpp/types.h"
#include "core/component/text_embedding/text_embedding.h"
#include "infra/status.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cann_local_lm::engine {

class KvCachePool;
class ModelExecutor;

enum class SpeculatorKind {
    None = 0,
    DSpark,
    Mtp3,
};

struct SpeculatorPrefillBeginArgs {
    std::size_t prompt_len = 0;
    std::size_t reusable_len = 0;
    std::size_t kv_before_chunk = 0;
    bool has_multimodal = false;
};

struct SpeculatorPrefillChunkArgs {
    ModelExecutor* exec = nullptr;
    SlotId kv_slot = -1;
    const std::vector<TokenId>* chunk_tokens = nullptr;
    std::size_t chunk_len = 0;
    std::size_t kv_before_chunk = 0;
    TextEmbedding* text_embedding = nullptr;
    EmbeddingPath embed_path = EmbeddingPath::Embedding;
    const SamplingParams* sampling_params = nullptr;
    std::size_t prompt_len = 0;
    bool has_multimodal = false;
    // Optional Qwen4 M-RoPE positions & deltas for draft_prefill rotary composition.
    const int32_t* mrope_full_pos_t = nullptr;
    const int32_t* mrope_full_pos_h = nullptr;
    const int32_t* mrope_full_pos_w = nullptr;
    std::size_t mrope_full_pos_base = 0;
    std::size_t mrope_full_pos_len = 0;
    int32_t mrope_prev_delta = 0;
    int32_t mrope_delta = 0;
    std::array<int, 3> mrope_section = {11, 11, 10};
};

/// Unified speculative decoding backend interface implemented by DSparkSpeculator and Mtp3Speculator.
/// Centralizes lifecycle, KV pool binding/detachment, prefill observation hooks, and summary logging
/// so PipelineExecutor and Scheduler avoid duplicating parallel backend branches.
class ISpeculator {
public:
    virtual ~ISpeculator() = default;

    virtual SpeculatorKind Kind() const noexcept = 0;
    virtual bool IsActive() const noexcept = 0;
    virtual bool OwnsTargetDecode() const noexcept { return false; }

    virtual void Unload() = 0;
    virtual Status RebindKvPool(std::shared_ptr<KvCachePool> new_pool)
    {
        (void)new_pool;
        return Status::SUCCESS;
    }
    virtual Status DetachKvPool() { return Status::SUCCESS; }
    virtual void Reset() {}
    virtual void LogSummary() const {}

    virtual void OnPrefillBegin(const SpeculatorPrefillBeginArgs& args) { (void)args; }
    /// Called immediately before prefill ForwardPrefill so a speculator that consumes
    /// `exec->TargetHidden()` zero-copy on NPU can keep TargetHidden device-only (NOP cache)
    /// and avoid huge DMA-BUF CPU cache invalidates.
    virtual void PreparePrefillForward(ModelExecutor* exec, std::size_t chunk_len, std::size_t kv_before_chunk,
                                       bool has_multimodal)
    {
        (void)exec;
        (void)chunk_len;
        (void)kv_before_chunk;
        (void)has_multimodal;
    }
    virtual Status OnPrefillChunk(const SpeculatorPrefillChunkArgs& args)
    {
        (void)args;
        return Status::SUCCESS;
    }
    /// Release optional auxiliary prefill-graph feature-map memory while idle.
    virtual void ReleasePrefillFeatureMap() noexcept {}
};

} // namespace cann_local_lm::engine
