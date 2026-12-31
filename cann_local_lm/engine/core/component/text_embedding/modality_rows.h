// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "api/cpp/types.h"
#include "core/component/mtp3_speculator/rope_256k.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cann_local_lm::engine {

class TokenizerBase;

constexpr std::size_t kQwen4RotaryWords = 128; // [cos(0..31), cos(0..31), sin(0..31), sin(0..31)] FP16
constexpr double kQwen4DefaultRopeTheta = 10000000.0;
constexpr int kQwen4DefaultRotaryDim = 64;

struct Qwen4RotarySource {
    const uint16_t* table = nullptr;
    const OnDemandRope* on_demand = nullptr;
    std::size_t max_pos = 0;

    bool Valid() const noexcept { return max_pos > 0 && (table != nullptr || on_demand != nullptr); }
};

/// True unless `CANN_LM_ON_DEMAND_ROPE` / `CANN_LLM_ON_DEMAND_ROPE` is explicitly set to 0/false/off.
bool OnDemandRopeEnabled() noexcept;

/// Probe `rotary.bin` at rows {1, min(256, file_rows - 1), file_rows - 1} to verify bit-exact match
/// with `OnDemandRope` without reading the full 64 MiB file into host RAM or page cache.
bool ProbeRotaryBinMatchesOnDemand(const std::string& path, const OnDemandRope& rope, std::size_t* rows_out = nullptr);

struct Qwen4MRoPEPositions {
    std::vector<int32_t> pos_t;
    std::vector<int32_t> pos_h;
    std::vector<int32_t> pos_w;
    int32_t delta = 0; // new_mrope_delta = final_st - (kv_start + len)
};

/// Build exact FP16 [max_pos, 128] rotary table matching Qwen4 QsaAttention.rope_factors
/// (rope_theta = 10000000.0, rotary_dim = 64). Used as fallback when rotary.bin is absent.
std::vector<uint16_t> BuildDefaultQwen4RotaryTable(std::size_t max_pos, double rope_theta = kQwen4DefaultRopeTheta,
                                                   int rotary_dim = kQwen4DefaultRotaryDim);

struct Qwen4MRoPEBuildArgs {
    const TokenId* token_ids = nullptr;
    std::size_t len = 0;
    std::size_t kv_start = 0;
    int32_t prev_mrope_delta = 0;
    const std::vector<std::array<int32_t, 3>>* image_grid_thw = nullptr;
    int image_token_id = -1;
    int spatial_merge_size = 2;
};

struct Qwen4MRoPERotaryArgs {
    const uint16_t* rotary_table = nullptr;
    std::size_t max_pos = 0;
    const int32_t* pos_t = nullptr;
    const int32_t* pos_h = nullptr;
    const int32_t* pos_w = nullptr;
    std::size_t count = 0;
    std::array<int, 3> mrope_section = {11, 11, 10};
    const OnDemandRope* on_demand_rope = nullptr;
};

struct Qwen4GroupMRoPERotaryArgs {
    const uint16_t* rotary_table = nullptr;
    std::size_t max_pos = 0;
    std::size_t kv_start = 0;
    std::size_t live_rows = 0;
    std::size_t graph_rows = 0;
    std::size_t group_rows = 0;
    int32_t prev_mrope_delta = 0;
    int32_t mrope_delta = 0;
    const int32_t* pos_t = nullptr;
    const int32_t* pos_h = nullptr;
    const int32_t* pos_w = nullptr;
    std::array<int, 3> mrope_section = {11, 11, 10};
    const int32_t* full_pos_t = nullptr;
    const int32_t* full_pos_h = nullptr;
    const int32_t* full_pos_w = nullptr;
    std::size_t full_pos_base = 0;
    std::size_t full_pos_len = 0;
    const OnDemandRope* on_demand_rope = nullptr;
};

/// Build Qwen4 3D M-RoPE positions for `token_ids[0..len)` placed at physical KV range [kv_start, kv_start + len).
/// Cursor starts at `start_rope_pos = kv_start + prev_mrope_delta`.
/// Supports explicit `image_grid_thw` (including adjacent images without separator) or square fallback when omitted.
bool BuildQwen4MRoPE(const Qwen4MRoPEBuildArgs& args, Qwen4MRoPEPositions* out);

/// Copy or synthesize a single 1D rotary row at `clamp(rope_pos, 0, max_pos - 1)` (128 uint16_t).
bool CopyQwen4RotaryRow1D(const Qwen4RotarySource& source, int64_t rope_pos, uint16_t* dst);
bool CopyQwen4RotaryRow1D(const uint16_t* rotary_table, std::size_t max_pos, int64_t rope_pos, uint16_t* dst);

/*
 * Compose `count` rows of [count, 128] FP16 interleaved 3D M-RoPE rotary from `rotary_table` [max_pos, 128].
 * Default mrope_section = {11, 11, 10} interleaves T/H/W frequencies at strides of 3 and overwrites
 * dst[j], dst[j+32], dst[j+64], dst[j+96] for H and W channels.
 */
bool ComposeQwen4MRoPERotary(const Qwen4MRoPERotaryArgs& args, uint16_t* dst);

/// Compose `group_rows` rows of [group_rows, 128] FP16 group rotary (`group_rotary_cos_sin`).
/// - Wide prefill (`graph_rows > 4`): for g in [0, group_rows):
///     kv_anchor = ((kv_start / 4) + g) * 4, off = kv_anchor - kv_start.
///     If 0 <= off < live_rows and pos_t/h/w provided: compose 3D M-RoPE for chunk token `off`.
///     Else if off < 0: 1D rotary_table[clamp(kv_anchor + prev_mrope_delta)] (or 3D from optional full_pos).
///     Else (padding group off >= live_rows): 1D rotary_table[clamp(kv_anchor + mrope_delta)].
/// - Narrow verify / decode (`graph_rows <= 4`): kv_anchor = ((kv_start / 4) + g) * 4,
///     1D rotary_table[clamp(kv_anchor + mrope_delta)] (or 3D if chunk pos at off==0 is provided).
bool ComposeQwen4GroupMRoPERotary(const Qwen4GroupMRoPERotaryArgs& args, uint16_t* dst);

// Request-owned FP16 image rows, ordered like the image placeholders in the prompt.
struct ModalityRows {
    std::vector<std::pair<std::size_t, std::size_t>> frames;
    std::vector<std::size_t> positions;
    std::vector<std::uint8_t> bytes;
    std::vector<std::uint32_t> rotary_positions;

    bool Prepare(const Prompt& prompt, const std::vector<TokenId>& ids, int image_token_id, std::size_t hidden);
    bool BuildRotaryPositions(TokenizerBase& tokenizer, const std::vector<TokenId>& ids,
                              const std::vector<ImageLayout>& layouts, TokenId imageToken, int contextLength);
    bool Apply(void* target, std::size_t capacity, std::size_t hidden, std::size_t begin, std::size_t count) const;

private:
    bool CopyRotaryPositions(const ModalityEmbedding& item, std::size_t count);
};

} // namespace cann_local_lm::engine
