// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "api/cpp/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cann_local_lm::engine {

inline constexpr std::size_t kDefaultMaxRamTurnAnchors = 0;
inline constexpr std::size_t kDefaultMaxTotalEntries = 24;
inline constexpr uint64_t kDefaultMemAvailableWatermarkBytes = uint64_t{6144} * 1024ULL * 1024ULL;

struct BlockKey {
    uint64_t lo = 0;
    uint64_t hi = 0;

    bool operator==(const BlockKey& other) const noexcept { return lo == other.lo && hi == other.hi; }
    bool operator!=(const BlockKey& other) const noexcept { return !(*this == other); }
};

BlockKey HashTokenSpan(BlockKey parent, const TokenId* tokens, std::size_t count) noexcept;

struct CheckpointStoreConfig {
    std::size_t checkpoint_bytes = 0; // 0 = accept non-zero per-entry byte_len
    std::size_t max_ram_turn_anchors = kDefaultMaxRamTurnAnchors;
    std::size_t max_total_entries = kDefaultMaxTotalEntries; // 0 = unlimited
    uint64_t mem_available_watermark_bytes = kDefaultMemAvailableWatermarkBytes;
    std::filesystem::path spill_dir;
    std::function<uint64_t()> mem_available_provider;
};

struct CheckpointDescriptor {
    uint64_t checkpoint_id = 0;
    uint64_t context_id = 0;
    uint32_t token_pos = 0;
    BlockKey prefix_key{};
    bool pinned_anchor = false;
    bool in_ram = false;
    bool spilled_to_disk = false;
    std::string spill_path;
};

struct CheckpointStoreStats {
    std::size_t total_checkpoints = 0;
    std::size_t ram_checkpoints = 0;
    std::size_t pinned_ram_checkpoints = 0;
    std::size_t disk_spilled_checkpoints = 0;
    std::size_t ram_bytes = 0;
    uint64_t spill_count = 0;
    uint64_t reload_count = 0;
};

struct CheckpointBufferView {
    const void* data = nullptr;
    std::size_t size = 0;
};

class StateCheckpointStore {
public:
    explicit StateCheckpointStore(const CheckpointStoreConfig& config = {});
    ~StateCheckpointStore();

    StateCheckpointStore(const StateCheckpointStore&) = delete;
    StateCheckpointStore& operator=(const StateCheckpointStore&) = delete;

    uint64_t SaveCheckpoint(uint64_t context_id, uint32_t token_pos, BlockKey prefix_key, CheckpointBufferView state,
                            bool pinned_anchor = false);
    uint64_t SaveCheckpoint(uint64_t context_id, uint32_t token_pos, BlockKey prefix_key,
                            std::vector<uint8_t>&& state_bytes, bool pinned_anchor = false,
                            bool overlap_prompt_spill = false);
    void WaitForPromptSpill() const;
    bool LoadCheckpoint(uint64_t checkpoint_id, void* dst_bytes, std::size_t byte_len);
    std::optional<CheckpointDescriptor> FindBestCheckpoint(uint64_t context_id, const std::vector<TokenId>& tokens,
                                                           uint32_t max_pos) const;
    std::optional<CheckpointDescriptor> Describe(uint64_t checkpoint_id) const;
    void RemoveContextCheckpoints(uint64_t context_id);

    CheckpointStoreStats Stats() const;

    static uint64_t QuerySystemMemAvailableBytes() noexcept;
    static CheckpointStoreConfig ConfigFromEnv() noexcept;

private:
    struct Entry {
        CheckpointDescriptor desc;
        std::size_t byte_len = 0;
        uint64_t last_access_seq = 0;
        uint64_t checksum = 0;
        bool has_checksum = false;
        std::vector<uint8_t> ram_data;
    };

    bool SpillEntryLocked(Entry& entry);
    bool ReloadEntryLocked(const Entry& entry, uint8_t* out_buf, std::size_t bytes);
    static void UnlinkFileQuietly(const std::string& path) noexcept;
    std::vector<uint64_t> CollectSpillCandidatesLocked(bool spill_pinned) const;
    std::size_t SpillAllCandidatesLocked(const std::vector<uint64_t>& ids);
    std::size_t EnforceMemoryBudgetLocked();

    CheckpointStoreConfig config_;
    std::filesystem::path spill_dir_;
    bool created_temp_spill_dir_ = false;
    mutable std::mutex mtx_;
    std::shared_future<void> prompt_spill_;
    uint64_t next_id_ = 1;
    uint64_t access_seq_ = 1;
    std::unordered_map<uint64_t, Entry> entries_;
    uint64_t spill_count_ = 0;
    uint64_t reload_count_ = 0;
};

} // namespace cann_local_lm::engine
