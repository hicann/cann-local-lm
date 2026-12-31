// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/linear_state_pool/state_checkpoint_store.h"
#include "infra/env_utils.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_set>
#include <utility>

#if defined(_WIN32)
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace cann_local_lm::engine {
namespace {

inline uint64_t SplitMix64(uint64_t x) noexcept
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t Rotl64(uint64_t x, unsigned r) noexcept { return (x << r) | (x >> (64U - r)); }

uint64_t ComputeChecksum(const uint8_t* data, std::size_t bytes, uint64_t h = 0xCBF29CE484222325ULL) noexcept
{
    std::size_t i = 0;
    while (i + 8 <= bytes) {
        uint64_t word = 0;
        std::copy_n(data + i, sizeof(word), reinterpret_cast<uint8_t*>(&word));
        h = SplitMix64(h ^ word);
        i += 8;
    }
    while (i < bytes) {
        h ^= static_cast<uint64_t>(data[i++]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

bool WriteAllToFile(const std::string& path, const uint8_t* data, std::size_t bytes) noexcept
{
#if !defined(_WIN32)
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) {
        return false;
    }
    std::size_t offset = 0;
    while (offset < bytes) {
        const ssize_t written = ::pwrite(fd, data + offset, bytes - offset, static_cast<off_t>(offset));
        if (written <= 0) {
            if (written < 0 && errno == EINTR) {
                continue;
            }
            ::close(fd);
            return false;
        }
        offset += static_cast<std::size_t>(written);
    }
    while (::fdatasync(fd) != 0) {
        if (errno != EINTR) {
            ::close(fd);
            return false;
        }
    }
#if defined(POSIX_FADV_DONTNEED)
    static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED));
#endif
    return ::close(fd) == 0;
#else
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    out.flush();
    return static_cast<bool>(out);
#endif
}

bool ReadAllFromFile(const std::string& path, uint8_t* data, std::size_t bytes) noexcept
{
#if !defined(_WIN32)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    std::size_t offset = 0;
    while (offset < bytes) {
        const ssize_t nread = ::pread(fd, data + offset, bytes - offset, static_cast<off_t>(offset));
        if (nread < 0) {
            if (errno == EINTR) {
                continue;
            }
            ::close(fd);
            return false;
        }
        if (nread == 0) {
            ::close(fd);
            return false;
        }
        offset += static_cast<std::size_t>(nread);
    }
#if defined(POSIX_FADV_DONTNEED)
    static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED));
#endif
    ::close(fd);
    return true;
#else
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(in) && static_cast<std::size_t>(in.gcount()) == bytes;
#endif
}

uint64_t ProcessUniqueTag() noexcept
{
    static std::atomic<uint64_t> counter{1};
#if defined(_WIN32)
    const uint64_t pid = static_cast<uint64_t>(_getpid());
#else
    const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    return (pid << 20) ^ seq;
}

bool SpillPinnedEnabled() noexcept
{
    const char* env = GetEnvWithFallback("CANN_LM_CKPT_SPILL_PINNED", "CANN_LLM_CKPT_SPILL_PINNED");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
           std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0;
}

bool ParseEnvUint64(const char* raw, uint64_t* out) noexcept
{
    if (raw == nullptr || raw[0] == '\0' || out == nullptr) {
        return false;
    }
    char* endp = nullptr;
    const unsigned long long val = std::strtoull(raw, &endp, 10);
    if (endp == raw || *endp != '\0') {
        return false;
    }
    *out = static_cast<uint64_t>(val);
    return true;
}

} // namespace

BlockKey HashTokenSpan(BlockKey parent, const TokenId* tokens, std::size_t count) noexcept
{
    uint64_t h1 = parent.lo ^ 0x243F6A8885A308D3ULL;
    uint64_t h2 = parent.hi ^ 0x13198A2E03707344ULL;
    h1 = SplitMix64(h1 ^ static_cast<uint64_t>(count));
    h2 = SplitMix64(h2 ^ (static_cast<uint64_t>(count) * 0x9E3779B97F4A7C15ULL));
    for (std::size_t i = 0; i < count; ++i) {
        const uint64_t v = static_cast<uint64_t>(tokens[i]) + 1ULL;
        const uint64_t mixed1 = SplitMix64(v ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL));
        const uint64_t mixed2 = SplitMix64((v << 32) ^ (static_cast<uint64_t>(i) * 0x94D049BB133111EBULL));
        h1 = Rotl64(h1 ^ mixed1, 27) * 0x9E3779B97F4A7C15ULL + h2;
        h2 = Rotl64(h2 ^ mixed2, 31) * 0xBF58476D1CE4E5B9ULL + h1;
    }
    h1 = SplitMix64(h1 ^ h2);
    h2 = SplitMix64(h2 ^ Rotl64(h1, 19));
    return BlockKey{h1, h2};
}

uint64_t StateCheckpointStore::QuerySystemMemAvailableBytes() noexcept
{
#if !defined(_WIN32)
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    uint64_t value_kb = 0;
    std::string unit;
    while (meminfo >> key >> value_kb >> unit) {
        if (key == "MemAvailable:") {
            return value_kb * 1024ULL;
        }
    }
#endif
    return uint64_t{8} * 1024ULL * 1024ULL * 1024ULL;
}

CheckpointStoreConfig StateCheckpointStore::ConfigFromEnv() noexcept
{
    CheckpointStoreConfig cfg{};
    uint64_t parsed = 0;
    const char* env_max = GetEnvWithFallback("CANN_LM_CKPT_MAX_RAM_ANCHORS", "CANN_LLM_CKPT_MAX_RAM_ANCHORS");
    if (ParseEnvUint64(env_max, &parsed)) {
        cfg.max_ram_turn_anchors = static_cast<std::size_t>(
            std::min<uint64_t>(parsed, static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())));
    }
    const char* env_wm = GetEnvWithFallback("CANN_LM_CKPT_MEM_WATERMARK_MB", "CANN_LLM_CKPT_MEM_WATERMARK_MB");
    if (ParseEnvUint64(env_wm, &parsed)) {
        constexpr uint64_t kMiB = uint64_t{1024} * uint64_t{1024};
        cfg.mem_available_watermark_bytes = (parsed > std::numeric_limits<uint64_t>::max() / kMiB) ?
                                                std::numeric_limits<uint64_t>::max() :
                                                parsed * kMiB;
    }
    return cfg;
}

StateCheckpointStore::StateCheckpointStore(const CheckpointStoreConfig& config) : config_(config)
{
    if (!config_.mem_available_provider) {
        config_.mem_available_provider = &StateCheckpointStore::QuerySystemMemAvailableBytes;
    }
    if (!config_.spill_dir.empty()) {
        spill_dir_ = config_.spill_dir;
    } else {
        std::error_code ec;
        auto base = std::filesystem::temp_directory_path(ec);
        if (ec || base.empty()) {
            base = std::filesystem::current_path(ec);
        }
        spill_dir_ = base / ("cann_lm_state_ckpt_" + std::to_string(ProcessUniqueTag()));
        created_temp_spill_dir_ = true;
    }
}

StateCheckpointStore::~StateCheckpointStore()
{
    WaitForPromptSpill();
    std::lock_guard<std::mutex> lk(mtx_);
    for (const auto& kv : entries_) {
        if (kv.second.desc.spilled_to_disk && !kv.second.desc.spill_path.empty()) {
            UnlinkFileQuietly(kv.second.desc.spill_path);
        }
    }
    entries_.clear();
    if (created_temp_spill_dir_) {
        std::error_code ec;
        std::filesystem::remove_all(spill_dir_, ec);
    }
}

void StateCheckpointStore::UnlinkFileQuietly(const std::string& path) noexcept
{
    if (path.empty()) {
        return;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

bool StateCheckpointStore::SpillEntryLocked(Entry& entry)
{
    if (!entry.desc.in_ram || entry.ram_data.size() != entry.byte_len || entry.byte_len == 0) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(spill_dir_, ec);
    if (entry.desc.spill_path.empty()) {
        const std::string fname = "ckpt_" + std::to_string(entry.desc.context_id) + "_" +
                                  std::to_string(entry.desc.checkpoint_id) + "_pos" +
                                  std::to_string(entry.desc.token_pos) + ".bin";
        entry.desc.spill_path = (spill_dir_ / fname).string();
    }
    if (!entry.has_checksum) {
        entry.checksum = ComputeChecksum(entry.ram_data.data(), entry.ram_data.size());
        entry.has_checksum = true;
    }
    if (!WriteAllToFile(entry.desc.spill_path, entry.ram_data.data(), entry.ram_data.size())) {
        UnlinkFileQuietly(entry.desc.spill_path);
        entry.desc.spill_path.clear();
        return false;
    }
    std::vector<uint8_t>().swap(entry.ram_data);
    entry.desc.in_ram = false;
    entry.desc.spilled_to_disk = true;
    ++spill_count_;
    return true;
}

bool StateCheckpointStore::ReloadEntryLocked(const Entry& entry, uint8_t* out_buf, std::size_t bytes)
{
    if (!entry.desc.spilled_to_disk || entry.desc.spill_path.empty() || bytes != entry.byte_len) {
        return false;
    }
    if (!ReadAllFromFile(entry.desc.spill_path, out_buf, bytes)) {
        return false;
    }
    if (!entry.has_checksum || ComputeChecksum(out_buf, bytes) != entry.checksum) {
        return false;
    }
    ++reload_count_;
    return true;
}

std::vector<uint64_t> StateCheckpointStore::CollectSpillCandidatesLocked(bool spill_pinned) const
{
    std::vector<uint64_t> ids;
    for (const auto& kv : entries_) {
        if (kv.second.desc.in_ram && (spill_pinned || !kv.second.desc.pinned_anchor)) {
            ids.push_back(kv.first);
        }
    }
    std::sort(ids.begin(), ids.end(), [this](uint64_t a, uint64_t b) {
        const auto& ea = entries_.at(a);
        const auto& eb = entries_.at(b);
        if (ea.desc.pinned_anchor != eb.desc.pinned_anchor) {
            return !ea.desc.pinned_anchor;
        }
        return ea.last_access_seq < eb.last_access_seq;
    });
    return ids;
}

std::size_t StateCheckpointStore::SpillAllCandidatesLocked(const std::vector<uint64_t>& ids)
{
    std::size_t spilled = 0;
    for (uint64_t victim_id : ids) {
        if (SpillEntryLocked(entries_.at(victim_id))) {
            ++spilled;
        }
    }
    return spilled;
}

template <typename EntryMap>
void EvictOverflowEntries(EntryMap& entries, std::size_t max_total_entries)
{
    if (max_total_entries == 0u || entries.size() <= max_total_entries) {
        return;
    }
    std::vector<uint64_t> evictable;
    for (const auto& kv : entries) {
        if (!kv.second.desc.pinned_anchor) {
            evictable.push_back(kv.first);
        }
    }
    std::sort(evictable.begin(), evictable.end(), [&entries](uint64_t a, uint64_t b) {
        const auto& ea = entries.at(a);
        const auto& eb = entries.at(b);
        if (ea.desc.spilled_to_disk != eb.desc.spilled_to_disk) {
            return ea.desc.spilled_to_disk;
        }
        return ea.last_access_seq < eb.last_access_seq;
    });
    for (uint64_t victim_id : evictable) {
        if (entries.size() <= max_total_entries) {
            break;
        }
        auto it = entries.find(victim_id);
        if (it != entries.end()) {
            if (!it->second.desc.spill_path.empty()) {
                std::error_code ec;
                std::filesystem::remove(it->second.desc.spill_path, ec);
            }
            entries.erase(it);
        }
    }
}

std::size_t StateCheckpointStore::EnforceMemoryBudgetLocked()
{
    std::size_t spilled = 0;
    const bool spill_pinned = SpillPinnedEnabled();
    std::unordered_set<uint64_t> failed_spill;
    auto candidates = CollectSpillCandidatesLocked(spill_pinned);
    while (candidates.size() > config_.max_ram_turn_anchors) {
        const uint64_t victim_id = candidates.front();
        candidates.erase(candidates.begin());
        if (SpillEntryLocked(entries_.at(victim_id))) {
            ++spilled;
        } else {
            failed_spill.insert(victim_id);
        }
    }
    if (config_.mem_available_provider && config_.mem_available_provider() < config_.mem_available_watermark_bytes) {
        std::vector<uint64_t> low_mem_ids;
        for (uint64_t id : CollectSpillCandidatesLocked(spill_pinned)) {
            if (failed_spill.count(id) == 0u) {
                low_mem_ids.push_back(id);
            }
        }
        spilled += SpillAllCandidatesLocked(low_mem_ids);
    }
    EvictOverflowEntries(entries_, config_.max_total_entries);
    return spilled;
}

uint64_t StateCheckpointStore::SaveCheckpoint(uint64_t context_id, uint32_t token_pos, BlockKey prefix_key,
                                              CheckpointBufferView state, bool pinned_anchor)
{
    if (state.data == nullptr || state.size == 0 ||
        (config_.checkpoint_bytes != 0 && state.size != config_.checkpoint_bytes)) {
        return 0;
    }
    std::vector<uint8_t> copy(state.size);
    std::copy_n(static_cast<const uint8_t*>(state.data), state.size, copy.data());
    return SaveCheckpoint(context_id, token_pos, prefix_key, std::move(copy), pinned_anchor);
}

uint64_t StateCheckpointStore::SaveCheckpoint(uint64_t context_id, uint32_t token_pos, BlockKey prefix_key,
                                              std::vector<uint8_t>&& state_bytes, bool pinned_anchor,
                                              bool overlap_prompt_spill)
{
    const std::size_t byte_len = state_bytes.size();
    if (byte_len == 0 || (config_.checkpoint_bytes != 0 && byte_len != config_.checkpoint_bytes)) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    Entry entry;
    entry.desc.checkpoint_id = next_id_++;
    entry.desc.context_id = context_id;
    entry.desc.token_pos = token_pos;
    entry.desc.prefix_key = prefix_key;
    entry.desc.pinned_anchor = pinned_anchor;
    entry.desc.in_ram = true;
    entry.desc.spilled_to_disk = false;
    entry.byte_len = byte_len;
    entry.last_access_seq = access_seq_++;
    entry.ram_data = std::move(state_bytes);
    const uint64_t id = entry.desc.checkpoint_id;
    entries_.emplace(id, std::move(entry));
    // The prompt snapshot is now owned by the store. Only its checksum and
    // spill can overlap decode. All readers and eviction still use mtx_.
    if (overlap_prompt_spill && pinned_anchor && SpillPinnedEnabled() &&
        (config_.max_total_entries == 0 || entries_.size() <= config_.max_total_entries) &&
        (!prompt_spill_.valid() || prompt_spill_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)) {
        try {
            prompt_spill_ = std::async(std::launch::async, [this] {
                                std::lock_guard<std::mutex> guard(mtx_);
                                EnforceMemoryBudgetLocked();
                            }).share();
            return id;
        } catch (const std::exception&) {
            // Thread creation failed. Apply the same budget on this thread.
        }
    }
    EnforceMemoryBudgetLocked();
    return id;
}

void StateCheckpointStore::WaitForPromptSpill() const
{
    std::shared_future<void> pending;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        pending = prompt_spill_;
    }
    if (pending.valid()) {
        try {
            pending.get();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Prompt checkpoint spill failed: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "Prompt checkpoint spill failed\n");
        }
    }
}

bool StateCheckpointStore::LoadCheckpoint(uint64_t checkpoint_id, void* dst_bytes, std::size_t byte_len)
{
    if (!dst_bytes || byte_len == 0 || (config_.checkpoint_bytes != 0 && byte_len != config_.checkpoint_bytes)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = entries_.find(checkpoint_id);
    if (it == entries_.end()) {
        return false;
    }
    Entry& entry = it->second;
    if (byte_len != entry.byte_len) {
        return false;
    }
    entry.last_access_seq = access_seq_++;
    if (entry.desc.in_ram) {
        if (entry.ram_data.size() != byte_len) {
            return false;
        }
        std::copy_n(entry.ram_data.data(), byte_len, static_cast<uint8_t*>(dst_bytes));
        return true;
    }
    if (!ReloadEntryLocked(entry, static_cast<uint8_t*>(dst_bytes), byte_len)) {
        return false;
    }
    const uint64_t avail = config_.mem_available_provider ? config_.mem_available_provider() : 0;
    const bool keep_pinned_in_ram = entry.desc.pinned_anchor && !SpillPinnedEnabled();
    if (keep_pinned_in_ram || (config_.max_ram_turn_anchors > 0 && avail >= config_.mem_available_watermark_bytes)) {
        entry.ram_data.resize(byte_len);
        std::copy_n(static_cast<const uint8_t*>(dst_bytes), byte_len, entry.ram_data.data());
        entry.desc.in_ram = true;
        EnforceMemoryBudgetLocked();
    }
    return true;
}

std::optional<CheckpointDescriptor> StateCheckpointStore::FindBestCheckpoint(uint64_t context_id,
                                                                             const std::vector<TokenId>& tokens,
                                                                             uint32_t max_pos) const
{
    const uint32_t limit = static_cast<uint32_t>(std::min<std::size_t>(tokens.size(), max_pos));
    std::lock_guard<std::mutex> lk(mtx_);
    std::optional<CheckpointDescriptor> best;
    for (const auto& kv : entries_) {
        const auto& d = kv.second.desc;
        if (d.context_id != context_id && !d.pinned_anchor) {
            continue;
        }
        if (d.token_pos == 0 || d.token_pos > limit) {
            continue;
        }
        if (best && d.token_pos <= best->token_pos) {
            continue;
        }
        if (HashTokenSpan(BlockKey{}, tokens.data(), d.token_pos) == d.prefix_key) {
            best = d;
        }
    }
    return best;
}

std::optional<CheckpointDescriptor> StateCheckpointStore::Describe(uint64_t checkpoint_id) const
{
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = entries_.find(checkpoint_id);
    if (it == entries_.end()) {
        return std::nullopt;
    }
    return it->second.desc;
}

void StateCheckpointStore::RemoveContextCheckpoints(uint64_t context_id)
{
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->second.desc.context_id == context_id) {
            if (it->second.desc.spilled_to_disk) {
                UnlinkFileQuietly(it->second.desc.spill_path);
            }
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
}

CheckpointStoreStats StateCheckpointStore::Stats() const
{
    std::lock_guard<std::mutex> lk(mtx_);
    CheckpointStoreStats st;
    st.total_checkpoints = entries_.size();
    st.spill_count = spill_count_;
    st.reload_count = reload_count_;
    for (const auto& kv : entries_) {
        const auto& e = kv.second;
        if (e.desc.in_ram) {
            ++st.ram_checkpoints;
            st.ram_bytes += e.ram_data.size();
            if (e.desc.pinned_anchor) {
                ++st.pinned_ram_checkpoints;
            }
        }
        if (e.desc.spilled_to_disk) {
            ++st.disk_spilled_checkpoints;
        }
    }
    return st;
}

} // namespace cann_local_lm::engine
