// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "api/cpp/types.h"
#include "core/tensor_manager.h"
#include "infra/status.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cann_local_lm::engine {

struct PleMetaParsed;

struct PleFillOptions {
    const TokenId* next_ids = nullptr;
    std::size_t next_live_count = 0;
    bool zero_pad_tail = true;
    std::shared_ptr<ITensorBuffer> next_direct_tensor;
};

/// Generic host-side pread-backed Per-Layer Embedding (PLE) N-gram lookup table.
/// Table geometry (number of heads, per-head row width, quantization format, scales, offsets)
/// is loaded dynamically from ple_meta.json; directory is resolved via CANN_LM_PLE_DIR
/// (fallback CANN_LLM_PLE_DIR) or sibling ple_meta.json in the model directory.
class PleEmbeddingTable {
public:
    enum class PleFormat {
        kFp8E4M3Fn = 0,
        kInt8Scale = 1,
    };

    static constexpr std::size_t kDefaultPleHeads = 16;
    static constexpr std::size_t kDefaultPleRowWidth = 128;

    PleEmbeddingTable() = default;
    ~PleEmbeddingTable();

    PleEmbeddingTable(const PleEmbeddingTable&) = delete;
    PleEmbeddingTable& operator=(const PleEmbeddingTable&) = delete;
    PleEmbeddingTable(PleEmbeddingTable&&) noexcept = delete;
    PleEmbeddingTable& operator=(PleEmbeddingTable&&) noexcept = delete;

    void SetModelDir(std::string dir) { model_dir_ = std::move(dir); }

    bool Loaded() const noexcept { return loaded_; }

    std::size_t PleHidden() const noexcept { return ple_heads_ * ple_row_width_; }

    Status Init();
    void Reset() noexcept;
    void AdviseDropPageCache() noexcept;

    std::array<uint32_t, 2> SnapshotTail() const noexcept { return tail_; }

    void RestoreTail(const std::array<uint32_t, 2>& tail) noexcept { tail_ = tail; }

    void AdvanceTail(const TokenId* ids, std::size_t count) noexcept;
    bool StartAsyncRows(std::size_t start_row, const TokenId* ids, std::size_t count,
                        std::array<uint32_t, 2>* tail_inout, uint16_t* dst_base);
    bool StartAsyncSingleRow(std::size_t row_idx, TokenId id, std::array<uint32_t, 2>* tail_inout, uint16_t* dst_base);
    bool WaitAsyncRow();
    Status FillSingleRowSync(std::size_t row_idx, TokenId id, std::array<uint32_t, 2>* tail_inout, uint16_t* dst_base);
    /// Direct caller-participating small-batch lookup (avoids async_row_thread hop when nothing overlaps).
    Status FillRowsDirect(std::size_t start_row, const TokenId* ids, std::size_t count,
                          std::array<uint32_t, 2>* tail_inout, uint16_t* dst_base);
    Status FillPleEmbedding(const TokenId* ids, std::size_t live_count, const std::shared_ptr<ITensorBuffer>& tensor,
                            const PleFillOptions& opts = {});
    void CancelPrefetch() noexcept;

private:
    static constexpr std::size_t POOL_WORKERS = 48;       // 1 caller + up to 47 helpers (UFS 4.0 QD=32..48)
    static constexpr std::size_t SMALL_POOL_WORKERS = 16; // single-token / head_cache tier
    static constexpr std::size_t kByHeadBatchThreshold = 64;
    static constexpr std::size_t kHeadCacheMaxBatch = 256;
    static constexpr std::size_t kDynamicSliceTarget = 64;
    static constexpr std::size_t DEFAULT_HEAD_CACHE_SLOTS = 2048;
    static constexpr std::size_t MAX_HEAD_CACHE_BYTES = 32u * 1024u * 1024u;
    static constexpr std::size_t MAX_ASYNC_ROW_BATCH = 4;
    static constexpr std::size_t kSmallHeadsDirectMinHeads = 32;

    struct AsyncRowJob {
        std::size_t start_row = 0;
        std::size_t count = 0;
        std::array<TokenId, MAX_ASYNC_ROW_BATCH> ids{};
        std::array<uint32_t, 2> tail_before{};
        uint16_t* dst_base = nullptr;
    };

    struct Lookup {
        uint32_t row;
        uint32_t dst_offset;
    };

    struct LookupSlice {
        uint32_t begin;
        uint32_t end;
    };

    enum class PoolMode : uint8_t {
        kFlatRange = 0,
        kHeadsSortAndExec = 1,
        kHeadsSortOnly = 2,
        kDynamicSlices = 3,
        kSmallHeadsDirect = 4,
    };

    struct SmallHeadsJob {
        std::size_t start_row = 0;
        std::size_t count = 0;
        std::array<uint64_t, MAX_ASYNC_ROW_BATCH> bigrams{};
        std::array<uint64_t, MAX_ASYNC_ROW_BATCH> trigrams{};
    };

    struct SmallHeadsDirectArgs {
        std::size_t start_row = 0;
        const TokenId* ids = nullptr;
        std::size_t count = 0;
        std::array<uint32_t, 2> tail_before{};
        uint16_t* dst_base = nullptr;
        std::array<uint32_t, 2>* tail_after_out = nullptr;
    };

    struct ExecuteRangeArgs {
        const std::vector<Lookup>& lookups;
        uint16_t* out_u16 = nullptr;
        std::size_t begin = 0;
        std::size_t end = 0;
        bool use_head_cache = true;
        bool lock_head_cache = true;
        bool skip_cache_lookup = false;
    };

    struct ExecuteHeadsArgs {
        std::vector<Lookup>* lookups = nullptr;
        std::size_t per_head_count = 0;
        uint16_t* out_u16 = nullptr;
        std::size_t h_begin = 0;
        std::size_t h_end = 0;
        bool use_head_cache = false;
    };

    struct PoolJobArgs {
        PoolMode mode = PoolMode::kFlatRange;
        std::size_t num_workers = 1;
        const std::vector<Lookup>* lookups = nullptr;
        std::vector<Lookup>* mut_lookups = nullptr;
        std::size_t per_head_count = 0;
        uint16_t* out_u16 = nullptr;
        bool use_head_cache = false;
        bool skip_cache_lookup = false;
        const SmallHeadsJob* small_heads = nullptr;
    };

    void EnsureAsyncWorkerStarted();
    void StopAsyncWorker() noexcept;
    void AsyncRowWorkerLoop();
    bool ExecuteAsyncRowJob(const AsyncRowJob& job) noexcept;
    void QueueSmallAsyncRowJob(std::size_t start_row, const TokenId* ids, std::size_t count,
                               std::array<uint32_t, 2>* tail_inout, uint16_t* dst_base);
    std::string ResolvePleDir() const;
    Status LoadPleMetaFields(const std::string& meta_path, PleMetaParsed* parsed);
    Status ResolveExplicitPleFormat(const std::string& meta_path, const PleMetaParsed& parsed);
    Status ResolveFormatAndBinPath(const std::string& dir, const std::string& meta_path, const PleMetaParsed& parsed,
                                   std::string* bin_path);
    Status ValidateScaleAndHeads(const std::string& meta_path, const std::string& content, uint64_t* max_rows_out);
    Status OpenAndValidateTableFile(const std::string& bin_path, const PleMetaParsed& parsed, uint64_t max_rows);
    void InitFp8Lut() noexcept;
    void Close() noexcept;
    bool TryConsumePrefetch(const TokenId* ids, std::size_t live_count, const std::shared_ptr<ITensorBuffer>& tensor,
                            bool* used_out);
    Status FinishPleFillTailAndPrefetch(uint16_t* out_u16, std::size_t live_count, std::size_t graph_rows,
                                        const PleFillOptions& opts);
    bool CollectRowCacheMisses(const SmallHeadsDirectArgs& args, bool probe_cache,
                               std::vector<Lookup>* misses) const noexcept;
    bool ExecuteBatchLookups(const TokenId* ids, std::size_t live_count, uint16_t* out_u16);
    bool ComputeLookups(const TokenId* ids, std::size_t live_count, std::vector<Lookup>* out) noexcept;
    bool ComputeLookupsWithTail(const TokenId* ids, std::size_t live_count, std::array<uint32_t, 2> tail,
                                std::vector<Lookup>* out) const noexcept;
    bool ComputeLookupsByHeadWithTail(const TokenId* ids, std::size_t live_count, std::array<uint32_t, 2> tail,
                                      std::vector<Lookup>* out) const noexcept;
    bool ComputeLookupsByHead(const TokenId* ids, std::size_t live_count, std::vector<Lookup>* out) noexcept;
    bool ParallelCopyBytes(void* dst, std::size_t dst_cap, const void* src, std::size_t bytes);
    bool LookupHeadCache(std::size_t dst_offset, uint32_t row, bool lock_cache, uint16_t* dst) const noexcept;
    bool StoreHeadCache(std::size_t dst_offset, uint32_t row, bool lock_cache, const uint16_t* src) const noexcept;
    bool BuildSortedSmallHeadItems(std::size_t h, const SmallHeadsJob& job,
                                   std::array<Lookup, MAX_ASYNC_ROW_BATCH>* items) const noexcept;
    bool ExecuteSingleSmallHead(const std::array<Lookup, MAX_ASYNC_ROW_BATCH>& head_items, std::size_t count,
                                uint8_t* row_buf, uint16_t* out_u16) const noexcept;
    bool ExecuteSmallHeadsRange(std::size_t h_begin, std::size_t h_end, const SmallHeadsJob& job,
                                uint16_t* out_u16) const noexcept;
    bool DispatchSmallHeadsDirect(const SmallHeadsDirectArgs& args);
    bool ExecuteHeadsRange(const ExecuteHeadsArgs& args) const noexcept;
    bool ExecuteRange(const ExecuteRangeArgs& args) const noexcept;
    void SortHeadsRange(std::vector<Lookup>* lookups, std::size_t per_head_count, std::size_t h_begin,
                        std::size_t h_end) const noexcept;
    bool ExecuteDynamicSlices(const std::vector<Lookup>& lookups, const std::vector<LookupSlice>& slices,
                              uint16_t* out_u16) noexcept;
    bool RunWorkerShare(std::size_t tid, std::size_t nw, const PoolJobArgs& job) noexcept;
    void WorkerThreadLoop(std::size_t tid);
    void EnsurePoolStarted();
    void StopPool() noexcept;
    bool RunPoolJobLocked(const PoolJobArgs& job);
    bool RunPoolJob(const PoolJobArgs& job);
    bool DispatchPoolByHead(std::vector<Lookup>* lookups, std::size_t per_head_count, uint16_t* out_u16,
                            bool use_head_cache = false);
    bool DispatchPool(const std::vector<Lookup>& lookups, uint16_t* out_u16, bool skip_cache_lookup = false,
                      std::size_t max_workers_hint = 0);

    std::array<uint32_t, 2> ComputeAdvancedTail(std::array<uint32_t, 2> tail, const TokenId* ids,
                                                std::size_t count) const noexcept;
    bool HasPrefetchLocked() const noexcept { return prefetch_valid_ && prefetch_future_.valid(); }

    bool WaitPrefetchLocked();
    void CancelPrefetchOnly() noexcept;
    uint16_t* ResolvePrefetchDstLocked(std::size_t next_live_count,
                                       const std::shared_ptr<ITensorBuffer>& next_direct_tensor);
    void StartPrefetch(const TokenId* next_ids, std::size_t next_live_count,
                       const std::shared_ptr<ITensorBuffer>& next_direct_tensor = nullptr);
    bool ReadExact(uint64_t offset, uint8_t* dst, std::size_t len) const noexcept;
    void DecodeRowToFp16(const uint8_t* row_buf, uint16_t* dst) const noexcept;
    void InitHeadCache();

    std::string model_dir_;
    int fd_ = -1;
    bool loaded_ = false;
    std::size_t ple_heads_ = kDefaultPleHeads;
    std::size_t ple_row_width_ = kDefaultPleRowWidth;
    PleFormat format_ = PleFormat::kFp8E4M3Fn;
    std::size_t row_bytes_ = kDefaultPleRowWidth;
    float fp8_weight_scale_ = 1.0f;
    std::array<uint16_t, 256> fp8_lut_{};
    mutable std::vector<uint32_t> head_cache_rows_;
    mutable std::vector<uint16_t> head_cache_fp16_;
    mutable std::unique_ptr<std::mutex[]> head_cache_mu_;
    std::size_t head_cache_slots_ = DEFAULT_HEAD_CACHE_SLOTS;
    std::size_t head_cache_mask_ = DEFAULT_HEAD_CACHE_SLOTS - 1u;
    uint64_t file_bytes_ = 0;
    uint32_t total_rows_ = 0;
    uint64_t eos_u64_ = 0;
    uint32_t eos_ = 0;
    std::array<uint64_t, 3> multipliers_{};
    std::vector<uint32_t> head_offsets_;
    std::vector<uint32_t> head_vocab_;
    std::array<uint32_t, 2> tail_{};
    std::vector<Lookup> lookups_scratch_;

    std::mutex pool_call_mu_;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable extra_pool_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> pool_threads_;
    bool pool_stop_ = false;
    uint64_t job_epoch_ = 0;
    std::size_t pending_helpers_ = 0;
    PoolMode cur_mode_ = PoolMode::kFlatRange;
    const std::vector<Lookup>* cur_lookups_ = nullptr;
    std::vector<Lookup>* cur_mut_lookups_ = nullptr;
    std::size_t cur_per_head_count_ = 0;
    uint16_t* cur_out_ = nullptr;
    std::size_t cur_workers_ = 1;
    bool cur_use_head_cache_ = false;
    bool cur_skip_cache_lookup_ = false;
    const SmallHeadsJob* cur_small_heads_ = nullptr;
    bool cur_ok_ = true;
    std::vector<LookupSlice> slices_scratch_;
    std::atomic<std::size_t> cur_slice_next_{0};
    std::atomic<bool> cur_failed_{false};

    mutable std::mutex prefetch_mu_;
    std::vector<Lookup> prefetch_lookups_;
    std::vector<TokenId> prefetch_ids_;
    std::vector<uint16_t> prefetch_out_;
    std::shared_ptr<ITensorBuffer> prefetch_direct_tensor_;
    uint16_t* prefetch_direct_dst_ = nullptr;
    std::array<uint32_t, 2> prefetch_start_tail_{};
    std::array<uint32_t, 2> prefetch_end_tail_{};
    std::future<bool> prefetch_future_;
    bool prefetch_valid_ = false;
    std::vector<Lookup> async_row_lookups_;
    std::vector<Lookup> async_worker_lookups_;
    std::vector<Lookup> async_misses_;
    std::future<bool> async_row_future_;
    std::mutex async_mu_;
    std::condition_variable async_cv_;
    std::condition_variable async_done_cv_;
    std::deque<AsyncRowJob> async_queue_;
    std::thread async_row_thread_;
    bool async_stop_ = false;
    std::size_t async_pending_ = 0;
    std::atomic<std::size_t> async_pending_atomic_{0};
    bool async_ok_ = true;
    std::size_t dispatch_workers_ = POOL_WORKERS;
    std::vector<Lookup> direct_misses_;
    bool profile_host_ = false;
    mutable std::atomic<uint64_t> cache_hits_{0};
    mutable std::atomic<uint64_t> cache_misses_{0};
};

} // namespace cann_local_lm::engine
