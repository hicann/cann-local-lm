// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
#include "pipeline/cache_policy.h"
#include "core/component/linear_state_pool/linear_state_pool.h"
#include <algorithm>
#include <list>
#include <mutex>

namespace cann_local_lm::engine {
// Access only under the executor's single active generation lease.
// KV remains in the context pool. Recurrent states must match its exact cursor.
class LinearCheckpoints {
    using Bytes = std::vector<unsigned char>;
    static constexpr size_t BYTE_BUDGET = 160 * 1024 * 1024;
    static constexpr size_t POINT_CAPACITY = 4;

public:
    struct DraftSnapshot {
        Bytes prev_target_residual;
        Bytes draft_tail;
        bool valid = false;
        size_t ByteSize() const noexcept { return prev_target_residual.size() + draft_tail.size(); }
    };

private:
    struct Point {
        const LinearCheckpoints* owner;
        size_t end;
        size_t bytes;
        int32_t mrope_delta;
        Bytes data;
        DraftSnapshot draft;
    };
    // Never dereference another Context. A shared LRU lets a new Context
    // make progress even when older, idle Contexts filled the byte budget.
    using Points = std::list<Point>;
    inline static std::mutex mutex_;
    inline static Points points_;
    inline static size_t reserved_ = 0;

    static Points::iterator Erase(Points::iterator it);

    bool IsBlockedByImageFrame(size_t end) const noexcept;
    Points::iterator FindOldestOwnerPointLocked() noexcept;
    bool EvictForSaveLocked(size_t end, size_t point_cap, size_t budget, size_t total_bytes);
    void Prune(size_t cap);

    static size_t SnapshotSize(const LinearStatePool& pool, bool committed_only);

public:
    static size_t ByteBudgetBytes() noexcept;
    static size_t PointCapacity() noexcept;
    static bool CanSnapshot(const LinearStatePool& pool, bool committed_only = false)
    {
        return SnapshotSize(pool, committed_only) != 0;
    }

    explicit LinearCheckpoints(const CachePolicy& selected) : policy(selected) {}
    const CachePolicy& policy;
    LinearCheckpoints(const LinearCheckpoints&) = delete;
    LinearCheckpoints& operator=(const LinearCheckpoints&) = delete;
    ~LinearCheckpoints() { DropPoints(); }

    struct Frame {
        size_t begin;
        size_t end;
        ImageIdentity key;
        ImageLayout layout;
        bool Same(const Frame& other) const
        {
            return begin == other.begin && end == other.end && key.size && key.size == other.key.size &&
                   key.digest == other.key.digest && layout.thumbnail.rows == other.layout.thumbnail.rows &&
                   layout.thumbnail.cols == other.layout.thumbnail.cols && layout.tile.rows == other.layout.tile.rows &&
                   layout.tile.cols == other.layout.tile.cols && layout.slices.rows == other.layout.slices.rows &&
                   layout.slices.cols == other.layout.slices.cols;
        }
    };
    std::vector<Frame> frames;
    size_t Align(std::vector<Frame> next, size_t cap, size_t& matched);
    void Slice(const std::vector<TokenId>& ids, size_t start, size_t limit,
               std::vector<std::vector<TokenId>>& chunks) const;
    void DropPoints();

    void Clear();

    void Save(LinearStatePool& pool, size_t end, bool committed_only = false)
    {
        Save(pool, end, committed_only, DraftSnapshot{}, 0);
    }
    void Save(LinearStatePool& pool, size_t end, bool committed_only, DraftSnapshot draft, int32_t mrope_delta = 0);

    size_t Resume(LinearStatePool& pool, size_t cap, bool committed_only = false, DraftSnapshot* draft_out = nullptr,
                  int32_t* mrope_delta_out = nullptr);
};
} // namespace cann_local_lm::engine
