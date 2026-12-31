// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "pipeline/linear_checkpoints.h"
#include "infra/env_utils.h"

#include <cstdlib>
#include <limits>

namespace cann_local_lm::engine {
namespace {

bool ParseEnvSize(const char* raw, size_t* out) noexcept
{
    if (raw == nullptr || raw[0] == '\0' || out == nullptr) {
        return false;
    }
    char* endp = nullptr;
    const unsigned long long val = std::strtoull(raw, &endp, 10);
    if (endp == raw || *endp != '\0') {
        return false;
    }
    *out = static_cast<size_t>(std::min<unsigned long long>(val, std::numeric_limits<size_t>::max()));
    return true;
}

} // namespace

size_t LinearCheckpoints::ByteBudgetBytes() noexcept
{
    size_t mb = 0;
    const char* env = GetEnvWithFallback("CANN_LM_LINEAR_CKPT_BUDGET_MB", "CANN_LLM_LINEAR_CKPT_BUDGET_MB");
    if (!ParseEnvSize(env, &mb)) {
        return BYTE_BUDGET;
    }
    constexpr size_t kMiB = size_t{1024} * size_t{1024};
    if (mb > std::numeric_limits<size_t>::max() / kMiB) {
        return std::numeric_limits<size_t>::max();
    }
    return mb * kMiB;
}

size_t LinearCheckpoints::PointCapacity() noexcept
{
    size_t pts = 0;
    const char* env = GetEnvWithFallback("CANN_LM_LINEAR_CKPT_POINTS", "CANN_LLM_LINEAR_CKPT_POINTS");
    if (!ParseEnvSize(env, &pts)) {
        return POINT_CAPACITY;
    }
    return pts;
}
LinearCheckpoints::Points::iterator LinearCheckpoints::Erase(Points::iterator it)
{
    reserved_ -= it->bytes;
    return points_.erase(it);
}

void LinearCheckpoints::Prune(size_t cap)
{
    for (auto it = points_.begin(); it != points_.end();) {
        if (it->owner == this && it->end > cap) {
            it = Erase(it);
        } else {
            ++it;
        }
    }
}

size_t LinearCheckpoints::SnapshotSize(const LinearStatePool& pool, bool committed_only)
{
    for (int layer : pool.LinearLayerIds()) {
        const auto conv = pool.ConvTensor(layer);
        const auto r = pool.RTensor(layer);
        for (const auto& t : {conv, r}) {
            if (!t || !t->GetSize() || t->GetTensorDesc().dims.empty()) {
                return 0;
            }
#ifndef CANN_LM_USE_CANN_ACL
            // AscendCL snapshots copy the committed device bank through ReadStateTensorBuffer.
            if (!t->GetData()) {
                return 0;
            }
#endif
            if (!committed_only && t->GetTensorDesc().dims.front() != 1) {
                return 0;
            }
        }
    }
    const size_t bytes = pool.SnapshotBytes(committed_only);
    const size_t budget = ByteBudgetBytes();
    if (budget == 0 || PointCapacity() == 0 || bytes == 0 || bytes > budget) {
        return 0;
    }
    return bytes;
}

size_t LinearCheckpoints::Align(std::vector<Frame> next, size_t cap, size_t& matched)
{
    size_t i = 0;
    while (i < frames.size() && i < next.size() && frames[i].Same(next[i]) && frames[i].end <= cap) {
        ++i;
    }
    if (i < frames.size()) {
        cap = std::min(cap, frames[i].begin);
    }
    if (i < next.size()) {
        cap = std::min(cap, next[i].begin);
    }
    if (i < frames.size() && matched < frames[i].end) {
        matched = std::min(matched, frames[i].begin);
    }
    if (i < next.size() && matched < next[i].end) {
        matched = std::min(matched, next[i].begin);
    }
    if (i < frames.size() && (i >= next.size() || !frames[i].Same(next[i]))) {
        matched = std::min(matched, frames[i].begin);
    }
    if (i < next.size() && (i >= frames.size() || !frames[i].Same(next[i]))) {
        matched = std::min(matched, next[i].begin);
    }
    frames = std::move(next);
    return cap;
}

void LinearCheckpoints::Slice(const std::vector<TokenId>& ids, size_t start, size_t limit,
                              std::vector<std::vector<TokenId>>& chunks) const
{
    // Frames were validated against these IDs before Align. A large frame
    // can span forwards, but Save rejects every cursor inside that frame.
    auto emit = [&ids, &start, limit, &chunks](size_t stop) {
        while (start < stop) {
            const size_t length = std::min(limit, stop - start);
            chunks.emplace_back(ids.begin() + start, ids.begin() + start + length);
            start += length;
        }
    };
    for (const auto& frame : frames) {
        emit(frame.begin);
        if (!frame.key.size) {
            break; // no safe checkpoint after an unkeyed image
        }
        emit(frame.end);
    }
    emit(ids.size());
}

void LinearCheckpoints::DropPoints()
{
    std::lock_guard<std::mutex> lock(mutex_);
    Prune(0);
}

void LinearCheckpoints::Clear()
{
    DropPoints();
    frames.clear();
}

bool LinearCheckpoints::IsBlockedByImageFrame(size_t end) const noexcept
{
    for (const auto& f : frames) {
        if (end > f.begin && (end < f.end || f.key.size == 0u)) {
            return true;
        }
    }
    return false;
}

LinearCheckpoints::Points::iterator LinearCheckpoints::FindOldestOwnerPointLocked() noexcept
{
    for (auto it = points_.begin(); it != points_.end(); ++it) {
        if (it->owner == this) {
            return it;
        }
    }
    return points_.end();
}

bool LinearCheckpoints::EvictForSaveLocked(size_t end, size_t point_cap, size_t budget, size_t total_bytes)
{
    size_t count = 0;
    for (auto it = points_.begin(); it != points_.end(); ++it) {
        if (it->owner != this) {
            continue;
        }
        if (it->end >= end) {
            return false;
        }
        ++count;
    }
    while (count >= point_cap) {
        const auto victim = FindOldestOwnerPointLocked();
        if (victim == points_.end()) {
            break;
        }
        Erase(victim);
        --count;
    }
    while (!points_.empty() && reserved_ > budget - total_bytes) {
        Erase(points_.begin());
    }
    return true;
}

void LinearCheckpoints::Save(LinearStatePool& pool, size_t end, bool committed_only, DraftSnapshot draft,
                             int32_t mrope_delta)
{
    if (end == 0u || IsBlockedByImageFrame(end)) {
        return;
    }
    const size_t budget = ByteBudgetBytes();
    const size_t point_cap = PointCapacity();
    if (budget == 0u || point_cap == 0u) {
        return;
    }
    const auto state_bytes = SnapshotSize(pool, committed_only);
    const size_t draft_bytes = draft.valid ? draft.ByteSize() : 0u;
    if (state_bytes == 0u || draft_bytes > budget - state_bytes) {
        return;
    }
    const size_t total_bytes = state_bytes + draft_bytes;
    Bytes snapshot(state_bytes);
    if (!pool.SaveSnapshot(snapshot.data(), snapshot.size(), committed_only).ok()) {
        return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!EvictForSaveLocked(end, point_cap, budget, total_bytes)) {
        return;
    }
    points_.push_back(Point{this, end, total_bytes, mrope_delta, std::move(snapshot), std::move(draft)});
    reserved_ += total_bytes;
}

size_t LinearCheckpoints::Resume(LinearStatePool& pool, size_t cap, bool committed_only, DraftSnapshot* draft_out,
                                 int32_t* mrope_delta_out)
{
    if (draft_out != nullptr) {
        *draft_out = DraftSnapshot{};
    }
    std::lock_guard<std::mutex> lock(mutex_);
    Prune(cap);
    auto best = points_.end();
    for (auto it = points_.begin(); it != points_.end(); ++it) {
        if (it->owner == this && (best == points_.end() || it->end > best->end)) {
            best = it;
        }
    }
    if (best == points_.end()) {
        if (mrope_delta_out != nullptr) {
            *mrope_delta_out = 0;
        }
        return 0;
    }
    if (!pool.RestoreSnapshot(best->data.data(), best->data.size(), committed_only).ok()) {
        Prune(0);
        if (mrope_delta_out != nullptr) {
            *mrope_delta_out = 0;
        }
        return 0;
    }
    if (draft_out != nullptr) {
        *draft_out = best->draft;
    }
    if (mrope_delta_out != nullptr) {
        *mrope_delta_out = best->mrope_delta;
    }
    points_.splice(points_.end(), points_, best);
    return best->end;
}
} // namespace cann_local_lm::engine
