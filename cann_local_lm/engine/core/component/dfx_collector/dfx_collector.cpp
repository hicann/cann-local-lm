// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// DfxCollector 实现。DESIGN M-04。
#include "core/component/dfx_collector/dfx_collector.h"

namespace cann_local_lm::engine {

DfxCollector::DfxCollector(DfxConfig cfg, std::shared_ptr<KvCachePool> pool)
    : cfg_(std::move(cfg)), pool_(std::move(pool))
{}

Status DfxCollector::OnForwardStart(const std::vector<std::shared_ptr<ITensorBuffer>>& /*inputs*/,
                                    const std::vector<SlotId>& /*slots*/, bool dump)
{
    if (!cfg_.io_dump || !dump) {
        return Status::SUCCESS;
    }
    return Status::SUCCESS;
}

Status DfxCollector::OnForwardEnd(const std::shared_ptr<ITensorBuffer>& /*logits*/, double /*elapsed_us*/)
{
    if (cfg_.timing) {
        forward_count_.fetch_add(1, std::memory_order_relaxed);
    }
    return Status::SUCCESS;
}

Status DfxCollector::PoolSnapshot(std::vector<SlotInfo>* out) const
{
    if (!pool_ || !out) {
        return Status::FAILURE;
    }
    return pool_->Snapshot(out);
}

Status DfxCollector::FlushTimings(void* out) const
{
    if (out) {
        *static_cast<int*>(out) = forward_count_.load(std::memory_order_relaxed);
    }
    return Status::SUCCESS;
}

} // namespace cann_local_lm::engine
