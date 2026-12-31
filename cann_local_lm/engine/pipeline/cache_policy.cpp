// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "pipeline/cache_policy.h"

namespace cann_local_lm::engine {
const CachePolicy* CachePolicy::Resolve(CachePolicyMode mode)
{
    struct Natural final : CachePolicy {
        bool SplitAtImages(size_t, size_t, size_t) const override { return false; }
    };
    struct ImageAware final : CachePolicy {
        bool SplitAtImages(size_t, size_t, size_t n) const override { return n != 0; }
    };
    static const Natural natural;
    static const ImageAware aware;
    // TODO(Adaptive): compare extra graph executions with expected replay savings.
    // Until implemented, creation rejects Adaptive and unknown values explicitly.
    if (mode == CachePolicyMode::Natural) {
        return &natural;
    }
    if (mode == CachePolicyMode::ImageAware) {
        return &aware;
    }
    return nullptr;
}
} // namespace cann_local_lm::engine
