// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
#include "api/cpp/types.h"

namespace cann_local_lm::engine {
// Policy selects checkpoint boundaries only. State copying, cursor validation,
// eviction and whole-image matching remain independent of the strategy.
class CachePolicy {
public:
    virtual ~CachePolicy() = default;
    virtual bool SplitAtImages(size_t resume, size_t promptSize, size_t imageCount) const = 0;
    static const CachePolicy* Resolve(CachePolicyMode mode);
};

} // namespace cann_local_lm::engine
