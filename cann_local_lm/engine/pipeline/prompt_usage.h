// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstddef>

namespace cann_local_lm::engine::internal {

// Private companion to a blocking wait. No change to the public C result layout.
// The caller and RequestHandle::Wait run on the same thread, including multimodal Generate.
struct PromptUsage {
    std::size_t prompt = 0;
    std::size_t cached = 0;
    bool available = false;
};

#if defined(__GNUC__) && !defined(CANN_LM_USAGE_IMPLEMENTATION)
// Allow the application to load an older engine with no usage instrumentation.
__attribute__((weak))
#endif
PromptUsage*
ExchangePromptUsage(PromptUsage* sink) noexcept;

#ifndef CANN_LM_USAGE_IMPLEMENTATION
class PromptUsageScope {
public:
    PromptUsageScope() noexcept
    {
        if (ExchangePromptUsage != nullptr) {
            previous_ = ExchangePromptUsage(&counts);
        }
    }

    ~PromptUsageScope()
    {
        if (ExchangePromptUsage != nullptr) {
            ExchangePromptUsage(previous_);
        }
    }

    PromptUsageScope(const PromptUsageScope&) = delete;
    PromptUsageScope& operator=(const PromptUsageScope&) = delete;

    PromptUsage counts;

private:
    PromptUsage* previous_ = nullptr;
};
#endif
} // namespace cann_local_lm::engine::internal
