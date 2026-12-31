// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdlib>

namespace cann_local_lm::engine {

/// Read a non-empty environment variable value, or nullptr if unset/empty.
inline const char* GetNonEmptyEnv(const char* name) noexcept
{
    const char* v = (name != nullptr) ? std::getenv(name) : nullptr;
    return (v != nullptr && v[0] != '\0') ? v : nullptr;
}

/// Read canonical `CANN_LM_*` environment variable with optional legacy `CANN_LLM_*` fallback.
inline const char* GetEnvWithFallback(const char* primary, const char* legacy = nullptr) noexcept
{
    const char* v = GetNonEmptyEnv(primary);
    return v != nullptr ? v : GetNonEmptyEnv(legacy);
}

} // namespace cann_local_lm::engine
