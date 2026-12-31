// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/c/c_api.h"
#include "infra/env_utils.h"

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>

namespace {
using BeginState = int (*)();
using EndState = void (*)();

class StateScope {
public:
    StateScope() = default;
    StateScope(const StateScope&) = delete;
    StateScope& operator=(const StateScope&) = delete;
    StateScope(StateScope&&) noexcept = delete;
    StateScope& operator=(StateScope&&) noexcept = delete;
    ~StateScope();
    bool Enter();

private:
    EndState end_ = nullptr;
};

StateScope::~StateScope()
{
    if (end_ != nullptr) {
        end_();
    }
}

bool StateScope::Enter()
{
    const char* managed = cann_local_lm::engine::GetEnvWithFallback("CANN_LM_EXTERNAL_STATE_SYNC", "M47_STOCK_MANAGED");
    if (!managed || std::strcmp(managed, "1") != 0) {
        return true;
    }
    // The optional state synchronization library exports C functions via the loader.
    auto begin = reinterpret_cast<BeginState>(dlsym(RTLD_DEFAULT, "cann_lm_external_context_begin"));
    auto end = reinterpret_cast<EndState>(dlsym(RTLD_DEFAULT, "cann_lm_external_context_end"));
    if (!begin || !end) {
        begin = reinterpret_cast<BeginState>(dlsym(RTLD_DEFAULT, "m47_stock_context_begin"));
        end = reinterpret_cast<EndState>(dlsym(RTLD_DEFAULT, "m47_stock_context_end"));
    }
    if (!begin || !end || begin() != 0) {
        return false;
    }
    end_ = end;
    return true;
}
} // namespace

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorGenerateTextStream(CANN_LMEngine_Executor* executor,
                                                                         const char* text,
                                                                         const CANN_LMEngine_RequestOptions* options,
                                                                         const CANN_LMEngine_StreamOptions* stream,
                                                                         CANN_LMEngine_Result* out)
{
    if (!out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = {};
    if (!executor || !text || !stream || !stream->callback) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    StateScope state;
    if (!state.Enter()) {
        return CANN_LM_ENGINE_INVALID_STATE;
    }
    CANN_LMEngine_Request* raw = nullptr;
    const auto status = CANN_LMEngine_ExecutorGenerateAsync(executor, text, nullptr, options, &raw, stream->callback,
                                                            stream->user_data);
    if (status != CANN_LM_ENGINE_SUCCESS) {
        return status;
    }
    const std::unique_ptr<CANN_LMEngine_Request, decltype(&CANN_LMEngine_RequestDestroy)> request(
        raw, CANN_LMEngine_RequestDestroy);
    return CANN_LMEngine_RequestWait(request.get(), out);
}
