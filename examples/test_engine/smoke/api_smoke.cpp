// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/context.h"
#include "api/cpp/engine_executor.h"
#include "api/cpp/request_handle.h"
#include "infra/status.h"
#include "api/cpp/types.h"

int main()
{
    cann_local_lm::engine::EngineOptions opts;
    cann_local_lm::engine::ModelArtifact artifact{}; // SR20260903001：单一构件（双图位）
    cann_local_lm::engine::EngineExecutor exec(artifact, opts);

    // CreateContext now succeeds (pipeline creates real context)
    cann_local_lm::engine::Context ctx;
    cann_local_lm::engine::Status s = exec.CreateContext(&ctx);
    if (!s.ok()) {
        return 1;
    }
    if (!static_cast<bool>(ctx)) {
        return 2;
    }

    // (ADR-0002) GenerateAsync with no active context -> INVALID_STATE (S2)
    cann_local_lm::engine::Prompt p;
    p.text = "hi";
    cann_local_lm::engine::SamplingParams sp;
    cann_local_lm::engine::RequestHandle h;
    s = exec.GenerateAsync(p, sp, cann_local_lm::engine::RequestOptions{}, &h);
    if (s.code != cann_local_lm::engine::Status::INVALID_STATE) {
        return 3;
    }

    // SetContext unregistered id -> NOT_FOUND (S3); activate created -> SUCCESS
    s = exec.SetContext(cann_local_lm::engine::ContextId{999});
    if (s.code != cann_local_lm::engine::Status::NOT_FOUND) {
        return 4;
    }
    s = exec.SetContext(ctx.id());
    if (!s.ok()) {
        return 5;
    }

    // GenerateAsync with active context on no-model executor -> error
    s = exec.GenerateAsync(p, sp, cann_local_lm::engine::RequestOptions{}, &h);
    if (s.ok()) {
        return 6;
    }

    // Cancel on empty handle → SUCCESS (idempotent)
    cann_local_lm::engine::Status cs = h.Cancel();
    if (!cs.ok()) {
        return 7;
    }

    // ContextCancel on created (active) context → SUCCESS
    cann_local_lm::engine::ContextId cid = ctx.id();
    s = exec.CancelContext(cid);
    if (!s.ok()) {
        return 8;
    }

    // DestroyContext → SUCCESS (idempotent)
    s = exec.DestroyContext(cid);
    if (!s.ok()) {
        return 9;
    }

    return 0;
}
