// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the License for more details.
#pragma once

#include "api/cpp/engine_executor.h"
#include "infra/status.h"
#include "pipeline/pipeline_executor.h"

#include <memory>

namespace cann_local_lm::engine {

/// Qwen4-35B-A3B v68 pipeline backed by EmoeQ4Full41 + DFlash2 + Sparse QSA OMCs.
/// Implements the standard PipelineExecutorBase surface so existing
/// CANN_LMEngine_ExecutorCreate / ContextCreate / ExecutorGenerate /
/// ExecutorGenerateAsync and `cllm generate` / `cllm chat` work unchanged.
class Qwen4Full41PipelineExecutor final : public PipelineExecutorBase {
public:
    Qwen4Full41PipelineExecutor(const ModelArtifact& artifact, const EngineOptions& options);
    ~Qwen4Full41PipelineExecutor() override;

    Status InitStatus() const noexcept { return init_status_; }

    int HiddenSize() const noexcept override { return 2048; }
    std::string ModelType() const override;

    Status CreateContext(Context* out) override;
    Status DestroyContext(ContextId context_id) override;
    Status SetContext(ContextId context_id) override;
    Status ConfigureContext(ContextId context_id, const ContextOptions& options) override;
    Status CancelContext(ContextId context_id) override;
    Status Generate(const Prompt& prompt, const SamplingParams& sampling_params, const RequestOptions& request_options,
                    Result* out) override;
    Status GenerateAsync(const Prompt& prompt, const SamplingParams& sampling_params,
                         const RequestOptions& request_options, RequestHandle* out, StreamCallback callback) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Status init_status_;
};

} // namespace cann_local_lm::engine
