// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/cpp/engine_executor.h"

#include "pipeline/pipeline_executor.h"
#include "infra/log.h"

#include <utility>

namespace cann_local_lm::engine {

class EngineExecutor::Impl {
public:
    Impl(ModelArtifact artifact, EngineOptions options) : artifact_(std::move(artifact)), options_(options)
    {
        init_pipeline();
    }

    /// 构造期初始化结果（init_pipeline 落笔；pipeline 级加载失败码原样透传）
    Status init_status_;

    CacheCapability GetCacheCapability() const noexcept
    {
        return pipeline_ ? pipeline_->GetCacheCapability() : CacheCapability::None;
    }
    int HiddenSize() const noexcept { return pipeline_ ? pipeline_->HiddenSize() : 0; }
    std::string ModelType() const { return pipeline_ ? pipeline_->ModelType() : std::string{}; }

    Status CreateContext(Context* out, CachePolicyMode mode = CachePolicyMode::Default)
    {
        if (!pipeline_) {
            return Status::FAILURE;
        }
        return pipeline_->CreateContextWithCachePolicy(out, mode);
    }
    Status DestroyContext(ContextId cid)
    {
        if (!pipeline_) {
            return Status::SUCCESS;
        }
        return pipeline_->DestroyContext(cid);
    }
    Status SetContext(ContextId cid)
    {
        if (!pipeline_) {
            return Status::SUCCESS;
        }
        return pipeline_->SetContext(cid);
    }
    Status ConfigureContext(ContextId cid, const ContextOptions& opts)
    {
        if (!pipeline_) {
            return Status::FAILURE;
        }
        return pipeline_->ConfigureContext(cid, opts);
    }
    Status CancelContext(ContextId cid)
    {
        if (!pipeline_) {
            return Status::FAILURE;
        }
        return pipeline_->CancelContext(cid);
    }

    Status Generate(const Prompt& p, const SamplingParams& s, const RequestOptions& ro, Result* out)
    {
        if (!pipeline_) {
            return Status::FAILURE;
        }
        return pipeline_->Generate(p, s, ro, out);
    }
    Status GenerateAsync(const Prompt& p, const SamplingParams& s, const RequestOptions& ro, RequestHandle* out,
                         StreamCallback cb)
    {
        if (!pipeline_) {
            return Status::FAILURE;
        }
        return pipeline_->GenerateAsync(p, s, ro, out, cb);
    }

private:
    ModelArtifact artifact_{};
    EngineOptions options_{};
    std::unique_ptr<PipelineExecutorBase> pipeline_;

    void init_pipeline()
    {
        // D-08：组件创建与 meta_json 解析均下沉 pipeline 构造；L1 仅转发。
        Status st = PipelineExecutorFactory::create(PipelineType::Autoregressive, artifact_, options_, &pipeline_);
        if (!st.ok()) {
            CANN_LLM_LOGE("engine.init: pipeline create failed (st=%d)", st.code);
            init_status_ = st; // 加载失败即终止：记失败码供 InitStatus 上抛
        }
    }
};

EngineExecutor::EngineExecutor(const ModelArtifact& artifact, const EngineOptions& options)
    : impl_(std::make_unique<Impl>(artifact, options))
{}

Status EngineExecutor::InitStatus() const { return impl_->init_status_; }

CacheCapability EngineExecutor::GetCacheCapability() const noexcept
{
    return impl_ ? impl_->GetCacheCapability() : CacheCapability::None;
}

int EngineExecutor::HiddenSize() const noexcept { return impl_ ? impl_->HiddenSize() : 0; }

std::string EngineExecutor::ModelType() const { return impl_ ? impl_->ModelType() : std::string{}; }

EngineExecutor::~EngineExecutor() = default;
EngineExecutor::EngineExecutor(EngineExecutor&&) noexcept = default;
EngineExecutor& EngineExecutor::operator=(EngineExecutor&&) noexcept = default;

Status EngineExecutor::CreateContext(Context* out) { return impl_->CreateContext(out); }
Status EngineExecutor::CreateContextWithCachePolicy(Context* out, CachePolicyMode mode)
{
    return impl_->CreateContext(out, mode);
}
Status EngineExecutor::DestroyContext(ContextId cid) { return impl_->DestroyContext(cid); }
Status EngineExecutor::SetContext(ContextId cid) { return impl_->SetContext(cid); }
Status EngineExecutor::ConfigureContext(ContextId cid, const ContextOptions& o)
{
    return impl_->ConfigureContext(cid, o);
}
Status EngineExecutor::CancelContext(ContextId cid) { return impl_->CancelContext(cid); }

Status EngineExecutor::Generate(const Prompt& p, const SamplingParams& s, const RequestOptions& ro, Result* out)
{
    return impl_->Generate(p, s, ro, out);
}
Status EngineExecutor::GenerateAsync(const Prompt& p, const SamplingParams& s, const RequestOptions& ro,
                                     RequestHandle* out, StreamCallback cb)
{
    return impl_->GenerateAsync(p, s, ro, out, cb);
}

} // namespace cann_local_lm::engine
