/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "torch_delegate/epair_model_loader.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <ge/ge_api_v2.h>

#include "backend/epair_archive.h"
#include "backend/ge_graph_builder.h"
#include "backend/load_context.h"
#include "backend/model_info.h"
#include "backend/model_instance.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"
#include "common/memory_utils.h"

namespace td {

Status Initialize(const Options &global_options) {
  return detail::InvokeModelApi("Initialize", [&] {
    const auto status = ge::GEInitializeV2(global_options);
    if (status != ge::SUCCESS) {
      TDLOGE("GEInitializeV2 failed: ge_status=%u", status);
      return FAILED;
    }
    return SUCCESS;
  });
}

Status Finalize() {
  return detail::InvokeModelApi("Finalize", [] {
    TD_CHK_STATUS(detail::DrainDeferredSessions());
    const auto status = ge::GEFinalizeV2();
    if (status != ge::SUCCESS) {
      TDLOGE("GEFinalizeV2 failed: ge_status=%u", status);
      return FAILED;
    }
    return SUCCESS;
  });
}

class EpairModelLoader::Impl {
 public:
  explicit Impl(const char *archive_path) {
    init_status_ = detail::InvokeModelApi("EpairModelLoader", [&] { return OpenArchive(archive_path); });
  }

  Status Compile(Options session_options, Options graph_options) {
    std::lock_guard<std::mutex> lock(prepare_mutex_);
    if (session_ != nullptr || default_instance_ != nullptr) {
      TDLOGE("Compile requires a Loader that has not yet been compiled");
      return FAILED;
    }
    session_options.emplace("ge.constLifecycle", "session");
    auto session = std::make_shared<ge::GeSession>(session_options);
    std::unique_ptr<ModelInstance::Impl> first;
    TD_CHK_STATUS(CompileInstance(session, 0U, graph_options, first));
    // 首图可在第一次查询前被释放。只在此处保存可选摘要，查询失败不影响编译和执行。
    compiled_ = first->ReadSummary();
    graph_options_ = std::move(graph_options);
    session_ = std::move(session);
    pending_ = std::move(first);
    return SUCCESS;
  }

  Status GetModelInfo(ModelInfoPtr &info) const {
    info = model_info_;
    return SUCCESS;
  }

  Status GetCompiledOutputInfo(CompiledOutputInfo &info) {
    std::lock_guard<std::mutex> lock(prepare_mutex_);
    // 默认实例加载失败后可重试同一张图。仅在加载成功后公开编译时保存的摘要。
    if (default_instance_ != nullptr && !default_instance_->IsLoaded()) {
      TDLOGE("CompileAndLoad has not completed successfully");
      return FAILED;
    }
    if (compiled_.error != nullptr) {
      TDLOGE("%s", compiled_.error);
      return FAILED;
    }
    if (compiled_.is_static && compiled_.shapes.size() != model_info_->GetNumOutputs()) {
      TDLOGE("Compiled output count %zu differs from model output count %zu", compiled_.shapes.size(),
             model_info_->GetNumOutputs());
      return FAILED;
    }
    info = CompiledOutputInfo{compiled_.is_static, compiled_.shapes};
    return SUCCESS;
  }

  Status CreateInstance(const Options &options, void *stream, ModelInstancePtr &out) {
    ModelInstancePtr instance;
    {
      std::lock_guard<std::mutex> lock(prepare_mutex_);
      if (session_ == nullptr) {
        TDLOGE("CreateInstance requires a successful Compile");
        return FAILED;
      }
      detail::LoadStream load;
      TD_CHK_STATUS(load.Capture(stream));
      if (incomplete_load_ != nullptr) {
        const auto cleanup_status = incomplete_load_->Release();
        // 仅同步未完成时保留旧图。移图失败仍上报给本次调用，下次创建使用新 ID。
        if (!incomplete_load_->impl_->NeedsLoadSync()) {
          incomplete_load_.reset();
        }
        TD_CHK_STATUS(cleanup_status);
      }
      auto impl = std::move(pending_);
      if (impl == nullptr) {
        TD_CHK_STATUS(CompileInstance(session_, next_graph_id_++, graph_options_, impl));
      }
      // 先持有句柄再调用后端。若显式流同步也失败，延迟到下次创建或析构时再尝试回收。
      incomplete_load_.reset(new ModelInstance(std::move(impl)));
      const auto load_status = incomplete_load_->impl_->Load(options, load);
      if (load_status != SUCCESS) {
        if (!incomplete_load_->impl_->NeedsLoadSync()) {
          incomplete_load_.reset();
          // 回滚时 GE 的 RemoveGraph 可能再次切换当前设备。
          (void)detail::RestoreContext(load.context);
        }
        return load_status;
      }
      instance = std::move(incomplete_load_);
    }
    // 替换 out 可能触发旧实例的最后一次释放。
    out = std::move(instance);
    return SUCCESS;
  }

  Status CompileAndLoad(const Options &options, void *stream) {
    std::lock_guard<std::mutex> lock(prepare_mutex_);
    if (session_ != nullptr) {
      TDLOGE("CompileAndLoad cannot be mixed with Compile on the same Loader");
      return FAILED;
    }
    if (default_instance_ != nullptr && default_instance_->IsLoaded()) {
      return SUCCESS;
    }
    // GE 在创建会话时就可能切换当前设备，须在此之前保存显式流所属的 Context。
    detail::LoadStream load;
    TD_CHK_STATUS(load.Capture(stream));
    if (default_instance_ == nullptr) {
      // 保留原单实例接口的 AddGraph、参数传递、重复调用和加载重试语义。
      auto session = std::make_shared<ge::GeSession>(options);
      std::unique_ptr<ModelInstance::Impl> instance;
      TD_CHK_STATUS(CompileInstance(session, 0U, options, instance));
      compiled_ = instance->ReadSummary();
      default_instance_ = std::move(instance);
    }
    return default_instance_->Load(options, load);
  }

  Status RunModelWithStreamAsync(void *stream, const Tensors &inputs, Tensors &outputs) {
    TD_CHK_STATUS(CheckDefaultInstance());
    return default_instance_->RunModelWithStreamAsync(stream, inputs, outputs);
  }

  Status RunModel(const Tensors &inputs, Tensors &outputs) {
    TD_CHK_STATUS(CheckDefaultInstance());
    return default_instance_->RunModel(inputs, outputs);
  }

  Status GetGEGraph(ge::Graph *out_graph) {
    TD_ASSERT_NOTNULL(out_graph, "GetGEGraph requires non-null out_graph");
    std::lock_guard<std::mutex> lock(prepare_mutex_);
    TD_CHK_STATUS(EnsureGraph());
    const ge::Status ge_status = out_graph->CopyFrom(*graph_);
    if (ge_status != ge::GRAPH_SUCCESS) {
      TDLOGE("GetGEGraph failed: CopyFrom return ge_status=%u", static_cast<unsigned>(ge_status));
      return FAILED;
    }
    return SUCCESS;
  }

  Status GetInitStatus() const {
    return init_status_;
  }

 private:
  Status CheckDefaultInstance() const {
    if (default_instance_ == nullptr) {
      TDLOGE("Loader execution requires CompileAndLoad. Use ModelInstance for explicitly created instances");
      return FAILED;
    }
    return SUCCESS;
  }

  Status OpenArchive(const char *archive_path) {
    if (archive_path == nullptr) {
      TDLOGE("EpairModelLoader: null archive path");
      return INVALID_PARAM;
    }
    archive_ = EpairArchive::TryCreate(archive_path);
    if (archive_ == nullptr) {
      TDLOGE("Archive creation failed: %s", archive_path);
      return FAILED;
    }
    // 整图 JIT 路径只接受 annotated.epair：ge_aot 的 deployable 不含权重（已固化进 OM），
    // 继续加载只会在构图时报晦涩的"缺权重"错误（无权重的纯算子图甚至会静默成功）；损坏 / 手工拼装的归档同样拒绝。
    const EpairKind kind = archive_->Kind();
    if (kind == EpairKind::kInvalidKind) {
      TDLOGE("Initialize failed: archive is malformed (epair_kind / runner.so inconsistent), path=%s", archive_path);
      return INVALID_PARAM;
    }
    if (kind == EpairKind::kDeployable) {
      TDLOGE(
          "Initialize failed: deployable.epair cannot be executed by EpairModelLoader whole-graph JIT; use "
          "td::aot::LoadEpair instead (path=%s)",
          archive_path);
      return INVALID_PARAM;
    }
    return EnsureGraph(GeGraphBuilder::FallbackMode::kPrepare);
  }

  Status EnsureGraph(GeGraphBuilder::FallbackMode fallback = GeGraphBuilder::FallbackMode::kReuse) {
    if (graph_ != nullptr) {
      return SUCCESS;
    }
    Status builder_status = FAILED;
    GeGraphBuilder builder(*archive_, builder_status, fallback);
    if (builder_status != SUCCESS) {
      TDLOGE("Graph builder initialization failed: %s", td::StatusName(builder_status));
      return FAILED;
    }
    auto info = model_info_ == nullptr ? std::make_unique<ModelInfo::Impl>() : nullptr;
    graph_ = builder.Build(&sym_user_indices_, info == nullptr ? nullptr : &info->signature);
    if (graph_ == nullptr) {
      TDLOGE("Graph build failed: %s", archive_->Path());
      return FAILED;
    }
    if (info != nullptr) {
      model_info_.reset(new ModelInfo(std::move(info)));
    }
    return SUCCESS;
  }

  Status CompileInstance(const std::shared_ptr<ge::GeSession> &session, uint32_t graph_id, const Options &options,
                         std::unique_ptr<ModelInstance::Impl> &instance) {
    // AddGraph 可以修改图。首个 ID 消费构造时的图，此后每个 ID（含重试）独立构图。
    TD_CHK_STATUS(EnsureGraph());
    instance = std::make_unique<ModelInstance::Impl>(session, graph_id, sym_user_indices_);
    auto graph = std::move(graph_);
    return instance->Compile(*graph, options);
  }

  Status init_status_ = FAILED;
  std::unique_ptr<EpairArchive> archive_;
  std::vector<int64_t> sym_user_indices_;
  std::shared_ptr<ge::Graph> graph_;
  std::mutex prepare_mutex_;
  std::unique_ptr<ModelInstance::Impl> default_instance_;
  // 这里只管理会话内的用户图 ID，GE 可能为同一个用户图另行分配多个内部图 ID。
  uint32_t next_graph_id_ = 1U;
  Options graph_options_;
  detail::CompiledSummary compiled_;
  ModelInfoPtr model_info_;
  std::unique_ptr<ModelInstance::Impl> pending_;
  ModelInstancePtr incomplete_load_;
  // 析构先放弃 Loader 的会话引用，让失败实例在恢复调用方 Context 之前完成会话清理。
  std::shared_ptr<ge::GeSession> session_;
};

EpairModelLoader::EpairModelLoader(const char *archive_path) : impl_(MakeShared<Impl>(archive_path)) {
  if (impl_ == nullptr) {
    TDLOGE("EpairModelLoader construction failed: Impl allocation failed");
    return;
  }
}

EpairModelLoader::~EpairModelLoader() = default;

Status EpairModelLoader::Compile(const Options &options) {
  return Compile(options, options);
}

Status EpairModelLoader::Compile(const Options &session_options, const Options &graph_options) {
  TD_CHK_STATUS(GetInitStatus());
  return detail::InvokeModelApi("Compile", [&] { return impl_->Compile(session_options, graph_options); });
}

Status EpairModelLoader::GetModelInfo(ModelInfoPtr &info) const {
  TD_CHK_STATUS(GetInitStatus());
  return detail::InvokeModelApi("GetModelInfo", [&] { return impl_->GetModelInfo(info); });
}

Status EpairModelLoader::GetCompiledOutputInfo(CompiledOutputInfo &info) const {
  TD_CHK_STATUS(GetInitStatus());
  return detail::InvokeModelApi("GetCompiledOutputInfo", [&] { return impl_->GetCompiledOutputInfo(info); });
}

Status EpairModelLoader::CreateInstance(const Options &options, void *stream, ModelInstancePtr &out) {
  TD_CHK_STATUS(GetInitStatus());
  return detail::InvokeModelApi("CreateInstance", [&] { return impl_->CreateInstance(options, stream, out); });
}

Status EpairModelLoader::CompileAndLoad(const std::map<ge::AscendString, ge::AscendString> &options, void *stream) {
  TD_CHK_STATUS(GetInitStatus());
  return detail::InvokeModelApi("CompileAndLoad", [&] { return impl_->CompileAndLoad(options, stream); });
}

Status EpairModelLoader::RunModelWithStreamAsync(void *stream, const std::vector<gert::Tensor> &inputs,
                                                 std::vector<gert::Tensor> &outputs) {
  TD_CHK_STATUS(GetInitStatus());
  return impl_->RunModelWithStreamAsync(stream, inputs, outputs);
}

Status EpairModelLoader::RunModel(const std::vector<gert::Tensor> &inputs, std::vector<gert::Tensor> &outputs) {
  TD_CHK_STATUS(GetInitStatus());
  return impl_->RunModel(inputs, outputs);
}

Status EpairModelLoader::GetGEGraph(ge::Graph *graph) const {
  TD_CHK_STATUS(GetInitStatus());
  return detail::InvokeModelApi("GetGEGraph", [&] { return impl_->GetGEGraph(graph); });
}

Status EpairModelLoader::GetInitStatus() const {
  return impl_ != nullptr ? impl_->GetInitStatus() : INTERNAL_ERROR;
}

}  // namespace td
