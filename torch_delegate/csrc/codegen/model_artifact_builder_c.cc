/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/model_artifact_builder_c.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <graph/graph.h>

#include "codegen/external_weight_collector.h"
#include "codegen/model_artifact_builder.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace {

thread_local std::string g_last_error;
// 本次 C ABI 调用内第一条 ERROR 日志（根因）：LastError 借此带出具体信息（plog 之外的诊断通道）。
thread_local std::string g_error_detail;

void SetLastError(std::string message, td::Status status) {
  message += ": status=";
  message += td::StatusName(status);
  if (!g_error_detail.empty()) {
    message += " (";
    message += g_error_detail;
    message += ")";
  }
  g_last_error = std::move(message);
}

template <typename Callable>
int64_t RunGuarded(const char *stage, Callable &&callable) {
  td::ErrorLogCapture capture(&g_error_detail);
  try {
    const int64_t status = callable();
    // 成功调用清掉上一次失败遗留的错误串：LastError 只在最近一次调用失败时才有意义。
    if (status == td::SUCCESS) {
      g_last_error.clear();
    }
    return status;
  } catch (const std::exception &e) {
    try {
      SetLastError(std::string(stage) + " failed: " + e.what(), td::INTERNAL_ERROR);
    } catch (...) {
    }
    TDLOGE("TdModelArtifactBuilder%s exception: %s", stage, e.what());
    return td::INTERNAL_ERROR;
  } catch (...) {
    try {
      SetLastError(std::string(stage) + " failed: unknown exception", td::INTERNAL_ERROR);
    } catch (...) {
    }
    TDLOGE("TdModelArtifactBuilder%s unknown exception", stage);
    return td::INTERNAL_ERROR;
  }
}

// 句柄：对外 builder + 收集到的外置权重条目 + 合并后的对外视图（下次 Build 前有效）。
struct BuilderHandle {
  std::unique_ptr<td::ModelArtifactBuilder> builder;
  td::TdArtifactOutput base{};
  td::ArtifactEntries extra;
  std::vector<td::TdArtifactEntry> view;
};

}  // namespace

int64_t TdModelArtifactBuilderCreate(const td::TdArtifactOptions *options, TdModelArtifactBuilderHandle **handle) {
  return RunGuarded("Create", [&]() -> int64_t {
    if (handle == nullptr) {
      SetLastError("Create failed: handle out param is null", td::INVALID_PARAM);
      TDLOGE("TdModelArtifactBuilderCreate failed: handle out param is null");
      return td::INVALID_PARAM;
    }
    *handle = nullptr;
    std::unique_ptr<BuilderHandle> state(new BuilderHandle());
    state->builder = std::make_unique<td::ModelArtifactBuilder>(options);
    // 选项非法在 Create 即报错，不产出半有效句柄。
    const td::Status init_status = state->builder->InitStatus();
    if (init_status != td::SUCCESS) {
      SetLastError("Create failed: invalid TdArtifactOptions", init_status);
      return init_status;
    }
    *handle = reinterpret_cast<TdModelArtifactBuilderHandle *>(state.release());
    return td::SUCCESS;
  });
}

int64_t TdModelArtifactBuilderBuild(TdModelArtifactBuilderHandle *handle, void *graph, const char *subgraph_name,
                                    const char *collect_dir, td::TdArtifactOutput *out) {
  return RunGuarded("Build", [&]() -> int64_t {
    if (handle == nullptr || graph == nullptr || subgraph_name == nullptr || out == nullptr) {
      SetLastError("Build failed: null argument", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    BuilderHandle &state = *reinterpret_cast<BuilderHandle *>(handle);
    state.extra.clear();
    state.view.clear();
    auto *ge_graph = reinterpret_cast<ge::Graph *>(graph);
    // struct_size 同时是入参：调用方据此声明持有的结构体容量，过小时不能写入。
    if (out->struct_size < sizeof(td::TdArtifactOutput)) {
      SetLastError("Build failed: TdArtifactOutput struct_size is too small", td::INVALID_PARAM);
      return td::INVALID_PARAM;
    }
    // 收集目录须为本次构建专用：目录里既有文件不能被当作权重收集并删除（与 HeteroCodegen 的约束一致）。
    const bool collect = collect_dir != nullptr && collect_dir[0] != '\0';
    if (collect) {
      const td::Status empty_status = td::EnsureEmptyDirectory(collect_dir);
      if (empty_status != td::SUCCESS) {
        SetLastError("Build failed: external weight dir is not empty", empty_status);
        return empty_status;
      }
    }
    state.base.struct_size = sizeof(td::TdArtifactOutput);
    const td::Status status = state.builder->Build(*ge_graph, subgraph_name, &state.base);
    if (status != td::SUCCESS) {
      if (collect) {
        (void)td::ClearDirectory(collect_dir);
      }
      SetLastError("Build failed", status);
      return status;
    }
    if (collect) {
      const std::string prefix = std::string("npu/") + subgraph_name + "/";
      const td::Status collect_status = td::CollectExternalWeights(collect_dir, prefix, state.extra);
      if (collect_status != td::SUCCESS) {
        SetLastError("Build failed: collect external weights", collect_status);
        return collect_status;
      }
    }
    for (uint64_t i = 0; i < state.base.entry_count; ++i) {
      state.view.push_back(state.base.entries[i]);
    }
    for (const td::ArtifactEntry &entry : state.extra) {
      td::TdArtifactEntry item{};
      item.logical_name = entry.logical_name.c_str();
      item.kind = static_cast<int32_t>(entry.kind);
      item.file_mode = entry.file_mode;
      item.data = entry.data.data();
      item.size = entry.data.size();
      state.view.push_back(item);
    }
    out->struct_size = sizeof(td::TdArtifactOutput);
    out->entries = state.view.data();
    out->entry_count = state.view.size();
    return td::SUCCESS;
  });
}

int64_t TdModelArtifactBuilderDestroy(TdModelArtifactBuilderHandle *handle) {
  return RunGuarded("Destroy", [&]() -> int64_t {
    if (handle == nullptr) {
      return td::SUCCESS;
    }
    delete reinterpret_cast<BuilderHandle *>(handle);
    return td::SUCCESS;
  });
}

const char *TdModelArtifactBuilderLastError() {
  return g_last_error.c_str();
}
