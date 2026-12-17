/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <ge/ge_api_v2.h>

/// Test-only control interface for the GE API stub.
/// Include this header only from test files, never from production code.
namespace td {
namespace stub {

class GeApiStub {
 public:
  static GeApiStub &Instance();

  void Reset();
  void SetSessionAllocationFailure(bool fail);
  void SetSessionCreateHook(std::function<void()> hook);
  void SetLoadGraphHook(std::function<void()> hook);
  void SetRemoveGraphHook(std::function<void()> hook);
  void SetAddGraphStatus(ge::Status status);
  void SetCompileGraphStatus(ge::Status status);
  void SetLoadGraphStatus(ge::Status status);
  void SetRunGraphStatus(ge::Status status);
  size_t RegisteredGraphCount();
  bool IsGraphCompiled(uint32_t graph_id);
  bool IsGraphLoaded(uint32_t graph_id);

  using Options = std::map<ge::AscendString, ge::AscendString>;
  struct Calls {
    Options initialize;
    size_t finalize_count = 0;
    std::vector<Options> sessions;
    std::vector<Options> graphs;
    std::vector<Options> loads;
    std::vector<void *> load_streams;
    std::vector<uint32_t> added;
    std::vector<ge::Graph> registered_graphs;
    std::vector<uint32_t> compiled;
    std::vector<uint32_t> loaded;
    std::vector<uint32_t> removed;
    std::vector<uint32_t> summaries;
    std::vector<uint32_t> sync_runs;
    std::vector<uint32_t> async_runs;
  };
  Calls GetCalls();
  void SetSummary(bool is_static, const std::vector<std::vector<int64_t>> &shapes);
  void SetSummaryFailure(bool fail);
  void SetOutputShapesStatus(ge::Status status);
  void SetRemoveGraphStatus(ge::Status status);
  void SetRemoveGraphAllocationFailure(bool fail);
  void SetUnloadModelStatus(ge::Status status);
  void SetInitializeStatus(ge::Status status);
  void SetFinalizeStatus(ge::Status status);

 private:
  GeApiStub() = default;
  ~GeApiStub() = default;
  GeApiStub(const GeApiStub &) = delete;
  GeApiStub &operator=(const GeApiStub &) = delete;

  enum class RunMode { kIdle, kSync, kAsync };
  struct GraphSpec {
    bool compiled = false;
    bool loaded = false;
    RunMode run_mode = RunMode::kIdle;
    size_t output_count = 0;
  };

  struct StubBehavior {
    bool fail_session_allocation = false;
    std::function<void()> session_create_hook;
    std::function<void()> load_graph_hook;
    std::function<void()> remove_graph_hook;
    ge::Status add_graph_status = ge::SUCCESS;
    ge::Status compile_status = ge::SUCCESS;
    ge::Status load_status = ge::SUCCESS;
    ge::Status run_status = ge::SUCCESS;
    ge::Status remove_status = ge::SUCCESS;
    bool fail_remove_allocation = false;
    ge::Status unload_status = ge::SUCCESS;
    ge::Status initialize_status = ge::SUCCESS;
    ge::Status finalize_status = ge::SUCCESS;
    bool fail_summary = false;
    bool is_static = false;
    std::vector<std::vector<int64_t>> shapes;
    ge::Status shapes_status = ge::SUCCESS;
  };

  friend class ::ge::GeSession;
  friend ge::Status ge::GEInitializeV2(const Options &);
  friend ge::Status ge::GEFinalizeV2();

  Calls calls_;
  std::mutex &Mutex();
  std::unordered_map<const ge::GeSession *, std::unordered_map<uint32_t, GraphSpec>> &SessionGraphs();
  StubBehavior &Behavior();
  GraphSpec *FindGraphSpec(const ge::GeSession *session, uint32_t graph_id);
  ge::Status Run(const ge::GeSession *session, uint32_t graph_id, RunMode mode, std::vector<gert::Tensor> &outputs);
};

}  // namespace stub
}  // namespace td
