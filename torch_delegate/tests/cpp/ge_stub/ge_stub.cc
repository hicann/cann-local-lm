/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <map>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#include <ge/ge_api_v2.h>
#include <ge/ge_graph_compile_summary.h>

#include "ge_stub/ge_stub_control.h"

namespace ge {
namespace {
size_t InferOutputCount(const Graph &graph) {
  size_t output_count = 0;
  for (auto &node : graph.GetDirectNode()) {
    AscendString type;
    (void)node.GetType(type);
    if (type == "NetOutput") {
      output_count += node.GetInputsSize();
    }
  }
  return output_count == 0 ? 1 : output_count;
}

}  // namespace

Status GEInitializeV2(const std::map<AscendString, AscendString> &options) {
  auto &stub = td::stub::GeApiStub::Instance();
  std::lock_guard<std::mutex> lock(stub.Mutex());
  stub.calls_.initialize = options;
  return stub.Behavior().initialize_status;
}

Status GEFinalizeV2() {
  auto &stub = td::stub::GeApiStub::Instance();
  std::lock_guard<std::mutex> lock(stub.Mutex());
  ++stub.calls_.finalize_count;
  return stub.Behavior().finalize_status;
}

AscendString GEGetErrorMsgV3() {
  return AscendString("[STUB] ge_runner_v2 error");
}

AscendString GEGetWarningMsgV3() {
  return AscendString("[STUB] ge_runner_v2 warning");
}

GeSession::GeSession(const std::map<AscendString, AscendString> &options) {
  auto &stub = td::stub::GeApiStub::Instance();
  std::unique_lock<std::mutex> lock(stub.Mutex());
  if (stub.Behavior().fail_session_allocation) {
    throw std::bad_alloc();
  }
  if (const auto hook = stub.Behavior().session_create_hook) {
    lock.unlock();
    hook();
    lock.lock();
  }
  stub.calls_.sessions.push_back(options);
  stub.SessionGraphs().emplace(this, std::unordered_map<uint32_t, td::stub::GeApiStub::GraphSpec>{});
}

GeSession::~GeSession() {
  std::lock_guard<std::mutex> lock(td::stub::GeApiStub::Instance().Mutex());
  td::stub::GeApiStub::Instance().SessionGraphs().erase(this);
}

Status GeSession::AddGraph(uint32_t graph_id, const Graph &graph) {
  return AddGraph(graph_id, graph, {});
}

Status GeSession::AddGraph(uint32_t graph_id, const Graph &graph, const std::map<AscendString, AscendString> &options) {
  auto &stub = td::stub::GeApiStub::Instance();
  std::lock_guard<std::mutex> lock(stub.Mutex());
  stub.calls_.graphs.push_back(options);
  if (stub.Behavior().add_graph_status != ge::SUCCESS) {
    return stub.Behavior().add_graph_status;
  }
  auto &graphs = stub.SessionGraphs()[this];
  td::stub::GeApiStub::GraphSpec spec;
  spec.output_count = InferOutputCount(graph);
  graphs[graph_id] = spec;
  stub.calls_.added.push_back(graph_id);
  stub.calls_.registered_graphs.push_back(graph);
  return SUCCESS;
}

Status GeSession::RemoveGraph(uint32_t graph_id) {
  auto &stub = td::stub::GeApiStub::Instance();
  std::unique_lock<std::mutex> lock(stub.Mutex());
  stub.calls_.removed.push_back(graph_id);
  if (const auto hook = stub.Behavior().remove_graph_hook) {
    lock.unlock();
    hook();
    lock.lock();
  }
  if (stub.Behavior().fail_remove_allocation) {
    throw std::bad_alloc();
  }
  if (stub.Behavior().remove_status != ge::SUCCESS) {
    return stub.Behavior().remove_status;
  }
  auto &graphs = stub.SessionGraphs()[this];
  const auto graph = graphs.find(graph_id);
  if (graph == graphs.end()) {
    return FAILED;
  }
  // GE removes the graph node before attempting to unload a loaded model.
  const bool loaded = graph->second.loaded;
  graphs.erase(graph);
  return loaded ? stub.Behavior().unload_status : SUCCESS;
}

Status GeSession::CompileGraph(uint32_t graph_id) {
  auto &stub = td::stub::GeApiStub::Instance();
  std::lock_guard<std::mutex> lock(stub.Mutex());
  stub.calls_.compiled.push_back(graph_id);
  if (stub.Behavior().compile_status != ge::SUCCESS) {
    return stub.Behavior().compile_status;
  }
  td::stub::GeApiStub::GraphSpec *spec = stub.FindGraphSpec(this, graph_id);
  if (spec == nullptr) {
    return FAILED;
  }
  spec->compiled = true;
  return SUCCESS;
}

class CompiledGraphSummary::SummaryData {
 public:
  bool is_static = false;
  std::vector<std::vector<int64_t>> shapes;
  Status shapes_status = SUCCESS;
};

class CompiledGraphSummary::Builder {
 public:
  static CompiledGraphSummaryPtr Build(bool is_static, const std::vector<std::vector<int64_t>> &shapes, Status status) {
    auto result = CompiledGraphSummaryPtr(new CompiledGraphSummary());
    result->data_ = std::make_shared<SummaryData>(SummaryData{is_static, shapes, status});
    return result;
  }
};

CompiledGraphSummary::~CompiledGraphSummary() = default;

bool CompiledGraphSummary::IsStatic() const {
  return data_->is_static;
}

Status CompiledGraphSummary::GetOutputShapes(std::vector<ge::Shape> &shapes) const {
  if (!IsStatic()) {
    return FAILED;
  }
  for (const auto &dims : data_->shapes) {
    shapes.emplace_back(dims);
  }
  return data_->shapes_status;
}

CompiledGraphSummaryPtr GeSession::GetCompiledGraphSummary(uint32_t graph_id) {
  auto &stub = td::stub::GeApiStub::Instance();
  std::lock_guard<std::mutex> lock(stub.Mutex());
  stub.calls_.summaries.push_back(graph_id);
  const auto *spec = stub.FindGraphSpec(this, graph_id);
  const auto &behavior = stub.Behavior();
  if (spec == nullptr || !spec->compiled || behavior.fail_summary) {
    return nullptr;
  }
  return CompiledGraphSummary::Builder::Build(behavior.is_static, behavior.shapes, behavior.shapes_status);
}

Status GeSession::LoadGraph(const uint32_t graph_id, const std::map<AscendString, AscendString> &options,
                            void *stream) const {
  auto &stub = td::stub::GeApiStub::Instance();
  std::unique_lock<std::mutex> lock(stub.Mutex());
  stub.calls_.loaded.push_back(graph_id);
  stub.calls_.loads.push_back(options);
  stub.calls_.load_streams.push_back(stream);
  if (const auto hook = stub.Behavior().load_graph_hook) {
    lock.unlock();
    hook();
    lock.lock();
  }
  if (stub.Behavior().load_status != ge::SUCCESS) {
    return stub.Behavior().load_status;
  }
  td::stub::GeApiStub::GraphSpec *spec = stub.FindGraphSpec(this, graph_id);
  if (spec == nullptr || !spec->compiled) {
    return FAILED;
  }
  spec->loaded = true;
  return SUCCESS;
}

Status GeSession::RunGraphWithStreamAsync(uint32_t graph_id, void *stream, const std::vector<gert::Tensor> &inputs,
                                          std::vector<gert::Tensor> &outputs) {
  (void)stream;
  (void)inputs;
  return td::stub::GeApiStub::Instance().Run(this, graph_id, td::stub::GeApiStub::RunMode::kAsync, outputs);
}

Status GeSession::RunGraph(uint32_t graph_id, const std::vector<gert::Tensor> &inputs,
                           std::vector<gert::Tensor> &outputs) {
  (void)inputs;
  return td::stub::GeApiStub::Instance().Run(this, graph_id, td::stub::GeApiStub::RunMode::kSync, outputs);
}

uint64_t GeSession::GetSessionId() const {
  std::lock_guard<std::mutex> lock(td::stub::GeApiStub::Instance().Mutex());
  return 0;
}

}  // namespace ge

namespace td {
namespace stub {

ge::Status GeApiStub::Run(const ge::GeSession *session, uint32_t graph_id, RunMode mode,
                          std::vector<gert::Tensor> &outputs) {
  std::lock_guard<std::mutex> lock(Mutex());
  (mode == RunMode::kSync ? calls_.sync_runs : calls_.async_runs).push_back(graph_id);
  auto *spec = FindGraphSpec(session, graph_id);
  if (spec == nullptr || !spec->loaded || (spec->run_mode != RunMode::kIdle && spec->run_mode != mode)) {
    return ge::FAILED;
  }
  // GE commits the mode before execution. A failed run must keep that mode.
  spec->run_mode = mode;
  if (Behavior().run_status != ge::SUCCESS) {
    return Behavior().run_status;
  }
  if (outputs.empty()) {
    outputs.resize(spec->output_count);
  }
  return ge::SUCCESS;
}

GeApiStub &GeApiStub::Instance() {
  static GeApiStub instance;
  return instance;
}

std::mutex &GeApiStub::Mutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<const ge::GeSession *, std::unordered_map<uint32_t, GeApiStub::GraphSpec>> &
GeApiStub::SessionGraphs() {
  static std::unordered_map<const ge::GeSession *, std::unordered_map<uint32_t, GeApiStub::GraphSpec>> graphs;
  return graphs;
}

GeApiStub::StubBehavior &GeApiStub::Behavior() {
  static StubBehavior behavior;
  return behavior;
}

GeApiStub::GraphSpec *GeApiStub::FindGraphSpec(const ge::GeSession *session, uint32_t graph_id) {
  auto session_it = SessionGraphs().find(session);
  if (session_it == SessionGraphs().end()) {
    return nullptr;
  }
  auto graph_it = session_it->second.find(graph_id);
  return graph_it == session_it->second.end() ? nullptr : &graph_it->second;
}

void GeApiStub::Reset() {
  std::lock_guard<std::mutex> lock(Mutex());
  SessionGraphs().clear();
  Behavior() = {};
  calls_ = {};
}

void GeApiStub::SetSessionAllocationFailure(bool fail) {
  std::lock_guard<std::mutex> lock(Mutex());
  Behavior().fail_session_allocation = fail;
}

void GeApiStub::SetSessionCreateHook(std::function<void()> hook) {
  std::lock_guard<std::mutex> lock(Mutex());
  Behavior().session_create_hook = std::move(hook);
}

void GeApiStub::SetLoadGraphHook(std::function<void()> hook) {
  std::lock_guard<std::mutex> lock(Mutex());
  Behavior().load_graph_hook = std::move(hook);
}

void GeApiStub::SetRemoveGraphHook(std::function<void()> hook) {
  std::lock_guard<std::mutex> lock(Mutex());
  Behavior().remove_graph_hook = std::move(hook);
}

GeApiStub::Calls GeApiStub::GetCalls() {
  std::lock_guard<std::mutex> lock(Mutex());
  return calls_;
}

void GeApiStub::SetSummary(bool is_static, const std::vector<std::vector<int64_t>> &shapes) {
  Behavior().is_static = is_static;
  Behavior().shapes = shapes;
}

void GeApiStub::SetSummaryFailure(bool fail) {
  Behavior().fail_summary = fail;
}

void GeApiStub::SetOutputShapesStatus(ge::Status status) {
  Behavior().shapes_status = status;
}

void GeApiStub::SetRemoveGraphStatus(ge::Status status) {
  std::lock_guard<std::mutex> lock(Mutex());
  Behavior().remove_status = status;
}

void GeApiStub::SetRemoveGraphAllocationFailure(bool fail) {
  std::lock_guard<std::mutex> lock(Mutex());
  Behavior().fail_remove_allocation = fail;
}

void GeApiStub::SetUnloadModelStatus(ge::Status status) {
  std::lock_guard<std::mutex> lock(Mutex());
  Behavior().unload_status = status;
}

void GeApiStub::SetInitializeStatus(ge::Status status) {
  Behavior().initialize_status = status;
}

void GeApiStub::SetFinalizeStatus(ge::Status status) {
  Behavior().finalize_status = status;
}

void GeApiStub::SetAddGraphStatus(ge::Status status) {
  Behavior().add_graph_status = status;
}

void GeApiStub::SetCompileGraphStatus(ge::Status status) {
  Behavior().compile_status = status;
}

void GeApiStub::SetLoadGraphStatus(ge::Status status) {
  Behavior().load_status = status;
}

void GeApiStub::SetRunGraphStatus(ge::Status status) {
  Behavior().run_status = status;
}

size_t GeApiStub::RegisteredGraphCount() {
  std::lock_guard<std::mutex> lock(Mutex());
  size_t graph_count = 0;
  for (const auto &session_graphs : SessionGraphs()) {
    graph_count += session_graphs.second.size();
  }
  return graph_count;
}

bool GeApiStub::IsGraphCompiled(uint32_t graph_id) {
  std::lock_guard<std::mutex> lock(Mutex());
  for (const auto &session_graphs : SessionGraphs()) {
    const auto it = session_graphs.second.find(graph_id);
    if (it != session_graphs.second.end()) {
      return it->second.compiled;
    }
  }
  return false;
}

bool GeApiStub::IsGraphLoaded(uint32_t graph_id) {
  std::lock_guard<std::mutex> lock(Mutex());
  for (const auto &session_graphs : SessionGraphs()) {
    const auto it = session_graphs.second.find(graph_id);
    if (it != session_graphs.second.end()) {
      return it->second.loaded;
    }
  }
  return false;
}

}  // namespace stub
}  // namespace td

extern "C" {

bool IsIrRepSupport(const char *rep) {
  (void)rep;
  return true;
}

ge::Status GetRegisteredIrDefV2(const char *op_type, std::vector<std::pair<ge::AscendString, ge::AscendString>> &inputs,
                                std::vector<std::pair<ge::AscendString, ge::AscendString>> &outputs,
                                std::vector<std::pair<ge::AscendString, ge::AscendString>> &attrs) {
  inputs.clear();
  outputs.clear();
  attrs.clear();
  if (op_type == nullptr) {
    return ge::FAILED;
  }

  const std::string op(op_type);
  if (op == "Add") {
    inputs.push_back({"x1", "Tensor"});
    inputs.push_back({"x2", "Tensor"});
    outputs.push_back({"y", "Tensor"});
    return ge::GRAPH_SUCCESS;
  }
  if (op == "Relu" || op == "ReluInplace") {
    inputs.push_back({"x", "Tensor"});
    outputs.push_back({"y", "Tensor"});
    return ge::GRAPH_SUCCESS;
  }
  if (op == "aten__relu") {
    // HostCpu fallback 算子（aten::relu.default 的 GE 算子类型），供三分派构图测试。
    inputs.push_back({"self", "Tensor"});
    outputs.push_back({"y", "Tensor"});
    return ge::GRAPH_SUCCESS;
  }
  // 0012：中间默认参数 beta/alpha 被省略，用于验证输入按 schema 名对齐 IR 槽位。
  if (op == "aten___addmm_activation") {
    inputs.push_back({"self", "Tensor"});
    inputs.push_back({"mat1", "Tensor"});
    inputs.push_back({"mat2", "Tensor"});
    inputs.push_back({"beta", "Tensor"});
    inputs.push_back({"alpha", "Tensor"});
    inputs.push_back({"use_gelu", "Tensor"});
    outputs.push_back({"result", "Tensor"});
    return ge::GRAPH_SUCCESS;
  }
  if (op == "Topk") {
    inputs.push_back({"self", "Tensor"});
    outputs.push_back({"values", "Tensor"});
    outputs.push_back({"indices", "Tensor"});
    return ge::GRAPH_SUCCESS;
  }
  if (op == "RopeInPlace") {
    inputs.push_back({"self", "Tensor"});
    inputs.push_back({"sin_cache", "Tensor"});
    inputs.push_back({"cos_cache", "Tensor"});
    outputs.push_back({"y", "Tensor"});
    return ge::GRAPH_SUCCESS;
  }
  if (op == "BroadcastTo") {
    inputs.push_back({"x", "Tensor"});
    inputs.push_back({"shape", "Tensor"});
    outputs.push_back({"y", "Tensor"});
    return ge::GRAPH_SUCCESS;
  }

  return ge::FAILED;
}

}  // extern "C"
