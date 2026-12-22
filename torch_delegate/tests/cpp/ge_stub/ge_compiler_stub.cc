/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// libge_compiler 测试桩：记录每次 aclgrphBuildInitialize / aclgrphBuildModel 传入的完整 options 到台账并计数，
// 返回可控的 ModelBufferData，并可按用例在 externalWeightDir 下落盘外置权重文件与 meta.json。

#include "ge_stub/ge_compiler_stub_control.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <ge/ge_ir_build.h>
#include <graph/graph.h>

namespace td {
namespace stub {

GeCompilerStub &GeCompilerStub::Instance() {
  static GeCompilerStub instance;
  return instance;
}

void GeCompilerStub::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  initialize_status_ = ge::GRAPH_SUCCESS;
  build_status_ = ge::GRAPH_SUCCESS;
  model_bytes_.clear();
  external_weight_files_.clear();
  initialize_count_ = 0;
  finalize_count_ = 0;
  build_model_count_ = 0;
  initialized_ = false;
  external_weight_dir_.clear();
  initialize_options_.clear();
  build_options_.clear();
}

void GeCompilerStub::SetInitializeStatus(ge::graphStatus status) {
  std::lock_guard<std::mutex> lock(mutex_);
  initialize_status_ = status;
}

void GeCompilerStub::SetBuildStatus(ge::graphStatus status) {
  std::lock_guard<std::mutex> lock(mutex_);
  build_status_ = status;
}

void GeCompilerStub::SetModelBytes(std::vector<uint8_t> bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  model_bytes_ = std::move(bytes);
}

void GeCompilerStub::SetExternalWeightFiles(std::vector<std::string> filenames) {
  std::lock_guard<std::mutex> lock(mutex_);
  external_weight_files_ = std::move(filenames);
}

size_t GeCompilerStub::InitializeCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return initialize_count_;
}

size_t GeCompilerStub::FinalizeCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return finalize_count_;
}

size_t GeCompilerStub::BuildModelCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return build_model_count_;
}

bool GeCompilerStub::Initialized() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return initialized_;
}

std::vector<std::map<std::string, std::string>> GeCompilerStub::InitializeOptions() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return initialize_options_;
}

std::vector<std::map<std::string, std::string>> GeCompilerStub::BuildOptions() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return build_options_;
}

void GeCompilerStub::DropExternalWeightFiles() {
  if (external_weight_dir_.empty()) {
    return;
  }
  std::error_code ec;
  std::filesystem::create_directories(external_weight_dir_, ec);
  std::vector<std::string> files = external_weight_files_;
  files.emplace_back("meta.json");
  for (const std::string &name : files) {
    std::ofstream stream(std::filesystem::path(external_weight_dir_) / name, std::ios::binary);
    stream << "weight:" << name;
  }
}

ge::graphStatus GeCompilerStub::OnInitialize(const std::map<std::string, std::string> &options) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++initialize_count_;
  initialize_options_.push_back(options);
  const auto it = options.find("ge.externalWeightDir");
  external_weight_dir_ = it == options.end() ? std::string() : it->second;
  if (initialize_status_ != ge::GRAPH_SUCCESS) {
    return initialize_status_;
  }
  initialized_ = true;
  return ge::GRAPH_SUCCESS;
}

void GeCompilerStub::OnFinalize() {
  std::lock_guard<std::mutex> lock(mutex_);
  ++finalize_count_;
  initialized_ = false;
}

void GeCompilerStub::SimulateExternalSession(const std::string &external_weight_dir) {
  std::lock_guard<std::mutex> lock(mutex_);
  initialized_ = true;
  external_weight_dir_ = external_weight_dir;
}

ge::graphStatus GeCompilerStub::OnBuildModel(const std::map<std::string, std::string> &options,
                                             ge::ModelBufferData &model) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++build_model_count_;
  build_options_.push_back(options);
  // 与真实 GE 一致：未 Initialize 不能 BuildModel（避免桩掩盖"忘记开会话"的缺陷）。
  if (!initialized_) {
    return ge::GRAPH_FAILED;
  }
  if (build_status_ != ge::GRAPH_SUCCESS) {
    return build_status_;
  }
  // 与真实 GE 一致：只有请求了 ge.externalWeight=1 才会落盘外置权重文件。
  const auto external = options.find("ge.externalWeight");
  if (external != options.end() && external->second == "1") {
    DropExternalWeightFiles();
  }
  std::vector<uint8_t> bytes = model_bytes_.empty() ? std::vector<uint8_t>{0x4f, 0x4d} : model_bytes_;
  uint8_t *buffer = new uint8_t[bytes.size()];
  for (size_t i = 0; i < bytes.size(); ++i) {
    buffer[i] = bytes[i];
  }
  model.data.reset(buffer, std::default_delete<uint8_t[]>());
  model.length = bytes.size();
  return ge::GRAPH_SUCCESS;
}

namespace {

// AscendString 重载的 options 转回 string map 记入台账，便于用例断言。
std::map<std::string, std::string> ToStringMap(const std::map<ge::AscendString, ge::AscendString> &options) {
  std::map<std::string, std::string> converted;
  for (const auto &item : options) {
    converted.emplace(item.first.GetString(), item.second.GetString());
  }
  return converted;
}

}  // namespace

}  // namespace stub
}  // namespace td

namespace ge {

// 与真实头文件一致，只提供 AscendString 重载：std::string 重载已被 GE 标记弃用，
// 生产代码在 -Werror 下只能调用 AscendString 重载，桩必须镜像同一签名。
graphStatus aclgrphBuildInitialize(std::map<AscendString, AscendString> &global_options) {
  return td::stub::GeCompilerStub::Instance().OnInitialize(td::stub::ToStringMap(global_options));
}

void aclgrphBuildFinalize() {
  td::stub::GeCompilerStub::Instance().OnFinalize();
}

graphStatus aclgrphBuildModel(const Graph &graph, const std::map<AscendString, AscendString> &build_options,
                              ModelBufferData &model) {
  (void)graph;
  return td::stub::GeCompilerStub::Instance().OnBuildModel(td::stub::ToStringMap(build_options), model);
}

}  // namespace ge
