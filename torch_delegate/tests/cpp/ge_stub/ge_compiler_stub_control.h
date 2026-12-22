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

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <ge/ge_ir_build.h>

/// Test-only control interface for the libge_compiler stub (aclgrphBuildInitialize/BuildModel/Finalize).
/// Include this header only from test files, never from production code.
namespace td {
namespace stub {

class GeCompilerStub {
 public:
  static GeCompilerStub &Instance();

  // ---- 测试控制 ----
  void Reset();
  void SetInitializeStatus(ge::graphStatus status);
  void SetBuildStatus(ge::graphStatus status);
  void SetModelBytes(std::vector<uint8_t> bytes);
  // BuildModel 时在 Initialize 传入的 ge.externalWeightDir 目录下落盘这些文件（外加 meta.json）。
  void SetExternalWeightFiles(std::vector<std::string> filenames);
  // 模拟"外部已有 GE 会话"（reuse_existing_session 场景）：不计数，只把桩置为已初始化；
  // external_weight_dir 非空时视同 Initialize 传入了 ge.externalWeightDir，BuildModel 会在此落盘外置权重。
  void SimulateExternalSession(const std::string &external_weight_dir = {});

  // ---- 测试查询（stub 台账） ----
  size_t InitializeCount() const;
  size_t FinalizeCount() const;
  size_t BuildModelCount() const;
  bool Initialized() const;
  std::vector<std::map<std::string, std::string>> InitializeOptions() const;
  std::vector<std::map<std::string, std::string>> BuildOptions() const;

  // ---- 仅供 ge::aclgrph* 桩实现调用 ----
  ge::graphStatus OnInitialize(const std::map<std::string, std::string> &options);
  void OnFinalize();
  ge::graphStatus OnBuildModel(const std::map<std::string, std::string> &options, ge::ModelBufferData &model);

 private:
  GeCompilerStub() = default;
  ~GeCompilerStub() = default;
  GeCompilerStub(const GeCompilerStub &) = delete;
  GeCompilerStub &operator=(const GeCompilerStub &) = delete;

  void DropExternalWeightFiles();

  mutable std::mutex mutex_;
  ge::graphStatus initialize_status_ = ge::GRAPH_SUCCESS;
  ge::graphStatus build_status_ = ge::GRAPH_SUCCESS;
  std::vector<uint8_t> model_bytes_;
  std::vector<std::string> external_weight_files_;
  size_t initialize_count_ = 0;
  size_t finalize_count_ = 0;
  size_t build_model_count_ = 0;
  bool initialized_ = false;
  std::string external_weight_dir_;
  std::vector<std::map<std::string, std::string>> initialize_options_;
  std::vector<std::map<std::string, std::string>> build_options_;
};

}  // namespace stub
}  // namespace td
