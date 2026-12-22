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

#include <string>
#include <vector>

#include "backend/epair_archive.h"
#include "backend/parsed_model.h"
#include "codegen/compile_options.h"
#include "partitioner/partition_types.h"
#include "torch_delegate/td_types.h"

namespace td {

// 异构代码生成 + 产物编译 + deployable.epair 打包。
class HeteroCodegen {
 public:
  HeteroCodegen(const CompileOptions &opts, const std::string &work_dir, const EpairArchive &in_archive,
                const std::string &input_path);

  // 输入 archive 由调用方持有，生命周期须覆盖 Run。
  Status Run(const PartitionedGraph &graph, const ParsedModel &model, const std::string &output_path,
             const std::string &build_id);

 private:
  // 校验外置权重目录后逐个 NPU 段构图并离线编译为产物条目（含外置权重收集）；
  // 仅当目录通过"构建前为空"校验时，失败才清理该目录。
  Status BuildArtifacts(const PartitionedGraph &graph, const ParsedModel &model,
                        std::vector<struct SubgraphArtifacts> &artifacts);

  // 持有 GE 离线会话的 NPU 段构建循环；返回后会话已释放（不得跨越后续的 runner 编译 fork）。
  Status BuildNpuArtifacts(const PartitionedGraph &graph, const ParsedModel &model,
                           std::vector<struct SubgraphArtifacts> &artifacts);

  const CompileOptions &opts_;
  std::string work_dir_;
  const EpairArchive &in_archive_;
  std::string input_path_;
};

}  // namespace td
