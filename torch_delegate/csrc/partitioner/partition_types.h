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

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace td {

// 计算节点在后端归属上的角色。placeholder/output 不进入任何执行段，只用于
// 提取图输入/输出名。
enum class NodeRole {
  kNpuConverter,
  kNpuFallback,
  kCpu,
  kPlaceholder,
  kOutput,
  kSkipped  // 导出期辅助节点（如 _assert_tensor_metadata）：不归入任何执行段
};

// 切图校验问题。code 与旧 fixtures 规格保持一致（MISSING_MODEL_JSON /
// MISSING_OP_TYPE / UNKNOWN_INPUT_KIND / INVALID_MODEL_JSON）。
struct ValidationIssue {
  enum class Severity { kError, kWarning };

  Severity severity = Severity::kError;
  std::string code;
  std::string message;
  std::string context;
};

struct ValidationResult {
  bool ok = true;
  std::vector<ValidationIssue> issues;

  void Add(ValidationIssue issue) {
    if (issue.severity == ValidationIssue::Severity::kError) {
      ok = false;
    }
    issues.push_back(std::move(issue));
  }
};

// 一个执行段：连续的同类节点。node_indices 指向 ParsedModel::Nodes() 下标，
// 保持原始顺序（同时即拓扑序）。
struct ExecutionUnit {
  enum class Kind { kNpuSubgraph, kCpuSegment };

  size_t index = 0;
  Kind kind = Kind::kNpuSubgraph;
  std::vector<size_t> node_indices;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
};

struct PartitionedGraph {
  std::string archive_path;
  std::vector<ExecutionUnit> units;
  std::vector<std::string> graph_input_names;
  std::vector<std::string> graph_output_names;
};

// 图中是否含 CPU 段（决定 runner 是否链接 libtorch、manifest 的 has_cpu_segment）。
inline bool HasCpuSegment(const PartitionedGraph &graph) {
  return std::any_of(graph.units.begin(), graph.units.end(),
                     [](const ExecutionUnit &unit) { return unit.kind == ExecutionUnit::Kind::kCpuSegment; });
}

// 携带完整校验结果，便于上层逐条打印后转换为 td::Status。
class PartitionError : public std::runtime_error {
 public:
  PartitionError(const std::string &message, ValidationResult validation)
      : std::runtime_error(message), validation(std::move(validation)) {}

  ValidationResult validation;
};

}  // namespace td
