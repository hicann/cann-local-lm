/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "partitioner/graph_partitioner.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "backend/graph_build_utils.h"
#include "common/logging/logging.h"
#include "common/pt2_type_constants.h"

namespace td {
namespace {

bool IsComputeRole(NodeRole role) {
  return role == NodeRole::kNpuConverter || role == NodeRole::kNpuFallback || role == NodeRole::kCpu;
}

void MergeUnits(const ParsedModel &model, const std::vector<NodeRole> &roles, const PartitionPolicy &policy,
                PartitionedGraph &out) {
  const auto &nodes = model.Nodes();
  bool has_current = false;
  bool current_npu = false;

  for (size_t i = 0; i < nodes.size(); ++i) {
    const NodeRole role = roles[i];
    if (!IsComputeRole(role)) {
      continue;
    }
    const bool npu = GraphPartitioner::IsNpuRole(role, policy);
    if (!has_current || npu != current_npu) {
      ExecutionUnit unit;
      unit.index = out.units.size();
      unit.kind = npu ? ExecutionUnit::Kind::kNpuSubgraph : ExecutionUnit::Kind::kCpuSegment;
      out.units.push_back(std::move(unit));
      has_current = true;
      current_npu = npu;
    }
    out.units.back().node_indices.push_back(i);
  }
}

bool IsWeightPlaceholder(PlaceholderKind kind) {
  return kind == PlaceholderKind::Parameter || kind == PlaceholderKind::Buffer ||
         kind == PlaceholderKind::TensorConstant;
}

// 标量型 UserInput（int/float/bool/string）在图中是 Const 而不是运行期 Data，不计入边界输入与 input_count。
bool IsScalarUserInput(const ParsedModel &model, const std::string &name) {
  if (model.PlaceholderKindOf(name) != PlaceholderKind::UserInput) {
    return false;
  }
  const ParsedInputSpec *spec = model.FindInputSpec(name);
  return spec != nullptr && spec->input_kind != NodeInputKind::Tensor;
}

void CollectBoundaryInputs(const ParsedModel &model, const std::unordered_map<std::string, size_t> &producer,
                           const std::unordered_map<size_t, size_t> &node_to_unit, ExecutionUnit &unit,
                           ValidationResult &issues) {
  std::unordered_set<std::string> seen;
  for (size_t node_index : unit.node_indices) {
    for (const std::string &input : model.Nodes()[node_index].fx_input_tensor_names) {
      const auto it = producer.find(input);
      const bool internal =
          it != producer.end() && node_to_unit.count(it->second) > 0 && node_to_unit.at(it->second) == unit.index;
      if (internal) {
        continue;
      }
      // 标量型 UserInput 由子图内 Const 承载，不是运行期边界输入。
      if (IsScalarUserInput(model, input)) {
        continue;
      }
      // 权重/常量占位符由子图内 Const 承载，不是运行期输入。
      const PlaceholderKind kind = model.PlaceholderKindOf(input);
      if (IsWeightPlaceholder(kind) || kind == PlaceholderKind::ConstantInput) {
        // ge_aot deployable 不继承 data/weights 与 data/constants：CPU 段在运行期拿不到这些值，切图阶段即拒绝。
        // ConstantInput 对 NPU 子图已 specialize 进图，对 CPU 段同样取不到值，一并拦截。
        if (unit.kind == ExecutionUnit::Kind::kCpuSegment) {
          issues.Add({ValidationIssue::Severity::kError, "CPU_SEGMENT_WEIGHT_INPUT",
                      "CPU segment node consumes a weight placeholder, which is not available at runtime; "
                      "the node must run on NPU or receive the value as a graph input",
                      model.Nodes()[node_index].name});
        }
        continue;
      }
      // NPU 子图的边界输入必须是带元数据的张量：跨段传递的内部 Sym* 等非张量值无法建成 Data 节点。
      if (unit.kind == ExecutionUnit::Kind::kNpuSubgraph && model.FindTensorMeta(input) == nullptr) {
        issues.Add({ValidationIssue::Severity::kError, "UNSUPPORTED_BOUNDARY_VALUE",
                    "boundary input of the NPU subgraph is not a tensor with metadata (e.g. an internal SymInt "
                    "produced by another segment); AOT does not support non-tensor values crossing segments",
                    model.Nodes()[node_index].name});
        continue;
      }
      if (seen.insert(input).second) {
        unit.inputs.push_back(input);
      }
    }
  }
}

bool ConsumedByOtherUnit(const ParsedModel &model, const std::unordered_map<size_t, size_t> &node_to_unit,
                         const std::string &tensor, size_t unit_index) {
  for (size_t i = 0; i < model.Nodes().size(); ++i) {
    const auto unit_it = node_to_unit.find(i);
    if (unit_it == node_to_unit.end() || unit_it->second == unit_index) {
      continue;
    }
    const auto &inputs = model.Nodes()[i].fx_input_tensor_names;
    if (std::find(inputs.begin(), inputs.end(), tensor) != inputs.end()) {
      return true;
    }
  }
  return false;
}

void CollectBoundaryOutputs(const ParsedModel &model, const std::unordered_map<size_t, size_t> &node_to_unit,
                            const std::unordered_set<std::string> &graph_outputs, ExecutionUnit &unit) {
  std::unordered_set<std::string> seen;
  for (size_t node_index : unit.node_indices) {
    for (const std::string &output : CollectNodeOutputTensorNames(model.Nodes()[node_index])) {
      const bool needed =
          graph_outputs.count(output) > 0 || ConsumedByOtherUnit(model, node_to_unit, output, unit.index);
      if (needed && seen.insert(output).second) {
        unit.outputs.push_back(output);
      }
    }
  }
}

}  // namespace

bool GraphPartitioner::IsNpuRole(NodeRole role, const PartitionPolicy &policy) {
  if (role == NodeRole::kNpuConverter) {
    return true;
  }
  if (role == NodeRole::kNpuFallback) {
    return policy.fallback_nodes_to_npu;
  }
  return false;
}

void GraphPartitioner::Partition(const ParsedModel &model, const std::vector<NodeRole> &roles,
                                 const PartitionPolicy &policy, PartitionedGraph &out, ValidationResult &issues) {
  out = PartitionedGraph{};
  MergeUnits(model, roles, policy, out);

  std::unordered_map<size_t, size_t> node_to_unit;
  for (const auto &unit : out.units) {
    for (size_t node_index : unit.node_indices) {
      node_to_unit.emplace(node_index, unit.index);
    }
  }

  std::unordered_map<std::string, size_t> producer;
  for (size_t i = 0; i < model.Nodes().size(); ++i) {
    for (const std::string &name : CollectNodeOutputTensorNames(model.Nodes()[i])) {
      producer.emplace(name, i);
    }
  }

  std::unordered_set<std::string> graph_outputs;
  for (const auto &ref : model.GraphOutputs()) {
    graph_outputs.insert(ref.name);
  }

  for (auto &unit : out.units) {
    CollectBoundaryInputs(model, producer, node_to_unit, unit, issues);
    CollectBoundaryOutputs(model, node_to_unit, graph_outputs, unit);
  }

  // 图输入/输出以 ParsedModel 解析出的签名为权威来源（EP JSON 的 nodes 可能不含 placeholder/output 节点，
  // 且节点的 name 是合成名而非张量名）。
  // 运行期输入只含张量型 UserInput：Parameter/Buffer/TensorConstant 是已固化进 OM 的权重，
  // ConstantInput 在导出期已 specialize 进图，标量型 UserInput 在图中是 Const，都不是调用方要提供的输入。
  for (const auto &ref : model.GraphInputs()) {
    if (!IsScalarUserInput(model, ref.name) && model.PlaceholderKindOf(ref.name) == PlaceholderKind::UserInput) {
      out.graph_input_names.push_back(ref.name);
    }
  }
  for (const auto &ref : model.GraphOutputs()) {
    out.graph_output_names.push_back(ref.name);
  }

  if (out.units.empty()) {
    issues.Add({ValidationIssue::Severity::kWarning, "EMPTY_GRAPH", "no compute nodes, graph has no units", ""});
    TDLOGW("GraphPartitioner: empty compute graph");
  }
}

}  // namespace td
