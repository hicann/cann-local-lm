/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "backend/subgraph_graph_builder.h"

#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <graph/attr_value.h>
#include <graph/graph.h>
#include <graph/tensor.h>

#include "backend/graph_build_utils.h"
#include "backend/plan_converter_node.h"
#include "common/pt2_type_constants.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"

namespace td {
namespace {

Status CreateDataNode(GraphBuildContext &ctx, const AtenTensorDescMapper &mapper, const ParsedModel &model,
                      const std::string &name, const std::string &node_name, int64_t index) {
  const ParsedTensorMeta *meta = model.FindTensorMeta(name);
  if (meta == nullptr) {
    TDLOGE("SubgraphGraphBuilder: missing tensor meta for boundary input %s", name.c_str());
    return INVALID_PARAM;
  }
  GeTensorDescInfo desc_info;
  TD_CHK_STATUS(mapper.MapPt2TensorMeta(*meta, name, desc_info));
  ge::TensorDesc desc = MakeTensorDesc(desc_info);
  desc.SetPlacement(ge::kPlacementDevice);
  // 与整图 PrepareTensorInput 一致：Data 节点携带 shape range（动态维取 range_constraints）。
  desc.SetShapeRange(BuildShapeRange(*meta, model));
  ge::AttrValue index_attr;
  index_attr.SetAttrValue(index);
  std::vector<std::pair<std::string, ge::TensorDesc>> inputs = {{"x", desc}};
  std::vector<std::pair<std::string, ge::TensorDesc>> outputs = {{"y", desc}};
  std::vector<std::pair<std::string, ge::AttrValue>> attrs = {{"index", index_attr}};
  std::unique_ptr<ge::GNode> data_node;
  TD_CHK_STATUS(BuildRecoverableNode(*ctx.graph, {"Data", node_name, inputs, outputs, attrs, node_name}, data_node));
  int32_t output_index = 0;
  TD_CHK_STATUS(LookupOutputIndex(*data_node, "y", output_index, name));
  return ctx.registry.RegisterPlaceholderSource(name, {*data_node, output_index});
}

// 标量型 UserInput 在整图路径（GeGraphBuilder::PrepareScalarInput）中是 Const；子图路径保持一致。
// 值来自 EP JSON 的 int/float/bool/string 值表。
Status CreateScalarConstNode(GraphBuildContext &ctx, const ParsedModel &model, const std::string &input_name,
                             NodeInputKind kind, const AtenTensorDescMapper &mapper) {
  TensorHolder holder;
  holder.format = pt2::kLayoutStrided;
  holder.dims = {1};
  if (kind == NodeInputKind::ScalarInt) {
    const auto value = model.FindInt(input_name);
    TD_ASSERT_TRUE(value.has_value(), "SubgraphGraphBuilder: missing int value, input=%s", input_name.c_str());
    holder.datatype = pt2::kDtypeLong;
    holder.value = std::vector<int64_t>{value.value()};
  } else if (kind == NodeInputKind::ScalarFloat) {
    const auto value = model.FindFloat(input_name);
    TD_ASSERT_TRUE(value.has_value(), "SubgraphGraphBuilder: missing float value, input=%s", input_name.c_str());
    holder.datatype = pt2::kDtypeFloat;
    holder.value = std::vector<float>{static_cast<float>(value.value())};
  } else if (kind == NodeInputKind::ScalarBool) {
    const auto value = model.FindBool(input_name);
    TD_ASSERT_TRUE(value.has_value(), "SubgraphGraphBuilder: missing bool value, input=%s", input_name.c_str());
    holder.datatype = pt2::kDtypeBool;
    holder.value = std::vector<uint8_t>{static_cast<uint8_t>(value.value() ? 1 : 0)};
  } else if (kind == NodeInputKind::ScalarString) {
    const auto value = model.FindString(input_name);
    TD_ASSERT_TRUE(value.has_value(), "SubgraphGraphBuilder: missing string value, input=%s", input_name.c_str());
    holder.datatype = pt2::kDtypeByte;
    holder.value = std::vector<uint8_t>(value->begin(), value->end());
    holder.dims = {static_cast<int64_t>(value->size())};
  } else {
    TDLOGE("SubgraphGraphBuilder: unsupported scalar input kind, input=%s", input_name.c_str());
    return UNIMPLEMENTED;
  }
  RegisteredValue const_value;
  TD_CHK_STATUS(CreateConstNode(*ctx.graph, {input_name, holder}, mapper, const_value));
  TD_CHK_STATUS(ctx.registry.RegisterPlaceholderSource(input_name, const_value));
  return SUCCESS;
}

bool ConsumedByUnit(const ParsedModel &model, const ExecutionUnit &unit, const std::string &name) {
  for (size_t node_index : unit.node_indices) {
    for (const auto &input : model.Nodes()[node_index].inputs) {
      if (input.input_kind == NodeInputKind::Tensor && input.tensor_name == name) {
        return true;
      }
      for (const std::string &tensor_name : input.tensor_names) {
        if (tensor_name == name) {
          return true;
        }
      }
    }
  }
  return false;
}

}  // namespace

SubgraphGraphBuilder::SubgraphGraphBuilder(const EpairArchive &archive, const ParsedModel &model, Status &status)
    : archive_(archive), model_(model), ctx_("subgraph") {
  status = GeWeightLoader::Create(archive_, model_, loader_);
  if (status != SUCCESS) {
    TDLOGE("SubgraphGraphBuilder: weight loader init failed");
    return;
  }
  initialized_ = true;
}

Status SubgraphGraphBuilder::PrepareBoundaryInputs(const ExecutionUnit &unit) {
  int64_t index = 0;
  for (const std::string &name : unit.inputs) {
    // 边界 Data 节点名带唯一前缀，避免与子图内部 GE 算子名重名。
    const std::string node_name = "td_input_" + std::to_string(index);
    TD_CHK_STATUS(CreateDataNode(ctx_, tensor_desc_mapper_, model_, name, node_name, index));
    TD_CHK_STATUS(RegisterBoundaryAliases(name));
    ++index;
  }
  return SUCCESS;
}

// 上游单元产出的边界张量：下游节点的 ascend_ir.ops[*].input 会直接引用上游 GE 输出名（如 "Reshape:0"），
// 整图路径由上游节点自己注册这些名字；子图路径必须把它们作为别名绑定到边界 Data 节点，
// 否则 BindDeferredEdges 报 unresolved edge source。
Status SubgraphGraphBuilder::RegisterBoundaryAliases(const std::string &name) {
  const ParsedNode *producer = model_.FindNodeByOutput(name);
  if (producer == nullptr || !producer->ascend_ir.has_value()) {
    return SUCCESS;
  }
  const ParsedAscendIr &ascend_ir = *producer->ascend_ir;
  const std::vector<std::string> output_names = CollectNodeOutputTensorNames(*producer);
  std::unordered_set<std::string> ge_refs;
  for (size_t i = 0; i < output_names.size(); ++i) {
    if (output_names[i] != name) {
      continue;
    }
    // 与 ConverterNodePlanner::RegisterOutputMappings 同一查找规则：先按 FX 名，再按输出下标。
    const auto by_name = ascend_ir.output_mappings.find(name);
    if (by_name != ascend_ir.output_mappings.end()) {
      ge_refs.insert(by_name->second);
    }
    const auto by_index = ascend_ir.output_mappings.find(std::to_string(i));
    if (by_index != ascend_ir.output_mappings.end()) {
      ge_refs.insert(by_index->second);
    }
  }
  for (const ParsedBoundaryOutput &boundary : ascend_ir.boundary_outputs) {
    if (boundary.fx_tensor_name == name) {
      ge_refs.insert(boundary.ge_tensor_name);
    }
  }
  for (const std::string &ge_ref : ge_refs) {
    TD_CHK_STATUS(ctx_.registry.RegisterAlias(ge_ref, name));
  }
  return SUCCESS;
}

Status SubgraphGraphBuilder::PrepareScalarInputs(const ExecutionUnit &unit) {
  for (const auto &ref : model_.GraphInputs()) {
    const ParsedInputSpec *spec = model_.FindInputSpec(ref.name);
    if (spec == nullptr || spec->kind != PlaceholderKind::UserInput || spec->input_kind == NodeInputKind::Tensor ||
        IsSymKind(spec->input_kind) || !ConsumedByUnit(model_, unit, ref.name)) {
      continue;
    }
    TD_CHK_STATUS(CreateScalarConstNode(ctx_, model_, ref.name, spec->input_kind, tensor_desc_mapper_));
  }
  return SUCCESS;
}

Status SubgraphGraphBuilder::PrepareWeights(const ExecutionUnit &unit) {
  std::unordered_set<std::string> boundary(unit.inputs.begin(), unit.inputs.end());
  for (const auto &ref : model_.GraphInputs()) {
    const PlaceholderKind kind = model_.PlaceholderKindOf(ref.name);
    if (kind != PlaceholderKind::Parameter && kind != PlaceholderKind::Buffer &&
        kind != PlaceholderKind::TensorConstant) {
      continue;
    }
    if (boundary.count(ref.name) > 0 || !ConsumedByUnit(model_, unit, ref.name)) {
      continue;
    }
    TensorHolder holder;
    TD_CHK_STATUS(loader_.ReadTensorData(ref.name, holder));
    RegisteredValue value;
    TD_CHK_STATUS(CreateConstNode(*ctx_.graph, {ref.name, holder}, tensor_desc_mapper_, value));
    TD_CHK_STATUS(ctx_.registry.RegisterPlaceholderSource(ref.name, value));
  }
  return SUCCESS;
}

Status SubgraphGraphBuilder::PlanNodes(const ExecutionUnit &unit) {
  const GraphPlanningDeps deps{model_, schema_resolver_, tensor_desc_mapper_};
  for (size_t node_index : unit.node_indices) {
    const ParsedNode &node = model_.Nodes()[node_index];
    if (IsAssertTensorMetadataNode(node)) {
      continue;
    }
    if (!IsConverterNode(node)) {
      TDLOGE("SubgraphGraphBuilder: non-converter node in NPU subgraph, node=%s", node.name.c_str());
      return UNIMPLEMENTED;
    }
    if (!HasBuildableConverterOps(node)) {
      // TorchAir symsize 优化产生的 NoOp 节点（ops 为空），与整图路径一致走 PlanNoOp 别名透传。
      TD_CHK_STATUS(ConverterNodePlanner(ctx_, deps).PlanNoOp(node));
      continue;
    }
    TD_CHK_STATUS(ConverterNodePlanner(ctx_, deps).Plan(node));
  }
  return SUCCESS;
}

Status SubgraphGraphBuilder::BindDeferredEdges() {
  for (auto &edge : ctx_.deferred_edges) {
    const RegisteredValue *source = ctx_.registry.Resolve(edge.src_ref);
    if (source == nullptr) {
      TDLOGE("SubgraphGraphBuilder: unresolved edge source %s", edge.src_ref.c_str());
      return INVALID_PARAM;
    }
    ge::GNode source_node = source->producer;
    if (ctx_.graph->AddDataEdge(source_node, source->output_index, edge.dst_node, edge.dst_index) !=
        ge::GRAPH_SUCCESS) {
      TDLOGE("SubgraphGraphBuilder: AddDataEdge failed for %s", edge.src_ref.c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

Status SubgraphGraphBuilder::BindDeferredOutputs() {
  for (const auto &binding : ctx_.deferred_outputs) {
    const RegisteredValue *source = ctx_.registry.Resolve(binding.source_ref);
    if (source == nullptr) {
      TDLOGE("SubgraphGraphBuilder: unresolved output source %s", binding.source_ref.c_str());
      return INVALID_PARAM;
    }
    TD_CHK_STATUS(ctx_.registry.RegisterAlias(binding.alias, binding.source_ref));
  }
  return SUCCESS;
}

Status SubgraphGraphBuilder::FinalizeGraph(const ExecutionUnit &unit) {
  std::vector<std::pair<ge::GNode, int32_t>> outputs;
  outputs.reserve(unit.outputs.size());
  for (const std::string &name : unit.outputs) {
    const RegisteredValue *value = ctx_.registry.Resolve(name);
    if (value == nullptr) {
      TDLOGE("SubgraphGraphBuilder: subgraph output not found, name=%s", name.c_str());
      return INVALID_PARAM;
    }
    outputs.push_back({value->producer, value->output_index});
  }
  if (ctx_.graph->SetOutputs(outputs) != ge::GRAPH_SUCCESS) {
    TDLOGE("SubgraphGraphBuilder: SetOutputs failed");
    return FAILED;
  }
  return SUCCESS;
}

void SubgraphGraphBuilder::NormalizeGraph(const ExecutionUnit &unit) {
  // 与整图路径同一归一化（desc 默认值 + ascend_ir 布局信息），保证子图 OM 与整图 JIT 的算子 desc 一致。
  // 算子名表只取本子图的节点：不同子图 / 节点可能有同名 GE 算子，套用别处的布局信息会写错 desc。
  const OpNameMap op_map = BuildAscendIrOpMap(model_, unit.node_indices);
  for (auto &gnode : ctx_.graph->GetAllNodes()) {
    ge::AscendString type;
    if (gnode.GetType(type) != ge::GRAPH_SUCCESS) {
      continue;
    }
    if (type == "Data" || type == "RefData") {
      continue;
    }
    NormalizeDescDefaults(gnode);
    ApplyLayoutInfo(gnode, op_map);
  }
}

// 与整图 GeGraphBuilder::Build 同一骨架：Data / Const -> PlanNodes -> 绑定边与输出 -> NormalizeGraph。
// SymPack 合并优化已下线，子图路径不再有 Optimize 阶段。
Status SubgraphGraphBuilder::Build(const ExecutionUnit &unit, std::shared_ptr<ge::Graph> &out_graph) {
  if (!initialized_) {
    TDLOGE("SubgraphGraphBuilder: builder is not initialized");
    return INVALID_PARAM;
  }
  if (unit.outputs.empty()) {
    TDLOGE("SubgraphGraphBuilder: NPU subgraph has no output, unit=%zu", unit.index);
    return INVALID_PARAM;
  }
  ctx_ = GraphBuildContext("subgraph_" + std::to_string(unit.index));
  TD_CHK_STATUS(PrepareBoundaryInputs(unit));
  TD_CHK_STATUS(PrepareWeights(unit));
  TD_CHK_STATUS(PrepareScalarInputs(unit));
  TD_CHK_STATUS(PlanNodes(unit));
  TD_CHK_STATUS(BindDeferredOutputs());
  TD_CHK_STATUS(BindDeferredEdges());
  TD_CHK_STATUS(FinalizeGraph(unit));
  NormalizeGraph(unit);
  out_graph = ctx_.graph;
  return SUCCESS;
}

}  // namespace td
