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
#include <string>
#include <unordered_map>
#include <vector>

#include <graph/gnode.h>
#include <graph/graph.h>
#include <graph/tensor.h>

#include "backend/aten_tensor_desc_mapper.h"
#include "backend/graph_build_context.h"
#include "backend/model_types.h"
#include "common/logging/logging.h"
#include "torch_delegate/td_types.h"

namespace td {

struct NodeBuildSpec {
  std::string type;
  std::string name;
  std::vector<std::pair<std::string, ge::TensorDesc>> inputs;
  std::vector<std::pair<std::string, ge::TensorDesc>> outputs;
  std::vector<std::pair<std::string, ge::AttrValue>> attrs;
  std::string context;
};

struct ConstNodeSpec {
  std::string node_name;
  TensorHolder holder;
  ge::Placement placement = ge::kPlacementDevice;
};

struct NodeErrorContext {
  std::string fx_tensor;
  std::string ge_tensor;
  std::string source_ref;
  int32_t dst_index = -1;

  NodeErrorContext() = default;
  NodeErrorContext(std::string fx, std::string ge = {}, std::string src = {}, int32_t idx = -1)
      : fx_tensor(std::move(fx)), ge_tensor(std::move(ge)), source_ref(std::move(src)), dst_index(idx) {}
};

size_t ElementSizeForGeDtype(ge::DataType dtype);
ge::TensorDesc MakeTensorDesc(const td::GeTensorDescInfo &info);
std::vector<uint8_t> TensorBytes(const TensorHolder &holder);

Status CreateConstNode(ge::Graph &graph, const ConstNodeSpec &spec, const td::AtenTensorDescMapper &mapper,
                       RegisteredValue &out);
Status ValidateConstOutputDesc(const ParsedAscendIrOp &op, const TensorHolder &holder,
                               const td::AtenTensorDescMapper &mapper);

Status BuildRecoverableNode(ge::Graph &graph, const NodeBuildSpec &spec, std::unique_ptr<ge::GNode> &out);
Status LookupInputIndex(ge::GNode &node, const std::string &input_name, int32_t &input_index,
                        const std::string &context);
Status LookupOutputIndex(ge::GNode &node, const std::string &output_name, int32_t &output_index,
                         const std::string &context);

bool IsConstOp(const ParsedAscendIrOp &op);
bool IsAscendIrPresent(const ParsedNode &node);
bool IsConverterNode(const ParsedNode &node);
bool IsCpuNode(const ParsedNode &node);
bool HasBuildableConverterOps(const ParsedNode &node);
bool IsConverterNoOpNode(const ParsedNode &node);
bool IsAssertTensorMetadataNode(const ParsedNode &node);
bool IsSameTensorMeta(const ParsedTensorMeta &lhs, const ParsedTensorMeta &rhs);

// 子图 Data 节点 / 整图 Data 节点共用的 shape range：静态维 [s, s]，动态维取 range_constraints（缺省 [0, -1]）。
std::vector<std::pair<int64_t, int64_t>> BuildShapeRange(const ParsedTensorMeta &meta, const ParsedModel &model);

// 图归一化（整图 GeGraphBuilder 与子图 SubgraphGraphBuilder 共用）：desc 默认值 + ascend_ir 布局信息。
using OpNameMap = std::unordered_map<std::string, const ParsedAscendIrOp *>;
OpNameMap BuildAscendIrOpMap(const ParsedModel &model);
// 仅收集指定节点的算子：子图归一化用，避免套用子图之外同名算子的布局信息。
OpNameMap BuildAscendIrOpMap(const ParsedModel &model, const std::vector<size_t> &node_indices);
void NormalizeDescDefaults(ge::GNode &gnode);
void ApplyLayoutInfo(ge::GNode &gnode, const OpNameMap &op_map);

std::vector<std::string> CollectOutputTensorNames(const ParsedNodeOutput &output);
std::vector<std::string> CollectNodeOutputTensorNames(const ParsedNode &node);
std::string ResolveBoundaryInputSourceRef(const ParsedNode &node, const std::string &input_ref);
std::string GetNodeNameForLog(const ge::GNode &node);

std::string MakeConverterNodeError(const ParsedNode &node, const ParsedAscendIrOp *op, const std::string &reason,
                                   const NodeErrorContext &ctx = {});
std::string MakeFallbackNodeError(const ParsedNode &node, const std::string &op_type, const std::string &reason,
                                  const NodeErrorContext &ctx = {});

bool IsScalarInput(const ParsedNodeInput &input);
bool IsSymInput(const ParsedNodeInput &input);
ge::DataType GetScalarDtype(const ParsedNodeInput &input);

std::string NodeDebugContext(const ParsedNode &node);

}  // namespace td
