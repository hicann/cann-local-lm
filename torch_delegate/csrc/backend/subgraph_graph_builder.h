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

#include <memory>
#include <string>

#include <graph/graph.h>

#include "backend/aten_schema_resolver.h"
#include "backend/aten_tensor_desc_mapper.h"
#include "backend/epair_archive.h"
#include "backend/ge_weight_loader.h"
#include "backend/graph_build_context.h"
#include "backend/parsed_model.h"
#include "partitioner/partition_types.h"
#include "torch_delegate/td_types.h"

namespace td {

// 将单个 NpuSubgraph 构建为独立 ge::Graph。与 GeGraphBuilder 平行，不修改存量类。
class SubgraphGraphBuilder {
 public:
  SubgraphGraphBuilder(const EpairArchive &archive, const ParsedModel &model, Status &status);

  Status Build(const ExecutionUnit &unit, std::shared_ptr<ge::Graph> &out_graph);

 private:
  Status PrepareBoundaryInputs(const ExecutionUnit &unit);
  Status RegisterBoundaryAliases(const std::string &name);
  Status PrepareWeights(const ExecutionUnit &unit);
  Status PrepareScalarInputs(const ExecutionUnit &unit);
  Status PlanNodes(const ExecutionUnit &unit);
  Status BindDeferredEdges();
  Status BindDeferredOutputs();
  Status FinalizeGraph(const ExecutionUnit &unit);
  void NormalizeGraph(const ExecutionUnit &unit);

  const EpairArchive &archive_;
  const ParsedModel &model_;
  GeWeightLoader loader_;
  AtenSchemaResolver schema_resolver_;
  AtenTensorDescMapper tensor_desc_mapper_;
  GraphBuildContext ctx_;
  bool initialized_ = false;
};

}  // namespace td
