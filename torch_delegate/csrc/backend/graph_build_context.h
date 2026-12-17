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
#include <vector>

#include <graph/gnode.h>
#include <graph/graph.h>

#include "backend/aten_schema_resolver.h"
#include "backend/aten_tensor_desc_mapper.h"
#include "backend/parsed_model.h"
#include "backend/registered_ir_cache.h"
#include "backend/value_registry.h"
#include "common/logging/logging.h"
#include "common/memory_utils.h"

namespace td {
namespace detail {
struct ModelSignature;
}  // namespace detail

struct PlannedEdgeBinding {
  std::string src_ref;
  std::string input_name;
  int32_t dst_index = 0;
};

struct DeferredEdge {
  std::string src_ref;
  ge::GNode dst_node;
  int32_t dst_index = 0;
};

struct DeferredOutputBinding {
  std::string alias;
  std::string source_ref;
};

struct GraphBuildContext {
  explicit GraphBuildContext(const std::string &graph_name) : graph(std::make_shared<ge::Graph>(graph_name.c_str())) {}

  std::shared_ptr<ge::Graph> graph;
  // 仅在首次构图时收集，与实际创建的 Data 节点和 SetOutputs 顺序保持一致。
  detail::ModelSignature *signature = nullptr;  // 仅在 Build 期间借用。
  td::ValueRegistry registry;
  RegisteredIrCache ir_cache;
  std::vector<DeferredEdge> deferred_edges;
  std::vector<DeferredOutputBinding> deferred_outputs;
  // sym 输入（host placement Data 节点）对应的用户输入索引，运行期用于校验用户 tensor 的 placement
  std::vector<int64_t> sym_user_indices;
};

struct GraphPlanningDeps {
  const ParsedModel &model;
  const td::AtenSchemaResolver &schema_resolver;
  const td::AtenTensorDescMapper &tensor_desc_mapper;
};

}  // namespace td
