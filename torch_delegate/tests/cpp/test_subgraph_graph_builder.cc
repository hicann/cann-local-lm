/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// SubgraphGraphBuilder 与存量 GeGraphBuilder 的回归锚点：全 NPU 模型下两者产出的节点集合等价；
// 子图 Data / 输出顺序与 unit.inputs / unit.outputs 一致。

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <graph/graph.h>

#include "backend/epair_archive.h"
#include "backend/ge_graph_builder.h"
#include "backend/parsed_model.h"
#include "backend/subgraph_graph_builder.h"
#include "partitioner/epair_partitioner.h"
#include "partitioner/partition_types.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

namespace {

std::string Fixture(const char *name) {
  return std::string(FIXTURES_DIR) + "/" + name;
}

// 算子原型注册在 test_ge_graph_builder.cc（同一测试进程内全局注册，这里不重复 REG_OP）。
std::vector<std::string> NodeTypeNames(const ge::Graph &graph) {
  std::vector<std::string> names;
  for (const auto &node : graph.GetAllNodes()) {
    ge::AscendString type;
    ge::AscendString name;
    (void)node.GetType(type);
    (void)node.GetName(name);
    const std::string node_name = name.GetString() == nullptr ? "" : name.GetString();
    // 子图路径的边界 Data 节点带唯一前缀（td_input_<i>），与整图的 FX 名不同；按类型归一后比较。
    const bool is_data = type.GetString() != nullptr && std::string(type.GetString()) == "Data";
    names.push_back(std::string(type.GetString() == nullptr ? "" : type.GetString()) + ":" +
                    (is_data ? std::string("<boundary>") : node_name));
  }
  std::sort(names.begin(), names.end());
  return names;
}

}  // namespace

TEST(SubgraphGraphBuilderTest, PureNpuSubgraphMatchesFullGraphNodes) {
  auto archive = td::EpairArchive::TryCreate(Fixture("annotated_mm_add.epair").c_str());
  ASSERT_NE(archive, nullptr);

  td::Status status = td::FAILED;
  td::GeGraphBuilder full_builder(*archive, status);
  ASSERT_EQ(status, td::SUCCESS);
  const std::shared_ptr<ge::Graph> full_graph = full_builder.Build();
  ASSERT_NE(full_graph, nullptr);

  td::PartitionedGraph partitioned;
  ASSERT_EQ(td::EpairPartitioner::Partition(*archive, td::PartitionPolicy{}, partitioned), td::SUCCESS);
  ASSERT_EQ(partitioned.units.size(), 1U);
  td::ParsedModel model;
  td::ValidationResult issues;
  ASSERT_EQ(td::EpairPartitioner::LoadModel(*archive, model, issues), td::SUCCESS);
  td::SubgraphGraphBuilder sub_builder(*archive, model, status);
  ASSERT_EQ(status, td::SUCCESS);
  std::shared_ptr<ge::Graph> sub_graph;
  ASSERT_EQ(sub_builder.Build(partitioned.units[0], sub_graph), td::SUCCESS);
  ASSERT_NE(sub_graph, nullptr);

  // 全 NPU 模型：子图即整图，节点（类型:名称）集合应完全一致（含 NormalizeGraph 的布局归一化结果；
  // 边界 Data 节点在子图路径带唯一前缀，按类型归一比较）。
  EXPECT_EQ(NodeTypeNames(*sub_graph), NodeTypeNames(*full_graph));
}

// 非相邻依赖（NPU -> CPU -> NPU）：最后一个 NPU 子图消费第一个 NPU 单元的输出，其 Add 算子的输入经
// mapping.inputs 解析为上游 GE 名 "MatMul:0"。子图构图必须把该 GE 名注册为边界 Data 节点的别名，
// 否则 BindDeferredEdges 报 unresolved edge source（真实 TorchAir 导出图在 CPU->NPU / NPU->CPU->NPU 下必现）。
TEST(SubgraphGraphBuilderTest, DownstreamNpuUnitResolvesUpstreamGeOutputName) {
  auto archive = td::EpairArchive::TryCreate(Fixture("annotated_mm_relu_add.epair").c_str());
  ASSERT_NE(archive, nullptr);
  td::PartitionedGraph partitioned;
  ASSERT_EQ(td::EpairPartitioner::Partition(*archive, td::PartitionPolicy{}, partitioned), td::SUCCESS);
  ASSERT_EQ(partitioned.units.size(), 3U);
  ASSERT_EQ(partitioned.units[2].kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  EXPECT_EQ(partitioned.units[2].inputs, (std::vector<std::string>{"mm"}));
  EXPECT_EQ(partitioned.units[2].outputs, (std::vector<std::string>{"add"}));

  td::ParsedModel model;
  td::ValidationResult issues;
  ASSERT_EQ(td::EpairPartitioner::LoadModel(*archive, model, issues), td::SUCCESS);
  td::Status status = td::FAILED;
  td::SubgraphGraphBuilder sub_builder(*archive, model, status);
  ASSERT_EQ(status, td::SUCCESS);
  for (const td::ExecutionUnit &unit : partitioned.units) {
    if (unit.kind != td::ExecutionUnit::Kind::kNpuSubgraph) {
      continue;
    }
    std::shared_ptr<ge::Graph> sub_graph;
    ASSERT_EQ(sub_builder.Build(unit, sub_graph), td::SUCCESS);
    ASSERT_NE(sub_graph, nullptr);
  }
  // 下游子图：1 个边界 Data（mm）+ 权重 Const（b_bias）+ Add。
  std::shared_ptr<ge::Graph> downstream;
  ASSERT_EQ(sub_builder.Build(partitioned.units[2], downstream), td::SUCCESS);
  const std::vector<std::string> names = NodeTypeNames(*downstream);
  EXPECT_NE(std::find(names.begin(), names.end(), "Data:<boundary>"), names.end());
  EXPECT_NE(std::find(names.begin(), names.end(), "Add:Add"), names.end());
  EXPECT_EQ(std::count(names.begin(), names.end(), "Const:b_bias"), 1U);
}

TEST(SubgraphGraphBuilderTest, DataAndOutputOrderFollowUnitBoundaries) {
  auto archive = td::EpairArchive::TryCreate(Fixture("annotated_mixed.epair").c_str());
  ASSERT_NE(archive, nullptr);
  td::PartitionedGraph partitioned;
  ASSERT_EQ(td::EpairPartitioner::Partition(*archive, td::PartitionPolicy{}, partitioned), td::SUCCESS);
  ASSERT_EQ(partitioned.units.size(), 2U);
  const td::ExecutionUnit &unit = partitioned.units[0];
  ASSERT_EQ(unit.kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  EXPECT_EQ(unit.inputs, (std::vector<std::string>{"x"}));
  EXPECT_EQ(unit.outputs, (std::vector<std::string>{"mm"}));

  td::ParsedModel model;
  td::ValidationResult issues;
  ASSERT_EQ(td::EpairPartitioner::LoadModel(*archive, model, issues), td::SUCCESS);
  td::Status status = td::FAILED;
  td::SubgraphGraphBuilder sub_builder(*archive, model, status);
  ASSERT_EQ(status, td::SUCCESS);
  std::shared_ptr<ge::Graph> sub_graph;
  ASSERT_EQ(sub_builder.Build(unit, sub_graph), td::SUCCESS);

  // 边界输入 x 建 Data（index=0），权重 p_weight 建 Const 而不是 Data。
  size_t data_count = 0;
  size_t const_count = 0;
  for (const auto &node : sub_graph->GetAllNodes()) {
    ge::AscendString type;
    (void)node.GetType(type);
    const std::string type_name = type.GetString() == nullptr ? "" : type.GetString();
    if (type_name == "Data") {
      ++data_count;
      int64_t index = -1;
      EXPECT_EQ(node.GetAttr(ge::AscendString("index"), index), ge::GRAPH_SUCCESS);
      EXPECT_EQ(index, 0);
    } else if (type_name == "Const") {
      ++const_count;
    }
  }
  EXPECT_EQ(data_count, 1U);
  EXPECT_EQ(const_count, 1U);

  // CPU 段不属于 NPU 子图：对 CPU unit 构图按 UNIMPLEMENTED 拒绝（fallback 归 CPU 段由 Emitter 负责）。
  std::shared_ptr<ge::Graph> cpu_graph;
  EXPECT_EQ(sub_builder.Build(partitioned.units[1], cpu_graph), td::UNIMPLEMENTED);
}
