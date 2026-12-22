/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <memory>
#include <string>
#include <vector>

#include <algorithm>
#include <gtest/gtest.h>

#include "backend/epair_archive.h"
#include "partitioner/epair_partitioner.h"
#include "partitioner/partition_types.h"

#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

namespace {

std::string Fixture(const char *name) {
  return std::string(FIXTURES_DIR) + "/" + name;
}

td::PartitionedGraph Partition(const char *name, bool fallback_to_npu = false) {
  auto archive = td::EpairArchive::TryCreate(Fixture(name).c_str());
  EXPECT_NE(archive, nullptr);
  td::PartitionPolicy policy;
  policy.fallback_nodes_to_npu = fallback_to_npu;
  td::PartitionedGraph graph;
  td::EpairPartitioner::Partition(*archive, policy, graph);
  return graph;
}

}  // namespace

TEST(EpairPartitionerTest, AllNpuSingleUnit) {
  const td::PartitionedGraph graph = Partition("all_npu.epair");
  ASSERT_EQ(graph.units.size(), 1U);
  EXPECT_EQ(graph.units[0].kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  EXPECT_EQ(graph.units[0].node_indices, (std::vector<size_t>{0, 1}));
  EXPECT_EQ(graph.units[0].inputs, (std::vector<std::string>{"x", "y"}));
  EXPECT_EQ(graph.units[0].outputs, (std::vector<std::string>{"abs_1"}));
  EXPECT_EQ(graph.graph_input_names, (std::vector<std::string>{"x", "y"}));
  EXPECT_EQ(graph.graph_output_names, (std::vector<std::string>{"abs_1"}));
}

TEST(EpairPartitionerTest, MixedNpuCpu) {
  const td::PartitionedGraph graph = Partition("mixed.epair");
  ASSERT_EQ(graph.units.size(), 2U);
  EXPECT_EQ(graph.units[0].kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  EXPECT_EQ(graph.units[1].kind, td::ExecutionUnit::Kind::kCpuSegment);
  EXPECT_EQ(graph.units[0].inputs, (std::vector<std::string>{"x", "y"}));
  EXPECT_EQ(graph.units[0].outputs, (std::vector<std::string>{"mm_1"}));
  EXPECT_EQ(graph.units[1].inputs, (std::vector<std::string>{"mm_1"}));
  EXPECT_EQ(graph.units[1].outputs, (std::vector<std::string>{"relu_1"}));
}

TEST(EpairPartitionerTest, AllCpuSingleSegment) {
  const td::PartitionedGraph graph = Partition("all_cpu.epair");
  ASSERT_EQ(graph.units.size(), 1U);
  EXPECT_EQ(graph.units[0].kind, td::ExecutionUnit::Kind::kCpuSegment);
  EXPECT_EQ(graph.units[0].node_indices, (std::vector<size_t>{0, 1}));
}

TEST(EpairPartitionerTest, AlternatingThreeUnits) {
  const td::PartitionedGraph graph = Partition("npu_cpu_npu.epair");
  ASSERT_EQ(graph.units.size(), 3U);
  EXPECT_EQ(graph.units[0].kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  EXPECT_EQ(graph.units[1].kind, td::ExecutionUnit::Kind::kCpuSegment);
  EXPECT_EQ(graph.units[2].kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  EXPECT_EQ(graph.units[1].inputs, (std::vector<std::string>{"abs_1"}));
  EXPECT_EQ(graph.units[2].inputs, (std::vector<std::string>{"relu_1"}));
}

TEST(EpairPartitionerTest, SharedGraphInput) {
  const td::PartitionedGraph graph = Partition("shared_input.epair");
  ASSERT_EQ(graph.units.size(), 2U);
  EXPECT_EQ(graph.units[0].inputs, (std::vector<std::string>{"x", "y"}));
  EXPECT_EQ(graph.units[1].inputs, (std::vector<std::string>{"x"}));
}

TEST(EpairPartitionerTest, NonAdjacentDependency) {
  const td::PartitionedGraph graph = Partition("non_adjacent.epair");
  ASSERT_EQ(graph.units.size(), 3U);
  EXPECT_EQ(graph.units[0].outputs, (std::vector<std::string>{"mm_1"}));
  EXPECT_EQ(graph.units[1].inputs, (std::vector<std::string>{"x"}));
  EXPECT_EQ(graph.units[2].inputs, (std::vector<std::string>{"mm_1"}));
}

TEST(EpairPartitionerTest, EmptyComputeGraph) {
  const td::PartitionedGraph graph = Partition("empty_compute.epair");
  EXPECT_TRUE(graph.units.empty());
}

TEST(EpairPartitionerTest, MissingOpTypeThrows) {
  auto archive = td::EpairArchive::TryCreate(Fixture("missing_op_type.epair").c_str());
  ASSERT_NE(archive, nullptr);
  td::PartitionPolicy policy;
  td::PartitionedGraph graph;
  try {
    td::EpairPartitioner::Partition(*archive, policy, graph);
    FAIL() << "expected PartitionError";
  } catch (const td::PartitionError &error) {
    std::vector<std::string> codes;
    for (const auto &issue : error.validation.issues) {
      codes.push_back(issue.code);
    }
    EXPECT_NE(std::find(codes.begin(), codes.end(), "MISSING_OP_TYPE"), codes.end())
        << "issue codes: " << testing::PrintToString(codes);
    EXPECT_FALSE(error.validation.ok);
  }
}

TEST(EpairPartitionerTest, MissingModelJsonThrows) {
  auto archive = td::EpairArchive::TryCreate(Fixture("no_model_json.epair").c_str());
  ASSERT_NE(archive, nullptr);
  td::PartitionPolicy policy;
  td::PartitionedGraph graph;
  try {
    td::EpairPartitioner::Partition(*archive, policy, graph);
    FAIL() << "expected PartitionError";
  } catch (const td::PartitionError &error) {
    bool found = false;
    for (const auto &issue : error.validation.issues) {
      found = found || issue.code == "MISSING_MODEL_JSON";
    }
    EXPECT_TRUE(found);
  }
}

// 参数 / Buffer 占位符已固化进 OM（Const），不是运行期输入：graph_input_names 只能包含 UserInput。
TEST(EpairPartitionerTest, WeightsAreNotRuntimeInputs) {
  const td::PartitionedGraph graph = Partition("annotated_mm_add.epair");
  ASSERT_EQ(graph.units.size(), 1U);
  EXPECT_EQ(graph.units[0].kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  EXPECT_EQ(graph.units[0].inputs, (std::vector<std::string>{"x"}));
  EXPECT_EQ(graph.units[0].outputs, (std::vector<std::string>{"add"}));
  EXPECT_EQ(graph.graph_input_names, (std::vector<std::string>{"x"}));
  EXPECT_EQ(graph.graph_output_names, (std::vector<std::string>{"add"}));
}

// ge_aot deployable 不携带 data/weights：CPU 段消费权重占位符在切图阶段即报 Error。
TEST(EpairPartitionerTest, CpuSegmentConsumingWeightIsRejected) {
  auto archive = td::EpairArchive::TryCreate(Fixture("cpu_weight_input.epair").c_str());
  ASSERT_NE(archive, nullptr);
  td::PartitionPolicy policy;
  td::PartitionedGraph graph;
  try {
    td::EpairPartitioner::Partition(*archive, policy, graph);
    FAIL() << "expected PartitionError";
  } catch (const td::PartitionError &error) {
    EXPECT_FALSE(error.validation.ok);
    bool found = false;
    for (const auto &issue : error.validation.issues) {
      found = found || issue.code == "CPU_SEGMENT_WEIGHT_INPUT";
    }
    EXPECT_TRUE(found);
  }
}

// TorchAir symsize 优化产生的 NoOp 转换节点（ops 为空）是合法 NPU 节点，不能报 MISSING_OP_TYPE。
TEST(EpairPartitionerTest, ConverterNoOpNodeIsNpuNotError) {
  auto archive = td::EpairArchive::TryCreate((std::string(FIXTURES_DIR) + "/converter_noop.epair").c_str());
  ASSERT_NE(archive, nullptr);
  td::PartitionPolicy policy;
  td::PartitionedGraph graph;
  // 切图失败会抛 PartitionError；能走到下面的断言即说明没有 MISSING_OP_TYPE。
  EXPECT_NO_THROW(td::EpairPartitioner::Partition(*archive, policy, graph));
  ASSERT_EQ(graph.units.size(), 1u);
  EXPECT_EQ(graph.units[0].kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  EXPECT_EQ(graph.units[0].node_indices.size(), 2u);
  EXPECT_EQ(graph.graph_input_names, (std::vector<std::string>{"x"}));
  EXPECT_EQ(graph.graph_output_names, (std::vector<std::string>{"abs_1"}));
}

// _assert_tensor_metadata 是导出期校验节点：切图必须跳过，不能把纯 NPU 图切碎出 CPU 段。
TEST(EpairPartitionerTest, AssertTensorMetadataNodeIsSkipped) {
  auto archive = td::EpairArchive::TryCreate((std::string(FIXTURES_DIR) + "/assert_metadata.epair").c_str());
  ASSERT_NE(archive, nullptr);
  td::PartitionPolicy policy;
  td::PartitionedGraph graph;
  EXPECT_NO_THROW(td::EpairPartitioner::Partition(*archive, policy, graph));
  ASSERT_EQ(graph.units.size(), 1u);
  EXPECT_EQ(graph.units[0].kind, td::ExecutionUnit::Kind::kNpuSubgraph);
  // mm 与 add 同属一个 NPU 段；assert 节点不归入任何段，也没有 CPU 段。
  EXPECT_EQ(graph.units[0].node_indices.size(), 2u);
  EXPECT_EQ(graph.graph_output_names, (std::vector<std::string>{"add"}));
}
