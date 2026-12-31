// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "pipeline/cache_compatibility.h"
#include "pipeline/linear_checkpoints.h"
#include "pipeline/cache_policy.h"
#include <gtest/gtest.h>

namespace cann_local_lm::engine {
namespace {
using Desc = hiai::NDTensorDesc;
Desc Tensor(const std::string& name) { return {{1, 4, 64, 8}, hiai::DataType::FLOAT16, hiai::Format::ND, name}; }

TEST(CachePolicyTest, OnlyExplicitCheckpointPoliciesSelectBoundaries)
{
    EXPECT_EQ(CachePolicy::Resolve(CachePolicyMode::Default), nullptr);
    EXPECT_EQ(CachePolicy::Resolve(CachePolicyMode::Disabled), nullptr);
    EXPECT_EQ(CachePolicy::Resolve(CachePolicyMode::Adaptive), nullptr);
    const auto* natural = CachePolicy::Resolve(CachePolicyMode::Natural);
    const auto* aware = CachePolicy::Resolve(CachePolicyMode::ImageAware);
    ASSERT_NE(natural, nullptr);
    ASSERT_NE(aware, nullptr);
    EXPECT_FALSE(natural->SplitAtImages(0, 512, 1));
    EXPECT_FALSE(aware->SplitAtImages(0, 1024, 0));
    EXPECT_TRUE(aware->SplitAtImages(0, 512, 1));
}

class CacheCompatibilityTest : public ::testing::Test {
protected:
    ModelConfig model{};
    CacheCompatibility guard;
    std::vector<Desc> inputs{Tensor("past_key_in0"), Tensor("past_value_in0"), Tensor("conv_state_in_layer_1"),
                             Tensor("rstate_in_layer_1"), Tensor("position_ids")};
    std::vector<Desc> outputs{Tensor("logits"), Tensor(""), Tensor(""), Tensor("output_3_Cast_tail_gdn_layer"),
                              Tensor("")};
    void SetUp() override
    {
        model.num_hidden_layers = 2;
        model.layer_types = {"full_attention", "linear_attention"};
    }
    bool Check() { return guard.Check(model, inputs, outputs, 1); }
};

TEST_F(CacheCompatibilityTest, CapabilityRequiresCompleteManagedState)
{
    EXPECT_EQ(guard.Capability(true, false), CacheCapability::None);
    ASSERT_TRUE(Check());
    EXPECT_EQ(guard.Capability(true, true), CacheCapability::Checkpoint);
    EXPECT_EQ(guard.Capability(true, false), CacheCapability::Checkpoint);
    EXPECT_EQ(guard.Capability(false, false), CacheCapability::None);
    inputs.push_back(Tensor("unclassified_aux"));
    ASSERT_FALSE(Check());
    EXPECT_EQ(guard.Capability(true, true), CacheCapability::None);
}

TEST_F(CacheCompatibilityTest, CapabilityPlainKvNeedsTextOnly)
{
    model.layer_types.clear();
    inputs[2] = Tensor("past_key_in1");
    inputs[3] = Tensor("past_value_in1");
    ASSERT_TRUE(Check());
    EXPECT_EQ(guard.Capability(false, false), CacheCapability::Trimmable);
    EXPECT_EQ(guard.Capability(true, true), CacheCapability::None);
}

TEST_F(CacheCompatibilityTest, AcceptsHybridGraphAndKvAliases)
{
    ASSERT_TRUE(Check());
    inputs[0].tensorName = "past_key_values_0_0";
    inputs[1].tensorName = "past_key_values_0_1";
    inputs[4].dims = {1, 1};
    EXPECT_TRUE(Check());
}

TEST_F(CacheCompatibilityTest, AcceptsPlainKv)
{
    model.layer_types.clear();
    inputs[2] = Tensor("past_key_in1");
    inputs[3] = Tensor("past_value_in1");
    EXPECT_TRUE(Check());
}

TEST_F(CacheCompatibilityTest, RejectsUnmanagedState)
{
    inputs.push_back(Tensor("GDN_V66_state_in_layer_1"));
    EXPECT_FALSE(Check());
    inputs.pop_back();
    outputs.push_back(Tensor("v66_state_out_layer_1"));
    EXPECT_FALSE(Check());
}

TEST_F(CacheCompatibilityTest, RejectsDuplicateEvenWhenTotalMatches)
{
    inputs[3] = inputs[2];
    EXPECT_FALSE(Check());
    inputs[3] = Tensor("rstate_in_layer_1");
    inputs[1] = Tensor("past_key_values_0_0");
    EXPECT_FALSE(Check());
}

TEST_F(CacheCompatibilityTest, RejectsIncompleteOrWrongLayer)
{
    inputs.erase(inputs.begin() + 3);
    EXPECT_FALSE(Check());
    inputs.push_back(Tensor("rstate_in_layer_0"));
    EXPECT_FALSE(Check());
    inputs.back() = Tensor("rstate_in_layer_2");
    EXPECT_FALSE(Check());
}

TEST_F(CacheCompatibilityTest, RejectsDifferentStateLayoutAcrossGraphs)
{
    ASSERT_TRUE(Check());
    auto original = inputs[3];
    inputs[3].dims.back()++;
    EXPECT_FALSE(Check());
    inputs[3] = original;
    inputs[3].dataType = hiai::DataType::FLOAT32;
    EXPECT_FALSE(Check());
    inputs[3] = original;
    inputs[3].format = hiai::Format::NHWC;
    EXPECT_FALSE(Check());
}

TEST_F(CacheCompatibilityTest, OpaqueInputDisablesReuseAcrossAllGraphs)
{
    inputs.push_back(Tensor("v66_extra"));
    ASSERT_FALSE(Check());
    inputs.pop_back();
    ASSERT_TRUE(Check());
    EXPECT_EQ(guard.Capability(true, false), CacheCapability::None);
}

TEST_F(CacheCompatibilityTest, ExtraOutputDisablesReuse)
{
    outputs.push_back(Tensor("output_5_extra"));
    EXPECT_FALSE(Check());
    EXPECT_EQ(guard.Capability(true, false), CacheCapability::None);
}

TEST_F(CacheCompatibilityTest, RejectsDuplicateOrUnboundNamedOutputs)
{
    outputs[1] = Tensor("kv_0_k");
    outputs[2] = Tensor("kv_0_v");
    ASSERT_TRUE(Check());
    outputs[2] = Tensor("kv_0_k");
    EXPECT_FALSE(Check());
    outputs[2] = Tensor("kv_1_v");
    EXPECT_FALSE(Check());
    outputs[2] = Tensor("kv_0_v");
    outputs[3] = Tensor("conv_state_out_layer_1");
    outputs[4] = Tensor("conv_state_out_layer_1");
    EXPECT_FALSE(Check());
}

TEST_F(CacheCompatibilityTest, NoExposedStateCannotEnableHistory)
{
    inputs = {Tensor("position_ids")};
    outputs = {Tensor("logits")};
    EXPECT_FALSE(Check());
    EXPECT_EQ(guard.Capability(true, false), CacheCapability::None);
}

TEST_F(CacheCompatibilityTest, RejectsMissingGraphStateAndInvalidDimensions)
{
    ASSERT_TRUE(Check());
    inputs[3].dims.clear();
    EXPECT_FALSE(Check());
    inputs.clear();
    EXPECT_FALSE(Check());
}
TEST_F(CacheCompatibilityTest, AcceptsQsaPleAndInPlaceSingleCopyOutputs)
{
    inputs.push_back(Tensor("qsa_scale_in_layer_0"));
    inputs.push_back(Tensor("qsa_index_in_layer_0"));
    inputs.push_back(Tensor("qsa_tail_in_layer_0"));
    inputs.push_back(Tensor("ple_history_in"));
    inputs.push_back(Tensor("ple_embedding"));
    // In-place single-copy graph omits mirrored KV/state outputs and emits only logits + ple_history_out +
    // target_hidden
    outputs = {Tensor("logits"), Tensor("ple_history_out"), Tensor("target_hidden")};
    ASSERT_TRUE(Check());
    EXPECT_EQ(guard.Capability(true, false), CacheCapability::Checkpoint);
    EXPECT_EQ(guard.Capability(false, false), CacheCapability::None);
}

TEST_F(CacheCompatibilityTest, RejectsIncompleteQsaSlots)
{
    inputs.push_back(Tensor("qsa_scale_in_layer_0"));
    inputs.push_back(Tensor("qsa_index_in_layer_0"));
    // Missing qsa_tail_in_layer_0
    outputs = {Tensor("logits")};
    EXPECT_FALSE(Check());
}

TEST(LinearCheckpointsUnifiedTest, RoundTripsConvRecurrentQsaTailAndPleHistory)
{
    LinearStatePool pool({"full_attention", "linear_attention"});
    TensorDesc d_conv;
    d_conv.dims = {1, 4};
    d_conv.dataType = DataType::FLOAT16;
    TensorDesc d_r;
    d_r.dims = {1, 8};
    d_r.dataType = DataType::FLOAT16;
    TensorDesc d_qsa;
    d_qsa.dims = {1, 6};
    d_qsa.dataType = DataType::FLOAT16;
    TensorDesc d_ple;
    d_ple.dims = {2, 4};
    d_ple.dataType = DataType::FLOAT16;
    ASSERT_TRUE(pool.EnsureStateTensor(1, LinearStatePool::StateKind::Conv, d_conv).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(1, LinearStatePool::StateKind::R, d_r).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::QsaTail, d_qsa).ok());
    ASSERT_TRUE(pool.EnsurePleHistoryTensor(d_ple).ok());
    ASSERT_TRUE(LinearCheckpoints::CanSnapshot(pool));

    auto fill_pattern = [](const std::shared_ptr<ITensorBuffer>& t, uint8_t v) {
        auto* p = static_cast<uint8_t*>(t->GetData());
        std::fill(p, p + t->GetSize(), v);
    };
    fill_pattern(pool.ConvTensor(1), 0x11);
    fill_pattern(pool.RTensor(1), 0x22);
    fill_pattern(pool.QsaTensor(0, LinearStatePool::StateKind::QsaTail), 0x33);
    fill_pattern(pool.PleHistoryTensor(), 0x44);

    struct DummyPolicy final : CachePolicy {
        bool SplitAtImages(size_t, size_t, size_t) const override { return false; }
    } policy;
    LinearCheckpoints ckpts(policy);
    ckpts.Save(pool, 16);

    ASSERT_TRUE(pool.ResetLane(0).ok());
    EXPECT_EQ(static_cast<uint8_t*>(pool.QsaTensor(0, LinearStatePool::StateKind::QsaTail)->GetData())[0], 0x00);
    EXPECT_EQ(static_cast<uint8_t*>(pool.PleHistoryTensor()->GetData())[0], 0x00);

    EXPECT_EQ(ckpts.Resume(pool, 32), 16u);
    EXPECT_EQ(static_cast<uint8_t*>(pool.ConvTensor(1)->GetData())[0], 0x11);
    EXPECT_EQ(static_cast<uint8_t*>(pool.RTensor(1)->GetData())[0], 0x22);
    EXPECT_EQ(static_cast<uint8_t*>(pool.QsaTensor(0, LinearStatePool::StateKind::QsaTail)->GetData())[0], 0x33);
    EXPECT_EQ(static_cast<uint8_t*>(pool.PleHistoryTensor()->GetData())[0], 0x44);
}
} // namespace
} // namespace cann_local_lm::engine
