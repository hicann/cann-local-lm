// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <array>
#include <cstdlib>
#include <limits>
#include <gtest/gtest.h>
#include "backend/impl/ascendcl/acl_tensor.h"
#include "core/component/linear_state_pool/linear_state_pool.h"
#include "model_manager/model_manager.h"

namespace {
using namespace hiai;

TEST(AscendCLBackendTest, RejectsUnsupportedShapesAndUnloadedModels)
{
    NDTensorDesc desc;
    desc.dims = {-1, 8};
    EXPECT_EQ(CreateStateTensorBuffer(desc), nullptr);
    desc.dims = {std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(), 16};
    EXPECT_EQ(CreateNDTensorBuffer(desc), nullptr);
    auto model = CreateBuiltModel();
    EXPECT_NE(model->RestoreFromBuffer(nullptr), SUCCESS);
    EXPECT_NE(model->RestoreFromFile(""), SUCCESS);
    auto manager = CreateModelManager();
    EXPECT_NE(manager->Init({}, nullptr, nullptr), SUCCESS);
    std::vector<std::shared_ptr<INDTensorBuffer>> empty;
    EXPECT_NE(manager->Run(empty, empty), SUCCESS);
}

TEST(AscendCLBackendTest, RejectsSnapshotTransfersOnUnallocatedStorage)
{
    auto tensor = std::make_shared<AclTensor>(NDTensorDesc{}, sizeof(float));
    float data = 0.0F;
    EXPECT_EQ(ReadStateTensorBuffer(*tensor, &data, sizeof(data)), INVALID_PARAM);
    EXPECT_EQ(WriteStateTensorBuffer(*tensor, &data, sizeof(data)), INVALID_PARAM);
    EXPECT_EQ(PrepareDeviceResidentKv(tensor), UNSUPPORTED);
    EXPECT_EQ(InvalidateTensorRangeForCpuRead(tensor, 1, sizeof(data)), INVALID_PARAM);
    EXPECT_EQ(SyncTensorForCpuRead(tensor), UNSUPPORTED);
    EXPECT_FALSE(TensorsShareBacking(tensor, std::make_shared<AclTensor>(NDTensorDesc{}, sizeof(float))));
    EXPECT_TRUE(TensorsShareBacking(tensor, tensor));
    EXPECT_EQ(ResolveKv35Mode("dynamic", 1, 262144, false), Kv35Mode::Off);
}

TEST(AscendCLBackendTest, DeviceStateIsOpaqueAndZeroedOnDevice)
{
    const char* enabled = std::getenv("CANN_LM_TEST_ASCENDCL_DEVICE");
    if (enabled == nullptr || std::string(enabled) != "1") {
        GTEST_SKIP() << "Set CANN_LM_TEST_ASCENDCL_DEVICE=1 on a CANN device";
    }
    NDTensorDesc desc;
    desc.dataType = DataType::BFLOAT16;
    desc.dims = {2, 2};
    auto state = CreateStateTensorBuffer(desc);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->GetData(), nullptr);
    auto tensor = std::dynamic_pointer_cast<AclTensor>(state);
    ASSERT_NE(tensor, nullptr);
    AclContextScope context;
    ASSERT_TRUE(context);
    std::array<uint16_t, 4> host{1, 2, 3, 4};
    ASSERT_EQ(tensor->GetSize(), sizeof(host));
    ASSERT_EQ(aclrtMemset(tensor->DevicePtr(false), sizeof(host), 0xff, sizeof(host)), ACL_SUCCESS);
    ASSERT_EQ(SetStateTensorBufferZero(*state), SUCCESS);
    ASSERT_EQ(aclrtMemcpy(host.data(), sizeof(host), tensor->DevicePtr(false), sizeof(host), ACL_MEMCPY_DEVICE_TO_HOST),
              ACL_SUCCESS);
    EXPECT_EQ(host, (std::array<uint16_t, 4>{}));
    auto input = CreateNDTensorBuffer(desc);
    ASSERT_NE(input, nullptr);
    EXPECT_NE(input->GetData(), nullptr);
    EXPECT_EQ(SetStateTensorBufferZero(*input), INVALID_PARAM);
}

TEST(AscendCLBackendTest, LinearStateUsesSeparateBanksAndResetsOnlyTheSelectedLane)
{
    const char* enabled = std::getenv("CANN_LM_TEST_ASCENDCL_DEVICE");
    if (!enabled || std::string(enabled) != "1") {
        GTEST_SKIP();
    }
    using cann_local_lm::engine::LinearStatePool;
    AclContextScope context;
    ASSERT_TRUE(context);
    LinearStatePool pool({"linear_attention"});
    NDTensorDesc desc;
    desc.dataType = DataType::BFLOAT16;
    desc.dims = {2, 2};
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, desc).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::R, desc).ok());
    for (const auto& buffer : {pool.ConvTensor(0), pool.RTensor(0)}) {
        auto tensor = std::dynamic_pointer_cast<AclTensor>(buffer);
        ASSERT_TRUE(tensor && tensor->IsState());
        EXPECT_EQ(tensor->GetData(), nullptr);
        EXPECT_NE(tensor->DevicePtr(false), tensor->DevicePtr(true));
        const auto size = tensor->GetSize();
        EXPECT_EQ(SetStateTensorBufferZero(*tensor, size, 0), SUCCESS);
        EXPECT_EQ(SetStateTensorBufferZero(*tensor, size, 1), INVALID_PARAM);
        ASSERT_EQ(aclrtMemset(tensor->DevicePtr(true), size, 0xff, size), ACL_SUCCESS);
        tensor->Commit();
    }
    ASSERT_TRUE(pool.ResetLane(1).ok());
    for (const auto& buffer : {pool.ConvTensor(0), pool.RTensor(0)}) {
        auto tensor = std::static_pointer_cast<AclTensor>(buffer);
        std::array<uint16_t, 4> host{};
        ASSERT_EQ(
            aclrtMemcpy(host.data(), sizeof(host), tensor->DevicePtr(false), sizeof(host), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        EXPECT_EQ(host, (std::array<uint16_t, 4>{0xffff, 0xffff, 0, 0}));
    }
}

TEST(AscendCLBackendTest, SnapshotFollowsCommittedBankAndPreservesOtherLanes)
{
    const char* enabled = std::getenv("CANN_LM_TEST_ASCENDCL_DEVICE");
    if (!enabled || std::string(enabled) != "1") {
        GTEST_SKIP();
    }
    using cann_local_lm::engine::LinearStatePool;
    LinearStatePool pool({"linear_attention"});
    NDTensorDesc desc;
    desc.dataType = DataType::BFLOAT16;
    desc.dims = {2, 2};
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, desc).ok());
    auto tensor = std::dynamic_pointer_cast<AclTensor>(pool.ConvTensor(0));
    ASSERT_NE(tensor, nullptr);
    const std::array<uint16_t, 4> first{1, 2, 3, 4};
    const std::array<uint16_t, 4> second{5, 6, 7, 8};
    ASSERT_EQ(WriteStateTensorBuffer(*tensor, first.data(), sizeof(first)), SUCCESS);
    std::array<uint16_t, 2> saved{};
    ASSERT_EQ(pool.SnapshotBytes(true), sizeof(saved));
    ASSERT_TRUE(pool.SaveSnapshot(saved.data(), sizeof(saved), true).ok());
    EXPECT_EQ(saved, (std::array<uint16_t, 2>{1, 2}));
    tensor->Commit();
    ASSERT_EQ(WriteStateTensorBuffer(*tensor, second.data(), sizeof(second)), SUCCESS);
    ASSERT_TRUE(pool.RestoreSnapshot(saved.data(), sizeof(saved), true).ok());
    std::array<uint16_t, 4> actual{};
    ASSERT_EQ(ReadStateTensorBuffer(*tensor, actual.data(), sizeof(actual)), SUCCESS);
    EXPECT_EQ(actual, (std::array<uint16_t, 4>{1, 2, 7, 8}));
    tensor->Commit();
    ASSERT_EQ(ReadStateTensorBuffer(*tensor, actual.data(), sizeof(actual)), SUCCESS);
    EXPECT_EQ(actual, first);
    EXPECT_EQ(WriteStateTensorBuffer(*tensor, first.data(), sizeof(first) + 1), INVALID_PARAM);
    EXPECT_EQ(ReadStateTensorBuffer(*tensor, actual.data(), sizeof(actual) + 1), INVALID_PARAM);
}

TEST(AscendCLBackendTest, RecreatingContextsBalancesTheCallersRuntimeReference)
{
    const char* enabled = std::getenv("CANN_LM_TEST_ASCENDCL_DEVICE");
    if (!enabled || std::string(enabled) != "1") {
        GTEST_SKIP();
    }
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    for (int i = 0; i < 2; ++i) {
        AclContextScope context;
        EXPECT_TRUE(context);
    }
    uint32_t devices = 0;
    EXPECT_EQ(aclrtGetDeviceCount(&devices), ACL_SUCCESS);
    uint64_t remaining = 0;
    EXPECT_EQ(aclFinalizeReference(&remaining), ACL_SUCCESS);
    EXPECT_EQ(remaining, 0u);
}

TEST(AscendCLBackendTest, AllocatesOnTheSelectedDeviceAndRetainsModelPlacement)
{
    const char* enabled = std::getenv("CANN_LM_TEST_ASCENDCL_DEVICE");
    if (!enabled || std::string(enabled) != "1") {
        GTEST_SKIP();
    }
    AclContextScope initial;
    ASSERT_TRUE(initial);
    uint32_t count = 0;
    ASSERT_EQ(aclrtGetDeviceCount(&count), ACL_SUCCESS);
    if (count < 2) {
        GTEST_SKIP() << "Requires two visible devices";
    }
    aclrtContext previous = nullptr;
    ASSERT_EQ(aclrtGetCurrentContext(&previous), ACL_SUCCESS);
    aclrtContext caller = nullptr;
    ASSERT_EQ(aclrtCreateContext(&caller, 1), ACL_SUCCESS);
    std::unique_ptr<void, decltype(&aclrtDestroyContext)> owner(caller, aclrtDestroyContext);
    NDTensorDesc desc;
    desc.dims = {2, 2};
    auto selected = CreateStateTensorBuffer(desc);
    ASSERT_NE(selected, nullptr);
    aclrtContext restored = nullptr;
    ASSERT_EQ(aclrtGetCurrentContext(&restored), ACL_SUCCESS);
    EXPECT_EQ(restored, caller);
    ASSERT_EQ(aclrtSetCurrentContext(previous), ACL_SUCCESS);
    auto pinned = std::dynamic_pointer_cast<AclTensor>(CreateStateTensorBuffer(selected->GetTensorDesc()));
    ASSERT_NE(pinned, nullptr);
    aclrtPtrAttributes attr{};
    ASSERT_EQ(aclrtPointerGetAttributes(pinned->DevicePtr(false), &attr), ACL_SUCCESS);
    EXPECT_EQ(attr.location.id, 1u);
    ASSERT_EQ(aclrtGetCurrentContext(&restored), ACL_SUCCESS);
    EXPECT_EQ(restored, previous);
}
} // namespace
