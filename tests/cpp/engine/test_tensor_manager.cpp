// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// TEST-WRITE(GREEN)：TensorManager 单元测试（v0.13 迁移：hiai NDK backend 代理）。
// 验证 CreateTensor 委托 hiai::CreateNDTensorBuffer（容量 = dims×dtype，desc 无
// size 字段）+ 单例 + 异常；CreateKvCacheTensor 层参改 layer_ids 向量
// （非连续层号直通 tensorName）、轴序/命名/容量契约与 ut_engine_executor
// KvCacheTensorApiTest（TC608/609）同口径；非法 dtype 用 RESERVED（UNDEFINED 已删）。
// host 经 stub NDK so 真建 tensor（CANN_LM_NDK_LIB_DIR 注入，注册同
// ut_engine_executor；本目标原属 model_executor_ut 注册面）。
#include "core/tensor_manager.h"

#include <atomic>
#include <cstdlib>
#include <gtest/gtest.h>
#include <memory>

namespace cann_local_lm::engine {
namespace {

// 按 dims×dtype 容量申请 tensor（size 字段已不存在——NDTensorDesc 无此成员）
TEST(TensorManagerTest, CreateTensorReturnsBufferWithCorrectSize)
{
    TensorDesc d;
    d.dims = {2, 3};
    d.dataType = DataType::FLOAT32;
    d.tensorName = "plain";
    std::shared_ptr<ITensorBuffer> t;
    ASSERT_TRUE(TensorManager::Instance().CreateTensor(d, /*modelId=*/1, &t).ok());
    ASSERT_TRUE(t);
    EXPECT_EQ(t->GetSize(), 24u); // 2×3×4（元素数 × fp32 字节）
    EXPECT_TRUE(t->GetData() != nullptr);
    EXPECT_EQ(t->GetTensorDesc().dims, (std::vector<int32_t>{2, 3}));
    EXPECT_EQ(t->GetTensorDesc().tensorName, "plain");
}

// dims 空 → backend 拒绝（Convert2NNTensorDesc 0 维不成立）→ 优雅降级 FAILURE
// （旧 ZeroSizeUsesBackendDefault 的"size=0 走 backend 默认 1024"语义随 size
// 字段一并消亡：容量唯一源 = dims×dtype）
TEST(TensorManagerTest, EmptyDimsRejectedGracefully)
{
    TensorDesc d;
    d.dataType = DataType::FLOAT32;
    std::shared_ptr<ITensorBuffer> t;
    EXPECT_EQ(TensorManager::Instance().CreateTensor(d, 1, &t).code, Status::FAILURE);
    EXPECT_FALSE(t);
}

// 单例：Instance() 返回同一实例
TEST(TensorManagerTest, InstanceIsSingleton)
{
    auto& a = TensorManager::Instance();
    auto& b = TensorManager::Instance();
    EXPECT_EQ(&a, &b);
}

// 无效入参 → INVALID_ARGUMENT
TEST(TensorManagerTest, NullOutRejected)
{
    TensorDesc d;
    EXPECT_EQ(TensorManager::Instance().CreateTensor(d, 1, nullptr).code, Status::INVALID_ARGUMENT);
}

// ── DataTypeSize：dtype→字节数辅助（RESERVED → 0）──

TEST(TensorManagerTest, DataTypeSizeCommonTypes)
{
    EXPECT_EQ(DataTypeSize(DataType::FLOAT16), 2u);
    EXPECT_EQ(DataTypeSize(DataType::FLOAT32), 4u);
    EXPECT_EQ(DataTypeSize(DataType::INT8), 1u);
    EXPECT_EQ(DataTypeSize(DataType::INT32), 4u);
    EXPECT_EQ(DataTypeSize(DataType::INT64), 8u);
    EXPECT_EQ(DataTypeSize(DataType::RESERVED), 0u); // 原 UNDEFINED 位（已删）
}

// ── CreateKvCacheTensor：KV 池专用批量通道（单次创建全部 2N tensor）──

// 一次调用创建 2×层数个 tensor：数量/输出序/name/dims/dtype/size
// （层参为 layer_ids 向量——层号直通 tensorName，非连续表 {0,3} 验证直通语义）
TEST(TensorManagerTest, CreateKvCacheTensorCreatesAllTensorsOneCall)
{
    std::vector<std::shared_ptr<ITensorBuffer>> ts;
    ASSERT_TRUE(TensorManager::Instance()
                    .CreateKvCacheTensor(/*layer_ids=*/{0, 3},
                                         /*kv_cache_max_len=*/16,
                                         /*num_attention_kv_heads=*/4,
                                         /*batch=*/2,
                                         /*num_attention_head_dims=*/8, DataType::FLOAT16, &ts)
                    .ok());
    ASSERT_EQ(ts.size(), 4u); // 2 层 × (K+V)
    // 默认轴序 [len, heads, batch, dim]（引擎旧口径，TC609 同锁）
    const std::vector<int32_t> expect_dims = {16, 4, 2, 8};
    const size_t expect_size = 16u * 4u * 2u * 8u * 2u; // 元素数 × fp16 字节
    for (const auto& t : ts) {
        ASSERT_TRUE(t);
        EXPECT_EQ(t->GetTensorDesc().dims, expect_dims);
        EXPECT_EQ(t->GetTensorDesc().dataType, DataType::FLOAT16);
        EXPECT_EQ(t->GetTensorDesc().format, Format::ND);
        EXPECT_EQ(t->GetSize(), expect_size);
        EXPECT_TRUE(t->GetData() != nullptr);
    }
    // 输出序 [k(l0), v(l0), k(l1), v(l1)]；tensorName 用列表中的全局层号
    EXPECT_EQ(ts[0]->GetTensorDesc().tensorName, "kv_cache_k_0");
    EXPECT_EQ(ts[1]->GetTensorDesc().tensorName, "kv_cache_v_0");
    EXPECT_EQ(ts[2]->GetTensorDesc().tensorName, "kv_cache_k_3");
    EXPECT_EQ(ts[3]->GetTensorDesc().tensorName, "kv_cache_v_3");
}

// 维度/dtype 逐项断言：FLOAT32 路径（字节数 4）
TEST(TensorManagerTest, CreateKvCacheTensorFloat32Size)
{
    std::vector<std::shared_ptr<ITensorBuffer>> ts;
    ASSERT_TRUE(TensorManager::Instance().CreateKvCacheTensor({1}, 8, 2, 1, 16, DataType::FLOAT32, &ts).ok());
    ASSERT_EQ(ts.size(), 2u);
    const size_t expect_size = 8u * 2u * 1u * 16u * 4u;
    EXPECT_EQ(ts[0]->GetSize(), expect_size);
    EXPECT_EQ(ts[1]->GetSize(), expect_size);
    EXPECT_EQ(ts[0]->GetTensorDesc().tensorName, "kv_cache_k_1");
}

// 参数非法（layer_ids 空/含负 / 其余任一 ≤ 0 / dtype RESERVED / out 空）
// → INVALID_ARGUMENT，无产出
// 已知限制：中途 FAILURE（底层分配失败 → all-or-nothing 整体不产出）无注入缝
// （TensorManager 具体单例 + hiai::CreateNDTensorBuffer 自由函数），stub so
// 正常形态下不可触发——留待后续加失败注入缝再补用例（test-audit LOW-3）。
TEST(TensorManagerTest, CreateKvCacheTensorRejectsInvalidParams)
{
    auto& tm = TensorManager::Instance();
    std::vector<std::shared_ptr<ITensorBuffer>> ts;
    EXPECT_EQ(tm.CreateKvCacheTensor({}, 16, 4, 2, 8, DataType::FLOAT16, &ts).code,
              Status::INVALID_ARGUMENT); // layer_ids 空（原 num_hidden_layers=0 位）
    EXPECT_EQ(tm.CreateKvCacheTensor({-1}, 16, 4, 2, 8, DataType::FLOAT16, &ts).code,
              Status::INVALID_ARGUMENT); // 层号负
    EXPECT_EQ(tm.CreateKvCacheTensor({0, 1}, 0, 4, 2, 8, DataType::FLOAT16, &ts).code,
              Status::INVALID_ARGUMENT); // kv_cache_max_len
    EXPECT_EQ(tm.CreateKvCacheTensor({0, 1}, 16, 0, 2, 8, DataType::FLOAT16, &ts).code,
              Status::INVALID_ARGUMENT); // kv_heads
    EXPECT_EQ(tm.CreateKvCacheTensor({0, 1}, 16, 4, 0, 8, DataType::FLOAT16, &ts).code,
              Status::INVALID_ARGUMENT); // batch
    EXPECT_EQ(tm.CreateKvCacheTensor({0, 1}, 16, 4, 2, 0, DataType::FLOAT16, &ts).code,
              Status::INVALID_ARGUMENT); // head_dims
    EXPECT_EQ(tm.CreateKvCacheTensor({0, 1}, 16, 4, 2, 8, DataType::RESERVED, &ts).code,
              Status::INVALID_ARGUMENT); // dtype 保留值（原 UNDEFINED 位）
    EXPECT_EQ(tm.CreateKvCacheTensor({0, 1}, 16, 4, 2, 8, DataType::FLOAT16, nullptr).code,
              Status::INVALID_ARGUMENT); // out
    EXPECT_TRUE(ts.empty());             // 失败路径不产出
}

// 维度乘积溢出 uint64 → INVALID_ARGUMENT（分配前拦截，不产生大额申请；
// 该路径可自 meta_json 大整数字段到达——无防护会回绕成过小 buffer）
TEST(TensorManagerTest, CreateKvCacheTensorRejectsDimProductOverflow)
{
    std::vector<std::shared_ptr<ITensorBuffer>> ts;
    EXPECT_EQ(
        TensorManager::Instance().CreateKvCacheTensor({1}, 1 << 30, 1 << 30, 1 << 30, 1, DataType::FLOAT16, &ts).code,
        Status::INVALID_ARGUMENT); // (2^30)^3 = 2^90 > 2^64
    EXPECT_TRUE(ts.empty());
}

struct ScopedEnvVar {
    const char* key;
    std::string prev;
    bool had_prev = false;
    ScopedEnvVar(const char* k, const char* val) : key(k)
    {
        if (const char* cur = std::getenv(key); cur != nullptr) {
            had_prev = true;
            prev = cur;
        }
        if (val != nullptr) {
            ::setenv(key, val, 1);
        } else {
            ::unsetenv(key);
        }
    }
    ~ScopedEnvVar()
    {
        if (had_prev) {
            ::setenv(key, prev.c_str(), 1);
        } else {
            ::unsetenv(key);
        }
    }
};

struct ScopedBlobHook {
    explicit ScopedBlobHook(hiai::BlobDmaBufAllocFn fn) { hiai::SetBlobDmaBufAllocatorForTest(std::move(fn)); }
    ~ScopedBlobHook() { hiai::SetBlobDmaBufAllocatorForTest(nullptr); }
};

TEST(TensorManagerTest, BlobDmaBufBacksKvWhenForcedAndReleasesOwnerOnDestroy)
{
    ScopedEnvVar env_blob("CANN_LM_BLOB_KV", "1");
    std::atomic<int> alloc_calls{0};
    std::atomic<int> owner_destroyed{0};
    ScopedBlobHook hook([&](size_t bytes, hiai::BlobDmaBufHandle* out) {
        ++alloc_calls;
        out->fd = 42;
        out->bytes = bytes;
        out->owner = std::shared_ptr<void>(new int(1), [&](void* p) {
            delete static_cast<int*>(p);
            ++owner_destroyed;
        });
        return true;
    });

    std::vector<std::shared_ptr<ITensorBuffer>> ts;
    ASSERT_TRUE(TensorManager::Instance()
                    .CreateKvCacheTensor(/*layer_ids=*/{0}, /*kv_cache_max_len=*/16, /*heads=*/2, /*batch=*/1,
                                         /*dim=*/8, DataType::INT8, &ts)
                    .ok());
    ASSERT_EQ(ts.size(), 2u);
    EXPECT_EQ(alloc_calls.load(), 2);
    EXPECT_TRUE(hiai::IsBlobDmaBufBacked(ts[0]));
    EXPECT_TRUE(hiai::IsBlobDmaBufBacked(ts[1]));
    EXPECT_EQ(owner_destroyed.load(), 0);
    ts.clear();
    EXPECT_EQ(owner_destroyed.load(), 2);
}

TEST(TensorManagerTest, BlobDmaBufFailureFallsBackToIonAndIonFailureFallsBackToBlob)
{
    // Case 1: BLOB fails under CANN_LM_BLOB_KV=1 -> falls back cleanly to ION Create.
    {
        ScopedEnvVar env_blob("CANN_LM_BLOB_KV", "1");
        std::atomic<int> blob_attempts{0};
        ScopedBlobHook hook([&](size_t, hiai::BlobDmaBufHandle*) {
            ++blob_attempts;
            return false;
        });
        TensorDesc d;
        d.dims = {1, 2, 16, 8};
        d.dataType = DataType::INT8;
        d.tensorName = "kv_cache_k_0";
        std::shared_ptr<ITensorBuffer> t;
        ASSERT_TRUE(TensorManager::Instance().CreateTensor(d, 0, &t).ok());
        ASSERT_NE(t, nullptr);
        EXPECT_EQ(blob_attempts.load(), 1);
        EXPECT_FALSE(hiai::IsBlobDmaBufBacked(t));
    }

    // Case 2: Auto mode + ION ceiling hit (STUB_ION_ALLOC_FAIL=1) -> BLOB rescues allocation!
    {
        ScopedEnvVar env_blob("CANN_LM_BLOB_KV", nullptr);
        ScopedEnvVar env_ion("STUB_ION_ALLOC_FAIL", "1");
        std::atomic<int> blob_rescues{0};
        ScopedBlobHook hook([&](size_t bytes, hiai::BlobDmaBufHandle* out) {
            ++blob_rescues;
            out->fd = 99;
            out->bytes = bytes;
            out->owner = std::make_shared<int>(7);
            return true;
        });
        TensorDesc d;
        d.dims = {1, 2, 16, 8};
        d.dataType = DataType::INT8;
        d.tensorName = "kv_cache_v_0";
        std::shared_ptr<ITensorBuffer> t;
        ASSERT_TRUE(TensorManager::Instance().CreateTensor(d, 0, &t).ok());
        ASSERT_NE(t, nullptr);
        EXPECT_EQ(blob_rescues.load(), 1);
        EXPECT_TRUE(hiai::IsBlobDmaBufBacked(t));
        EXPECT_EQ(t->GetSize(), 256u);
    }

    // Case 3: CANN_LM_BLOB_KV=0 disables BLOB fallback even when ION fails.
    {
        ScopedEnvVar env_blob("CANN_LM_BLOB_KV", "0");
        ScopedEnvVar env_ion("STUB_ION_ALLOC_FAIL", "1");
        std::atomic<int> blob_calls{0};
        ScopedBlobHook hook([&](size_t bytes, hiai::BlobDmaBufHandle* out) {
            ++blob_calls;
            out->fd = 99;
            out->bytes = bytes;
            out->owner = std::make_shared<int>(7);
            return true;
        });
        TensorDesc d;
        d.dims = {1, 2, 16, 8};
        d.dataType = DataType::INT8;
        d.tensorName = "kv_cache_v_0";
        std::shared_ptr<ITensorBuffer> t;
        EXPECT_FALSE(TensorManager::Instance().CreateTensor(d, 0, &t).ok());
        EXPECT_EQ(blob_calls.load(), 0);
    }
}

// Kirin X90 ROM rejects Format::ND in OH_NNTensor_CreateWithFd ("unsupport tensorFormat: 2")
// and requires 4D NCHW/NHWC with channel > 0. Verify both 4D and non-4D ND tensors succeed
// via BLOB DMA-BUF while preserving the caller-visible Format::ND TensorDesc unchanged.
TEST(TensorManagerTest, BlobDmaBufUsesNchw4dDescWhenRomRejectsNdCreateWithFd)
{
    if (std::getenv("CANN_LM_NDK_LIB_DIR") == nullptr) {
        GTEST_SKIP() << "Requires host NDK stub";
    }
    ScopedEnvVar blob_env("CANN_LM_BLOB_KV", "1");
    ScopedEnvVar rom_env("STUB_REJECT_ND_CREATE_WITH_FD", "1");
    std::atomic<int> alloc_calls{0};
    std::atomic<int> live_owners{0};
    ScopedBlobHook hook([&](size_t bytes, hiai::BlobDmaBufHandle* out) -> bool {
        alloc_calls.fetch_add(1);
        live_owners.fetch_add(1);
        out->fd = 99;
        out->bytes = bytes;
        out->owner = std::shared_ptr<void>(new int(1), [&](void* p) {
            delete static_cast<int*>(p);
            live_owners.fetch_sub(1);
        });
        return true;
    });

    {
        TensorDesc desc4d{{1, 2, 16, 8}, DataType::INT8, Format::ND, "kv_cache_k_0"};
        std::shared_ptr<ITensorBuffer> buf4d;
        ASSERT_TRUE(TensorManager::Instance().CreateTensor(desc4d, 0, &buf4d).ok());
        ASSERT_NE(buf4d, nullptr);
        EXPECT_TRUE(hiai::IsBlobDmaBufBacked(buf4d));
        EXPECT_EQ(buf4d->GetTensorDesc().format, Format::ND);
        EXPECT_EQ(buf4d->GetTensorDesc().dims, (std::vector<int32_t>{1, 2, 16, 8}));
        EXPECT_EQ(buf4d->GetSize(), 256u);

        TensorDesc desc3d{{2, 16, 8}, DataType::FLOAT16, Format::ND, "kv_cache_v_0"};
        std::shared_ptr<ITensorBuffer> buf3d;
        ASSERT_TRUE(TensorManager::Instance().CreateTensor(desc3d, 0, &buf3d).ok());
        ASSERT_NE(buf3d, nullptr);
        EXPECT_TRUE(hiai::IsBlobDmaBufBacked(buf3d));
        EXPECT_EQ(buf3d->GetTensorDesc().format, Format::ND);
        EXPECT_EQ(buf3d->GetTensorDesc().dims, (std::vector<int32_t>{2, 16, 8}));
        EXPECT_EQ(buf3d->GetSize(), 512u);
        EXPECT_EQ(live_owners.load(), 2);
    }
    EXPECT_EQ(alloc_calls.load(), 2);
    EXPECT_EQ(live_owners.load(), 0);
}

TEST(TensorManagerTest, NdkCacheStatusStickyNopAndCachedSizeConsistent)
{
    if (std::getenv("CANN_LM_NDK_LIB_DIR") == nullptr) {
        GTEST_SKIP() << "Requires host NDK stub";
    }
    TensorDesc desc{{1, 2, 16, 8}, DataType::INT8, Format::ND, "state_cache_test"};
    std::shared_ptr<ITensorBuffer> buf;
    ASSERT_TRUE(TensorManager::Instance().CreateTensor(desc, 0, &buf).ok());
    ASSERT_NE(buf, nullptr);

    // Repeated GetSize() calls return consistent cached byte size.
    EXPECT_EQ(buf->GetSize(), 256u);
    EXPECT_EQ(buf->GetSize(), 256u);

    // Initial cache status is UNSET (0).
    EXPECT_EQ(buf->GetCacheStatus(), 0u);

    // Setting NOP (4) becomes sticky after readback confirmation.
    buf->SetCacheStatus(4u);
    EXPECT_EQ(buf->GetCacheStatus(), 4u);
    EXPECT_EQ(buf->GetCacheStatus(), 4u);
    buf->SetCacheStatus(4u);
    EXPECT_EQ(buf->GetCacheStatus(), 4u);

    // Explicit transitions away from NOP (0 / 2) invalidate the sticky cache immediately.
    buf->SetCacheStatus(0u);
    EXPECT_EQ(buf->GetCacheStatus(), 0u);
    buf->SetCacheStatus(2u);
    EXPECT_EQ(buf->GetCacheStatus(), 2u);
    buf->SetCacheStatus(4u);
    EXPECT_EQ(buf->GetCacheStatus(), 4u);
}

} // namespace
} // namespace cann_local_lm::engine
