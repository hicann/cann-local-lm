// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// LinearStatePool 单元测试（support_qwen3.5.md §4.4 / §7 状态池 UT 行）。
// 两层结构：
//  - 纯逻辑用例（层表派生 / 错误路径 / 空池行为）：不依赖 tensor 申请，host
//    （无 NDK so）无条件可跑；
//  - 创建类用例（Ensure 创建/复用/失配、ResetLane lane 切片清零）：tensor
//    申请经 TensorManager → 真后端；host 无 NDK so 时探测一次失败即
//    GTEST_SKIP（真机 / stub .so 旁 exe 时全量执行，见 PROJECT.md host UT 节）。
// 设计 §5 D4/D1（§8 Q3 已确认）：batch 维 = dims[0]（lane 步长 = GetSize()/dims[0]）；
// 双图一致性校验（dims/dtype 失配 INVALID_ARGUMENT）在 Ensure 处把关。
#include "core/component/linear_state_pool/linear_state_pool.h"
#include "core/component/linear_state_pool/state_checkpoint_store.h"
#include "pipeline/linear_checkpoints.h"
#include "utils/data_type_utils.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace cann_local_lm::engine {
namespace {

// ── 公共夹具 ─────────────────────────────────────────────────────────────────

TensorDesc MakeDesc(std::vector<int32_t> dims, DataType dt = DataType::FLOAT16, const std::string& name = "")
{
    TensorDesc d;
    d.dims = std::move(dims);
    d.dataType = dt;
    d.format = Format::ND;
    d.tensorName = name;
    return d;
}

/// host 可用性探测：CreateTensor 走真后端，无 NDK so → 失败（据此 SKIP）。
bool TensorCreateAvailable()
{
    TensorDesc d = MakeDesc({1, 1});
    d.tensorName = "lsp_ut_probe";
    std::shared_ptr<ITensorBuffer> t;
    return TensorManager::Instance().CreateTensor(d, /*modelId=*/0, &t).ok();
}

bool AllZero(const void* p, std::size_t n)
{
    const auto* b = static_cast<const uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) {
        if (b[i] != 0)
            return false;
    }
    return true;
}

bool AllEqual(const void* p, std::size_t n, uint8_t v)
{
    const auto* b = static_cast<const uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) {
        if (b[i] != v)
            return false;
    }
    return true;
}

// ═════════════════════════════════════════════════════════════════════════════
// 层逻辑（纯逻辑层，host 无条件跑）
// ═════════════════════════════════════════════════════════════════════════════

// 空 layer_types（非 Qwen3.5 / 未声明）→ 池空转：零 linear 层、零 tensor、
// getter 全空、ResetLane no-op、Ensure 一律 INVALID_ARGUMENT（零行为变化口径）
TEST(LinearStatePoolTest, EmptyLayerTypesYieldsInertPool)
{
    LinearStatePool pool({});
    EXPECT_EQ(pool.NumLinearLayers(), 0);
    EXPECT_TRUE(pool.LinearLayerIds().empty());
    EXPECT_EQ(pool.TensorCount(), 0u);
    EXPECT_FALSE(pool.ConvTensor(0));
    EXPECT_FALSE(pool.RTensor(0));
    EXPECT_TRUE(pool.ResetLane(0).ok()); // 池空 = no-op SUCCESS
    // 图带状态工位而配置未声明 → 显式报错不静默兼容（§4.4）
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({2, 4})).code,
              Status::INVALID_ARGUMENT);
}

// 全 full_attention → 同空表语义（无 linear 层）
TEST(LinearStatePoolTest, AllFullLayersYieldNoLinearLayers)
{
    LinearStatePool pool({"full_attention", "full_attention", "full_attention"});
    EXPECT_EQ(pool.NumLinearLayers(), 0);
    EXPECT_FALSE(pool.ConvTensor(1));
    EXPECT_FALSE(pool.RTensor(2));
    EXPECT_EQ(pool.EnsureStateTensor(2, LinearStatePool::StateKind::R, MakeDesc({2, 4})).code,
              Status::INVALID_ARGUMENT);
}

// linear 层号表构造期派生：升序、全局层号（§5 D2）
TEST(LinearStatePoolTest, LinearLayerIdsDerivedAscending)
{
    LinearStatePool pool(
        {"full_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention"});
    EXPECT_EQ(pool.NumLinearLayers(), 3);
    EXPECT_EQ(pool.LinearLayerIds(), (std::vector<int>{1, 3, 4}));
    // 未 Ensure 前 tensor 计数为 0（构造期只派生层清单）
    EXPECT_EQ(pool.TensorCount(), 0u);
}

// Ensure 到非 linear 层 / 越界层号 → INVALID_ARGUMENT（在 tensor 申请前拒绝，
// host 无后端亦可验证）
TEST(LinearStatePoolTest, EnsureOnNonLinearOrOutOfRangeLayerRejected)
{
    LinearStatePool pool({"full_attention", "linear_attention"});
    const auto desc = MakeDesc({2, 4, 8});
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, desc).code,
              Status::INVALID_ARGUMENT); // full 层
    EXPECT_EQ(pool.EnsureStateTensor(9, LinearStatePool::StateKind::R, desc).code,
              Status::INVALID_ARGUMENT); // 越界
    EXPECT_EQ(pool.EnsureStateTensor(-1, LinearStatePool::StateKind::Conv, desc).code, Status::INVALID_ARGUMENT);
}

// desc 非法（dims 空 / 含非正维 / dtype RESERVED）→ 创建前拒绝 INVALID_ARGUMENT
// （host 无后端不触及 CreateTensor）
TEST(LinearStatePoolTest, EnsureWithInvalidDescRejectedBeforeCreate)
{
    LinearStatePool pool({"linear_attention"});
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({})).code, Status::INVALID_ARGUMENT);
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({2, 0, 8})).code,
              Status::INVALID_ARGUMENT);
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({2, 4}, DataType::RESERVED)).code,
              Status::INVALID_ARGUMENT);
    EXPECT_EQ(pool.TensorCount(), 0u); // 未产生任何 tensor
}

// ═════════════════════════════════════════════════════════════════════════════
// 创建 / 复用 / 清零（需真后端；host 无 NDK so → SKIP）
// 注：SKIP 判定必须写在 TEST 体内——本仓 gtest 为无异常模式，GTEST_SKIP 展开
//     为 `return`，从 helper 调用只会跳出 helper、测试继续跑（实证踩坑）。
// ═════════════════════════════════════════════════════════════════════════════

// Ensure 创建：工位名规约 conv_state_layer_<x> / rstate_layer_<x>（§4.5 全局层号）；
// 创建即整体清零；conv/r 相互独立（各自 tensor、独立计数）
TEST(LinearStatePoolTest, EnsureCreatesZeroedPerKindTensors)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "host 无 NDK so：TensorManager::CreateTensor 不可用"
                        "（需真后端或 stub .so 旁 exe，见 PROJECT.md「host UT 编译」）";
    }
    LinearStatePool pool({"linear_attention"});
    const auto conv_desc = MakeDesc({2, 4, 8});
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, conv_desc).ok());
    auto conv = pool.ConvTensor(0);
    ASSERT_TRUE(conv);
    EXPECT_EQ(conv->GetTensorDesc().dims, (std::vector<int32_t>{2, 4, 8}));
    EXPECT_EQ(conv->GetTensorDesc().dataType, DataType::FLOAT16);
    EXPECT_EQ(conv->GetTensorDesc().tensorName, "conv_state_layer_0");
    EXPECT_EQ(conv->GetSize(), 2u * 4u * 8u * 2u); // fp16 字节
    // 创建即整体清零（图首次读须是干净状态）
    EXPECT_TRUE(AllZero(conv->GetData(), conv->GetSize()));
    EXPECT_EQ(pool.TensorCount(), 1u);
    // r 通道独立未创建
    EXPECT_FALSE(pool.RTensor(0));

    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::R, conv_desc).ok());
    auto r = pool.RTensor(0);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->GetTensorDesc().tensorName, "rstate_layer_0");
    EXPECT_NE(conv.get(), r.get());
    EXPECT_EQ(pool.TensorCount(), 2u);
}

// 双图一致性把关：二次 Ensure 同 desc → SUCCESS 且复用同一 tensor（prefill/decode
// 跨图共享）；dims/dtype 失配 → INVALID_ARGUMENT，原 tensor 不动（§5 D1）
TEST(LinearStatePoolTest, SecondEnsureReusesOnMatchRejectsOnMismatch)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "host 无 NDK so：TensorManager::CreateTensor 不可用"
                        "（需真后端或 stub .so 旁 exe，见 PROJECT.md「host UT 编译」）";
    }
    LinearStatePool pool({"linear_attention"});
    const auto ref = MakeDesc({2, 4, 8});
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, ref).ok());
    auto first = pool.ConvTensor(0);
    ASSERT_TRUE(first);

    // 完全一致 → 复用（同一句柄，计数不增）
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, ref).ok());
    EXPECT_EQ(pool.ConvTensor(0).get(), first.get());
    EXPECT_EQ(pool.TensorCount(), 1u);

    // dims 失配 → INVALID_ARGUMENT（decode 图状态形状与 prefill 不一致的报错点）
    TensorDesc d1 = MakeDesc({2, 4, 9});
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, d1).code, Status::INVALID_ARGUMENT);
    // dtype 失配 → 同口径
    TensorDesc d2 = MakeDesc({2, 4, 8}, DataType::FLOAT32);
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, d2).code, Status::INVALID_ARGUMENT);
    // 原 tensor 未被替换/改动
    auto after = pool.ConvTensor(0);
    ASSERT_TRUE(after);
    EXPECT_EQ(after.get(), first.get());
    EXPECT_EQ(after->GetTensorDesc().dims, (std::vector<int32_t>{2, 4, 8}));
    EXPECT_EQ(after->GetTensorDesc().dataType, DataType::FLOAT16);
}

// ResetLane 只清目标 lane 切片：batch 维 = dims[0]（§8 Q3），lane 步长 =
// GetSize()/dims[0]；其余 lane 字节保持原样（多请求共池不串扰）
TEST(LinearStatePoolTest, ResetLaneZeroesOnlyTargetSlice)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "host 无 NDK so：TensorManager::CreateTensor 不可用"
                        "（需真后端或 stub .so 旁 exe，见 PROJECT.md「host UT 编译」）";
    }
    LinearStatePool pool({"linear_attention"});
    // batch=3（dims[0]），每 lane 4 元素 × fp16 = 8 字节
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({3, 4})).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::R, MakeDesc({3, 4})).ok());
    auto conv = pool.ConvTensor(0);
    auto r = pool.RTensor(0);
    ASSERT_TRUE(conv && r);

    std::memset(conv->GetData(), 0xAA, conv->GetSize());
    std::memset(r->GetData(), 0xBB, r->GetSize());
    ASSERT_TRUE(pool.ResetLane(1).ok());

    // lane 步长按实现同式计算（GetSize()/dims[0]，后端若对齐 size 亦不破断言）
    for (const auto& t : {conv, r}) {
        const std::size_t lane_bytes = t->GetSize() / 3u;
        const uint8_t fill = (t.get() == conv.get()) ? 0xAA : 0xBB;
        const auto* base = static_cast<const uint8_t*>(t->GetData());
        EXPECT_TRUE(AllEqual(base + 0u * lane_bytes, lane_bytes, fill));
        EXPECT_TRUE(AllZero(base + 1u * lane_bytes, lane_bytes)); // 仅 lane1 清零
        EXPECT_TRUE(AllEqual(base + 2u * lane_bytes, lane_bytes, fill));
    }
}

// 多层池：ResetLane 清全层状态切片（层间独立 tensor，逐层清目标 lane）
TEST(LinearStatePoolTest, ResetLaneSweepsAllLinearLayers)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "host 无 NDK so：TensorManager::CreateTensor 不可用"
                        "（需真后端或 stub .so 旁 exe，见 PROJECT.md「host UT 编译」）";
    }
    LinearStatePool pool({"linear_attention", "full_attention", "linear_attention"});
    for (const int layer : {0, 2}) {
        ASSERT_TRUE(pool.EnsureStateTensor(layer, LinearStatePool::StateKind::Conv, MakeDesc({2, 4})).ok());
    }
    auto c0 = pool.ConvTensor(0);
    auto c2 = pool.ConvTensor(2);
    ASSERT_TRUE(c0 && c2);
    std::memset(c0->GetData(), 0xFF, c0->GetSize());
    std::memset(c2->GetData(), 0xFF, c2->GetSize());
    ASSERT_TRUE(pool.ResetLane(0).ok());
    // 两层各自的 lane0（前半，batch=2）均被清零 —— 全 0xFF 底上可见
    EXPECT_TRUE(AllZero(static_cast<uint8_t*>(c0->GetData()), c0->GetSize() / 2u));
    EXPECT_TRUE(AllZero(static_cast<uint8_t*>(c2->GetData()), c2->GetSize() / 2u));
}

// slot 越界（≥ dims[0]）/ 负值 → WARN 跳过不动数据，仍 SUCCESS（防御不炸）
TEST(LinearStatePoolTest, ResetLaneOutOfRangeSlotDefensivelySkipped)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "host 无 NDK so：TensorManager::CreateTensor 不可用"
                        "（需真后端或 stub .so 旁 exe，见 PROJECT.md「host UT 编译」）";
    }
    LinearStatePool pool({"linear_attention"});
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({3, 4})).ok());
    auto conv = pool.ConvTensor(0);
    ASSERT_TRUE(conv);
    std::memset(conv->GetData(), 0xCC, conv->GetSize());

    EXPECT_TRUE(pool.ResetLane(3).ok()); // == dims[0] 边界
    EXPECT_TRUE(pool.ResetLane(99).ok());
    EXPECT_TRUE(pool.ResetLane(-1).ok());
    EXPECT_TRUE(AllEqual(conv->GetData(), conv->GetSize(), 0xCC)); // 数据原样
}

TEST(LinearStatePoolTest, QsaPleAndNamedStateApisAndReset)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "TensorManager::CreateTensor unavailable";
    }
    LinearStatePool pool({"linear_attention", "full_attention"});
    EXPECT_EQ(pool.NumFullLayers(), 1);
    EXPECT_EQ(pool.FullLayerIds(), (std::vector<int>{1}));
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::QsaTail, MakeDesc({4, 8})).code,
              Status::INVALID_ARGUMENT);
    EXPECT_EQ(pool.EnsureNamedStateTensor("", MakeDesc({2, 4})).code, Status::INVALID_ARGUMENT);
    EXPECT_EQ(pool.EnsurePleHistoryTensor(MakeDesc({})).code, Status::INVALID_ARGUMENT);

    ASSERT_TRUE(pool.EnsureStateTensor(1, LinearStatePool::StateKind::QsaScale, MakeDesc({2, 8})).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(1, LinearStatePool::StateKind::QsaIndex, MakeDesc({4, 8})).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(1, LinearStatePool::StateKind::QsaTail, MakeDesc({4, 8})).ok());
    ASSERT_TRUE(pool.EnsurePleHistoryTensor(MakeDesc({9, 8})).ok());
    ASSERT_TRUE(pool.EnsureNamedStateTensor("extra_b", MakeDesc({2, 4})).ok());
    ASSERT_TRUE(pool.EnsureNamedStateTensor("extra_a", MakeDesc({2, 4})).ok());
    EXPECT_EQ(pool.EnsurePleHistoryTensor(MakeDesc({9, 16})).code, Status::INVALID_ARGUMENT);
    EXPECT_EQ(pool.EnsureNamedStateTensor("extra_a", MakeDesc({2, 8})).code, Status::INVALID_ARGUMENT);
    EXPECT_EQ(pool.AllNamedStateTensors().size(), 2u);

    auto qtail = pool.QsaTensor(1, LinearStatePool::StateKind::QsaTail);
    auto ple = pool.PleHistoryTensor();
    auto extra = pool.NamedStateTensor("extra_a");
    ASSERT_TRUE(qtail && ple && extra);
    for (const auto& t : {qtail, ple, extra}) {
        std::memset(t->GetData(), 0x5A, t->GetSize());
        t->SetCacheStatus(4u);
    }
    ASSERT_TRUE(pool.ResetLane(0).ok());
    for (const auto& t : {qtail, ple, extra}) {
        EXPECT_TRUE(AllZero(t->GetData(), t->GetSize()));
        EXPECT_EQ(t->GetCacheStatus(), 0u);
    }
}

TEST(LinearStatePoolTest, StateSnapshotRoundTripAndRStateDtypeGuard)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "TensorManager::CreateTensor unavailable";
    }
    LinearStatePool pool({"linear_attention", "full_attention"});
    EXPECT_EQ(pool.SnapshotBytes(), 0u);
    uint8_t dummy = 0;
    EXPECT_EQ(pool.SaveSnapshot(&dummy, 1u).code, Status::INVALID_STATE);

    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({1, 4})).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::R, MakeDesc({1, 4}, DataType::FLOAT32)).ok());
    auto r_fp32 = pool.RTensor(0);
    ASSERT_TRUE(r_fp32);
    EXPECT_EQ(pool.EnsureStateTensor(0, LinearStatePool::StateKind::R, MakeDesc({1, 4}, DataType::FLOAT16)).code,
              Status::INVALID_ARGUMENT);
    ASSERT_TRUE(pool.EnsureStateTensor(1, LinearStatePool::StateKind::QsaTail, MakeDesc({4, 4})).ok());
    ASSERT_TRUE(pool.EnsurePleHistoryTensor(MakeDesc({9, 4})).ok());
    ASSERT_TRUE(pool.EnsureNamedStateTensor("z_state", MakeDesc({1, 4})).ok());

    const std::array<float, 4> init_vals = {1.5f, -2.25f, 0.5f, 3.0f};
    std::memcpy(r_fp32->GetData(), init_vals.data(), sizeof(init_vals));

    auto conv = pool.ConvTensor(0);
    auto qtail = pool.QsaTensor(1, LinearStatePool::StateKind::QsaTail);
    auto ple = pool.PleHistoryTensor();
    auto named = pool.NamedStateTensor("z_state");
    std::memset(conv->GetData(), 0x21, conv->GetSize());
    std::memset(qtail->GetData(), 0x32, qtail->GetSize());
    std::memset(ple->GetData(), 0x43, ple->GetSize());
    std::memset(named->GetData(), 0x54, named->GetSize());

    const std::size_t snap_bytes = pool.SnapshotBytes();
    EXPECT_EQ(snap_bytes, conv->GetSize() + r_fp32->GetSize() + qtail->GetSize() + ple->GetSize() + named->GetSize());
    std::vector<uint8_t> snap(snap_bytes);
    EXPECT_EQ(pool.SaveSnapshot(nullptr, snap_bytes).code, Status::INVALID_ARGUMENT);
    EXPECT_EQ(pool.SaveSnapshot(snap.data(), snap_bytes - 1u).code, Status::INVALID_ARGUMENT);
    ASSERT_TRUE(pool.SaveSnapshot(snap.data(), snap.size()).ok());

    for (const auto& t : {conv, r_fp32, qtail, ple, named}) {
        std::memset(t->GetData(), 0xEE, t->GetSize());
        t->SetCacheStatus(4u);
    }
    EXPECT_EQ(pool.RestoreSnapshot(nullptr, snap_bytes).code, Status::INVALID_ARGUMENT);
    ASSERT_TRUE(pool.RestoreSnapshot(snap.data(), snap.size()).ok());
    EXPECT_TRUE(AllEqual(conv->GetData(), conv->GetSize(), 0x21));
    EXPECT_TRUE(AllEqual(qtail->GetData(), qtail->GetSize(), 0x32));
    EXPECT_TRUE(AllEqual(ple->GetData(), ple->GetSize(), 0x43));
    EXPECT_TRUE(AllEqual(named->GetData(), named->GetSize(), 0x54));
    for (const auto& t : {conv, r_fp32, qtail, ple, named}) {
        EXPECT_EQ(t->GetCacheStatus(), 0u);
    }
    for (std::size_t i = 0; i < init_vals.size(); ++i) {
        EXPECT_FLOAT_EQ(static_cast<const float*>(r_fp32->GetData())[i], init_vals[i]);
    }
}

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value) : name_(name)
    {
        if (const char* prev = std::getenv(name); prev != nullptr) {
            had_prev_ = true;
            prev_ = prev;
        }
        Set(value);
    }
    ~ScopedEnvVar() { Set(had_prev_ ? prev_.c_str() : nullptr); }
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
    ScopedEnvVar(ScopedEnvVar&&) noexcept = delete;
    ScopedEnvVar& operator=(ScopedEnvVar&&) noexcept = delete;

private:
    void Set(const char* value) noexcept
    {
#if defined(_WIN32)
        _putenv_s(name_.c_str(), value != nullptr ? value : "");
#else
        if (value != nullptr) {
            static_cast<void>(::setenv(name_.c_str(), value, 1));
        } else {
            static_cast<void>(::unsetenv(name_.c_str()));
        }
#endif
    }

    std::string name_;
    std::string prev_;
    bool had_prev_ = false;
};

TEST(StateCheckpointStoreTest, RamLimitSpillReloadTamperRejectionAndPurge)
{
    ScopedEnvVar keep_pinned("CANN_LM_CKPT_SPILL_PINNED", "0");
    CheckpointStoreConfig cfg;
    cfg.checkpoint_bytes = 64u;
    cfg.max_ram_turn_anchors = 1u;
    cfg.mem_available_watermark_bytes = 1024u;
    cfg.mem_available_provider = []() -> uint64_t { return 1024ULL * 1024ULL; };
    StateCheckpointStore store(cfg);

    const std::vector<TokenId> tokens = {10, 20, 30, 40, 50, 60};
    const std::vector<uint8_t> p2(64u, 0x11), p4(64u, 0x22), p6(64u, 0x33);
    const BlockKey k2 = HashTokenSpan(BlockKey{}, tokens.data(), 2u);
    const BlockKey k4 = HashTokenSpan(BlockKey{}, tokens.data(), 4u);
    const BlockKey k6 = HashTokenSpan(BlockKey{}, tokens.data(), 6u);
    EXPECT_NE(k2, k4);
    EXPECT_EQ(store.SaveCheckpoint(1u, 2u, k2, {p2.data(), 32u}), 0u);

    const uint64_t id_pin = store.SaveCheckpoint(1u, 2u, k2, {p2.data(), p2.size()}, /*pinned_anchor=*/true);
    const uint64_t id_t1 = store.SaveCheckpoint(1u, 4u, k4, {p4.data(), p4.size()}, /*pinned_anchor=*/false);
    const uint64_t id_t2 = store.SaveCheckpoint(1u, 6u, k6, {p6.data(), p6.size()}, /*pinned_anchor=*/false);
    ASSERT_NE(id_pin, 0u);
    ASSERT_NE(id_t1, 0u);
    ASSERT_NE(id_t2, 0u);

    const auto d_pin = store.Describe(id_pin);
    const auto d_t1 = store.Describe(id_t1);
    const auto d_t2 = store.Describe(id_t2);
    ASSERT_TRUE(d_pin && d_t1 && d_t2);
    EXPECT_TRUE(d_pin->in_ram);
    EXPECT_FALSE(d_t1->in_ram);
    EXPECT_TRUE(d_t1->spilled_to_disk);
    EXPECT_TRUE(d_t2->in_ram);
    EXPECT_GE(store.Stats().spill_count, 1u);

    const auto best = store.FindBestCheckpoint(1u, tokens, 5u);
    ASSERT_TRUE(best.has_value());
    EXPECT_EQ(best->checkpoint_id, id_t1);
    EXPECT_EQ(best->token_pos, 4u);

    std::vector<uint8_t> loaded(64u, 0);
    ASSERT_TRUE(store.LoadCheckpoint(id_t1, loaded.data(), loaded.size()));
    EXPECT_EQ(loaded, p4);
    EXPECT_GE(store.Stats().reload_count, 1u);

    // Force id_t1 back to disk, tamper with one byte, verify checksum rejection.
    const uint64_t id_t3 = store.SaveCheckpoint(2u, 2u, k2, {p2.data(), p2.size()}, false);
    ASSERT_NE(id_t3, 0u);
    const auto d_t2_after = store.Describe(id_t2);
    ASSERT_TRUE(d_t2_after && d_t2_after->spilled_to_disk && !d_t2_after->spill_path.empty());
    {
        std::fstream f(d_t2_after->spill_path, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(0);
        f.write(&b, 1);
    }
    EXPECT_FALSE(store.LoadCheckpoint(id_t2, loaded.data(), loaded.size()));

    const std::string spill_file = d_t2_after->spill_path;
    store.RemoveContextCheckpoints(1u);
    EXPECT_FALSE(store.Describe(id_pin).has_value());
    EXPECT_FALSE(store.Describe(id_t1).has_value());
    EXPECT_FALSE(store.Describe(id_t2).has_value());
    EXPECT_FALSE(std::filesystem::exists(spill_file));
    EXPECT_TRUE(store.Describe(id_t3).has_value());
}

TEST(StateCheckpointStoreTest, MoveSaveLazyChecksumAndTamperCheckOnReload)
{
    CheckpointStoreConfig cfg;
    cfg.checkpoint_bytes = 32u;
    cfg.max_ram_turn_anchors = 0u; // force immediate spill for unpinned
    cfg.mem_available_watermark_bytes = 1024u;
    cfg.mem_available_provider = []() -> uint64_t { return 1024ULL * 1024ULL; };
    StateCheckpointStore store(cfg);

    const std::vector<TokenId> tokens = {7, 8, 9, 10};
    const BlockKey k4 = HashTokenSpan(BlockKey{}, tokens.data(), 4u);
    std::vector<uint8_t> payload(32u, 0xAB);
    const std::vector<uint8_t> expected = payload;
    const uint64_t id = store.SaveCheckpoint(1u, 4u, k4, std::move(payload), /*pinned_anchor=*/false);
    ASSERT_NE(id, 0u);
    const auto desc = store.Describe(id);
    ASSERT_TRUE(desc && !desc->in_ram && desc->spilled_to_disk);

    std::vector<uint8_t> out(32u, 0);
    ASSERT_TRUE(store.LoadCheckpoint(id, out.data(), out.size()));
    EXPECT_EQ(out, expected);
}

TEST(StateCheckpointStoreTest, OverlappedPromptSpillMaintainsReloadAndTeardown)
{
    ScopedEnvVar spill("CANN_LM_CKPT_SPILL_PINNED", "1");
    CheckpointStoreConfig cfg;
    cfg.max_ram_turn_anchors = 0u;
    cfg.checkpoint_bytes = 65537u;
    StateCheckpointStore store(cfg);
    const std::vector<TokenId> tokens = {7, 8, 9};
    const BlockKey key = HashTokenSpan(BlockKey{}, tokens.data(), tokens.size());
    const std::vector<uint8_t> expected(cfg.checkpoint_bytes, 0xA5);
    auto save = [&] { return store.SaveCheckpoint(1u, 3u, key, std::vector<uint8_t>(expected), true, true); };
    const auto id = save();
    ASSERT_NE(id, 0u);
    std::vector<uint8_t> result(expected.size());
    ASSERT_TRUE(store.LoadCheckpoint(id, result.data(), result.size()));
    EXPECT_EQ(result, expected);
    store.WaitForPromptSpill();
    const auto desc = store.Describe(id);
    ASSERT_TRUE(desc && desc->spilled_to_disk && !desc->in_ram);
    ASSERT_TRUE(store.LoadCheckpoint(id, result.data(), result.size()));
    EXPECT_EQ(result, expected);
    {
        std::ofstream corrupt(desc->spill_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(corrupt.good());
        corrupt.write(reinterpret_cast<const char*>(result.data()), result.size() - 1);
        corrupt.put('x');
    }
    EXPECT_FALSE(store.LoadCheckpoint(id, result.data(), result.size()));
    ASSERT_NE(save(), 0u);
    store.RemoveContextCheckpoints(1u);
    store.WaitForPromptSpill();
    EXPECT_EQ(store.Stats().total_checkpoints, 0u);
    EXPECT_FALSE(std::filesystem::exists(desc->spill_path));
    ASSERT_NE(save(), 0u); // Destruction must drain an outstanding write.
}

TEST(LinearStatePoolTest, SaveSnapshotHandlesNopCacheStatusWithoutCorruptingData)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "TensorManager::CreateTensor unavailable";
    }
    LinearStatePool pool({"linear_attention", "full_attention"});
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({1, 4, 8, 4})).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(0, LinearStatePool::StateKind::R, MakeDesc({4, 2, 4}, DataType::FLOAT32)).ok());
    ASSERT_TRUE(pool.EnsureStateTensor(1, LinearStatePool::StateKind::QsaTail, MakeDesc({4, 4})).ok());
    ASSERT_TRUE(pool.EnsurePleHistoryTensor(MakeDesc({9, 4})).ok());

    auto conv = pool.ConvTensor(0);
    auto r = pool.RTensor(0);
    auto qtail = pool.QsaTensor(1, LinearStatePool::StateKind::QsaTail);
    auto ple = pool.PleHistoryTensor();
    std::memset(conv->GetData(), 0x2A, conv->GetSize());
    std::memset(r->GetData(), 0x3B, r->GetSize());
    std::memset(qtail->GetData(), 0x4C, qtail->GetSize());
    std::memset(ple->GetData(), 0x5D, ple->GetSize());
    for (const auto& t : {conv, r, qtail, ple}) {
        t->SetCacheStatus(4u);
    }

    const std::size_t snap_bytes = pool.SnapshotBytes(/*committed_only=*/true);
    std::vector<uint8_t> snap(snap_bytes, 0);
    ASSERT_TRUE(pool.SaveSnapshot(snap.data(), snap.size(), /*committed_only=*/true).ok());
    // SaveSnapshot is read-only and leaves NOP(4) status intact while reading coherent data.
    for (const auto& t : {conv, r, qtail, ple}) {
        EXPECT_EQ(t->GetCacheStatus(), 4u);
        std::memset(t->GetData(), 0xFF, t->GetSize());
    }

    ASSERT_TRUE(pool.RestoreSnapshot(snap.data(), snap.size(), /*committed_only=*/true).ok());
    EXPECT_TRUE(AllEqual(conv->GetData(), conv->GetSize(), 0x2A));
    EXPECT_TRUE(AllEqual(r->GetData(), r->GetSize() / 4u, 0x3B));
    EXPECT_TRUE(AllEqual(qtail->GetData(), qtail->GetSize(), 0x4C));
    EXPECT_TRUE(AllEqual(ple->GetData(), ple->GetSize(), 0x5D));
    for (const auto& t : {conv, r, qtail, ple}) {
        EXPECT_EQ(t->GetCacheStatus(), 0u);
    }
}

TEST(LinearStatePoolTest, ShareQsaAndPleFromReusesUnderlyingTensors)
{
    if (!TensorCreateAvailable()) {
        GTEST_SKIP() << "TensorManager::CreateTensor unavailable";
    }
    const std::vector<std::string> layers = {"linear_attention", "full_attention"};
    LinearStatePool src(layers);
    ASSERT_TRUE(src.EnsureStateTensor(0, LinearStatePool::StateKind::Conv, MakeDesc({1, 4, 8, 4})).ok());
    ASSERT_TRUE(src.EnsureStateTensor(0, LinearStatePool::StateKind::R, MakeDesc({4, 2, 4}, DataType::FLOAT32)).ok());
    ASSERT_TRUE(src.EnsureStateTensor(1, LinearStatePool::StateKind::QsaScale, MakeDesc({4, 4})).ok());
    ASSERT_TRUE(src.EnsureStateTensor(1, LinearStatePool::StateKind::QsaIndex, MakeDesc({4, 4})).ok());
    ASSERT_TRUE(src.EnsureStateTensor(1, LinearStatePool::StateKind::QsaTail, MakeDesc({4, 4})).ok());
    ASSERT_TRUE(src.EnsurePleHistoryTensor(MakeDesc({9, 4})).ok());

    LinearStatePool dst(layers);
    dst.ShareQsaAndPleFrom(src);

    EXPECT_EQ(dst.QsaTensor(1, LinearStatePool::StateKind::QsaScale),
              src.QsaTensor(1, LinearStatePool::StateKind::QsaScale));
    EXPECT_EQ(dst.QsaTensor(1, LinearStatePool::StateKind::QsaIndex),
              src.QsaTensor(1, LinearStatePool::StateKind::QsaIndex));
    EXPECT_EQ(dst.QsaTensor(1, LinearStatePool::StateKind::QsaTail),
              src.QsaTensor(1, LinearStatePool::StateKind::QsaTail));
    EXPECT_EQ(dst.PleHistoryTensor(), src.PleHistoryTensor());
    EXPECT_EQ(dst.ConvTensor(0), nullptr);
    EXPECT_EQ(dst.RTensor(0), nullptr);

    ASSERT_TRUE(dst.EnsureStateTensor(1, LinearStatePool::StateKind::QsaScale, MakeDesc({4, 4})).ok());
    ASSERT_TRUE(dst.EnsurePleHistoryTensor(MakeDesc({9, 4})).ok());
    EXPECT_EQ(dst.QsaTensor(1, LinearStatePool::StateKind::QsaScale),
              src.QsaTensor(1, LinearStatePool::StateKind::QsaScale));
    EXPECT_EQ(dst.PleHistoryTensor(), src.PleHistoryTensor());
}

TEST(StateCheckpointStoreTest, EnvOverridesSpillPinnedAndLinearCheckpointLimits)
{
    {
        // Verify Wave-A defaults: 0 RAM anchors, 6144 MiB watermark, pinned anchors spill by default.
        ScopedEnvVar clr1("CANN_LM_CKPT_MAX_RAM_ANCHORS", "");
        ScopedEnvVar clr2("CANN_LM_CKPT_MEM_WATERMARK_MB", "");
        ScopedEnvVar clr3("CANN_LM_CKPT_SPILL_PINNED", "");
        CheckpointStoreConfig def_cfg = StateCheckpointStore::ConfigFromEnv();
        EXPECT_EQ(def_cfg.max_ram_turn_anchors, 0u);
        EXPECT_EQ(def_cfg.mem_available_watermark_bytes, uint64_t{6144} * 1024ULL * 1024ULL);
        def_cfg.checkpoint_bytes = 32u;
        def_cfg.mem_available_provider = []() -> uint64_t { return uint64_t{16384} * 1024ULL * 1024ULL; };
        StateCheckpointStore def_store(def_cfg);
        std::vector<uint8_t> dp(32u, 0x5Au);
        const std::vector<TokenId> dt = {1, 2};
        const uint64_t id_p = def_store.SaveCheckpoint(1u, 2u, HashTokenSpan(BlockKey{}, dt.data(), dt.size()),
                                                       CheckpointBufferView{dp.data(), dp.size()},
                                                       /*pinned_anchor=*/true);
        ASSERT_NE(id_p, 0u);
        const auto desc_p = def_store.Describe(id_p);
        ASSERT_TRUE(desc_p && !desc_p->in_ram && desc_p->spilled_to_disk);
    }
    {
        ScopedEnvVar e1("CANN_LM_CKPT_MAX_RAM_ANCHORS", "1");
        ScopedEnvVar e2("CANN_LM_CKPT_MEM_WATERMARK_MB", "4096");
        ScopedEnvVar e3("CANN_LM_CKPT_SPILL_PINNED", "1");

        CheckpointStoreConfig cfg = StateCheckpointStore::ConfigFromEnv();
        EXPECT_EQ(cfg.max_ram_turn_anchors, 1u);
        EXPECT_EQ(cfg.mem_available_watermark_bytes, uint64_t{4096} * 1024ULL * 1024ULL);

        cfg.checkpoint_bytes = 64u;
        cfg.mem_available_provider = []() -> uint64_t { return uint64_t{8192} * 1024ULL * 1024ULL; };
        StateCheckpointStore store(cfg);
        std::vector<uint8_t> d1(64u, 0x11);
        std::vector<uint8_t> d2(64u, 0x22);
        const std::vector<TokenId> t1 = {1, 2};
        const std::vector<TokenId> t2 = {1, 2, 3, 4};
        const uint64_t id1 = store.SaveCheckpoint(1, 2, HashTokenSpan(BlockKey{}, t1.data(), t1.size()),
                                                  CheckpointBufferView{d1.data(), d1.size()}, /*pinned_anchor=*/true);
        const uint64_t id2 = store.SaveCheckpoint(1, 4, HashTokenSpan(BlockKey{}, t2.data(), t2.size()),
                                                  CheckpointBufferView{d2.data(), d2.size()}, /*pinned_anchor=*/true);
        ASSERT_NE(id1, 0u);
        ASSERT_NE(id2, 0u);
        const auto st = store.Stats();
        EXPECT_EQ(st.ram_checkpoints, 1u);
        EXPECT_EQ(st.disk_spilled_checkpoints, 1u);

        std::vector<uint8_t> out(64u, 0);
        ASSERT_TRUE(store.LoadCheckpoint(id1, out.data(), out.size()));
        EXPECT_EQ(out, d1);
    }
    {
        ScopedEnvVar b1("CANN_LM_LINEAR_CKPT_BUDGET_MB", "80");
        ScopedEnvVar p1("CANN_LM_LINEAR_CKPT_POINTS", "2");
        EXPECT_EQ(LinearCheckpoints::ByteBudgetBytes(), size_t{80} * 1024u * 1024u);
        EXPECT_EQ(LinearCheckpoints::PointCapacity(), 2u);
    }
}

} // namespace

TEST(StateCheckpointStoreTest, UnwritableSpillDirBoundsRamAndLeavesNoOrphanFiles)
{
    namespace fs = std::filesystem;
    const fs::path blocker = fs::temp_directory_path() / "cann_lm_unwritable_spill_blocker.tmp";
    {
        std::ofstream out(blocker, std::ios::binary | std::ios::trunc);
        out << "block";
    }
    CheckpointStoreConfig cfg;
    cfg.checkpoint_bytes = 64u;
    cfg.max_ram_turn_anchors = 0u;
    cfg.max_total_entries = 4u;
    cfg.spill_dir = blocker; // regular file: create_directories/open must fail
    StateCheckpointStore store(cfg);
    std::vector<uint8_t> payload(64u, 0x3Cu);
    for (uint32_t i = 0; i < 10u; ++i) {
        const std::vector<TokenId> toks = {static_cast<TokenId>(i + 1u)};
        const uint64_t id = store.SaveCheckpoint(1u, i + 1u, HashTokenSpan(BlockKey{}, toks.data(), toks.size()),
                                                 CheckpointBufferView{payload.data(), payload.size()},
                                                 /*pinned_anchor=*/false);
        EXPECT_NE(id, 0u);
    }
    const auto st = store.Stats();
    EXPECT_LE(st.total_checkpoints, 4u);
    EXPECT_EQ(st.disk_spilled_checkpoints, 0u);
    EXPECT_EQ(st.spill_count, 0u);
    std::error_code ec;
    fs::remove(blocker, ec);
}

} // namespace cann_local_lm::engine
