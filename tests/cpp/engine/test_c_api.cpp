// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/c/c_api.h"

#include <gtest/gtest.h>

#include <array>

namespace {

TEST(CApiTest, SpeculativeCreateRejectsInvalidConfiguration)
{
    CANN_LMEngine_ModelArtifact artifact{};
    CANN_LMEngine_SpeculativeArtifact speculative{};
    speculative.enabled = true;
    CANN_LMEngine_Executor* executor = nullptr;
    EXPECT_EQ(CANN_LMEngine_ExecutorCreateWithSpeculative(&artifact, nullptr, &speculative, &executor),
              CANN_LM_ENGINE_INVALID_ARGUMENT);
    EXPECT_EQ(executor, nullptr);
    speculative.verify_len = 8;
    EXPECT_EQ(CANN_LMEngine_ExecutorCreateWithSpeculative(&artifact, nullptr, &speculative, &executor),
              CANN_LM_ENGINE_INVALID_ARGUMENT);
    EXPECT_EQ(executor, nullptr);
    EXPECT_EQ(CANN_LMEngine_ExecutorCreateWithSpeculative(nullptr, nullptr, nullptr, &executor),
              CANN_LM_ENGINE_INVALID_ARGUMENT);
}

// 无模型部署形态构件（2026-09-22 契约第 2 点——双图位全空分支）：三路径 NULL +
// 全空 buffer = 图位未配置 → 构造跳过模型加载，ExecutorCreate SUCCESS、
// 生命周期 API 可用（推理报 not-ready）。与 c_api_smoke.c 第 3 节 empty_artifact
// 同口径。原此处为 dummy.* 假路径内联构件，严格加载门控下 create 必失败，故清空
// （生命周期 TC 断言语义全部保持不变）。
CANN_LMEngine_ModelArtifact MakeEmptyArtifact()
{
    CANN_LMEngine_ModelArtifact a{nullptr, {nullptr, 0}, nullptr, {nullptr, 0},
                                  nullptr, nullptr,      nullptr, {nullptr, 0}};
    return a;
}

TEST(CApiTest, ContextCancelReturnsNotFoundForNonexistentContext)
{
    CANN_LMEngine_ModelArtifact p = MakeEmptyArtifact();
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    ASSERT_EQ(CANN_LMEngine_ExecutorCreate(&p, &opts, &exec), CANN_LM_ENGINE_SUCCESS);

    auto s = CANN_LMEngine_ContextCancel(exec, 999);
    EXPECT_EQ(s, CANN_LM_ENGINE_NOT_FOUND);

    auto ds = CANN_LMEngine_ContextDestroy(exec, 999);
    EXPECT_EQ(ds, CANN_LM_ENGINE_SUCCESS);

    CANN_LMEngine_ExecutorDestroy(exec);
}

TEST(CApiTest, NullExecutorReturnsInvalidArgument)
{
    CANN_LMEngine_ContextId id;
    EXPECT_EQ(CANN_LMEngine_ContextCreate(nullptr, &id), CANN_LM_ENGINE_INVALID_ARGUMENT);
    EXPECT_EQ(CANN_LMEngine_ContextCancel(nullptr, 0), CANN_LM_ENGINE_INVALID_ARGUMENT);
    EXPECT_EQ(CANN_LMEngine_ContextDestroy(nullptr, 0), CANN_LM_ENGINE_INVALID_ARGUMENT);
    EXPECT_EQ(CANN_LMEngine_ExecutorSetContext(nullptr, 0), CANN_LM_ENGINE_INVALID_ARGUMENT);
}

TEST(CApiTest, RequestIsDoneReturnsFalseForNull) { EXPECT_EQ(CANN_LMEngine_RequestIsDone(nullptr), 0); }

TEST(CApiTest, RequestCancelReturnsSuccessForNull)
{
    EXPECT_EQ(CANN_LMEngine_RequestCancel(nullptr), CANN_LM_ENGINE_SUCCESS);
}

TEST(CApiTest, RequestGetStatusReturnsQueuedForNull)
{
    EXPECT_EQ(CANN_LMEngine_RequestGetStatus(nullptr), CANN_LM_ENGINE_REQUEST_QUEUED);
}

TEST(CApiTest, GenerateOnNonexistentContextReturnsNotFound)
{
    CANN_LMEngine_ModelArtifact p = MakeEmptyArtifact();
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    ASSERT_EQ(CANN_LMEngine_ExecutorCreate(&p, &opts, &exec), CANN_LM_ENGINE_SUCCESS);

    // ADR-0002 S2：无活动 Context → INVALID_STATE（非 NOT_FOUND）
    CANN_LMEngine_Result result{};
    auto s = CANN_LMEngine_ExecutorGenerate(exec, "hello", nullptr, nullptr, &result);
    EXPECT_EQ(s, CANN_LM_ENGINE_INVALID_STATE);

    CANN_LMEngine_ExecutorDestroy(exec);
}

TEST(CApiTest, ContextCreateSucceeds)
{
    CANN_LMEngine_ModelArtifact p = MakeEmptyArtifact();
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    ASSERT_EQ(CANN_LMEngine_ExecutorCreate(&p, &opts, &exec), CANN_LM_ENGINE_SUCCESS);

    CANN_LMEngine_ContextId id = 0;
    auto s = CANN_LMEngine_ContextCreate(exec, &id);
    EXPECT_EQ(s, CANN_LM_ENGINE_SUCCESS);
    EXPECT_NE(id, 0u);

    CANN_LMEngine_ExecutorDestroy(exec);
}

TEST(CApiTest, ContextCancelSucceedsOnCreatedContext)
{
    CANN_LMEngine_ModelArtifact p = MakeEmptyArtifact();
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    ASSERT_EQ(CANN_LMEngine_ExecutorCreate(&p, &opts, &exec), CANN_LM_ENGINE_SUCCESS);

    CANN_LMEngine_ContextId id = 0;
    ASSERT_EQ(CANN_LMEngine_ContextCreate(exec, &id), CANN_LM_ENGINE_SUCCESS);
    auto s = CANN_LMEngine_ContextCancel(exec, id);
    EXPECT_EQ(s, CANN_LM_ENGINE_SUCCESS);

    CANN_LMEngine_ExecutorDestroy(exec);
}

TEST(CApiTest, GenerateReturnsFailureOnCreatedContextStubEra)
{
    // 活动 Context 就绪但 tokenizer 为 stub → Generate 非成功（S2 已过门）
    CANN_LMEngine_ModelArtifact p = MakeEmptyArtifact();
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    ASSERT_EQ(CANN_LMEngine_ExecutorCreate(&p, &opts, &exec), CANN_LM_ENGINE_SUCCESS);

    CANN_LMEngine_ContextId id = 0;
    ASSERT_EQ(CANN_LMEngine_ContextCreate(exec, &id), CANN_LM_ENGINE_SUCCESS);
    // ADR-0002：SetContext 后 Generate 归属活动 Context
    ASSERT_EQ(CANN_LMEngine_ExecutorSetContext(exec, 999),
              CANN_LM_ENGINE_NOT_FOUND); // S3 未注册
    ASSERT_EQ(CANN_LMEngine_ExecutorSetContext(exec, id),
              CANN_LM_ENGINE_SUCCESS); // 激活
    ASSERT_EQ(CANN_LMEngine_ExecutorSetContext(exec, id),
              CANN_LM_ENGINE_SUCCESS); // S5 幂等

    CANN_LMEngine_SamplingParams params{};
    CANN_LMEngine_Result result{};
    auto s = CANN_LMEngine_ExecutorGenerate(exec, "hello", &params, nullptr, &result);
    EXPECT_NE(s, CANN_LM_ENGINE_SUCCESS);
    EXPECT_NE(s, CANN_LM_ENGINE_INVALID_STATE); // 不是 S2，是 stub encode 失败
    CANN_LMEngine_ResultDestroy(&result);

    // S6：销毁活动 Context（无在飞）→ SUCCESS；此后 Generate 回 S2 拒绝
    ASSERT_EQ(CANN_LMEngine_ContextDestroy(exec, id), CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(CANN_LMEngine_ExecutorGenerate(exec, "hello", &params, nullptr, &result), CANN_LM_ENGINE_INVALID_STATE);

    CANN_LMEngine_ExecutorDestroy(exec);
}

// ═══════════════════════════════════════════════════════════════════════════
// UT-TC-CAPI-FB-* : 合并后单入口 buffer 态覆盖（NEW-12..NEW-16 收敛为 artifact/out
// 防御；2026-09-22 增补 TC_104 严格加载门控契约面）
// 关联 docs/ut/SPEC.md §4.3 / docs/ut/DESIGN.md §9
// ═══════════════════════════════════════════════════════════════════════════

namespace {
// buffer 态构件：omc/meta buffer 字段在位但零长度（size=0 = 未提供，C-02 双态）
// → 无模型形态：create SUCCESS、生命周期 API 可用。2026-09-22 严格加载门控下
// 非空 omc buffer 必经严格加载，buffer 态构造成功路径改由零长度承载；
// 双权重路径同步清空（weight 单独非空不触发门控，但与 c_api_smoke.c
// empty_artifact 口径保持一致）。严格加载失败面由 MakeMissingModelArtifact 承载。
CANN_LMEngine_ModelArtifact MakeDummyArtifact()
{
    static char buf[8] = {0};
    CANN_LMEngine_Buffer b{buf, 0}; // 零长度 buffer：data 在位、size=0 → 未提供
    CANN_LMEngine_ModelArtifact ma{nullptr, b, nullptr, b, nullptr, nullptr, nullptr, b};
    return ma;
}

// 非空伪 omc buffer（零填充非法图内容）：图位已配置 ⇒ 2026-09-22 严格加载 →
// ModelExecutor::Load 失败 → 构造内终止初始化并卸载双执行器 → ExecutorCreate
// 返回失败码、*out 保持 NULL（不交出半初始化实例）。
// buffer 态镜像 c_api_smoke.c 第 2 节 missing_artifact。
CANN_LMEngine_ModelArtifact MakeMissingModelArtifact()
{
    static char buf[8] = {0};
    CANN_LMEngine_Buffer fake{buf, sizeof(buf)};
    CANN_LMEngine_ModelArtifact ma{nullptr, fake, nullptr, fake, nullptr, nullptr, nullptr, {nullptr, 0}};
    return ma;
}
} // namespace

// UT-TC-CAPI-FB-001 (NEW-12): buffer 态构件（零长度 buffer = 未提供 → 无模型形态）
// 经单入口构造成功（与 path 态空构件同行为）
TEST(CApiTest, CreateFromBufferSucceedsStubEra_TC001)
{
    CANN_LMEngine_ModelArtifact ma = MakeDummyArtifact();
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    auto s = CANN_LMEngine_ExecutorCreate(&ma, &opts, &exec);
    EXPECT_EQ(s, CANN_LM_ENGINE_SUCCESS);
    EXPECT_NE(exec, nullptr);
    CANN_LMEngine_ExecutorDestroy(exec);
}

// UT-TC-CAPI-FB-006 (2026-09-22 严格加载门控): 非空伪 omc buffer → 图位已配置 ⇒
// 严格加载 → Load 失败 → 构造中止初始化并卸载 → create 返回失败码且 *out 保持
// NULL（不交出半初始化实例）。与 C++ 侧 ut_engine_executor 的
// LoadFailureAbortsInitAndReports 分层覆盖（C ABI 不交出面在其上）。
TEST(CApiTest, CreateFromInvalidBufferAbortsInit_TC104)
{
    CANN_LMEngine_ModelArtifact ma = MakeMissingModelArtifact();
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    auto s = CANN_LMEngine_ExecutorCreate(&ma, &opts, &exec);
    EXPECT_NE(s, CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(exec, nullptr); // 失败不交出：*out 保持 NULL
}

// UT-TC-CAPI-FB-002/003 (NEW-13/14 收敛): artifact=nullptr → INVALID_ARGUMENT
TEST(CApiTest, CreateNullArtifactReturnsInvalidArgument_TC101)
{
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    auto s = CANN_LMEngine_ExecutorCreate(nullptr, &opts, &exec);
    EXPECT_EQ(s, CANN_LM_ENGINE_INVALID_ARGUMENT);
    EXPECT_EQ(exec, nullptr);
}

// UT-TC-CAPI-FB-004 (NEW-15): out=nullptr → INVALID_ARGUMENT
TEST(CApiTest, CreateNullOutReturnsInvalidArgument_TC103)
{
    CANN_LMEngine_ModelArtifact ma = MakeDummyArtifact();
    CANN_LMEngine_EngineOptions opts{};
    auto s = CANN_LMEngine_ExecutorCreate(&ma, &opts, nullptr);
    EXPECT_EQ(s, CANN_LM_ENGINE_INVALID_ARGUMENT);
}

// UT-TC-CAPI-FB-005 (NEW-16): buffer 态构造的 Executor 支持后续 ContextCreate
// 验证 init_pipeline 后 pipeline_ 真就绪（不只是 ctor 不抛异常）。
TEST(CApiTest, CreateFromBufferSupportsContextCreate_TC002)
{
    CANN_LMEngine_ModelArtifact ma = MakeDummyArtifact();
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    ASSERT_EQ(CANN_LMEngine_ExecutorCreate(&ma, &opts, &exec), CANN_LM_ENGINE_SUCCESS);

    CANN_LMEngine_ContextId id = 0;
    auto s = CANN_LMEngine_ContextCreate(exec, &id);
    EXPECT_EQ(s, CANN_LM_ENGINE_SUCCESS);
    EXPECT_NE(id, 0u);

    EXPECT_EQ(CANN_LMEngine_ContextDestroy(exec, id), CANN_LM_ENGINE_SUCCESS);
    CANN_LMEngine_ExecutorDestroy(exec);
}

class MultiModalCApiTest : public testing::Test {
protected:
    void SetUp() override
    {
        const auto artifact = MakeEmptyArtifact();
        const CANN_LMEngine_EngineOptions options{};
        ASSERT_EQ(CANN_LMEngine_ExecutorCreate(&artifact, &options, &executor_), CANN_LM_ENGINE_SUCCESS);
        ASSERT_NE(executor_, nullptr);
    }

    void TearDown() override { CANN_LMEngine_ExecutorDestroy(executor_); }

    void ExpectRejected(CANN_LMEngine_Status status);

    CANN_LMEngine_Executor* executor_ = nullptr;
    std::array<uint16_t, 1024> image_row_{};
    CANN_LMEngine_ModalityEmbedding embedding_{
        CANN_LM_ENGINE_MODALITY_IMAGE, CANN_LM_ENGINE_EMBEDDING_FP16, {image_row_.data(), sizeof(image_row_)}};
    const uint32_t positions_[2] = {0, 1};
    const int32_t dimension_ = 2;
    CANN_LMEngine_Tensor position_input_{
        "position_ids", CANN_LM_ENGINE_TENSOR_UINT32, &dimension_, 1, {positions_, sizeof(positions_)}};
    CANN_LMEngine_Prompt prompt_{"<start_of_image>", &embedding_, 1, nullptr, 0, &position_input_, 1};
};

void MultiModalCApiTest::ExpectRejected(CANN_LMEngine_Status status)
{
    CANN_LMEngine_Result result{nullptr, 1, nullptr, CANN_LM_ENGINE_FINISH_ERROR};
    EXPECT_EQ(CANN_LMEngine_ExecutorGenerateMultiModal(executor_, &prompt_, nullptr, nullptr, &result), status);
    EXPECT_EQ(result.token_ids_count, 0u);
    EXPECT_EQ(result.token_ids, nullptr);
    EXPECT_EQ(result.text, nullptr);
    CANN_LMEngine_ResultDestroy(&result);
}

TEST_F(MultiModalCApiTest, ValidEmbeddingPromptRequiresActiveContext) { ExpectRejected(CANN_LM_ENGINE_INVALID_STATE); }

TEST_F(MultiModalCApiTest, RejectsMissingOrReservedImageFields)
{
    const int sentinel = 0;
    prompt_.reserved_images = &sentinel;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    prompt_.reserved_images = nullptr;
    prompt_.reserved_images_count = 1;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    prompt_.reserved_images_count = 0;
    prompt_.embeddings_count = 0;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    prompt_.embeddings_count = 1;
    prompt_.embeddings = nullptr;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);
}

TEST_F(MultiModalCApiTest, RejectsInvalidPositionTensor)
{
    position_input_.name = "wrong_name";
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    position_input_.name = "position_ids";
    position_input_.dtype = CANN_LM_ENGINE_TENSOR_INT32;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    position_input_.dtype = CANN_LM_ENGINE_TENSOR_UINT32;
    position_input_.rank = 2;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    position_input_.rank = 1;
    position_input_.data.size = sizeof(uint32_t);
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);
}

TEST_F(MultiModalCApiTest, ValidatesImageLayoutTensor)
{
    const uint32_t layout[] = {1, 1, 0, 0, 0, 0};
    int32_t dimensions[] = {1, 6};
    CANN_LMEngine_Tensor input{"image_layout", CANN_LM_ENGINE_TENSOR_UINT32, dimensions, 2, {layout, sizeof(layout)}};
    prompt_.graph_inputs = &input;
    ExpectRejected(CANN_LM_ENGINE_INVALID_STATE);

    dimensions[1] = 5;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);
    dimensions[1] = 6;
    --input.data.size;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);
}

TEST_F(MultiModalCApiTest, ValidatesInlineImageKeysOnUnsuffixedApi)
{
    static_assert(sizeof(CANN_LMEngine_ImageKey) == 40u);
    static_assert(offsetof(CANN_LMEngine_ImageKey, file_size) == 32u);
    static_assert(sizeof(CANN_LMEngine_Prompt) == 72u);
    static_assert(offsetof(CANN_LMEngine_Prompt, image_keys) == 56u);
    static_assert(offsetof(CANN_LMEngine_Prompt, image_keys_count) == 64u);

    const uint32_t layout[] = {1, 1, 0, 0, 0, 0};
    int32_t dimensions[] = {1, 6};
    CANN_LMEngine_Tensor input{"image_layout", CANN_LM_ENGINE_TENSOR_UINT32, dimensions, 2, {layout, sizeof(layout)}};
    CANN_LMEngine_ImageKey key{};
    key.sha256[0] = 0xAB;
    key.file_size = 1024;

    prompt_.image_keys = &key;
    prompt_.image_keys_count = 1;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    prompt_.graph_inputs = &input;
    ExpectRejected(CANN_LM_ENGINE_INVALID_STATE);

    prompt_.image_keys = nullptr;
    prompt_.image_keys_count = 1;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    prompt_.image_keys = &key;
    prompt_.image_keys_count = 0;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    const CANN_LMEngine_ImageKey two_keys[2] = {key, key};
    prompt_.image_keys = two_keys;
    prompt_.image_keys_count = 2;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);

    key.file_size = 0;
    prompt_.image_keys = &key;
    prompt_.image_keys_count = 1;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);
}

TEST_F(MultiModalCApiTest, RejectsInvalidEmbeddingAndDiscardsPartialFeatures)
{
    auto invalid = embedding_;
    invalid.tag = CANN_LM_ENGINE_MODALITY_AUDIO;
    CANN_LMEngine_ModalityEmbedding inputs[] = {embedding_, invalid};
    prompt_.embeddings = inputs;
    prompt_.embeddings_count = 2;

    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);
    inputs[1].tag = CANN_LM_ENGINE_MODALITY_IMAGE;
    inputs[1].dtype = CANN_LM_ENGINE_EMBEDDING_FP32;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);
    inputs[1].dtype = CANN_LM_ENGINE_EMBEDDING_FP16;
    --inputs[1].embedding.size;
    ExpectRejected(CANN_LM_ENGINE_INVALID_ARGUMENT);
}

TEST(CApiTest, VisionRejectsInvalidArtifactAndNullHandle)
{
    CANN_LMEngine_Vision* vision = nullptr;
    const CANN_LMEngine_VisionArtifact artifact{"unused.omc", ""};
    EXPECT_EQ(CANN_LMEngine_VisionCreate(&artifact, &vision), CANN_LM_ENGINE_INVALID_ARGUMENT);
    EXPECT_EQ(vision, nullptr);

    size_t bytes = 0;
    EXPECT_EQ(CANN_LMEngine_VisionGetInputBytes(nullptr, &bytes), CANN_LM_ENGINE_INVALID_ARGUMENT);
    const CANN_LMEngine_VisionCrop crop{};
    uint16_t feature = 0;
    EXPECT_EQ(CANN_LMEngine_VisionEncode(nullptr, &crop, &feature, sizeof(feature)), CANN_LM_ENGINE_INVALID_ARGUMENT);
    CANN_LMEngine_VisionDestroy(vision);
}

TEST_F(MultiModalCApiTest, TextStreamRejectsMissingCallbackAndClearsResult)
{
    const CANN_LMEngine_StreamOptions stream{};
    CANN_LMEngine_Result result{nullptr, 1, nullptr, CANN_LM_ENGINE_FINISH_ERROR};
    EXPECT_EQ(CANN_LMEngine_ExecutorGenerateTextStream(executor_, "a", nullptr, &stream, &result),
              CANN_LM_ENGINE_INVALID_ARGUMENT);
    EXPECT_EQ(result.token_ids_count, 0u);
    EXPECT_EQ(result.token_ids, nullptr);
    EXPECT_EQ(result.text, nullptr);
    CANN_LMEngine_ResultDestroy(&result);
}

} // namespace
