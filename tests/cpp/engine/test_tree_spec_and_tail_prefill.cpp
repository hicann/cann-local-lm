// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/dspark_speculator/dspark_speculator.h"
#include "core/component/input_assembler/input_assembler.h"
#include "core/component/kv_cache_pool/kv_cache_pool.h"
#include "core/component/model_executor/model_executor.h"
#include "core/component/sampler/sampler.h"
#include "core/tensor_manager.h"
#include "pipeline/preprocessor.h"
#include "tensor/nd_tensor_buffer.h"
#include "utils/data_type_utils.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace tree_ut_mock {

class HostTensorBuffer final : public hiai::INDTensorBuffer {
public:
    explicit HostTensorBuffer(const hiai::NDTensorDesc& desc) : desc_(desc)
    {
        const std::size_t elem = cann_local_lm::engine::DataTypeSize(desc_.dataType);
        std::size_t bytes = (elem > 0) ? elem : 4u;
        for (int32_t d : desc_.dims) {
            bytes *= static_cast<std::size_t>(d > 0 ? d : 1);
        }
        data_.assign(bytes, 0);
    }

    void* GetData() override { return data_.data(); }

    std::size_t GetSize() const override { return data_.size(); }

    const hiai::NDTensorDesc& GetTensorDesc() const override { return desc_; }

    void SetCacheStatus(uint8_t status) override { cache_status_ = status; }

    uint8_t GetCacheStatus() override { return cache_status_; }

private:
    hiai::NDTensorDesc desc_;
    std::vector<uint8_t> data_;
    uint8_t cache_status_ = 0;
};

} // namespace tree_ut_mock

namespace hiai {

std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& tensorDesc)
{
    return std::make_shared<tree_ut_mock::HostTensorBuffer>(tensorDesc);
}

} // namespace hiai

namespace {

using namespace cann_local_lm::engine;

std::shared_ptr<ITensorBuffer> MakeTensor(const std::vector<int32_t>& dims, DataType dt)
{
    TensorDesc d;
    d.dims = dims;
    d.dataType = dt;
    std::shared_ptr<ITensorBuffer> t;
    const Status st = TensorManager::Instance().CreateTensor(d, 0, &t);
    assert(st.ok() && t != nullptr);
    return t;
}

void TestPrecomputedInt32GreedyToken()
{
    Sampler sampler(8);
    auto logits = MakeTensor({4, 1}, DataType::INT32);
    auto* data = static_cast<int32_t*>(logits->GetData());
    data[0] = 3;
    data[1] = 7;
    data[2] = -1;
    data[3] = 8;
    SamplingParams params;
    TokenId token = 0;
    const auto greedy = sampler.Sample(*logits, 1, params, {}, &token);
    assert(greedy.ok() && token == 7u);
    for (const int slot : {2, 3, 4}) {
        const auto invalid = sampler.Sample(*logits, slot, params, {}, &token);
        assert(invalid.code == Status::INVALID_ARGUMENT);
    }
    params.top_k = 2;
    const auto sampling = sampler.Sample(*logits, 0, params, {}, &token);
    assert(sampling.code == Status::INVALID_ARGUMENT);
}

DSparkTreeProbeInput BuildSyntheticProbe(TokenId anchor, int max_nodes, int draft_rows)
{
    DSparkTreeProbeInput probe;
    probe.anchor = anchor;
    probe.max_nodes = max_nodes;
    probe.drafts_count = draft_rows;
    probe.margin_threshold = 2.0f;
    for (int r = 0; r < draft_rows; ++r) {
        const auto row = static_cast<std::size_t>(r);
        probe.step_counts[row] = 4;
        probe.step_tokens[row] = {
            static_cast<TokenId>(100 + r * 10 + 1),
            static_cast<TokenId>(100 + r * 10 + 2),
            static_cast<TokenId>(100 + r * 10 + 3),
            static_cast<TokenId>(100 + r * 10 + 4),
        };
        probe.step_scores[row] = {
            9.0f,
            (r <= 2) ? 8.5f : 5.0f,
            (r == 0) ? 8.1f : 4.0f,
            3.0f,
        };
    }
    return probe;
}

void AssertTopologicalTree(const DSparkTreePlan& plan, TokenId anchor, int expected_nodes)
{
    assert(plan.num_nodes == expected_nodes);
    assert(plan.tokens[0] == anchor);
    assert(plan.parent[0] == -1);
    assert(plan.depth[0] == 0);
    for (int i = 1; i < plan.num_nodes; ++i) {
        const int p = plan.parent[static_cast<std::size_t>(i)];
        assert(p >= 0 && p < i);
        assert(plan.depth[static_cast<std::size_t>(i)] == plan.depth[static_cast<std::size_t>(p)] + 1);
        for (int sib = 1; sib < i; ++sib) {
            if (plan.parent[static_cast<std::size_t>(sib)] == p) {
                assert(plan.tokens[static_cast<std::size_t>(sib)] != plan.tokens[static_cast<std::size_t>(i)]);
            }
        }
    }
}

void TestNarrowTreeS8BuildAndGreedyVerify()
{
    DSparkConfig cfg;
    cfg.enabled = true;
    cfg.verify_len = 8;
    cfg.draft_len = 8;
    cfg.spec_tree = true;
    cfg.auto_wide_tree = true;

    ModelConfig mc;
    mc.num_hidden_layers = 24;
    mc.hidden_size = 1536;
    mc.kv_cache_max_len = 33792;

    DSparkSpeculator spec;
    assert(spec.Initialize(cfg, mc).ok());
    spec.SyncVerifyLen(8);
    assert(spec.SpecTreeEnabled() && spec.VerifyLen() == 8 && spec.DraftCount() == 7);

    const DSparkTreeProbeInput probe = BuildSyntheticProbe(42, 8, 7);
    DSparkTreePlan plan;
    DSparkSpeculator::BuildTreePlan(probe, &plan);
    AssertTopologicalTree(plan, 42, 8);

    int alt_root_child = -1;
    for (int i = 2; i < plan.num_nodes; ++i) {
        if (plan.parent[static_cast<std::size_t>(i)] == 0) {
            alt_root_child = i;
            break;
        }
    }
    assert(alt_root_child > 1);

    std::vector<TokenId> target_fork(8, 999);
    target_fork[0] = plan.tokens[static_cast<std::size_t>(alt_root_child)];
    target_fork[static_cast<std::size_t>(alt_root_child)] = 777;
    std::vector<int32_t> commit_rows;
    const auto out = DSparkSpeculator::EvaluateTreeVerify(plan, target_fork, &commit_rows);
    assert(out.accepted_drafts == 1);
    assert((out.accepted_tokens == std::vector<TokenId>{target_fork[0], 777}));
    assert((commit_rows == std::vector<int32_t>{0, alt_root_child}));
}

void TestWideTreeS16AutoActivateAndNgramGraft()
{
    DSparkConfig cfg;
    cfg.enabled = true;
    cfg.verify_len = 8;
    cfg.draft_len = 8;
    cfg.spec_tree = false;
    cfg.auto_wide_tree = true;
    cfg.ngram_n = 3;

    ModelConfig mc;
    mc.num_hidden_layers = 42;
    mc.hidden_size = 2048;
    mc.kv_cache_max_len = 33792;

    DSparkSpeculator spec;
    assert(spec.Initialize(cfg, mc).ok());
    spec.SyncVerifyLen(16);
    assert(spec.VerifyLen() == 16 && spec.SpecTreeEnabled() && spec.DraftCount() == 7);

    const std::vector<TokenId> ngram_seq = {101, 501, 502, 503};
    DSparkTreeProbeInput probe = BuildSyntheticProbe(42, 16, 7);
    probe.ngram_tokens = ngram_seq.data();
    probe.ngram_count = static_cast<int>(ngram_seq.size());
    DSparkTreePlan plan;
    DSparkSpeculator::BuildTreePlan(probe, &plan);
    AssertTopologicalTree(plan, 42, 16);

    int grafted_501 = -1;
    int grafted_502 = -1;
    for (int i = 1; i < plan.num_nodes; ++i) {
        if (plan.tokens[static_cast<std::size_t>(i)] == 501 && plan.parent[static_cast<std::size_t>(i)] == 1) {
            grafted_501 = i;
        }
        if (plan.tokens[static_cast<std::size_t>(i)] == 502) {
            grafted_502 = i;
        }
    }
    assert(grafted_501 > 1 && grafted_502 > grafted_501);

    std::vector<TokenId> target_out(16, 888);
    target_out[0] = 101;
    target_out[1] = 501;
    target_out[static_cast<std::size_t>(grafted_501)] = 502;
    target_out[static_cast<std::size_t>(grafted_502)] = 600;
    std::vector<int32_t> commit_rows;
    const auto res = DSparkSpeculator::EvaluateTreeVerify(plan, target_out, &commit_rows);
    assert((res.accepted_tokens == std::vector<TokenId>{101, 501, 502, 600}));
    assert((commit_rows == std::vector<int32_t>{0, 1, grafted_501, grafted_502}));
}

bool IsTreeAncestor(const std::vector<int32_t>& parents, int row, int cand)
{
    int cur = row;
    while (cur >= 0) {
        if (cur == cand) {
            return true;
        }
        cur = parents[static_cast<std::size_t>(cur)];
    }
    return false;
}

void VerifyAssembledTreeMask(const std::shared_ptr<ITensorBuffer>& mask_t, const std::vector<int32_t>& parents,
                             int context_len, int active_nodes, int graph_rows)
{
    const auto* mask = static_cast<const uint8_t*>(mask_t->GetData());
    const int kv_max = mask_t->GetTensorDesc().dims[3];
    for (int r = 0; r < active_nodes; ++r) {
        for (int col = 0; col < kv_max; ++col) {
            const bool allow = (col < context_len) || (col >= context_len && col < context_len + active_nodes &&
                                                       IsTreeAncestor(parents, r, col - context_len));
            const uint8_t expected = allow ? 0u : 1u;
            assert(mask[static_cast<std::size_t>(r * kv_max + col)] == expected);
        }
    }
    for (int r = active_nodes; r < graph_rows; ++r) {
        for (int col = 0; col < kv_max; ++col) {
            assert(mask[static_cast<std::size_t>(r * kv_max + col)] == 1u);
        }
    }
}

void TestAssembleVerifyTreeAndSingleTokenFallback()
{
    constexpr int KV_MAX = 32;
    constexpr int GRAPH_ROWS = 16;
    constexpr int CTX_LEN = 10;

    auto pool = std::make_shared<KvCachePool>(1, KV_MAX, 2, 2, 8);
    SlotId slot = -1;
    assert(pool->AllocKvSlot(&slot).ok());
    assert(pool->Advance(slot, CTX_LEN).ok());

    InputAssembler assembler(pool, 1);
    std::vector<std::shared_ptr<ITensorBuffer>> tensors = {
        MakeTensor({1, GRAPH_ROWS}, DataType::INT32),
        MakeTensor({GRAPH_ROWS}, DataType::INT32),
        MakeTensor({1, 1, GRAPH_ROWS, KV_MAX}, DataType::BOOL),
    };
    const std::unordered_map<std::string, std::size_t> idx = {
        {"position_ids", 0}, {"new_kv_cache_pos", 1}, {"attention_mask", 2}};

    const std::vector<int32_t> parents = {-1, 0, 1, 2, 0, 4, 1, 0};
    const std::vector<int32_t> depths = {0, 1, 2, 3, 1, 2, 2, 1};
    const InputAssembler::TreeVerifySpec spec{slot, 8, &parents, &depths};
    assert(assembler.AssembleVerifyTree(spec, tensors, idx).ok());
    assert(pool->TotalWritten(slot) == static_cast<std::size_t>(CTX_LEN));

    const auto* pos_ptr = static_cast<const int32_t*>(tensors[0]->GetData());
    const auto* kv_pos_ptr = static_cast<const int32_t*>(tensors[1]->GetData());
    for (std::size_t r = 0; r < parents.size(); ++r) {
        assert(pos_ptr[r] == CTX_LEN + depths[r]);
        assert(kv_pos_ptr[r] == CTX_LEN + static_cast<int32_t>(r));
    }
    VerifyAssembledTreeMask(tensors[2], parents, CTX_LEN, 8, GRAPH_ROWS);

    assert(assembler.AssembleVerify(slot, 1, tensors, idx).ok());
    assert(pos_ptr[0] == CTX_LEN);
    VerifyAssembledTreeMask(tensors[2], {-1}, CTX_LEN, 1, GRAPH_ROWS);
}

void TestFloat16TreeMaskWithoutKvPosSlot()
{
    constexpr int KV_MAX = 32;
    constexpr int GRAPH_ROWS = 16;
    constexpr int CTX_LEN = 6;

    auto pool = std::make_shared<KvCachePool>(1, KV_MAX, 2, 2, 8);
    SlotId slot = -1;
    assert(pool->AllocKvSlot(&slot).ok());
    assert(pool->Advance(slot, CTX_LEN).ok());

    InputAssembler assembler(pool, 1);
    std::vector<std::shared_ptr<ITensorBuffer>> tensors = {
        MakeTensor({1, GRAPH_ROWS}, DataType::INT32),
        MakeTensor({1, 1, GRAPH_ROWS, KV_MAX}, DataType::FLOAT16),
    };
    const std::unordered_map<std::string, std::size_t> idx = {{"position_ids", 0}, {"attention_mask", 1}};
    const std::vector<int32_t> parents = {-1, 0, 1, 0};
    const std::vector<int32_t> depths = {0, 1, 2, 1};
    const InputAssembler::TreeVerifySpec spec{slot, 4, &parents, &depths, true};
    assert(assembler.AssembleVerifyTree(spec, tensors, idx).ok());

    const auto* mask = static_cast<const uint16_t*>(tensors[1]->GetData());
    for (int r = 0; r < 4; ++r) {
        for (int col = 0; col < KV_MAX; ++col) {
            const bool allow = (col < CTX_LEN) ||
                               (col >= CTX_LEN && col < CTX_LEN + 4 && IsTreeAncestor(parents, r, col - CTX_LEN));
            const uint16_t expected = allow ? 0x0000u : 0xFC00u;
            assert(mask[static_cast<std::size_t>(r * KV_MAX + col)] == expected);
        }
    }
    assert(mask[static_cast<std::size_t>(4 * KV_MAX)] == 0xFC00u);
}

void TestKvRowCompactionZeroSiblingLeakage()
{
    constexpr int KV_MAX = 24;
    constexpr int HEADS = 2;
    constexpr int DIM = 4;
    constexpr int DELTA_SEQ = 16;

    auto pool = std::make_shared<KvCachePool>(1, KV_MAX, 1, HEADS, DIM);
    TensorDesc kv_desc;
    kv_desc.dims = {1, HEADS, KV_MAX, DIM};
    kv_desc.dataType = DataType::FLOAT16;
    assert(pool->EnsureKvTensor(0, false, kv_desc).ok());
    assert(pool->EnsureKvTensor(0, true, kv_desc).ok());

    auto delta_k = MakeTensor({1, HEADS, DELTA_SEQ, DIM}, DataType::FLOAT16);
    auto delta_v = MakeTensor({1, HEADS, DELTA_SEQ, DIM}, DataType::FLOAT16);
    auto* dk = static_cast<uint16_t*>(delta_k->GetData());
    auto* dv = static_cast<uint16_t*>(delta_v->GetData());
    for (int h = 0; h < HEADS; ++h) {
        for (int r = 0; r < DELTA_SEQ; ++r) {
            for (int d = 0; d < DIM; ++d) {
                const std::size_t off = (static_cast<std::size_t>(h) * DELTA_SEQ + r) * DIM + d;
                dk[off] = static_cast<uint16_t>(1000 + h * 100 + r * 4 + d);
                dv[off] = static_cast<uint16_t>(2000 + h * 100 + r * 4 + d);
            }
        }
    }

    const std::vector<std::shared_ptr<ITensorBuffer>> delta_outs = {delta_k, delta_v};
    const std::vector<std::array<std::size_t, 3>> delta_slots = {{0u, 0u, 0u}, {1u, 0u, 1u}};
    const std::vector<int32_t> commit_rows = {0, 4, 7, 11};
    const ModelExecutor::KvDeltaSparseRows sparse{10u, &commit_rows, false};
    assert(ModelExecutor::ScatterKvDeltaRowsToPool(*pool, delta_outs, delta_slots, sparse).ok());

    const auto* pool_k = static_cast<const uint16_t*>(pool->KTensor(0)->GetData());
    const auto* pool_v = static_cast<const uint16_t*>(pool->VTensor(0)->GetData());
    for (int h = 0; h < HEADS; ++h) {
        for (std::size_t c = 0; c < commit_rows.size(); ++c) {
            const int src_row = commit_rows[c];
            const int dst_slot = 10 + static_cast<int>(c);
            for (int d = 0; d < DIM; ++d) {
                const std::size_t dst_off = (static_cast<std::size_t>(h) * KV_MAX + dst_slot) * DIM + d;
                assert(pool_k[dst_off] == static_cast<uint16_t>(1000 + h * 100 + src_row * 4 + d));
                assert(pool_v[dst_off] == static_cast<uint16_t>(2000 + h * 100 + src_row * 4 + d));
            }
        }
        assert(pool_k[(static_cast<std::size_t>(h) * KV_MAX + 14) * DIM] == 0u);
    }
}

void TestMultiProfilePrefillChunkPlanning()
{
    const std::vector<int> p512_256 = {512, 256};
    assert((Preprocessor::PlanChunkLengths(741, 512, p512_256) == std::vector<std::size_t>{512, 229}));
    assert((Preprocessor::PlanChunkLengths(180, 512, p512_256) == std::vector<std::size_t>{180}));
    assert((Preprocessor::PlanChunkLengths(512, 512, p512_256) == std::vector<std::size_t>{512}));
    assert((Preprocessor::PlanChunkLengths(3700, 512, p512_256) ==
            std::vector<std::size_t>{512, 512, 512, 512, 512, 512, 512, 116}));
    assert((Preprocessor::PlanChunkLengths(3912, 512, p512_256) ==
            std::vector<std::size_t>{512, 512, 512, 512, 512, 512, 512, 328}));

    const std::vector<int> p512_256_128 = {512, 256, 128};
    assert((Preprocessor::PlanChunkLengths(100, 512, p512_256_128) == std::vector<std::size_t>{100}));
    assert((Preprocessor::PlanChunkLengths(620, 512, p512_256_128) == std::vector<std::size_t>{512, 108}));
    assert((Preprocessor::PlanChunkLengths(3912, 512, p512_256_128) ==
            std::vector<std::size_t>{512, 512, 512, 512, 512, 512, 512, 256, 72}));
}

void TestContextStateAlignAndRollback()
{
    DSparkConfig cfg;
    cfg.enabled = true;
    cfg.verify_len = 8;
    cfg.draft_len = 8;

    ModelConfig mc;
    mc.num_hidden_layers = 4;
    mc.hidden_size = 64;
    mc.kv_cache_max_len = 4096;

    DSparkSpeculator spec;
    assert(spec.Initialize(cfg, mc).ok());

    DSparkSpeculator::ContextState st;
    st.draft_kv_len = 500;
    st.draft_kv_synced_target_len = 500;
    const auto snap = DSparkSpeculator::SnapshotContextState(st);

    spec.AlignContextStateForPromptCache(&st, 420U, 600U);
    assert(st.draft_kv_len == 420 && !st.draft_kv_neural_blocked && st.draft_kv_synced_target_len == 420U);

    // Non-tail capacity overflow: 4092 + 8 > 4096 -> block neural draft.
    spec.AlignContextStateForPromptCache(&st, 420U, 4092U);
    assert(st.draft_kv_neural_blocked);

    // Contiguity hole (AR Turn 1 / throttled Turn 1): synced 420 < reusable 450 -> block neural draft.
    spec.AlignContextStateForPromptCache(&st, 450U, 600U);
    assert(st.draft_kv_neural_blocked);

    // Miss (reusable == 0): clears block and watermark.
    spec.AlignContextStateForPromptCache(&st, 0U, 600U);
    assert(!st.draft_kv_neural_blocked && st.draft_kv_synced_target_len == 0U && st.draft_kv_len == 0);

    // R10 rollback restores cursor and watermark cleanly.
    spec.RestoreContextState(&st, snap);
    assert(st.draft_kv_len == 500 && st.draft_kv_synced_target_len == 500U && !st.draft_kv_neural_blocked);

    // Tail mode: exact rollback inside tail succeeds; rollback into blind zone blocks neural draft.
    st.draft_tail_active = true;
    st.draft_sink_len = 256;
    st.draft_tail_start = 1000;
    st.draft_tail_cap = 2048;
    st.draft_kv_len = 1256;
    st.draft_kv_synced_target_len = 2000;
    spec.AlignContextStateForPromptCache(&st, 1500U, 1700U);
    assert(st.draft_kv_len == 756 && !st.draft_kv_neural_blocked && st.draft_kv_synced_target_len == 1500U);
    spec.AlignContextStateForPromptCache(&st, 800U, 1200U);
    assert(st.draft_kv_len == 256 && st.draft_kv_neural_blocked);
}

void TestThreeBucketPrefillWithMinLargeThreshold()
{
    const std::vector<int> profiles = {8192, 2048, 128};
    const std::size_t min_large = 6144;
    // Below min_large: use base (2048) + small tail (128)
    assert(
        (Preprocessor::PlanChunkLengths(5000, 2048, profiles, min_large) == std::vector<std::size_t>{2048, 2048, 904}));
    // Small tail in (128, 256]: split into two small-bucket chunks
    assert((Preprocessor::PlanChunkLengths(208, 2048, profiles, min_large) == std::vector<std::size_t>{128, 80}));
    // At/above min_large: dispatch large bucket first, then cascade down
    assert((Preprocessor::PlanChunkLengths(7000, 2048, profiles, min_large) == std::vector<std::size_t>{7000}));
    assert((Preprocessor::PlanChunkLengths(10448, 2048, profiles, min_large) ==
            std::vector<std::size_t>{8192, 2048, 128, 80}));
    // Two-bucket with min_large: [8192, 2048]
    assert((Preprocessor::PlanChunkLengths(5000, 2048, {8192, 2048}, min_large) ==
            std::vector<std::size_t>{2048, 2048, 904}));
}

void TestFourBucketPrefillChunkPlanningAndProfileSelect()
{
    const std::vector<int> p4 = {128, 1024, 2048, 8192};
    const std::size_t min_large = 6144; // 8192 * 3 / 4

    // Exact bucket hits and minimal-padding multi-chunk plans for incremental deltas.
    assert((Preprocessor::PlanChunkLengths(128, 2048, p4, min_large) == std::vector<std::size_t>{128}));
    assert((Preprocessor::PlanChunkLengths(256, 2048, p4, min_large) == std::vector<std::size_t>{128, 128}));
    assert((Preprocessor::PlanChunkLengths(768, 2048, p4, min_large) == std::vector<std::size_t>{768}));
    assert((Preprocessor::PlanChunkLengths(1024, 2048, p4, min_large) == std::vector<std::size_t>{1024}));
    assert((Preprocessor::PlanChunkLengths(1152, 2048, p4, min_large) == std::vector<std::size_t>{1024, 128}));
    assert((Preprocessor::PlanChunkLengths(6144, 2048, p4, min_large) == std::vector<std::size_t>{6144}));
    assert((Preprocessor::PlanChunkLengths(8192, 2048, p4, min_large) == std::vector<std::size_t>{8192}));
    assert((Preprocessor::PlanChunkLengths(32768, 2048, p4, min_large) ==
            std::vector<std::size_t>{8192, 8192, 8192, 8192}));
    assert((Preprocessor::PlanChunkLengths(81920, 2048, p4, min_large) == std::vector<std::size_t>(10, 8192)));
    assert((Preprocessor::PlanChunkLengths(9216, 2048, p4, min_large) == std::vector<std::size_t>{8192, 1024}));
    assert((Preprocessor::PlanChunkLengths(8320, 2048, p4, min_large) == std::vector<std::size_t>{8192, 128}));

    // When min_large > 6144, 6144 falls back cleanly to 3x2048 (zero padding waste).
    assert((Preprocessor::PlanChunkLengths(6144, 2048, p4, 6145) == std::vector<std::size_t>{2048, 2048, 2048}));

    // Exact bucket resolution per planned chunk.
    assert(Preprocessor::SelectProfileForChunk(128, p4) == 128);
    assert(Preprocessor::SelectProfileForChunk(768, p4) == 1024);
    assert(Preprocessor::SelectProfileForChunk(1024, p4) == 1024);
    assert(Preprocessor::SelectProfileForChunk(1500, p4) == 2048);
    assert(Preprocessor::SelectProfileForChunk(6144, p4) == 8192);
    assert(Preprocessor::SelectProfileForChunk(8192, p4) == 8192);
    assert(Preprocessor::SelectProfileForChunk(128, {}) == 0);

    // Full 7-bucket ladder {128, 256, 512, 1024, 2048, 4096, 8192}.
    const std::vector<int> p7 = {128, 256, 512, 1024, 2048, 4096, 8192};
    assert((Preprocessor::PlanChunkLengths(256, 2048, p7, min_large) == std::vector<std::size_t>{256}));
    assert((Preprocessor::PlanChunkLengths(300, 2048, p7, min_large) == std::vector<std::size_t>{256, 44}));
    assert((Preprocessor::PlanChunkLengths(768, 2048, p7, min_large) == std::vector<std::size_t>{512, 256}));
    assert((Preprocessor::PlanChunkLengths(4096, 2048, p7, min_large) == std::vector<std::size_t>{4096}));
    assert((Preprocessor::PlanChunkLengths(6144, 2048, p7, min_large) == std::vector<std::size_t>{6144}));
    assert(Preprocessor::SelectProfileForChunk(256, p7) == 256);
    assert(Preprocessor::SelectProfileForChunk(44, p7) == 128);
    assert(Preprocessor::SelectProfileForChunk(4096, p7) == 4096);
}

void TestEarlyExitBucketChunkPlanning()
{
    const std::vector<int> p5 = {128, 256, 1024, 2048, 8192};
    // Turn-5 scenario (~6076 / 6148 tokens): 1x s8192 launch instead of 3x s2048.
    assert((Preprocessor::PlanChunkLengths(6076, 2048, p5, 0, /*early_exit_buckets=*/true) ==
            std::vector<std::size_t>{6076}));
    assert((Preprocessor::PlanChunkLengths(6148, 2048, p5, 0, /*early_exit_buckets=*/true) ==
            std::vector<std::size_t>{6148}));
    assert(Preprocessor::SelectProfileForChunk(6076, p5) == 8192);
    // Tail chunks should not be split when buckets early-exit dead rows (avoids extra weight streaming).
    assert((Preprocessor::PlanChunkLengths(300, 2048, p5, 0, /*early_exit_buckets=*/true) ==
            std::vector<std::size_t>{300}));
    assert(Preprocessor::SelectProfileForChunk(300, p5) == 1024);
    assert((Preprocessor::PlanChunkLengths(1152, 2048, p5, 0, /*early_exit_buckets=*/true) ==
            std::vector<std::size_t>{1152}));
    assert(Preprocessor::SelectProfileForChunk(1152, p5) == 2048);
    assert((Preprocessor::PlanChunkLengths(2500, 2048, p5, 0, /*early_exit_buckets=*/true) ==
            std::vector<std::size_t>{2500}));
    assert(Preprocessor::SelectProfileForChunk(2500, p5) == 8192);
    // Long multi-chunk prefill (48K & 128K ladder) minimizes launch count ceil(rem / 8192).
    assert((Preprocessor::PlanChunkLengths(32686, 2048, p5, 0, /*early_exit_buckets=*/true) ==
            std::vector<std::size_t>{8192, 8192, 8192, 8110}));
    // Explicit min_large_threshold override is still respected even with early_exit_buckets=true.
    assert((Preprocessor::PlanChunkLengths(6076, 2048, p5, 6144, /*early_exit_buckets=*/true) ==
            std::vector<std::size_t>{2048, 2048, 1980}));
}

} // namespace

int main()
{
    TestPrecomputedInt32GreedyToken();
    TestNarrowTreeS8BuildAndGreedyVerify();
    TestWideTreeS16AutoActivateAndNgramGraft();
    TestAssembleVerifyTreeAndSingleTokenFallback();
    TestFloat16TreeMaskWithoutKvPosSlot();
    TestKvRowCompactionZeroSiblingLeakage();
    TestMultiProfilePrefillChunkPlanning();
    TestContextStateAlignAndRollback();
    TestThreeBucketPrefillWithMinLargeThreshold();
    TestFourBucketPrefillChunkPlanningAndProfileSelect();
    TestEarlyExitBucketChunkPlanning();
    std::cout << "TREE_SPEC_AND_TAIL_PREFILL_UT_PASS s8_s16_tree mask_ancestors kv_compact multi_prefill ctx_align "
                 "early_exit\n";
    return 0;
}
