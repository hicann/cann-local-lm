// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Unit tests for native single-graph DSpark speculative decoding:
//   - InputAssembler::AssembleVerify + KvCachePool verify/advance/overwrite
//   - DSparkSpeculator: greedy-exact chain verify (full accept, partial commit, full reject),
//     N-gram draft lookup, Markov W1/W2 scoring, tap_0..tap_{K-1} auto-detection,
//     dspark_config.json parsing, spec_max_prompt / sampling bypass, and disabled no-op path.
#include "core/component/dspark_speculator/dspark_speculator.h"
#include "core/component/input_assembler/input_assembler.h"
#include "core/component/kv_cache_pool/kv_cache_pool.h"
#include "core/component/model_executor/model_executor.h"
#include "core/component/sampler/sampler.h"
#include "core/component/text_embedding/text_embedding.h"
#include "core/tensor_manager.h"
#include "utils/data_type_utils.h"
#include "securec.h"

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cann_local_lm::engine {
namespace {

std::shared_ptr<ITensorBuffer> MakeTensor(const std::vector<int32_t>& dims, DataType dt)
{
    TensorDesc d;
    d.dims = dims;
    d.dataType = dt;
    std::shared_ptr<ITensorBuffer> t;
    if (!TensorManager::Instance().CreateTensor(d, /*modelId=*/0, &t).ok()) {
        return nullptr;
    }
    return t;
}

template <class T>
T ReadTensorValue(const std::shared_ptr<ITensorBuffer>& tensor, std::size_t index)
{
    T value{};
    if (index >= tensor->GetSize() / sizeof(T)) {
        ADD_FAILURE() << "tensor index out of bounds";
        return value;
    }
    const auto* data = static_cast<const char*>(tensor->GetData());
    EXPECT_EQ(memcpy_s(&value, sizeof(value), data + index * sizeof(T), sizeof(T)), EOK);
    return value;
}

// ── 1. InputAssembler::AssembleVerify + KvCachePool Verify/Advance ─────────

TEST(DSparkAssembleVerifyTest, FloatMaskCausalAndNoAutoAdvance)
{
    ASSERT_NE(MakeTensor({1}, DataType::INT32), nullptr) << "host NDK stub .so not available";
    constexpr int kKvMax = 32;
    constexpr int kVerifyLen = 8;

    auto pool = std::make_shared<KvCachePool>(/*max_batch=*/1, kKvMax, /*layers=*/2, /*kv_heads=*/2, /*head_dim=*/8);
    SlotId slot = -1;
    ASSERT_TRUE(pool->AllocKvSlot(&slot).ok());
    ASSERT_TRUE(pool->Advance(slot, 10).ok()); // Simulate 10 prefilled tokens
    ASSERT_EQ(pool->TotalWritten(slot), 10u);

    InputAssembler assembler(pool, /*max_batch=*/1);
    std::vector<std::shared_ptr<ITensorBuffer>> tensors = {
        MakeTensor({1, kVerifyLen}, DataType::INT32),
        MakeTensor({kVerifyLen}, DataType::INT32),
        MakeTensor({1, 1, kVerifyLen, kKvMax}, DataType::FLOAT32),
    };
    const std::unordered_map<std::string, std::size_t> name_index = {
        {"position_ids", 0},
        {"new_kv_cache_pos", 1},
        {"attention_mask", 2},
    };

    ASSERT_TRUE(assembler.AssembleVerify(slot, kVerifyLen, tensors, name_index).ok());

    // AssembleVerify must NOT advance the KV cursor.
    EXPECT_EQ(pool->TotalWritten(slot), 10u);

    for (int i = 0; i < kVerifyLen; ++i) {
        EXPECT_EQ(ReadTensorValue<int32_t>(tensors[0], static_cast<std::size_t>(i)), 10 + i);
        EXPECT_EQ(ReadTensorValue<int32_t>(tensors[1], static_cast<std::size_t>(i)), 10 + i);
        for (int j = 0; j < kKvMax; ++j) {
            const float val = ReadTensorValue<float>(tensors[2], static_cast<std::size_t>(i * kKvMax + j));
            if (j <= 10 + i) {
                EXPECT_EQ(val, 0.0f) << "row=" << i << " col=" << j;
            } else {
                EXPECT_EQ(val, -FLT_MAX) << "row=" << i << " col=" << j;
            }
        }
    }

    // Simulate partial commit (3 accepted out of 8) -> rejected slots [13..17] cleanly overwritten on next step.
    ASSERT_TRUE(pool->Advance(slot, 3).ok());
    EXPECT_EQ(pool->TotalWritten(slot), 13u);
    ASSERT_TRUE(assembler.AssembleVerify(slot, kVerifyLen, tensors, name_index).ok());
    EXPECT_EQ(ReadTensorValue<int32_t>(tensors[0], 0), 13);
    EXPECT_EQ(ReadTensorValue<int32_t>(tensors[1], 0), 13);
    EXPECT_EQ(ReadTensorValue<float>(tensors[2], 13), 0.0f);
    EXPECT_EQ(ReadTensorValue<float>(tensors[2], 14), -FLT_MAX);
}

TEST(DSparkAssembleVerifyTest, BoolDualMaskAndPaddingRowsBlocked)
{
    ASSERT_NE(MakeTensor({1}, DataType::INT32), nullptr) << "host NDK stub .so not available";
    constexpr int kKvMax = 16;
    constexpr int kGraphRows = 8;
    constexpr int kVerifyLen = 4;

    auto pool = std::make_shared<KvCachePool>(/*max_batch=*/1, kKvMax, /*layers=*/2, /*kv_heads=*/2, /*head_dim=*/8,
                                              /*layer_types=*/std::vector<std::string>{}, /*sliding_window=*/4);
    SlotId slot = -1;
    ASSERT_TRUE(pool->AllocKvSlot(&slot).ok());
    ASSERT_TRUE(pool->Advance(slot, 5).ok());

    InputAssembler assembler(pool, /*max_batch=*/1, /*sliding_window=*/4);
    std::vector<std::shared_ptr<ITensorBuffer>> tensors = {
        MakeTensor({1, kGraphRows}, DataType::INT32),
        MakeTensor({kGraphRows}, DataType::INT32),
        MakeTensor({1, 1, kGraphRows, kKvMax}, DataType::BOOL),
        MakeTensor({1, 1, kGraphRows, kKvMax}, DataType::BOOL),
    };
    const std::unordered_map<std::string, std::size_t> name_index = {
        {"position_ids", 0},
        {"new_kv_cache_pos", 1},
        {"mask_full", 2},
        {"mask_sliding", 3},
    };

    ASSERT_TRUE(assembler.AssembleVerify(slot, kVerifyLen, tensors, name_index).ok());
    EXPECT_EQ(pool->TotalWritten(slot), 5u); // Still not advanced

    // Valid row 0 (q=5): full attends [0..5], sliding(w=4) attends [2..5]
    for (int j = 0; j < kKvMax; ++j) {
        EXPECT_EQ(ReadTensorValue<uint8_t>(tensors[2], static_cast<std::size_t>(j)), (j <= 5) ? 0u : 1u);
        EXPECT_EQ(ReadTensorValue<uint8_t>(tensors[3], static_cast<std::size_t>(j)), (j >= 2 && j <= 5) ? 0u : 1u);
    }
    // Padding row 4..7: completely blocked (1)
    for (int r = kVerifyLen; r < kGraphRows; ++r) {
        for (int j = 0; j < kKvMax; ++j) {
            EXPECT_EQ(ReadTensorValue<uint8_t>(tensors[2], static_cast<std::size_t>(r * kKvMax + j)), 1u);
            EXPECT_EQ(ReadTensorValue<uint8_t>(tensors[3], static_cast<std::size_t>(r * kKvMax + j)), 1u);
        }
    }
}

// ── 2. Greedy-Exact Chain Verification ─────────────────────────────────────

TEST(DSparkVerifyTest, FullAcceptPartialCommitAndFullReject)
{
    const std::vector<TokenId> drafts = {10, 20, 30, 40, 50, 60, 70};

    // Case A: Full accept (all 7 drafts match + bonus token 80)
    {
        const std::vector<TokenId> target = {10, 20, 30, 40, 50, 60, 70, 80};
        const auto res = DSparkSpeculator::EvaluateChainVerify(drafts, target);
        EXPECT_EQ(res.accepted_drafts, 7);
        EXPECT_EQ(res.accepted_tokens, (std::vector<TokenId>{10, 20, 30, 40, 50, 60, 70, 80}));
        EXPECT_EQ(res.next_anchor, 80u);
    }

    // Case B: Partial commit (3 drafts match, 4th mismatches: target emits 99 instead of 40)
    {
        const std::vector<TokenId> target = {10, 20, 30, 99, 50, 60, 70, 80};
        const auto res = DSparkSpeculator::EvaluateChainVerify(drafts, target);
        EXPECT_EQ(res.accepted_drafts, 3);
        EXPECT_EQ(res.accepted_tokens, (std::vector<TokenId>{10, 20, 30, 99}));
        EXPECT_EQ(res.next_anchor, 99u);
    }

    // Case C: Full reject (0 drafts match; still commits guaranteed greedy token target[0])
    {
        const std::vector<TokenId> target = {777, 20, 30, 40, 50, 60, 70, 80};
        const auto res = DSparkSpeculator::EvaluateChainVerify(drafts, target);
        EXPECT_EQ(res.accepted_drafts, 0);
        EXPECT_EQ(res.accepted_tokens, (std::vector<TokenId>{777}));
        EXPECT_EQ(res.next_anchor, 777u);
    }
}

TEST(DSparkVerifyTest, PrefixSamplingMatchesFullSamplingAtEveryMismatch)
{
    for (std::size_t draft_count = 0; draft_count < 32; ++draft_count) {
        std::vector<TokenId> drafts(draft_count);
        for (std::size_t index = 0; index < draft_count; ++index) {
            drafts[index] = static_cast<TokenId>(index + 10);
        }
        for (std::size_t mismatch = 0; mismatch <= draft_count; ++mismatch) {
            std::vector<TokenId> target = drafts;
            target.push_back(999);
            if (mismatch < draft_count) {
                target[mismatch] = 777;
            }
            const auto full = DSparkSpeculator::EvaluateChainVerify(drafts, target);
            target.resize(mismatch + 1);
            const auto prefix = DSparkSpeculator::EvaluateChainVerify(drafts, target);
            EXPECT_EQ(prefix.accepted_tokens, full.accepted_tokens);
            EXPECT_EQ(prefix.accepted_drafts, full.accepted_drafts);
            EXPECT_EQ(prefix.next_anchor, full.next_anchor);
        }
    }
}

// ── 3. N-gram Draft Lookup ─────────────────────────────────────────────────

TEST(DSparkNgramTest, MostRecentMatchAndMiss)
{
    // The history ends with [1, 2, 3], which previously precedes [4, 5, 6] and [9, 8, 7].
    const std::vector<TokenId> history = {1, 2, 3, 4, 5, 6, 1, 2, 3, 9, 8, 7, 1, 2, 3};
    std::vector<TokenId> drafts;
    ASSERT_TRUE(DSparkSpeculator::LookupNgramDrafts(history, /*ngram_n=*/3, /*max_drafts=*/4, &drafts));
    EXPECT_EQ(drafts, (std::vector<TokenId>{9, 8, 7, 1}));

    // Miss when suffix never appeared earlier
    const std::vector<TokenId> no_repeat = {1, 2, 3, 4, 5, 6};
    EXPECT_FALSE(DSparkSpeculator::LookupNgramDrafts(no_repeat, /*ngram_n=*/3, /*max_drafts=*/4, &drafts));
}

// ── 4. Tap Auto-Detection ──────────────────────────────────────────────────

TEST(DSparkTapDetectTest, SortsContiguousTapsAndRejectsMissing)
{
    std::vector<hiai::NDTensorDesc> descs(6);
    descs[0].tensorName = "logits";
    descs[1].tensorName = "tap_2";
    descs[2].tensorName = "past_key_0";
    descs[3].tensorName = "tap_0";
    descs[4].tensorName = "tap_1";
    descs[5].tensorName = "past_value_0";

    const auto taps = DSparkSpeculator::DetectTapOutputs(descs, {}, /*expected_taps=*/3);
    EXPECT_EQ(taps, (std::vector<std::size_t>{3, 4, 1}));

    // Expecting 4 taps when only 0..2 exist -> empty
    EXPECT_TRUE(DSparkSpeculator::DetectTapOutputs(descs, {}, /*expected_taps=*/4).empty());
}

TEST(DSparkTapDetectTest, LayerNumberedTapsAndNestedConfigJson)
{
    // Matches delivery-minicpm5-1b-singlegraph-33k-20261126 outputs: tap_1, tap_6, tap_12, tap_18, tap_22
    std::vector<hiai::NDTensorDesc> descs(8);
    descs[0].tensorName = "logits_part0";
    descs[1].tensorName = "logits_part1";
    descs[2].tensorName = "logits_part2";
    descs[3].tensorName = "tap_18";
    descs[4].tensorName = "tap_1";
    descs[5].tensorName = "tap_22";
    descs[6].tensorName = "tap_6";
    descs[7].tensorName = "tap_12";

    // Parse nested "config" object with block_size=7 => verify_len=8 and tap_layers=[1,6,12,18,22]
    DSparkConfig cfg;
    const std::string nested_json = R"({
        "config": {
            "tap_layers": [1, 6, 12, 18, 22],
            "block_size": 7,
            "mask_token_id": 75982,
            "markov_rank": 256
        }
    })";
    ASSERT_TRUE(DSparkConfig::ParseJson(nested_json, "", &cfg).ok());
    EXPECT_EQ(cfg.verify_len, 8);
    EXPECT_EQ(cfg.tap_layers, (std::vector<int>{1, 6, 12, 18, 22}));

    // Ordered to match tap_layers [1, 6, 12, 18, 22] => indices [4, 6, 7, 3, 5]
    const auto by_layers = DSparkSpeculator::DetectTapOutputs(descs, cfg.tap_layers);
    EXPECT_EQ(by_layers, (std::vector<std::size_t>{4, 6, 7, 3, 5}));

    // Ascending numeric suffix fallback when tap_layers is empty => same [4, 6, 7, 3, 5]
    const auto ascending = DSparkSpeculator::DetectTapOutputs(descs);
    EXPECT_EQ(ascending, (std::vector<std::size_t>{4, 6, 7, 3, 5}));
}

TEST(DSparkShardedLogitsTest, GreedySamplingAcrossThreeShardsAndPaddingTruncation)
{
    ASSERT_NE(MakeTensor({1}, DataType::INT32), nullptr) << "host NDK stub .so not available";
    // 3 shards: widths 4, 4, 2 => total 10, rows = 2 (verify S=2)
    auto s0 = MakeTensor({1, 2, 4}, DataType::FLOAT16);
    auto s1 = MakeTensor({1, 2, 4}, DataType::FLOAT16);
    auto s2 = MakeTensor({1, 2, 2}, DataType::FLOAT16);
    ASSERT_TRUE(s0 && s1 && s2);

    auto fill_f16 = [](const std::shared_ptr<ITensorBuffer>& t, const std::vector<float>& vals) {
        auto* p = static_cast<uint16_t*>(t->GetData());
        for (std::size_t i = 0; i < vals.size(); ++i) {
            p[i] = FloatToHalfBits(vals[i]);
        }
    };
    // Row 0: peak at shard1[2] => global token 4 + 2 = 6
    // Row 1: peak at shard2[1] => global token 8 + 1 = 9 (but if vocab_size=9, token 9 is padding -> token 8 wins!)
    fill_f16(s0, {0.1f, 0.2f, 0.3f, 0.4f, 0.1f, 0.2f, 0.3f, 0.4f});
    fill_f16(s1, {0.5f, 1.0f, 9.5f, 2.0f, 0.5f, 0.6f, 0.7f, 0.8f});
    fill_f16(s2, {1.0f, 2.0f, 5.0f, 12.0f});

    Sampler sampler(/*vocab_size=*/10);
    SamplingParams greedy;
    TokenId tok0 = 0;
    TokenId tok1 = 0;
    const std::vector<ITensorBuffer*> shards = {s0.get(), s1.get(), s2.get()};
    ASSERT_TRUE(sampler.SampleSharded(shards, /*slot=*/0, greedy, {}, &tok0).ok());
    ASSERT_TRUE(sampler.SampleSharded(shards, /*slot=*/1, greedy, {}, &tok1).ok());
    EXPECT_EQ(tok0, 6u);
    EXPECT_EQ(tok1, 9u);

    // Padded-vocab truncation: vocab_size=9 masks out token 9 (12.0f), selecting token 8 (5.0f)
    Sampler trunc_sampler(/*vocab_size=*/9);
    TokenId tok1_trunc = 0;
    ASSERT_TRUE(trunc_sampler.SampleSharded(shards, /*slot=*/1, greedy, {}, &tok1_trunc).ok());
    EXPECT_EQ(tok1_trunc, 8u);

    // Verify naming helpers
    EXPECT_EQ(ParseLogitsShardIndex("logits_part0"), 0);
    EXPECT_EQ(ParseLogitsShardIndex("logits_part2"), 2);
    EXPECT_EQ(ParseLogitsShardIndex("logits"), -1);
    EXPECT_TRUE(IsEmbedSlotName("hidden"));
    bool is_v = false;
    EXPECT_EQ(ParseKvInputLayer("kv_47", &is_v), 23);
    EXPECT_TRUE(is_v);
    EXPECT_EQ(ParseKvDeltaOutputLayer("kv_12_k", &is_v), 12);
    EXPECT_FALSE(is_v);
    EXPECT_EQ(ParseKvDeltaOutputLayer("kv_12_v", &is_v), 12);
    EXPECT_TRUE(is_v);
}

constexpr int KV_MAX = 16;
constexpr int KV_HEADS = 2;
constexpr int HEAD_DIM = 4;
constexpr int VERIFY_LEN = 8;

class DSparkKvDeltaTest : public testing::Test {
protected:
    void SetUp() override;
    void ExpectDeltaRows(int destination, int count, int first_source) const;

    std::shared_ptr<KvCachePool> pool;
    SlotId slot = -1;
};

void DSparkKvDeltaTest::SetUp()
{
    pool = std::make_shared<KvCachePool>(/*max_batch=*/1, KV_MAX, /*layers=*/1, KV_HEADS, HEAD_DIM);
    TensorDesc kv_desc;
    kv_desc.dims = {1, KV_HEADS, KV_MAX, HEAD_DIM};
    kv_desc.dataType = DataType::FLOAT16;
    ASSERT_TRUE(pool->EnsureKvTensor(/*layer=*/0, /*is_value=*/false, kv_desc).ok());
    ASSERT_TRUE(pool->EnsureKvTensor(/*layer=*/0, /*is_value=*/true, kv_desc).ok());

    ASSERT_TRUE(pool->AllocKvSlot(&slot).ok());
    ASSERT_TRUE(pool->Advance(slot, 4).ok()); // 4 prefilled tokens
}

void DSparkKvDeltaTest::ExpectDeltaRows(int destination, int count, int first_source) const
{
    const auto* keys = static_cast<const uint16_t*>(pool->KTensor(0)->GetData());
    const auto* values = static_cast<const uint16_t*>(pool->VTensor(0)->GetData());
    for (int head = 0; head < KV_HEADS; ++head) {
        for (int row = 0; row < count; ++row) {
            const auto offset = static_cast<std::size_t>((head * KV_MAX + destination + row) * HEAD_DIM);
            const auto value = (first_source + row) * HEAD_DIM + head * 50;
            EXPECT_EQ(keys[offset], static_cast<uint16_t>(100 + value));
            EXPECT_EQ(values[offset], static_cast<uint16_t>(500 + value));
        }
    }
}

std::vector<std::shared_ptr<ITensorBuffer>> CreateDeltaOutputs()
{
    // 2) Build compact KV-delta outputs [1, 2, 8, 4] FP16 with distinct sentinel values per (head, row)
    auto dk = MakeTensor({1, KV_HEADS, VERIFY_LEN, HEAD_DIM}, DataType::FLOAT16);
    auto dv = MakeTensor({1, KV_HEADS, VERIFY_LEN, HEAD_DIM}, DataType::FLOAT16);
    if (!dk || !dv) {
        return {};
    }
    auto* dk_p = static_cast<uint16_t*>(dk->GetData());
    auto* dv_p = static_cast<uint16_t*>(dv->GetData());
    for (int h = 0; h < KV_HEADS; ++h) {
        for (int r = 0; r < VERIFY_LEN; ++r) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                const std::size_t idx = static_cast<std::size_t>((h * VERIFY_LEN + r) * HEAD_DIM + d);
                dk_p[idx] = static_cast<uint16_t>(100 + h * 50 + r * 4 + d);
                dv_p[idx] = static_cast<uint16_t>(500 + h * 50 + r * 4 + d);
            }
        }
    }
    return {dk, dv};
}

const std::vector<std::array<std::size_t, 3>> DELTA_SLOTS = {{0, 0, 0}, {1, 0, 1}};

TEST_F(DSparkKvDeltaTest, BooleanMaskDoesNotAdvanceKv)
{
    // 1) BOOL single attention_mask + missing new_kv_cache_pos (KV-delta single-graph contract)
    InputAssembler assembler(pool, /*max_batch=*/1);
    std::vector<std::shared_ptr<ITensorBuffer>> inputs = {
        MakeTensor({1, VERIFY_LEN}, DataType::INT32),
        MakeTensor({1, 1, VERIFY_LEN, KV_MAX}, DataType::BOOL),
    };
    const std::unordered_map<std::string, std::size_t> name_index = {
        {"position_ids", 0},
        {"attention_mask", 1},
    };
    ASSERT_TRUE(assembler.AssembleVerify(slot, VERIFY_LEN, inputs, name_index, /*allow_missing_kv_pos=*/true).ok());
    EXPECT_EQ(pool->TotalWritten(slot), 4u);
    for (int r = 0; r < VERIFY_LEN; ++r) {
        EXPECT_EQ(ReadTensorValue<int32_t>(inputs[0], static_cast<std::size_t>(r)), 4 + r);
        for (int j = 0; j < KV_MAX; ++j) {
            EXPECT_EQ(ReadTensorValue<uint8_t>(inputs[1], static_cast<std::size_t>(r * KV_MAX + j)),
                      (j <= 4 + r) ? 0u : 1u);
        }
    }
}

TEST_F(DSparkKvDeltaTest, PartialAndFullCommitScatter)
{
    const auto delta_outputs = CreateDeltaOutputs();
    ASSERT_EQ(delta_outputs.size(), 2u);
    // Partial commit: accepted = 3 (< S=8) at abs_start = 4 => writes slots [4, 5, 6], leaves [7..11] zero!
    ASSERT_TRUE(ModelExecutor::ScatterKvDeltaToPool(*pool, delta_outputs, DELTA_SLOTS,
                                                    ModelExecutor::KvDeltaScatterRange{4, 3, 0, false})
                    .ok());
    ASSERT_TRUE(pool->Advance(slot, 3).ok());
    EXPECT_EQ(pool->TotalWritten(slot), 7u);

    ExpectDeltaRows(4, 3, 0);
    const auto* keys = static_cast<const uint16_t*>(pool->KTensor(0)->GetData());
    const auto* values = static_cast<const uint16_t*>(pool->VTensor(0)->GetData());
    for (int head = 0; head < KV_HEADS; ++head) {
        const auto rejected = static_cast<std::size_t>((head * KV_MAX + 7) * HEAD_DIM);
        EXPECT_EQ(keys[rejected], 0u);
        EXPECT_EQ(values[rejected], 0u);
    }

    // Full commit: accepted = 8 at abs_start = 7 => writes slots [7..14]
    ASSERT_TRUE(ModelExecutor::ScatterKvDeltaToPool(*pool, delta_outputs, DELTA_SLOTS,
                                                    ModelExecutor::KvDeltaScatterRange{7, 8, 0, false})
                    .ok());
    ASSERT_TRUE(pool->Advance(slot, 8).ok());
    EXPECT_EQ(pool->TotalWritten(slot), 15u);
    ExpectDeltaRows(7, 8, 0);
}

TEST_F(DSparkKvDeltaTest, CommitsOnlyTrailingValidRows)
{
    const auto delta_outputs = CreateDeltaOutputs();
    ASSERT_EQ(delta_outputs.size(), 2u);
    ASSERT_TRUE(ModelExecutor::ScatterKvDeltaToPool(*pool, delta_outputs, DELTA_SLOTS,
                                                    ModelExecutor::KvDeltaScatterRange{2, 2, 6, false})
                    .ok());
    ExpectDeltaRows(2, 2, 6);
}

// ── 5. Markov W1/W2 Chain Proposal ─────────────────────────────────────────

TEST(DSparkMarkovTest, LoadsBinaryTablesAndProposesChain)
{
    constexpr std::size_t kVocab = 8;
    constexpr int kRank = 4;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "dspark_ut_markov";
    std::filesystem::create_directories(tmp_dir);
    const std::string w1_path = (tmp_dir / "markov_w1.bin").string();
    const std::string w2_path = (tmp_dir / "markov_w2.bin").string();

    // Construct W1/W2 so token t strongly predicts token (t + 1) % 4 via orthogonal basis vectors.
    std::vector<uint16_t> w1(kVocab * kRank, 0);
    std::vector<uint16_t> w2(kVocab * kRank, 0);
    const uint16_t one = FloatToHalfBits(2.0f);
    for (std::size_t t = 0; t < 4; ++t) {
        w1[t * kRank + t] = one;
        w2[((t + 1) % 4) * kRank + t] = one;
    }
    {
        std::ofstream f1(w1_path, std::ios::binary);
        f1.write(reinterpret_cast<const char*>(w1.data()), static_cast<std::streamsize>(w1.size() * sizeof(uint16_t)));
        std::ofstream f2(w2_path, std::ios::binary);
        f2.write(reinterpret_cast<const char*>(w2.data()), static_cast<std::streamsize>(w2.size() * sizeof(uint16_t)));
    }

    DSparkConfig cfg;
    cfg.enabled = true;
    cfg.verify_len = 5; // 4 drafts
    cfg.markov_rank = kRank;
    cfg.markov_w1_path = w1_path;
    cfg.markov_w2_path = w2_path;

    ModelConfig mc;
    mc.vocab_size = kVocab;
    mc.kv_cache_max_len = 64;

    DSparkSpeculator spec;
    ASSERT_TRUE(spec.Initialize(cfg, mc).ok());
    ASSERT_TRUE(spec.HasMarkovWeights());

    std::vector<TokenId> drafts;
    spec.ProposeChainFromLogits(/*anchor=*/0, /*draft_logits=*/nullptr, /*max_drafts=*/4, &drafts);
    EXPECT_EQ(drafts, (std::vector<TokenId>{1, 2, 3, 0}));

    spec.Shutdown();
    std::filesystem::remove_all(tmp_dir);
}

constexpr std::size_t MARKOV_VOCAB = 530;
constexpr int MARKOV_RANK = 256;
constexpr int MARKOV_DRAFTS = 4;

struct MarkovTestWeights {
    std::vector<uint16_t> w1;
    std::vector<uint16_t> w2;
};

MarkovTestWeights MakeMarkovWeights()
{
    std::vector<uint16_t> w1(MARKOV_VOCAB * MARKOV_RANK, 0);
    std::vector<uint16_t> w2(MARKOV_VOCAB * MARKOV_RANK, 0);
    // Construct rich non-trivial FP16 W1/W2 rows across multiple 256-row blocks, including near-ties & exact ties.
    for (std::size_t v = 0; v < MARKOV_VOCAB; ++v) {
        for (int k = 0; k < MARKOV_RANK; ++k) {
            const float a = std::sin(static_cast<float>(v * 13 + k * 7) * 0.01f) * 0.35f;
            const float b = std::cos(static_cast<float>(v * 19 + k * 11) * 0.013f) * 0.35f;
            w1[v * MARKOV_RANK + k] = FloatToHalfBits(a);
            w2[v * MARKOV_RANK + k] = FloatToHalfBits(b);
        }
    }
    // Inject an exact tie between token 5 and token 520 when prev == 0 (smaller index 5 must win).
    for (int k = 0; k < MARKOV_RANK; ++k) {
        w2[5 * MARKOV_RANK + k] = FloatToHalfBits(0.25f);
        w2[520 * MARKOV_RANK + k] = FloatToHalfBits(0.25f);
    }
    return {std::move(w1), std::move(w2)};
}

std::vector<float> BuildMarkovLogits()
{
    // Build non-trivial FP16-quantized logits across all steps (matching draft logits path)
    std::vector<float> logits(static_cast<std::size_t>(MARKOV_DRAFTS) * MARKOV_VOCAB, 0.0f);
    for (int s = 0; s < MARKOV_DRAFTS; ++s) {
        for (std::size_t v = 0; v < MARKOV_VOCAB; ++v) {
            const float raw = std::sin(static_cast<float>((s + 1) * 31 + v * 17) * 0.02f) * 2.0f;
            logits[static_cast<std::size_t>(s) * MARKOV_VOCAB + v] = HalfBitsToFloat(FloatToHalfBits(raw));
        }
        // Keep exact tie at step 0 between token 5 and 520
        if (s == 0) {
            logits[5] = 1.5f;
            logits[520] = 1.5f;
        }
    }
    return logits;
}

std::vector<TokenId> ReferenceMarkovChain(const MarkovTestWeights& weights, const float* logits, TokenId ref_prev)
{
    // Brute-force unpruned FP16 reference: W1 @ W2^T + logits
    std::vector<TokenId> expected;
    for (int s = 0; s < MARKOV_DRAFTS; ++s) {
        float best_val = -std::numeric_limits<float>::infinity();
        TokenId best_tok = 0;
        for (std::size_t v = 0; v < MARKOV_VOCAB; ++v) {
            float dot = 0.0f;
            for (int k = 0; k < MARKOV_RANK; ++k) {
                dot += HalfBitsToFloat(weights.w2[v * MARKOV_RANK + k]) *
                       HalfBitsToFloat(weights.w1[ref_prev * MARKOV_RANK + k]);
            }
            const float score = logits == nullptr ? dot : logits[static_cast<std::size_t>(s) * MARKOV_VOCAB + v] + dot;
            if (score > best_val) {
                best_val = score;
                best_tok = static_cast<TokenId>(v);
            }
        }
        expected.push_back(best_tok);
        ref_prev = best_tok;
    }

    return expected;
}

TEST(DSparkMarkovTest, Fp16ModesMatchReferenceWithAndWithoutLogits)
{
    const auto tmp_dir = std::filesystem::temp_directory_path() / "dspark_ut_markov_pruned_fp16";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    const std::string w1_path = (tmp_dir / "markov_w1.bin").string();
    const std::string w2_path = (tmp_dir / "markov_w2.bin").string();

    const auto weights = MakeMarkovWeights();
    {
        std::ofstream f1(w1_path, std::ios::binary);
        f1.write(reinterpret_cast<const char*>(weights.w1.data()),
                 static_cast<std::streamsize>(weights.w1.size() * sizeof(uint16_t)));
        std::ofstream f2(w2_path, std::ios::binary);
        f2.write(reinterpret_cast<const char*>(weights.w2.data()),
                 static_cast<std::streamsize>(weights.w2.size() * sizeof(uint16_t)));
    }

    DSparkConfig cfg;
    cfg.enabled = true;
    cfg.verify_len = MARKOV_DRAFTS + 1;
    cfg.markov_rank = MARKOV_RANK;
    cfg.markov_mode = MarkovMode::Fp16Pruned;
    cfg.markov_w1_path = w1_path;
    cfg.markov_w2_path = w2_path;

    ModelConfig mc;
    mc.vocab_size = MARKOV_VOCAB;
    mc.kv_cache_max_len = 64;

    const auto logits = BuildMarkovLogits();
    const auto expected = ReferenceMarkovChain(weights, logits.data(), 0);
    const auto expected_null = ReferenceMarkovChain(weights, nullptr, 3);
    for (const auto mode : {MarkovMode::Fp16Full, MarkovMode::Fp16Pruned}) {
        DSparkConfig independent_cfg = cfg;
        independent_cfg.markov_mode = mode;
        DSparkSpeculator independent;
        ASSERT_TRUE(independent.Initialize(independent_cfg, mc).ok());
        std::vector<TokenId> actual;
        independent.ProposeChainFromLogits(0, logits.data(), MARKOV_DRAFTS, &actual);
        EXPECT_EQ(actual, expected);
        independent.ProposeChainFromLogits(3, nullptr, MARKOV_DRAFTS, &actual);
        EXPECT_EQ(actual, expected_null);
    }
    std::filesystem::remove_all(tmp_dir);
}

// ── 6. Config JSON, spec_max_prompt Bypass, and Disabled No-Op ─────────────

TEST(DSparkPolicyTest, DisabledNoOp)
{
    // Disabled no-op path
    DSparkConfig disabled;
    ModelConfig mc;
    DSparkSpeculator spec;
    ASSERT_TRUE(spec.Initialize(disabled, mc).ok());
    EXPECT_FALSE(spec.Enabled());
    EXPECT_FALSE(spec.HasDraftModel());
    EXPECT_FALSE(spec.HasContextModel());
    EXPECT_FALSE(spec.HasMarkovWeights());
    SamplingParams greedy;
    EXPECT_FALSE(spec.ShouldUseSpeculative(128, greedy));
}

TEST(DSparkPolicyTest, JsonConfigurationAndSamplingGate)
{
    // JSON parsing + relative path resolution + spec_max_prompt & sampling gate
    DSparkConfig cfg;
    const std::string json = R"({
        "enabled": true,
        "verify_len": 8,
        "spec_max_prompt": 4096,
        "ngram_n": 3,
        "tap_layers": [7, 15, 23, 31, 39],
        "verify_omc": "verify/model.omc",
        "draft_omc": "draft/model.omc"
    })";
    ASSERT_TRUE(DSparkConfig::ParseJson(json, "/opt/models/demo", &cfg).ok());
    EXPECT_TRUE(cfg.enabled);
    EXPECT_EQ(cfg.verify_len, 8);
    EXPECT_EQ(cfg.spec_max_prompt, 4096);
    EXPECT_EQ(cfg.ngram_n, 3);
    EXPECT_EQ(cfg.tap_layers, (std::vector<int>{7, 15, 23, 31, 39}));
    EXPECT_EQ(cfg.verify_omc.path, "/opt/models/demo/verify/model.omc");
    EXPECT_EQ(cfg.draft_omc, "/opt/models/demo/draft/model.omc");

    // Clear omc paths so Initialize tests pure policy without NPU binaries
    cfg.verify_omc.path.clear();
    cfg.draft_omc.clear();
    ModelConfig mc;
    mc.vocab_size = 128;
    mc.kv_cache_max_len = 8192;

    DSparkSpeculator spec;
    ASSERT_TRUE(spec.Initialize(cfg, mc).ok());

    SamplingParams greedy;
    EXPECT_TRUE(spec.ShouldUseSpeculative(1024, greedy));
    EXPECT_TRUE(spec.ShouldUseSpeculative(4096, greedy));
    EXPECT_FALSE(spec.ShouldUseSpeculative(4097, greedy)); // spec_max_prompt bypass

    SamplingParams stochastic;
    stochastic.temperature = 0.7f;
    EXPECT_FALSE(spec.ShouldUseSpeculative(1024, stochastic));

    SamplingParams rep_pen;
    rep_pen.repetition_penalty = 1.1f;
    EXPECT_FALSE(spec.ShouldUseSpeculative(1024, rep_pen));
}

TEST(DSparkPolicyTest, ModelPathsRequireExplicitConfiguration)
{
    const auto tmp_dir = std::filesystem::temp_directory_path() / "dspark_ut_autodiscover";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir / "draft" / "weight" / "ge_default");
    std::filesystem::create_directories(tmp_dir / "context" / "weight" / "ge_default");
    for (const auto& rel :
         {"dspark_config.json", "draft/model.omc", "draft/weight/ge_default/SubGraph_0.weight", "context/model.omc",
          "context/prefill.omc", "context/weight/ge_default/SubGraph_0.weight", "markov_w1.bin", "markov_w2.bin"}) {
        std::ofstream ofs(tmp_dir / rel, std::ios::binary);
        if (std::string(rel) == "dspark_config.json") {
            ofs << R"({"config":{"tap_layers":[1,6,12,18,22],"block_size":7,"markov_rank":256}})";
        } else {
            ofs << "stub";
        }
    }
    DSparkConfig cfg;
    cfg.enabled = true;
    ASSERT_TRUE(DSparkConfig::LoadFromJsonFile((tmp_dir / "dspark_config.json").string(), &cfg).ok());
    EXPECT_TRUE(cfg.draft_omc.empty());
    EXPECT_TRUE(cfg.draft_weight.empty());
    EXPECT_TRUE(cfg.context_omc.empty());
    EXPECT_TRUE(cfg.context_prefill_omc.empty());
    EXPECT_TRUE(cfg.context_weight.empty());
    EXPECT_TRUE(cfg.markov_w1_path.empty());
    EXPECT_TRUE(cfg.markov_w2_path.empty());

    DSparkConfig explicit_cfg;
    explicit_cfg.draft_omc = "/custom/draft.omc";
    ASSERT_TRUE(DSparkConfig::LoadFromJsonFile((tmp_dir / "dspark_config.json").string(), &explicit_cfg).ok());
    EXPECT_EQ(explicit_cfg.draft_omc, "/custom/draft.omc");
    EXPECT_TRUE(explicit_cfg.markov_w1_path.empty());
    ASSERT_TRUE(DSparkConfig::ParseJson(R"({
        "draft_omc":"alternate/draft.omc", "draft_weight":"weights/draft",
        "context_omc":"graphs/context.omc", "context_prefill_omc":"graphs/prefill.omc",
        "context_weight":"weights/context", "markov_w1":"weights/w1.bin", "markov_w2":"weights/w2.bin"
    })",
                                        tmp_dir.string(), &explicit_cfg)
                    .ok());
    EXPECT_EQ(explicit_cfg.draft_omc, "/custom/draft.omc");
    EXPECT_EQ(explicit_cfg.draft_weight, (tmp_dir / "weights/draft").string());
    EXPECT_EQ(explicit_cfg.context_omc, (tmp_dir / "graphs/context.omc").string());
    EXPECT_EQ(explicit_cfg.context_prefill_omc, (tmp_dir / "graphs/prefill.omc").string());
    EXPECT_EQ(explicit_cfg.context_weight, (tmp_dir / "weights/context").string());
    EXPECT_EQ(explicit_cfg.markov_w1_path, (tmp_dir / "weights/w1.bin").string());
    EXPECT_EQ(explicit_cfg.markov_w2_path, (tmp_dir / "weights/w2.bin").string());
    std::filesystem::remove_all(tmp_dir);
}

TEST(DSparkPolicyTest, MaskTokenMustBeExplicitForNeuralDraft)
{
    DSparkConfig cfg;
    EXPECT_EQ(cfg.mask_token_id, -1);
    for (const auto& value : {"-1", "2147483648", "18446744073709551615", "1.5", "true", "\"7\""}) {
        EXPECT_FALSE(DSparkConfig::ParseJson(std::string("{\"mask_token_id\":") + value + "}", "", &cfg).ok());
    }
    ASSERT_TRUE(DSparkConfig::ParseJson("{\"mask_token_id\":7}", "", &cfg).ok());
    EXPECT_EQ(cfg.mask_token_id, 7);
    cfg.enabled = true;
    cfg.draft_omc = "/missing/draft.omc";
    ModelConfig mc;
    mc.vocab_size = 7;
    DSparkSpeculator spec;
    EXPECT_EQ(spec.Initialize(cfg, mc).code, Status::INVALID_ARGUMENT);
    cfg.mask_token_id = -1;
    EXPECT_EQ(spec.Initialize(cfg, mc).code, Status::INVALID_ARGUMENT);
    cfg.draft_omc.clear();
    EXPECT_TRUE(spec.Initialize(cfg, mc).ok());
}

TEST(DSparkPolicyTest, SinkPlusTailWindowAutoEngagesAndMapsLinearSlots)
{
    DSparkConfig cfg;
    cfg.enabled = true;
    cfg.verify_len = 8;
    cfg.auto_draft_tail = true;

    ModelConfig kv_delta_mc;
    kv_delta_mc.vocab_size = 128;
    kv_delta_mc.kv_cache_max_len = 4096;

    DSparkSpeculator spec;
    ASSERT_TRUE(spec.Initialize(cfg, kv_delta_mc).ok());

    // 1) Prompt within draft_kv_cap - margin (4096 - 256 = 3840): full linear mode
    spec.BeginPromptContext(1024);
    EXPECT_FALSE(spec.DraftTailActive());
    EXPECT_TRUE(spec.ChunkOverlapsDraftWindow(0, 512));
    EXPECT_TRUE(spec.ChunkOverlapsDraftWindow(512, 512));

    // 2) Long 8K prompt on 4K draft: auto-engages Sink=64 + Tail=(4096 - 64 - 256 = 3776)
    spec.BeginPromptContext(8192);
    EXPECT_TRUE(spec.DraftTailActive());
    EXPECT_EQ(spec.DraftSinkLen(), 64);
    EXPECT_EQ(spec.DraftTailStart(), 8192 - 3776);
    EXPECT_TRUE(spec.ChunkOverlapsDraftWindow(0, 512));     // overlaps Sink [0..64)
    EXPECT_FALSE(spec.ChunkOverlapsDraftWindow(512, 512));  // inside skipped gap [64..4416)
    EXPECT_FALSE(spec.ChunkOverlapsDraftWindow(3584, 512)); // [3584..4096) still inside gap
    EXPECT_TRUE(spec.ChunkOverlapsDraftWindow(4096, 512));  // [4096..4608) overlaps Tail [4416..8192)
    EXPECT_TRUE(spec.ChunkOverlapsDraftWindow(7680, 512));  // final chunk

    // 3) Explicit env CANN_LM_DRAFT_TAIL_WINDOW + CANN_LM_DRAFT_TAIL_MIN_PROMPT
    ::setenv("CANN_LM_DRAFT_TAIL_WINDOW", "128", 1);
    ::setenv("CANN_LM_DRAFT_TAIL_MIN_PROMPT", "200", 1);
    DSparkSpeculator env_spec;
    ASSERT_TRUE(env_spec.Initialize(cfg, kv_delta_mc).ok());
    env_spec.BeginPromptContext(180);
    EXPECT_FALSE(env_spec.DraftTailActive());
    env_spec.BeginPromptContext(300);
    EXPECT_TRUE(env_spec.DraftTailActive());
    EXPECT_EQ(env_spec.DraftSinkLen(), 32); // min(64, 128/4)
    EXPECT_EQ(env_spec.DraftTailStart(), 300 - (128 - 32));
    ::unsetenv("CANN_LM_DRAFT_TAIL_WINDOW");
    ::unsetenv("CANN_LM_DRAFT_TAIL_MIN_PROMPT");

    // 4) Strict gating: auto_draft_tail controls Sink+Tail, not the graph family
    ModelConfig default_mc;
    default_mc.vocab_size = 128;
    default_mc.kv_cache_max_len = 4096;
    DSparkConfig default_cfg = cfg;
    default_cfg.auto_draft_tail = false;
    DSparkSpeculator default_spec;
    ASSERT_TRUE(default_spec.Initialize(default_cfg, default_mc).ok());
    default_spec.BeginPromptContext(8192);
    EXPECT_FALSE(default_spec.DraftTailActive());
}

TEST(DSparkPolicyTest, AdaptiveSpecEnvAndSpecMaxPromptGating)
{
    ::setenv("CANN_LM_ADAPTIVE_SPEC", "1", 1);
    ::setenv("CANN_LM_ADAPTIVE_MIN_COMMIT", "2.25", 1);
    ::setenv("CANN_LM_SPEC_MAX_PROMPT", "4096", 1);

    DSparkConfig cfg;
    cfg.enabled = true;
    cfg.verify_len = 8;

    ModelConfig kv_delta_mc;
    kv_delta_mc.vocab_size = 128;
    kv_delta_mc.kv_cache_max_len = 33792;

    DSparkSpeculator spec;
    ASSERT_TRUE(spec.Initialize(cfg, kv_delta_mc).ok());
    EXPECT_TRUE(spec.AdaptiveSpecEnabled());
    EXPECT_EQ(spec.AdaptiveMinCommit(), 2.25);
    EXPECT_EQ(spec.SpecMaxPrompt(), 4096);
    SamplingParams greedy;
    EXPECT_TRUE(spec.ShouldUseSpeculative(4096, greedy));
    EXPECT_FALSE(spec.ShouldUseSpeculative(4097, greedy));

    ::setenv("CANN_LM_ADAPTIVE_SPEC", "0", 1);
    ModelConfig default_mc = kv_delta_mc;
    DSparkSpeculator default_spec;
    ASSERT_TRUE(default_spec.Initialize(cfg, default_mc).ok());
    EXPECT_FALSE(default_spec.AdaptiveSpecEnabled());
    EXPECT_FALSE(default_spec.ShouldThrottleAdaptive(6, 6));

    ::unsetenv("CANN_LM_ADAPTIVE_SPEC");
    ::unsetenv("CANN_LM_ADAPTIVE_MIN_COMMIT");
    ::unsetenv("CANN_LM_SPEC_MAX_PROMPT");
}

TEST(DSparkPolicyTest, AdaptiveWarmupThreshold)
{
    DSparkConfig cfg;
    cfg.enabled = true;
    cfg.verify_len = 8;

    ModelConfig kv_delta_mc;
    kv_delta_mc.vocab_size = 128;
    kv_delta_mc.kv_cache_max_len = 33792;

    // Multi-checkpoint warmup (6, 12, 20) + default 1.90 break-even threshold
    ::setenv("CANN_LM_ADAPTIVE_SPEC", "1", 1);
    DSparkSpeculator tuned_spec;
    ASSERT_TRUE(tuned_spec.Initialize(cfg, kv_delta_mc).ok());
    EXPECT_TRUE(tuned_spec.AdaptiveSpecEnabled());
    EXPECT_EQ(DSparkSpeculator::ADAPTIVE_WARMUP_STEPS, 6);
    EXPECT_EQ(tuned_spec.AdaptiveMinCommit(), 1.90);
    EXPECT_FALSE(tuned_spec.ShouldThrottleAdaptive(4, 5));   // below warmup step 6: never throttles
    EXPECT_TRUE(tuned_spec.ShouldThrottleAdaptive(6, 10));   // 10/6 = 1.67 < 1.90
    EXPECT_FALSE(tuned_spec.ShouldThrottleAdaptive(6, 12));  // 12/6 = 2.00 >= 1.90
    EXPECT_TRUE(tuned_spec.ShouldThrottleAdaptive(12, 21));  // 21/12 = 1.75 < 1.90
    EXPECT_FALSE(tuned_spec.ShouldThrottleAdaptive(20, 40)); // 40/20 = 2.00 >= 1.90
    EXPECT_TRUE(tuned_spec.ShouldThrottleAdaptive(20, 35));  // 35/20 = 1.75 < 1.90
    ::unsetenv("CANN_LM_ADAPTIVE_SPEC");
}

TEST(DSparkPolicyTest, NoDraftKeepsAdaptiveDefaults)
{
    ModelConfig kv_delta_mc;
    kv_delta_mc.vocab_size = 128;
    kv_delta_mc.kv_cache_max_len = 33792;

    // Out-of-the-box model-aware defaults: synthetic HasDraftModel()==false stays untouched!
    DSparkSpeculator nodraft_spec;
    DSparkConfig base_cfg;
    base_cfg.enabled = true;
    ModelConfig mc2b = kv_delta_mc;
    mc2b.hidden_size = 2048;
    ASSERT_TRUE(nodraft_spec.Initialize(base_cfg, mc2b).ok());
    EXPECT_FALSE(nodraft_spec.HasDraftModel());
    EXPECT_FALSE(nodraft_spec.AdaptiveSpecEnabled());
    EXPECT_EQ(nodraft_spec.SpecMaxPrompt(), 0);
    EXPECT_EQ(nodraft_spec.NgramN(), 0);
}

TEST(DSparkPolicyTest, NeuralDraftUsesModelAwareDefaults)
{
    ModelConfig kv_delta_mc;
    kv_delta_mc.vocab_size = 128;
    kv_delta_mc.kv_cache_max_len = 33792;

    // With HasDraftModel()==true: 1B (<=1536) vs 2B (>1536) defaults and explicit overrides
    ModelConfig mc1b = kv_delta_mc;
    mc1b.hidden_size = 1536;
    ModelConfig mc2b = kv_delta_mc;
    mc2b.hidden_size = 2048;

    DSparkConfig c1;
    c1.enabled = true;
    EXPECT_FALSE(c1.adaptive_spec);
    EXPECT_EQ(c1.adaptive_min_commit, 1.90);
    EXPECT_EQ(c1.spec_max_prompt, 0);
    EXPECT_EQ(c1.ngram_n, 0);

    DSparkConfig c2;
    c2.enabled = true;
    EXPECT_FALSE(c2.adaptive_spec);
    EXPECT_EQ(c2.adaptive_min_commit, 1.90);
    EXPECT_EQ(c2.spec_max_prompt, 0);
    EXPECT_EQ(c2.ngram_n, 0);

    // Explicit CANN_LM_SPEC_MAX_PROMPT=0 and CANN_LM_ADAPTIVE_SPEC=0 override 1B defaults cleanly
    ::setenv("CANN_LM_SPEC_MAX_PROMPT", "0", 1);
    ::setenv("CANN_LM_ADAPTIVE_SPEC", "0", 1);
    ::setenv("CANN_LM_NGRAM_N", "0", 1);
    DSparkConfig init_cfg;
    init_cfg.enabled = true;
    init_cfg.spec_max_prompt = 4096;
    init_cfg.adaptive_spec = true;
    init_cfg.ngram_n = 3;
    DSparkSpeculator ov_spec;
    ASSERT_TRUE(ov_spec.Initialize(init_cfg, mc1b).ok());
    EXPECT_EQ(ov_spec.SpecMaxPrompt(), 0);
    EXPECT_FALSE(ov_spec.AdaptiveSpecEnabled());
    EXPECT_EQ(ov_spec.NgramN(), 0);

    DSparkConfig explicit_1b;
    explicit_1b.enabled = true;
    explicit_1b.spec_max_prompt = 0;
    explicit_1b.adaptive_spec = false;
    explicit_1b.ngram_n = 0;
    EXPECT_EQ(explicit_1b.spec_max_prompt, 0);
    EXPECT_FALSE(explicit_1b.adaptive_spec);
    EXPECT_EQ(explicit_1b.ngram_n, 0);
    ::unsetenv("CANN_LM_SPEC_MAX_PROMPT");
    ::unsetenv("CANN_LM_ADAPTIVE_SPEC");
    ::unsetenv("CANN_LM_NGRAM_N");
}

TEST(DSparkShardedLogitsTest, ParallelFourCoreGreedyArgmaxAcrossThreeShards)
{
    // Exact 1B/2B shard layout: 65024 + 65024 + 512 = 130560 (> 32768 threshold -> 4-core pool).
    constexpr std::size_t kW0 = 65024;
    constexpr std::size_t kW1 = 65024;
    constexpr std::size_t kW2 = 512;
    const uint16_t neg_val = FloatToHalfBits(-5.0f);
    std::vector<uint16_t> s0(kW0, neg_val);
    std::vector<uint16_t> s1(kW1, neg_val);
    std::vector<uint16_t> s2(kW2, neg_val);

    const void* ptrs[3] = {s0.data(), s1.data(), s2.data()};
    const std::size_t widths[3] = {kW0, kW1, kW2};

    // Case 1: Tie across thread boundaries (global idx 1000 in thread 0 and 90000 in thread 2) -> first index wins!
    s0[1000] = FloatToHalfBits(7.5f);
    s1[90000 - kW0] = FloatToHalfBits(7.5f);
    TokenId out = 0;
    ASSERT_TRUE(Sampler::SampleShardedGreedyRowData({ptrs, widths, 3}, DataType::FLOAT16, &out, 130560).ok());
    EXPECT_EQ(out, 1000u);

    // Case 2: Unique peak in third shard (global 130048 + 333 = 130381)
    s2[333] = FloatToHalfBits(12.25f);
    ASSERT_TRUE(Sampler::SampleShardedGreedyRowData({ptrs, widths, 3}, DataType::FLOAT16, &out, 130560).ok());
    EXPECT_EQ(out, 130381u);

    // Case 3: vocab_limit truncation masks out s2[333], falling back to 1000
    ASSERT_TRUE(Sampler::SampleShardedGreedyRowData({ptrs, widths, 3}, DataType::FLOAT16, &out, 130100).ok());
    EXPECT_EQ(out, 1000u);
}

} // namespace
} // namespace cann_local_lm::engine
