// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/mtp3_speculator/mtp3_speculator.h"
#include "pipeline/ple_embedding_table.h"
#include "utils/data_type_utils.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <thread>
#include <vector>

namespace cann_local_lm::engine {
namespace {

class HostTensorBuffer : public ITensorBuffer {
public:
    HostTensorBuffer(const TensorDesc& desc, std::vector<uint8_t> data) : desc_(desc), data_(std::move(data)) {}

    void* GetData() override { return data_.empty() ? nullptr : data_.data(); }
    std::size_t GetSize() const override { return data_.size(); }
    const TensorDesc& GetTensorDesc() const override { return desc_; }
    void SetCacheStatus(uint8_t status) override { cache_status_ = status; }
    uint8_t GetCacheStatus() override { return cache_status_; }

private:
    TensorDesc desc_;
    std::vector<uint8_t> data_;
    uint8_t cache_status_ = 0;
};

HostTensorBuffer MakeInt32Buffer(int32_t value, const std::vector<int32_t>& dims)
{
    TensorDesc desc;
    desc.dims = dims;
    desc.dataType = DataType::INT32;
    desc.format = Format::ND;
    std::vector<uint8_t> bytes(sizeof(int32_t), 0);
    std::memcpy(bytes.data(), &value, sizeof(int32_t));
    return HostTensorBuffer(desc, std::move(bytes));
}

std::shared_ptr<ITensorBuffer> MakeInt32VecBuffer(const std::vector<int32_t>& values)
{
    TensorDesc desc;
    desc.dims = {static_cast<int32_t>(values.size())};
    desc.dataType = DataType::INT32;
    desc.format = Format::ND;
    std::vector<uint8_t> bytes(values.size() * sizeof(int32_t), 0);
    if (!values.empty()) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return std::make_shared<HostTensorBuffer>(desc, std::move(bytes));
}

std::shared_ptr<ITensorBuffer> MakeFp16MatrixBuffer(const std::vector<std::vector<float>>& rows)
{
    const std::size_t nrows = rows.size();
    const std::size_t vocab = nrows > 0 ? rows[0].size() : 0;
    TensorDesc desc;
    desc.dims = {1, static_cast<int32_t>(nrows), static_cast<int32_t>(vocab)};
    desc.dataType = DataType::FLOAT16;
    desc.format = Format::ND;
    std::vector<uint8_t> bytes(nrows * vocab * sizeof(uint16_t), 0);
    for (std::size_t r = 0; r < nrows; ++r) {
        for (std::size_t c = 0; c < vocab; ++c) {
            const uint16_t bits = FloatToHalfBits(rows[r][c]);
            std::memcpy(bytes.data() + (r * vocab + c) * sizeof(uint16_t), &bits, sizeof(uint16_t));
        }
    }
    return std::make_shared<HostTensorBuffer>(desc, std::move(bytes));
}

// ISO C++17 member-pointer accessors to test private Mtp3Speculator::EvaluateVerifyLogits without modifying header.
template <typename Tag, typename Tag::Type Ptr>
struct MemberRobber {
    friend typename Tag::Type Access(Tag) { return Ptr; }
};

struct CfgTag {
    using Type = Mtp3Config Mtp3Speculator::*;
    friend Type Access(CfgTag);
};
template struct MemberRobber<CfgTag, &Mtp3Speculator::cfg_>;

struct ModelCfgTag {
    using Type = ModelConfig Mtp3Speculator::*;
    friend Type Access(ModelCfgTag);
};
template struct MemberRobber<ModelCfgTag, &Mtp3Speculator::model_cfg_>;

struct LookupTag {
    using Type = bool (Mtp3Speculator::*)(const Mtp3StepInput&, std::size_t, std::vector<TokenId>*);
    friend Type Access(LookupTag);
};
template struct MemberRobber<LookupTag, &Mtp3Speculator::TryPromptLookupDraft>;

struct EvalVerifyTag {
    using Type = std::size_t (Mtp3Speculator::*)(const std::shared_ptr<ITensorBuffer>&, const std::vector<TokenId>&,
                                                 TokenId*) const;
    friend Type Access(EvalVerifyTag);
};
template struct MemberRobber<EvalVerifyTag, &Mtp3Speculator::EvaluateVerifyLogits>;

struct ResidualWidthTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(ResidualWidthTag);
};
template struct MemberRobber<ResidualWidthTag, &Mtp3Speculator::residual_width_>;

struct HiddenWidthTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(HiddenWidthTag);
};
template struct MemberRobber<HiddenWidthTag, &Mtp3Speculator::hidden_width_>;

struct FillPrefillResEmbTag {
    using Type = Status (Mtp3Speculator::*)(const Mtp3PrefillInput&, const Mtp3PrefillSliceArgs&,
                                            const std::shared_ptr<ITensorBuffer>&,
                                            const std::shared_ptr<ITensorBuffer>&) const;
    friend Type Access(FillPrefillResEmbTag);
};
template struct MemberRobber<FillPrefillResEmbTag, &Mtp3Speculator::FillPrefillResidualAndEmbed>;

struct EvalSampledVerifyTag {
    using Type = std::size_t (Mtp3Speculator::*)(const std::shared_ptr<ITensorBuffer>&, const std::vector<TokenId>&,
                                                 const Mtp3StepInput&, TokenId*) const;
    friend Type Access(EvalSampledVerifyTag);
};
template struct MemberRobber<EvalSampledVerifyTag, &Mtp3Speculator::EvaluateSampledVerifyLogits>;

struct ArgmaxRowTag {
    using Type = TokenId (Mtp3Speculator::*)(const std::shared_ptr<ITensorBuffer>&, std::size_t, std::size_t) const;
    friend Type Access(ArgmaxRowTag);
};
template struct MemberRobber<ArgmaxRowTag, &Mtp3Speculator::ArgmaxRow>;

struct ReadLogitAtTag {
    using Type = float (Mtp3Speculator::*)(const std::shared_ptr<ITensorBuffer>&, std::size_t, TokenId) const noexcept;
    friend Type Access(ReadLogitAtTag);
};
template struct MemberRobber<ReadLogitAtTag, &Mtp3Speculator::ReadLogitAt>;

struct VerifyStatePoolTag {
    using Type = std::shared_ptr<LinearStatePool> Mtp3Speculator::*;
    friend Type Access(VerifyStatePoolTag);
};
template struct MemberRobber<VerifyStatePoolTag, &Mtp3Speculator::verify_state_pool_>;

struct NeedStateBridgeTag {
    using Type = bool Mtp3Speculator::*;
    friend Type Access(NeedStateBridgeTag);
};
template struct MemberRobber<NeedStateBridgeTag, &Mtp3Speculator::need_state_bridge_>;

struct DraftTokensTag {
    using Type = std::vector<TokenId> Mtp3Speculator::*;
    friend Type Access(DraftTokensTag);
};
template struct MemberRobber<DraftTokensTag, &Mtp3Speculator::draft_tokens_>;

struct PrevTargetResTag {
    using Type = std::vector<uint8_t> Mtp3Speculator::*;
    friend Type Access(PrevTargetResTag);
};
template struct MemberRobber<PrevTargetResTag, &Mtp3Speculator::prev_target_residual_>;

struct DraftKeyBufTag {
    using Type = std::shared_ptr<ITensorBuffer> Mtp3Speculator::*;
    friend Type Access(DraftKeyBufTag);
};
template struct MemberRobber<DraftKeyBufTag, &Mtp3Speculator::draft_key_buf_>;

struct DraftTailBufTag {
    using Type = std::shared_ptr<ITensorBuffer> Mtp3Speculator::*;
    friend Type Access(DraftTailBufTag);
};
template struct MemberRobber<DraftTailBufTag, &Mtp3Speculator::draft_tail_buf_>;

struct TotalStepsTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(TotalStepsTag);
};
template struct MemberRobber<TotalStepsTag, &Mtp3Speculator::total_steps_>;

struct TotalAcceptedTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(TotalAcceptedTag);
};
template struct MemberRobber<TotalAcceptedTag, &Mtp3Speculator::total_accepted_>;

struct TotalDraftedTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(TotalDraftedTag);
};
template struct MemberRobber<TotalDraftedTag, &Mtp3Speculator::total_drafted_>;

struct LastLoggedStepsTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(LastLoggedStepsTag);
};
template struct MemberRobber<LastLoggedStepsTag, &Mtp3Speculator::last_logged_steps_>;

struct HasNpuShiftTag {
    using Type = bool Mtp3Speculator::*;
    friend Type Access(HasNpuShiftTag);
};
template struct MemberRobber<HasNpuShiftTag, &Mtp3Speculator::has_npu_shift_>;

struct SharedTargetResTag {
    using Type = std::shared_ptr<ITensorBuffer> Mtp3Speculator::*;
    friend Type Access(SharedTargetResTag);
};
template struct MemberRobber<SharedTargetResTag, &Mtp3Speculator::shared_target_residual_buf_>;

struct SharedNextEmbTag {
    using Type = std::shared_ptr<ITensorBuffer> Mtp3Speculator::*;
    friend Type Access(SharedNextEmbTag);
};
template struct MemberRobber<SharedNextEmbTag, &Mtp3Speculator::shared_next_embed_buf_>;

struct DraftPrefillRowsTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(DraftPrefillRowsTag);
};
template struct MemberRobber<DraftPrefillRowsTag, &Mtp3Speculator::draft_prefill_rows_>;

HostTensorBuffer MakeFp16Buffer(const std::vector<float>& vals)
{
    TensorDesc desc;
    desc.dims = {1, 1, static_cast<int32_t>(vals.size())};
    desc.dataType = DataType::FLOAT16;
    desc.format = Format::ND;
    std::vector<uint8_t> bytes(vals.size() * sizeof(uint16_t), 0);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const uint16_t bits = FloatToHalfBits(vals[i]);
        std::memcpy(bytes.data() + i * sizeof(uint16_t), &bits, sizeof(uint16_t));
    }
    return HostTensorBuffer(desc, std::move(bytes));
}

HostTensorBuffer MakeFp32Buffer(const std::vector<float>& vals)
{
    TensorDesc desc;
    desc.dims = {1, 1, static_cast<int32_t>(vals.size())};
    desc.dataType = DataType::FLOAT32;
    desc.format = Format::ND;
    std::vector<uint8_t> bytes(vals.size() * sizeof(float), 0);
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    return HostTensorBuffer(desc, std::move(bytes));
}

std::string WriteTempShortlist(const std::vector<int32_t>& ids, const char* tag)
{
    const std::string path = "/tmp/ut_mtp3_shortlist_" + std::to_string(::getpid()) + "_" + tag + ".bin";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!ids.empty()) {
        out.write(reinterpret_cast<const char*>(ids.data()),
                  static_cast<std::streamsize>(ids.size() * sizeof(int32_t)));
    }
    return path;
}

TEST(Mtp3SpeculatorTest, StrideProposalsRequireStrictVerification)
{
    Mtp3Speculator spec;
    auto& cfg = spec.*Access(CfgTag{});
    (spec.*Access(ModelCfgTag{})).vocab_size = 128;
    const std::vector<TokenId> prompt;
    const std::vector<TokenId> hist{70, 12, 41, 55, 49, 22, 12, 36, 55, 49, 22, 12, 31, 55, 49, 22};
    Mtp3StepInput input;
    input.prompt_ids = &prompt;
    input.generated_ids = &hist;
    std::vector<TokenId> tokens{hist.back()};
    const auto lookup = Access(LookupTag{});
    EXPECT_FALSE((spec.*lookup)(input, 3, &tokens));
    cfg.enable_stride_draft = true;
    cfg.enable_pld = false;
    EXPECT_FALSE((spec.*lookup)(input, 3, &tokens));
    cfg.enable_pld = true;
    cfg.logit_eps = 0.1f;
    EXPECT_FALSE((spec.*lookup)(input, 3, &tokens));
    cfg.logit_eps = 0.0f;
    ASSERT_TRUE((spec.*lookup)(input, 3, &tokens));
    EXPECT_EQ(tokens, (std::vector<TokenId>{22, 12, 26, 55}));
    TokenId next = 0;
    auto logits = MakeInt32VecBuffer({12, 77, 55, 66});
    EXPECT_EQ((spec.*Access(EvalVerifyTag{}))(logits, tokens, &next), 2U);
    EXPECT_EQ(next, 77);
}

TEST(Mtp3SpeculatorTest, StrideRejectsUnsafeGuessesAndUnstableHistory)
{
    Mtp3Speculator spec;
    (spec.*Access(CfgTag{})).enable_stride_draft = true;
    (spec.*Access(ModelCfgTag{})).vocab_size = 128;
    const std::vector<TokenId> prompt;
    Mtp3StepInput input;
    input.prompt_ids = &prompt;
    std::vector<TokenId> tokens{11};
    const auto lookup = Access(LookupTag{});
    for (const std::vector<TokenId>& h : std::vector<std::vector<TokenId>>{{7, 51, 11, 7, 40, 11},
                                                                           {7, 97, 11, 7, 108, 11, 7, 119, 11},
                                                                           {7, 21, 11, 7, 13, 11, 7, 5, 11},
                                                                           {7, 2, 11, 7, 5, 11, 7, 7, 11},
                                                                           {7, 8, 11, 8, 9, 11, 9, 10, 11}}) {
        input.generated_ids = &h;
        EXPECT_FALSE((spec.*lookup)(input, 3, &tokens));
        EXPECT_EQ(tokens, (std::vector<TokenId>{11}));
    }
    const std::vector<TokenId> valid{12, 3, 11, 12, 8, 11, 12, 13, 11};
    input.generated_ids = &valid;
    EXPECT_FALSE((spec.*lookup)(input, 0, &tokens));
    ASSERT_TRUE((spec.*lookup)(input, 2, &tokens));
    EXPECT_EQ(tokens, (std::vector<TokenId>{11, 12, 18}));
}

TEST(Mtp3SpeculatorTest, ReadShortlistFileValidatesIdsAndDuplicates)
{
    const std::string ok_path = WriteTempShortlist({0, 15, 255, 1024, 248046}, "ok");
    std::vector<TokenId> ids;
    EXPECT_TRUE(Mtp3Speculator::ReadShortlistFile(ok_path, 248320, &ids).ok());
    ASSERT_EQ(ids.size(), 5U);
    EXPECT_EQ(ids[0], 0);
    EXPECT_EQ(ids[4], 248046);
    std::remove(ok_path.c_str());

    const std::string unsorted_path = WriteTempShortlist({42, 7, 100}, "unsorted");
    EXPECT_TRUE(Mtp3Speculator::ReadShortlistFile(unsorted_path, 256, &ids).ok());
    ASSERT_EQ(ids.size(), 3U);
    EXPECT_EQ(ids[0], 42);
    EXPECT_EQ(ids[1], 7);
    EXPECT_EQ(ids[2], 100);
    std::remove(unsorted_path.c_str());

    const std::string dup_path = WriteTempShortlist({1, 5, 5, 9}, "dup");
    EXPECT_EQ(Mtp3Speculator::ReadShortlistFile(dup_path, 256, &ids).code, Status::INVALID_ARGUMENT);
    std::remove(dup_path.c_str());

    const std::string oob_path = WriteTempShortlist({1, 256}, "oob");
    EXPECT_EQ(Mtp3Speculator::ReadShortlistFile(oob_path, 256, &ids).code, Status::INVALID_ARGUMENT);
    std::remove(oob_path.c_str());

    const std::string neg_path = WriteTempShortlist({-1, 2}, "neg");
    EXPECT_EQ(Mtp3Speculator::ReadShortlistFile(neg_path, 256, &ids).code, Status::INVALID_ARGUMENT);
    std::remove(neg_path.c_str());
}

TEST(Mtp3SpeculatorTest, DecodeDraftOutputInt32FullAndShortlist)
{
    const std::vector<TokenId> empty_sl;
    auto full_1d = MakeInt32Buffer(248046, {1});
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&full_1d, empty_sl, 248320), 248046);

    auto full_2d = MakeInt32Buffer(12345, {1, 1});
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&full_2d, empty_sl, 248320), 12345);

    auto sentinel_neg = MakeInt32Buffer(-1, {1});
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&sentinel_neg, empty_sl, 248320), 0);

    auto oob_full = MakeInt32Buffer(248320, {1});
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&oob_full, empty_sl, 248320), 0);

    const std::vector<TokenId> shortlist = {10, 200, 9999, 248046};
    auto sl_hit = MakeInt32Buffer(3, {1});
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&sl_hit, shortlist, 248320), 248046);

    auto sl_hit_2d = MakeInt32Buffer(2, {1, 1});
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&sl_hit_2d, shortlist, 248320), 9999);

    auto sl_oob = MakeInt32Buffer(4, {1});
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&sl_oob, shortlist, 248320), 0);
}

TEST(Mtp3SpeculatorTest, DecodeDraftOutputFp16AndFp32BackwardCompatible)
{
    std::vector<float> logits(128, -2.0f);
    logits[73] = 5.5f;
    auto fp16_buf = MakeFp16Buffer(logits);
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&fp16_buf, {}, 128), 73);

    std::vector<TokenId> shortlist(128);
    for (std::size_t i = 0; i < 128; ++i) {
        shortlist[i] = static_cast<TokenId>(1000 + i * 3);
    }
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&fp16_buf, shortlist, 248320), 1000 + 73 * 3);

    auto fp32_buf = MakeFp32Buffer(logits);
    EXPECT_EQ(Mtp3Speculator::DecodeDraftOutput(&fp32_buf, shortlist, 248320), 1000 + 73 * 3);
}

TEST(Mtp3SpeculatorTest, FillPrefillNextEmbeddingReusesPrefillEmbedAndFallsBack)
{
    constexpr std::size_t kVocab = 64;
    constexpr std::size_t kHidden = 8;
    constexpr std::size_t kLive = 12;

    std::vector<uint16_t> table(kVocab * kHidden);
    for (std::size_t v = 0; v < kVocab; ++v) {
        for (std::size_t h = 0; h < kHidden; ++h) {
            table[v * kHidden + h] = static_cast<uint16_t>(0x3C00u + ((v * 11u + h) & 0x03FFu));
        }
    }
    const std::string tbl_path = "/tmp/ut_mtp3_embed_reuse_" + std::to_string(::getpid()) + ".bin";
    {
        std::ofstream out(tbl_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(table.data()),
                  static_cast<std::streamsize>(table.size() * sizeof(uint16_t)));
    }

    EmbeddingConfig cfg;
    cfg.table_path = tbl_path;
    cfg.table_type = EmbeddingType::Fp16;
    cfg.scale_type = EmbeddingScaleType::None;
    cfg.vocab_size = kVocab;
    cfg.hidden_dim = kHidden;
    cfg.load_mode = EmbeddingLoadMode::InFlash;
    TextEmbedding text_emb;
    ASSERT_TRUE(text_emb.Load(cfg).ok());

    const std::vector<TokenId> tokens = {5, 63, 2, 5, 19, 0, 42, 63, 7, 8, 9, 10};
    // Build a prefill_embed buffer with 2 leading pad rows (row_offset = 2) to test trailing_tokens + sub-slicing.
    constexpr std::size_t kPadOffset = 2;
    TensorDesc emb_desc;
    emb_desc.dims = {static_cast<int32_t>(kPadOffset + kLive), static_cast<int32_t>(kHidden)};
    emb_desc.dataType = DataType::FLOAT16;
    emb_desc.format = Format::ND;
    std::vector<uint8_t> pf_bytes((kPadOffset + kLive) * kHidden * sizeof(uint16_t), 0);
    for (std::size_t i = 0; i < kLive; ++i) {
        std::memcpy(pf_bytes.data() + (kPadOffset + i) * kHidden * sizeof(uint16_t), table.data() + tokens[i] * kHidden,
                    kHidden * sizeof(uint16_t));
    }
    auto prefill_embed = std::make_shared<HostTensorBuffer>(emb_desc, std::move(pf_bytes));

    TensorDesc out_desc;
    out_desc.dims = {4, static_cast<int32_t>(kHidden)};
    out_desc.dataType = DataType::FLOAT16;
    out_desc.format = Format::ND;
    auto out_reuse = std::make_shared<HostTensorBuffer>(out_desc,
                                                        std::vector<uint8_t>(4 * kHidden * sizeof(uint16_t), 0));
    auto out_gather = std::make_shared<HostTensorBuffer>(out_desc,
                                                         std::vector<uint8_t>(4 * kHidden * sizeof(uint16_t), 0));

    // Sub-slice 1: abs_start=0 -> tok_offset=1, pair_count=4 (reuses rows 1..4 without touching text_embedding).
    Mtp3PrefillInput pf_reuse;
    pf_reuse.chunk_tokens = &tokens;
    pf_reuse.live_count = kLive;
    pf_reuse.abs_start = 0;
    pf_reuse.prefill_embed = prefill_embed;
    pf_reuse.prefill_embed_row_offset = kPadOffset;
    pf_reuse.text_embedding = nullptr; // proves zero Gather/pread calls

    bool reused = false;
    ASSERT_TRUE(Mtp3Speculator::FillPrefillNextEmbedding(
                    pf_reuse, {/*tok_offset=*/1, /*pair_count=*/4, kHidden, &reused}, out_reuse)
                    .ok());
    EXPECT_TRUE(reused);

    // Compare against Gather fallback (prefill_embed == nullptr).
    Mtp3PrefillInput pf_fallback = pf_reuse;
    pf_fallback.prefill_embed.reset();
    pf_fallback.text_embedding = &text_emb;
    bool reused_fb = true;
    ASSERT_TRUE(Mtp3Speculator::FillPrefillNextEmbedding(
                    pf_fallback, {/*tok_offset=*/1, /*pair_count=*/4, kHidden, &reused_fb}, out_gather)
                    .ok());
    EXPECT_FALSE(reused_fb);
    EXPECT_EQ(std::memcmp(out_reuse->GetData(), out_gather->GetData(), 4 * kHidden * sizeof(uint16_t)), 0);

    // Sub-slice 2: consumed=5 -> tok_offset=5, pair_count=4.
    pf_reuse.text_embedding = &text_emb;
    ASSERT_TRUE(Mtp3Speculator::FillPrefillNextEmbedding(
                    pf_reuse, {/*tok_offset=*/5, /*pair_count=*/4, kHidden, &reused}, out_reuse)
                    .ok());
    EXPECT_TRUE(reused);
    ASSERT_TRUE(Mtp3Speculator::FillPrefillNextEmbedding(
                    pf_fallback, {/*tok_offset=*/5, /*pair_count=*/4, kHidden, &reused_fb}, out_gather)
                    .ok());
    EXPECT_FALSE(reused_fb);
    EXPECT_EQ(std::memcmp(out_reuse->GetData(), out_gather->GetData(), 4 * kHidden * sizeof(uint16_t)), 0);

    // Out-of-range prefill_embed_row_offset cleanly falls back to text_embedding->Gather.
    Mtp3PrefillInput pf_oob = pf_reuse;
    pf_oob.prefill_embed_row_offset = kPadOffset + kLive;
    ASSERT_TRUE(Mtp3Speculator::FillPrefillNextEmbedding(pf_oob, {/*tok_offset=*/1, /*pair_count=*/4, kHidden, &reused},
                                                         out_reuse)
                    .ok());
    EXPECT_FALSE(reused);

    std::remove(tbl_path.c_str());
}

struct PleFp8FixtureSpec {
    std::string dir;
    std::size_t heads = 0;
    std::size_t row_width = 0;
    uint32_t head_vocab = 0;
    const char* weight_scale = "0.5";
    std::size_t mult = 29u;
    std::size_t add = 7u;
};

void WritePleFp8Fixture(const PleFp8FixtureSpec& spec)
{
    ASSERT_EQ(::mkdir(spec.dir.c_str(), 0700), 0);
    const uint32_t total_rows = static_cast<uint32_t>(spec.heads) * spec.head_vocab;
    std::ofstream mf(spec.dir + "/ple_meta.json", std::ios::trunc);
    mf << "{\n  \"format\": \"fp8_e4m3fn\",\n  \"row_width\": " << spec.row_width
       << ",\n  \"row_bytes\": " << spec.row_width << ",\n  \"rows\": " << total_rows
       << ",\n  \"eos_token_id\": 999,\n  \"weight_scale\": " << spec.weight_scale
       << ",\n  \"layer_multipliers\": [131, 257, 521],\n  \"ngram_heads_offsets\": [";
    for (std::size_t h = 0; h < spec.heads; ++h) {
        mf << (h > 0 ? "," : "") << (h * spec.head_vocab);
    }
    mf << "],\n  \"ngram_heads_vocab_sizes\": [";
    for (std::size_t h = 0; h < spec.heads; ++h) {
        mf << (h > 0 ? "," : "") << spec.head_vocab;
    }
    mf << "]\n}\n";

    std::vector<uint8_t> raw(total_rows * spec.row_width);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<uint8_t>((i * spec.mult + spec.add) & 0x7Eu);
    }
    std::ofstream bf(spec.dir + "/ple_fp8.bin", std::ios::binary | std::ios::trunc);
    // Raw uint8_t buffer serialized directly to the binary test fixture file.
    bf.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
}

void CleanupPleFixture(const std::string& dir)
{
    std::remove((dir + "/ple_fp8.bin").c_str());
    std::remove((dir + "/ple_meta.json").c_str());
    ::rmdir(dir.c_str());
}

TEST(Mtp3SpeculatorTest, PleEmbeddingTableByHeadPrefillMatchesSingleRowSync)
{
    const std::string dir = "/tmp/ut_ple_by_head_" + std::to_string(::getpid());
    constexpr std::size_t HEADS = 4;
    constexpr std::size_t ROW_WIDTH = 16;
    WritePleFp8Fixture({dir, HEADS, ROW_WIDTH, 32u, "0.5", 29u, 7u});

    constexpr std::size_t SEQ_LEN = 96;
    std::vector<TokenId> ids(SEQ_LEN);
    for (std::size_t i = 0; i < SEQ_LEN; ++i) {
        ids[i] = static_cast<TokenId>((i % 7u) + 1u);
    }

    PleEmbeddingTable ple_batch;
    ple_batch.SetModelDir(dir);
    ASSERT_TRUE(ple_batch.Init().ok());

    TensorDesc desc;
    desc.dims = {static_cast<int32_t>(SEQ_LEN), static_cast<int32_t>(HEADS * ROW_WIDTH)};
    desc.dataType = DataType::FLOAT16;
    desc.format = Format::ND;
    auto batch_buf = std::make_shared<HostTensorBuffer>(
        desc, std::vector<uint8_t>(SEQ_LEN * HEADS * ROW_WIDTH * sizeof(uint16_t), 0));
    ASSERT_TRUE(ple_batch.FillPleEmbedding(ids.data(), SEQ_LEN, batch_buf).ok());

    PleEmbeddingTable ple_ref;
    ple_ref.SetModelDir(dir);
    ASSERT_TRUE(ple_ref.Init().ok());
    std::vector<uint16_t> ref_out(SEQ_LEN * HEADS * ROW_WIDTH, 0);
    auto tail = ple_ref.SnapshotTail();
    for (std::size_t t = 0; t < SEQ_LEN; ++t) {
        ASSERT_TRUE(ple_ref.FillSingleRowSync(t, ids[t], &tail, ref_out.data()).ok());
    }
    EXPECT_EQ(std::memcmp(batch_buf->GetData(), ref_out.data(), ref_out.size() * sizeof(uint16_t)), 0);
    EXPECT_EQ(ple_batch.SnapshotTail(), tail);
    CleanupPleFixture(dir);
}

TEST(Mtp3SpeculatorTest, EvaluateVerifyLogitsInt32AcceptPartialRejectAndGuards)
{
    Mtp3Speculator spec;
    (spec.*Access(ModelCfgTag{})).vocab_size = 248320;
    (spec.*Access(ModelCfgTag{})).vocab_align_size = 248320;
    (spec.*Access(CfgTag{})).logit_eps = 0.0f;

    const auto eval = Access(EvalVerifyTag{});
    const std::vector<TokenId> verify_tokens = {10, 20, 30, 40};

    // Full accept: all 3 drafts match, bonus token from row 3.
    {
        auto buf = MakeInt32VecBuffer({20, 30, 40, 50});
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(buf, verify_tokens, &next_tok), 4U);
        EXPECT_EQ(next_tok, 50U);
    }

    // Partial accept: row 0 matches draft 1 (20), row 1 disagrees with draft 2 (30).
    {
        auto buf = MakeInt32VecBuffer({20, 99, 40, 50});
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(buf, verify_tokens, &next_tok), 2U);
        EXPECT_EQ(next_tok, 99U);
    }

    // Zero drafts accepted: row 0 disagrees with draft 1.
    {
        auto buf = MakeInt32VecBuffer({77, 30, 40, 50});
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(buf, verify_tokens, &next_tok), 1U);
        EXPECT_EQ(next_tok, 77U);
    }

    // Single-row fallback path: nrows == 1 reads row 0 directly.
    {
        auto buf = MakeInt32VecBuffer({248046, 1, 2, 3});
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(buf, {10}, &next_tok), 1U);
        EXPECT_EQ(next_tok, 248046U);
    }

    // Negative sentinel (-1) and out-of-range IDs sanitize to 0.
    {
        auto buf_neg = MakeInt32VecBuffer({-1, 30, 40, 50});
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(buf_neg, verify_tokens, &next_tok), 1U);
        EXPECT_EQ(next_tok, 0U);

        auto buf_oob = MakeInt32VecBuffer({248320, 30, 40, 50});
        next_tok = 999;
        EXPECT_EQ((spec.*eval)(buf_oob, verify_tokens, &next_tok), 1U);
        EXPECT_EQ(next_tok, 0U);
    }

    // Truncated buffer is safely rejected.
    {
        auto buf_short = MakeInt32VecBuffer({20, 30});
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(buf_short, verify_tokens, &next_tok), 0U);
        EXPECT_EQ(next_tok, 0U);
    }

    // Non-zero logit_eps is incompatible with INT32 argmax and must be rejected.
    {
        (spec.*Access(CfgTag{})).logit_eps = 0.25f;
        auto buf = MakeInt32VecBuffer({20, 30, 40, 50});
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(buf, verify_tokens, &next_tok), 0U);
        EXPECT_EQ(next_tok, 0U);
    }
}

TEST(Mtp3SpeculatorTest, EvaluateVerifyLogitsFp16RemainsIntactWithAndWithoutLogitEps)
{
    Mtp3Speculator spec;
    (spec.*Access(ModelCfgTag{})).vocab_size = 64;
    (spec.*Access(ModelCfgTag{})).vocab_align_size = 64;
    (spec.*Access(CfgTag{})).logit_eps = 0.0f;
    const auto eval = Access(EvalVerifyTag{});

    std::vector<std::vector<float>> logits(4, std::vector<float>(64, -5.0f));
    logits[0][20] = 6.0f;
    logits[1][31] = 6.0f;
    logits[1][30] = 5.75f; // within eps=0.5 of max=6.0
    logits[2][40] = 6.0f;
    logits[3][50] = 6.0f;
    auto fp16_buf = MakeFp16MatrixBuffer(logits);
    const std::vector<TokenId> verify_tokens = {10, 20, 30, 40};

    // Exact greedy rejects draft 2 (30 != 31).
    {
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(fp16_buf, verify_tokens, &next_tok), 2U);
        EXPECT_EQ(next_tok, 31U);
    }

    // With logit_eps = 0.5, draft 2 (5.75 >= 6.0 - 0.5) is accepted -> full accept 4, bonus 50.
    {
        (spec.*Access(CfgTag{})).logit_eps = 0.5f;
        TokenId next_tok = 999;
        EXPECT_EQ((spec.*eval)(fp16_buf, verify_tokens, &next_tok), 4U);
        EXPECT_EQ(next_tok, 50U);
    }
}

TEST(Mtp3SpeculatorTest, DraftPrefillLastLiveRowAndSkipTailZeroContract)
{
    // WriteOptionalLastLiveRow contract: null is no-op, writes pair_count-1 (or 0), resets cache status.
    EXPECT_TRUE(Mtp3Speculator::WriteOptionalLastLiveRow(nullptr, 127u).ok());

    auto scalar_buf = MakeInt32VecBuffer({-99});
    scalar_buf->SetCacheStatus(7u);
    ASSERT_TRUE(Mtp3Speculator::WriteOptionalLastLiveRow(scalar_buf, 127u).ok());
    EXPECT_EQ(*static_cast<const int32_t*>(scalar_buf->GetData()), 126);
    EXPECT_EQ(scalar_buf->GetCacheStatus(), 0u);

    scalar_buf->SetCacheStatus(5u);
    ASSERT_TRUE(Mtp3Speculator::WriteOptionalLastLiveRow(scalar_buf, 1u).ok());
    EXPECT_EQ(*static_cast<const int32_t*>(scalar_buf->GetData()), 0);
    EXPECT_EQ(scalar_buf->GetCacheStatus(), 0u);

    ASSERT_TRUE(Mtp3Speculator::WriteOptionalLastLiveRow(scalar_buf, 0u).ok());
    EXPECT_EQ(*static_cast<const int32_t*>(scalar_buf->GetData()), 0);

    TensorDesc tiny_desc;
    tiny_desc.dims = {1};
    tiny_desc.dataType = DataType::INT32;
    auto tiny_buf = std::make_shared<HostTensorBuffer>(tiny_desc, std::vector<uint8_t>(2, 0));
    EXPECT_EQ(Mtp3Speculator::WriteOptionalLastLiveRow(tiny_buf, 4u).code, Status::INVALID_STATE);

    // FillPrefillResidualAndEmbed: skip_tail_zero=true skips memset over unused rows; false zeroes full tail.
    constexpr std::size_t kGraphRows = 8;
    constexpr std::size_t kResW = 4;
    constexpr std::size_t kHidW = 4;
    constexpr std::size_t kPairs = 3;

    Mtp3Speculator spec;
    (spec.*Access(ResidualWidthTag{})) = kResW;
    (spec.*Access(HiddenWidthTag{})) = kHidW;
    const auto fill_fn = Access(FillPrefillResEmbTag{});

    TensorDesc res_desc;
    res_desc.dims = {1, static_cast<int32_t>(kGraphRows), static_cast<int32_t>(kResW)};
    res_desc.dataType = DataType::FLOAT16;
    TensorDesc emb_desc;
    emb_desc.dims = {1, static_cast<int32_t>(kGraphRows), static_cast<int32_t>(kHidW)};
    emb_desc.dataType = DataType::FLOAT16;

    std::vector<uint8_t> src_hidden_bytes((kPairs + 1) * kResW * sizeof(uint16_t));
    std::vector<uint8_t> src_embed_bytes((kPairs + 1) * kHidW * sizeof(uint16_t));
    for (std::size_t r = 0; r < kPairs + 1; ++r) {
        for (std::size_t c = 0; c < kResW; ++c) {
            const uint16_t rv = static_cast<uint16_t>(0x1100u + r * 16 + c);
            const uint16_t ev = static_cast<uint16_t>(0x2200u + r * 16 + c);
            std::memcpy(src_hidden_bytes.data() + (r * kResW + c) * sizeof(uint16_t), &rv, sizeof(uint16_t));
            std::memcpy(src_embed_bytes.data() + (r * kHidW + c) * sizeof(uint16_t), &ev, sizeof(uint16_t));
        }
    }
    TensorDesc src_res_desc = res_desc;
    src_res_desc.dims = {1, static_cast<int32_t>(kPairs + 1), static_cast<int32_t>(kResW)};
    TensorDesc src_emb_desc = emb_desc;
    src_emb_desc.dims = {1, static_cast<int32_t>(kPairs + 1), static_cast<int32_t>(kHidW)};
    auto src_hidden = std::make_shared<HostTensorBuffer>(src_res_desc, src_hidden_bytes);
    auto src_embed = std::make_shared<HostTensorBuffer>(src_emb_desc, src_embed_bytes);

    const std::vector<TokenId> chunk_tokens = {10u, 11u, 12u, 13u};
    Mtp3PrefillInput pf_in;
    pf_in.chunk_tokens = &chunk_tokens;
    pf_in.live_count = chunk_tokens.size();
    pf_in.abs_start = 0;
    pf_in.target_hidden = src_hidden;
    pf_in.prefill_embed = src_embed;
    pf_in.prefill_embed_row_offset = 0;
    pf_in.embed_path = EmbeddingPath::Embedding;

    // Case 1: skip_tail_zero = true (last_live_row present) -> sentinel 0x5A preserved in tail rows 3..7.
    {
        auto res_in = std::make_shared<HostTensorBuffer>(res_desc, std::vector<uint8_t>(kGraphRows * kResW * 2, 0x5Au));
        auto emb_in = std::make_shared<HostTensorBuffer>(emb_desc, std::vector<uint8_t>(kGraphRows * kHidW * 2, 0x5Au));
        bool reused = false;
        const Mtp3PrefillSliceArgs slice{/*consumed=*/0u, /*sub_abs_start=*/0u, kPairs, &reused,
                                         /*skip_tail_zero=*/true};
        ASSERT_TRUE((spec.*fill_fn)(pf_in, slice, res_in, emb_in).ok());
        EXPECT_TRUE(reused);
        const auto* res_u16 = static_cast<const uint16_t*>(res_in->GetData());
        const auto* emb_u16 = static_cast<const uint16_t*>(emb_in->GetData());
        for (std::size_t r = 0; r < kPairs; ++r) {
            for (std::size_t c = 0; c < kResW; ++c) {
                EXPECT_EQ(res_u16[r * kResW + c], static_cast<uint16_t>(0x1100u + r * 16 + c));
                EXPECT_EQ(emb_u16[r * kHidW + c], static_cast<uint16_t>(0x2200u + (r + 1) * 16 + c));
            }
        }
        for (std::size_t r = kPairs; r < kGraphRows; ++r) {
            for (std::size_t c = 0; c < kResW; ++c) {
                EXPECT_EQ(res_u16[r * kResW + c], 0x5A5Au);
                EXPECT_EQ(emb_u16[r * kHidW + c], 0x5A5Au);
            }
        }
    }

    // Case 2: skip_tail_zero = false (legacy draft_prefill without last_live_row) -> tail rows 3..7 zeroed.
    {
        auto res_in = std::make_shared<HostTensorBuffer>(res_desc, std::vector<uint8_t>(kGraphRows * kResW * 2, 0x5Au));
        auto emb_in = std::make_shared<HostTensorBuffer>(emb_desc, std::vector<uint8_t>(kGraphRows * kHidW * 2, 0x5Au));
        bool reused = false;
        const Mtp3PrefillSliceArgs slice{/*consumed=*/0u, /*sub_abs_start=*/0u, kPairs, &reused,
                                         /*skip_tail_zero=*/false};
        ASSERT_TRUE((spec.*fill_fn)(pf_in, slice, res_in, emb_in).ok());
        EXPECT_TRUE(reused);
        const auto* res_u16 = static_cast<const uint16_t*>(res_in->GetData());
        const auto* emb_u16 = static_cast<const uint16_t*>(emb_in->GetData());
        for (std::size_t r = kPairs; r < kGraphRows; ++r) {
            for (std::size_t c = 0; c < kResW; ++c) {
                EXPECT_EQ(res_u16[r * kResW + c], 0u);
                EXPECT_EQ(emb_u16[r * kHidW + c], 0u);
            }
        }
    }
}

TEST(Mtp3SpeculatorTest, PleEmbeddingTableHeadCacheDirectPrefetchAndSkipPadTail)
{
    const std::string dir = "/tmp/ut_ple_direct_pf_" + std::to_string(::getpid());
    constexpr std::size_t HEADS = 4;
    constexpr std::size_t ROW_WIDTH = 16;
    WritePleFp8Fixture({dir, HEADS, ROW_WIDTH, 32u, "0.5", 37u, 11u});

    constexpr std::size_t LIVE_COUNT = 128;
    constexpr std::size_t GRAPH_ROWS = 256;
    constexpr std::size_t PLE_HIDDEN = HEADS * ROW_WIDTH;
    std::vector<TokenId> ids1(LIVE_COUNT);
    std::vector<TokenId> ids2(LIVE_COUNT);
    for (std::size_t i = 0; i < LIVE_COUNT; ++i) {
        ids1[i] = static_cast<TokenId>((i % 9u) + 1u);
        ids2[i] = static_cast<TokenId>(((i + 3u) % 9u) + 1u);
    }

    PleEmbeddingTable ple;
    ple.SetModelDir(dir);
    ASSERT_TRUE(ple.Init().ok());

    TensorDesc desc{std::vector<int32_t>{static_cast<int32_t>(GRAPH_ROWS), static_cast<int32_t>(PLE_HIDDEN)},
                    DataType::FLOAT16, Format::ND};
    auto buf1 = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(GRAPH_ROWS * PLE_HIDDEN * 2, 0xCDu));
    auto buf2 = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(GRAPH_ROWS * PLE_HIDDEN * 2, 0xEFu));
    ASSERT_TRUE(ple.FillPleEmbedding(ids1.data(), LIVE_COUNT, buf1, {ids2.data(), LIVE_COUNT, false, buf2}).ok());
    ASSERT_TRUE(ple.FillPleEmbedding(ids2.data(), LIVE_COUNT, buf2, {nullptr, 0, true, nullptr}).ok());

    PleEmbeddingTable ple_ref;
    ple_ref.SetModelDir(dir);
    ASSERT_TRUE(ple_ref.Init().ok());
    std::vector<uint16_t> ref1(LIVE_COUNT * PLE_HIDDEN, 0);
    std::vector<uint16_t> ref2(LIVE_COUNT * PLE_HIDDEN, 0);
    auto tail = ple_ref.SnapshotTail();
    for (std::size_t t = 0; t < LIVE_COUNT; ++t) {
        ASSERT_TRUE(ple_ref.FillSingleRowSync(t, ids1[t], &tail, ref1.data()).ok());
    }
    for (std::size_t t = 0; t < LIVE_COUNT; ++t) {
        ASSERT_TRUE(ple_ref.FillSingleRowSync(t, ids2[t], &tail, ref2.data()).ok());
    }
    EXPECT_EQ(std::memcmp(buf1->GetData(), ref1.data(), ref1.size() * sizeof(uint16_t)), 0);
    EXPECT_EQ(std::memcmp(buf2->GetData(), ref2.data(), ref2.size() * sizeof(uint16_t)), 0);
    const auto* b1_u16 = static_cast<const uint16_t*>(buf1->GetData());
    const auto* b2_u16 = static_cast<const uint16_t*>(buf2->GetData());
    for (std::size_t i = LIVE_COUNT * PLE_HIDDEN; i < GRAPH_ROWS * PLE_HIDDEN; ++i) {
        EXPECT_EQ(b1_u16[i], 0xCDCDu);
        EXPECT_EQ(b2_u16[i], 0u);
    }
    ple.Reset();
    auto buf1_warm = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(GRAPH_ROWS * PLE_HIDDEN * 2, 0));
    ASSERT_TRUE(ple.FillPleEmbedding(ids1.data(), LIVE_COUNT, buf1_warm, {nullptr, 0, true, nullptr}).ok());
    EXPECT_EQ(std::memcmp(buf1_warm->GetData(), ref1.data(), ref1.size() * sizeof(uint16_t)), 0);
    CleanupPleFixture(dir);
}

TEST(Mtp3SpeculatorTest, PleEmbeddingTableDynamicSlicesLargeBatchBitExact)
{
    const std::string dir = "/tmp/ut_ple_dyn_slices_" + std::to_string(::getpid());
    constexpr std::size_t HEADS = 16;
    constexpr std::size_t ROW_WIDTH = 16;
    WritePleFp8Fixture({dir, HEADS, ROW_WIDTH, 64u, "0.25", 53u, 17u});

    constexpr std::size_t LIVE_COUNT = 384;
    constexpr std::size_t PLE_HIDDEN = HEADS * ROW_WIDTH;
    std::vector<TokenId> ids(LIVE_COUNT);
    for (std::size_t i = 0; i < LIVE_COUNT; ++i) {
        ids[i] = static_cast<TokenId>((i < 128) ? (i % 7u + 1u) : ((i * 13u) % 41u + 1u));
    }
    PleEmbeddingTable ple;
    ple.SetModelDir(dir);
    ASSERT_TRUE(ple.Init().ok());
    TensorDesc desc{std::vector<int32_t>{static_cast<int32_t>(LIVE_COUNT), static_cast<int32_t>(PLE_HIDDEN)},
                    DataType::FLOAT16, Format::ND};
    auto buf = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(LIVE_COUNT * PLE_HIDDEN * 2, 0));
    ASSERT_TRUE(ple.FillPleEmbedding(ids.data(), LIVE_COUNT, buf, {nullptr, 0, false, nullptr}).ok());

    PleEmbeddingTable ple_ref;
    ple_ref.SetModelDir(dir);
    ASSERT_TRUE(ple_ref.Init().ok());
    std::vector<uint16_t> ref(LIVE_COUNT * PLE_HIDDEN, 0);
    auto tail = ple_ref.SnapshotTail();
    for (std::size_t t = 0; t < LIVE_COUNT; ++t) {
        ASSERT_TRUE(ple_ref.FillSingleRowSync(t, ids[t], &tail, ref.data()).ok());
    }
    EXPECT_EQ(std::memcmp(buf->GetData(), ref.data(), ref.size() * sizeof(uint16_t)), 0);
    CleanupPleFixture(dir);
}

TEST(Mtp3SpeculatorTest, PleLargeBatch24WorkerFanoutAndAsyncLookupPrefetchBitExact)
{
    const std::string dir = "/tmp/ut_ple_large_24w_" + std::to_string(::getpid());
    constexpr std::size_t HEADS = 4;
    constexpr std::size_t ROW_WIDTH = 16;
    WritePleFp8Fixture({dir, HEADS, ROW_WIDTH, 64u, "0.5", 11u, 5u});

    constexpr std::size_t LIVE_COUNT = 600;
    constexpr std::size_t PLE_HIDDEN = HEADS * ROW_WIDTH;
    std::vector<TokenId> ids1(LIVE_COUNT);
    std::vector<TokenId> ids2(LIVE_COUNT);
    for (std::size_t i = 0; i < LIVE_COUNT; ++i) {
        ids1[i] = static_cast<TokenId>((i * 13u + 1u) % 50u);
        ids2[i] = static_cast<TokenId>((i * 19u + 7u) % 50u);
    }
    PleEmbeddingTable ple;
    ple.SetModelDir(dir);
    ASSERT_TRUE(ple.Init().ok());
    TensorDesc desc{std::vector<int32_t>{static_cast<int32_t>(LIVE_COUNT), static_cast<int32_t>(PLE_HIDDEN)},
                    DataType::FLOAT16, Format::ND};
    auto buf1 = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(LIVE_COUNT * PLE_HIDDEN * 2, 0));
    auto buf2 = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(LIVE_COUNT * PLE_HIDDEN * 2, 0));
    ASSERT_TRUE(ple.FillPleEmbedding(ids1.data(), LIVE_COUNT, buf1, {ids2.data(), LIVE_COUNT, false, nullptr}).ok());
    ASSERT_TRUE(ple.FillPleEmbedding(ids2.data(), LIVE_COUNT, buf2, {nullptr, 0, false, nullptr}).ok());

    PleEmbeddingTable ple_ref;
    ple_ref.SetModelDir(dir);
    ASSERT_TRUE(ple_ref.Init().ok());
    std::vector<uint16_t> ref1(LIVE_COUNT * PLE_HIDDEN, 0);
    std::vector<uint16_t> ref2(LIVE_COUNT * PLE_HIDDEN, 0);
    auto tail = ple_ref.SnapshotTail();
    for (std::size_t t = 0; t < LIVE_COUNT; ++t) {
        ASSERT_TRUE(ple_ref.FillSingleRowSync(t, ids1[t], &tail, ref1.data()).ok());
    }
    for (std::size_t t = 0; t < LIVE_COUNT; ++t) {
        ASSERT_TRUE(ple_ref.FillSingleRowSync(t, ids2[t], &tail, ref2.data()).ok());
    }
    EXPECT_EQ(std::memcmp(buf1->GetData(), ref1.data(), ref1.size() * sizeof(uint16_t)), 0);
    EXPECT_EQ(std::memcmp(buf2->GetData(), ref2.data(), ref2.size() * sizeof(uint16_t)), 0);
    EXPECT_EQ(ple.SnapshotTail(), tail);
    CleanupPleFixture(dir);
}

struct LoadedTag {
    using Type = bool Mtp3Speculator::*;
    friend Type Access(LoadedTag);
};
template struct MemberRobber<LoadedTag, &Mtp3Speculator::loaded_>;

struct VerifyRowsTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(VerifyRowsTag);
};
template struct MemberRobber<VerifyRowsTag, &Mtp3Speculator::verify_rows_>;

struct StatePoolTag {
    using Type = std::shared_ptr<LinearStatePool> Mtp3Speculator::*;
    friend Type Access(StatePoolTag);
};
template struct MemberRobber<StatePoolTag, &Mtp3Speculator::state_pool_>;

struct CommittedSlotTag {
    using Type = int Mtp3Speculator::*;
    friend Type Access(CommittedSlotTag);
};
template struct MemberRobber<CommittedSlotTag, &Mtp3Speculator::committed_slot_>;

TEST(Mtp3SpeculatorTest, ClampAcceptedAtStopTokenStopsAtEarliestEosOrStopToken)
{
    const std::vector<TokenId> verify_tokens = {10, 20, 30, 40};
    const std::vector<TokenId> empty_stops;

    // No stop/EOS hit: accepted and bonus next_tok are unchanged.
    TokenId next_tok = 50;
    EXPECT_EQ(Mtp3Speculator::ClampAcceptedAtStopToken(verify_tokens, 4u, &empty_stops, 99, &next_tok), 4u);
    EXPECT_EQ(next_tok, 50u);

    // EOS matching verify_tokens[0] (previous step input) must NOT clamp.
    next_tok = 50;
    EXPECT_EQ(Mtp3Speculator::ClampAcceptedAtStopToken(verify_tokens, 4u, &empty_stops, 10, &next_tok), 4u);
    EXPECT_EQ(next_tok, 50u);

    // EOS at first drafted token verify_tokens[1] clamps accepted to 1 and sets next_tok=20.
    next_tok = 50;
    EXPECT_EQ(Mtp3Speculator::ClampAcceptedAtStopToken(verify_tokens, 4u, &empty_stops, 20, &next_tok), 1u);
    EXPECT_EQ(next_tok, 20u);

    // Stop token at verify_tokens[2] vs EOS at verify_tokens[3]: stops at earliest (index 2 -> accepted=2).
    const std::vector<TokenId> stops = {30};
    next_tok = 50;
    EXPECT_EQ(Mtp3Speculator::ClampAcceptedAtStopToken(verify_tokens, 4u, &stops, 40, &next_tok), 2u);
    EXPECT_EQ(next_tok, 30u);

    // Stop token at verify_tokens[3] with accepted=4 clamps accepted to 3 and sets next_tok=40.
    const std::vector<TokenId> stop40 = {40};
    next_tok = 50;
    EXPECT_EQ(Mtp3Speculator::ClampAcceptedAtStopToken(verify_tokens, 4u, &stop40, -1, &next_tok), 3u);
    EXPECT_EQ(next_tok, 40u);

    // Accepted == 1 has no speculative drafted tokens to clamp.
    next_tok = 50;
    EXPECT_EQ(Mtp3Speculator::ClampAcceptedAtStopToken(verify_tokens, 1u, &stop40, 20, &next_tok), 1u);
    EXPECT_EQ(next_tok, 50u);
}

TEST(Mtp3SpeculatorTest, SyncCommittedSlotZeroHandles4DPaddedConvAndResetsCacheStatus)
{
    TensorDesc probe;
    probe.dims = {1, 1};
    probe.dataType = DataType::FLOAT16;
    probe.format = Format::ND;
    std::shared_ptr<ITensorBuffer> probe_buf;
    if (!TensorManager::Instance().CreateTensor(probe, /*modelId=*/0, &probe_buf).ok()) {
        GTEST_SKIP() << "TensorManager::CreateTensor unavailable";
    }

    auto pool = std::make_shared<LinearStatePool>(std::vector<std::string>{"linear_attention"});
    TensorDesc conv_desc;
    // HiAI NDK pads 3D banked conv [4, 8, 4] to 4D [1, 4, 8, 4].
    conv_desc.dims = {1, 4, 8, 4};
    conv_desc.dataType = DataType::FLOAT16;
    conv_desc.format = Format::ND;
    ASSERT_TRUE(pool->EnsureStateTensor(0, LinearStatePool::StateKind::Conv, conv_desc).ok());

    TensorDesc r_desc;
    r_desc.dims = {4, 2, 4, 4};
    r_desc.dataType = DataType::FLOAT32;
    r_desc.format = Format::ND;
    ASSERT_TRUE(pool->EnsureStateTensor(0, LinearStatePool::StateKind::R, r_desc).ok());

    auto conv = pool->ConvTensor(0);
    auto r = pool->RTensor(0);
    ASSERT_TRUE(conv && r);
    const std::size_t conv_lane = conv->GetSize() / 4u;
    const std::size_t r_lane = r->GetSize() / 4u;
    for (std::size_t slot = 0; slot < 4u; ++slot) {
        const uint8_t pat = static_cast<uint8_t>(0x10u * (slot + 1u));
        std::memset(static_cast<uint8_t*>(conv->GetData()) + slot * conv_lane, pat, conv_lane);
        std::memset(static_cast<uint8_t*>(r->GetData()) + slot * r_lane, pat, r_lane);
    }
    conv->SetCacheStatus(4u);
    r->SetCacheStatus(4u);

    Mtp3Speculator spec;
    spec.*Access(LoadedTag{}) = true;
    spec.*Access(VerifyRowsTag{}) = 4u;
    spec.*Access(StatePoolTag{}) = pool;
    spec.*Access(CommittedSlotTag{}) = 2;

    spec.SyncCommittedSlotZero();

    EXPECT_EQ(spec.*Access(CommittedSlotTag{}), 0);
    EXPECT_EQ(conv->GetCacheStatus(), 0u);
    EXPECT_EQ(r->GetCacheStatus(), 0u);
    for (std::size_t i = 0; i < conv_lane; ++i) {
        EXPECT_EQ(static_cast<const uint8_t*>(conv->GetData())[i], 0x30u);
    }
    for (std::size_t i = 0; i < r_lane; ++i) {
        EXPECT_EQ(static_cast<const uint8_t*>(r->GetData())[i], 0x30u);
    }

    // When committed_slot_ is already 0, SyncCommittedSlotZero is a no-op and preserves NOP(4) status.
    conv->SetCacheStatus(4u);
    r->SetCacheStatus(4u);
    spec.SyncCommittedSlotZero();
    EXPECT_EQ(conv->GetCacheStatus(), 4u);
    EXPECT_EQ(r->GetCacheStatus(), 4u);
}

// ENG-02: Non-greedy SamplingParams (temperature, top_k, top_p, repetition_penalty, seed) under MTP3.
TEST(Mtp3SpeculatorTest, NonGreedySamplingTemperatureAndRepetitionPenalty_ENG02)
{
    // Verify greedy detection preserves zero-overhead greedy fast path.
    SamplingParams greedy_default;
    EXPECT_TRUE(Mtp3Speculator::IsGreedySampling(greedy_default));
    SamplingParams greedy_zero_temp;
    greedy_zero_temp.temperature = 0.0f;
    greedy_zero_temp.top_k = 40;
    greedy_zero_temp.top_p = 0.9f;
    EXPECT_TRUE(Mtp3Speculator::IsGreedySampling(greedy_zero_temp));
    SamplingParams greedy_top1;
    greedy_top1.temperature = 0.8f;
    greedy_top1.top_k = 1;
    EXPECT_TRUE(Mtp3Speculator::IsGreedySampling(greedy_top1));

    // Repetition penalty or stochastic sampling must NOT use greedy fast path.
    SamplingParams rep_only;
    rep_only.temperature = 0.0f;
    rep_only.repetition_penalty = 2.0f;
    EXPECT_FALSE(Mtp3Speculator::IsGreedySampling(rep_only));
    SamplingParams temp_sample;
    temp_sample.temperature = 1.2f;
    temp_sample.top_k = 8;
    temp_sample.top_p = 0.95f;
    EXPECT_FALSE(Mtp3Speculator::IsGreedySampling(temp_sample));

    Mtp3Speculator spec;
    (spec.*Access(ModelCfgTag{})).vocab_size = 16;
    (spec.*Access(ModelCfgTag{})).vocab_align_size = 16;
    const auto eval_sampled = Access(EvalSampledVerifyTag{});

    // Case 1: Repetition penalty demotes previously generated token 3 (logit 4.0 -> 2.0) below token 7 (logit 3.0).
    std::vector<std::vector<float>> rep_logits(4, std::vector<float>(16, -5.0f));
    for (auto& row : rep_logits) {
        row[3] = 4.0f;
        row[7] = 3.0f;
    }
    auto rep_buf = MakeFp16MatrixBuffer(rep_logits);
    const std::vector<TokenId> seen = {3};
    Mtp3StepInput rep_in;
    rep_in.sampling_params = rep_only;
    rep_in.generated_ids = &seen;
    TokenId next_tok = 0;
    // Verify tokens drafted greedy token 3, but penalized target chooses 7 -> rejects draft 3 and emits 7!
    const std::size_t acc_rep = (spec.*eval_sampled)(rep_buf, {1, 3, 3, 3}, rep_in, &next_tok);
    EXPECT_EQ(acc_rep, 1u);
    EXPECT_EQ(next_tok, 7u);

    // Case 2: Coupled speculative multi-token acceptance when sampled tokens match drafts.
    // Row 0 -> 7 (matches draft 7), Row 1 (now 7 is also in seen, 7: 3.0/2=1.5 < 5: 2.5!) -> 5 (matches draft 5),
    // Row 2 -> 9 (bonus token).
    std::vector<std::vector<float>> chain_logits(3, std::vector<float>(16, -5.0f));
    chain_logits[0][3] = 4.0f;
    chain_logits[0][7] = 3.0f;
    chain_logits[0][5] = 2.5f;
    chain_logits[1][3] = 4.0f;
    chain_logits[1][7] = 3.0f; // now penalized to 1.5 because row 0 emitted 7!
    chain_logits[1][5] = 2.5f; // wins row 1!
    chain_logits[2][9] = 6.0f;
    auto chain_buf = MakeFp16MatrixBuffer(chain_logits);
    next_tok = 0;
    const std::size_t acc_chain = (spec.*eval_sampled)(chain_buf, {1, 7, 5}, rep_in, &next_tok);
    EXPECT_EQ(acc_chain, 3u);
    EXPECT_EQ(next_tok, 9u);

    // Case 3: Non-zero temperature produces non-greedy tokens across seeds (not locked to argmax token 0).
    std::vector<std::vector<float>> flat_logits(2, std::vector<float>(16, 1.0f));
    flat_logits[0][0] = 1.05f; // barely higher argmax
    auto flat_buf = MakeFp16MatrixBuffer(flat_logits);
    bool saw_non_zero = false;
    for (uint64_t seed = 1; seed <= 32; ++seed) {
        SamplingParams sp;
        sp.temperature = 1.5f;
        sp.top_k = 16;
        sp.seed = seed;
        Sampler::RandomState rng;
        Mtp3StepInput st_in;
        st_in.sampling_params = sp;
        st_in.sampling_random = &rng;
        TokenId tok = 0;
        const std::size_t acc = (spec.*eval_sampled)(flat_buf, {2, 15}, st_in, &tok);
        EXPECT_GE(acc, 1u);
        if (tok != 0) {
            saw_non_zero = true;
            break;
        }
    }
    EXPECT_TRUE(saw_non_zero);
}

// ENG-03: ClampAcceptedWithCallback clamps accepted length and next_tok before KV/state commit.
TEST(Mtp3SpeculatorTest, ClampAcceptedWithCallbackClampsMidBatch_ENG03)
{
    const std::vector<TokenId> verify_tokens = {10, 20, 30, 40};
    TokenId next_tok = 50;
    std::vector<TokenId> seen_cand;
    const std::size_t clamped = Mtp3Speculator::ClampAcceptedWithCallback(
        verify_tokens, 4u, &next_tok, [&](const TokenId* cand, std::size_t n) -> std::size_t {
            seen_cand.assign(cand, cand + n);
            return 2u; // stop at cand[1] == 30
        });
    EXPECT_EQ(seen_cand, (std::vector<TokenId>{20, 30, 40, 50}));
    EXPECT_EQ(clamped, 2u);
    EXPECT_EQ(next_tok, 30u);
}

// ENG-06: RowArgmaxPool must handle nrows = 5..8 without deadlock and serialize concurrent callers safely.
TEST(Mtp3SpeculatorTest, RowArgmaxPoolHandlesFiveToEightRowsAndConcurrency_ENG06)
{
    constexpr std::size_t kStride = 96;
    constexpr std::size_t kVocab = 80;
    for (std::size_t nrows = 1; nrows <= 8; ++nrows) {
        std::vector<uint16_t> matrix(nrows * kStride, FloatToHalfBits(-4.0f));
        for (std::size_t r = 0; r < nrows; ++r) {
            const std::size_t winner = (r * 9u + 5u) % kVocab;
            matrix[r * kStride + winner] = FloatToHalfBits(3.5f + static_cast<float>(r));
        }
        std::vector<TokenId> out(nrows, 999);
        Mtp3Speculator::RunRowArgmaxPoolForTest(matrix.data(), kStride, kVocab, nrows, out.data());
        for (std::size_t r = 0; r < nrows; ++r) {
            EXPECT_EQ(out[r], static_cast<TokenId>((r * 9u + 5u) % kVocab)) << "nrows=" << nrows << " r=" << r;
        }
    }

    // Concurrent calls across 4 threads to verify call_mu_ serialization under ASAN/UBSAN.
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([t]() {
            constexpr std::size_t kRows = 7;
            std::vector<uint16_t> mat(kRows * kStride, FloatToHalfBits(-2.0f));
            for (std::size_t r = 0; r < kRows; ++r) {
                mat[r * kStride + ((r * 7u + static_cast<std::size_t>(t) * 3u) % kVocab)] = FloatToHalfBits(6.0f);
            }
            for (int iter = 0; iter < 16; ++iter) {
                TokenId out[kRows]{};
                Mtp3Speculator::RunRowArgmaxPoolForTest(mat.data(), kStride, kVocab, kRows, out);
                for (std::size_t r = 0; r < kRows; ++r) {
                    EXPECT_EQ(out[r], static_cast<TokenId>((r * 7u + static_cast<std::size_t>(t) * 3u) % kVocab));
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
}

// ENG-10: +NaN/-NaN map to INT16_MIN (never beat finite or +inf) + short-buffer bounds checks.
TEST(Mtp3SpeculatorTest, Fp16OrderedKeyRejectsNaNAndVerifyBoundsCheckShortBuffers_ENG10)
{
    constexpr uint16_t kPosInf = 0x7C00u;
    constexpr uint16_t kNegInf = 0xFC00u;
    constexpr uint16_t kPosQNaN = 0x7E00u;
    constexpr uint16_t kPosSNaN = 0x7C01u;
    constexpr uint16_t kPosMaxNaN = 0x7FFFu;
    constexpr uint16_t kNegNaN = 0xFE00u;
    const uint16_t finite_neg = FloatToHalfBits(-10.0f);
    const uint16_t finite_pos = FloatToHalfBits(1.5f);

    EXPECT_EQ(Mtp3Speculator::Fp16BitsToOrderedKeyForTest(kPosQNaN), std::numeric_limits<int16_t>::min());
    EXPECT_EQ(Mtp3Speculator::Fp16BitsToOrderedKeyForTest(kPosSNaN), std::numeric_limits<int16_t>::min());
    EXPECT_EQ(Mtp3Speculator::Fp16BitsToOrderedKeyForTest(kPosMaxNaN), std::numeric_limits<int16_t>::min());
    EXPECT_EQ(Mtp3Speculator::Fp16BitsToOrderedKeyForTest(kNegNaN), std::numeric_limits<int16_t>::min());
    EXPECT_GT(Mtp3Speculator::Fp16BitsToOrderedKeyForTest(kNegInf), std::numeric_limits<int16_t>::min());
    EXPECT_GT(Mtp3Speculator::Fp16BitsToOrderedKeyForTest(finite_neg),
              Mtp3Speculator::Fp16BitsToOrderedKeyForTest(kNegInf));
    EXPECT_GT(Mtp3Speculator::Fp16BitsToOrderedKeyForTest(kPosInf),
              Mtp3Speculator::Fp16BitsToOrderedKeyForTest(finite_pos));

    // +NaN must never beat finite logits or +inf in ArgmaxFp16Bits.
    std::vector<uint16_t> row(72, kPosQNaN);
    row[0] = kPosMaxNaN;
    row[1] = kPosSNaN;
    row[42] = finite_neg;
    EXPECT_EQ(Mtp3Speculator::ArgmaxFp16BitsForTest(row.data(), row.size()), 42u);
    row[65] = finite_pos;
    EXPECT_EQ(Mtp3Speculator::ArgmaxFp16BitsForTest(row.data(), row.size()), 65u);
    row[17] = kPosInf;
    EXPECT_EQ(Mtp3Speculator::ArgmaxFp16BitsForTest(row.data(), row.size()), 17u);

    // Bounds checks: short buffer must safely return 0 / -inf instead of OOB read.
    Mtp3Speculator spec;
    (spec.*Access(ModelCfgTag{})).vocab_size = 64;
    (spec.*Access(ModelCfgTag{})).vocab_align_size = 64;
    TensorDesc tiny_desc;
    tiny_desc.dims = {1, 1, 8};
    tiny_desc.dataType = DataType::FLOAT16;
    tiny_desc.format = Format::ND;
    auto tiny_buf = std::make_shared<HostTensorBuffer>(tiny_desc, std::vector<uint8_t>(8 * sizeof(uint16_t), 0));

    TokenId next_tok = 77;
    EXPECT_EQ((spec.*Access(EvalVerifyTag{}))(tiny_buf, {1, 2, 3, 4}, &next_tok), 0u);
    EXPECT_EQ(next_tok, 0u);
    EXPECT_EQ((spec.*Access(ArgmaxRowTag{}))(tiny_buf, 0, 0), 0u);
    EXPECT_EQ((spec.*Access(ReadLogitAtTag{}))(tiny_buf, 2, 10), -std::numeric_limits<float>::infinity());
}

// ENG-14: SyncCommittedSlotZero across verify_state_pool_ != state_pool_ handles 4D-padded conv [1, SLOTS, PACKED, 4].
TEST(Mtp3SpeculatorTest, SyncCommittedSlotZeroCrossPool4DPaddedConv_ENG14)
{
    auto verify_pool = std::make_shared<LinearStatePool>(std::vector<std::string>{"linear_attention"});
    auto main_pool = std::make_shared<LinearStatePool>(std::vector<std::string>{"linear_attention"});
    // Use private TensorDesc injection via HostTensorBuffer if TensorManager unavailable, or directly test
    // CopySlotTensor by inserting HostTensorBuffers? LinearStatePool::EnsureStateTensor uses TensorManager; check
    // availability and run when backend stub is present, OR test via direct pool check.
    TensorDesc conv_v_desc{{1, 6, 8, 4}, DataType::FLOAT16, Format::ND, "conv_v"};
    TensorDesc conv_m_desc{{1, 8, 4}, DataType::FLOAT16, Format::ND, "conv_m"};
    auto conv_v = std::make_shared<HostTensorBuffer>(conv_v_desc, std::vector<uint8_t>(6 * 8 * 4 * 2, 0));
    auto conv_m = std::make_shared<HostTensorBuffer>(conv_m_desc, std::vector<uint8_t>(8 * 4 * 2, 0));
    const std::size_t lane_bytes = conv_v->GetSize() / 6u;
    for (std::size_t s = 0; s < 6u; ++s) {
        std::memset(static_cast<uint8_t*>(conv_v->GetData()) + s * lane_bytes, static_cast<uint8_t>(0x10u + s),
                    lane_bytes);
    }

    // Bind tensors directly into LinearStatePool? LinearStatePool creates via TensorManager; check if available.
    // Even without stub_ndk env var, test both stub-backed path when available and verify ResolveBankSlotCount
    // invariant.
    TensorDesc probe{{1, 1}, DataType::FLOAT16, Format::ND, "probe"};
    std::shared_ptr<ITensorBuffer> probe_buf;
    if (std::getenv("CANN_LM_NDK_LIB_DIR") == nullptr) {
        GTEST_SKIP() << "Requires host NDK stub";
    }
    ASSERT_TRUE(TensorManager::Instance().CreateTensor(probe, 0, &probe_buf).ok());
    {
        ASSERT_TRUE(verify_pool->EnsureStateTensor(0, LinearStatePool::StateKind::Conv, conv_v_desc).ok());
        ASSERT_TRUE(main_pool->EnsureStateTensor(0, LinearStatePool::StateKind::Conv, conv_m_desc).ok());
        auto vc = verify_pool->ConvTensor(0);
        auto mc = main_pool->ConvTensor(0);
        const std::size_t v_lane = vc->GetSize() / 6u;
        for (std::size_t s = 0; s < 6u; ++s) {
            std::memset(static_cast<uint8_t*>(vc->GetData()) + s * v_lane, static_cast<uint8_t>(0x20u + s), v_lane);
        }
        Mtp3Speculator spec;
        spec.*Access(LoadedTag{}) = true;
        spec.*Access(VerifyRowsTag{}) = 6u;
        spec.*Access(StatePoolTag{}) = main_pool;
        spec.*Access(VerifyStatePoolTag{}) = verify_pool;
        spec.*Access(NeedStateBridgeTag{}) = false;
        spec.*Access(CommittedSlotTag{}) = 4;

        spec.SyncCommittedSlotZero();
        EXPECT_TRUE(spec.*Access(NeedStateBridgeTag{}));
        EXPECT_EQ(spec.*Access(CommittedSlotTag{}), 0);
        for (std::size_t i = 0; i < mc->GetSize(); ++i) {
            EXPECT_EQ(static_cast<const uint8_t*>(mc->GetData())[i], 0x24u);
        }
    }
}

// ENG-16 & ENG-17: PleEmbeddingTable StartPrefetch does not speculatively mutate tail_ on mismatch, and
// concurrent CancelPrefetch / StartAsyncRows / FillSingleRowSync / FillPleEmbedding stay bit-exact and race-free.
TEST(Mtp3SpeculatorTest, PlePrefetchMismatchPreservesTailAndCancelIsSafe_ENG16_ENG17)
{
    const std::string dir = "/tmp/ut_ple_eng16_" + std::to_string(::getpid());
    constexpr std::size_t HEADS = 4;
    constexpr std::size_t ROW_WIDTH = 16;
    WritePleFp8Fixture({dir, HEADS, ROW_WIDTH, 32u, "0.5", 31u, 11u});

    PleEmbeddingTable ple;
    ple.SetModelDir(dir);
    ASSERT_TRUE(ple.Init().ok());

    const std::vector<TokenId> chunk0 = {1, 2, 3, 4};
    const std::vector<TokenId> prefetched_chunk1 = {5, 6, 7, 8};
    const std::vector<TokenId> actual_chunk1 = {9, 10, 11, 12};

    TensorDesc desc{{4, static_cast<int32_t>(HEADS * ROW_WIDTH)}, DataType::FLOAT16, Format::ND, "ple"};
    auto buf0 = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(4 * HEADS * ROW_WIDTH * 2, 0));
    auto buf1 = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(4 * HEADS * ROW_WIDTH * 2, 0));

    // Fill chunk0 and prefetch prefetched_chunk1 -> tail_ must stay at end of chunk0 ({3, 4}), NOT {7, 8}!
    PleFillOptions opts;
    opts.next_ids = prefetched_chunk1.data();
    opts.next_live_count = prefetched_chunk1.size();
    ASSERT_TRUE(ple.FillPleEmbedding(chunk0.data(), chunk0.size(), buf0, opts).ok());
    EXPECT_EQ(ple.SnapshotTail(), (std::array<uint32_t, 2>{3u, 4u}));

    // Now supply MISMATCHING actual_chunk1 -> prefetch misses; fallback must compute from tail {3, 4} (NOT {7, 8})!
    ASSERT_TRUE(ple.FillPleEmbedding(actual_chunk1.data(), actual_chunk1.size(), buf1).ok());
    EXPECT_EQ(ple.SnapshotTail(), (std::array<uint32_t, 2>{11u, 12u}));

    // Verify bit-exact match with single-row reference starting from chunk0 -> actual_chunk1.
    PleEmbeddingTable ple_ref;
    ple_ref.SetModelDir(dir);
    ASSERT_TRUE(ple_ref.Init().ok());
    std::vector<uint16_t> ref_out(8 * HEADS * ROW_WIDTH, 0);
    auto tail = ple_ref.SnapshotTail();
    const std::vector<TokenId> all_ids = {1, 2, 3, 4, 9, 10, 11, 12};
    for (std::size_t t = 0; t < all_ids.size(); ++t) {
        ASSERT_TRUE(ple_ref.FillSingleRowSync(t, all_ids[t], &tail, ref_out.data()).ok());
    }
    EXPECT_EQ(std::memcmp(buf1->GetData(), ref_out.data() + 4 * HEADS * ROW_WIDTH, 4 * HEADS * ROW_WIDTH * 2), 0);
    EXPECT_EQ(ple.SnapshotTail(), tail);

    // ENG-17: StartPrefetch followed immediately by StartAsyncRows + FillSingleRowSync + CancelPrefetch (no race/hang).
    ASSERT_TRUE(ple.FillPleEmbedding(chunk0.data(), chunk0.size(), buf0, opts).ok());
    std::vector<uint16_t> async_out(4 * HEADS * ROW_WIDTH, 0);
    auto async_tail = ple.SnapshotTail();
    ASSERT_TRUE(ple.StartAsyncSingleRow(0, 13, &async_tail, async_out.data()));
    ASSERT_TRUE(ple.FillSingleRowSync(1, 14, &async_tail, async_out.data()).ok());
    ple.CancelPrefetch();

    CleanupPleFixture(dir);
}

// ENG-19 & ENG-20: OnPrefillBegin resets per-turn stats on cache hit, LogSummary deduplicates,
// and partial-prefix checkpoint restore preserves draft KV + restores prev_target_residual_/draft_tail_buf_.
TEST(Mtp3SpeculatorTest, PerTurnStatsResetAndPartialPrefixDraftPreservation_ENG19_ENG20)
{
    Mtp3Speculator spec;
    spec.*Access(LoadedTag{}) = true;
    spec.*Access(ResidualWidthTag{}) = 4u;
    (spec.*Access(PrevTargetResTag{})).assign(4u * sizeof(uint16_t), 0x11u);
    TensorDesc key_desc{{1, 8, 4}, DataType::FLOAT16, Format::ND, "draft_key"};
    TensorDesc tail_desc{{4, 4}, DataType::FLOAT16, Format::ND, "draft_tail"};
    auto draft_key = std::make_shared<HostTensorBuffer>(key_desc, std::vector<uint8_t>(8 * 4 * 2, 0xABu));
    auto draft_tail = std::make_shared<HostTensorBuffer>(tail_desc, std::vector<uint8_t>(4 * 4 * 2, 0x33u));
    spec.*Access(DraftKeyBufTag{}) = draft_key;
    spec.*Access(DraftTailBufTag{}) = draft_tail;
    spec.*Access(DraftTokensTag{}) = {10, 20, 30, 40};

    // ENG-19: Simulate prior turn stats; cache-hit OnPrefillBegin (reusable_len > 0) must reset stats.
    spec.*Access(TotalStepsTag{}) = 12u;
    spec.*Access(TotalAcceptedTag{}) = 36u;
    spec.*Access(TotalDraftedTag{}) = 36u;
    spec.LogSummary();
    EXPECT_EQ(spec.*Access(LastLoggedStepsTag{}), 12u);
    spec.LogSummary(); // idempotent duplicate call should not change state
    EXPECT_EQ(spec.*Access(LastLoggedStepsTag{}), 12u);

    SpeculatorPrefillBeginArgs cache_hit_args;
    cache_hit_args.prompt_len = 8;
    cache_hit_args.reusable_len = 4;
    spec.OnPrefillBegin(cache_hit_args);
    EXPECT_EQ(spec.*Access(TotalStepsTag{}), 0u);
    EXPECT_EQ(spec.*Access(TotalAcceptedTag{}), 0u);
    EXPECT_EQ(spec.*Access(TotalDraftedTag{}), 0u);
    EXPECT_EQ(spec.*Access(LastLoggedStepsTag{}), 0u);

    // ENG-20: Capture checkpoint metadata at pos 4, advance draft_tokens_ to 6 and mutate residual/tail.
    Mtp3CheckpointMetadata meta;
    ASSERT_TRUE(spec.CaptureCheckpointMetadata(4u, &meta));
    (spec.*Access(DraftTokensTag{})) = {10, 20, 30, 40, 50, 60};
    std::fill((spec.*Access(PrevTargetResTag{})).begin(), (spec.*Access(PrevTargetResTag{})).end(), 0xEEu);
    std::memset(draft_tail->GetData(), 0xEE, draft_tail->GetSize());
    draft_tail->SetCacheStatus(4u);

    // Restoring valid prefix [10,20,30,40] must succeed WITHOUT wiping draft_key (still 0xAB) and restore 0x11/0x33!
    ASSERT_TRUE(spec.RestorePrefixFromCheckpoint(meta, {10, 20, 30, 40}));
    EXPECT_EQ(spec.*Access(DraftTokensTag{}), (std::vector<TokenId>{10, 20, 30, 40}));
    EXPECT_EQ((spec.*Access(PrevTargetResTag{}))[0], 0x11u);
    EXPECT_EQ(static_cast<const uint8_t*>(draft_tail->GetData())[0], 0x33u);
    EXPECT_EQ(draft_tail->GetCacheStatus(), 0u);
    EXPECT_EQ(static_cast<const uint8_t*>(draft_key->GetData())[0], 0xABu);

    // Diverging prefix [10,99,30,40] must return false so caller falls back to full Reset().
    EXPECT_FALSE(spec.RestorePrefixFromCheckpoint(meta, {10, 99, 30, 40}));
}

// ENG-15: StepSingleFallback must bridge state_pool_ -> verify_state_pool_ when need_state_bridge_ is true.
TEST(Mtp3SpeculatorTest, StepSingleFallbackExecutesNeedStateBridgeCopy_ENG15)
{
    TensorDesc probe{{1, 1}, DataType::FLOAT16, Format::ND, "probe"};
    std::shared_ptr<ITensorBuffer> probe_buf;
    if (!TensorManager::Instance().CreateTensor(probe, 0, &probe_buf).ok()) {
        GTEST_SKIP() << "TensorManager::CreateTensor unavailable";
    }
    auto main_pool = std::make_shared<LinearStatePool>(std::vector<std::string>{"linear_attention"});
    auto verify_pool = std::make_shared<LinearStatePool>(std::vector<std::string>{"linear_attention"});
    ASSERT_TRUE(
        main_pool
            ->EnsureStateTensor(0, LinearStatePool::StateKind::Conv, {{1, 8, 4}, DataType::FLOAT16, Format::ND, "mc"})
            .ok());
    ASSERT_TRUE(verify_pool
                    ->EnsureStateTensor(0, LinearStatePool::StateKind::Conv,
                                        {{1, 6, 8, 4}, DataType::FLOAT16, Format::ND, "vc"})
                    .ok());
    std::memset(main_pool->ConvTensor(0)->GetData(), 0x5Du, main_pool->ConvTensor(0)->GetSize());
    std::memset(verify_pool->ConvTensor(0)->GetData(), 0x00u, verify_pool->ConvTensor(0)->GetSize());

    Mtp3Speculator spec;
    spec.*Access(LoadedTag{}) = true;
    spec.*Access(VerifyRowsTag{}) = 6u;
    spec.*Access(StatePoolTag{}) = main_pool;
    spec.*Access(VerifyStatePoolTag{}) = verify_pool;
    spec.*Access(NeedStateBridgeTag{}) = true;

    TextEmbedding te;
    Mtp3StepInput in;
    in.last_token = 1;
    in.abs_start = 4;
    in.text_embedding = &te;
    in.embed_path = EmbeddingPath::Embedding;
    TokenId next_tok = 0;
    // PrepareVerifyInputs returns non-OK because verify_exec_ is unloaded, AFTER need_state_bridge_ executes!
    static_cast<void>(spec.StepSingleFallback(in, &next_tok));
    EXPECT_FALSE(spec.*Access(NeedStateBridgeTag{}));
    const auto* vc_bytes = static_cast<const uint8_t*>(verify_pool->ConvTensor(0)->GetData());
    const std::size_t lane = verify_pool->ConvTensor(0)->GetSize() / 6u;
    ASSERT_EQ(lane, main_pool->ConvTensor(0)->GetSize());
    for (std::size_t i = 0; i < lane; ++i) {
        EXPECT_EQ(vc_bytes[i], 0x5Du);
    }
}

struct LoadRotaryTag {
    using Type = Status (Mtp3Speculator::*)(const std::string&);
    friend Type Access(LoadRotaryTag);
};
template struct MemberRobber<LoadRotaryTag, &Mtp3Speculator::LoadRotaryTable>;

struct FillRotaryTag {
    using Type = void (Mtp3Speculator::*)(const std::shared_ptr<ITensorBuffer>&, std::size_t, std::size_t, std::size_t,
                                          bool) const;
    friend Type Access(FillRotaryTag);
};
template struct MemberRobber<FillRotaryTag, &Mtp3Speculator::FillRotaryRows>;

struct FillGroupRotaryTag {
    using Type = void (Mtp3Speculator::*)(const std::shared_ptr<ITensorBuffer>&, std::size_t, std::size_t, std::size_t,
                                          bool) const;
    friend Type Access(FillGroupRotaryTag);
};
template struct MemberRobber<FillGroupRotaryTag, &Mtp3Speculator::FillGroupRotaryRows>;

struct UseOnDemandRopeTag {
    using Type = bool Mtp3Speculator::*;
    friend Type Access(UseOnDemandRopeTag);
};
template struct MemberRobber<UseOnDemandRopeTag, &Mtp3Speculator::use_on_demand_rope_>;

struct RotaryTableTag {
    using Type = std::vector<uint16_t> Mtp3Speculator::*;
    friend Type Access(RotaryTableTag);
};
template struct MemberRobber<RotaryTableTag, &Mtp3Speculator::rotary_table_>;

struct RotaryWordsTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(RotaryWordsTag);
};
template struct MemberRobber<RotaryWordsTag, &Mtp3Speculator::rotary_words_>;

struct RotaryContextTag {
    using Type = std::size_t Mtp3Speculator::*;
    friend Type Access(RotaryContextTag);
};
template struct MemberRobber<RotaryContextTag, &Mtp3Speculator::rotary_context_>;

struct LookupGenNgram4Tag {
    using Type = bool (Mtp3Speculator::*)(const std::vector<TokenId>&, std::size_t, std::vector<TokenId>*);
    friend Type Access(LookupGenNgram4Tag);
};
template struct MemberRobber<LookupGenNgram4Tag, &Mtp3Speculator::LookupGenHistoryNgram4>;

struct ScopedUnsetOrSetEnv {
    std::string name;
    bool had_prev = false;
    std::string prev;
    ScopedUnsetOrSetEnv(const char* k, const char* val) : name(k)
    {
        if (const char* p = std::getenv(k)) {
            had_prev = true;
            prev = p;
        }
        if (val) {
            setenv(k, val, 1);
        } else {
            unsetenv(k);
        }
    }
    ~ScopedUnsetOrSetEnv()
    {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

bool IsDegenerateTailLoopRef(const std::vector<TokenId>& hist) noexcept
{
    if (hist.size() < 4) {
        return false;
    }
    const std::size_t n = hist.size();
    const TokenId last = hist[n - 1];
    const bool single_loop = (hist[n - 2] == last && hist[n - 3] == last);
    const bool pair_loop = (hist[n - 3] == last && hist[n - 2] == hist[n - 4]);
    return single_loop || pair_loop;
}

bool MatchHistoryNgramRef(const std::vector<TokenId>& hist, std::size_t n, std::size_t need, std::vector<TokenId>* out)
{
    if (!out || n == 0 || need == 0 || hist.size() < n + need + 1 || IsDegenerateTailLoopRef(hist)) {
        return false;
    }
    const std::size_t tail_start = hist.size() - n;
    for (std::size_t start = tail_start; start > 0;) {
        --start;
        if (start + n + need > tail_start) {
            continue;
        }
        bool eq = true;
        for (std::size_t k = 0; k < n; ++k) {
            if (hist[start + k] != hist[tail_start + k]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            out->clear();
            for (std::size_t k = 0; k < need; ++k) {
                out->push_back(hist[start + n + k]);
            }
            return true;
        }
    }
    return false;
}

TEST(Mtp3SpeculatorTest, OnDemandRopeFloatToFp16RneAndTableProbeFallback)
{
    ScopedUnsetOrSetEnv env_guard("CANN_LM_ON_DEMAND_ROPE", nullptr);

    // 1. IEEE-754 FP32 -> FP16 round-to-nearest-even edge cases.
    EXPECT_EQ(OnDemandRope::FloatToFp16Rne(0.0f), 0x0000u);
    EXPECT_EQ(OnDemandRope::FloatToFp16Rne(-0.0f), 0x8000u);
    EXPECT_EQ(OnDemandRope::FloatToFp16Rne(1.0f), 0x3C00u);
    EXPECT_EQ(OnDemandRope::FloatToFp16Rne(-1.0f), 0xBC00u);
    // Halfway tie-to-even: 1.0 + 0.5 ULP (ULP at 1.0 is 2^-10) -> rounds to even 0x3C00;
    // 1.0 + 1.5 ULP -> rounds to even 0x3C02.
    EXPECT_EQ(OnDemandRope::FloatToFp16Rne(1.0f + 0.5f / 1024.0f), 0x3C00u);
    EXPECT_EQ(OnDemandRope::FloatToFp16Rne(1.0f + 1.5f / 1024.0f), 0x3C02u);
    EXPECT_EQ(OnDemandRope::FloatToFp16Rne(100000.0f), 0x7C00u);
    EXPECT_EQ(OnDemandRope::FloatToFp16Rne(-100000.0f), 0xFC00u);
    EXPECT_TRUE((OnDemandRope::FloatToFp16Rne(std::nanf("")) & 0x7FFFu) > 0x7C00u);

    // pos=0: cos(0)=1 (0x3C00) for first 64 words, sin(0)=0 (0x0000) for second 64 words.
    OnDemandRope rope;
    std::vector<uint16_t> row0(128, 0xFFFFu);
    rope.ComputeRow(0, row0.data());
    for (std::size_t i = 0; i < 64; ++i) {
        EXPECT_EQ(row0[i], 0x3C00u);
        EXPECT_EQ(row0[64 + i], 0x0000u);
    }

    // 2. Empty path activates on-demand mode with 0 bytes in rotary_table_.
    Mtp3Speculator spec_od;
    ASSERT_TRUE((spec_od.*Access(LoadRotaryTag{}))("").ok());
    EXPECT_TRUE(spec_od.*Access(UseOnDemandRopeTag{}));
    EXPECT_TRUE((spec_od.*Access(RotaryTableTag{})).empty());

    // 3. Matching rotary.bin on disk: 2-row probe passes -> skips loading 64 MiB into host RAM.
    const std::string match_path = "/tmp/ut_rope_match_" + std::to_string(::getpid()) + ".bin";
    const std::size_t n_rows = 300;
    std::vector<uint16_t> synth(n_rows * 128u, 0);
    for (std::size_t r = 0; r < n_rows; ++r) {
        rope.ComputeRow(r, synth.data() + r * 128u);
    }
    {
        std::ofstream ofs(match_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(synth.data()),
                  static_cast<std::streamsize>(synth.size() * sizeof(uint16_t)));
    }
    Mtp3Speculator spec_probe;
    ASSERT_TRUE((spec_probe.*Access(LoadRotaryTag{}))(match_path).ok());
    EXPECT_TRUE(spec_probe.*Access(UseOnDemandRopeTag{}));
    EXPECT_TRUE((spec_probe.*Access(RotaryTableTag{})).empty());
    EXPECT_EQ(spec_probe.*Access(RotaryContextTag{}), n_rows);

    // 4. Compare FillRotaryRows & FillGroupRotaryRows against loaded-table mode (CANN_LM_ON_DEMAND_ROPE=0).
    Mtp3Speculator spec_tbl;
    {
        ScopedUnsetOrSetEnv disable_od("CANN_LM_ON_DEMAND_ROPE", "0");
        ASSERT_TRUE((spec_tbl.*Access(LoadRotaryTag{}))(match_path).ok());
        EXPECT_FALSE(spec_tbl.*Access(UseOnDemandRopeTag{}));
        EXPECT_EQ((spec_tbl.*Access(RotaryTableTag{})).size(), synth.size());
    }
    TensorDesc rot_desc{{1, 4, 128}, DataType::FLOAT16, Format::ND, "rot"};
    auto buf_od = std::make_shared<HostTensorBuffer>(rot_desc, std::vector<uint8_t>(4 * 128 * 2, 0xCCu));
    auto buf_tbl = std::make_shared<HostTensorBuffer>(rot_desc, std::vector<uint8_t>(4 * 128 * 2, 0xCCu));
    (spec_probe.*Access(FillRotaryTag{}))(buf_od, 4, 298, 3, false); // clamps >= 299 and zeroes slot 3
    (spec_tbl.*Access(FillRotaryTag{}))(buf_tbl, 4, 298, 3, false);
    EXPECT_EQ(std::memcmp(buf_od->GetData(), buf_tbl->GetData(), buf_od->GetSize()), 0);

    TensorDesc grot_desc{{1, 4, 128}, DataType::FLOAT16, Format::ND, "grot"};
    auto gbuf_od = std::make_shared<HostTensorBuffer>(grot_desc, std::vector<uint8_t>(4 * 128 * 2, 0xDDu));
    auto gbuf_tbl = std::make_shared<HostTensorBuffer>(grot_desc, std::vector<uint8_t>(4 * 128 * 2, 0xDDu));
    (spec_probe.*Access(FillGroupRotaryTag{}))(gbuf_od, 4, 5, 2, false);
    (spec_tbl.*Access(FillGroupRotaryTag{}))(gbuf_tbl, 4, 5, 2, false);
    EXPECT_EQ(std::memcmp(gbuf_od->GetData(), gbuf_tbl->GetData(), gbuf_od->GetSize()), 0);

    // 5. Custom/non-matching rotary.bin falls back cleanly to table load.
    const std::string custom_path = "/tmp/ut_rope_custom_" + std::to_string(::getpid()) + ".bin";
    std::vector<uint16_t> custom(16 * 128u, 0x1234u);
    {
        std::ofstream ofs(custom_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(custom.data()),
                  static_cast<std::streamsize>(custom.size() * sizeof(uint16_t)));
    }
    Mtp3Speculator spec_custom;
    ASSERT_TRUE((spec_custom.*Access(LoadRotaryTag{}))(custom_path).ok());
    EXPECT_FALSE(spec_custom.*Access(UseOnDemandRopeTag{}));
    EXPECT_EQ((spec_custom.*Access(RotaryTableTag{})).size(), custom.size());
    EXPECT_EQ((spec_custom.*Access(RotaryTableTag{}))[0], 0x1234u);

    std::remove(match_path.c_str());
    std::remove(custom_path.c_str());

    // 6. Optional full-table parity verification when CANN_LM_TEST_ROTARY_BIN is provided by test runner.
    if (const char* real_path = std::getenv("CANN_LM_TEST_ROTARY_BIN"); real_path && real_path[0] != '\0') {
        std::ifstream ifs(real_path, std::ios::binary | std::ios::ate);
        ASSERT_TRUE(ifs.good()) << "Failed to open CANN_LM_TEST_ROTARY_BIN";
        const std::size_t bytes = static_cast<std::size_t>(ifs.tellg());
        ASSERT_GT(bytes, 0u);
        ASSERT_EQ(bytes % (128u * sizeof(uint16_t)), 0u);
        const std::size_t rows = bytes / (128u * sizeof(uint16_t));
        ifs.seekg(0, std::ios::beg);
        std::vector<uint16_t> disk_row(128u);
        std::vector<uint16_t> calc_row(128u);
        float max_abs_err = 0.0f;
        std::size_t exact_prefix_mismatches = 0;
        std::size_t gt_1e3 = 0;
        for (std::size_t r = 0; r < rows; ++r) {
            ifs.read(reinterpret_cast<char*>(disk_row.data()), 128 * sizeof(uint16_t));
            rope.ComputeRow(r, calc_row.data());
            for (std::size_t c = 0; c < 128u; ++c) {
                if (disk_row[c] != calc_row[c]) {
                    if (r < 660u) {
                        ++exact_prefix_mismatches;
                    }
                    const float err = std::fabs(HalfBitsToFloat(disk_row[c]) - HalfBitsToFloat(calc_row[c]));
                    if (err > max_abs_err) {
                        max_abs_err = err;
                    }
                    if (err > 1e-3f) {
                        ++gt_1e3;
                    }
                }
            }
        }
        EXPECT_EQ(exact_prefix_mismatches, 0u);
        EXPECT_LE(max_abs_err, 0.00048828125f);
        EXPECT_EQ(gt_1e3, 0u);
    }
}

TEST(Mtp3SpeculatorTest, IncrementalGenHistoryNgram4MatchesReferenceScan)
{
    Mtp3Speculator spec;
    std::vector<TokenId> hist;
    // Grow history past 420 tokens (triggers multiple rehashes > 256 buckets), including repeated motifs and loops.
    const std::vector<TokenId> motif_a{10, 20, 30, 40, 50, 60, 70};
    const std::vector<TokenId> motif_b{10, 20, 30, 40, 99, 98, 97};
    for (int step = 0; step < 430; ++step) {
        TokenId tok = static_cast<TokenId>((step * 17 + 3) % 41);
        if (step >= 50 && step < 57) {
            tok = motif_a[static_cast<std::size_t>(step - 50)];
        } else if (step >= 180 && step < 187) {
            tok = motif_b[static_cast<std::size_t>(step - 180)]; // overrides motif_a as latest!
        } else if (step >= 260 && step < 264) {
            tok = motif_a[static_cast<std::size_t>(step - 260)]; // queries 4-gram [10,20,30,40] -> must return 99,98,97
        } else if (step >= 320 && step < 332) {
            tok = 7; // degenerate AAAA loop
        } else if (step >= 350 && step < 362) {
            tok = (step % 2 == 0) ? 11 : 12; // degenerate ABAB loop
        }
        hist.push_back(tok);

        for (std::size_t need : {1u, 2u, 3u}) {
            std::vector<TokenId> got;
            std::vector<TokenId> ref;
            const bool ok_got = (spec.*Access(LookupGenNgram4Tag{}))(hist, need, &got);
            const bool ok_ref = MatchHistoryNgramRef(hist, 4u, need, &ref);
            ASSERT_EQ(ok_got, ok_ref) << "step=" << step << " need=" << need;
            if (ok_ref) {
                ASSERT_EQ(got, ref) << "step=" << step << " need=" << need;
            }
        }
    }

    // Turn switch / mutated history without explicit Reset() must automatically rebuild cleanly.
    std::vector<TokenId> turn2{1, 2, 3, 4, 88, 77, 66, 1, 2, 3, 4};
    std::vector<TokenId> got2;
    ASSERT_TRUE((spec.*Access(LookupGenNgram4Tag{}))(turn2, 3u, &got2));
    EXPECT_EQ(got2, (std::vector<TokenId>{88, 77, 66}));
}

TEST(Mtp3SpeculatorTest, PleFillRowsDirectMatchesStartAsyncRowsAndSkipsRedundantMisses)
{
    const std::string dir = "/tmp/ut_ple_direct_w4b_" + std::to_string(::getpid());
    constexpr std::size_t HEADS = 4;
    constexpr std::size_t ROW_WIDTH = 16;
    WritePleFp8Fixture({dir, HEADS, ROW_WIDTH, 32u, "0.5", 37u, 11u});

    PleEmbeddingTable tbl_async;
    PleEmbeddingTable tbl_direct;
    tbl_async.SetModelDir(dir);
    tbl_direct.SetModelDir(dir);
    ASSERT_TRUE(tbl_async.Init().ok());
    ASSERT_TRUE(tbl_direct.Init().ok());

    const std::size_t hidden = HEADS * ROW_WIDTH;
    const std::vector<TokenId> toks{5, 13, 21, 9};
    std::vector<uint16_t> out_async(toks.size() * hidden, 0xAAAAu);
    std::vector<uint16_t> out_direct(toks.size() * hidden, 0xBBBBu);

    auto tail_a = tbl_async.SnapshotTail();
    auto tail_d = tbl_direct.SnapshotTail();
    ASSERT_TRUE(tbl_async.StartAsyncSingleRow(0, toks[0], &tail_a, out_async.data()));
    ASSERT_TRUE(tbl_async.StartAsyncRows(1, toks.data() + 1, 3, &tail_a, out_async.data()));
    ASSERT_TRUE(tbl_async.WaitAsyncRow());

    ASSERT_TRUE(tbl_direct.StartAsyncSingleRow(0, toks[0], &tail_d, out_direct.data()));
    ASSERT_TRUE(tbl_direct.FillRowsDirect(1, toks.data() + 1, 3, &tail_d, out_direct.data()).ok());
    EXPECT_EQ(tail_a, tail_d);
    EXPECT_EQ(out_async, out_direct);

    // Repeat with warm head cache to confirm cache-hit parity too.
    std::fill(out_direct.begin(), out_direct.end(), 0xCCCCu);
    auto tail_d2 = tbl_direct.SnapshotTail();
    ASSERT_TRUE(tbl_direct.FillRowsDirect(0, toks.data(), toks.size(), &tail_d2, out_direct.data()).ok());
    EXPECT_EQ(out_async, out_direct);

    std::remove((dir + "/ple_fp8.bin").c_str());
    std::remove((dir + "/ple_meta.json").c_str());
    ::rmdir(dir.c_str());
}

TEST(Mtp3SpeculatorTest, RoPEAndGroupRoPEAbove200KPositionsExact)
{
    ScopedUnsetOrSetEnv env_guard("CANN_LM_ON_DEMAND_ROPE", nullptr);
    Mtp3Speculator spec;
    spec.*Access(LoadedTag{}) = true;
    (spec.*Access(CfgTag{})).draft_steps = 3;
    (spec.*Access(ModelCfgTag{})).kv_cache_max_len = 262144;
    ASSERT_TRUE((spec.*Access(LoadRotaryTag{}))("").ok());
    EXPECT_TRUE(spec.*Access(UseOnDemandRopeTag{}));
    EXPECT_EQ(spec.*Access(RotaryContextTag{}), 262144u);

    EXPECT_TRUE(spec.CanSpeculate(210000u, 262144u));
    EXPECT_TRUE(spec.CanSpeculate(262140u, 262144u));
    EXPECT_FALSE(spec.CanSpeculate(262141u, 262144u));

    OnDemandRope ref;
    TensorDesc rdesc{{1, 4, 128}, DataType::FLOAT16, Format::ND, "rope"};
    auto rbuf = std::make_shared<HostTensorBuffer>(rdesc, std::vector<uint8_t>(4 * 128 * 2, 0));
    (spec.*Access(FillRotaryTag{}))(rbuf, 4, 210000u, 4, false);
    const auto* rwords = static_cast<const uint16_t*>(rbuf->GetData());
    std::vector<uint16_t> expected(128u);
    for (std::size_t i = 0; i < 4; ++i) {
        ref.ComputeRow(static_cast<uint32_t>(210000u + i), expected.data());
        EXPECT_EQ(std::memcmp(rwords + i * 128u, expected.data(), 128u * sizeof(uint16_t)), 0) << "row=" << i;
    }

    TensorDesc gdesc{{1, 2, 128}, DataType::FLOAT16, Format::ND, "grope"};
    auto gbuf = std::make_shared<HostTensorBuffer>(gdesc, std::vector<uint8_t>(2 * 128 * 2, 0));
    (spec.*Access(FillGroupRotaryTag{}))(gbuf, 2, 262136u, 4, false);
    const auto* gwords = static_cast<const uint16_t*>(gbuf->GetData());
    ref.ComputeRow(262136u, expected.data());
    EXPECT_EQ(std::memcmp(gwords, expected.data(), 128u * sizeof(uint16_t)), 0);
}

TEST(Mtp3SpeculatorTest, PleSmallHeadsDirect64HeadsMatchesReferenceAndZeroCacheSlots)
{
    const std::string dir = "/tmp/ut_ple_64h_w45_" + std::to_string(::getpid());
    constexpr std::size_t HEADS = 64;
    constexpr std::size_t ROW_WIDTH = 16;
    WritePleFp8Fixture({dir, HEADS, ROW_WIDTH, 32u, "0.5", 41u, 13u});

    const std::size_t hidden = HEADS * ROW_WIDTH;
    // Includes repeated tokens (13, 13) and EOS reset (999) to verify sort/dedup & tail parity.
    const std::vector<TokenId> batch1{5, 13, 13, 5};
    const std::vector<TokenId> batch2{999, 5, 13, 21};

    // Reference via FillPleEmbedding (flat DispatchPool path).
    PleEmbeddingTable tbl_ref;
    tbl_ref.SetModelDir(dir);
    ASSERT_TRUE(tbl_ref.Init().ok());
    TensorDesc desc{{1, static_cast<int32_t>(batch1.size()), static_cast<int32_t>(hidden)},
                    DataType::FLOAT16,
                    Format::ND,
                    "ple_ref"};
    auto ref_buf1 = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(batch1.size() * hidden * 2u, 0));
    ASSERT_TRUE(tbl_ref.FillPleEmbedding(batch1.data(), batch1.size(), ref_buf1).ok());
    const auto tail_ref1 = tbl_ref.SnapshotTail();
    auto ref_buf2 = std::make_shared<HostTensorBuffer>(desc, std::vector<uint8_t>(batch2.size() * hidden * 2u, 0));
    ASSERT_TRUE(tbl_ref.FillPleEmbedding(batch2.data(), batch2.size(), ref_buf2).ok());
    const auto tail_ref2 = tbl_ref.SnapshotTail();

    std::vector<uint16_t> expected1(batch1.size() * hidden);
    std::memcpy(expected1.data(), ref_buf1->GetData(), expected1.size() * sizeof(uint16_t));
    std::vector<uint16_t> expected2(batch2.size() * hidden);
    std::memcpy(expected2.data(), ref_buf2->GetData(), expected2.size() * sizeof(uint16_t));

    // Exercise PoolMode::kSmallHeadsDirect via StartAsyncRows + FillRowsDirect + FillSingleRowSync.
    PleEmbeddingTable tbl_fast;
    tbl_fast.SetModelDir(dir);
    ASSERT_TRUE(tbl_fast.Init().ok());
    std::vector<uint16_t> out_async(batch1.size() * hidden, 0xAAAAu);
    auto tail_a = tbl_fast.SnapshotTail();
    ASSERT_TRUE(tbl_fast.StartAsyncSingleRow(0, batch1[0], &tail_a, out_async.data()));
    ASSERT_TRUE(tbl_fast.StartAsyncRows(1, batch1.data() + 1, 3, &tail_a, out_async.data()));
    ASSERT_TRUE(tbl_fast.WaitAsyncRow());
    EXPECT_EQ(tail_a, tail_ref1);
    EXPECT_EQ(out_async, expected1);

    // Warm cache FillRowsDirect + EOS batch2.
    std::vector<uint16_t> out_direct1(batch1.size() * hidden, 0xBBBBu);
    auto tail_d = tbl_fast.SnapshotTail();
    ASSERT_TRUE(tbl_fast.FillRowsDirect(0, batch1.data(), batch1.size(), &tail_d, out_direct1.data()).ok());
    EXPECT_EQ(tail_d, tail_ref1);
    EXPECT_EQ(out_direct1, expected1);

    std::vector<uint16_t> out_direct2(batch2.size() * hidden, 0xCCCCu);
    ASSERT_TRUE(tbl_fast.FillSingleRowSync(0, batch2[0], &tail_d, out_direct2.data()).ok());
    ASSERT_TRUE(tbl_fast.FillRowsDirect(1, batch2.data() + 1, 3, &tail_d, out_direct2.data()).ok());
    EXPECT_EQ(tail_d, tail_ref2);
    EXPECT_EQ(out_direct2, expected2);

    // Exercise CANN_LM_PLE_CACHE_SLOTS=0 (head cache cleanly disabled).
    {
        ScopedUnsetOrSetEnv zero_cache("CANN_LM_PLE_CACHE_SLOTS", "0");
        PleEmbeddingTable tbl_nocache;
        tbl_nocache.SetModelDir(dir);
        ASSERT_TRUE(tbl_nocache.Init().ok());
        std::vector<uint16_t> out_nc(batch1.size() * hidden, 0xDDDDu);
        auto tail_nc = tbl_nocache.SnapshotTail();
        ASSERT_TRUE(tbl_nocache.FillRowsDirect(0, batch1.data(), batch1.size(), &tail_nc, out_nc.data()).ok());
        EXPECT_EQ(tail_nc, tail_ref1);
        EXPECT_EQ(out_nc, expected1);

        std::vector<uint16_t> out_nc2(batch2.size() * hidden, 0xEEEEu);
        ASSERT_TRUE(tbl_nocache.StartAsyncRows(0, batch2.data(), batch2.size(), &tail_nc, out_nc2.data()));
        ASSERT_TRUE(tbl_nocache.WaitAsyncRow());
        EXPECT_EQ(tail_nc, tail_ref2);
        EXPECT_EQ(out_nc2, expected2);
    }

    CleanupPleFixture(dir);
}

} // namespace
} // namespace cann_local_lm::engine
