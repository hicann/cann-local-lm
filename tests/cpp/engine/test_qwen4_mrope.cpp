// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/c/c_api.h"
#include "api/cpp/engine_executor.h"
#include "core/component/input_assembler/input_assembler.h"
#include "core/component/kv_cache_pool/kv_cache_pool.h"
#include "core/component/linear_state_pool/linear_state_pool.h"
#include "core/component/mtp3_speculator/mtp3_speculator.h"
#include "core/component/text_embedding/modality_rows.h"
#include "core/component/text_embedding/text_embedding.h"
#include "model/built_model.h"
#include "model_manager/model_manager.h"
#include "tensor/nd_tensor_buffer.h"
#include "utils/data_type_utils.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qwen4_mrope_mock {

constexpr int32_t kVocabWidth = 512;
constexpr int32_t kKvMaxLen = 64;
constexpr int32_t kKvHeads = 2;
constexpr int32_t kHeadDim = 8;
constexpr int32_t kPrefillRows = 8;
constexpr int32_t kResWidth = 16;

struct RunRecord {
    std::string role;
    std::vector<int32_t> new_kv_pos;
    std::vector<int32_t> position_ids;
    std::vector<int32_t> draft_extent;
    std::vector<uint16_t> input_embed;
    std::vector<uint16_t> target_residual;
    std::vector<uint16_t> next_embedding;
    std::vector<uint16_t> rotary_cos_sin;
    std::vector<uint16_t> group_rotary_cos_sin;
    std::vector<uint16_t> draft_rope;
    std::vector<uint16_t> draft_group_rope;
};

struct MockState {
    std::mutex mtx;
    int32_t hidden_size = 16;
    bool hybrid_linear = false;
    bool include_position_ids = false;
    int32_t forced_next_token = 4; // 'a' in bpe_fixture_tokenizer.json
    int fail_on_run_index = -1;    // 0-based run index to fail on (-1 = never)
    int fm_release_calls = 0;
    int fm_recover_calls = 0;
    std::vector<RunRecord> runs;

    void Reset(int32_t hidden = 16, bool hybrid = false, bool with_pos_ids = false)
    {
        std::lock_guard<std::mutex> lk(mtx);
        hidden_size = hidden;
        hybrid_linear = hybrid;
        include_position_ids = with_pos_ids;
        forced_next_token = 4;
        fail_on_run_index = -1;
        fm_release_calls = 0;
        fm_recover_calls = 0;
        runs.clear();
    }
};

MockState g_mock;

class HostTensorBuffer final : public hiai::INDTensorBuffer {
public:
    explicit HostTensorBuffer(const hiai::NDTensorDesc& desc) : desc_(desc)
    {
        std::size_t elem = cann_local_lm::engine::DataTypeElemSize(desc_.dataType);
        if (elem == 0) {
            elem = 4;
        }
        std::size_t count = 1;
        for (int32_t d : desc_.dims) {
            count *= static_cast<std::size_t>(d > 0 ? d : 1);
        }
        data_.resize(std::max<std::size_t>(elem, count * elem), 0);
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

hiai::NDTensorDesc MakeDesc(const char* name, hiai::DataType dt, std::vector<int32_t> dims)
{
    hiai::NDTensorDesc d;
    d.tensorName = name;
    d.dataType = dt;
    d.format = hiai::Format::ND;
    d.dims = std::move(dims);
    return d;
}

class MockBuiltModel final : public hiai::IBuiltModel {
public:
    hiai::Status RestoreFromBuffer(const std::shared_ptr<hiai::IBuffer>& buffer) override
    {
        if (!buffer || !buffer->GetData() || buffer->GetSize() == 0) {
            return hiai::FAILURE;
        }
        const std::string tag(static_cast<const char*>(buffer->GetData()), buffer->GetSize());
        ParseTag(tag);
        return hiai::SUCCESS;
    }
    hiai::Status RestoreFromFile(const char* file) override
    {
        if (!file || !*file) {
            return hiai::FAILURE;
        }
        ParseTag(file);
        return hiai::SUCCESS;
    }
    void SetName(const std::string&) override {}

    std::vector<hiai::NDTensorDesc> GetInputTensorDescs() const override
    {
        int32_t hidden = 16;
        bool hybrid = false;
        bool with_pos = false;
        {
            std::lock_guard<std::mutex> lk(g_mock.mtx);
            hidden = g_mock.hidden_size;
            hybrid = g_mock.hybrid_linear;
            with_pos = g_mock.include_position_ids;
        }
        std::vector<hiai::NDTensorDesc> ins;
        if (role_ == "alias_draft_test") {
            ins.push_back(MakeDesc("input_embed", hiai::DataType::FLOAT16, {1, kPrefillRows, hidden}));
            ins.push_back(MakeDesc("draft_key", hiai::DataType::FLOAT16, {1, 2, 256, 64}));
            ins.push_back(MakeDesc("draft_value", hiai::DataType::FLOAT16, {1, 2, 256, 64}));
            ins.push_back(MakeDesc("draft_tail", hiai::DataType::FLOAT16, {1, 4}));
            return ins;
        }
        if (role_ == "draft_prefill") {
            ins.push_back(MakeDesc("target_residual", hiai::DataType::FLOAT16, {kPrefillRows, kResWidth}));
            ins.push_back(MakeDesc("next_embedding", hiai::DataType::FLOAT16, {kPrefillRows, hidden}));
            ins.push_back(MakeDesc("draft_rope", hiai::DataType::FLOAT16, {kPrefillRows, 128}));
            ins.push_back(MakeDesc("draft_group_rope", hiai::DataType::FLOAT16, {kPrefillRows / 4, 128}));
            ins.push_back(MakeDesc("draft_extent", hiai::DataType::INT32, {2}));
            ins.push_back(MakeDesc("draft_key", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("draft_value", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("draft_scale", hiai::DataType::FLOAT16, {1, 16}));
            ins.push_back(MakeDesc("draft_index", hiai::DataType::FLOAT16, {1, 16}));
            ins.push_back(MakeDesc("draft_tail", hiai::DataType::FLOAT16, {1, 4}));
            return ins;
        }
        if (role_ == "mtp_draft") {
            ins.push_back(MakeDesc("target_residual", hiai::DataType::FLOAT16, {1, kResWidth}));
            ins.push_back(MakeDesc("next_embedding", hiai::DataType::FLOAT16, {1, hidden}));
            ins.push_back(MakeDesc("draft_rope", hiai::DataType::FLOAT16, {1, 128}));
            ins.push_back(MakeDesc("draft_group_rope", hiai::DataType::FLOAT16, {1, 128}));
            ins.push_back(MakeDesc("draft_extent", hiai::DataType::INT32, {2}));
            ins.push_back(MakeDesc("draft_key", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("draft_value", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("draft_scale", hiai::DataType::FLOAT16, {1, 16}));
            ins.push_back(MakeDesc("draft_index", hiai::DataType::FLOAT16, {1, 16}));
            ins.push_back(MakeDesc("draft_tail", hiai::DataType::FLOAT16, {1, 4}));
            return ins;
        }
        if (role_ == "verify_s4") {
            ins.push_back(MakeDesc("input_embed", hiai::DataType::FLOAT16, {1, 4, hidden}));
            ins.push_back(MakeDesc("rotary_cos_sin", hiai::DataType::FLOAT16, {4, 128}));
            ins.push_back(MakeDesc("group_rotary_cos_sin", hiai::DataType::FLOAT16, {1, 128}));
            ins.push_back(MakeDesc("new_kv_cache_pos", hiai::DataType::INT32, {4}));
            ins.push_back(MakeDesc("attention_mask", hiai::DataType::FLOAT32, {1, 1, 4, kKvMaxLen}));
            ins.push_back(MakeDesc("past_key_in0", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("past_value_in0", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("previous_target_residual", hiai::DataType::FLOAT16, {1, kResWidth}));
            ins.push_back(MakeDesc("draft_rope", hiai::DataType::FLOAT16, {4, 128}));
            ins.push_back(MakeDesc("draft_group_rope", hiai::DataType::FLOAT16, {1, 128}));
            ins.push_back(MakeDesc("draft_extent", hiai::DataType::INT32, {2}));
            ins.push_back(MakeDesc("committed_slot", hiai::DataType::INT32, {1}));
            ins.push_back(MakeDesc("draft_key", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("draft_value", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("draft_scale", hiai::DataType::FLOAT16, {1, 16}));
            ins.push_back(MakeDesc("draft_index", hiai::DataType::FLOAT16, {1, 16}));
            ins.push_back(MakeDesc("draft_tail", hiai::DataType::FLOAT16, {1, 4}));
            return ins;
        }
        const int32_t seq = (role_ == "decode") ? 1 : (role_ == "prefill_s16" ? 16 : kPrefillRows);
        const int32_t groups = (seq > 4) ? (seq / 4) : 1;
        ins.push_back(MakeDesc("input_embed", hiai::DataType::FLOAT16, {1, seq, hidden}));
        if (with_pos) {
            ins.push_back(MakeDesc("position_ids", hiai::DataType::INT32, {1, seq}));
        } else {
            ins.push_back(MakeDesc("rotary_cos_sin", hiai::DataType::FLOAT16, {seq, 128}));
            ins.push_back(MakeDesc("group_rotary_cos_sin", hiai::DataType::FLOAT16, {groups, 128}));
        }
        ins.push_back(MakeDesc("new_kv_cache_pos", hiai::DataType::INT32, {seq}));
        ins.push_back(MakeDesc("attention_mask", hiai::DataType::FLOAT32, {1, 1, seq, kKvMaxLen}));
        ins.push_back(MakeDesc("past_key_in0", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
        ins.push_back(MakeDesc("past_value_in0", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
        if (hybrid) {
            ins.push_back(MakeDesc("conv_state_in_layer_1", hiai::DataType::FLOAT16, {1, 4}));
            ins.push_back(MakeDesc("rstate_in_layer_1", hiai::DataType::FLOAT16, {1, 8}));
        } else if (role_ != "prefill_s16" && role_ != "prefill_s8") {
            ins.push_back(MakeDesc("past_key_in1", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            ins.push_back(MakeDesc("past_value_in1", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
        }
        return ins;
    }

    std::vector<hiai::NDTensorDesc> GetOutputTensorDescs() const override
    {
        bool hybrid = false;
        {
            std::lock_guard<std::mutex> lk(g_mock.mtx);
            hybrid = g_mock.hybrid_linear;
        }
        if (role_ == "alias_draft_test") {
            return {MakeDesc("logits", hiai::DataType::FLOAT32, {1, kVocabWidth}),
                    MakeDesc("target_hidden", hiai::DataType::FLOAT16, {kPrefillRows, kResWidth}),
                    MakeDesc("draft_key_out", hiai::DataType::FLOAT16, {1, 2, 256, 64}),
                    MakeDesc("draft_value_out", hiai::DataType::FLOAT16, {1, 2, 256, 64}),
                    MakeDesc("draft_tail_out", hiai::DataType::FLOAT16, {1, 4})};
        }
        if (role_ == "draft_prefill") {
            return {MakeDesc("logits", hiai::DataType::FLOAT32, {1, kVocabWidth})};
        }
        if (role_ == "mtp_draft") {
            return {MakeDesc("logits", hiai::DataType::FLOAT32, {1, kVocabWidth}),
                    MakeDesc("target_residual", hiai::DataType::FLOAT16, {1, kResWidth})};
        }
        if (role_ == "verify_s4") {
            return {MakeDesc("logits", hiai::DataType::FLOAT32, {4, kVocabWidth}),
                    MakeDesc("target_residual", hiai::DataType::FLOAT16, {4, kResWidth})};
        }
        std::vector<hiai::NDTensorDesc> outs;
        outs.push_back(MakeDesc("logits", hiai::DataType::FLOAT32, {1, kVocabWidth}));
        if (role_ == "prefill_s16" || role_ == "prefill_s8") {
            const int32_t th_rows = (role_ == "prefill_s16") ? 16 : kPrefillRows;
            outs.push_back(MakeDesc("target_hidden", hiai::DataType::FLOAT16, {th_rows, kResWidth}));
        }
        outs.push_back(MakeDesc("", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
        outs.push_back(MakeDesc("", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
        if (hybrid) {
            outs.push_back(MakeDesc("conv_state_out_layer_1", hiai::DataType::FLOAT16, {1, 4}));
            outs.push_back(MakeDesc("rstate_out_layer_1", hiai::DataType::FLOAT16, {1, 8}));
        } else if (role_ != "prefill_s16" && role_ != "prefill_s8") {
            outs.push_back(MakeDesc("", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
            outs.push_back(MakeDesc("", hiai::DataType::FLOAT16, {1, kKvHeads, kKvMaxLen, kHeadDim}));
        }
        return outs;
    }

    void SetCustomData(const hiai::CustomModelData&) override {}
    const hiai::CustomModelData& GetCustomData() override { return custom_data_; }
    const std::string& Role() const noexcept { return role_; }

private:
    void ParseTag(const std::string& tag)
    {
        if (tag.find("alias_draft_test") != std::string::npos) {
            role_ = "alias_draft_test";
        } else if (tag.find("draft_prefill") != std::string::npos) {
            role_ = "draft_prefill";
        } else if (tag.find("mtp_draft") != std::string::npos) {
            role_ = "mtp_draft";
        } else if (tag.find("verify_s4") != std::string::npos) {
            role_ = "verify_s4";
        } else if (tag.find("prefill_s16") != std::string::npos) {
            role_ = "prefill_s16";
        } else if (tag.find("prefill_s8") != std::string::npos) {
            role_ = "prefill_s8";
        } else if (tag.find("decode") != std::string::npos) {
            role_ = "decode";
        } else {
            role_ = "prefill";
        }
    }

    std::string role_ = "prefill";
    hiai::CustomModelData custom_data_;
};

class MockModelManager final : public hiai::IModelManager {
public:
    hiai::Status Init(const hiai::ModelInitOptions&, const std::shared_ptr<hiai::IBuiltModel>& built,
                      const std::shared_ptr<hiai::IModelManagerListener>&) override
    {
        built_ = std::dynamic_pointer_cast<MockBuiltModel>(built);
        return built_ ? hiai::SUCCESS : hiai::FAILURE;
    }
    hiai::Status InitWeights(const std::string&) override { return hiai::SUCCESS; }
    hiai::Status DeinitWeights() override { return hiai::SUCCESS; }
    hiai::Status GetWeightBuffer(const std::string&, std::shared_ptr<hiai::IBuffer>&) override
    {
        return hiai::UNSUPPORTED;
    }
    hiai::Status FlushWeight(const std::string&, size_t, size_t) override { return hiai::UNSUPPORTED; }
    hiai::Status UpdateWeight(const std::string&, size_t, size_t, const void*) override { return hiai::UNSUPPORTED; }
    uint32_t GetModelID() override { return 1u; }
    hiai::Status ReleaseMemory(hiai::MemoryMode mode) override
    {
        if (mode == hiai::MemoryMode::FEATURE_MAP) {
            std::lock_guard<std::mutex> lk(g_mock.mtx);
            ++g_mock.fm_release_calls;
        }
        return hiai::SUCCESS;
    }
    hiai::Status RecoverMemory(hiai::MemoryMode mode) override
    {
        if (mode == hiai::MemoryMode::FEATURE_MAP) {
            std::lock_guard<std::mutex> lk(g_mock.mtx);
            ++g_mock.fm_recover_calls;
        }
        return hiai::SUCCESS;
    }
    hiai::Status Run(const std::vector<std::shared_ptr<hiai::INDTensorBuffer>>& inputs,
                     std::vector<std::shared_ptr<hiai::INDTensorBuffer>>& outputs) override
    {
        RunRecord rec;
        rec.role = built_ ? built_->Role() : "unknown";
        for (const auto& t : inputs) {
            if (!t || !t->GetData()) {
                continue;
            }
            const auto& name = t->GetTensorDesc().tensorName;
            if (name == "new_kv_cache_pos") {
                const auto* p = static_cast<const int32_t*>(t->GetData());
                rec.new_kv_pos.assign(p, p + t->GetSize() / sizeof(int32_t));
            } else if (name == "position_ids") {
                const auto* p = static_cast<const int32_t*>(t->GetData());
                rec.position_ids.assign(p, p + t->GetSize() / sizeof(int32_t));
            } else if (name == "draft_extent") {
                const auto* p = static_cast<const int32_t*>(t->GetData());
                rec.draft_extent.assign(p, p + t->GetSize() / sizeof(int32_t));
            } else if (name == "input_embed") {
                const auto* p = static_cast<const uint16_t*>(t->GetData());
                rec.input_embed.assign(p, p + t->GetSize() / sizeof(uint16_t));
            } else if (name == "target_residual" || name == "target_hidden") {
                const auto* p = static_cast<const uint16_t*>(t->GetData());
                rec.target_residual.assign(p, p + t->GetSize() / sizeof(uint16_t));
            } else if (name == "next_embedding") {
                const auto* p = static_cast<const uint16_t*>(t->GetData());
                rec.next_embedding.assign(p, p + t->GetSize() / sizeof(uint16_t));
            } else if (name == "rotary_cos_sin") {
                const auto* p = static_cast<const uint16_t*>(t->GetData());
                rec.rotary_cos_sin.assign(p, p + t->GetSize() / sizeof(uint16_t));
            } else if (name == "group_rotary_cos_sin") {
                const auto* p = static_cast<const uint16_t*>(t->GetData());
                rec.group_rotary_cos_sin.assign(p, p + t->GetSize() / sizeof(uint16_t));
            } else if (name == "draft_rope") {
                const auto* p = static_cast<const uint16_t*>(t->GetData());
                rec.draft_rope.assign(p, p + t->GetSize() / sizeof(uint16_t));
            } else if (name == "draft_group_rope") {
                const auto* p = static_cast<const uint16_t*>(t->GetData());
                rec.draft_group_rope.assign(p, p + t->GetSize() / sizeof(uint16_t));
            }
        }
        int32_t next_tok = 4;
        bool should_fail = false;
        {
            std::lock_guard<std::mutex> lk(g_mock.mtx);
            const int run_idx = static_cast<int>(g_mock.runs.size());
            g_mock.runs.push_back(std::move(rec));
            next_tok = g_mock.forced_next_token;
            should_fail = (g_mock.fail_on_run_index >= 0 && run_idx == g_mock.fail_on_run_index);
        }
        if (should_fail) {
            return hiai::FAILURE;
        }
        if (!outputs.empty() && outputs[0] && outputs[0]->GetData()) {
            auto* lg = static_cast<float*>(outputs[0]->GetData());
            const std::size_t elems = outputs[0]->GetSize() / sizeof(float);
            std::fill(lg, lg + elems, -10.0f);
            const std::size_t rows = elems / static_cast<std::size_t>(kVocabWidth);
            for (std::size_t r = 0; r < rows; ++r) {
                if (next_tok >= 0 && next_tok < kVocabWidth) {
                    lg[r * static_cast<std::size_t>(kVocabWidth) + static_cast<std::size_t>(next_tok)] = 10.0f;
                }
            }
        }
        return hiai::SUCCESS;
    }
    void DeInit() override { built_.reset(); }

private:
    std::shared_ptr<MockBuiltModel> built_;
};

} // namespace qwen4_mrope_mock

namespace hiai {
std::shared_ptr<IModelManager> CreateModelManager() { return std::make_shared<qwen4_mrope_mock::MockModelManager>(); }
std::shared_ptr<IBuiltModel> CreateBuiltModel() { return std::make_shared<qwen4_mrope_mock::MockBuiltModel>(); }
std::shared_ptr<INDTensorBuffer> CreateNDTensorBuffer(const NDTensorDesc& tensorDesc)
{
    return std::make_shared<qwen4_mrope_mock::HostTensorBuffer>(tensorDesc);
}
} // namespace hiai

namespace cann_local_lm::engine {
namespace {

#ifndef EOS_TOKENIZER_FIXTURE
#define EOS_TOKENIZER_FIXTURE "tests/cpp/engine/fixtures/tokenizer"
#endif

// Tagged synthetic rotary table: entry (pos, idx) uniquely encodes (pos, idx).
std::vector<uint16_t> MakeTaggedRotaryTable(std::size_t max_pos)
{
    std::vector<uint16_t> tbl(max_pos * kQwen4RotaryWords);
    for (std::size_t p = 0; p < max_pos; ++p) {
        for (std::size_t idx = 0; idx < kQwen4RotaryWords; ++idx) {
            tbl[p * kQwen4RotaryWords + idx] = static_cast<uint16_t>(((p & 0xFFu) << 7) | (idx & 0x7Fu));
        }
    }
    return tbl;
}

uint16_t TaggedVal(std::size_t pos, std::size_t idx)
{
    return static_cast<uint16_t>(((pos & 0xFFu) << 7) | (idx & 0x7Fu));
}

struct TempModelDir {
    std::string dir;
    std::string emb_path;
    std::string rotary_path;
    std::string prefill_path;
    std::string decode_path;
    std::string verify_path;
    std::string draft_path;
    std::string draft_prefill_path;

    explicit TempModelDir(int32_t hidden, bool write_tagged_rotary = true, bool write_mtp3_omcs = false)
    {
        static std::atomic<int> seq{0};
        dir = "/tmp/ut_qwen4_mrope_" + std::to_string(::getpid()) + "_" + std::to_string(seq.fetch_add(1));
        ::mkdir(dir.c_str(), 0700);
        emb_path = dir + "/embeddings.bin";
        rotary_path = dir + "/rotary.bin";
        prefill_path = dir + "/prefill.omc";
        decode_path = dir + "/decode.omc";
        verify_path = dir + "/verify_s4.omc";
        draft_path = dir + "/mtp_draft.omc";
        draft_prefill_path = dir + "/draft_prefill.omc";

        // FP16 embedding table [512, hidden]: token t row filled with deterministic tag (0x1000 + t)
        std::vector<uint16_t> emb(static_cast<std::size_t>(qwen4_mrope_mock::kVocabWidth) *
                                  static_cast<std::size_t>(hidden));
        for (int32_t t = 0; t < qwen4_mrope_mock::kVocabWidth; ++t) {
            for (int32_t h = 0; h < hidden; ++h) {
                emb[static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
                    static_cast<std::size_t>(h)] = static_cast<uint16_t>(0x1000u + static_cast<uint16_t>(t));
            }
        }
        {
            std::ofstream ofs(emb_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(emb.data()), static_cast<std::streamsize>(emb.size() * 2));
        }
        if (write_tagged_rotary) {
            auto rot = MakeTaggedRotaryTable(static_cast<std::size_t>(qwen4_mrope_mock::kKvMaxLen));
            std::ofstream ofs(rotary_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(rot.data()), static_cast<std::streamsize>(rot.size() * 2));
        }
        std::vector<std::string> files = {prefill_path, decode_path};
        if (write_mtp3_omcs) {
            files.push_back(verify_path);
            files.push_back(draft_path);
            files.push_back(draft_prefill_path);
        }
        for (const auto& p : files) {
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs << p;
        }
    }

    ~TempModelDir()
    {
        for (const auto& p :
             {emb_path, rotary_path, prefill_path, decode_path, verify_path, draft_path, draft_prefill_path}) {
            std::remove(p.c_str());
        }
        ::rmdir(dir.c_str());
    }
};

std::string MakeQwen4MetaJson(const TempModelDir& td, int32_t hidden, bool hybrid_linear, int image_token_id = 349)
{
    const std::string tok_path = std::string(EOS_TOKENIZER_FIXTURE) + "/bpe_fixture_tokenizer.json";
    std::string layers = hybrid_linear ? R"(["full_attention", "linear_attention"])" :
                                         R"(["full_attention", "full_attention"])";
    std::string img_field = (image_token_id >= 0) ?
                                (R"(    "image_token_id": )" + std::to_string(image_token_id) + ",\n") :
                                "";
    return std::string("{\n") + "  \"model_config\": {\n" + "    \"model_type\": \"qwen4\",\n" + img_field +
           "    \"hidden_size\": " + std::to_string(hidden) + ",\n" + "    \"num_hidden_layers\": 2,\n" +
           "    \"num_attention_kv_heads\": 2,\n" + "    \"num_attention_head_dims\": 8,\n" +
           "    \"kv_cache_max_len\": 64,\n" + "    \"kv_cache_type\": \"FLOAT16\",\n" + "    \"batch_num\": 1,\n" +
           "    \"vocab_size\": 512,\n" + "    \"vocab_align_size\": 512,\n" + "    \"pad_token_id\": 0,\n" +
           "    \"prefill_len\": [8],\n" + "    \"decode_len\": [1],\n" + "    \"max_io_tokens\": 64,\n" +
           "    \"layer_types\": " + layers + "\n" + "  },\n" + "  \"embedding_config\": {\n" +
           "    \"embedding_weights\": \"" + td.emb_path + "\",\n" + "    \"embedding_type\": \"fp16\",\n" +
           "    \"embedding_load_mode\": \"in_memory\"\n" + "  },\n" + "  \"tokenizer_config\": {\n" +
           "    \"tokenizer_file\": \"" + tok_path + "\",\n" + "    \"eos_token_id\": 1\n" + "  }\n" + "}\n";
}

// ===========================================================================
// Suite 1: BuildQwen4MRoPE
// ===========================================================================

TEST(Qwen4MRoPEBuildTest, PureTextZeroDelta)
{
    const std::vector<TokenId> ids = {10, 20, 30, 40, 50};
    Qwen4MRoPEPositions out;
    ASSERT_TRUE(
        BuildQwen4MRoPE({ids.data(), ids.size(), /*kv_start=*/0, /*prev_mrope_delta=*/0, nullptr, 248056, 2}, &out));
    EXPECT_EQ(out.delta, 0);
    ASSERT_EQ(out.pos_t.size(), ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        EXPECT_EQ(out.pos_t[i], static_cast<int32_t>(i));
        EXPECT_EQ(out.pos_h[i], static_cast<int32_t>(i));
        EXPECT_EQ(out.pos_w[i], static_cast<int32_t>(i));
    }
}

TEST(Qwen4MRoPEBuildTest, Single24x24ImageDeltaMinus132)
{
    constexpr TokenId kImg = 248056;
    std::vector<TokenId> ids = {1, 2, 3}; // 3 prefix text tokens
    ids.insert(ids.end(), 144, kImg);     // 24x24 with merge=2 -> 12x12 = 144 image tokens
    ids.push_back(4);
    ids.push_back(5); // 2 suffix text tokens

    Qwen4MRoPEPositions out;
    const std::vector<std::array<int32_t, 3>> g24 = {{1, 24, 24}};
    ASSERT_TRUE(BuildQwen4MRoPE({ids.data(), ids.size(), 0, 0, &g24, kImg, 2}, &out));
    EXPECT_EQ(out.delta, -132);
    ASSERT_EQ(out.pos_t.size(), 149u);

    // Prefix text: 0, 1, 2
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(out.pos_t[i], i);
        EXPECT_EQ(out.pos_h[i], i);
        EXPECT_EQ(out.pos_w[i], i);
    }
    // Image tokens [3..146]: st=3, llm_h=12, llm_w=12
    for (int idx = 0; idx < 144; ++idx) {
        const std::size_t p = 3u + static_cast<std::size_t>(idx);
        EXPECT_EQ(out.pos_t[p], 3);
        EXPECT_EQ(out.pos_h[p], 3 + idx / 12);
        EXPECT_EQ(out.pos_w[p], 3 + idx % 12);
    }
    // Suffix text: st = 3 + 12 = 15, then 16
    EXPECT_EQ(out.pos_t[147], 15);
    EXPECT_EQ(out.pos_h[147], 15);
    EXPECT_EQ(out.pos_w[147], 15);
    EXPECT_EQ(out.pos_t[148], 16);
    EXPECT_EQ(out.pos_h[148], 16);
    EXPECT_EQ(out.pos_w[148], 16);
}

TEST(Qwen4MRoPEBuildTest, MultiImageSeparatedAndAdjacent)
{
    constexpr TokenId kImg = 248056;
    // Two adjacent images (4x6 -> 2x3=6 tokens, and 6x4 -> 3x2=6 tokens) + separator + third 4x4 (2x2=4 tokens)
    std::vector<TokenId> ids = {10};
    ids.insert(ids.end(), 12, kImg); // adjacent 6 + 6
    ids.push_back(20);
    ids.insert(ids.end(), 4, kImg); // separated 4
    ids.push_back(30);

    Qwen4MRoPEPositions out;
    const std::vector<std::array<int32_t, 3>> gmulti = {{1, 4, 6}, {1, 6, 4}, {1, 4, 4}};
    ASSERT_TRUE(BuildQwen4MRoPE({ids.data(), ids.size(), 0, 0, &gmulti, kImg, 2}, &out));
    // st: 0->1 (tok0), +3=4 (img0: 2x3, max=3, 6 toks), +3=7 (img1: 3x2, max=3, 6 toks),
    //     +1=8 (tok20), +2=10 (img2: 2x2, max=2, 4 toks), +1=11 (tok30).
    // total len = 19, delta = 11 - 19 = -8.
    EXPECT_EQ(out.delta, -8);
    EXPECT_EQ(out.pos_t[1], 1);
    EXPECT_EQ(out.pos_h[1 + 5], 1 + 1);
    EXPECT_EQ(out.pos_w[1 + 5], 1 + 2);
    // Second adjacent image starts at idx 7 with st=4, llm_h=3, llm_w=2
    EXPECT_EQ(out.pos_t[7], 4);
    EXPECT_EQ(out.pos_h[7 + 5], 4 + 2);
    EXPECT_EQ(out.pos_w[7 + 5], 4 + 1);
    // Separator token at idx 13 gets st=7
    EXPECT_EQ(out.pos_t[13], 7);
    // Final token at idx 18 gets st=10
    EXPECT_EQ(out.pos_t[18], 10);
}

TEST(Qwen4MRoPEBuildTest, MultiTurnContinuationAndSquareFallback)
{
    constexpr TokenId kImg = 248056;
    // Turn 2 pure text starting at kv_start=200 with prev_mrope_delta=-132 -> start_rope_pos=68
    const std::vector<TokenId> t2 = {11, 12, 13};
    Qwen4MRoPEPositions out2;
    ASSERT_TRUE(
        BuildQwen4MRoPE({t2.data(), t2.size(), /*kv_start=*/200, /*prev_mrope_delta=*/-132, nullptr, kImg, 2}, &out2));
    EXPECT_EQ(out2.delta, -132);
    EXPECT_EQ(out2.pos_t[0], 68);
    EXPECT_EQ(out2.pos_t[2], 70);

    // Square fallback without grid_thw: 9 image tokens -> 3x3 -> delta = 3 - 9 = -6
    std::vector<TokenId> sq = {1};
    sq.insert(sq.end(), 9, kImg);
    sq.push_back(2);
    Qwen4MRoPEPositions out_sq;
    ASSERT_TRUE(BuildQwen4MRoPE({sq.data(), sq.size(), 0, 0, nullptr, kImg, 2}, &out_sq));
    EXPECT_EQ(out_sq.delta, -6);
    EXPECT_EQ(out_sq.pos_h[1 + 8], 1 + 2);
    EXPECT_EQ(out_sq.pos_w[1 + 8], 1 + 2);
    EXPECT_EQ(out_sq.pos_t[10], 4);

    // Non-square run without grid_thw is rejected
    std::vector<TokenId> bad_sq(10, kImg);
    EXPECT_FALSE(BuildQwen4MRoPE({bad_sq.data(), bad_sq.size(), 0, 0, nullptr, kImg, 2}, &out_sq));
    // Mismatched grid_thw count is rejected
    const std::vector<std::array<int32_t, 3>> gbad = {{1, 6, 6}, {1, 4, 4}};
    EXPECT_FALSE(BuildQwen4MRoPE({sq.data(), sq.size(), 0, 0, &gbad, kImg, 2}, &out_sq));
}

// ===========================================================================
// Suite 2: ComposeQwen4MRoPERotary & ComposeQwen4GroupMRoPERotary
// ===========================================================================

TEST(Qwen4MRoPERotaryTest, ComposeInterleavedIndicesExactAcrossAllFourQuadrants)
{
    const auto table = MakeTaggedRotaryTable(128);
    const int32_t pt[1] = {5};
    const int32_t ph[1] = {17};
    const int32_t pw[1] = {29};
    std::array<uint16_t, kQwen4RotaryWords> dst{};
    ASSERT_TRUE(ComposeQwen4MRoPERotary({table.data(), 128, pt, ph, pw, 1, {11, 11, 10}}, dst.data()));

    // Verify EVERY SINGLE ONE of the 128 elements across all 4 quadrants [0..31], [32..63], [64..95], [96..127]
    for (std::size_t j = 0; j < 32; ++j) {
        std::size_t expected_pos = 5; // T: {0, 3, 6, ..., 30}
        if (j % 3 == 1) {
            expected_pos = 17; // H: {1, 4, 7, ..., 31} (11 freqs)
        } else if (j % 3 == 2 && j <= 29) {
            expected_pos = 29; // W: {2, 5, 8, ..., 29} (10 freqs)
        }
        EXPECT_EQ(dst[j], TaggedVal(expected_pos, j)) << "quad0 j=" << j;
        EXPECT_EQ(dst[j + 32], TaggedVal(expected_pos, j + 32)) << "quad1 j=" << j;
        EXPECT_EQ(dst[j + 64], TaggedVal(expected_pos, j + 64)) << "quad2 j=" << j;
        EXPECT_EQ(dst[j + 96], TaggedVal(expected_pos, j + 96)) << "quad3 j=" << j;
    }
}

TEST(Qwen4MRoPERotaryTest, DefaultRotaryTableMatchesQwen4Formula)
{
    const auto tbl = BuildDefaultQwen4RotaryTable(16);
    ASSERT_EQ(tbl.size(), 16u * kQwen4RotaryWords);
    // Pos 0: cos=1.0, sin=0.0 across all 32 freqs
    const uint16_t one = FloatToHalfBits(1.0f);
    const uint16_t zero = FloatToHalfBits(0.0f);
    for (std::size_t j = 0; j < 32; ++j) {
        EXPECT_EQ(tbl[j], one);
        EXPECT_EQ(tbl[j + 32], one);
        EXPECT_EQ(tbl[j + 64], zero);
        EXPECT_EQ(tbl[j + 96], zero);
    }
    // Pos 7, freq j=5: verify exact match with rope_theta=10000000, rotary_dim=64
    const float inv = static_cast<float>(std::pow(10000000.0, -10.0 / 64.0));
    const uint16_t ec = FloatToHalfBits(std::cos(7.0f * inv));
    const uint16_t es = FloatToHalfBits(std::sin(7.0f * inv));
    const uint16_t* row7 = tbl.data() + 7u * kQwen4RotaryWords;
    EXPECT_EQ(row7[5], ec);
    EXPECT_EQ(row7[5 + 32], ec);
    EXPECT_EQ(row7[5 + 64], es);
    EXPECT_EQ(row7[5 + 96], es);
}

TEST(Qwen4MRoPERotaryTest, ComposeGroupRotaryMisalignedKvStartAndNarrowVerify)
{
    const auto table = MakeTaggedRotaryTable(128);
    // Wide prefill: graph_rows=16, group_rows=4, kv_start=6 (kv_start % 4 == 2 != 0!), live_rows=6,
    // prev_mrope_delta=-2, mrope_delta=-4.
    const int32_t pt[6] = {10, 11, 12, 13, 14, 15};
    const int32_t ph[6] = {20, 21, 22, 23, 24, 25};
    const int32_t pw[6] = {30, 31, 32, 33, 34, 35};
    std::vector<uint16_t> grp(4u * kQwen4RotaryWords, 0);
    ASSERT_TRUE(ComposeQwen4GroupMRoPERotary({table.data(),
                                              128,
                                              /*kv_start=*/6,
                                              /*live_rows=*/6,
                                              /*graph_rows=*/16,
                                              /*group_rows=*/4,
                                              /*prev_mrope_delta=*/-2,
                                              /*mrope_delta=*/-4,
                                              pt,
                                              ph,
                                              pw,
                                              {11, 11, 10}},
                                             grp.data()));

    // g=0: kv_anchor = (6/4)*4 = 4, off = -2 < 0 -> 1D rotary_table[4 + (-2) = 2]
    EXPECT_EQ(grp[0 * 128 + 0], TaggedVal(2, 0));
    EXPECT_EQ(grp[0 * 128 + 1], TaggedVal(2, 1));
    EXPECT_EQ(grp[0 * 128 + 2], TaggedVal(2, 2));

    // g=1: kv_anchor = 8, off = 2 (< live_rows=6) -> 3D M-RoPE of chunk token 2: (12, 22, 32)
    EXPECT_EQ(grp[1 * 128 + 0], TaggedVal(12, 0));
    EXPECT_EQ(grp[1 * 128 + 1], TaggedVal(22, 1));
    EXPECT_EQ(grp[1 * 128 + 2], TaggedVal(32, 2));

    // g=2: kv_anchor = 12, off = 6 (>= live_rows=6) -> padding group: 1D rotary_table[12 + (-4) = 8]
    EXPECT_EQ(grp[2 * 128 + 0], TaggedVal(8, 0));
    EXPECT_EQ(grp[2 * 128 + 1], TaggedVal(8, 1));

    // Narrow verify: graph_rows=4, group_rows=1, kv_start=15 (kv_anchor=12), mrope_delta=-6 -> 1D rotary_table[6]
    std::vector<uint16_t> vgrp(kQwen4RotaryWords, 0);
    ASSERT_TRUE(ComposeQwen4GroupMRoPERotary({table.data(),
                                              128,
                                              /*kv_start=*/15,
                                              /*live_rows=*/4,
                                              /*graph_rows=*/4,
                                              /*group_rows=*/1,
                                              /*prev_mrope_delta=*/-6,
                                              /*mrope_delta=*/-6,
                                              nullptr,
                                              nullptr,
                                              nullptr,
                                              {11, 11, 10}},
                                             vgrp.data()));
    EXPECT_EQ(vgrp[0], TaggedVal(6, 0));
    EXPECT_EQ(vgrp[1], TaggedVal(6, 1));
    EXPECT_EQ(vgrp[2], TaggedVal(6, 2));
}

// ===========================================================================
// Suite 3: C API PrepareMultiModalPrompt with hidden_size=2048 & mrope_grid_thw
// ===========================================================================

TEST(Qwen4CApiMultiModalTest, AcceptsHidden2048AndMRoPEGridThwAndRejectsWrongRowWidth)
{
    constexpr int32_t kHidden = 2048;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    TempModelDir td(kHidden);
    const std::string meta = MakeQwen4MetaJson(td, kHidden, /*hybrid=*/false, /*image_token_id=*/349);

    CANN_LMEngine_ModelArtifact art{};
    art.prefill_omc_path = td.prefill_path.c_str();
    art.decode_omc_path = td.decode_path.c_str();
    art.meta_json_buf = {meta.data(), meta.size()};
    CANN_LMEngine_EngineOptions opts{};
    CANN_LMEngine_Executor* exec = nullptr;
    ASSERT_EQ(CANN_LMEngine_ExecutorCreate(&art, &opts, &exec), CANN_LM_ENGINE_SUCCESS);
    ASSERT_NE(exec, nullptr);

    CANN_LMEngine_ContextId cid = 0;
    ASSERT_EQ(CANN_LMEngine_ContextCreate(exec, &cid), CANN_LM_ENGINE_SUCCESS);
    ASSERT_EQ(CANN_LMEngine_ExecutorSetContext(exec, cid), CANN_LM_ENGINE_SUCCESS);

    // Prompt: "a" + 4x "<start_of_image>" (2x2 image -> grid_thw=[1,4,4]) + "a"
    const std::string text = "a<start_of_image><start_of_image><start_of_image><start_of_image>a";

    // Wrong row width (1024 FP16 instead of 2048 FP16) MUST be rejected with INVALID_ARGUMENT!
    std::vector<uint16_t> bad_emb(4u * 1024u, 0x3C00u);
    CANN_LMEngine_ModalityEmbedding bad_me{CANN_LM_ENGINE_MODALITY_IMAGE,
                                           CANN_LM_ENGINE_EMBEDDING_FP16,
                                           {bad_emb.data(), bad_emb.size() * sizeof(uint16_t)}};
    const int32_t thw_i32[3] = {1, 4, 4};
    const int32_t thw_dims_2d[2] = {1, 3};
    CANN_LMEngine_Tensor thw_tensor{
        "mrope_grid_thw", CANN_LM_ENGINE_TENSOR_INT32, thw_dims_2d, 2, {thw_i32, sizeof(thw_i32)}};
    CANN_LMEngine_Prompt prompt{};
    prompt.text = text.c_str();
    prompt.embeddings = &bad_me;
    prompt.embeddings_count = 1;
    prompt.graph_inputs = &thw_tensor;
    prompt.graph_inputs_count = 1;
    CANN_LMEngine_RequestOptions ro{};
    ro.max_tokens = 1;
    CANN_LMEngine_Result res{};
    EXPECT_EQ(CANN_LMEngine_ExecutorGenerateMultiModal(exec, &prompt, nullptr, &ro, &res),
              CANN_LM_ENGINE_INVALID_ARGUMENT);
    CANN_LMEngine_ResultDestroy(&res);

    // Correct row width (2048 FP16 = 4096 B/row) with INT32 [1, 3] mrope_grid_thw SUCCEEDS!
    std::vector<uint16_t> good_emb(4u * static_cast<std::size_t>(kHidden), 0x4242u);
    CANN_LMEngine_ModalityEmbedding good_me{CANN_LM_ENGINE_MODALITY_IMAGE,
                                            CANN_LM_ENGINE_EMBEDDING_FP16,
                                            {good_emb.data(), good_emb.size() * sizeof(uint16_t)}};
    prompt.embeddings = &good_me;
    ASSERT_EQ(CANN_LMEngine_ExecutorGenerateMultiModal(exec, &prompt, nullptr, &ro, &res), CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(res.token_ids_count, 1u);
    CANN_LMEngine_ResultDestroy(&res);

    // Also test UINT32 flat [3] mrope_grid_thw!
    const uint32_t thw_u32[3] = {1u, 4u, 4u};
    const int32_t thw_dims_1d[1] = {3};
    CANN_LMEngine_Tensor thw_u32_tensor{
        "mrope_grid_thw", CANN_LM_ENGINE_TENSOR_UINT32, thw_dims_1d, 1, {thw_u32, sizeof(thw_u32)}};
    prompt.graph_inputs = &thw_u32_tensor;
    ASSERT_EQ(CANN_LMEngine_ExecutorGenerateMultiModal(exec, &prompt, nullptr, &ro, &res), CANN_LM_ENGINE_SUCCESS);
    EXPECT_EQ(res.token_ids_count, 1u);
    CANN_LMEngine_ResultDestroy(&res);

    // Also test precomputed mrope_position_ids [3, S] (S = 6 tokens)
    const int32_t pos3d[18] = {
        0, 1, 1, 1, 1, 3, // T
        0, 1, 1, 2, 2, 3, // H
        0, 1, 2, 1, 2, 3, // W
    };
    const int32_t pos_dims[2] = {3, 6};
    CANN_LMEngine_Tensor pos_tensor{
        "mrope_position_ids", CANN_LM_ENGINE_TENSOR_INT32, pos_dims, 2, {pos3d, sizeof(pos3d)}};
    prompt.graph_inputs = &pos_tensor;
    ASSERT_EQ(CANN_LMEngine_ExecutorGenerateMultiModal(exec, &prompt, nullptr, &ro, &res), CANN_LM_ENGINE_SUCCESS);
    CANN_LMEngine_ResultDestroy(&res);

    CANN_LMEngine_ContextDestroy(exec, cid);
    CANN_LMEngine_ExecutorDestroy(exec);
}

// ===========================================================================
// Suite 4: End-to-End Mock Qwen4 --mrope PipelineExecutor Tests
// ===========================================================================

TEST(Qwen4PipelineMRoPETest, MultiChunkVisualInjectionMRoPEAndDecodeDelta)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    TempModelDir td(kHidden);
    const std::string meta = MakeQwen4MetaJson(td, kHidden, /*hybrid=*/false, /*image_token_id=*/349);

    ModelArtifact art;
    art.prefill_omc.path = td.prefill_path;
    art.decode_omc.path = td.decode_path;
    art.meta_json.data = {meta.data(), meta.size()};
    EngineExecutor exec(art, EngineOptions{});
    ASSERT_TRUE(exec.InitStatus().ok());
    EXPECT_EQ(exec.HiddenSize(), kHidden);
    EXPECT_EQ(exec.ModelType(), "qwen4");

    Context ctx;
    ASSERT_TRUE(exec.CreateContext(&ctx).ok());
    ASSERT_TRUE(exec.SetContext(ctx.id()).ok());

    // Prompt: "aa" (2 tokens) + 9x <start_of_image> (3x3 -> grid_thw=[1,6,6], delta=-6) + "aa" (2 tokens) = 13 tokens
    // Spans 2 prefill chunks (chunk 0: 8 tokens [0..7], chunk 1: 5 tokens [8..12]), then 2 decode steps (kv=13, 14)!
    std::string text = "aa";
    for (int i = 0; i < 9; ++i) {
        text += "<start_of_image>";
    }
    text += "aa";
    std::vector<uint16_t> vis_emb(9u * static_cast<std::size_t>(kHidden));
    for (int r = 0; r < 9; ++r) {
        for (int h = 0; h < kHidden; ++h) {
            vis_emb[static_cast<std::size_t>(r * kHidden + h)] = static_cast<uint16_t>(0xA000u + r * 32 + h);
        }
    }

    Prompt p;
    p.text = text;
    p.embeddings.push_back({ModalityTag::Image, {vis_emb.data(), vis_emb.size() * sizeof(uint16_t)}});
    p.mrope_grid_thw = {{1, 6, 6}};
    RequestOptions ro;
    ro.max_tokens = 3; // 1 sampled after prefill + 2 decode forwards
    Result res;
    ASSERT_TRUE(exec.Generate(p, SamplingParams{}, ro, &res).ok());
    ASSERT_EQ(res.token_ids.size(), 3u);

    std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
    // 2 prefill chunks + 2 decode steps = 4 runs
    ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), 4u);

    const auto& c0 = qwen4_mrope_mock::g_mock.runs[0];
    const auto& c1 = qwen4_mrope_mock::g_mock.runs[1];
    const auto& d0 = qwen4_mrope_mock::g_mock.runs[2];
    const auto& d1 = qwen4_mrope_mock::g_mock.runs[3];

    // 1. Visual embedding injection at arbitrary positions across BOTH prefill chunks:
    // Chunk 0: rows 0,1 = text ('a' -> 0x1004), rows 2..7 = visual rows 0..5
    EXPECT_EQ(c0.input_embed[0 * kHidden], 0x1004u);
    EXPECT_EQ(c0.input_embed[1 * kHidden], 0x1004u);
    for (int vr = 0; vr < 6; ++vr) {
        EXPECT_EQ(c0.input_embed[(2 + vr) * kHidden + 3], static_cast<uint16_t>(0xA000u + vr * 32 + 3));
    }
    // Chunk 1: rows 0..2 = visual rows 6..8, rows 3..4 = text ('a' -> 0x1004)
    for (int vr = 0; vr < 3; ++vr) {
        EXPECT_EQ(c1.input_embed[vr * kHidden + 5], static_cast<uint16_t>(0xA000u + (6 + vr) * 32 + 5));
    }
    EXPECT_EQ(c1.input_embed[3 * kHidden], 0x1004u);
    EXPECT_EQ(c1.input_embed[4 * kHidden], 0x1004u);

    // 2. Physical new_kv_cache_pos ALWAYS physical!
    ASSERT_GE(c0.new_kv_pos.size(), 8u);
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(c0.new_kv_pos[i], i);
    }
    ASSERT_GE(c1.new_kv_pos.size(), 5u);
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(c1.new_kv_pos[i], 8 + i);
    }
    ASSERT_EQ(d0.new_kv_pos.size(), 1u);
    EXPECT_EQ(d0.new_kv_pos[0], 13);
    ASSERT_EQ(d1.new_kv_pos.size(), 1u);
    EXPECT_EQ(d1.new_kv_pos[0], 14);

    // 3. Chunk 0 rotary_cos_sin: token 4 (image idx 2 -> t=2, h=2, w=4)
    EXPECT_EQ(c0.rotary_cos_sin[4 * 128 + 0], TaggedVal(2, 0)); // T
    EXPECT_EQ(c0.rotary_cos_sin[4 * 128 + 1], TaggedVal(2, 1)); // H
    EXPECT_EQ(c0.rotary_cos_sin[4 * 128 + 2], TaggedVal(4, 2)); // W
    // Chunk 0 group_rotary_cos_sin: g=1 -> kv_anchor=4 -> token 4 -> (2, 2, 4)
    EXPECT_EQ(c0.group_rotary_cos_sin[1 * 128 + 0], TaggedVal(2, 0));
    EXPECT_EQ(c0.group_rotary_cos_sin[1 * 128 + 1], TaggedVal(2, 1));
    EXPECT_EQ(c0.group_rotary_cos_sin[1 * 128 + 2], TaggedVal(4, 2));

    // Chunk 1 rotary_cos_sin: row 0 = token 8 (image idx 6 -> t=2, h=4, w=2), row 3 = token 11 (text -> 5,5,5)
    EXPECT_EQ(c1.rotary_cos_sin[0 * 128 + 0], TaggedVal(2, 0));
    EXPECT_EQ(c1.rotary_cos_sin[0 * 128 + 1], TaggedVal(4, 1));
    EXPECT_EQ(c1.rotary_cos_sin[0 * 128 + 2], TaggedVal(2, 2));
    EXPECT_EQ(c1.rotary_cos_sin[3 * 128 + 0], TaggedVal(5, 0));
    EXPECT_EQ(c1.rotary_cos_sin[3 * 128 + 1], TaggedVal(5, 1));
    EXPECT_EQ(c1.rotary_cos_sin[3 * 128 + 2], TaggedVal(5, 2));

    // 4. Decode steps: rope_pos = kv_pos + (-6) -> d0: 13-6=7, d1: 14-6=8; group anchor: (13/4)*4-6=6
    EXPECT_EQ(d0.rotary_cos_sin[0], TaggedVal(7, 0));
    EXPECT_EQ(d0.rotary_cos_sin[1], TaggedVal(7, 1));
    EXPECT_EQ(d0.group_rotary_cos_sin[0], TaggedVal(6, 0));
    EXPECT_EQ(d1.rotary_cos_sin[0], TaggedVal(8, 0));
    EXPECT_EQ(d1.group_rotary_cos_sin[0], TaggedVal(6, 0));
}

TEST(Qwen4PipelineMRoPETest, MultiTurnReuseDifferentImageInvalidationAndPureText)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    TempModelDir td(kHidden);
    const std::string meta = MakeQwen4MetaJson(td, kHidden, /*hybrid=*/false, /*image_token_id=*/349);

    ModelArtifact art;
    art.prefill_omc.path = td.prefill_path;
    art.decode_omc.path = td.decode_path;
    art.meta_json.data = {meta.data(), meta.size()};
    EngineExecutor exec(art, EngineOptions{});
    ASSERT_TRUE(exec.InitStatus().ok());
    EXPECT_EQ(exec.GetCacheCapability(), CacheCapability::Trimmable);

    Context ctx;
    ASSERT_TRUE(exec.CreateContext(&ctx).ok());
    ASSERT_TRUE(exec.SetContext(ctx.id()).ok());

    // Turn 1: "aa" + 9x<start_of_image> + "a" = 12 tokens, delta = -6, max_tokens=1 -> KV written = 12
    std::string turn1_text = "aa";
    for (int i = 0; i < 9; ++i) {
        turn1_text += "<start_of_image>";
    }
    turn1_text += "a";
    std::vector<uint16_t> imgA(9u * static_cast<std::size_t>(kHidden), 0x5555u);
    Prompt p1;
    p1.text = turn1_text;
    p1.embeddings.push_back({ModalityTag::Image, {imgA.data(), imgA.size() * sizeof(uint16_t)}});
    p1.mrope_grid_thw = {{1, 6, 6}};
    RequestOptions ro1;
    ro1.max_tokens = 1;
    Result r1;
    ASSERT_TRUE(exec.Generate(p1, SamplingParams{}, ro1, &r1).ok());

    std::size_t runs_after_t1 = 0;
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        runs_after_t1 = qwen4_mrope_mock::g_mock.runs.size();
        EXPECT_EQ(runs_after_t1, 2u); // 12 tokens = 2 chunks
    }

    // Turn 2: Pure-text follow-up extending Turn 1 (history has Turn 1 prompt [12] + generated 'a' [1] = 13,
    // Turn 2 adds "aaa" -> 15 tokens; kv_start = 12 (Turn 1 prompt matched), delta = -6 preserved!)
    Prompt p2;
    p2.text = turn1_text + "aaa"; // empty embeddings -> pure-text follow-up reusing cached Image A!
    RequestOptions ro2;
    ro2.max_tokens = 2; // prefill suffix + 1 decode step
    Result r2;
    ASSERT_TRUE(exec.Generate(p2, SamplingParams{}, ro2, &r2).ok());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), runs_after_t1 + 2u); // 1 prefill chunk + 1 decode
        const auto& t2_pf = qwen4_mrope_mock::g_mock.runs[runs_after_t1];
        const auto& t2_dc = qwen4_mrope_mock::g_mock.runs[runs_after_t1 + 1];
        // Reused Turn 1's 12 KV tokens -> prefill starts at kv_pos=12, rope_pos = 12 + (-6) = 6!
        EXPECT_EQ(t2_pf.new_kv_pos[0], 12);
        EXPECT_EQ(t2_pf.rotary_cos_sin[0], TaggedVal(6, 0));
        // Decode starts at kv_pos=15 -> rope_pos = 15 + (-6) = 9!
        EXPECT_EQ(t2_dc.new_kv_pos[0], 15);
        EXPECT_EQ(t2_dc.rotary_cos_sin[0], TaggedVal(9, 0));
    }

    // Turn 3: DIFFERENT Image B bytes at the EXACT SAME token positions -> MUST invalidate cached Image A KV!
    std::size_t runs_before_t3 = 0;
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        runs_before_t3 = qwen4_mrope_mock::g_mock.runs.size();
    }
    std::vector<uint16_t> imgB(9u * static_cast<std::size_t>(kHidden), 0x7777u);
    Prompt p3;
    p3.text = turn1_text;
    p3.embeddings.push_back({ModalityTag::Image, {imgB.data(), imgB.size() * sizeof(uint16_t)}});
    p3.mrope_grid_thw = {{1, 6, 6}};
    Result r3;
    ASSERT_TRUE(exec.Generate(p3, SamplingParams{}, ro1, &r3).ok());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        ASSERT_GT(qwen4_mrope_mock::g_mock.runs.size(), runs_before_t3);
        const auto& t3_pf0 = qwen4_mrope_mock::g_mock.runs[runs_before_t3];
        // Cache capped at image start (pos=2): MUST re-prefill from pos <= 2 with Image B's 0x7777 features!
        EXPECT_LE(t3_pf0.new_kv_pos[0], 2);
        const std::size_t img_row_in_chunk = static_cast<std::size_t>(2 - t3_pf0.new_kv_pos[0]);
        EXPECT_EQ(t3_pf0.input_embed[img_row_in_chunk * kHidden], 0x7777u);
    }

    // Pure-text prompt on a fresh context on the same --mrope OMC: delta == 0, 1D RoPE at kv_pos
    Context ctx2;
    ASSERT_TRUE(exec.CreateContext(&ctx2).ok());
    ASSERT_TRUE(exec.SetContext(ctx2.id()).ok());
    std::size_t runs_before_pure = 0;
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        runs_before_pure = qwen4_mrope_mock::g_mock.runs.size();
    }
    Prompt p_pure;
    p_pure.text = "aaaa";
    Result r_pure;
    ASSERT_TRUE(exec.Generate(p_pure, SamplingParams{}, ro2, &r_pure).ok());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        const auto& pf = qwen4_mrope_mock::g_mock.runs[runs_before_pure];
        const auto& dc = qwen4_mrope_mock::g_mock.runs[runs_before_pure + 1];
        EXPECT_EQ(pf.new_kv_pos[0], 0);
        EXPECT_EQ(pf.rotary_cos_sin[3 * 128 + 0], TaggedVal(3, 0));
        EXPECT_EQ(dc.new_kv_pos[0], 4);
        EXPECT_EQ(dc.rotary_cos_sin[0], TaggedVal(4, 0));
    }
}

TEST(Qwen4PipelineMRoPETest, HybridCheckpointRollbackRestoresExactMRoPEDelta)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/true, /*with_pos=*/false);
    TempModelDir td(kHidden);
    const std::string meta = MakeQwen4MetaJson(td, kHidden, /*hybrid=*/true, /*image_token_id=*/349);

    ModelArtifact art;
    art.prefill_omc.path = td.prefill_path;
    art.decode_omc.path = td.decode_path;
    art.meta_json.data = {meta.data(), meta.size()};
    EngineExecutor exec(art, EngineOptions{});
    ASSERT_TRUE(exec.InitStatus().ok());

    Context ctx;
    ASSERT_TRUE(exec.CreateContext(&ctx).ok());
    ASSERT_TRUE(exec.SetContext(ctx.id()).ok());

    // Turn 1: "aa" + 9x<start_of_image> + "a" = 12 tokens, delta = -6, commits checkpoint!
    std::string turn1_text = "aa";
    for (int i = 0; i < 9; ++i) {
        turn1_text += "<start_of_image>";
    }
    turn1_text += "a";
    std::vector<uint16_t> imgA(9u * static_cast<std::size_t>(kHidden), 0x6666u);
    Prompt p1;
    p1.text = turn1_text;
    p1.embeddings.push_back({ModalityTag::Image, {imgA.data(), imgA.size() * sizeof(uint16_t)}});
    p1.mrope_grid_thw = {{1, 6, 6}};
    RequestOptions ro1;
    ro1.max_tokens = 1;
    Result r1;
    ASSERT_TRUE(exec.Generate(p1, SamplingParams{}, ro1, &r1).ok());

    // Inject failure on the first forward of Turn 2 (which adds another 2x2 image -> would change delta to -8)
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        qwen4_mrope_mock::g_mock.fail_on_run_index = static_cast<int>(qwen4_mrope_mock::g_mock.runs.size());
    }
    std::vector<uint16_t> imgA_and_C(13u * static_cast<std::size_t>(kHidden), 0x6666u);
    Prompt p2_fail;
    p2_fail.text = turn1_text + "a<start_of_image><start_of_image><start_of_image><start_of_image>";
    p2_fail.embeddings.push_back({ModalityTag::Image, {imgA_and_C.data(), imgA_and_C.size() * sizeof(uint16_t)}});
    p2_fail.mrope_grid_thw = {{1, 6, 6}, {1, 4, 4}};
    Result r2_fail;
    EXPECT_FALSE(exec.Generate(p2_fail, SamplingParams{}, ro1, &r2_fail).ok());

    // Clear failure; Turn 3 pure-text follow-up to Turn 1 MUST reuse Turn 1's checkpoint with restored delta = -6!
    std::size_t runs_before_t3 = 0;
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        qwen4_mrope_mock::g_mock.fail_on_run_index = -1;
        runs_before_t3 = qwen4_mrope_mock::g_mock.runs.size();
    }
    Prompt p3;
    p3.text = turn1_text + "aaa";
    RequestOptions ro3;
    ro3.max_tokens = 2;
    Result r3;
    ASSERT_TRUE(exec.Generate(p3, SamplingParams{}, ro3, &r3).ok());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), runs_before_t3 + 2u);
        const auto& pf = qwen4_mrope_mock::g_mock.runs[runs_before_t3];
        const auto& dc = qwen4_mrope_mock::g_mock.runs[runs_before_t3 + 1];
        EXPECT_EQ(pf.new_kv_pos[0], 12);
        EXPECT_EQ(pf.rotary_cos_sin[0], TaggedVal(6, 0)); // 12 + (-6) = 6 (NOT -8, NOT 0!)
        EXPECT_EQ(dc.new_kv_pos[0], 15);
        EXPECT_EQ(dc.rotary_cos_sin[0], TaggedVal(9, 0)); // 15 + (-6) = 9
    }
}

// ===========================================================================
// Suite 5: Mtp3Speculator Multimodal Prefill + M-RoPE Draft & Verify
// ===========================================================================

TEST(Qwen4Mtp3MRoPETest, MultimodalPrefillUsesPostInjectionEmbedAndMRoPEDraftAndVerify)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    TempModelDir td(kHidden, /*write_tagged_rotary=*/true, /*write_mtp3_omcs=*/true);

    ModelConfig mc;
    mc.model_type = "qwen4";
    mc.hidden_size = kHidden;
    mc.num_hidden_layers = 1;
    mc.num_attention_kv_heads = qwen4_mrope_mock::kKvHeads;
    mc.num_attention_head_dims = qwen4_mrope_mock::kHeadDim;
    mc.kv_cache_max_len = qwen4_mrope_mock::kKvMaxLen;
    mc.kv_cache_type = "FLOAT16";
    mc.batch_num = 1;
    mc.vocab_size = qwen4_mrope_mock::kVocabWidth;
    mc.vocab_align_size = qwen4_mrope_mock::kVocabWidth;
    mc.prefill_len = {qwen4_mrope_mock::kPrefillRows};
    mc.decode_len = {1};
    mc.image_token_id = 349;

    auto kv_pool = std::make_shared<KvCachePool>(1, mc.kv_cache_max_len, 1, mc.num_attention_kv_heads,
                                                 mc.num_attention_head_dims);
    ASSERT_TRUE(kv_pool
                    ->EnsureKvTensor(0, false,
                                     qwen4_mrope_mock::MakeDesc("past_key_in0", DataType::FLOAT16,
                                                                {1, mc.num_attention_kv_heads, mc.kv_cache_max_len,
                                                                 mc.num_attention_head_dims}))
                    .ok());
    ASSERT_TRUE(kv_pool
                    ->EnsureKvTensor(0, true,
                                     qwen4_mrope_mock::MakeDesc("past_value_in0", DataType::FLOAT16,
                                                                {1, mc.num_attention_kv_heads, mc.kv_cache_max_len,
                                                                 mc.num_attention_head_dims}))
                    .ok());
    auto assembler = std::make_shared<InputAssembler>(kv_pool, 1);

    TextEmbedding text_emb;
    EmbeddingConfig ecfg;
    ecfg.table_path = td.emb_path;
    ecfg.table_type = EmbeddingType::Fp16;
    ecfg.vocab_size = mc.vocab_size;
    ecfg.hidden_dim = static_cast<std::size_t>(kHidden);
    ecfg.load_mode = EmbeddingLoadMode::InMemory;
    ASSERT_TRUE(text_emb.Load(ecfg).ok());

    Mtp3Config mcfg;
    mcfg.enabled = true;
    mcfg.verify_omc_path = td.verify_path;
    mcfg.mtp_draft_omc_path = td.draft_path;
    mcfg.draft_prefill_omc_path = td.draft_prefill_path;
    mcfg.rotary_bin_path = td.rotary_path;
    mcfg.verify_rows = 4;
    mcfg.draft_steps = 2;

    Mtp3Speculator mtp3;
    Mtp3ConstructArgs cargs;
    cargs.cfg = mcfg;
    cargs.model_cfg = mc;
    cargs.kv_pool = kv_pool;
    cargs.assembler = assembler;
    ASSERT_TRUE(mtp3.ConstructGraphs(cargs).ok());

    // Build a 9-token multimodal prompt: [4, 349, 349, 349, 349, 4, 4, 4, 4] (pair_count=8 -> 2 full QSA groups!)
    const std::vector<TokenId> tokens = {4, 349, 349, 349, 349, 4, 4, 4, 4};
    Qwen4MRoPEPositions mrope;
    const std::vector<std::array<int32_t, 3>> g4 = {{1, 4, 4}};
    ASSERT_TRUE(BuildQwen4MRoPE({tokens.data(), tokens.size(), 0, 0, &g4, 349, 2}, &mrope));
    ASSERT_EQ(mrope.delta, -2);

    // Prepare post-visual-injection prefill_embed (rows 1..4 carry distinctive visual 0xB001..0xB004, NOT 0x115D!)
    auto prefill_embed = hiai::CreateNDTensorBuffer(
        qwen4_mrope_mock::MakeDesc("input_embed", DataType::FLOAT16, {1, 9, kHidden}));
    auto* pe_ptr = static_cast<uint16_t*>(prefill_embed->GetData());
    for (std::size_t r = 0; r < tokens.size(); ++r) {
        const uint16_t tag = (tokens[r] == 349) ? static_cast<uint16_t>(0xB000u + r) : 0x1004u;
        for (int h = 0; h < kHidden; ++h) {
            pe_ptr[r * static_cast<std::size_t>(kHidden) + static_cast<std::size_t>(h)] = tag;
        }
    }
    auto target_hidden = hiai::CreateNDTensorBuffer(
        qwen4_mrope_mock::MakeDesc("target_residual", DataType::FLOAT16, {9, qwen4_mrope_mock::kResWidth}));

    // Advance KV pool slot 0 to simulate target prefill of 9 tokens
    SlotId slot = -1;
    ASSERT_TRUE(kv_pool->AllocKvSlot(&slot).ok());
    ASSERT_TRUE(kv_pool->Advance(slot, tokens.size()).ok());

    Mtp3PrefillInput pf_in;
    pf_in.chunk_tokens = &tokens;
    pf_in.live_count = tokens.size();
    pf_in.abs_start = 0;
    pf_in.target_hidden = target_hidden;
    pf_in.prefill_embed = prefill_embed;
    pf_in.text_embedding = &text_emb;
    pf_in.embed_path = EmbeddingPath::Embedding;
    pf_in.has_multimodal = true;
    pf_in.mrope_full_pos_t = mrope.pos_t.data();
    pf_in.mrope_full_pos_h = mrope.pos_h.data();
    pf_in.mrope_full_pos_w = mrope.pos_w.data();
    pf_in.mrope_full_pos_base = 0;
    pf_in.mrope_full_pos_len = tokens.size();
    pf_in.mrope_prev_delta = 0;
    pf_in.mrope_delta = mrope.delta;
    pf_in.mrope_section = {11, 11, 10};

    ASSERT_TRUE(mtp3.PushPrefillChunk(pf_in).ok());

    // Now run one MTP3 speculative decode step at physical abs_start=9 with mrope_delta=-2!
    Mtp3StepInput step_in;
    step_in.kv_slot = slot;
    step_in.last_token = 4;
    step_in.abs_start = 9;
    step_in.prompt_ids = &tokens;
    std::vector<TokenId> gen_ids = {4};
    step_in.generated_ids = &gen_ids;
    step_in.text_embedding = &text_emb;
    step_in.embed_path = EmbeddingPath::Embedding;
    step_in.max_accept = 4;
    step_in.mrope_delta = mrope.delta; // -2
    Mtp3StepResult step_res;
    ASSERT_TRUE(mtp3.Step(step_in, &step_res).ok());
    EXPECT_GE(step_res.emitted_tokens.size(), 1u);

    std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
    // Expected runs: 1 draft_prefill + 2 mtp_draft + 1 verify_s4 = 4 runs
    ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), 4u);
    const auto& dp = qwen4_mrope_mock::g_mock.runs[0];
    const auto& dr0 = qwen4_mrope_mock::g_mock.runs[1];
    const auto& dr1 = qwen4_mrope_mock::g_mock.runs[2];
    const auto& vf = qwen4_mrope_mock::g_mock.runs[3];

    EXPECT_EQ(dp.role, "draft_prefill");
    // draft_prefill next_embedding[0..3] must be post-injection visual rows 1..4 (0xB001..0xB004), NOT 0x115D!
    EXPECT_EQ(dp.next_embedding[0 * kHidden], 0xB001u);
    EXPECT_EQ(dp.next_embedding[1 * kHidden], 0xB002u);
    EXPECT_EQ(dp.next_embedding[2 * kHidden], 0xB003u);
    EXPECT_EQ(dp.next_embedding[3 * kHidden], 0xB004u);
    // draft_prefill draft_extent is physical [0, 8] (2 full completed QSA groups [0..3], [4..7])
    ASSERT_EQ(dp.draft_extent.size(), 2u);
    EXPECT_EQ(dp.draft_extent[0], 0);
    EXPECT_EQ(dp.draft_extent[1], 8);
    // draft_prefill draft_rope[2] = 3D M-RoPE of token 2 (image idx 1 -> t=1, h=1, w=2)
    EXPECT_EQ(dp.draft_rope[2 * 128 + 0], TaggedVal(1, 0));
    EXPECT_EQ(dp.draft_rope[2 * 128 + 1], TaggedVal(1, 1));
    EXPECT_EQ(dp.draft_rope[2 * 128 + 2], TaggedVal(2, 2));
    // draft_prefill draft_group_rope[1] = kv_anchor=4 -> 3D M-RoPE of token 4 (image idx 3 -> t=1, h=2, w=2)
    EXPECT_EQ(dp.draft_group_rope[1 * 128 + 0], TaggedVal(1, 0));
    EXPECT_EQ(dp.draft_group_rope[1 * 128 + 1], TaggedVal(2, 1));
    EXPECT_EQ(dp.draft_group_rope[1 * 128 + 2], TaggedVal(2, 2));

    // mtp_draft step 0: physical dpos = 9-1+0 = 8, rope_pos = 8 + (-2) = 6, group = (8/4)*4 + (-2) = 6
    EXPECT_EQ(dr0.role, "mtp_draft");
    EXPECT_EQ(dr0.draft_extent[0], 8);
    EXPECT_EQ(dr0.draft_rope[0], TaggedVal(6, 0));
    EXPECT_EQ(dr0.draft_group_rope[0], TaggedVal(6, 0));

    // mtp_draft step 1: physical dpos = 9, rope_pos = 9 + (-2) = 7, group = (9/4)*4 + (-2) = 6
    EXPECT_EQ(dr1.role, "mtp_draft");
    EXPECT_EQ(dr1.draft_extent[0], 9);
    EXPECT_EQ(dr1.draft_rope[0], TaggedVal(7, 0));
    EXPECT_EQ(dr1.draft_group_rope[0], TaggedVal(6, 0));

    // verify_s4: physical new_kv_cache_pos = [9, 10, 11, ...], target rotary_cos_sin shifted by -2 -> [7, 8, 9, ...],
    // target group_rotary_cos_sin = (9/4)*4 + (-2) = 6,
    // draft_extent physical = [8, 3], draft_rope shifted by -2 -> [6, 7, 8], draft_group_rope = (8/4)*4 + (-2) = 6!
    EXPECT_EQ(vf.role, "verify_s4");
    EXPECT_EQ(vf.new_kv_pos[0], 9);
    EXPECT_EQ(vf.new_kv_pos[1], 10);
    EXPECT_EQ(vf.new_kv_pos[2], 11);
    EXPECT_EQ(vf.rotary_cos_sin[0 * 128 + 0], TaggedVal(7, 0));
    EXPECT_EQ(vf.rotary_cos_sin[1 * 128 + 0], TaggedVal(8, 0));
    EXPECT_EQ(vf.rotary_cos_sin[2 * 128 + 0], TaggedVal(9, 0));
    EXPECT_EQ(vf.group_rotary_cos_sin[0], TaggedVal(6, 0));
    EXPECT_EQ(vf.draft_extent[0], 8);
    EXPECT_EQ(vf.draft_extent[1], 3);
    EXPECT_EQ(vf.draft_rope[0 * 128 + 0], TaggedVal(6, 0));
    EXPECT_EQ(vf.draft_rope[1 * 128 + 0], TaggedVal(7, 0));
    EXPECT_EQ(vf.draft_rope[2 * 128 + 0], TaggedVal(8, 0));
    EXPECT_EQ(vf.draft_group_rope[0], TaggedVal(6, 0));
}

TEST(Qwen4ConfigDefaultsTest, Qwen4ModelJsonDefaultsAndLegacyPositionIdsFallback)
{
    constexpr int32_t kHidden = 16;
    // Test legacy non-mrope OMC (has position_ids, no rotary_cos_sin) with Qwen4 mrope_delta shifting!
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/true);
    TempModelDir td(kHidden, /*write_tagged_rotary=*/false); // omit rotary.bin to also verify fallback generation!
    const std::string meta = MakeQwen4MetaJson(td, kHidden, /*hybrid=*/false, /*image_token_id=*/349);

    ModelArtifact art;
    art.prefill_omc.path = td.prefill_path;
    art.decode_omc.path = td.decode_path;
    art.meta_json.data = {meta.data(), meta.size()};
    EngineExecutor exec(art, EngineOptions{});
    ASSERT_TRUE(exec.InitStatus().ok());

    Context ctx;
    ASSERT_TRUE(exec.CreateContext(&ctx).ok());
    ASSERT_TRUE(exec.SetContext(ctx.id()).ok());

    // Prompt: "a" + 4x<start_of_image> + "a" = 6 tokens, 2x2 image -> delta = -2
    Prompt p;
    p.text = "a<start_of_image><start_of_image><start_of_image><start_of_image>a";
    std::vector<uint16_t> vis(4u * static_cast<std::size_t>(kHidden), 0x3C00u);
    p.embeddings.push_back({ModalityTag::Image, {vis.data(), vis.size() * sizeof(uint16_t)}});
    p.mrope_grid_thw = {{1, 4, 4}};
    RequestOptions ro;
    ro.max_tokens = 2;
    Result res;
    ASSERT_TRUE(exec.Generate(p, SamplingParams{}, ro, &res).ok());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), 2u);
        const auto& dc = qwen4_mrope_mock::g_mock.runs[1];
        // On legacy position_ids OMC: new_kv_cache_pos stays physical (6), position_ids shifted by delta (-2 -> 4)!
        ASSERT_EQ(dc.new_kv_pos.size(), 1u);
        EXPECT_EQ(dc.new_kv_pos[0], 6);
        ASSERT_GE(dc.position_ids.size(), 1u);
        EXPECT_EQ(dc.position_ids[0], 4);
    }

    // Verify Qwen4 model.json defaults when image_token_id/etc. are omitted (pure text succeeds with default 248056)
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    const std::string meta_default = MakeQwen4MetaJson(td, kHidden, /*hybrid=*/false, /*image_token_id=*/-1);
    ModelArtifact art2;
    art2.prefill_omc.path = td.prefill_path;
    art2.decode_omc.path = td.decode_path;
    art2.meta_json.data = {meta_default.data(), meta_default.size()};
    EngineExecutor exec2(art2, EngineOptions{});
    ASSERT_TRUE(exec2.InitStatus().ok());
    Context ctx2;
    ASSERT_TRUE(exec2.CreateContext(&ctx2).ok());
    ASSERT_TRUE(exec2.SetContext(ctx2.id()).ok());
    Prompt pt;
    pt.text = "aaa";
    Result rt;
    ASSERT_TRUE(exec2.Generate(pt, SamplingParams{}, ro, &rt).ok());
    EXPECT_EQ(rt.token_ids.size(), 2u);
}

TEST(Qwen4Mtp3MRoPETest, MultimodalPrefillAndVerifyWithOnDemand256KRope)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    // Omit rotary.bin on disk so Mtp3Speculator activates 0-RAM OnDemandRope (256K mode from 4d2eb1b)!
    TempModelDir td(kHidden, /*write_tagged_rotary=*/false, /*write_mtp3_omcs=*/true);

    ModelConfig mc;
    mc.model_type = "qwen4";
    mc.hidden_size = kHidden;
    mc.num_hidden_layers = 1;
    mc.num_attention_kv_heads = qwen4_mrope_mock::kKvHeads;
    mc.num_attention_head_dims = qwen4_mrope_mock::kHeadDim;
    mc.kv_cache_max_len = qwen4_mrope_mock::kKvMaxLen;
    mc.kv_cache_type = "FLOAT16";
    mc.batch_num = 1;
    mc.vocab_size = qwen4_mrope_mock::kVocabWidth;
    mc.vocab_align_size = qwen4_mrope_mock::kVocabWidth;
    mc.prefill_len = {qwen4_mrope_mock::kPrefillRows};
    mc.decode_len = {1};
    mc.image_token_id = 349;

    auto kv_pool = std::make_shared<KvCachePool>(1, mc.kv_cache_max_len, 1, mc.num_attention_kv_heads,
                                                 mc.num_attention_head_dims);
    ASSERT_TRUE(kv_pool
                    ->EnsureKvTensor(0, false,
                                     qwen4_mrope_mock::MakeDesc("past_key_in0", DataType::FLOAT16,
                                                                {1, mc.num_attention_kv_heads, mc.kv_cache_max_len,
                                                                 mc.num_attention_head_dims}))
                    .ok());
    ASSERT_TRUE(kv_pool
                    ->EnsureKvTensor(0, true,
                                     qwen4_mrope_mock::MakeDesc("past_value_in0", DataType::FLOAT16,
                                                                {1, mc.num_attention_kv_heads, mc.kv_cache_max_len,
                                                                 mc.num_attention_head_dims}))
                    .ok());
    auto assembler = std::make_shared<InputAssembler>(kv_pool, 1);

    TextEmbedding text_emb;
    EmbeddingConfig ecfg;
    ecfg.table_path = td.emb_path;
    ecfg.table_type = EmbeddingType::Fp16;
    ecfg.vocab_size = mc.vocab_size;
    ecfg.hidden_dim = static_cast<std::size_t>(kHidden);
    ecfg.load_mode = EmbeddingLoadMode::InMemory;
    ASSERT_TRUE(text_emb.Load(ecfg).ok());

    Mtp3Config mcfg;
    mcfg.enabled = true;
    mcfg.verify_omc_path = td.verify_path;
    mcfg.mtp_draft_omc_path = td.draft_path;
    mcfg.draft_prefill_omc_path = td.draft_prefill_path;
    mcfg.rotary_bin_path = ""; // force on-demand 256K RoPE!
    mcfg.verify_rows = 4;
    mcfg.draft_steps = 2;

    Mtp3Speculator mtp3;
    Mtp3ConstructArgs cargs;
    cargs.cfg = mcfg;
    cargs.model_cfg = mc;
    cargs.kv_pool = kv_pool;
    cargs.assembler = assembler;
    ASSERT_TRUE(mtp3.ConstructGraphs(cargs).ok());

    const std::vector<TokenId> tokens = {4, 349, 349, 349, 349, 4, 4, 4, 4};
    Qwen4MRoPEPositions mrope;
    const std::vector<std::array<int32_t, 3>> g4 = {{1, 4, 4}};
    ASSERT_TRUE(BuildQwen4MRoPE({tokens.data(), tokens.size(), 0, 0, &g4, 349, 2}, &mrope));
    ASSERT_EQ(mrope.delta, -2);

    auto prefill_embed = hiai::CreateNDTensorBuffer(
        qwen4_mrope_mock::MakeDesc("input_embed", DataType::FLOAT16, {1, 9, kHidden}));
    auto target_hidden = hiai::CreateNDTensorBuffer(
        qwen4_mrope_mock::MakeDesc("target_residual", DataType::FLOAT16, {9, qwen4_mrope_mock::kResWidth}));

    SlotId slot = -1;
    ASSERT_TRUE(kv_pool->AllocKvSlot(&slot).ok());
    ASSERT_TRUE(kv_pool->Advance(slot, tokens.size()).ok());

    Mtp3PrefillInput pf_in;
    pf_in.chunk_tokens = &tokens;
    pf_in.live_count = tokens.size();
    pf_in.abs_start = 0;
    pf_in.target_hidden = target_hidden;
    pf_in.prefill_embed = prefill_embed;
    pf_in.text_embedding = &text_emb;
    pf_in.embed_path = EmbeddingPath::Embedding;
    pf_in.has_multimodal = true;
    pf_in.mrope_full_pos_t = mrope.pos_t.data();
    pf_in.mrope_full_pos_h = mrope.pos_h.data();
    pf_in.mrope_full_pos_w = mrope.pos_w.data();
    pf_in.mrope_full_pos_base = 0;
    pf_in.mrope_full_pos_len = tokens.size();
    pf_in.mrope_prev_delta = 0;
    pf_in.mrope_delta = mrope.delta;
    pf_in.mrope_section = {11, 11, 10};
    ASSERT_TRUE(mtp3.PushPrefillChunk(pf_in).ok());

    Mtp3StepInput step_in;
    step_in.kv_slot = slot;
    step_in.last_token = 4;
    step_in.abs_start = 9;
    step_in.prompt_ids = &tokens;
    std::vector<TokenId> gen_ids = {4};
    step_in.generated_ids = &gen_ids;
    step_in.text_embedding = &text_emb;
    step_in.embed_path = EmbeddingPath::Embedding;
    step_in.max_accept = 4;
    step_in.mrope_delta = mrope.delta;
    Mtp3StepResult step_res;
    ASSERT_TRUE(mtp3.Step(step_in, &step_res).ok());

    // Reference exact FP16 RNE table built via OnDemandRope to assert bit-exact 3D M-RoPE & shifted rows!
    OnDemandRope ref_rope;
    std::vector<uint16_t> ref_tbl(32u * kQwen4RotaryWords);
    for (uint32_t p = 0; p < 32u; ++p) {
        ref_rope.ComputeRow(p, ref_tbl.data() + p * kQwen4RotaryWords);
    }
    std::array<uint16_t, kQwen4RotaryWords> expected_tok2{};
    ASSERT_TRUE(ComposeQwen4MRoPERotary(
        {ref_tbl.data(), 32u, mrope.pos_t.data() + 2, mrope.pos_h.data() + 2, mrope.pos_w.data() + 2, 1, {11, 11, 10}},
        expected_tok2.data()));
    std::array<uint16_t, kQwen4RotaryWords> expected_tok4{};
    ASSERT_TRUE(ComposeQwen4MRoPERotary(
        {ref_tbl.data(), 32u, mrope.pos_t.data() + 4, mrope.pos_h.data() + 4, mrope.pos_w.data() + 4, 1, {11, 11, 10}},
        expected_tok4.data()));

    std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
    ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), 4u);
    const auto& dp = qwen4_mrope_mock::g_mock.runs[0];
    const auto& dr0 = qwen4_mrope_mock::g_mock.runs[1];
    const auto& vf = qwen4_mrope_mock::g_mock.runs[3];

    // Bit-exact 3D M-RoPE on draft_prefill (token 2 and group 1 anchor=4)
    EXPECT_EQ(std::memcmp(dp.draft_rope.data() + 2 * kQwen4RotaryWords, expected_tok2.data(),
                          kQwen4RotaryWords * sizeof(uint16_t)),
              0);
    EXPECT_EQ(std::memcmp(dp.draft_group_rope.data() + 1 * kQwen4RotaryWords, expected_tok4.data(),
                          kQwen4RotaryWords * sizeof(uint16_t)),
              0);
    // Bit-exact shifted 1D RoPE on mtp_draft (dpos=8 + (-2) = 6) and verify_s4 (abs=9 + (-2) = 7)
    EXPECT_EQ(std::memcmp(dr0.draft_rope.data(), ref_tbl.data() + 6 * kQwen4RotaryWords,
                          kQwen4RotaryWords * sizeof(uint16_t)),
              0);
    EXPECT_EQ(std::memcmp(vf.rotary_cos_sin.data(), ref_tbl.data() + 7 * kQwen4RotaryWords,
                          kQwen4RotaryWords * sizeof(uint16_t)),
              0);
    EXPECT_EQ(std::memcmp(vf.group_rotary_cos_sin.data(), ref_tbl.data() + 6 * kQwen4RotaryWords,
                          kQwen4RotaryWords * sizeof(uint16_t)),
              0);
}

TEST(Qwen4PipelineMRoPETest, LinearCheckpointsMultiTurnFollowUpAndDifferentImageInvalidation)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/true, /*with_pos=*/false);
    TempModelDir td(kHidden);
    const std::string meta = MakeQwen4MetaJson(td, kHidden, /*hybrid=*/true, /*image_token_id=*/349);

    ModelArtifact art;
    art.prefill_omc.path = td.prefill_path;
    art.decode_omc.path = td.decode_path;
    art.meta_json.data = {meta.data(), meta.size()};
    EngineExecutor exec(art, EngineOptions{});
    ASSERT_TRUE(exec.InitStatus().ok());
    ASSERT_EQ(exec.GetCacheCapability(), CacheCapability::Checkpoint);

    Context ctx;
    ASSERT_TRUE(exec.CreateContextWithCachePolicy(&ctx, CachePolicyMode::Natural).ok());
    ASSERT_TRUE(exec.SetContext(ctx.id()).ok());

    // Turn 1: "aa" (2) + 9x<start_of_image> ([2, 11)) + "a" (1) = 12 tokens across 2 chunks (8 + 4), delta = -6.
    // Chunk 0 ends at 8 (strictly inside [2, 11) -> mid-image checkpoint skipped); chunk 1 commits checkpoint at 12.
    std::string turn1_text = "aa";
    for (int i = 0; i < 9; ++i) {
        turn1_text += "<start_of_image>";
    }
    turn1_text += "a";
    std::vector<uint16_t> imgA(9u * static_cast<std::size_t>(kHidden), 0x5555u);
    Prompt p1;
    p1.text = turn1_text;
    p1.embeddings.push_back({ModalityTag::Image, {imgA.data(), imgA.size() * sizeof(uint16_t)}});
    p1.mrope_grid_thw = {{1, 6, 6}};
    RequestOptions ro1;
    ro1.max_tokens = 1;
    Result r1;
    ASSERT_TRUE(exec.Generate(p1, SamplingParams{}, ro1, &r1).ok());

    std::size_t runs_after_t1 = 0;
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        runs_after_t1 = qwen4_mrope_mock::g_mock.runs.size();
        EXPECT_EQ(runs_after_t1, 2u);
    }

    // Turn 2: Pure-text follow-up extending Turn 1 -> MUST hit LinearCheckpoints at pos=12 and restore delta=-6!
    Prompt p2;
    p2.text = turn1_text + "aaa";
    RequestOptions ro2;
    ro2.max_tokens = 2;
    Result r2;
    ASSERT_TRUE(exec.Generate(p2, SamplingParams{}, ro2, &r2).ok());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), runs_after_t1 + 2u);
        const auto& t2_pf = qwen4_mrope_mock::g_mock.runs[runs_after_t1];
        const auto& t2_dc = qwen4_mrope_mock::g_mock.runs[runs_after_t1 + 1];
        EXPECT_EQ(t2_pf.new_kv_pos[0], 12);
        EXPECT_EQ(t2_pf.rotary_cos_sin[0], TaggedVal(6, 0)); // 12 + (-6) = 6
        EXPECT_EQ(t2_dc.new_kv_pos[0], 15);
        EXPECT_EQ(t2_dc.rotary_cos_sin[0], TaggedVal(9, 0)); // 15 + (-6) = 9
    }

    // Turn 3: DIFFERENT Image B at exact same token positions [2, 11) -> SHA-256 mismatch MUST invalidate
    // LinearCheckpoints!
    std::size_t runs_before_t3 = 0;
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        runs_before_t3 = qwen4_mrope_mock::g_mock.runs.size();
    }
    std::vector<uint16_t> imgB(9u * static_cast<std::size_t>(kHidden), 0x7777u);
    Prompt p3;
    p3.text = turn1_text;
    p3.embeddings.push_back({ModalityTag::Image, {imgB.data(), imgB.size() * sizeof(uint16_t)}});
    p3.mrope_grid_thw = {{1, 6, 6}};
    Result r3;
    ASSERT_TRUE(exec.Generate(p3, SamplingParams{}, ro1, &r3).ok());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        ASSERT_GT(qwen4_mrope_mock::g_mock.runs.size(), runs_before_t3);
        const auto& t3_pf0 = qwen4_mrope_mock::g_mock.runs[runs_before_t3];
        // No linear checkpoint <= 2 -> MUST re-prefill from kv=0 and inject Image B (0x7777), NOT stale Image A!
        EXPECT_EQ(t3_pf0.new_kv_pos[0], 0);
        EXPECT_EQ(t3_pf0.input_embed[2 * kHidden], 0x7777u);
    }
}

TEST(Qwen4MRoPERotaryTest, OnDemandRopeMatchesTable1DAnd3DAndProbeBin)
{
    constexpr std::size_t kRows = 512u;
    OnDemandRope rope;
    std::vector<uint16_t> table(kRows * kQwen4RotaryWords, 0u);
    for (std::size_t p = 0; p < kRows; ++p) {
        rope.ComputeRow(static_cast<uint32_t>(p), table.data() + p * kQwen4RotaryWords);
    }
    const Qwen4RotarySource tbl_src{table.data(), nullptr, kRows};
    const Qwen4RotarySource od_src{nullptr, &rope, kRows};

    // 1D row synthesis matches table bit-exact (including negative & clamped positions).
    for (int64_t pos : {int64_t{-5}, int64_t{0}, int64_t{1}, int64_t{256}, int64_t{511}, int64_t{999}}) {
        std::array<uint16_t, kQwen4RotaryWords> r_tbl{};
        std::array<uint16_t, kQwen4RotaryWords> r_od{};
        ASSERT_TRUE(CopyQwen4RotaryRow1D(tbl_src, pos, r_tbl.data()));
        ASSERT_TRUE(CopyQwen4RotaryRow1D(od_src, pos, r_od.data()));
        EXPECT_EQ(r_tbl, r_od) << "pos=" << pos;
    }

    // 3D M-RoPE synthesis matches table bit-exact.
    const std::array<int32_t, 4> pt = {5, 6, 7, 8};
    const std::array<int32_t, 4> ph = {17, 18, 19, 20};
    const std::array<int32_t, 4> pw = {29, 30, 31, 32};
    std::vector<uint16_t> m_tbl(4u * kQwen4RotaryWords, 0u);
    std::vector<uint16_t> m_od(4u * kQwen4RotaryWords, 0u);
    Qwen4MRoPERotaryArgs m_tbl_args{table.data(), kRows, pt.data(), ph.data(), pw.data(), 4u, {11, 11, 10}, nullptr};
    Qwen4MRoPERotaryArgs m_od_args{nullptr, kRows, pt.data(), ph.data(), pw.data(), 4u, {11, 11, 10}, &rope};
    ASSERT_TRUE(ComposeQwen4MRoPERotary(m_tbl_args, m_tbl.data()));
    ASSERT_TRUE(ComposeQwen4MRoPERotary(m_od_args, m_od.data()));
    EXPECT_EQ(m_tbl, m_od);

    // Group M-RoPE synthesis matches table bit-exact across misaligned kv_start + full_pos + padding groups.
    const std::array<int32_t, 12> full_t = {1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17};
    const std::array<int32_t, 12> full_h = {1, 2, 3, 4, 20, 21, 22, 23, 24, 25, 26, 27};
    const std::array<int32_t, 12> full_w = {1, 2, 3, 4, 30, 31, 32, 33, 34, 35, 36, 37};
    std::vector<uint16_t> g_tbl(4u * kQwen4RotaryWords, 0u);
    std::vector<uint16_t> g_od(4u * kQwen4RotaryWords, 0u);
    Qwen4GroupMRoPERotaryArgs gargs{};
    gargs.rotary_table = table.data();
    gargs.max_pos = kRows;
    gargs.kv_start = 6u;
    gargs.live_rows = 6u;
    gargs.graph_rows = 16u;
    gargs.group_rows = 4u;
    gargs.prev_mrope_delta = -2;
    gargs.mrope_delta = -4;
    gargs.pos_t = full_t.data() + 6;
    gargs.pos_h = full_h.data() + 6;
    gargs.pos_w = full_w.data() + 6;
    gargs.mrope_section = {11, 11, 10};
    gargs.full_pos_t = full_t.data();
    gargs.full_pos_h = full_h.data();
    gargs.full_pos_w = full_w.data();
    gargs.full_pos_base = 0u;
    gargs.full_pos_len = full_t.size();
    ASSERT_TRUE(ComposeQwen4GroupMRoPERotary(gargs, g_tbl.data()));
    gargs.rotary_table = nullptr;
    gargs.on_demand_rope = &rope;
    ASSERT_TRUE(ComposeQwen4GroupMRoPERotary(gargs, g_od.data()));
    EXPECT_EQ(g_tbl, g_od);

    // ProbeRotaryBinMatchesOnDemand: bit-exact rotary.bin succeeds and last-row mismatch fails.
    const std::string tmp_path = "/tmp/ut_probe_rotary_" + std::to_string(::getpid()) + ".bin";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(table.data()),
                  static_cast<std::streamsize>(table.size() * sizeof(uint16_t)));
    }
    std::size_t probed_rows = 0u;
    EXPECT_TRUE(ProbeRotaryBinMatchesOnDemand(tmp_path, rope, &probed_rows));
    EXPECT_EQ(probed_rows, kRows);

    table[(kRows - 1u) * kQwen4RotaryWords] ^= 0x0001u;
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(table.data()),
                  static_cast<std::streamsize>(table.size() * sizeof(uint16_t)));
    }
    EXPECT_FALSE(ProbeRotaryBinMatchesOnDemand(tmp_path, rope, &probed_rows));
    std::remove(tmp_path.c_str());
}

TEST(Qwen4MemoryOptimizationTest, ExternalInputsOutputsAndAliasDraftOutputsAndShareBacking)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    ModelConfig mc;
    mc.hidden_size = kHidden;
    mc.num_hidden_layers = 1;
    mc.kv_cache_max_len = qwen4_mrope_mock::kKvMaxLen;
    mc.vocab_size = static_cast<std::size_t>(qwen4_mrope_mock::kVocabWidth);

    const char tag[] = "alias_draft_test";
    ArtifactSource omc;
    omc.data = Buffer{tag, sizeof(tag) - 1u};

    // 1. First executor aliases its own >=64 KiB draft_key/draft_value outputs without mirrored allocation;
    //    small draft_tail (< 64 KiB) is NOT auto-aliased.
    ModelExecutor exec1(nullptr, nullptr, nullptr);
    ModelExecutor::LoadOptions opts1;
    opts1.seq_len = qwen4_mrope_mock::kPrefillRows;
    opts1.alias_external_outputs = true;
    ASSERT_TRUE(exec1.Load(omc, "", mc, opts1).ok());
    const auto dk_idx = exec1.InputNameIndex().at("draft_key");
    const auto dv_idx = exec1.InputNameIndex().at("draft_value");
    const auto dt_idx = exec1.InputNameIndex().at("draft_tail");
    const auto emb_idx = exec1.InputNameIndex().at("input_embed");
    ASSERT_EQ(exec1.OutputTensorCount(), 5u);
    EXPECT_EQ(exec1.OutputTensors()[2], exec1.InputTensors()[dk_idx]);
    EXPECT_EQ(exec1.OutputTensors()[3], exec1.InputTensors()[dv_idx]);
    EXPECT_NE(exec1.OutputTensors()[4], exec1.InputTensors()[dt_idx]);
    ASSERT_TRUE(exec1.TargetHidden() != nullptr);

    // 2. Second executor reuses external_inputs & external_outputs with zero allocation on matching slots.
    std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> ext_in;
    ext_in["draft_key"] = exec1.InputTensors()[dk_idx];
    ext_in["draft_value"] = exec1.InputTensors()[dv_idx];
    ext_in["draft_tail"] = exec1.InputTensors()[dt_idx];
    ext_in["input_embed"] = exec1.InputTensors()[emb_idx];
    std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>> ext_out;
    ext_out["target_hidden"] = exec1.TargetHidden();

    ModelExecutor exec2(nullptr, nullptr, nullptr);
    ModelExecutor::LoadOptions opts2;
    opts2.seq_len = qwen4_mrope_mock::kPrefillRows;
    opts2.external_inputs = &ext_in;
    opts2.external_outputs = &ext_out;
    opts2.alias_external_outputs = true;
    ASSERT_TRUE(exec2.Load(omc, "", mc, opts2).ok());
    EXPECT_EQ(exec2.InputTensors()[dk_idx], exec1.InputTensors()[dk_idx]);
    EXPECT_EQ(exec2.InputTensors()[dv_idx], exec1.InputTensors()[dv_idx]);
    EXPECT_EQ(exec2.InputTensors()[dt_idx], exec1.InputTensors()[dt_idx]);
    EXPECT_EQ(exec2.InputTensors()[emb_idx], exec1.InputTensors()[emb_idx]);
    EXPECT_EQ(exec2.OutputTensors()[2], exec1.InputTensors()[dk_idx]);
    EXPECT_EQ(exec2.OutputTensors()[3], exec1.InputTensors()[dv_idx]);
    EXPECT_EQ(exec2.TargetHidden(), exec1.TargetHidden());

    // 3. TensorsShareBacking detects shared vs distinct buffers cleanly.
    EXPECT_TRUE(hiai::TensorsShareBacking(exec1.InputTensors()[emb_idx], exec2.InputTensors()[emb_idx]));
    EXPECT_FALSE(hiai::TensorsShareBacking(exec1.InputTensors()[emb_idx], exec1.InputTensors()[dk_idx]));
    EXPECT_FALSE(hiai::TensorsShareBacking(exec1.InputTensors()[emb_idx], nullptr));
}

TEST(Qwen4Mtp3MRoPETest, DraftPrefillSmallerThanPrefillDoesNotAliasAndSubSlicesCleanly)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    TempModelDir td(kHidden, /*write_tagged_rotary=*/true, /*write_mtp3_omcs=*/true);

    ModelConfig mc;
    mc.model_type = "qwen4";
    mc.hidden_size = kHidden;
    mc.num_hidden_layers = 1;
    mc.num_attention_kv_heads = qwen4_mrope_mock::kKvHeads;
    mc.num_attention_head_dims = qwen4_mrope_mock::kHeadDim;
    mc.kv_cache_max_len = qwen4_mrope_mock::kKvMaxLen;
    mc.kv_cache_type = "FLOAT16";
    mc.batch_num = 1;
    mc.vocab_size = qwen4_mrope_mock::kVocabWidth;
    mc.vocab_align_size = qwen4_mrope_mock::kVocabWidth;
    mc.prefill_len = {16};
    mc.decode_len = {1};

    auto kv_pool = std::make_shared<KvCachePool>(1, mc.kv_cache_max_len, 1, mc.num_attention_kv_heads,
                                                 mc.num_attention_head_dims);
    ASSERT_TRUE(kv_pool
                    ->EnsureKvTensor(0, false,
                                     qwen4_mrope_mock::MakeDesc("past_key_in0", DataType::FLOAT16,
                                                                {1, mc.num_attention_kv_heads, mc.kv_cache_max_len,
                                                                 mc.num_attention_head_dims}))
                    .ok());
    ASSERT_TRUE(kv_pool
                    ->EnsureKvTensor(0, true,
                                     qwen4_mrope_mock::MakeDesc("past_value_in0", DataType::FLOAT16,
                                                                {1, mc.num_attention_kv_heads, mc.kv_cache_max_len,
                                                                 mc.num_attention_head_dims}))
                    .ok());
    auto assembler = std::make_shared<InputAssembler>(kv_pool, 1);

    const char pf_tag[] = "prefill_s16";
    ArtifactSource pf_omc;
    pf_omc.data = Buffer{pf_tag, sizeof(pf_tag) - 1u};
    ModelExecutor prefill_s16(kv_pool, assembler, nullptr);
    ASSERT_TRUE(prefill_s16.Load(pf_omc, "", mc, ModelExecutor::LoadOptions{16, 0u, false, false, false}).ok());
    ASSERT_TRUE(prefill_s16.TargetHidden() != nullptr);

    Mtp3Config mcfg;
    mcfg.enabled = true;
    mcfg.verify_omc_path = td.verify_path;
    mcfg.mtp_draft_omc_path = td.draft_path;
    mcfg.draft_prefill_omc_path = td.draft_prefill_path;
    mcfg.rotary_bin_path = td.rotary_path;
    mcfg.verify_rows = 4;
    mcfg.draft_steps = 2;

    Mtp3Speculator mtp3;
    Mtp3ConstructArgs cargs;
    cargs.cfg = mcfg;
    cargs.model_cfg = mc;
    cargs.kv_pool = kv_pool;
    cargs.assembler = assembler;
    cargs.zero_copy_prefill_exec = &prefill_s16;
    ASSERT_TRUE(mtp3.ConstructGraphs(cargs).ok());
    EXPECT_EQ(mtp3.DraftPrefillRows(), static_cast<std::size_t>(qwen4_mrope_mock::kPrefillRows));

    const std::vector<TokenId> tokens(13u, 4);
    const auto emb_idx = prefill_s16.InputNameIndex().at("input_embed");
    auto pf_emb = prefill_s16.InputTensors()[emb_idx];
    auto* pe_ptr = static_cast<uint16_t*>(pf_emb->GetData());
    for (std::size_t r = 0; r < tokens.size(); ++r) {
        const uint16_t tag = static_cast<uint16_t>(0xA100u + r);
        for (int h = 0; h < kHidden; ++h) {
            pe_ptr[r * static_cast<std::size_t>(kHidden) + static_cast<std::size_t>(h)] = tag;
        }
    }

    Mtp3PrefillInput pf_in;
    pf_in.chunk_tokens = &tokens;
    pf_in.live_count = tokens.size();
    pf_in.abs_start = 0u;
    pf_in.target_hidden = prefill_s16.TargetHidden();
    pf_in.prefill_embed = pf_emb;
    pf_in.embed_path = EmbeddingPath::Embedding;
    ASSERT_TRUE(mtp3.PushPrefillChunk(pf_in).ok());

    std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
    ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), 2u);
    EXPECT_EQ(qwen4_mrope_mock::g_mock.runs[0].role, "draft_prefill");
    EXPECT_EQ(qwen4_mrope_mock::g_mock.runs[0].draft_extent, (std::vector<int32_t>{0, 8}));
    EXPECT_EQ(qwen4_mrope_mock::g_mock.runs[0].next_embedding[0], 0xA101u);
    EXPECT_EQ(qwen4_mrope_mock::g_mock.runs[1].role, "draft_prefill");
    EXPECT_EQ(qwen4_mrope_mock::g_mock.runs[1].draft_extent, (std::vector<int32_t>{8, 4}));
    EXPECT_EQ(qwen4_mrope_mock::g_mock.runs[1].next_embedding[0], 0xA109u);
}

TEST(Qwen4Mtp3MRoPETest, DraftPrefillZeroCopyChunk2OverlapPreservesResiduals)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    TempModelDir td(kHidden, /*write_tagged_rotary=*/true, /*write_mtp3_omcs=*/true);

    ModelConfig mc;
    mc.model_type = "qwen4";
    mc.hidden_size = kHidden;
    mc.num_hidden_layers = 1;
    mc.num_attention_kv_heads = qwen4_mrope_mock::kKvHeads;
    mc.num_attention_head_dims = qwen4_mrope_mock::kHeadDim;
    mc.kv_cache_max_len = qwen4_mrope_mock::kKvMaxLen;
    mc.kv_cache_type = "FLOAT16";
    mc.batch_num = 1;
    mc.vocab_size = qwen4_mrope_mock::kVocabWidth;
    mc.vocab_align_size = qwen4_mrope_mock::kVocabWidth;
    mc.prefill_len = {qwen4_mrope_mock::kPrefillRows};
    mc.decode_len = {1};

    auto kv_pool = std::make_shared<KvCachePool>(1, mc.kv_cache_max_len, 1, mc.num_attention_kv_heads,
                                                 mc.num_attention_head_dims);
    ASSERT_TRUE(kv_pool
                    ->EnsureKvTensor(0, false,
                                     qwen4_mrope_mock::MakeDesc("past_key_in0", DataType::FLOAT16,
                                                                {1, mc.num_attention_kv_heads, mc.kv_cache_max_len,
                                                                 mc.num_attention_head_dims}))
                    .ok());
    ASSERT_TRUE(kv_pool
                    ->EnsureKvTensor(0, true,
                                     qwen4_mrope_mock::MakeDesc("past_value_in0", DataType::FLOAT16,
                                                                {1, mc.num_attention_kv_heads, mc.kv_cache_max_len,
                                                                 mc.num_attention_head_dims}))
                    .ok());
    auto assembler = std::make_shared<InputAssembler>(kv_pool, 1);

    const char pf_tag[] = "prefill_s8";
    ArtifactSource pf_omc;
    pf_omc.data = Buffer{pf_tag, sizeof(pf_tag) - 1u};
    ModelExecutor prefill_s8(kv_pool, assembler, nullptr);
    ASSERT_TRUE(
        prefill_s8
            .Load(pf_omc, "", mc, ModelExecutor::LoadOptions{qwen4_mrope_mock::kPrefillRows, 0u, false, false, false})
            .ok());
    ASSERT_TRUE(prefill_s8.TargetHidden() != nullptr);

    Mtp3Config mcfg;
    mcfg.enabled = true;
    mcfg.verify_omc_path = td.verify_path;
    mcfg.mtp_draft_omc_path = td.draft_path;
    mcfg.draft_prefill_omc_path = td.draft_prefill_path;
    mcfg.rotary_bin_path = td.rotary_path;
    mcfg.verify_rows = 4;
    mcfg.draft_steps = 2;

    Mtp3Speculator mtp3;
    Mtp3ConstructArgs cargs;
    cargs.cfg = mcfg;
    cargs.model_cfg = mc;
    cargs.kv_pool = kv_pool;
    cargs.assembler = assembler;
    cargs.zero_copy_prefill_exec = &prefill_s8;
    ASSERT_TRUE(mtp3.ConstructGraphs(cargs).ok());

    const auto emb_idx = prefill_s8.InputNameIndex().at("input_embed");
    auto pf_emb = prefill_s8.InputTensors()[emb_idx];
    auto pf_res = prefill_s8.TargetHidden();
    auto* res_ptr = static_cast<uint16_t*>(pf_res->GetData());
    auto* emb_ptr = static_cast<uint16_t*>(pf_emb->GetData());
    constexpr std::size_t kRows = static_cast<std::size_t>(qwen4_mrope_mock::kPrefillRows);
    constexpr std::size_t kResW = static_cast<std::size_t>(qwen4_mrope_mock::kResWidth);
    const std::vector<TokenId> chunk1(kRows, 4);
    for (std::size_t r = 0u; r < kRows; ++r) {
        for (std::size_t c = 0u; c < kResW; ++c) {
            res_ptr[r * kResW + c] = static_cast<uint16_t>(0xB100u + r);
        }
        for (int h = 0; h < kHidden; ++h) {
            emb_ptr[r * static_cast<std::size_t>(kHidden) + static_cast<std::size_t>(h)] = static_cast<uint16_t>(
                0xC100u + r);
        }
    }
    Mtp3PrefillInput pf1;
    pf1.chunk_tokens = &chunk1;
    pf1.live_count = kRows;
    pf1.abs_start = 0u;
    pf1.target_hidden = pf_res;
    pf1.prefill_embed = pf_emb;
    pf1.embed_path = EmbeddingPath::Embedding;
    ASSERT_TRUE(mtp3.PushPrefillChunk(pf1).ok());

    // Chunk 2 (abs_start == kRows, same backing dst == src): must shift rows backward and prepend 0xB107!
    for (std::size_t r = 0u; r < kRows; ++r) {
        for (std::size_t c = 0u; c < kResW; ++c) {
            res_ptr[r * kResW + c] = static_cast<uint16_t>(0xB200u + r);
        }
        for (int h = 0; h < kHidden; ++h) {
            emb_ptr[r * static_cast<std::size_t>(kHidden) + static_cast<std::size_t>(h)] = static_cast<uint16_t>(
                0xC200u + r);
        }
    }
    Mtp3PrefillInput pf2 = pf1;
    pf2.abs_start = kRows;
    ASSERT_TRUE(mtp3.PushPrefillChunk(pf2).ok());

    // Verify Chunk 2 draft_prefill received exact shifted residuals [0xB107, 0xB200..0xB206] and next_embedding!
    std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
    ASSERT_EQ(qwen4_mrope_mock::g_mock.runs.size(), 2u);
    const auto& run2 = qwen4_mrope_mock::g_mock.runs[1];
    ASSERT_GE(run2.target_residual.size(), kRows * kResW);
    EXPECT_EQ(run2.target_residual[0u * kResW], 0xB107u);
    for (std::size_t r = 1u; r < kRows; ++r) {
        EXPECT_EQ(run2.target_residual[r * kResW], static_cast<uint16_t>(0xB200u + (r - 1u)));
    }
    const auto& emb_vec = !run2.next_embedding.empty() ? run2.next_embedding : run2.input_embed;
    ASSERT_GE(emb_vec.size(), kRows * static_cast<std::size_t>(kHidden));
    EXPECT_EQ(emb_vec[0], 0xC200u);
}

TEST(Qwen4MemoryOptimizationTest, IdleGearFeatureMapReleaseRecoverAndEnvOptOut)
{
    constexpr int32_t kHidden = 16;
    qwen4_mrope_mock::g_mock.Reset(kHidden, /*hybrid=*/false, /*with_pos=*/false);
    ModelConfig mc;
    mc.hidden_size = kHidden;
    mc.num_hidden_layers = 1;
    mc.kv_cache_max_len = qwen4_mrope_mock::kKvMaxLen;
    mc.vocab_size = static_cast<std::size_t>(qwen4_mrope_mock::kVocabWidth);

    const char tag[] = "alias_draft_test";
    ArtifactSource omc;
    omc.data = Buffer{tag, sizeof(tag) - 1u};

    ModelExecutor exec(nullptr, nullptr, nullptr);
    ASSERT_TRUE(
        exec.Load(omc, "", mc, ModelExecutor::LoadOptions{qwen4_mrope_mock::kPrefillRows, 0u, false, false, false})
            .ok());
    EXPECT_FALSE(exec.IsFeatureMapReleased());

    // Release is idempotent and transitions fm_released_ to true.
    EXPECT_TRUE(exec.ReleaseFeatureMap());
    EXPECT_TRUE(exec.IsFeatureMapReleased());
    EXPECT_TRUE(exec.ReleaseFeatureMap());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        EXPECT_EQ(qwen4_mrope_mock::g_mock.fm_release_calls, 1);
        EXPECT_EQ(qwen4_mrope_mock::g_mock.fm_recover_calls, 0);
    }

    // ForwardRaw recovers feature map automatically before running.
    ASSERT_TRUE(exec.ForwardRaw().ok());
    EXPECT_FALSE(exec.IsFeatureMapReleased());
    {
        std::lock_guard<std::mutex> lk(qwen4_mrope_mock::g_mock.mtx);
        EXPECT_EQ(qwen4_mrope_mock::g_mock.fm_recover_calls, 1);
    }

    // Explicit CANN_LM_RELEASE_IDLE_FM=0 disables FM release cleanly.
    ::setenv("CANN_LM_RELEASE_IDLE_FM", "0", 1);
    EXPECT_FALSE(ModelExecutor::ReleaseIdleFeatureMapEnabled());
    EXPECT_FALSE(exec.ReleaseFeatureMap());
    EXPECT_FALSE(exec.IsFeatureMapReleased());
    ::unsetenv("CANN_LM_RELEASE_IDLE_FM");
    EXPECT_TRUE(ModelExecutor::ReleaseIdleFeatureMapEnabled());
}

} // namespace
} // namespace cann_local_lm::engine
