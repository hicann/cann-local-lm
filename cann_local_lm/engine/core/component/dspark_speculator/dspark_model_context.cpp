// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/dspark_speculator/dspark_speculator.h"

#include "core/component/dfx_collector/dfx_collector.h"
#include "infra/log.h"
#include "securec.h"
#include "tensor/nd_tensor_buffer.h"
#include "utils/data_type_utils.h"
#include "utils/perf_timer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>

namespace cann_local_lm::engine {
namespace {

std::string ResolvePath(const std::string& p, const std::string& base_dir)
{
    if (p.empty() || base_dir.empty()) {
        return p;
    }
    std::filesystem::path fp(p);
    if (fp.is_absolute()) {
        return p;
    }
    return (std::filesystem::path(base_dir) / fp).lexically_normal().string();
}

int ParseTapIndex(const std::string& name)
{
    constexpr const char* TAP_PREFIX = "tap_";
    constexpr std::size_t TAP_PREFIX_LEN = 4;
    if (name.size() <= TAP_PREFIX_LEN || name.compare(0, TAP_PREFIX_LEN, TAP_PREFIX) != 0) {
        return -1;
    }
    for (std::size_t i = TAP_PREFIX_LEN; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return -1;
        }
    }
    return std::atoi(name.c_str() + TAP_PREFIX_LEN);
}

} // namespace

namespace {

void ReadJsonInt(const nlohmann::json& obj, const char* key, int* dst)
{
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number_integer()) {
        *dst = it->get<int>();
    }
}

void ReadJsonPath(const nlohmann::json& obj, const char* key, const std::string& base_dir, std::string* dst)
{
    auto it = obj.find(key);
    if (it != obj.end() && it->is_string() && dst->empty()) {
        const std::string val = it->get<std::string>();
        if (!val.empty()) {
            *dst = ResolvePath(val, base_dir);
        }
    }
}

void ParseJsonVerifyLength(const nlohmann::json& obj, DSparkConfig* out)
{
    if (const auto it = obj.find("spec_pad"); it != obj.end() && it->is_number_integer()) {
        out->verify_len = it->get<int>();
    } else if (const auto verify = obj.find("verify_len"); verify != obj.end() && verify->is_number_integer()) {
        out->verify_len = verify->get<int>();
    } else if (const auto block = obj.find("block_size"); block != obj.end() && block->is_number_integer()) {
        const auto length = block->get<int64_t>();
        if (length > 0 && length < std::numeric_limits<int>::max()) {
            out->verify_len = static_cast<int>(length) + 1;
        }
    }
}

void ParseJsonTreeFields(const nlohmann::json& obj, DSparkConfig* out)
{
    ReadJsonInt(obj, "draft_len", &out->draft_len);
    ReadJsonInt(obj, "draft_pad", &out->draft_len);
    if (auto it = obj.find("spec_tree"); it != obj.end() && it->is_boolean()) {
        out->spec_tree = it->get<bool>();
        out->has_spec_tree = true;
    }
    if (auto it = obj.find("auto_wide_tree"); it != obj.end() && it->is_boolean()) {
        out->auto_wide_tree = it->get<bool>();
    }
    if (auto it = obj.find("kv_delta_seq_scratch"); it != obj.end() && it->is_boolean()) {
        out->kv_delta_seq_scratch = it->get<bool>();
    }
    if (auto it = obj.find("tree_margin_threshold"); it != obj.end() && it->is_number()) {
        out->tree_margin_threshold = it->get<float>();
    }
}

Status ParseJsonVerifyAndPolicy(const nlohmann::json& obj, DSparkConfig* out)
{
    if (const auto it = obj.find("enabled"); it != obj.end() && it->is_boolean()) {
        out->enabled = it->get<bool>();
    }
    ParseJsonVerifyLength(obj, out);
    if (auto it = obj.find("spec_max_prompt"); it != obj.end() && it->is_number_integer()) {
        out->spec_max_prompt = it->get<int>();
        out->has_spec_max_prompt = true;
    }
    if (auto it = obj.find("ngram_n"); it != obj.end() && it->is_number_integer()) {
        out->ngram_n = it->get<int>();
        out->has_ngram_n = true;
    }
    ReadJsonInt(obj, "draft_tail_window", &out->draft_tail_window);
    ReadJsonInt(obj, "draft_tail_min_prompt", &out->draft_tail_min_prompt);
    ParseJsonTreeFields(obj, out);
    for (const auto& option : {std::pair<const char*, bool*>{"auto_draft_tail", &out->auto_draft_tail},
                               {"early_verify_exit", &out->early_verify_exit}}) {
        if (auto it = obj.find(option.first); it != obj.end()) {
            if (!it->is_boolean()) {
                return Status::INVALID_ARGUMENT;
            }
            *option.second = it->get<bool>();
            if (std::string(option.first) == "auto_draft_tail") {
                out->has_auto_draft_tail = true;
            } else {
                out->has_early_verify_exit = true;
            }
        }
    }
    if (auto it = obj.find("adaptive_spec"); it != obj.end() && it->is_boolean()) {
        out->adaptive_spec = it->get<bool>();
        out->has_adaptive_spec = true;
    }
    if (auto it = obj.find("adaptive_min_commit"); it != obj.end() && it->is_number()) {
        out->adaptive_min_commit = it->get<double>();
        out->has_adaptive_min_commit = true;
    }
    return Status::SUCCESS;
}

Status ParseJsonMarkovAndTaps(const nlohmann::json& obj, DSparkConfig* out)
{
    if (!ReadMarkovMode(obj, out->markov_mode)) {
        return Status::INVALID_ARGUMENT;
    }
    ReadJsonInt(obj, "markov_rank", &out->markov_rank);
    ReadJsonInt(obj, "markov_threads", &out->markov_threads);
    for (const auto& option : {std::pair<const char*, bool*>{"markov_lock_pages", &out->markov_lock_pages},
                               {"markov_lock_weights", &out->markov_lock_weights}}) {
        if (auto flag = obj.find(option.first); flag != obj.end()) {
            if (!flag->is_boolean()) {
                return Status::INVALID_ARGUMENT;
            }
            *option.second = flag->get<bool>();
        }
    }
    if (auto flag = obj.find("markov_file_mmap"); flag != obj.end() && flag->is_boolean()) {
        out->markov_file_mmap = flag->get<bool>();
    }
    if (auto it = obj.find("mask_token_id"); it != obj.end()) {
        if (!it->is_number_integer() || (it->is_number_unsigned() && it->get<uint64_t>() > INT32_MAX) ||
            it->get<int64_t>() < 0 || it->get<int64_t>() > INT32_MAX) {
            return Status::INVALID_ARGUMENT;
        }
        out->mask_token_id = it->get<int32_t>();
    }
    if (auto it = obj.find("tap_layers"); it != obj.end() && it->is_array() && out->tap_layers.empty()) {
        for (const auto& elem : *it) {
            if (elem.is_number_integer()) {
                out->tap_layers.push_back(elem.get<int>());
            }
        }
    }
    return Status::SUCCESS;
}

Status ParseJsonObject(const nlohmann::json& obj, const std::string& base_dir, DSparkConfig* out)
{
    if (const Status st = ParseJsonVerifyAndPolicy(obj, out); !st.ok()) {
        return st;
    }
    if (const Status st = ParseJsonMarkovAndTaps(obj, out); !st.ok()) {
        return st;
    }
    if (out->verify_omc.path.empty() && out->verify_omc.data.data == nullptr) {
        ReadJsonPath(obj, "verify_omc", base_dir, &out->verify_omc.path);
    }
    ReadJsonPath(obj, "verify_weight", base_dir, &out->verify_weight);
    ReadJsonPath(obj, "draft_omc", base_dir, &out->draft_omc);
    ReadJsonPath(obj, "draft_weight", base_dir, &out->draft_weight);
    ReadJsonPath(obj, "context_omc", base_dir, &out->context_omc);
    ReadJsonPath(obj, "context_weight", base_dir, &out->context_weight);
    ReadJsonPath(obj, "context_prefill_omc", base_dir, &out->context_prefill_omc);
    ReadJsonPath(obj, "markov_w1", base_dir, &out->markov_w1_path);
    ReadJsonPath(obj, "markov_w2", base_dir, &out->markov_w2_path);
    return Status::SUCCESS;
}

} // namespace

Status DSparkConfig::ParseJson(const std::string& json_text, const std::string& base_dir, DSparkConfig* out)
{
    if (!out) {
        return Status::INVALID_ARGUMENT;
    }
    nlohmann::json doc;
    try {
        doc = nlohmann::json::parse(json_text);
    } catch (const std::exception& e) {
        CANN_LLM_LOGE("dspark.config: json parse failed: %s", e.what());
        return Status::INVALID_ARGUMENT;
    }
    if (!doc.is_object()) {
        return Status::INVALID_ARGUMENT;
    }
    if (auto cfg_it = doc.find("config"); cfg_it != doc.end() && cfg_it->is_object()) {
        if (const Status status = ParseJsonObject(*cfg_it, base_dir, out); !status.ok()) {
            return status;
        }
    }
    return ParseJsonObject(doc, base_dir, out);
}

Status DSparkConfig::LoadFromJsonFile(const std::string& path, DSparkConfig* out)
{
    if (path.empty() || !out) {
        return Status::INVALID_ARGUMENT;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        CANN_LLM_LOGE("dspark.config: cannot open '%s'", path.c_str());
        return Status::NOT_FOUND;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const std::string base_dir = std::filesystem::path(path).parent_path().string();
    return ParseJson(content, base_dir, out);
}

namespace {

struct KvDeltaExplicitFlags {
    bool spec_max_prompt = false;
    bool ngram_n = false;
    bool adaptive_spec = false;
    bool adaptive_min_commit = false;
};

void ReadEnvNonNegativeInt(const char* name, int* dst, bool* explicit_flag)
{
    const char* env_val = std::getenv(name);
    if (!env_val || env_val[0] == '\0') {
        return;
    }
    const int v = std::atoi(env_val);
    if (v >= 0) {
        *dst = v;
        if (explicit_flag != nullptr) {
            *explicit_flag = true;
        }
    }
}

void ReadEnvPositiveInt(const char* name, int* dst, bool override_config)
{
    if (*dst > 0 && !override_config) {
        return;
    }
    const char* env_val = std::getenv(name);
    if (!env_val || env_val[0] == '\0') {
        return;
    }
    const int v = std::atoi(env_val);
    if (v > 0) {
        *dst = v;
    }
}

void ApplyTreeEnvOverrides(DSparkConfig* cfg)
{
    if (const char* env_st = std::getenv("CANN_LM_SPEC_TREE"); env_st && env_st[0] != '\0') {
        cfg->spec_tree = (std::atoi(env_st) != 0);
        cfg->has_spec_tree = true;
    }
    if (const char* env_wt = std::getenv("CANN_LM_WIDE_TREE"); env_wt && env_wt[0] != '\0') {
        cfg->auto_wide_tree = (std::atoi(env_wt) != 0);
    }
    if (const char* env_seq = std::getenv("CANN_LM_KV_DELTA_SEQ_SCRATCH"); env_seq && env_seq[0] != '\0') {
        cfg->kv_delta_seq_scratch = (std::atoi(env_seq) != 0);
    }
    if (const char* env_tm = std::getenv("CANN_LM_TREE_MARGIN"); env_tm && env_tm[0] != '\0') {
        const float v = std::strtof(env_tm, nullptr);
        if (v > 0.0f && v <= 32.0f) {
            cfg->tree_margin_threshold = v;
        }
    }
}

void ApplySpecEnvOverrides(DSparkConfig* cfg, DSparkSpeculator::KvDeltaExplicitFlags* flags, bool kv_delta)
{
    ReadEnvNonNegativeInt("CANN_LM_SPEC_MAX_PROMPT", &cfg->spec_max_prompt, &flags->spec_max_prompt);
    ReadEnvNonNegativeInt("CANN_LM_NGRAM_N", &cfg->ngram_n, &flags->ngram_n);
    ReadEnvPositiveInt("CANN_LM_DRAFT_TAIL_WINDOW", &cfg->draft_tail_window, kv_delta);
    ReadEnvPositiveInt("CANN_LM_DRAFT_TAIL_MIN_PROMPT", &cfg->draft_tail_min_prompt, kv_delta);
    if (kv_delta) {
        ApplyTreeEnvOverrides(cfg);
        if (cfg->auto_draft_tail) {
            constexpr int DEFAULT_DRAFT_TAIL_WINDOW = 1280;
            constexpr int DEFAULT_DRAFT_TAIL_MIN_PROMPT = 1024;
            if (cfg->draft_tail_window <= 0) {
                cfg->draft_tail_window = DEFAULT_DRAFT_TAIL_WINDOW;
            }
            if (cfg->draft_tail_min_prompt <= 0) {
                cfg->draft_tail_min_prompt = DEFAULT_DRAFT_TAIL_MIN_PROMPT;
            }
        }
    }
    if (const char* env_as = std::getenv("CANN_LM_ADAPTIVE_SPEC"); env_as && env_as[0] != '\0') {
        cfg->adaptive_spec = (std::atoi(env_as) != 0);
        flags->adaptive_spec = true;
    }
    if (const char* env_amc = std::getenv("CANN_LM_ADAPTIVE_MIN_COMMIT"); env_amc && env_amc[0] != '\0') {
        const double v = std::strtod(env_amc, nullptr);
        if (v > 0.0 && v <= static_cast<double>(DSPARK_MAX_VERIFY_LEN)) {
            cfg->adaptive_min_commit = v;
            flags->adaptive_min_commit = true;
        }
    }
}

Status ValidateAndNormalizeInitConfig(DSparkConfig* cfg, const ModelConfig& target_cfg)
{
    if (!cfg->draft_omc.empty() &&
        (cfg->mask_token_id < 0 || target_cfg.vocab_size <= 0 ||
         static_cast<std::size_t>(cfg->mask_token_id) >= static_cast<std::size_t>(target_cfg.vocab_size))) {
        CANN_LLM_LOGE("dspark.init: neural draft requires explicit mask_token_id within vocabulary");
        return Status::INVALID_ARGUMENT;
    }
    if (cfg->verify_len < 2 || cfg->verify_len > DSPARK_MAX_VERIFY_LEN) {
        CANN_LLM_LOGE("dspark.init: invalid verify_len=%d (expect 2..%d)", cfg->verify_len, DSPARK_MAX_VERIFY_LEN);
        return Status::INVALID_ARGUMENT;
    }
    if (!ValidMarkovMode(cfg->markov_mode, cfg->markov_rank, cfg->markov_threads)) {
        CANN_LLM_LOGE("dspark.init: incompatible Markov mode, rank or thread count");
        return Status::INVALID_ARGUMENT;
    }
    if (!cfg->draft_omc.empty()) {
        const auto profile = target_cfg.graph_execution.profiles.find("draft");
        if (profile == target_cfg.graph_execution.profiles.end() || !profile->second.draft_layout.configured ||
            static_cast<std::size_t>(profile->second.draft_layout.padding_token_id) >= target_cfg.vocab_size) {
            return Status::INVALID_ARGUMENT;
        }
    }
    return Status::SUCCESS;
}

} // namespace

Status DSparkSpeculator::InitAuxiliaryModels()
{
    if (!cfg_.markov_w1_path.empty() && !cfg_.markov_w2_path.empty() && target_cfg_.vocab_size > 0) {
        if (const Status mst = LoadMarkovWeights(cfg_.markov_w1_path, cfg_.markov_w2_path, target_cfg_.vocab_size);
            !mst.ok()) {
            Shutdown();
            return mst;
        }
    }
    if (!cfg_.draft_omc.empty()) {
        if (const Status dst = InitDraftExecutor(target_cfg_); !dst.ok()) {
            Shutdown();
            return dst;
        }
    }
    if (!cfg_.context_omc.empty()) {
        if (const Status cst = InitContextExecutor(target_cfg_); !cst.ok()) {
            Shutdown();
            return cst;
        }
        InitPrefillContextExecutor(target_cfg_);
    }
    return Status::SUCCESS;
}

Status DSparkSpeculator::Initialize(const DSparkConfig& cfg, const ModelConfig& target_cfg)
{
    Shutdown();
    cfg_ = cfg;
    target_cfg_ = target_cfg;
    prof_enabled_ = (std::getenv("CANN_LM_SPEC_PROF") != nullptr);
    prof_stats_ = DSparkProfileStats{};

    if (!cfg_.config_json_path.empty()) {
        if (const Status jst = DSparkConfig::LoadFromJsonFile(cfg_.config_json_path, &cfg_); !jst.ok()) {
            return jst;
        }
    }
    if (!cfg_.enabled) {
        return Status::SUCCESS;
    }
    if (const Status vst = ValidateAndNormalizeInitConfig(&cfg_, target_cfg_); !vst.ok()) {
        return vst;
    }
    draft_seq_len_ = (cfg_.draft_len >= 2) ? std::min(cfg_.draft_len, cfg_.verify_len) :
                                             std::min(cfg_.verify_len, DSPARK_DEFAULT_VERIFY_LEN);
    context_seq_len_ = std::min(cfg_.verify_len, DSPARK_DEFAULT_VERIFY_LEN);
    draft_kv_cap_ = target_cfg_.kv_cache_max_len;
    warned_tree_fallback_ = false;

    KvDeltaExplicitFlags flags{cfg_.has_spec_max_prompt || cfg_.spec_max_prompt != 0,
                               cfg_.has_ngram_n || cfg_.ngram_n != 0, cfg_.has_adaptive_spec || cfg_.adaptive_spec,
                               cfg_.has_adaptive_min_commit};
    const bool kv_delta = HasKvDeltaProfile(target_cfg_.graph_execution);
    ApplySpecEnvOverrides(&cfg_, &flags, kv_delta);
    if (const Status aux_st = InitAuxiliaryModels(); !aux_st.ok()) {
        return aux_st;
    }
    if (!cfg_.has_spec_tree && cfg_.auto_wide_tree && cfg_.verify_len > draft_seq_len_) {
        cfg_.spec_tree = true;
    }

    CANN_LLM_LOGI("dspark.init: enabled verify_len=%d draft_seq=%d tree=%d context=%d prefill_ctx=%d markov=%d "
                  "ngram_n=%d spec_max_prompt=%d adaptive=%d min_commit=%.2f taps=%zu",
                  cfg_.verify_len, draft_seq_len_, cfg_.spec_tree ? 1 : 0, HasContextModel() ? 1 : 0,
                  prefill_ctx_exec_ ? prefill_ctx_seq_len_ : 0, HasMarkovWeights() ? 1 : 0, cfg_.ngram_n,
                  cfg_.spec_max_prompt, cfg_.adaptive_spec ? 1 : 0, cfg_.adaptive_min_commit, cfg_.tap_layers.size());
    return Status::SUCCESS;
}

void DSparkSpeculator::SyncVerifyLen(int actual_verify_len) noexcept
{
    if (actual_verify_len < 2 || actual_verify_len > DSPARK_MAX_VERIFY_LEN) {
        return;
    }
    cfg_.verify_len = actual_verify_len;
    if (!draft_exec_) {
        draft_seq_len_ = (cfg_.draft_len >= 2) ? std::min(cfg_.draft_len, cfg_.verify_len) :
                                                 std::min(cfg_.verify_len, DSPARK_DEFAULT_VERIFY_LEN);
    }
    if (!cfg_.has_spec_tree && cfg_.auto_wide_tree && cfg_.verify_len > draft_seq_len_) {
        cfg_.spec_tree = true;
    }
}

bool DSparkSpeculator::CanUseTreeWithExecutor(const ModelExecutor& verify_exec) noexcept
{
    if (!cfg_.spec_tree) {
        return false;
    }
    const bool has_decoupled_kvpos = (verify_exec.InputNameIndex().count("new_kv_cache_pos") > 0);
    if (!verify_exec.HasKvDeltaOutputs() || has_decoupled_kvpos || cfg_.kv_delta_seq_scratch) {
        return true;
    }
    if (!warned_tree_fallback_) {
        warned_tree_fallback_ = true;
        CANN_LLM_LOGW("dspark.tree: 3-input KV-delta verify.omc lacks new_kv_cache_pos and "
                      "CANN_LM_KV_DELTA_SEQ_SCRATCH!=1; falling back to linear chain to preserve BYTE_EXACT parity");
    }
    return false;
}

namespace {

std::vector<std::size_t> MatchConfiguredTapLayers(const std::map<int, std::size_t>& tap_by_id,
                                                  const std::vector<int>& tap_layers)
{
    std::vector<std::size_t> by_layer;
    by_layer.reserve(tap_layers.size());
    bool all_found = true;
    for (int layer : tap_layers) {
        auto it = tap_by_id.find(layer);
        if (it == tap_by_id.end()) {
            all_found = false;
            break;
        }
        by_layer.push_back(it->second);
    }
    if (all_found) {
        return by_layer;
    }
    std::vector<std::size_t> contiguous;
    contiguous.reserve(tap_layers.size());
    for (int k = 0; k < static_cast<int>(tap_layers.size()); ++k) {
        auto it = tap_by_id.find(k);
        if (it == tap_by_id.end()) {
            return {};
        }
        contiguous.push_back(it->second);
    }
    return contiguous;
}

struct TapCopyLayout {
    std::size_t k = 0;
    std::size_t num_taps = 0;
    std::size_t row_offset = 0;
    std::size_t num_rows = 0;
    std::size_t hidden = 0;
};

Status CopyTapTensorToFp16(ITensorBuffer& t, const TapCopyLayout& layout, std::vector<uint16_t>* out_taps)
{
    const DataType dt = t.GetTensorDesc().dataType;
    if (dt == DataType::FLOAT16) {
        const std::size_t need = (layout.row_offset + layout.num_rows) * layout.hidden * sizeof(uint16_t);
        if (t.GetSize() < need) {
            return Status::INVALID_ARGUMENT;
        }
        const auto* src = static_cast<const uint16_t*>(t.GetData());
        const std::size_t row_bytes = layout.hidden * sizeof(uint16_t);
        for (std::size_t r = 0; r < layout.num_rows; ++r) {
            uint16_t* dst = out_taps->data() + (r * layout.num_taps + layout.k) * layout.hidden;
            static_cast<void>(memcpy_s(dst, row_bytes, src + (layout.row_offset + r) * layout.hidden, row_bytes));
        }
        return Status::SUCCESS;
    }
    if (dt == DataType::FLOAT32) {
        const std::size_t need = (layout.row_offset + layout.num_rows) * layout.hidden * sizeof(float);
        if (t.GetSize() < need) {
            return Status::INVALID_ARGUMENT;
        }
        const auto* src = static_cast<const float*>(t.GetData());
        for (std::size_t r = 0; r < layout.num_rows; ++r) {
            uint16_t* dst = out_taps->data() + (r * layout.num_taps + layout.k) * layout.hidden;
            const float* srow = src + (layout.row_offset + r) * layout.hidden;
            for (std::size_t h = 0; h < layout.hidden; ++h) {
                dst[h] = FloatToHalfBits(srow[h]);
            }
        }
        return Status::SUCCESS;
    }
    return Status::INVALID_ARGUMENT;
}

} // namespace

std::vector<std::size_t> DSparkSpeculator::DetectTapOutputs(const std::vector<hiai::NDTensorDesc>& out_descs,
                                                            const std::vector<int>& tap_layers, int expected_taps)
{
    std::map<int, std::size_t> tap_by_id;
    for (std::size_t i = 0; i < out_descs.size(); ++i) {
        const int idx = ParseTapIndex(out_descs[i].tensorName);
        if (idx >= 0) {
            tap_by_id[idx] = i;
        }
    }
    if (tap_by_id.empty()) {
        return {};
    }
    if (!tap_layers.empty()) {
        return MatchConfiguredTapLayers(tap_by_id, tap_layers);
    }
    std::vector<std::size_t> ordered;
    ordered.reserve(tap_by_id.size());
    for (const auto& kv : tap_by_id) {
        ordered.push_back(kv.second);
    }
    if (expected_taps > 0) {
        if (static_cast<int>(ordered.size()) < expected_taps) {
            return {};
        }
        ordered.resize(static_cast<std::size_t>(expected_taps));
    }
    return ordered;
}

Status DSparkSpeculator::ExtractTapsFp16(const ModelExecutor& exec, const std::vector<std::size_t>& tap_indices,
                                         const TapExtractRange& range, std::vector<uint16_t>* out_taps)
{
    std::size_t row_offset = range.row_offset;
    const std::size_t num_rows = range.num_rows;
    const int hidden_size = range.hidden_size;
    if (!out_taps || tap_indices.empty() || num_rows == 0 || hidden_size <= 0) {
        return Status::INVALID_ARGUMENT;
    }
    const auto& outputs = exec.OutputTensors();
    const std::size_t num_taps = tap_indices.size();
    const std::size_t hidden = static_cast<std::size_t>(hidden_size);
    out_taps->assign(num_rows * num_taps * hidden, 0);

    ModelConfig config;
    if (!exec.GetConfig(&config).ok()) {
        return Status::INVALID_STATE;
    }
    const auto profile = config.graph_execution.profiles.find(config.graph_role);
    const bool trailing_taps = profile != config.graph_execution.profiles.end() && profile->second.trailing_taps;
    for (std::size_t k = 0; k < num_taps; ++k) {
        const std::size_t idx = tap_indices[k];
        if (idx >= outputs.size() || !outputs[idx] || !outputs[idx]->GetData()) {
            return Status::INVALID_STATE;
        }
        const auto& t = outputs[idx];
        if (trailing_taps) {
            const std::size_t rows = t->GetSize() / (hidden * sizeof(uint16_t));
            if (num_rows > rows) {
                return Status::INVALID_ARGUMENT;
            }
            row_offset = rows - num_rows;
        }
        const Status st = CopyTapTensorToFp16(*t, {k, num_taps, row_offset, num_rows, hidden}, out_taps);
        if (!st.ok()) {
            return st;
        }
    }
    return Status::SUCCESS;
}

Status DSparkSpeculator::InitDraftExecutor(const ModelConfig& target_cfg)
{
    auto exec = std::make_unique<ModelExecutor>(nullptr, nullptr, std::make_shared<DfxCollector>(DfxConfig{}, nullptr));
    ArtifactSource src;
    src.path = cfg_.draft_omc;
    exec->SetAllowStandaloneKv(true);
    auto graph_config = target_cfg;
    graph_config.graph_role = "draft";
    const int load_seq = HasKvDeltaProfile(target_cfg.graph_execution) ? 0 : draft_seq_len_;
    Status st = exec->Load(src, cfg_.draft_weight, graph_config, load_seq, 0);
    if (!st.ok()) {
        return st;
    }
    const auto& in_descs = exec->InputDescs();
    int resolved_cap = 0;
    for (std::size_t i = 0; i < in_descs.size(); ++i) {
        const std::string& name = in_descs[i].tensorName;
        bool is_val = false;
        if (ParseKvInputLayer(name, &is_val) >= 0) {
            draft_kv_inputs_.push_back(i);
            if (resolved_cap <= 0 && in_descs[i].dims.size() >= 4 && in_descs[i].dims[2] > 0) {
                resolved_cap = in_descs[i].dims[2];
            }
        }
    }
    draft_kv_cap_ = (resolved_cap > 0) ? resolved_cap : target_cfg.kv_cache_max_len;
    const auto position = exec->InputNameIndex().find("position_ids");
    if (position == exec->InputNameIndex().end() || position->second >= in_descs.size()) {
        return Status::INVALID_ARGUMENT;
    }
    const auto rows = InterfaceElements(in_descs[position->second].dims);
    if (rows == 0 || rows > INT32_MAX) {
        return Status::INVALID_ARGUMENT;
    }
    draft_seq_len_ = static_cast<int>(rows);
    DraftLayout eff_layout;
    DraftRows plan;
    if (!ResolveEffectiveDraftLayout(exec.get(), &eff_layout) ||
        !ResolveDraftRows(eff_layout, draft_seq_len_, DraftCount(), plan)) {
        return Status::INVALID_ARGUMENT;
    }
    draft_exec_ = std::move(exec);
    return Status::SUCCESS;
}

Status DSparkSpeculator::InitContextExecutor(const ModelConfig& target_cfg)
{
    auto exec = std::make_unique<ModelExecutor>(nullptr, nullptr, std::make_shared<DfxCollector>(DfxConfig{}, nullptr));
    ArtifactSource src;
    src.path = cfg_.context_omc;
    exec->SetAllowStandaloneKv(true);
    auto graph_config = target_cfg;
    graph_config.graph_role = "context";
    Status st = exec->Load(src, cfg_.context_weight, graph_config, /*seq_len=*/0, 0);
    if (!st.ok()) {
        return st;
    }
    const auto& names = exec->InputNameIndex();
    const auto position = names.find("position_ids");
    const auto taps = names.find("context_taps");
    if (target_cfg.graph_execution.profiles.count("context") == 0 || position == names.end() || taps == names.end() ||
        exec->OutputTensorCount() == 0) {
        static_cast<void>(exec->Unload());
        return Status::INVALID_ARGUMENT;
    }
    const auto& pos = exec->InputTensors()[position->second];
    if (pos && pos->GetTensorDesc().dataType == DataType::INT32 && pos->GetSize() >= 2 * sizeof(int32_t)) {
        context_seq_len_ = pos->GetSize() / sizeof(int32_t);
    }
    context_exec_ = std::move(exec);
    return Status::SUCCESS;
}

void DSparkSpeculator::InitPrefillContextExecutor(const ModelConfig& target_cfg)
{
    if (cfg_.context_prefill_omc.empty()) {
        return;
    }
    if (target_cfg.graph_execution.profiles.count("context_prefill") == 0) {
        CANN_LLM_LOGW("dspark.init: context_prefill graph supplied without a profile, ignoring it");
        return;
    }
    auto exec = std::make_unique<ModelExecutor>(nullptr, nullptr, std::make_shared<DfxCollector>(DfxConfig{}, nullptr));
    ArtifactSource src;
    src.path = cfg_.context_prefill_omc;
    exec->SetAllowStandaloneKv(true);
    auto graph_config = target_cfg;
    graph_config.graph_role = "context_prefill";
    if (!exec->Load(src, cfg_.context_weight, graph_config, /*seq_len=*/0, 0).ok()) {
        CANN_LLM_LOGW("dspark.init: optional context prefill graph '%s' failed to load, falling back to S=%d context",
                      cfg_.context_prefill_omc.c_str(), context_seq_len_);
        return;
    }
    const auto& names = exec->InputNameIndex();
    const auto position = names.find("position_ids");
    const auto taps = names.find("context_taps");
    if (position == names.end() || taps == names.end()) {
        return;
    }
    const auto rows = exec->InputTensors()[position->second]->GetSize() / sizeof(int32_t);
    const std::size_t expected_bytes = rows * cfg_.tap_layers.size() *
                                       static_cast<std::size_t>(target_cfg.hidden_size) * sizeof(uint16_t);
    if (rows > static_cast<size_t>(context_seq_len_) &&
        exec->InputTensors()[taps->second]->GetSize() == expected_bytes) {
        prefill_ctx_seq_len_ = rows;
        prefill_ctx_exec_ = std::move(exec);
    }
}

namespace {

struct ContextKvCopy {
    int destination_offset;
    int write_rows;
    int batch_rows;
};

bool IsCompatibleContextKv(const hiai::NDTensorDesc& source, const hiai::NDTensorDesc& target,
                           const ContextKvCopy& copy)
{
    if (source.dims.size() != 4 || target.dims.size() != 4 || source.dataType != target.dataType) {
        return false;
    }
    if (source.dataType != DataType::FLOAT16 && source.dataType != DataType::FLOAT32) {
        return false;
    }
    const auto& s = source.dims;
    const auto& d = target.dims;
    return s[0] == 1 && d[0] == 1 && s[1] > 0 && s[1] == d[1] && s[3] > 0 && s[3] == d[3] &&
           copy.destination_offset >= 0 && copy.write_rows > 0 && copy.batch_rows >= copy.write_rows &&
           s[2] >= copy.batch_rows && d[2] >= copy.write_rows && copy.destination_offset <= d[2] - copy.write_rows;
}

bool ContextKvFits(const ITensorBuffer& tensor, std::size_t element_bytes)
{
    const auto elements = InterfaceElements(tensor.GetTensorDesc().dims);
    return elements != 0 && elements <= tensor.GetSize() / element_bytes;
}

#if defined(__aarch64__)
std::size_t ReadDraftCacheLineSize() noexcept
{
    std::uint64_t ctr = 0;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    const std::size_t dmin_log2 = static_cast<std::size_t>((ctr >> 16) & 0xFU);
    return dmin_log2 < 16 ? (static_cast<std::size_t>(4) << dmin_log2) : 64;
}

void CleanDraftCpuCacheRange(const void* ptr, std::size_t bytes, std::size_t line_size) noexcept
{
    if (!ptr || bytes == 0) {
        return;
    }
    // reinterpret_cast: raw buffer/ABI pointer conversion
    const std::uintptr_t start = reinterpret_cast<std::uintptr_t>(ptr) & ~(line_size - 1);
    // reinterpret_cast: raw buffer/ABI pointer conversion
    const std::uintptr_t end = reinterpret_cast<std::uintptr_t>(ptr) + bytes;
    for (std::uintptr_t cur = start; cur < end; cur += line_size) {
        __asm__ volatile("dc cvac, %0" : : "r"(cur) : "memory");
    }
}
#endif

void ResetResidentDraftKvStatus(const std::vector<std::shared_ptr<ITensorBuffer>>& draft_in,
                                const std::vector<std::size_t>& draft_kv_inputs)
{
    for (std::size_t r_idx : draft_kv_inputs) {
        if (r_idx < draft_in.size() && draft_in[r_idx] && draft_in[r_idx]->GetCacheStatus() == 2) {
            draft_in[r_idx]->SetCacheStatus(0);
        }
    }
}

struct ContextKvCacheSync {
    bool kv_delta_mode = false;
    std::size_t cache_line = 64U;
    bool* cleaned_any = nullptr;
};

Status CopyContextKvRows(ITensorBuffer& source, ITensorBuffer& target, const ContextKvCopy& copy,
                         const ContextKvCacheSync& sync)
{
    const auto& sd = source.GetTensorDesc();
    const auto& dd = target.GetTensorDesc();
    if (!IsCompatibleContextKv(sd, dd, copy)) {
        return Status::INVALID_ARGUMENT;
    }
    const auto element_bytes = DataTypeElemSize(dd.dataType);
    if (!ContextKvFits(source, element_bytes) || !ContextKvFits(target, element_bytes)) {
        return Status::INVALID_ARGUMENT;
    }
    const auto* src = static_cast<const uint8_t*>(source.GetData());
    auto* dst = static_cast<uint8_t*>(target.GetData());
    if (src == nullptr || dst == nullptr) {
        return Status::INVALID_STATE;
    }
    const bool clean_cache = sync.kv_delta_mode && (target.GetCacheStatus() == 2);
    if (!sync.kv_delta_mode && target.GetCacheStatus() == 2) {
        target.SetCacheStatus(0);
    }
    const auto head_count = static_cast<std::size_t>(dd.dims[1]);
    const auto row_bytes = static_cast<std::size_t>(dd.dims[3]) * element_bytes;
    const auto span_bytes = static_cast<std::size_t>(copy.write_rows) * row_bytes;
    for (std::size_t head = 0; head < head_count; ++head) {
        const auto src_offset = head * static_cast<std::size_t>(sd.dims[2]) * row_bytes;
        const auto dst_row = head * static_cast<std::size_t>(dd.dims[2]) + copy.destination_offset;
        const auto dst_offset = dst_row * row_bytes;
        if (memcpy_s(dst + dst_offset, target.GetSize() - dst_offset, src + src_offset, span_bytes) != EOK) {
            return Status::FAILURE;
        }
#if defined(__aarch64__)
        if (clean_cache) {
            CleanDraftCpuCacheRange(dst + dst_offset, span_bytes, sync.cache_line);
            *sync.cleaned_any = true;
        }
#else
        static_cast<void>(clean_cache);
#endif
    }
    return Status::SUCCESS;
}

std::size_t FindContextKvOutput(const std::vector<hiai::NDTensorDesc>& outputs, const hiai::NDTensorDesc& input,
                                std::set<std::size_t>& matched)
{
    bool target_value = false;
    const int target_layer = ParseKvInputLayer(input.tensorName, &target_value);
    if (target_layer >= 0) {
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            bool source_value = false;
            const int source_layer = ParseKvDeltaOutputLayer(outputs[i].tensorName, &source_value);
            if (source_layer == target_layer && source_value == target_value && matched.insert(i).second) {
                return i;
            }
        }
    }
    return outputs.size();
}

} // namespace

void DSparkSpeculator::PrepareDraftResidentKv()
{
    if (draft_kv_resident_attempted_ || !draft_exec_ || !HasKvDeltaProfile(target_cfg_.graph_execution) ||
        draft_kv_inputs_.empty()) {
        return;
    }
    draft_kv_resident_attempted_ = true;
    const auto& draft_in = draft_exec_->InputTensors();
    for (std::size_t idx : draft_kv_inputs_) {
        if (idx >= draft_in.size() || !draft_in[idx] || draft_in[idx]->GetCacheStatus() == 4) {
            return;
        }
    }
    for (std::size_t idx : draft_kv_inputs_) {
        if (draft_in[idx]->GetCacheStatus() == 2) {
            continue;
        }
        if (hiai::PrepareDeviceResidentKv(draft_in[idx]) != hiai::SUCCESS) {
            ResetResidentDraftKvStatus(draft_in, draft_kv_inputs_);
            return;
        }
    }
}

Status DSparkSpeculator::CopyContextOutputsToDraftKv(const ModelExecutor& exec, int dst_offset, int write_rows,
                                                     int batch_seq)
{
    const auto& outputs = exec.OutputTensors();
    const auto& inputs = draft_exec_->InputTensors();
    const auto& source_descs = exec.OutputDescs();
    const auto& target_descs = draft_exec_->InputDescs();
    ModelConfig context_cfg;
    if (!exec.GetConfig(&context_cfg).ok()) {
        return Status::INVALID_STATE;
    }
    if (context_cfg.graph_execution.profiles.count(context_cfg.graph_role) == 0 ||
        outputs.size() != draft_kv_inputs_.size() || source_descs.size() != outputs.size() ||
        target_descs.size() != inputs.size()) {
        return Status::INVALID_ARGUMENT;
    }
    const bool kv_delta_mode = HasKvDeltaProfile(target_cfg_.graph_execution);
    std::size_t cache_line = 64U;
#if defined(__aarch64__)
    cache_line = ReadDraftCacheLineSize();
#endif
    bool cleaned_any = false;
    std::set<std::size_t> matched;
    for (const auto target : draft_kv_inputs_) {
        if (target >= inputs.size()) {
            return Status::INVALID_ARGUMENT;
        }
        const auto source = FindContextKvOutput(source_descs, target_descs[target], matched);
        if (source == outputs.size()) {
            return Status::INVALID_ARGUMENT;
        }
        if (!outputs[source] || !inputs[target]) {
            return Status::INVALID_STATE;
        }
        const ContextKvCacheSync cache_sync{kv_delta_mode, cache_line, &cleaned_any};
        const auto status = CopyContextKvRows(*outputs[source], *inputs[target], {dst_offset, write_rows, batch_seq},
                                              cache_sync);
        if (!status.ok()) {
            return status;
        }
    }
#if defined(__aarch64__)
    if (cleaned_any) {
        __asm__ volatile("dsb sy" : : : "memory");
    }
#endif
    return Status::SUCCESS;
}

namespace {

struct ContextInputFillParams {
    int dst_offset = 0;
    int num_rows = 0;
    int batch_seq = 0;
    int draft_kv_cap = 0;
    std::size_t row_elems = 0;
    const uint16_t* taps_fp16 = nullptr;
};

Status FillContextGraphInputs(const ModelExecutor& exec, const ContextInputFillParams& p)
{
    const auto& ctx_in = exec.InputTensors();
    const auto& names = exec.InputNameIndex();
    const auto tap_it = names.find("context_taps");
    const auto pos_it = names.find("position_ids");
    ModelConfig config;
    if (!exec.GetConfig(&config).ok()) {
        return Status::INVALID_STATE;
    }
    if (config.graph_execution.profiles.count(config.graph_role) == 0 || tap_it == names.end() ||
        pos_it == names.end()) {
        return Status::INVALID_ARGUMENT;
    }
    if (ctx_in.size() < 2) {
        return Status::INVALID_ARGUMENT;
    }
    const auto& tap = ctx_in[tap_it->second];
    const auto& pos = ctx_in[pos_it->second];
    if (!tap || !pos || !tap->GetData() || !pos->GetData() || tap->GetTensorDesc().dataType != DataType::FLOAT16 ||
        pos->GetTensorDesc().dataType != DataType::INT32 ||
        pos->GetSize() != static_cast<std::size_t>(p.batch_seq) * sizeof(int32_t)) {
        return Status::INVALID_STATE;
    }
    const std::size_t copy_bytes = static_cast<std::size_t>(p.num_rows) * p.row_elems * sizeof(uint16_t);
    if (copy_bytes > tap->GetSize()) {
        return Status::INVALID_ARGUMENT;
    }
    if (memcpy_s(tap->GetData(), tap->GetSize(), p.taps_fp16, copy_bytes) != EOK) {
        return Status::FAILURE;
    }
    if (copy_bytes < tap->GetSize()) {
        const std::size_t rem = tap->GetSize() - copy_bytes;
        if (memset_s(static_cast<uint8_t*>(tap->GetData()) + copy_bytes, rem, 0, rem) != EOK) {
            return Status::FAILURE;
        }
    }
    auto* pos_dst = static_cast<int32_t*>(pos->GetData());
    for (int r = 0; r < p.batch_seq; ++r) {
        pos_dst[r] = std::min(p.draft_kv_cap - 1, p.dst_offset + r);
    }
    return Status::SUCCESS;
}

} // namespace

Status DSparkSpeculator::RunSingleContextSlice(ModelExecutor& exec, int dst_offset, int num_rows, int batch_seq,
                                               const uint16_t* taps_fp16)
{
    const std::size_t row_elems = std::max<std::size_t>(1, cfg_.tap_layers.size()) *
                                  static_cast<std::size_t>(target_cfg_.hidden_size);
    const std::int64_t ctx_t0 = prof_enabled_ ? NowUs() : 0;
    const ContextInputFillParams fill{dst_offset, num_rows, batch_seq, draft_kv_cap_, row_elems, taps_fp16};
    Status st = FillContextGraphInputs(exec, fill);
    if (st.ok()) {
        st = exec.ForwardRaw();
    }
    const int write_rows = std::min(num_rows, std::max(0, draft_kv_cap_ - dst_offset));
    if (st.ok() && write_rows > 0) {
        st = CopyContextOutputsToDraftKv(exec, dst_offset, write_rows, batch_seq);
    }
    if (st.ok() && prof_enabled_) {
        const double elapsed_ms = UsToMs(NowUs() - ctx_t0);
        const bool is_prefill_ctx = (&exec == prefill_ctx_exec_.get()) || (num_rows > context_seq_len_);
        double& bucket = is_prefill_ctx ? prof_stats_.prefill_context_ms : prof_stats_.context_ms;
        bucket += elapsed_ms;
    }
    return st;
}

Status DSparkSpeculator::WriteDraftContextSlice(int dst_offset, int num_rows, const uint16_t* taps_fp16)
{
    if (!context_exec_ || !draft_exec_) {
        return Status::SUCCESS;
    }
    if (num_rows <= 0 || dst_offset < 0 || !taps_fp16 || draft_kv_cap_ <= 0) {
        return Status::INVALID_ARGUMENT;
    }
    if (dst_offset >= draft_kv_cap_) {
        return Status::SUCCESS;
    }

    const bool use_pf = (prefill_ctx_exec_ != nullptr && prefill_ctx_seq_len_ > context_seq_len_ &&
                         num_rows > context_seq_len_ * 2);
    ModelExecutor* exec = use_pf ? prefill_ctx_exec_.get() : context_exec_.get();
    const int batch_seq = use_pf ? prefill_ctx_seq_len_ : context_seq_len_;
    if (num_rows <= batch_seq) {
        return RunSingleContextSlice(*exec, dst_offset, num_rows, batch_seq, taps_fp16);
    }

    const std::size_t row_elems = std::max<std::size_t>(1, cfg_.tap_layers.size()) *
                                  static_cast<std::size_t>(target_cfg_.hidden_size);
    for (int done = 0; done < num_rows; done += batch_seq) {
        const int chunk = std::min(batch_seq, num_rows - done);
        const uint16_t* slice = taps_fp16 + static_cast<std::size_t>(done) * row_elems;
        if (const Status st = WriteDraftContextSlice(dst_offset + done, chunk, slice); !st.ok()) {
            return st;
        }
    }
    return Status::SUCCESS;
}

namespace {

void AdvanceSyncedTargetLen(std::size_t* synced, std::size_t begin, std::size_t end) noexcept
{
    if (begin <= *synced && end > *synced) {
        *synced = end;
    }
}

} // namespace

Status DSparkSpeculator::IngestPrefillTaps(std::size_t chunk_offset, std::size_t num_rows, const uint16_t* taps_fp16,
                                           std::size_t row_elems)
{
    WaitAsyncCpuJob();
    if (!context_exec_ || !draft_exec_ || draft_kv_neural_blocked_) {
        return Status::SUCCESS;
    }
    if (num_rows == 0 || !taps_fp16 || draft_kv_cap_ <= 0) {
        return Status::INVALID_ARGUMENT;
    }
    if (!draft_tail_active_) {
        const Status st = WriteDraftContextSlice(static_cast<int>(chunk_offset), static_cast<int>(num_rows), taps_fp16);
        if (st.ok()) {
            const std::size_t end = std::min(chunk_offset + num_rows, static_cast<std::size_t>(draft_kv_cap_));
            AdvanceSyncedTargetLen(&draft_kv_synced_target_len_, chunk_offset, end);
            draft_kv_len_ = std::max(draft_kv_len_, static_cast<int>(end));
        }
        return st;
    }
    const std::size_t chunk_end = chunk_offset + num_rows;
    const std::size_t sink_end = std::min(chunk_end, static_cast<std::size_t>(draft_sink_len_));
    if (chunk_offset < sink_end) {
        const int dst_off = static_cast<int>(chunk_offset);
        const int cnt = static_cast<int>(sink_end - chunk_offset);
        if (const Status st = WriteDraftContextSlice(dst_off, cnt, taps_fp16); !st.ok()) {
            return st;
        }
        draft_kv_len_ = std::max(draft_kv_len_, dst_off + cnt);
        AdvanceSyncedTargetLen(&draft_kv_synced_target_len_, chunk_offset, sink_end);
    }
    const std::size_t tail_begin = std::max(chunk_offset, static_cast<std::size_t>(draft_tail_start_));
    const int dst_off = draft_sink_len_ + static_cast<int>(tail_begin - static_cast<std::size_t>(draft_tail_start_));
    const int max_cap = (draft_tail_cap_ > 0) ? draft_tail_cap_ : std::max(0, draft_kv_cap_ - draft_seq_len_);
    const int cnt = (tail_begin < chunk_end) ?
                        std::min(static_cast<int>(chunk_end - tail_begin), std::max(0, max_cap - dst_off)) :
                        0;
    if (cnt <= 0) {
        return Status::SUCCESS;
    }
    if (const Status st = WriteDraftContextSlice(dst_off, cnt, taps_fp16 + (tail_begin - chunk_offset) * row_elems);
        !st.ok()) {
        return st;
    }
    draft_kv_len_ = std::max(draft_kv_len_, dst_off + cnt);
    const bool bridges_sink = (tail_begin == static_cast<std::size_t>(draft_tail_start_)) &&
                              (draft_kv_synced_target_len_ >= static_cast<std::size_t>(draft_sink_len_));
    AdvanceSyncedTargetLen(&draft_kv_synced_target_len_, bridges_sink ? draft_kv_synced_target_len_ : tail_begin,
                           tail_begin + static_cast<std::size_t>(cnt));
    return Status::SUCCESS;
}

Status DSparkSpeculator::UpdateDraftContext(int offset, int num_rows, const uint16_t* taps_fp16)
{
    if (!context_exec_ || !draft_exec_ || draft_kv_neural_blocked_) {
        return Status::SUCCESS;
    }
    if (num_rows <= 0 || offset < 0 || !taps_fp16 || draft_kv_cap_ <= 0) {
        return Status::INVALID_ARGUMENT;
    }
    if (draft_tail_active_) {
        const int max_cap = (draft_tail_cap_ > 0) ? draft_tail_cap_ : std::max(0, draft_kv_cap_ - draft_seq_len_);
        if (draft_kv_len_ >= max_cap) {
            return Status::SUCCESS;
        }
        const int dst_off = draft_kv_len_;
        const int write_rows = std::min(num_rows, max_cap - dst_off);
        Status st = WriteDraftContextSlice(dst_off, write_rows, taps_fp16);
        if (st.ok()) {
            draft_kv_len_ += write_rows;
            const std::size_t off = static_cast<std::size_t>(offset);
            const std::size_t written_end = off + static_cast<std::size_t>(write_rows);
            if (off <= draft_kv_synced_target_len_ && written_end > draft_kv_synced_target_len_) {
                draft_kv_synced_target_len_ = written_end;
            }
        }
        return st;
    }
    const Status st = WriteDraftContextSlice(offset, num_rows, taps_fp16);
    if (st.ok()) {
        const std::size_t off = static_cast<std::size_t>(offset);
        const std::size_t written_end = std::min(off + static_cast<std::size_t>(num_rows),
                                                 static_cast<std::size_t>(draft_kv_cap_));
        if (off <= draft_kv_synced_target_len_ && written_end > draft_kv_synced_target_len_) {
            draft_kv_synced_target_len_ = written_end;
        }
        draft_kv_len_ = std::max(draft_kv_len_, static_cast<int>(written_end));
    }
    return st;
}

} // namespace cann_local_lm::engine
