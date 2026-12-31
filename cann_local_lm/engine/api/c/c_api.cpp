// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// ═══════════════════════════════════════════════════════════════════════════
// CANN-LM Engine C API implementation.
//
// Wraps the C++ API (EngineExecutor / Context / RequestHandle) behind
// extern "C" functions with opaque handles. All C++ → C boundary crossings
// are try/catch-guarded; exceptions never propagate across the C ABI.
//
// Memory convention: Result.token_ids and Result.text are malloc'd by the
// library and freed by the caller via CANN_LMEngine_ResultDestroy().
// ═══════════════════════════════════════════════════════════════════════════
#include "api/c/c_api.h"
#include "securec.h"

#include "api/cpp/engine_executor.h"
#include "api/cpp/request_handle.h"
#include "api/cpp/types.h"
#include "core/context.h"
#include "infra/log.h"
#include "infra/status.h"
#ifndef CANN_LM_USE_CANN_ACL
#include "model_manager/general_model_manager/ndk/hiai_ndk/resident_dma.h"
#endif

#include <algorithm>
#include <array>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef CANN_LM_USE_CANN_ACL
// Keep these entry points in a directly linked object. --exclude-libs,ALL
// would localize definitions supplied by the static NDK backend.
#define CANN_DMA_EXPORT __attribute__((visibility("default"), used, retain))

extern "C" CANN_DMA_EXPORT int HIAI_DmaMemory_FlushCacheByFd(int fd) { return hiai::FlushNonResidentTensorCache(fd); }

extern "C" CANN_DMA_EXPORT int HIAI_DmaMemory_InvalidCacheByFd(int fd)
{
    return hiai::InvalidateNonResidentTensorCache(fd);
}

#undef CANN_DMA_EXPORT
#endif

// ────────────────────────── Opaque Handle Definitions ──────────────────────────

struct CANN_LMEngine_Executor {
    std::unique_ptr<cann_local_lm::engine::EngineExecutor> engine_executor;
    std::unordered_map<uint64_t, cann_local_lm::engine::Context> contexts;
};

struct CANN_LMEngine_Request {
    cann_local_lm::engine::RequestHandle handle;
};

// ────────────────────────── Helpers ──────────────────────────

static int status_to_c(cann_local_lm::engine::Status s) { return s.code; }

/// C ABI 异常兜底：记录异常后统一转 FAILURE（异常不跨边界，细节进日志 C11）。
static int log_exception(const char* func, const char* what)
{
    CANN_LLM_LOGE("c_api.exception: %s threw (%s)", func, what);
    return CANN_LM_ENGINE_FAILURE;
}

/// C-07：合并 C 构件 → C++ ModelArtifact（双态字段一一映射；NULL → 空）
static cann_local_lm::engine::ModelArtifact to_cpp_artifact(const CANN_LMEngine_ModelArtifact* a)
{
    cann_local_lm::engine::ModelArtifact art;
    art.prefill_omc.path = a->prefill_omc_path ? a->prefill_omc_path : "";
    art.prefill_omc.data = {a->prefill_omc_buf.data, a->prefill_omc_buf.size};
    art.decode_omc.path = a->decode_omc_path ? a->decode_omc_path : "";
    art.decode_omc.data = {a->decode_omc_buf.data, a->decode_omc_buf.size};
    art.prefill_weight = a->prefill_weight ? a->prefill_weight : "";
    art.decode_weight = a->decode_weight ? a->decode_weight : "";
    art.meta_json.path = a->meta_json_path ? a->meta_json_path : "";
    art.meta_json.data = {a->meta_json_buf.data, a->meta_json_buf.size};
    art.isEnableSharedWeight = a->isEnableSharedWeight;
    return art;
}

static cann_local_lm::engine::EngineOptions to_cpp_options(const CANN_LMEngine_EngineOptions* opts)
{
    cann_local_lm::engine::EngineOptions o;
    if (opts) {
        o.default_chunk_size = opts->default_chunk_size;
        o.max_concurrent_prefill = opts->max_concurrent_prefill;
        o.max_batch_size_override = opts->max_batch_size_override;
        o.tokenizer_type = opts->tokenizer_type ? opts->tokenizer_type : "";
        o.tokenizer_path = opts->tokenizer_path ? opts->tokenizer_path : "";
    }
    return o;
}

static cann_local_lm::engine::SamplingParams to_cpp_params(const CANN_LMEngine_SamplingParams* p)
{
    cann_local_lm::engine::SamplingParams s;
    if (p) {
        s.temperature = p->temperature;
        s.top_k = p->top_k;
        s.top_p = p->top_p;
        s.seed = p->seed;
        s.repetition_penalty = p->repetition_penalty;
    }
    return s;
}

/// C-07：请求级终止参数 → C++ RequestOptions（NULL = 全默认）
static cann_local_lm::engine::RequestOptions to_cpp_request_options(const CANN_LMEngine_RequestOptions* o)
{
    cann_local_lm::engine::RequestOptions ro;
    if (!o) {
        return ro;
    }
    ro.max_tokens = o->max_tokens;
    if (o->stop_token_ids && o->stop_token_ids_count > 0) {
        ro.stop_token_ids.assign(o->stop_token_ids, o->stop_token_ids + o->stop_token_ids_count);
    }
    if (!o->stop_strings) {
        return ro;
    }
    for (size_t i = 0; i < o->stop_strings_count; ++i) {
        if (o->stop_strings[i]) {
            ro.stop_strings.emplace_back(o->stop_strings[i]);
        }
    }
    return ro;
}

static cann_local_lm::engine::StreamCallback wrap_callback(CANN_LMEngine_StreamCallback cb, void* user_data)
{
    if (!cb) {
        return {};
    }
    return [cb, user_data](cann_local_lm::engine::TokenId token, const std::string& text) {
        cb(static_cast<CANN_LMEngine_TokenId>(token), text.c_str(), text.size(), user_data);
    };
}

static void fill_c_result(const cann_local_lm::engine::Result& cpp, CANN_LMEngine_Result* out)
{
    out->token_ids_count = 0;
    if (!cpp.token_ids.empty()) {
        const auto bytes = cpp.token_ids.size() * sizeof(CANN_LMEngine_TokenId);
        out->token_ids = static_cast<CANN_LMEngine_TokenId*>(std::malloc(bytes));
        if (out->token_ids && memcpy_s(out->token_ids, bytes, cpp.token_ids.data(), bytes) != EOK) {
            std::free(out->token_ids);
            out->token_ids = nullptr;
        }
    } else {
        out->token_ids = nullptr;
    }

    if (out->token_ids) {
        out->token_ids_count = cpp.token_ids.size();
    }
    out->text = static_cast<char*>(std::malloc(cpp.text.size() + 1));
    if (out->text) {
        if (memcpy_s(out->text, cpp.text.size() + 1, cpp.text.c_str(), cpp.text.size() + 1) != EOK) {
            std::free(out->text);
            out->text = nullptr;
        }
    }

    out->finish_reason = static_cast<CANN_LMEngine_FinishReason>(cpp.finish_reason);
}

// ────────────────────────── Executor Lifecycle ──────────────────────────

static bool ConfigureSpeculative(const CANN_LMEngine_SpeculativeArtifact& input,
                                 cann_local_lm::engine::ModelArtifact& artifact)
{
    if (input.verify_len < 2 || input.spec_max_prompt < 0 || input.ngram_n < 0 || !input.verify_omc_path ||
        !*input.verify_omc_path) {
        return false;
    }
    const auto text = [](const char* value) { return value ? value : ""; };
    artifact.speculative.enabled = true;
    artifact.speculative.verify_omc.path = input.verify_omc_path;
    artifact.speculative.verify_weight = text(input.verify_weight);
    artifact.speculative.draft_omc = text(input.draft_omc_path);
    artifact.speculative.draft_weight = text(input.draft_weight);
    artifact.speculative.context_omc = text(input.context_omc_path);
    artifact.speculative.context_weight = text(input.context_weight);
    artifact.speculative.context_prefill_omc = text(input.context_prefill_omc_path);
    artifact.speculative.markov_w1 = text(input.markov_w1_path);
    artifact.speculative.markov_w2 = text(input.markov_w2_path);
    artifact.speculative.dspark_config_json = text(input.config_json_path);
    artifact.speculative.verify_len = input.verify_len;
    artifact.speculative.spec_max_prompt = input.spec_max_prompt;
    artifact.speculative.ngram_n = input.ngram_n;
    return true;
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorCreate(const CANN_LMEngine_ModelArtifact* artifact,
                                                             const CANN_LMEngine_EngineOptions* options,
                                                             CANN_LMEngine_Executor** out)
{
    return CANN_LMEngine_ExecutorCreateWithSpeculative(artifact, options, nullptr, out);
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorCreateWithSpeculative(
    const CANN_LMEngine_ModelArtifact* artifact, const CANN_LMEngine_EngineOptions* options,
    const CANN_LMEngine_SpeculativeArtifact* speculative, CANN_LMEngine_Executor** out)
{
    if (out != nullptr) {
        *out = nullptr;
    }
    if (!artifact || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        auto art = to_cpp_artifact(artifact);
        if (speculative && speculative->enabled) {
            if (!ConfigureSpeculative(*speculative, art)) {
                return CANN_LM_ENGINE_INVALID_ARGUMENT;
            }
        }
        auto opts = to_cpp_options(options);
        auto e = std::make_unique<CANN_LMEngine_Executor>();
        e->engine_executor = std::make_unique<cann_local_lm::engine::EngineExecutor>(art, opts);
        // 加载失败即终止：模型图位已配置而加载失败（含权重
        // InitWeights，如设备端 NPU 配额耗尽）→ 构造内已终止初始化并完成
        // 卸载 → 此处不交出半初始化实例（*out 保持 null），失败码原样上抛。
        const cann_local_lm::engine::Status init = e->engine_executor->InitStatus();
        if (!init.ok()) {
            CANN_LLM_LOGE("c_api.create: engine init failed (st=%d), executor not created", init.code);
            return status_to_c(init);
        }
        *out = e.release();
        return CANN_LM_ENGINE_SUCCESS;
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

extern "C" void CANN_LMEngine_ExecutorDestroy(CANN_LMEngine_Executor* executor) { delete executor; }

// ────────────────────────── Context Management ──────────────────────────

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorGetCacheCapability(const CANN_LMEngine_Executor* executor,
                                                                         CANN_LMEngine_CacheCapability* out)
{
    if (!out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = CANN_LM_ENGINE_CACHE_CAPABILITY_NONE;
    if (!executor || !executor->engine_executor) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = static_cast<CANN_LMEngine_CacheCapability>(executor->engine_executor->GetCacheCapability());
    return CANN_LM_ENGINE_SUCCESS;
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ContextCreate(CANN_LMEngine_Executor* executor,
                                                            CANN_LMEngine_ContextId* out)
{
    return CANN_LMEngine_ContextCreateWithCachePolicy(executor, CANN_LM_ENGINE_CACHE_DEFAULT, out);
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ContextCreateWithCachePolicy(CANN_LMEngine_Executor* executor,
                                                                           CANN_LMEngine_CachePolicy policy,
                                                                           CANN_LMEngine_ContextId* out)
{
    if (!executor || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = 0;
    try {
        cann_local_lm::engine::Context ctx;
        auto s = executor->engine_executor->CreateContextWithCachePolicy(
            &ctx, static_cast<cann_local_lm::engine::CachePolicyMode>(policy));
        if (!s.ok()) {
            return status_to_c(s);
        }
        auto id = ctx.id();
        executor->contexts[id.value] = std::move(ctx);
        *out = id.value;
        return CANN_LM_ENGINE_SUCCESS;
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ContextDestroy(CANN_LMEngine_Executor* executor,
                                                             CANN_LMEngine_ContextId context_id)
{
    if (!executor) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        cann_local_lm::engine::ContextId cid{context_id};
        auto s = executor->engine_executor->DestroyContext(cid);
        executor->contexts.erase(static_cast<uint64_t>(context_id));
        return status_to_c(s);
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorSetContext(CANN_LMEngine_Executor* executor,
                                                                 CANN_LMEngine_ContextId context_id)
{
    if (!executor) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        cann_local_lm::engine::ContextId cid{context_id};
        auto s = executor->engine_executor->SetContext(cid);
        return status_to_c(s);
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ContextCancel(CANN_LMEngine_Executor* executor,
                                                            CANN_LMEngine_ContextId context_id)
{
    if (!executor) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        cann_local_lm::engine::ContextId cid{context_id};
        auto s = executor->engine_executor->CancelContext(cid);
        return status_to_c(s);
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

// ────────────────────────── Inference ──────────────────────────
// （ADR-0002 Q2：删除 context_id 参数——请求一律归属 Executor 当前活动 Context）

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorGenerate(CANN_LMEngine_Executor* executor,
                                                               const char* prompt_text,
                                                               const CANN_LMEngine_SamplingParams* params,
                                                               const CANN_LMEngine_RequestOptions* options,
                                                               CANN_LMEngine_Result* out)
{
    if (!executor || !prompt_text || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = CANN_LMEngine_Result{};
    try {
        cann_local_lm::engine::Prompt prompt;
        prompt.text = prompt_text;
        auto sp = to_cpp_params(params);
        auto ro = to_cpp_request_options(options);
        cann_local_lm::engine::Result cpp_result;
        auto s = executor->engine_executor->Generate(prompt, sp, ro, &cpp_result);
        if (s.ok() || s.code == cann_local_lm::engine::Status::FAILURE) {
            fill_c_result(cpp_result, out);
        }
        return status_to_c(s);
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

#ifdef CANN_LM_ENGINE_HAS_VISION_EXECUTOR
namespace {
constexpr size_t DEFAULT_IMAGE_FEATURE_HIDDEN = 1024;

using cann_local_lm::engine::ImageLayout;
constexpr size_t IMAGE_LAYOUT_COLUMNS = 6;

bool HasMultiModalInputs(const CANN_LMEngine_Prompt& prompt, bool allow_empty_graph_inputs)
{
    const bool graph_ptr_consistent = (prompt.graph_inputs_count != 0) == (prompt.graph_inputs != nullptr);
    const bool graph_ok = graph_ptr_consistent && (prompt.graph_inputs_count > 0 || allow_empty_graph_inputs);
    return prompt.text && graph_ok && prompt.reserved_images == nullptr && prompt.reserved_images_count == 0 &&
           prompt.embeddings_count > 0 && prompt.embeddings != nullptr;
}

bool IsLegacyPositionTensor(const CANN_LMEngine_Tensor& control)
{
    return control.name && std::string_view(control.name) == "position_ids" &&
           control.dtype == CANN_LM_ENGINE_TENSOR_UINT32 && control.rank == 1 && control.dimensions &&
           control.dimensions[0] > 0 && control.data.data && control.data.size % sizeof(uint32_t) == 0 &&
           control.data.size / sizeof(uint32_t) == static_cast<size_t>(control.dimensions[0]);
}

bool ReadImageLayoutTensor(const CANN_LMEngine_Tensor& tensor, std::vector<ImageLayout>& frames)
{
    if (!tensor.name || std::string_view(tensor.name) != "image_layout" ||
        tensor.dtype != CANN_LM_ENGINE_TENSOR_UINT32 || tensor.rank != 2 || !tensor.dimensions ||
        tensor.dimensions[0] <= 0 || tensor.dimensions[1] != static_cast<int32_t>(IMAGE_LAYOUT_COLUMNS) ||
        !tensor.data.data) {
        return false;
    }
    const auto count = static_cast<size_t>(tensor.dimensions[0]);
    constexpr size_t ROW_BYTES = IMAGE_LAYOUT_COLUMNS * sizeof(uint32_t);
    if (tensor.data.size / ROW_BYTES != count || tensor.data.size % ROW_BYTES != 0) {
        return false;
    }
    const auto* row = static_cast<const uint8_t*>(tensor.data.data);
    for (size_t i = 0; i < count; ++i) {
        uint32_t values[IMAGE_LAYOUT_COLUMNS]{};
        if (memcpy_s(values, sizeof(values), row, sizeof(values)) != EOK) {
            return false;
        }
        row += sizeof(values);
        frames.push_back({{values[0], values[1]}, {values[2], values[3]}, {values[4], values[5]}});
    }
    return true;
}

bool ResolveMRoPEGridCount(const CANN_LMEngine_Tensor& tensor, size_t& n_img)
{
    if (tensor.rank == 2) {
        if (tensor.dimensions[0] <= 0 || tensor.dimensions[1] != 3) {
            return false;
        }
        n_img = static_cast<size_t>(tensor.dimensions[0]);
    } else if (tensor.rank == 1) {
        if (tensor.dimensions[0] <= 0 || tensor.dimensions[0] % 3 != 0) {
            return false;
        }
        n_img = static_cast<size_t>(tensor.dimensions[0] / 3);
    } else {
        return false;
    }
    constexpr size_t TRIPLET_BYTES = 3 * sizeof(int32_t);
    return tensor.data.size % TRIPLET_BYTES == 0 && tensor.data.size / TRIPLET_BYTES == n_img;
}

bool ReadMRoPEGridTriplet(const uint8_t* bytes, bool is_i32, std::array<int32_t, 3>& thw)
{
    constexpr size_t TRIPLET_BYTES = 3 * sizeof(int32_t);
    if (is_i32) {
        if (memcpy_s(thw.data(), sizeof(thw), bytes, TRIPLET_BYTES) != EOK) {
            return false;
        }
    } else {
        uint32_t raw[3]{};
        if (memcpy_s(raw, sizeof(raw), bytes, TRIPLET_BYTES) != EOK) {
            return false;
        }
        for (int k = 0; k < 3; ++k) {
            if (raw[k] > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
                return false;
            }
            thw[k] = static_cast<int32_t>(raw[k]);
        }
    }
    return thw[0] > 0 && thw[1] > 0 && thw[2] > 0;
}

bool ReadMRoPEGridThwTensor(const CANN_LMEngine_Tensor& tensor, std::vector<std::array<int32_t, 3>>& out)
{
    if (!tensor.name || std::string_view(tensor.name) != "mrope_grid_thw" || !tensor.dimensions || !tensor.data.data) {
        return false;
    }
    const bool is_i32 = tensor.dtype == CANN_LM_ENGINE_TENSOR_INT32;
    const bool is_u32 = tensor.dtype == CANN_LM_ENGINE_TENSOR_UINT32;
    if (!is_i32 && !is_u32) {
        return false;
    }
    size_t n_img = 0;
    if (!ResolveMRoPEGridCount(tensor, n_img)) {
        return false;
    }
    out.clear();
    out.reserve(n_img);
    constexpr size_t TRIPLET_BYTES = 3 * sizeof(int32_t);
    const auto* bytes = static_cast<const uint8_t*>(tensor.data.data);
    for (size_t i = 0; i < n_img; ++i) {
        std::array<int32_t, 3> thw{};
        if (!ReadMRoPEGridTriplet(bytes, is_i32, thw)) {
            return false;
        }
        out.push_back(thw);
        bytes += TRIPLET_BYTES;
    }
    return true;
}

bool ReadMRoPEPositionIdsTensor(const CANN_LMEngine_Tensor& tensor, std::vector<int32_t>& out, size_t& cols_out)
{
    if (!tensor.name || std::string_view(tensor.name) != "mrope_position_ids" ||
        tensor.dtype != CANN_LM_ENGINE_TENSOR_INT32 || tensor.rank != 2 || !tensor.dimensions ||
        tensor.dimensions[0] != 3 || tensor.dimensions[1] <= 0 || !tensor.data.data) {
        return false;
    }
    const auto cols = static_cast<size_t>(tensor.dimensions[1]);
    constexpr size_t COL_BYTES = 3 * sizeof(int32_t);
    if (tensor.data.size % COL_BYTES != 0 || tensor.data.size / COL_BYTES != cols) {
        return false;
    }
    out.resize(cols * 3);
    if (memcpy_s(out.data(), out.size() * sizeof(int32_t), tensor.data.data, tensor.data.size) != EOK) {
        out.clear();
        return false;
    }
    for (int32_t v : out) {
        if (v < 0) {
            out.clear();
            return false;
        }
    }
    cols_out = cols;
    return true;
}

CANN_LMEngine_Status CollectEmbeddings(std::vector<uint8_t>& features, const CANN_LMEngine_Prompt& prompt,
                                       size_t row_bytes)
{
    if (row_bytes == 0) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < prompt.embeddings_count; ++i) {
        const auto& current = prompt.embeddings[i];
        const auto& buffer = current.embedding;
        if (current.tag != CANN_LM_ENGINE_MODALITY_IMAGE || current.dtype != CANN_LM_ENGINE_EMBEDDING_FP16 ||
            !buffer.data || !buffer.size || buffer.size % row_bytes != 0 ||
            buffer.size > features.max_size() - features.size()) {
            return CANN_LM_ENGINE_INVALID_ARGUMENT;
        }
        const auto* data = static_cast<const uint8_t*>(buffer.data);
        features.insert(features.end(), data, data + buffer.size);
    }
    return CANN_LM_ENGINE_SUCCESS;
}

bool AppendImageKeys(const CANN_LMEngine_Prompt& prompt, cann_local_lm::engine::Prompt& request)
{
    for (size_t i = 0; i < prompt.image_keys_count; ++i) {
        const auto& key = prompt.image_keys[i];
        if (key.file_size == 0) {
            return false;
        }
        cann_local_lm::engine::ImageIdentity id{key.file_size, {}};
        std::copy_n(key.sha256, id.digest.size(), id.digest.begin());
        request.image_keys.push_back(id);
    }
    return true;
}

namespace lm = cann_local_lm::engine;

struct ParsedMultiModalGraphs {
    bool legacy_pos = false;
    const CANN_LMEngine_Tensor* legacy_pos_tensor = nullptr;
    std::vector<ImageLayout> frames;
    std::vector<std::array<int32_t, 3>> mrope_grid_thw;
    std::vector<int32_t> mrope_position_ids;
    size_t mrope_position_cols = 0;
    bool has_mrope_grid = false;
    bool has_mrope_pos = false;
};

bool ParseMultiModalGraphTensor(const CANN_LMEngine_Tensor& tensor, size_t total_count, ParsedMultiModalGraphs& parsed)
{
    if (!tensor.name) {
        return false;
    }
    const std::string_view name(tensor.name);
    if (name == "position_ids") {
        if (total_count != 1 || !IsLegacyPositionTensor(tensor)) {
            return false;
        }
        parsed.legacy_pos = true;
        parsed.legacy_pos_tensor = &tensor;
        return true;
    }
    if (name == "image_layout") {
        return total_count == 1 && ReadImageLayoutTensor(tensor, parsed.frames);
    }
    if (name == "mrope_grid_thw") {
        if (parsed.has_mrope_grid || !ReadMRoPEGridThwTensor(tensor, parsed.mrope_grid_thw)) {
            return false;
        }
        parsed.has_mrope_grid = true;
        return true;
    }
    if (name == "mrope_position_ids") {
        if (parsed.has_mrope_pos ||
            !ReadMRoPEPositionIdsTensor(tensor, parsed.mrope_position_ids, parsed.mrope_position_cols)) {
            return false;
        }
        parsed.has_mrope_pos = true;
        return true;
    }
    return false;
}

bool ValidateMultiModalImageKeys(const CANN_LMEngine_Prompt& prompt, const ParsedMultiModalGraphs& parsed)
{
    if (prompt.image_keys_count == 0) {
        return true;
    }
    if (parsed.legacy_pos) {
        return false;
    }
    if (!parsed.frames.empty() && prompt.image_keys_count != parsed.frames.size()) {
        return false;
    }
    return !parsed.has_mrope_grid || prompt.image_keys_count == parsed.mrope_grid_thw.size();
}

CANN_LMEngine_Status PrepareMultiModalPrompt(const CANN_LMEngine_Prompt& prompt, size_t row_bytes,
                                             std::vector<uint8_t>& features, lm::Prompt& request)
{
    ParsedMultiModalGraphs parsed;
    for (size_t i = 0; i < prompt.graph_inputs_count; ++i) {
        if (!ParseMultiModalGraphTensor(prompt.graph_inputs[i], prompt.graph_inputs_count, parsed)) {
            return CANN_LM_ENGINE_INVALID_ARGUMENT;
        }
    }
    if (!ValidateMultiModalImageKeys(prompt, parsed)) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    const auto prepared = CollectEmbeddings(features, prompt, row_bytes);
    if (prepared != CANN_LM_ENGINE_SUCCESS) {
        return prepared;
    }
    request = lm::Prompt{
        prompt.text, {{lm::ModalityTag::Image, {features.data(), features.size()}}}, std::move(parsed.frames)};
    request.mrope_grid_thw = std::move(parsed.mrope_grid_thw);
    request.mrope_position_ids = std::move(parsed.mrope_position_ids);
    request.mrope_position_cols = parsed.mrope_position_cols;
    if (!AppendImageKeys(prompt, request)) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    if (parsed.legacy_pos && parsed.legacy_pos_tensor) {
        request.embeddings.push_back(
            {lm::ModalityTag::RotaryPositions,
             {static_cast<const uint8_t*>(parsed.legacy_pos_tensor->data.data), parsed.legacy_pos_tensor->data.size}});
    }
    return CANN_LM_ENGINE_SUCCESS;
}
} // namespace

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorGenerateMultiModal(CANN_LMEngine_Executor* executor,
                                                                         const CANN_LMEngine_Prompt* prompt,
                                                                         const CANN_LMEngine_SamplingParams* params,
                                                                         const CANN_LMEngine_RequestOptions* options,
                                                                         CANN_LMEngine_Result* out)
{
    if (!out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = {};
    const bool allow_empty_graph_inputs = executor && executor->engine_executor &&
                                          executor->engine_executor->ModelType() == "qwen4";
    if (!executor || !executor->engine_executor || !prompt || !HasMultiModalInputs(*prompt, allow_empty_graph_inputs) ||
        ((prompt->image_keys_count != 0) != (prompt->image_keys != nullptr))) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        const int hidden = executor->engine_executor->HiddenSize();
        const size_t row_bytes = static_cast<size_t>(hidden > 0 ? hidden :
                                                                  static_cast<int>(DEFAULT_IMAGE_FEATURE_HIDDEN)) *
                                 sizeof(uint16_t);
        std::vector<uint8_t> features;
        lm::Prompt request;
        const auto prepared = PrepareMultiModalPrompt(*prompt, row_bytes, features, request);
        if (prepared != CANN_LM_ENGINE_SUCCESS) {
            return prepared;
        }
        lm::Result result;
        const auto status = executor->engine_executor->Generate(request, to_cpp_params(params),
                                                                to_cpp_request_options(options), &result);
        if (status.ok() || status.code == lm::Status::FAILURE) {
            fill_c_result(result, out);
        }
        return status_to_c(status);
    } catch (const std::exception& error) {
        return log_exception(__func__, error.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}
#endif

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorGenerateAsync(
    CANN_LMEngine_Executor* executor, const char* prompt_text, const CANN_LMEngine_SamplingParams* params,
    const CANN_LMEngine_RequestOptions* options, CANN_LMEngine_Request** out, CANN_LMEngine_StreamCallback callback,
    void* user_data)
{
    if (!executor || !prompt_text || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = nullptr;
    try {
        cann_local_lm::engine::Prompt prompt;
        prompt.text = prompt_text;
        auto sp = to_cpp_params(params);
        auto ro = to_cpp_request_options(options);
        auto cb = wrap_callback(callback, user_data);
        cann_local_lm::engine::RequestHandle cpp_handle;
        auto s = executor->engine_executor->GenerateAsync(prompt, sp, ro, &cpp_handle, cb);
        if (s.ok()) {
            auto req = std::make_unique<CANN_LMEngine_Request>();
            req->handle = std::move(cpp_handle);
            *out = req.release();
        }
        return status_to_c(s);
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

// ────────────────────────── Request Handle ──────────────────────────

extern "C" CANN_LMEngine_RequestStatus CANN_LMEngine_RequestGetStatus(const CANN_LMEngine_Request* request)
{
    if (!request) {
        return CANN_LM_ENGINE_REQUEST_QUEUED;
    }
    return static_cast<CANN_LMEngine_RequestStatus>(request->handle.GetStatus());
}

extern "C" int CANN_LMEngine_RequestIsDone(const CANN_LMEngine_Request* request)
{
    if (!request) {
        return 0;
    }
    return request->handle.IsDone() ? 1 : 0;
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_RequestCancel(CANN_LMEngine_Request* request)
{
    if (!request) {
        return CANN_LM_ENGINE_SUCCESS;
    }
    return status_to_c(request->handle.Cancel());
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_RequestWait(CANN_LMEngine_Request* request, CANN_LMEngine_Result* out)
{
    if (!request || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = CANN_LMEngine_Result{};
    try {
        cann_local_lm::engine::Result cpp_result;
        auto s = request->handle.Wait(&cpp_result);
        if (s.ok() || s.code == cann_local_lm::engine::Status::FAILURE) {
            fill_c_result(cpp_result, out);
        }
        return status_to_c(s);
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_RequestTryGetResult(const CANN_LMEngine_Request* request,
                                                                  CANN_LMEngine_Result* out)
{
    if (!request || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = CANN_LMEngine_Result{};
    try {
        cann_local_lm::engine::Result cpp_result;
        auto s = request->handle.TryGetResult(&cpp_result);
        if (s.ok() || s.code == cann_local_lm::engine::Status::FAILURE) {
            fill_c_result(cpp_result, out);
        }
        return status_to_c(s);
    } catch (const std::exception& e) {
        return log_exception(__func__, e.what());
    } catch (...) {
        return log_exception(__func__, "unknown exception");
    }
}

extern "C" void CANN_LMEngine_RequestDestroy(CANN_LMEngine_Request* request) { delete request; }

// ────────────────────────── Result Memory Management ──────────────────────────

extern "C" void CANN_LMEngine_ResultDestroy(CANN_LMEngine_Result* result)
{
    if (!result) {
        return;
    }
    std::free(result->token_ids);
    result->token_ids = nullptr;
    result->token_ids_count = 0;
    std::free(result->text);
    result->text = nullptr;
    result->finish_reason = CANN_LM_ENGINE_FINISH_MAX_TOKENS;
}
