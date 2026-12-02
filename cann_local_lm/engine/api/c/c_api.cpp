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

#include "api/c/vision_api_internal.h"
#include "api/cpp/engine_executor.h"
#include "api/cpp/request_handle.h"
#include "api/cpp/types.h"
#include "core/context.h"
#include "infra/log.h"
#include "infra/status.h"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// ────────────────────────── Opaque Handle Definitions ──────────────────────────

struct CANN_LMEngine_Executor {
    std::unique_ptr<cann_local_lm::engine::EngineExecutor> engine_executor;
    std::unordered_map<uint64_t, cann_local_lm::engine::Context> contexts;
#ifdef CANN_LM_ENGINE_HAS_VISION_EXECUTOR
    std::string vision_omc;
    std::string vision_weight_dir;
    std::vector<uint8_t> image_features;
#endif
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

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorCreate(const CANN_LMEngine_ModelArtifact* artifact,
                                                             const CANN_LMEngine_EngineOptions* options,
                                                             CANN_LMEngine_Executor** out)
{
    if (!artifact || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = nullptr;
    try {
        auto art = to_cpp_artifact(artifact);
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

#ifdef CANN_LM_ENGINE_HAS_VISION_EXECUTOR
extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorCreateMultiModal(const CANN_LMEngine_ModelArtifact* artifact,
                                                                       const CANN_LMEngine_VisionArtifact* vision,
                                                                       const CANN_LMEngine_EngineOptions* options,
                                                                       CANN_LMEngine_Executor** out)
{
    if (!out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = nullptr;
    if (!vision || !vision->omc_path || !*vision->omc_path || !vision->weight_dir || !*vision->weight_dir) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        const auto status = CANN_LMEngine_ExecutorCreate(artifact, options, out);
        if (status != CANN_LM_ENGINE_SUCCESS) {
            return status;
        }
        std::unique_ptr<CANN_LMEngine_Executor> executor(*out);
        *out = nullptr;
        executor->vision_omc = vision->omc_path;
        executor->vision_weight_dir = vision->weight_dir;
        *out = executor.release();
        return CANN_LM_ENGINE_SUCCESS;
    } catch (const std::exception& error) {
        return log_exception(__func__, error.what());
    } catch (...) {
        return CANN_LM_ENGINE_FAILURE;
    }
}
#endif

// ────────────────────────── Context Management ──────────────────────────

extern "C" CANN_LMEngine_Status CANN_LMEngine_ContextCreate(CANN_LMEngine_Executor* executor,
                                                            CANN_LMEngine_ContextId* out)
{
    if (!executor || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = 0;
    try {
        cann_local_lm::engine::Context ctx;
        auto s = executor->engine_executor->CreateContext(&ctx);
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
constexpr size_t IMAGE_FEATURE_ROW_BYTES = 1024 * sizeof(uint16_t);
constexpr size_t MAX_IMAGE_FEATURE_ROWS = 72;

bool ValidateMultiModal(const CANN_LMEngine_Prompt& prompt)
{
    if (!prompt.text || !prompt.graph_inputs || prompt.graph_inputs_count != 1 ||
        (prompt.images_count > 0) == (prompt.embeddings_count > 0) || (prompt.images_count && !prompt.images) ||
        (prompt.embeddings_count && !prompt.embeddings)) {
        return false;
    }
    const auto& control = prompt.graph_inputs[0];
    return control.name && std::string_view(control.name) == "position_ids" &&
           control.dtype == CANN_LM_ENGINE_TENSOR_UINT32 && control.rank == 1 && control.dimensions &&
           control.dimensions[0] > 0 && control.data.data && control.data.size % sizeof(uint32_t) == 0 &&
           control.data.size / sizeof(uint32_t) == static_cast<size_t>(control.dimensions[0]);
}

CANN_LMEngine_Status CollectPreparedImages(CANN_LMEngine_Executor& executor, const CANN_LMEngine_Prompt& prompt)
{
    const CANN_LMEngine_VisionArtifact artifact{executor.vision_omc.c_str(), executor.vision_weight_dir.c_str()};
    CANN_LMEngine_Vision* raw = nullptr;
    const auto created = CANN_LMEngine_VisionCreate(&artifact, &raw);
    if (created != CANN_LM_ENGINE_SUCCESS) {
        return created;
    }
    const std::unique_ptr<CANN_LMEngine_Vision, decltype(&CANN_LMEngine_VisionDestroy)> vision(
        raw, CANN_LMEngine_VisionDestroy);
    auto& features = executor.image_features;
    for (size_t i = 0; i < prompt.images_count; ++i) {
        const auto& image = prompt.images[i];
        const size_t offset = features.size();
        if (image.feature_rows == 0 || image.feature_rows > MAX_IMAGE_FEATURE_ROWS ||
            image.feature_rows * IMAGE_FEATURE_ROW_BYTES > features.max_size() - offset) {
            return CANN_LM_ENGINE_INVALID_ARGUMENT;
        }
        const size_t bytes = image.feature_rows * IMAGE_FEATURE_ROW_BYTES;
        features.resize(offset + bytes);
        const auto status = EncodePreparedImage(vision.get(), image, features.data() + offset, bytes);
        if (status != CANN_LM_ENGINE_SUCCESS) {
            return status;
        }
    }
    return CANN_LM_ENGINE_SUCCESS;
}

CANN_LMEngine_Status CollectEmbeddings(std::vector<uint8_t>& features, const CANN_LMEngine_Prompt& prompt)
{
    for (size_t i = 0; i < prompt.embeddings_count; ++i) {
        const auto& current = prompt.embeddings[i];
        const auto& buffer = current.embedding;
        if (current.tag != CANN_LM_ENGINE_MODALITY_IMAGE || current.dtype != CANN_LM_ENGINE_EMBEDDING_FP16 ||
            !buffer.data || !buffer.size || buffer.size % IMAGE_FEATURE_ROW_BYTES ||
            buffer.size > features.max_size() - features.size()) {
            return CANN_LM_ENGINE_INVALID_ARGUMENT;
        }
        const auto* data = static_cast<const uint8_t*>(buffer.data);
        features.insert(features.end(), data, data + buffer.size);
    }
    return CANN_LM_ENGINE_SUCCESS;
}
template <class Submit>
CANN_LMEngine_Status WithPreparedMultiModal(CANN_LMEngine_Executor* executor, const CANN_LMEngine_Prompt* prompt,
                                            const char* caller, Submit submit)
{
    if (!executor) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    executor->image_features.clear();
    if (!prompt || !ValidateMultiModal(*prompt)) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        const auto prepared = prompt->images_count ? CollectPreparedImages(*executor, *prompt) :
                                                     CollectEmbeddings(executor->image_features, *prompt);
        if (prepared != CANN_LM_ENGINE_SUCCESS) {
            executor->image_features.clear();
            return prepared;
        }
        namespace lm = cann_local_lm::engine;
        const auto& features = executor->image_features;
        const auto& preparedPositions = prompt->graph_inputs[0].data;
        const lm::Prompt request{prompt->text,
                                 {{lm::ModalityTag::Image, {features.data(), features.size()}},
                                  {lm::ModalityTag::RotaryPositions,
                                   {static_cast<const uint8_t*>(preparedPositions.data), preparedPositions.size}}}};
        const auto status = submit(request);
        if (status != CANN_LM_ENGINE_SUCCESS) {
            executor->image_features.clear();
        }
        return status;
    } catch (const std::exception& error) {
        executor->image_features.clear();
        return log_exception(caller, error.what());
    } catch (...) {
        executor->image_features.clear();
        return log_exception(caller, "unknown exception");
    }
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
    return WithPreparedMultiModal(executor, prompt, __func__, [executor, params, options, out](const auto& request) {
        cann_local_lm::engine::Result result;
        const auto status = executor->engine_executor->Generate(request, to_cpp_params(params),
                                                                to_cpp_request_options(options), &result);
        if (status.ok() || status.code == cann_local_lm::engine::Status::FAILURE) {
            fill_c_result(result, out);
        }
        return status_to_c(status);
    });
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorGenerateMultiModalAsync(
    CANN_LMEngine_Executor* executor, const CANN_LMEngine_Prompt* prompt,
    const CANN_LMEngine_MultiModalAsyncOptions* options, CANN_LMEngine_Request** out)
{
    if (!out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = nullptr;
    return WithPreparedMultiModal(executor, prompt, __func__, [executor, options, out](const auto& request) {
        const auto params = options ? options->sampling : nullptr;
        const auto requestOptions = options ? options->request : nullptr;
        const auto callback = wrap_callback(options ? options->callback : nullptr,
                                            options ? options->user_data : nullptr);
        auto handle = std::make_unique<CANN_LMEngine_Request>();
        // GenerateAsync copies the prepared image rows and positions into its queued request.
        const auto status = executor->engine_executor->GenerateAsync(
            request, to_cpp_params(params), to_cpp_request_options(requestOptions), &handle->handle, callback);
        if (status.ok()) {
            *out = handle.release();
        }
        return status_to_c(status);
    });
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_ExecutorGetImageFeatures(const CANN_LMEngine_Executor* executor,
                                                                       CANN_LMEngine_Buffer* out)
{
    if (!out || !executor) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = {};
    if (executor->image_features.empty()) {
        return CANN_LM_ENGINE_INVALID_STATE;
    }
    *out = {executor->image_features.data(), executor->image_features.size()};
    return CANN_LM_ENGINE_SUCCESS;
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
