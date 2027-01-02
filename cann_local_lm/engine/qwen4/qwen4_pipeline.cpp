// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the License for more details.
#include "qwen4/qwen4_pipeline.h"

#include "api/cpp/request_handle.h"
#include "core/component/tokenizer/tokenizer.h"
#include "core/context.h"
#include "infra/log.h"
#include "pipeline/scheduler.h"
#include "qwen4/common_v70/qwen4_thread.h"
#include "qwen4/qwen4_v68_runner.h"

#include <nlohmann/json.hpp>
#if defined(__OHOS__)
#include <hilog/log.h>
#endif

#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cann_local_lm::engine {
namespace {

std::string ReadArtifactSource(const ArtifactSource& src)
{
    if (src.data.data != nullptr && src.data.size > 0) {
        return std::string(static_cast<const char*>(src.data.data), src.data.size);
    }
    if (!src.path.empty()) {
        std::ifstream file(src.path, std::ios::binary);
        if (!file)
            return {};
        std::ostringstream buffer;
        buffer << file.rdbuf();
        return buffer.str();
    }
    return {};
}

Algorithm ResolveQwen4TokenizerAlgorithm(const std::string& type)
{
    if (type == "BPE")
        return Algorithm::BPE;
    if (type == "SPM")
        return Algorithm::SPM;
    if (type == "Qwen")
        return Algorithm::Qwen;
    if (!type.empty()) {
        CANN_LLM_LOGW("qwen4.tokenizer: unknown tokenizer_type '%s', using Qwen", type.c_str());
    }
    return Algorithm::Qwen;
}

bool ParseQwen4MetaConfig(const std::string& meta, const EngineOptions& options, TokenizerConfig* cfg,
                          Algorithm* algorithm, Qwen4V68Config* v68_cfg, int* max_io_tokens_out,
                          std::string* model_type_out)
{
    *cfg = TokenizerConfig{};
    *algorithm = ResolveQwen4TokenizerAlgorithm(options.tokenizer_type);
    if (!meta.empty()) {
        try {
            const auto doc = nlohmann::json::parse(meta);
            const auto tk_it = doc.find("tokenizer_config");
            if (tk_it != doc.end() && tk_it->is_object()) {
                const auto& tk = *tk_it;
                if (tk.contains("tokenizer_file") && tk["tokenizer_file"].is_string()) {
                    cfg->tokenizer_file = tk["tokenizer_file"].get<std::string>();
                }
                if (tk.contains("bos_token_id") && tk["bos_token_id"].is_number_integer()) {
                    cfg->bos_token_id = tk["bos_token_id"].get<int>();
                }
                if (tk.contains("eos_token_id") && tk["eos_token_id"].is_number_integer()) {
                    cfg->eos_token_id = tk["eos_token_id"].get<int>();
                }
                if (tk.contains("bos_token") && tk["bos_token"].is_string()) {
                    cfg->bos_token = tk["bos_token"].get<std::string>();
                }
                if (tk.contains("eos_token") && tk["eos_token"].is_string()) {
                    cfg->eos_token = tk["eos_token"].get<std::string>();
                }
                if (tk.contains("add_bos") && tk["add_bos"].is_boolean()) {
                    cfg->add_bos = tk["add_bos"].get<bool>();
                }
                if (tk.contains("add_eos") && tk["add_eos"].is_boolean()) {
                    cfg->add_eos = tk["add_eos"].get<bool>();
                }
                if (tk.contains("special_tokens") && tk["special_tokens"].is_object()) {
                    for (auto it = tk["special_tokens"].begin(); it != tk["special_tokens"].end(); ++it) {
                        if (it.value().is_number_integer()) {
                            cfg->special_tokens[it.key()] = it.value().get<int>();
                        }
                    }
                }
            }
            const auto mc_it = doc.find("model_config");
            if (mc_it != doc.end() && mc_it->is_object()) {
                const auto& mc = *mc_it;
                if (model_type_out != nullptr && mc.contains("model_type") && mc["model_type"].is_string()) {
                    *model_type_out = mc["model_type"].get<std::string>();
                }
                if (mc.contains("pad_token_id") && mc["pad_token_id"].is_number_integer()) {
                    cfg->pad_token_id = mc["pad_token_id"].get<int>();
                }
                if (mc.contains("max_io_tokens") && mc["max_io_tokens"].is_number_integer()) {
                    *max_io_tokens_out = mc["max_io_tokens"].get<int>();
                }
                auto parseRunnerCfg = [&](const nlohmann::json& j) {
                    if (j.contains("weight_format") && j["weight_format"].is_string()) {
                        v68_cfg->weight_format = j["weight_format"].get<std::string>();
                    }
                    if (j.contains("decode_mode") && j["decode_mode"].is_string()) {
                        v68_cfg->decode_mode = j["decode_mode"].get<std::string>();
                    }
                    if (j.contains("sparse_qsa") && j["sparse_qsa"].is_string()) {
                        v68_cfg->sparse_qsa = j["sparse_qsa"].get<std::string>();
                    }
                    if (j.contains("base_dir") && j["base_dir"].is_string()) {
                        v68_cfg->base_dir = j["base_dir"].get<std::string>();
                    }
                    if (j.contains("omc_dir") && j["omc_dir"].is_string()) {
                        v68_cfg->omc_dir = j["omc_dir"].get<std::string>();
                    }
                    if (j.contains("decode_omc") && j["decode_omc"].is_string()) {
                        v68_cfg->decode_omc = j["decode_omc"].get<std::string>();
                    }
                    if (j.contains("dflash2_omc") && j["dflash2_omc"].is_string()) {
                        v68_cfg->dflash2_omc = j["dflash2_omc"].get<std::string>();
                    }
                    if (j.contains("ar_s1_omc") && j["ar_s1_omc"].is_string()) {
                        v68_cfg->ar_s1_omc = j["ar_s1_omc"].get<std::string>();
                    }
                    if (j.contains("pf70_hc_ap_omc") && j["pf70_hc_ap_omc"].is_string()) {
                        v68_cfg->pf70_hc_ap_omc = j["pf70_hc_ap_omc"].get<std::string>();
                    }
                    if (j.contains("pf70_gdn_ao_omc") && j["pf70_gdn_ao_omc"].is_string()) {
                        v68_cfg->pf70_gdn_ao_omc = j["pf70_gdn_ao_omc"].get<std::string>();
                    }
                    if (j.contains("pf70_qsa_ao_omc") && j["pf70_qsa_ao_omc"].is_string()) {
                        v68_cfg->pf70_qsa_ao_omc = j["pf70_qsa_ao_omc"].get<std::string>();
                    }
                    if (j.contains("pf70_ffn_moe_omc") && j["pf70_ffn_moe_omc"].is_string()) {
                        v68_cfg->pf70_ffn_moe_omc = j["pf70_ffn_moe_omc"].get<std::string>();
                    }
                    if (j.contains("pf70_df2_ctx_omc") && j["pf70_df2_ctx_omc"].is_string()) {
                        v68_cfg->pf70_df2_ctx_omc = j["pf70_df2_ctx_omc"].get<std::string>();
                    }
                    if (j.contains("pf70_outhc_lm_omc") && j["pf70_outhc_lm_omc"].is_string()) {
                        v68_cfg->pf70_outhc_lm_omc = j["pf70_outhc_lm_omc"].get<std::string>();
                    }
                    if (j.contains("dflash2_weight_dir") && j["dflash2_weight_dir"].is_string()) {
                        v68_cfg->dflash2_weight_dir = j["dflash2_weight_dir"].get<std::string>();
                    }
                    if (j.contains("sparse_indexer_path") && j["sparse_indexer_path"].is_string()) {
                        v68_cfg->sparse_indexer_path = j["sparse_indexer_path"].get<std::string>();
                    }
                    if (j.contains("scratch_dir") && j["scratch_dir"].is_string()) {
                        v68_cfg->scratch_dir = j["scratch_dir"].get<std::string>();
                    }
                    if (j.contains("enable_prefill_512") && j["enable_prefill_512"].is_boolean()) {
                        v68_cfg->enable_prefill_512 = j["enable_prefill_512"].get<bool>();
                    }
                    if (j.contains("enable_layer_major2") && j["enable_layer_major2"].is_boolean()) {
                        v68_cfg->enable_layer_major2 = j["enable_layer_major2"].get<bool>();
                    }
                    if (j.contains("enable_kv4_256k") && j["enable_kv4_256k"].is_boolean()) {
                        v68_cfg->enable_kv4_256k = j["enable_kv4_256k"].get<bool>();
                    }
                    if (j.contains("enable_freelong") && j["enable_freelong"].is_boolean()) {
                        v68_cfg->enable_freelong = j["enable_freelong"].get<bool>();
                    }
                    if (j.contains("enable_ngram_prematch") && j["enable_ngram_prematch"].is_boolean()) {
                        v68_cfg->enable_ngram_prematch = j["enable_ngram_prematch"].get<bool>();
                    }
                    if (j.contains("freelong_refresh") && j["freelong_refresh"].is_number_unsigned()) {
                        v68_cfg->freelong_refresh = j["freelong_refresh"].get<uint32_t>();
                    }
                    if (j.contains("offload_slots") && j["offload_slots"].is_number_unsigned()) {
                        v68_cfg->offload_slots = j["offload_slots"].get<uint32_t>();
                    }
                    if (j.contains("macro_cap") && j["macro_cap"].is_number_unsigned()) {
                        v68_cfg->macro_cap = j["macro_cap"].get<uint32_t>();
                    }
                    if (j.contains("cpu_moe_pct") && j["cpu_moe_pct"].is_number_unsigned()) {
                        v68_cfg->cpu_moe_pct = j["cpu_moe_pct"].get<uint32_t>();
                    }
                    if (j.contains("cpu_moe_workers") && j["cpu_moe_workers"].is_number_unsigned()) {
                        v68_cfg->cpu_moe_workers = j["cpu_moe_workers"].get<uint32_t>();
                    }
                    if (j.contains("ple_cache_pow2") && j["ple_cache_pow2"].is_number_unsigned()) {
                        v68_cfg->ple_cache_pow2 = j["ple_cache_pow2"].get<uint32_t>();
                    }
                    if (j.contains("ple_cache_ways") && j["ple_cache_ways"].is_number_unsigned()) {
                        v68_cfg->ple_cache_ways = j["ple_cache_ways"].get<uint32_t>();
                    }
                };
                const auto v68_it = mc.find("v68_config");
                if (v68_it != mc.end() && v68_it->is_object()) {
                    parseRunnerCfg(*v68_it);
                }
                const auto v70_it = mc.find("v70_config");
                if (v70_it != mc.end() && v70_it->is_object()) {
                    parseRunnerCfg(*v70_it);
                }
            }
        } catch (const std::exception& e) {
            CANN_LLM_LOGW("qwen4.meta: parse failed: %s", e.what());
            return false;
        }
    }
    if (!options.tokenizer_path.empty()) {
        cfg->tokenizer_file = options.tokenizer_path;
    }
    return !cfg->tokenizer_file.empty();
}

void ApplyOffloadSlotsEnv(Qwen4V68Config* cfg)
{
    if (cfg == nullptr) {
        return;
    }
    const char* raw = std::getenv("CANN_LM_QWEN4_OFFLOAD_SLOTS");
    if (raw == nullptr || raw[0] == '\0') {
        return;
    }
    std::string val(raw);
    while (!val.empty() && std::isspace(static_cast<unsigned char>(val.front()))) {
        val.erase(val.begin());
    }
    while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) {
        val.pop_back();
    }
    if (val.empty()) {
        return;
    }
    std::string lower = val;
    for (char& ch : lower) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (lower == "auto" || lower == "0") {
        cfg->offload_slots = 0u;
        CANN_LLM_LOGI("qwen4.init: CANN_LM_QWEN4_OFFLOAD_SLOTS=%s -> offload_slots=0 (auto)", val.c_str());
        return;
    }
    if (lower == "on" || lower == "true" || lower == "1" || lower == "offload" || lower == "w24") {
        cfg->offload_slots = 144u;
        CANN_LLM_LOGI("qwen4.init: CANN_LM_QWEN4_OFFLOAD_SLOTS=%s -> offload_slots=144 (streaming offload)",
                      val.c_str());
        return;
    }
    if (lower == "off" || lower == "false" || lower == "resident" || lower == "w32") {
        cfg->offload_slots = 256u;
        CANN_LLM_LOGI("qwen4.init: CANN_LM_QWEN4_OFFLOAD_SLOTS=%s -> offload_slots=256 (full resident)", val.c_str());
        return;
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(val.c_str(), &end, 10);
    if (end != nullptr && *end == '\0' && ((parsed >= 128ul && parsed <= 224ul) || parsed == 256ul)) {
        cfg->offload_slots = static_cast<uint32_t>(parsed);
        CANN_LLM_LOGI("qwen4.init: CANN_LM_QWEN4_OFFLOAD_SLOTS=%s -> offload_slots=%u", val.c_str(),
                      cfg->offload_slots);
        return;
    }
    CANN_LLM_LOGW("qwen4.init: ignoring invalid CANN_LM_QWEN4_OFFLOAD_SLOTS='%s' (expected auto|on|off|128..224|256)",
                  val.c_str());
}

} // namespace

struct Qwen4Full41PipelineExecutor::Impl {
    struct AsyncTask {
        Prompt prompt;
        SamplingParams sampling_params;
        RequestOptions request_options;
        StreamCallback callback;
        std::shared_ptr<RequestImpl> request;
    };

    TokenizerConfig tokenizer_config;
    std::unique_ptr<TokenizerBase> tokenizer;
    std::unique_ptr<Qwen4V68Runner> runner;
    std::string model_type = "qwen4_v70";
    int eos_id = 248046;
    int max_context = 262144;

    std::mutex context_mtx;
    std::mutex generate_mtx;
    std::set<ContextId> contexts;
    ContextId active_context{};
    uint64_t next_context_id = 1;
    std::atomic<bool> canceled{false};
    std::weak_ptr<RequestImpl> active_request;
    bool ready = false;

    std::mutex queue_mtx;
    std::condition_variable queue_cv;
    std::deque<AsyncTask> queue;
    bool stop_worker = false;
    ::cann_local_lm::qwen4::LargeStackThread worker;

    ~Impl()
    {
        {
            std::lock_guard<std::mutex> lk(queue_mtx);
            stop_worker = true;
            canceled.store(true, std::memory_order_release);
            for (auto& task : queue) {
                if (task.request) {
                    task.request->canceled.store(true, std::memory_order_release);
                    task.request->SetTerminal(RequestStatus::Canceled, FinishReason::Canceled);
                }
            }
            queue.clear();
        }
        {
            std::lock_guard<std::mutex> lk(context_mtx);
            if (auto req = active_request.lock()) {
                req->canceled.store(true, std::memory_order_release);
            }
        }
        queue_cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }

    void EnsureWorkerStartedLocked()
    {
        if (!worker.joinable()) {
            worker = ::cann_local_lm::qwen4::LargeStackThread([this] { WorkerLoop(); });
        }
    }

    void WorkerLoop()
    {
        for (;;) {
            AsyncTask task;
            {
                std::unique_lock<std::mutex> lk(queue_mtx);
                queue_cv.wait(lk, [this] { return stop_worker || !queue.empty(); });
                if (stop_worker && queue.empty()) {
                    return;
                }
                task = std::move(queue.front());
                queue.pop_front();
            }
            if (!task.request) {
                continue;
            }
            if (task.request->canceled.load(std::memory_order_acquire)) {
                task.request->SetTerminal(RequestStatus::Canceled, FinishReason::Canceled);
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(context_mtx);
                active_request = task.request;
            }
            task.request->status.store(RequestStatus::Prefilling, std::memory_order_release);
            Result result;
            std::vector<TokenId> prompt_token_ids;
            Status st = GenerateImpl(task.prompt, task.sampling_params, task.request_options, task.callback, &result,
                                     &task.request->canceled, &prompt_token_ids, &task.request->status);
            {
                std::lock_guard<std::mutex> lk(context_mtx);
                active_request.reset();
            }
            {
                std::lock_guard<std::mutex> lk(task.request->mtx);
                task.request->prompt_ids = std::move(prompt_token_ids);
                task.request->token_ids = std::move(result.token_ids);
                task.request->text = std::move(result.text);
            }
            if (st.IsCanceled() || task.request->canceled.load(std::memory_order_acquire)) {
                task.request->SetTerminal(RequestStatus::Canceled, FinishReason::Canceled);
            } else if (!st.ok()) {
                task.request->SetTerminal(RequestStatus::Failed, FinishReason::Error);
            } else {
                task.request->SetTerminal(RequestStatus::Completed, result.finish_reason);
            }
        }
    }

    Status Init(const ModelArtifact& artifact, const EngineOptions& options)
    {
        const std::string meta = ReadArtifactSource(artifact.meta_json);
        if (meta.empty()) {
            CANN_LLM_LOGE("qwen4.init: meta_json is empty");
            return Status::FAILURE;
        }
        Algorithm algorithm;
        Qwen4V68Config v68_cfg;
        int meta_max_ctx = 0;
        if (!ParseQwen4MetaConfig(meta, options, &tokenizer_config, &algorithm, &v68_cfg, &meta_max_ctx, &model_type)) {
            CANN_LLM_LOGE("qwen4.init: tokenizer config missing tokenizer_file");
            return Status::INVALID_ARGUMENT;
        }
        std::string meta_dir;
        if (!artifact.meta_json.path.empty()) {
            const size_t slash = artifact.meta_json.path.rfind('/');
            if (slash != std::string::npos) {
                meta_dir = artifact.meta_json.path.substr(0, slash);
            }
        }
        auto resolveRel = [&](std::string& p) {
            if (!p.empty() && p[0] != '/' && !meta_dir.empty()) {
                p = meta_dir + "/" + p;
            }
        };
        resolveRel(tokenizer_config.tokenizer_file);
        resolveRel(v68_cfg.base_dir);
        resolveRel(v68_cfg.omc_dir);
        resolveRel(v68_cfg.decode_omc);
        resolveRel(v68_cfg.dflash2_omc);
        resolveRel(v68_cfg.ar_s1_omc);
        resolveRel(v68_cfg.pf70_hc_ap_omc);
        resolveRel(v68_cfg.pf70_gdn_ao_omc);
        resolveRel(v68_cfg.pf70_qsa_ao_omc);
        resolveRel(v68_cfg.pf70_ffn_moe_omc);
        resolveRel(v68_cfg.pf70_df2_ctx_omc);
        resolveRel(v68_cfg.pf70_outhc_lm_omc);
        resolveRel(v68_cfg.dflash2_weight_dir);
        resolveRel(v68_cfg.sparse_indexer_path);
        resolveRel(v68_cfg.scratch_dir);
        Status tok_st = TokenizerFactory::create(algorithm, tokenizer_config, &tokenizer);
        if (!tok_st.ok() || !tokenizer || tokenizer->vocab_size() == 0) {
            CANN_LLM_LOGE("qwen4.init: tokenizer load failed (st=%d, file=%s)", tok_st.code,
                          tokenizer_config.tokenizer_file.c_str());
            return Status::FAILURE;
        }
        eos_id = tokenizer_config.eos_token_id >= 0 ? tokenizer_config.eos_token_id : 248046;

        std::string weight_dir = !artifact.decode_weight.empty() ? artifact.decode_weight : artifact.prefill_weight;
        if (weight_dir.empty()) {
            CANN_LLM_LOGE("qwen4.init: model_weight_dir_decode/prefill is empty");
            return Status::INVALID_ARGUMENT;
        }
        auto pathExists = [](const std::string& p) {
            if (p.empty())
                return false;
            std::ifstream f(p, std::ios::binary);
            return f.good();
        };
        std::string decode_omc;
        if (pathExists(artifact.decode_omc.path)) {
            decode_omc = artifact.decode_omc.path;
        } else if (pathExists(v68_cfg.decode_omc)) {
            decode_omc = v68_cfg.decode_omc;
        } else if (!meta_dir.empty() && pathExists(meta_dir + "/dec70_full41_s1_s8.omc")) {
            decode_omc = meta_dir + "/dec70_full41_s1_s8.omc";
        } else if (!artifact.decode_omc.path.empty()) {
            decode_omc = artifact.decode_omc.path;
        } else if (!v68_cfg.decode_omc.empty()) {
            decode_omc = v68_cfg.decode_omc;
        } else {
            decode_omc = artifact.prefill_omc.path;
        }
        if (decode_omc.empty()) {
            CANN_LLM_LOGE("qwen4.init: decode_omc path is empty");
            return Status::INVALID_ARGUMENT;
        }

        v68_cfg.decode_omc = decode_omc;
        if (v68_cfg.prefill_omc.empty() && pathExists(artifact.prefill_omc.path) &&
            artifact.prefill_omc.path != decode_omc) {
            v68_cfg.prefill_omc = artifact.prefill_omc.path;
        }
        v68_cfg.weight_dir = weight_dir;
        v68_cfg.eos_token_id = tokenizer_config.pad_token_id >= 0 ? tokenizer_config.pad_token_id : 248044;
        ApplyOffloadSlotsEnv(&v68_cfg);

        runner = std::make_unique<Qwen4V68Runner>();
        Status runner_st = runner->Init(v68_cfg);
        if (!runner_st.ok()) {
            CANN_LLM_LOGE("qwen4.init: v68 runner load failed (st=%d)", runner_st.code);
            return runner_st;
        }
        max_context = static_cast<int>(runner->MaxContext());
        if (meta_max_ctx > 0 && meta_max_ctx < max_context) {
            max_context = meta_max_ctx;
        }
        ready = true;
        CANN_LLM_LOGI("qwen4.init: v70 ready (tokenizer=%s eos=%d max_ctx=%d mode=%s weight_dir=%s)",
                      tokenizer_config.tokenizer_file.c_str(), eos_id, max_context, v68_cfg.decode_mode.c_str(),
                      weight_dir.c_str());
        return Status::SUCCESS;
    }

    Status GenerateImpl(const Prompt& prompt, const SamplingParams& /*sampling_params*/,
                        const RequestOptions& request_options, const StreamCallback& callback, Result* out,
                        std::atomic<bool>* req_cancel = nullptr, std::vector<TokenId>* prompt_ids_out = nullptr,
                        std::atomic<RequestStatus>* req_status = nullptr)
    {
        if (out == nullptr)
            return Status::INVALID_ARGUMENT;
        if (!ready)
            return Status::FAILURE;
        std::lock_guard<std::mutex> generate_lock(generate_mtx);
        {
            std::lock_guard<std::mutex> context_lock(context_mtx);
            if (!active_context || contexts.find(active_context) == contexts.end()) {
                return Status::INVALID_STATE;
            }
        }
        std::atomic<bool>* cancel_flag = req_cancel != nullptr ? req_cancel : &canceled;
        if (req_cancel == nullptr) {
            canceled.store(false, std::memory_order_release);
        }
        if (prompt.text.empty())
            return Status::INVALID_ARGUMENT;

        std::vector<int> prompt_ids;
        EncodeOptions encode_options;
        encode_options.add_special_tokens = false;
        Status st = tokenizer->encode(prompt.text, encode_options, &prompt_ids);
        if (!st.ok())
            return st;
        if (prompt_ids.empty())
            return Status::INVALID_ARGUMENT;

        int max_tokens = request_options.max_tokens > 0 ? request_options.max_tokens : 1024;
        const int max_allowed = max_context - static_cast<int>(prompt_ids.size()) - 16;
        if (max_allowed <= 0) {
            CANN_LLM_LOGE("qwen4.generate: prompt %zu exceeds context %d", prompt_ids.size(), max_context);
            return Status::INVALID_ARGUMENT;
        }
        if (max_tokens > max_allowed)
            max_tokens = max_allowed;

        std::vector<TokenId> stop_ids = request_options.stop_token_ids;
        if (eos_id >= 0)
            stop_ids.push_back(static_cast<TokenId>(eos_id));
        stop_ids.push_back(static_cast<TokenId>(248044));
        stop_ids.push_back(static_cast<TokenId>(248045));
        stop_ids.push_back(static_cast<TokenId>(248046));

        std::vector<TokenId> generated;
        std::vector<int> visible_tokens;
        std::vector<TokenId> prompt_token_ids(prompt_ids.begin(), prompt_ids.end());
        if (prompt_ids_out != nullptr) {
            *prompt_ids_out = prompt_token_ids;
        }
        std::string stop_string_text;
        bool stop_string_hit = false;
        bool stop_token_hit = false;

        std::function<bool(TokenId)> on_token = [&](TokenId token) {
            if (req_status != nullptr && generated.empty()) {
                req_status->store(RequestStatus::Decoding, std::memory_order_release);
            }
            generated.push_back(token);
            for (TokenId stop : stop_ids) {
                if (token == stop) {
                    stop_token_hit = true;
                    return true;
                }
            }
            visible_tokens.push_back(static_cast<int>(token));
            std::string piece;
            DecodeOptions piece_options;
            piece_options.skip_special_tokens = false;
            tokenizer->decode({static_cast<int>(token)}, piece_options, &piece);
            if (callback)
                callback(token, piece);
            if (!request_options.stop_strings.empty()) {
                std::string full;
                DecodeOptions full_options;
                full_options.skip_special_tokens = false;
                tokenizer->decode(visible_tokens, full_options, &full);
                for (const auto& stop : request_options.stop_strings) {
                    if (!stop.empty() && full.size() >= stop.size() &&
                        full.compare(full.size() - stop.size(), stop.size(), stop) == 0) {
                        stop_string_hit = true;
                        stop_string_text = full.substr(0, full.size() - stop.size());
                        return true;
                    }
                }
            }
            return false;
        };

        Qwen4V68Stats stats{};
        st = runner->Generate(prompt_token_ids, max_tokens, on_token, cancel_flag, nullptr, &stats);
        if (!st.ok())
            return st;

        std::string text;
        if (stop_string_hit) {
            text = stop_string_text;
        } else {
            DecodeOptions decode_options;
            decode_options.skip_special_tokens = false;
            tokenizer->decode(visible_tokens, decode_options, &text);
        }
        out->token_ids = generated;
        out->text = std::move(text);
        const bool is_canceled = cancel_flag->load(std::memory_order_acquire);
        if (is_canceled) {
            out->finish_reason = FinishReason::Canceled;
        } else if (stop_string_hit) {
            out->finish_reason = FinishReason::StopString;
        } else if (stop_token_hit) {
            out->finish_reason = FinishReason::StopToken;
        } else {
            out->finish_reason = FinishReason::MaxTokens;
        }
        CANN_LLM_LOGI("qwen4.generate: mode=%s prompt=%zu generated=%zu prefill=%.1fms decode=%.1fms (%.2f tok/s, "
                      "AL=%.3f, steps=%d)",
                      stats.active_mode.c_str(), prompt_ids.size(), generated.size(), stats.prefill_ms, stats.decode_ms,
                      stats.decode_tok_s, stats.mean_accept_len, stats.decode_steps);
#if defined(__OHOS__)
        (void)OH_LOG_Print(LOG_APP, LOG_INFO, 0x0010, "QWEN4_V70_STAT",
                           "mode=%{public}s prompt=%{public}zu gen=%{public}zu pf_ms=%{public}.2f dec_ms=%{public}.2f "
                           "dec_tps=%{public}.2f AL=%{public}.3f steps=%{public}d",
                           stats.active_mode.c_str(), prompt_ids.size(), generated.size(), stats.prefill_ms,
                           stats.decode_ms, stats.decode_tok_s, stats.mean_accept_len, stats.decode_steps);
#endif
        return is_canceled ? Status::CANCELED : Status::SUCCESS;
    }
};

Qwen4Full41PipelineExecutor::Qwen4Full41PipelineExecutor(const ModelArtifact& artifact, const EngineOptions& options)
    : impl_(std::make_unique<Impl>())
{
    init_status_ = impl_->Init(artifact, options);
    if (!init_status_.ok()) {
        CANN_LLM_LOGE("qwen4.pipeline: init failed (st=%d)", init_status_.code);
    }
}

Qwen4Full41PipelineExecutor::~Qwen4Full41PipelineExecutor() = default;

std::string Qwen4Full41PipelineExecutor::ModelType() const
{
    return impl_ ? impl_->model_type : std::string("qwen4_v70");
}

Status Qwen4Full41PipelineExecutor::CreateContext(Context* out)
{
    if (out == nullptr)
        return Status::INVALID_ARGUMENT;
    if (!impl_->ready)
        return Status::FAILURE;
    std::lock_guard<std::mutex> lock(impl_->context_mtx);
    ContextId id{impl_->next_context_id++};
    impl_->contexts.insert(id);
    *out = Context::CreateWithId(id);
    return Status::SUCCESS;
}

Status Qwen4Full41PipelineExecutor::DestroyContext(ContextId context_id)
{
    std::lock_guard<std::mutex> lock(impl_->context_mtx);
    impl_->contexts.erase(context_id);
    if (impl_->active_context == context_id)
        impl_->active_context = ContextId{};
    return Status::SUCCESS;
}

Status Qwen4Full41PipelineExecutor::SetContext(ContextId context_id)
{
    std::lock_guard<std::mutex> lock(impl_->context_mtx);
    if (impl_->contexts.find(context_id) == impl_->contexts.end())
        return Status::NOT_FOUND;
    impl_->active_context = context_id;
    return Status::SUCCESS;
}

Status Qwen4Full41PipelineExecutor::ConfigureContext(ContextId context_id, const ContextOptions&)
{
    std::lock_guard<std::mutex> lock(impl_->context_mtx);
    if (impl_->contexts.find(context_id) == impl_->contexts.end())
        return Status::NOT_FOUND;
    return Status::SUCCESS;
}

Status Qwen4Full41PipelineExecutor::CancelContext(ContextId context_id)
{
    std::lock_guard<std::mutex> lock(impl_->context_mtx);
    if (impl_->contexts.find(context_id) == impl_->contexts.end())
        return Status::NOT_FOUND;
    if (impl_->active_context == context_id) {
        impl_->canceled.store(true, std::memory_order_release);
        if (auto req = impl_->active_request.lock()) {
            req->canceled.store(true, std::memory_order_release);
        }
    }
    return Status::SUCCESS;
}

Status Qwen4Full41PipelineExecutor::Generate(const Prompt& prompt, const SamplingParams& sampling_params,
                                             const RequestOptions& request_options, Result* out)
{
    return impl_->GenerateImpl(prompt, sampling_params, request_options, {}, out);
}

Status Qwen4Full41PipelineExecutor::GenerateAsync(const Prompt& prompt, const SamplingParams& sampling_params,
                                                  const RequestOptions& request_options, RequestHandle* out,
                                                  StreamCallback callback)
{
    if (out == nullptr || prompt.text.empty())
        return Status::INVALID_ARGUMENT;
    if (!impl_->ready)
        return Status::FAILURE;
    {
        std::lock_guard<std::mutex> context_lock(impl_->context_mtx);
        if (!impl_->active_context || impl_->contexts.find(impl_->active_context) == impl_->contexts.end()) {
            return Status::INVALID_STATE;
        }
    }
    auto request = std::make_shared<RequestImpl>();
    request->sampling_params = sampling_params;
    request->max_tokens = request_options.max_tokens;
    request->stop_token_ids = request_options.stop_token_ids;
    request->stop_strings = request_options.stop_strings;
    request->callback = callback;
    request->io_budget = static_cast<std::size_t>(impl_->max_context);
    {
        std::lock_guard<std::mutex> lk(impl_->queue_mtx);
        if (impl_->stop_worker) {
            return Status::INVALID_STATE;
        }
        impl_->EnsureWorkerStartedLocked();
        impl_->queue.push_back(Impl::AsyncTask{prompt, sampling_params, request_options, std::move(callback), request});
    }
    impl_->queue_cv.notify_one();
    *out = RequestHandle(request);
    return Status::SUCCESS;
}

} // namespace cann_local_lm::engine
