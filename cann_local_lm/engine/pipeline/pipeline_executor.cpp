// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "pipeline/linear_checkpoints.h"
#include "pipeline/cache_compatibility.h"
#include "pipeline/pipeline_executor.h"
#include "pipeline/ple_embedding_table.h"
#if defined(CANN_LM_ENABLE_QWEN4_V68)
#include "qwen4/qwen4_pipeline.h"
#endif

#include "infra/env_utils.h"
#include "infra/log.h"
#include "infra/worker_affinity.h"
#include "utils/data_type_utils.h"
#include "utils/perf_timer.h" // NowUs/UsToMs：推理耗时观测（perf.* 协议见其头注释）

#include <nlohmann/json.hpp> // D-10：仅本 .cpp（编译约束）

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <future>
#if defined(__linux__) || defined(__OHOS__)
#include <fcntl.h>
#include <unistd.h>
#endif // std::async/future：L1 embedding 双段并行 + L5 tokenizer 并行（perf_optimize.md）
#include <type_traits>
#include <utility>

namespace cann_local_lm::engine {

// ── 构造 ──────────────────────────────────────────────────────────────────────
// SR20260903001：meta_json 解析为构造加载流程的内联步骤（D-10——无独立组件）。
// 全部解析知识收敛于本文件匿名命名空间；nlohmann 仅在此 TU。

namespace {

/// 内联解析步骤产出（D-10：pipeline 私有，非跨模块契约）
struct ParseOutcome {
    ModelConfig model;
    TokenizerConfig tokenizer;
    EmbeddingConfig embedding;
    int prefill_chunk_size = 1024; // prefill_len[0] > options.default_chunk_size > 1024
    int decode_batch_size = 4;     // options.max_batch_size_override > 0 ? override : 4
    bool model_parsed = false;     // model 段 Parsed（跨段取值面：pad/vocab/hidden）
    std::vector<std::string> warnings;
    // C-1 例外（D-1 温和口径）：meta_json 有供给意图（buffer/path/同名派生
    // 三通道任一命中）且关键内容坏——不可读/读空、JSON 语法非法、
    // model_config 段缺失或解析失败，构造函数以 `omc_configured &&
    // config_fatal` 为门升级构造失败（INVALID_ARGUMENT）；无意图
    // （stub / omc-only 工件）维持 D-16 降级口径。
    bool config_fatal = false;
    std::string fatal_reason;
};

/// 整型容错提取：JSON number 或数字字符串（"1" 与 1 等价，REQ-02）；其余 → nullopt
std::optional<long long> AsInt(const nlohmann::json& v)
{
    if (v.is_number_integer()) {
        return v.get<long long>();
    }
    if (v.is_string()) {
        try {
            return std::stoll(v.get<std::string>());
        } catch (...) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

/// meta_json 获取：buffer 优先（D-15）→ 显式路径 → omc 同名派生（D-17：按 path 字段，
/// 与加载优先级解耦）。nullopt = Absent。
std::optional<std::vector<char>> ResolveMetaJson(const ModelArtifact& artifact, std::string& how)
{
    auto read_file = [](const std::string& p) -> std::optional<std::vector<char>> {
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            return std::nullopt;
        }
        return std::vector<char>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    };
    if (artifact.meta_json.data.data != nullptr && artifact.meta_json.data.size > 0) {
        if (!artifact.meta_json.path.empty()) {
            CANN_LLM_LOGW("artifact.dual_state: meta_json buffer 优先，path 忽略（D-15）");
        }
        how = "buffer";
        const auto* p = static_cast<const char*>(artifact.meta_json.data.data);
        return std::vector<char>(p, p + artifact.meta_json.data.size);
    }
    if (!artifact.meta_json.path.empty()) {
        how = "path";
        return read_file(artifact.meta_json.path);
    }
    // 同名派生（prefill 图位优先；仅基于 path 字段——D-17）
    for (const ArtifactSource* omc : {&artifact.prefill_omc, &artifact.decode_omc}) {
        if (omc->path.empty()) {
            continue;
        }
        std::filesystem::path candidate(omc->path);
        candidate.replace_extension(".json");
        auto bytes = read_file(candidate.string());
        if (bytes) {
            how = "derived:" + candidate.string();
            return bytes;
        }
    }
    return std::nullopt;
}

std::string ResolveModelRelative(const ModelArtifact& artifact, const std::string& rel)
{
    if (rel.empty() || std::filesystem::path(rel).is_absolute()) {
        return rel;
    }
    auto dir_of = [](const std::string& p) -> std::string {
        return p.empty() ? std::string() : std::filesystem::path(p).parent_path().string();
    };
    std::string first_candidate;
    std::error_code ec;
    for (const std::string& base :
         {dir_of(artifact.meta_json.path), dir_of(artifact.prefill_omc.path), dir_of(artifact.decode_omc.path)}) {
        if (base.empty()) {
            continue;
        }
        const std::filesystem::path cand = std::filesystem::path(base) / rel;
        if (first_candidate.empty()) {
            first_candidate = cand.string();
        }
        if (std::filesystem::exists(cand, ec)) {
            return cand.string();
        }
    }
    if (std::filesystem::exists(rel, ec)) {
        return rel;
    }
    return first_candidate.empty() ? rel : first_candidate;
}

/// 桩等效默认：KV 形状参数缺省值（与旧硬编码现状逐值一致，TC_104 回归锚点）
constexpr int STUB_KV_HEADS = 4;
constexpr int STUB_HEAD_DIM = 8;

/// 桩默认（与变更前现状逐值一致，TC_104 回归锚点）
ModelConfig StubModelConfig()
{
    ModelConfig mc;
    mc.kv_cache_max_len = 16; // 现状 max_seq_len 桩值
    mc.num_hidden_layers = 2; // 现状 KV 池层数硬编码
    mc.num_attention_kv_heads = STUB_KV_HEADS;
    mc.num_attention_head_dims = STUB_HEAD_DIM;
    // batch_num=0（未供给，decode_batch_size 链回退）、kv_cache_type 空（消费点回退 FLOAT16）
    return mc;
}

template <typename T>
bool ReadIntegralField(const nlohmann::json& section, const char* key, T* out)
{
    const auto it = section.find(key);
    if (it == section.end() || it->is_null()) {
        return true;
    }
    const auto value = AsInt(*it);
    if (!value) {
        return false;
    }
    *out = static_cast<T>(*value);
    return true;
}

template <typename T>
bool ReadScalarField(const nlohmann::json& section, const char* key, T* out)
{
    const auto it = section.find(key);
    if (it == section.end() || it->is_null()) {
        return true;
    }
    if constexpr (std::is_same_v<T, std::string>) {
        if (!it->is_string()) {
            return false;
        }
    } else {
        static_assert(std::is_same_v<T, bool>);
        if (!it->is_boolean()) {
            return false;
        }
    }
    *out = it->get<T>();
    return true;
}

bool ReadIntArray(const nlohmann::json& section, const char* key, std::vector<int>* out)
{
    const auto it = section.find(key);
    if (it == section.end() || it->is_null()) {
        return true;
    }
    if (!it->is_array()) {
        return false;
    }
    for (const auto& item : *it) {
        const auto value = AsInt(item);
        if (!value) {
            return false;
        }
        out->push_back(static_cast<int>(*value));
    }
    return true;
}

bool ReadLayerTypes(const nlohmann::json& section, ModelConfig* model)
{
    const auto it = section.find("layer_types");
    if (it == section.end() || it->is_null()) {
        return true;
    }
    if (!it->is_array()) {
        return false;
    }
    std::vector<std::string> types;
    types.reserve(it->size());
    for (const auto& item : *it) {
        if (!item.is_string()) {
            return false;
        }
        auto type = item.get<std::string>();
        if (type != "full_attention" && type != "linear_attention" && type != "sliding_attention") {
            return false;
        }
        types.push_back(std::move(type));
    }
    if (static_cast<int>(types.size()) != model->num_hidden_layers) {
        return false;
    }
    model->layer_types = std::move(types);
    return true;
}

bool ReadCacheFields(const nlohmann::json& sec, ModelConfig* mc)
{
    mc->num_attention_kv_heads = STUB_KV_HEADS;
    mc->num_attention_head_dims = STUB_HEAD_DIM;
    return ReadIntegralField(sec, "num_attention_kv_heads", &mc->num_attention_kv_heads) &&
           ReadIntegralField(sec, "num_attention_head_dims", &mc->num_attention_head_dims) &&
           ReadIntegralField(sec, "batch_num", &mc->batch_num) &&
           ReadScalarField(sec, "kv_cache_type", &mc->kv_cache_type) &&
           ReadIntegralField(sec, "sliding_window", &mc->sliding_window) && mc->sliding_window >= 0 &&
           ReadIntegralField(sec, "sliding_window_head_dim", &mc->sliding_window_head_dim) &&
           mc->sliding_window_head_dim >= 0 &&
           SlidingHeadDimComboValid(mc->sliding_window, mc->sliding_window_head_dim, mc->prefill_len) &&
           ReadIntegralField(sec, "init_token_len", &mc->init_token_len) && mc->init_token_len >= 0 &&
           mc->init_token_len < mc->kv_cache_max_len;
}

bool ReadMRoPESection(const nlohmann::json& sec, std::array<int, 3>* out)
{
    if (!sec.contains("mrope_section") || sec["mrope_section"].is_null()) {
        return true;
    }
    const auto& arr = sec["mrope_section"];
    if (!arr.is_array() || arr.size() != 3) {
        return false;
    }
    std::array<int, 3> vals{};
    int sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        if (!arr[i].is_number_integer() || arr[i].is_boolean()) {
            return false;
        }
        const auto v = arr[i].get<int64_t>();
        if (v < 0 || v > 32) {
            return false;
        }
        vals[i] = static_cast<int>(v);
        sum += vals[i];
    }
    if (sum <= 0 || sum > 32) {
        return false;
    }
    *out = vals;
    return true;
}

bool ApplyQwen4ModelDefaults(const nlohmann::json& sec, ModelConfig& mc)
{
    if (mc.model_type == "qwen4") {
        mc.image_token_id = 248056;
        mc.video_token_id = 248057;
        mc.vision_start_token_id = 248053;
        mc.vision_end_token_id = 248054;
        mc.spatial_merge_size = 2;
        mc.mrope_section = {11, 11, 10};
        mc.mrope_interleaved = true;
    }
    if (sec.contains("mrope_interleaved") && !sec["mrope_interleaved"].is_null()) {
        if (!sec["mrope_interleaved"].is_boolean()) {
            return false;
        }
        mc.mrope_interleaved = sec["mrope_interleaved"].get<bool>();
    }
    return true;
}

bool ReadModelVisionFields(const nlohmann::json& sec, ModelConfig& mc)
{
    return ReadIntegralField(sec, "image_token_id", &mc.image_token_id) &&
           ReadIntegralField(sec, "video_token_id", &mc.video_token_id) &&
           ReadIntegralField(sec, "vision_start_token_id", &mc.vision_start_token_id) &&
           ReadIntegralField(sec, "vision_end_token_id", &mc.vision_end_token_id) &&
           ReadIntegralField(sec, "spatial_merge_size", &mc.spatial_merge_size) && mc.spatial_merge_size > 0 &&
           ReadMRoPESection(sec, &mc.mrope_section);
}

bool ReadModelCoreFields(const nlohmann::json& sec, ModelConfig& mc)
{
    return ReadIntegralField(sec, "hidden_size", &mc.hidden_size) &&
           ReadIntegralField(sec, "max_io_tokens", &mc.max_io_tokens) && mc.max_io_tokens > 0 &&
           ReadIntegralField(sec, "num_hidden_layers", &mc.num_hidden_layers) &&
           ReadIntegralField(sec, "pad_token_id", &mc.pad_token_id) &&
           ReadIntegralField(sec, "kv_cache_max_len", &mc.kv_cache_max_len) &&
           ReadIntegralField(sec, "vocab_size", &mc.vocab_size) &&
           ReadIntegralField(sec, "vocab_align_size", &mc.vocab_align_size) &&
           ReadIntArray(sec, "prefill_len", &mc.prefill_len) && ReadIntArray(sec, "decode_len", &mc.decode_len) &&
           ReadScalarField(sec, "kv_cache_format", &mc.kv_cache_format);
}

bool ReadModelFields(const nlohmann::json& sec, ModelConfig& mc)
{
    if (!ReadScalarField(sec, "model_type", &mc.model_type) || !ApplyQwen4ModelDefaults(sec, mc)) {
        return false;
    }
    return ReadModelVisionFields(sec, mc) && ReadModelCoreFields(sec, mc);
}

/// model_config 段 → ModelConfig。字段类型不符 / 容量非法 → false。
bool ParseModelSection(const nlohmann::json& sec, ModelConfig* out)
{
    ModelConfig mc;
    if (!ParseGraphExecutionInterface(sec, &mc.graph_execution) || !ReadModelFields(sec, mc)) {
        return false;
    }
    if (!ReadCacheFields(sec, &mc) || !ReadLayerTypes(sec, &mc) || mc.kv_cache_max_len <= 0 ||
        mc.num_hidden_layers <= 0 || mc.num_attention_kv_heads <= 0 || mc.num_attention_head_dims <= 0) {
        return false;
    }
    *out = mc;
    return true;
}

bool ReadSpecialTokens(const nlohmann::json& section, TokenizerConfig* tokenizer)
{
    const auto it = section.find("special_tokens");
    if (it == section.end() || it->is_null()) {
        return true;
    }
    if (!it->is_object()) {
        return false;
    }
    for (auto element = it->begin(); element != it->end(); ++element) {
        const auto value = AsInt(element.value());
        if (!value) {
            return false;
        }
        tokenizer->special_tokens[element.key()] = static_cast<int>(*value);
    }
    return true;
}

/// tokenizer_config 段 → TokenizerConfig（pad 跨段自 model 段快照）。
bool ParseTokenizerSection(const nlohmann::json& sec, int pad_from_model, TokenizerConfig* out)
{
    TokenizerConfig tk;
    if (!ReadScalarField(sec, "tokenizer_file", &tk.tokenizer_file) ||
        !ReadIntegralField(sec, "bos_token_id", &tk.bos_token_id) ||
        !ReadIntegralField(sec, "eos_token_id", &tk.eos_token_id) ||
        !ReadScalarField(sec, "bos_token", &tk.bos_token) || !ReadScalarField(sec, "eos_token", &tk.eos_token) ||
        !ReadScalarField(sec, "add_bos", &tk.add_bos) || !ReadScalarField(sec, "add_eos", &tk.add_eos) ||
        !ReadSpecialTokens(sec, &tk)) {
        return false;
    }
    tk.pad_token_id = pad_from_model;
    *out = tk;
    return true;
}

/// embedding_config 段 → EmbeddingConfig（vocab/hidden 跨段自 model 段；D-12 直参零中间结构）
bool ParseEmbeddingSection(const nlohmann::json& sec, size_t vocab, size_t hidden, EmbeddingConfig* out)
{
    auto get_str = [&sec](const char* key) -> std::optional<std::string> {
        auto it = sec.find(key);
        if (it == sec.end() || it->is_null()) {
            return std::string(); // 缺省 = 空串
        }
        if (!it->is_string()) {
            return std::nullopt; // 类型不符 = 段降级
        }
        return it->get<std::string>();
    };
    const auto weights = get_str("embedding_weights");
    const auto type = get_str("embedding_type");
    const auto stype = get_str("embedding_scale_type");
    const auto qmode = get_str("embedding_quant_mode");
    const auto lmode = get_str("embedding_load_mode");
    // per_layer_token_identity 读取类型（gemma4）：identity 表/identity scale 段
    // 均在 embedding_weights 单文件后段，启用由图工位判定。
    // identity scale 类型键仅规范拼写 token_identity_scale_type；缺键 →
    // FromSection 缺省 fp16，类型不符 → 段降级
    const auto identity_type = get_str("token_identity_type");
    const auto identity_stype = get_str("token_identity_scale_type");
    if (!weights || !type || !stype || !qmode || !lmode) {
        return false;
    }
    if (!identity_type || !identity_stype) {
        return false;
    }
    const EmbeddingConfig::SectionSpec spec{*weights,       *type,           *stype, *qmode, *lmode,
                                            *identity_type, *identity_stype, vocab,  hidden};
    return EmbeddingConfig::FromSection(spec, out).ok();
}

void ParseModelConfig(const nlohmann::json& doc, ParseOutcome& po)
{
    // model 段先行（跨段快照：pad/vocab/hidden）。
    // C-1：能走到此处 ⇒ meta_json 有供给意图且语法合法；
    // 关键段（model_config）缺失/为空/字段非法 ⇒ config_fatal——桩默认值
    // （kv_len=16、layers=2 等假配置）会在 Load/形状修正处批量爆炸，错误归因失真。
    auto mit = doc.find("model_config");
    if (mit != doc.end() && mit->is_object() && !mit->empty()) {
        po.model_parsed = ParseModelSection(*mit, &po.model);
        if (!po.model_parsed) {
            po.warnings.push_back("model_config: 字段类型非法或容量非法（kv_cache_max_len/num_hidden_layers ≤ 0）");
            po.config_fatal = true;
            po.fatal_reason = "model_config: 字段类型非法或容量非法";
        }
    } else {
        po.warnings.push_back("model_config: 段缺失或为空");
        po.config_fatal = true;
        po.fatal_reason = "model_config: 段缺失或为空";
    }
    if (!po.model_parsed) {
        po.model = StubModelConfig();
    }
}

void ParseTokenizerConfig(const nlohmann::json& doc, ParseOutcome& po)
{
    // tokenizer 段（pad 跨段：model 段 Parsed 才取值，否则 -1——F-02 段间影响）
    auto tit = doc.find("tokenizer_config");
    if (tit != doc.end() && tit->is_object() && !tit->empty()) {
        const int pad = po.model_parsed ? po.model.pad_token_id : -1;
        if (!ParseTokenizerSection(*tit, pad, &po.tokenizer)) {
            po.warnings.push_back("tokenizer_config: 字段类型非法");
            po.tokenizer = TokenizerConfig{};
        }
    } else {
        po.warnings.push_back("tokenizer_config: 段缺失或为空");
    }
}

void ParseEmbeddingConfig(const nlohmann::json& doc, ParseOutcome& po)
{
    // embedding 段（vocab/hidden 跨段：model 段 Parsed 取其值，否则 0——延迟失败 D-09#2）
    auto eit = doc.find("embedding_config");
    if (eit != doc.end() && eit->is_object() && !eit->empty()) {
        const size_t vocab = po.model_parsed ? po.model.vocab_size : 0;
        const size_t hidden = po.model_parsed ? static_cast<size_t>(po.model.hidden_size) : 0;
        // embedding_dequant_scale 键已废弃（embedding_weights 单文件含全部
        // scale 段）；残留非空 → WARN（仅诊断，不降段）
        auto stale = eit->find("embedding_dequant_scale");
        if (stale != eit->end() && stale->is_string() && !stale->get<std::string>().empty()) {
            po.warnings.push_back("embedding_config: embedding_dequant_scale 已废弃"
                                  "(embedding_weights 单文件含全部 scale 段)，该键被忽略");
        }
        if (!ParseEmbeddingSection(*eit, vocab, hidden, &po.embedding)) {
            po.warnings.push_back("embedding_config: 字段类型非法或枚举未知/配置矛盾");
            po.embedding = EmbeddingConfig{}; // tokenId 路径
        }
    } else {
        po.warnings.push_back("embedding_config: 段缺失或为空");
    }
}

/// 总步骤：获取 → 语法检查 → 三段解析（段间隔离）→ 优先级链。
/// 恒成功（任何失败 = 桩默认 + WARN——D-16 全量口径，含缺段/Absent）。
/// C-1 例外：有供给意图且关键内容坏 → config_fatal=true 交构造门控
/// （omc_configured 时致命）；返回值仍恒成功（解析观测点/Parsed* 不失效）。
ParseOutcome BuildFallbackConfigs(const EngineOptions& options, const char* why, bool meta_intent)
{
    ParseOutcome po;
    po.warnings.push_back(std::string("model_config: ") + why);
    po.warnings.push_back(std::string("tokenizer_config: ") + why);
    po.warnings.push_back(std::string("embedding_config: ") + why);
    if (meta_intent) {
        po.config_fatal = true;
        po.fatal_reason = why;
    }
    po.model = StubModelConfig();
    po.tokenizer = TokenizerConfig{};
    po.embedding = EmbeddingConfig{};
    po.prefill_chunk_size = options.default_chunk_size > 0 ? options.default_chunk_size : 1024;
    po.decode_batch_size = options.max_batch_size_override > 0 ? options.max_batch_size_override : 4;
    return po;
}

ParseOutcome ParseConfigs(const ModelArtifact& artifact, const EngineOptions& options)
{
    std::string how = "absent";
    auto bytes = ResolveMetaJson(artifact, how);
    CANN_LLM_LOGI("config.load.meta_json: source=%s", how.c_str());
    const bool meta_intent = (how != "absent");
    if (!bytes) {
        const char* why = meta_intent ? "meta_json 供给路径不可读" : "meta_json 不可得（双态空/路径缺失/派生不到）";
        return BuildFallbackConfigs(options, why, meta_intent);
    }
    if (bytes->empty()) {
        return BuildFallbackConfigs(options, "meta_json 为空", meta_intent);
    }
    nlohmann::json doc;
    try {
        doc = nlohmann::json::parse(*bytes);
    } catch (const std::exception&) {
        return BuildFallbackConfigs(options, "JSON 语法非法或顶层非 object", meta_intent);
    }
    if (!doc.is_object()) {
        return BuildFallbackConfigs(options, "JSON 语法非法或顶层非 object", meta_intent);
    }
    ParseOutcome po;
    ParseModelConfig(doc, po);
    ParseTokenizerConfig(doc, po);
    ParseEmbeddingConfig(doc, po);
    po.prefill_chunk_size = (po.model_parsed && !po.model.prefill_len.empty()) ?
                                po.model.prefill_len[0] :
                                (options.default_chunk_size > 0 ? options.default_chunk_size : 1024);
    po.decode_batch_size = (po.model_parsed && po.model.batch_num > 0) ?
                               po.model.batch_num :
                               (options.max_batch_size_override > 0 ? options.max_batch_size_override : 4);
    return po;
}

/// 枚举 → 字面量（仅用于调试打印）
const char* AlgorithmName(Algorithm a)
{
    switch (a) {
        case Algorithm::BPE:
            return "BPE";
        case Algorithm::MiniCPM:
            return "MiniCPM";
        case Algorithm::Qwen:
            return "Qwen";
        case Algorithm::SPM:
            return "SPM";
        default:
            return "unknown";
    }
}

/// tokenizer 创建（D-13/D-14：TokenizerConfig 直通零转换；算法经 options.tokenizer_type
/// 选择——ResolveTokenizerAlgorithm，取代原硬编码 BPE）
std::unique_ptr<TokenizerBase> MakeTokenizer(const TokenizerConfig& cfg, Algorithm algo)
{
    std::unique_ptr<TokenizerBase> tok;
    if (!cfg.tokenizer_file.empty()) {
        const std::int64_t start = NowUs();
        Status st = TokenizerFactory::create(algo, cfg, &tok);
        const std::int64_t elapsed = NowUs() - start;
        if (!st.ok()) {
            CANN_LLM_LOGW("loader.load.tokenizer: vocab load failed (st=%d, file=%s), tokenizer unset", st.code,
                          cfg.tokenizer_file.c_str());
            tok.reset(); // TC_107：置空不阻断
        } else {
            // 加载耗时观测（成功率上无业务意义，恒打；算法名归因快慢来源
            // （手写 BPE 逐条 merge / Qwen merges 排名表构造等）
            CANN_LLM_LOGI("perf.load.tokenizer: algorithm=%s vocab_size=%zu elapsed=%.3f ms", AlgorithmName(algo),
                          tok ? tok->vocab_size() : 0, UsToMs(elapsed));
        }
    } else {
        // 词表未供给：直构 not-ready 实例（special 通道仍接通；现状占位行为，TC_104）。
        // 按所选算法直构，保持实例类型与配置一致。
        Status ignored = Status::SUCCESS;
        switch (algo) {
            case Algorithm::MiniCPM:
                tok = std::make_unique<MiniCPMTokenizer>(cfg, &ignored);
                break;
            case Algorithm::Qwen:
                tok = std::make_unique<QwenTokenizer>(cfg, &ignored);
                break;
            case Algorithm::SPM:
                tok = std::make_unique<SPMTokenizer>(cfg, &ignored);
                break;
            case Algorithm::BPE:
                tok = std::make_unique<BPETokenizer>(cfg, &ignored);
                break;
            default:
                break;
        }
    }
    return tok;
}

/// EngineOptions.tokenizer_type → Algorithm（"BPE"|"Qwen"|"SPM"）。
/// 空 = 默认 BPE（保持既有行为）；未知值 WARN 后回退 BPE（降级不阻断口径）。
Algorithm ResolveTokenizerAlgorithm(const std::string& type)
{
    if (type.empty() || type == "BPE") {
        return Algorithm::BPE;
    }
    if (type == "MiniCPM") {
        return Algorithm::MiniCPM;
    }
    if (type == "Qwen") {
        return Algorithm::Qwen;
    }
    if (type == "SPM") {
        return Algorithm::SPM;
    }
    CANN_LLM_LOGW("config.load.tokenizer_type: unknown '%s', fallback BPE", type.c_str());
    return Algorithm::BPE;
}

/// ModelConfig.kv_cache_type（字符串）→ DataType。
/// 词表：小写简写（"fp16"/"fp32"，仓库惯例同 embedding_type）+ DataType 枚举名
/// （"FLOAT16"），匹配不区分大小写。
/// 空 = 默认 FLOAT16（KV cache 常规）；未知值 WARN 后回退 FLOAT16（降级不阻断口径，
/// 同 ResolveTokenizerAlgorithm）。
DataType ResolveKvCacheDtype(const std::string& type)
{
    if (type.empty()) {
        return DataType::FLOAT16;
    }
    std::string low = type;
    for (char& c : low) { // ASCII 小写化（dtype 名均为 ASCII）
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    static const struct {
        const char* name;
        DataType dt;
    } kDtypeMap[] = {
        {"bf16", DataType::BFLOAT16},
        {"bfloat16", DataType::BFLOAT16},
        {"fp16", DataType::FLOAT16},
        {"float16", DataType::FLOAT16},
        {"fp32", DataType::FLOAT32},
        {"float32", DataType::FLOAT32},
        // hiai::DataType：64 位浮点为 DOUBLE（无 FLOAT64 名）；无 UINT16/UINT64
        // （超出 hiai 词表 → 走下方 WARN + 回退 FLOAT16 的既有降级口径）。
        {"fp64", DataType::DOUBLE},
        {"float64", DataType::DOUBLE},
        {"double", DataType::DOUBLE},
        {"bool", DataType::BOOL},
        {"int8", DataType::INT8},
        {"int16", DataType::INT16},
        {"int32", DataType::INT32},
        {"int64", DataType::INT64},
        {"uint8", DataType::UINT8},
        {"uint32", DataType::UINT32},
    };
    for (const auto& e : kDtypeMap) {
        if (low == e.name) {
            return e.dt;
        }
    }
    CANN_LLM_LOGW("config.load.kv_cache_type: unknown '%s', fallback FLOAT16", type.c_str());
    return DataType::FLOAT16;
}

const char* EmbeddingTypeName(EmbeddingType t)
{
    switch (t) {
        case EmbeddingType::Fp32:
            return "Fp32";
        case EmbeddingType::Bf16:
            return "bf16";
        case EmbeddingType::Fp16:
            return "Fp16";
        case EmbeddingType::Int8:
            return "Int8";
        case EmbeddingType::Int4:
            return "Int4";
        default:
            return "unknown";
    }
}
const char* EmbeddingScaleTypeName(EmbeddingScaleType t)
{
    switch (t) {
        case EmbeddingScaleType::None:
            return "None";
        case EmbeddingScaleType::Fp32:
            return "Fp32";
        case EmbeddingScaleType::Fp16:
            return "Fp16";
        default:
            return "unknown";
    }
}
const char* EmbeddingQuantModeName(EmbeddingQuantMode m)
{
    switch (m) {
        case EmbeddingQuantMode::PerToken:
            return "PerToken";
        case EmbeddingQuantMode::PerGroup:
            return "PerGroup";
        default:
            return "unknown";
    }
}
const char* EmbeddingLoadModeName(EmbeddingLoadMode m)
{
    switch (m) {
        case EmbeddingLoadMode::InMemory:
            return "InMemory";
        case EmbeddingLoadMode::InFlash:
            return "InFlash";
        default:
            return "unknown";
    }
}

/// ── per_layer_token_identity 工位探针（gemma4，§5.2 行宽推导/互通校验共用；只读）──
struct SlotProbe {
    bool found = false; // 工位存在（执行器已 Load 且图带该输入；host stub → false）
    size_t width = 0;   // dims[2..] 尾维连乘（{batch, seq, W_tail...}，§3）
};

/// 自执行器输入工位探取 name 工位（不修改任何状态；任何不就绪 → found=false）。
SlotProbe ProbeInputSlot(const ModelExecutor& executor, const std::string& name)
{
    const auto& idx = executor.InputNameIndex();
    auto it = idx.find(name);
    if (it == idx.end()) {
        return {};
    }
    const auto& tensors = executor.InputTensors();
    if (it->second >= tensors.size() || !tensors[it->second]) {
        return {};
    }

    SlotProbe p;
    p.found = true;
    const auto& dims = tensors[it->second]->GetTensorDesc().dims;
    if (dims.size() > 2) {
        size_t w = 1;
        for (size_t i = 2; i < dims.size(); ++i) {
            if (dims[i] <= 0) {
                w = 0;
                break;
            }
            w *= static_cast<size_t>(dims[i]);
        }
        p.width = w;
    }
    return p;
}

void LogLayerTypes(const ModelConfig& model)
{
    size_t full = 0;
    size_t sliding = 0;
    size_t linear = 0;
    for (const auto& t : model.layer_types) {
        if (t == "linear_attention") {
            ++linear;
        } else if (t == "sliding_attention") {
            ++sliding;
        } else {
            ++full;
        }
    }
    if (model.layer_types.empty()) {
        CANN_LLM_LOGI("    layer_types             = absent");
    } else {
        CANN_LLM_LOGI("    layer_types             = [full×%zu, sliding×%zu, linear×%zu]", full, sliding, linear);
    }
}

void LogModelConfig(const ModelConfig& model)
{
    // ModelConfig
    CANN_LLM_LOGI("  --- ModelConfig ---");
    auto join = [](const std::vector<int>& v) -> std::string {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) {
                s += ",";
            }
            s += std::to_string(v[i]);
        }
        s += "]";
        return s;
    };
    CANN_LLM_LOGI("    hidden_size             = %d", model.hidden_size);
    CANN_LLM_LOGI("    max_io_tokens           = %d", model.max_io_tokens);
    CANN_LLM_LOGI("    model_type              = %s", model.model_type.c_str());
    CANN_LLM_LOGI("    num_hidden_layers       = %d", model.num_hidden_layers);
    CANN_LLM_LOGI("    pad_token_id            = %d", model.pad_token_id);
    CANN_LLM_LOGI("    vocab_size              = %zu", model.vocab_size);
    CANN_LLM_LOGI("    vocab_align_size        = %zu", model.vocab_align_size);
    CANN_LLM_LOGI("    kv_cache_max_len        = %d", model.kv_cache_max_len);
    CANN_LLM_LOGI("    kv_cache_format         = %s", model.kv_cache_format.c_str());
    CANN_LLM_LOGI("    num_attention_kv_heads  = %d", model.num_attention_kv_heads);
    CANN_LLM_LOGI("    num_attention_head_dims = %d", model.num_attention_head_dims);
    CANN_LLM_LOGI("    batch_num               = %d", model.batch_num);
    CANN_LLM_LOGI("    kv_cache_type           = %s", model.kv_cache_type.c_str());
    CANN_LLM_LOGI("    sliding_window          = %d", model.sliding_window);
    CANN_LLM_LOGI("    sliding_window_head_dim = %d", model.sliding_window_head_dim);
    CANN_LLM_LOGI("    init_token_len          = %d", model.init_token_len);
    LogLayerTypes(model);
    CANN_LLM_LOGI("    prefill_len             = %s", join(model.prefill_len).c_str());
    CANN_LLM_LOGI("    decode_len              = %s", join(model.decode_len).c_str());
}

void LogTokenizerConfig(const TokenizerConfig& tokenizer)
{
    // TokenizerConfig
    CANN_LLM_LOGI("  --- TokenizerConfig ---");
    CANN_LLM_LOGI("    tokenizer_file     = %s", tokenizer.tokenizer_file.c_str());
    CANN_LLM_LOGI("    bos_token_id       = %d", tokenizer.bos_token_id);
    CANN_LLM_LOGI("    eos_token_id       = %d", tokenizer.eos_token_id);
    CANN_LLM_LOGI("    pad_token_id       = %d", tokenizer.pad_token_id);
    CANN_LLM_LOGI("    unk_token_id       = %d", tokenizer.unk_token_id);
    CANN_LLM_LOGI("    add_bos            = %d", tokenizer.add_bos ? 1 : 0);
    CANN_LLM_LOGI("    add_eos            = %d", tokenizer.add_eos ? 1 : 0);
    CANN_LLM_LOGI("    bos_token          = %s", tokenizer.bos_token.c_str());
    CANN_LLM_LOGI("    eos_token          = %s", tokenizer.eos_token.c_str());
    CANN_LLM_LOGI("    special_tokens_count = %zu", tokenizer.special_tokens.size());
    if (!tokenizer.special_tokens.empty()) {
        for (const auto& [k, v] : tokenizer.special_tokens) {
            CANN_LLM_LOGI("      special_token: %s -> %d", k.c_str(), v);
        }
    }
}

void LogEmbeddingConfig(const EmbeddingConfig& embedding)
{
    // EmbeddingConfig
    CANN_LLM_LOGI("  --- EmbeddingConfig ---");
    CANN_LLM_LOGI("    table_path   = %s", embedding.table_path.c_str());
    CANN_LLM_LOGI("    table_type   = %s", EmbeddingTypeName(embedding.table_type));
    CANN_LLM_LOGI("    scale_type   = %s", EmbeddingScaleTypeName(embedding.scale_type));
    CANN_LLM_LOGI("    quant_mode   = %s", EmbeddingQuantModeName(embedding.quant_mode));
    CANN_LLM_LOGI("    group_size   = %zu", embedding.group_size);
    CANN_LLM_LOGI("    vocab_size   = %zu", embedding.vocab_size);
    CANN_LLM_LOGI("    hidden_dim   = %zu", embedding.hidden_dim);
    CANN_LLM_LOGI("    load_mode    = %s", EmbeddingLoadModeName(embedding.load_mode));
    // per_layer_token_identity（gemma4；embedding_weights 单文件后段，
    // 读取类型两项；启用与否依图工位，InitEmbedding_ 加载期观测）
    CANN_LLM_LOGI("    identity_type        = %s", EmbeddingTypeName(embedding.token_identity_type));
    CANN_LLM_LOGI("    identity_scale_type  = %s", EmbeddingScaleTypeName(embedding.token_identity_scale_type));
}

} // namespace

// ── 内联解析步骤产物（私有嵌套结构，.cpp 内定义——D-10）────────────────────────
struct AutoregressivePipelineExecutor::ParsedConfigs {
    ModelConfig model;
    TokenizerConfig tokenizer;
    EmbeddingConfig embedding;
    Algorithm algorithm = Algorithm::BPE;        // options.tokenizer_type 解析（空 → BPE）
    DataType kv_cache_dtype = DataType::FLOAT16; // kv_cache_type 解析终值
    int prefill_chunk_size = 1024;
    int decode_batch_size = 4;
    // C-1：meta_json 有意图且关键内容坏（构造门控经 omc_configured，见 ParseOutcome）
    bool config_fatal = false;
    std::string fatal_reason;
};

std::unique_ptr<AutoregressivePipelineExecutor::ParsedConfigs> AutoregressivePipelineExecutor::BuildParsedConfigs(
    const ModelArtifact& artifact, const EngineOptions& options)
{
    // ① 解析步骤（恒成功；降级 WARN 逐条落日志——D-16 全量口径）
    ParseOutcome po = ParseConfigs(artifact, options);
    for (const auto& w : po.warnings) {
        CANN_LLM_LOGW("config.load.section: %s", w.c_str());
    }
    auto pc = std::make_unique<ParsedConfigs>();
    pc->model = po.model;
    pc->tokenizer = po.tokenizer;
    pc->embedding = po.embedding;
    pc->prefill_chunk_size = po.prefill_chunk_size;
    pc->decode_batch_size = po.decode_batch_size;
    pc->config_fatal = po.config_fatal; // C-1：三段 WARN 照发，门控在构造
    pc->fatal_reason = po.fatal_reason;
    pc->embedding.table_path = ResolveModelRelative(artifact, pc->embedding.table_path);
    pc->tokenizer.tokenizer_file = ResolveModelRelative(artifact, pc->tokenizer.tokenizer_file);
    // options 层覆盖（EngineOptions 显式供给优先于 meta_json）：
    // tokenizer_path 非空 → 覆盖 tokenizer_file（词表供给的第二通道，优先级高）；
    // tokenizer_type → 算法选择（空 = BPE 默认，未知 = WARN 回退）。
    if (!options.tokenizer_path.empty()) {
        pc->tokenizer.tokenizer_file = options.tokenizer_path;
    }
    pc->algorithm = ResolveTokenizerAlgorithm(options.tokenizer_type);
    // kv_cache_type 解析终值（空/未知回退 FLOAT16；KvCachePool 构造消费）
    pc->kv_cache_dtype = ResolveKvCacheDtype(po.model.kv_cache_type);
    return pc;
}

void AutoregressivePipelineExecutor::LogConfigs() const
{
    // 调试观测点：完整打印解析后的 ParsedConfigs
    CANN_LLM_LOGI("=== ParsedConfigs ===");
    CANN_LLM_LOGI("  prefill_chunk_size = %d", parsed_->prefill_chunk_size);
    CANN_LLM_LOGI("  decode_batch_size  = %d", parsed_->decode_batch_size);
    CANN_LLM_LOGI("  algorithm          = %s", AlgorithmName(parsed_->algorithm));
    CANN_LLM_LOGI("  kv_cache_dtype     = %s", DataTypeName(parsed_->kv_cache_dtype));
    LogModelConfig(parsed_->model);
    LogTokenizerConfig(parsed_->tokenizer);
    LogEmbeddingConfig(parsed_->embedding);
    CANN_LLM_LOGI("=== End ParsedConfigs ===");
}

void AutoregressivePipelineExecutor::InitializePools()
{
    // ③ KV 池对象定容（T1：tensor 显存创建后移——Cache_pool_simplify.md）：
    //    构造期仅层表/槽位记账 + HF 期望值预计算（R3 比对值，meta 权威量：
    //    层表 layer_types / 槽数 batch_num 链 / 光标容量 kv_cache_max_len /
    //    期望 heads/head_dims/sliding_window），不申请 tensor；tensor 由首个
    //    执行器 Load 按 om 图工位 desc 惰性创建（R1，创建即清零），双图一致性
    //    由 EnsureKvTensor R2 把关。kv_cache_type 降级纯观测（LogParsedConfigs
    //    照打，不再构造消费——om dtype 为唯一权威）。
    kv_pool_ = std::make_shared<KvCachePool>(
        parsed_->decode_batch_size, parsed_->model.kv_cache_max_len, parsed_->model.num_hidden_layers,
        parsed_->model.num_attention_kv_heads, parsed_->model.num_attention_head_dims, parsed_->model.layer_types,
        parsed_->model.sliding_window, parsed_->model.init_token_len, PrefillMaxLen(parsed_->model.prefill_len),
        parsed_->model.sliding_window_head_dim);
    assembler_ = std::make_shared<InputAssembler>(kv_pool_, parsed_->decode_batch_size, parsed_->model.sliding_window,
                                                  PrefillMaxLen(parsed_->model.prefill_len),
                                                  parsed_->model.sliding_window_head_dim);
    static_cast<void>(prefill_executor_.AttachPool(kv_pool_));
    static_cast<void>(prefill_executor_.AttachAssembler(assembler_));
    static_cast<void>(decode_executor_.AttachPool(kv_pool_));
    static_cast<void>(decode_executor_.AttachAssembler(assembler_));
    static_cast<void>(verify_executor_.AttachPool(kv_pool_));
    static_cast<void>(verify_executor_.AttachAssembler(assembler_));
    const auto linear_layers = static_cast<int>(
        std::count(parsed_->model.layer_types.begin(), parsed_->model.layer_types.end(), "linear_attention"));
    if (linear_layers > 0) {
        state_pool_ = std::make_shared<LinearStatePool>(parsed_->model.layer_types);
        state_checkpoints_ = std::make_unique<StateCheckpointStore>(StateCheckpointStore::ConfigFromEnv());
        static_cast<void>(prefill_executor_.AttachStatePool(state_pool_));
        static_cast<void>(decode_executor_.AttachStatePool(state_pool_));
        static_cast<void>(verify_executor_.AttachStatePool(state_pool_));
    }
}

uint32_t AutoregressivePipelineExecutor::SharedWeightsId(const ModelArtifact& artifact) const
{
    uint32_t prefill_model_id = 0;
    if (artifact.isEnableSharedWeight) {
        prefill_model_id = prefill_executor_.ModelId();
        if (prefill_model_id == 0) {
            CANN_LLM_LOGW("pipeline.init: prefill ModelId()==0, decode/mtp3 skips share-weights binding");
        }
    } else {
        CANN_LLM_LOGI("pipeline.init: sharedWeight not enabled, prefill_model_id keeps 0");
    }
    return prefill_model_id;
}

static bool CanReuseDecodeBindings(const std::map<std::string, GraphProfile>& profiles)
{
    const auto decode_profile = profiles.find("decode");
    const auto verify_profile = profiles.find("verify");
    const auto same_bindings = [](const std::vector<TensorBinding>& left, const std::vector<TensorBinding>& right) {
        if (left.size() != right.size()) {
            return false;
        }
        for (std::size_t i = 0; i < left.size(); ++i) {
            if (left[i].source != right[i].source || left[i].name != right[i].name || left[i].shape != right[i].shape ||
                left[i].data_type != right[i].data_type || left[i].cpu_read != right[i].cpu_read) {
                return false;
            }
        }
        return true;
    };
    const bool same_profile = decode_profile != profiles.end() && verify_profile != profiles.end() &&
                              decode_profile->second.input_assembly == verify_profile->second.input_assembly &&
                              decode_profile->second.resident_kv == verify_profile->second.resident_kv &&
                              decode_profile->second.kv_capacity == verify_profile->second.kv_capacity &&
                              decode_profile->second.trailing_taps == verify_profile->second.trailing_taps &&
                              same_bindings(decode_profile->second.inputs, verify_profile->second.inputs) &&
                              same_bindings(decode_profile->second.outputs, verify_profile->second.outputs);
    return same_profile;
}

namespace {

struct ExtraPrefillCandidate {
    std::string path;
    int hint_rows = 0;
    bool exact_hint = false;
    bool is_large = false;
};

bool RegularNonEmptyFile(const std::string& path)
{
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec) {
        return false;
    }
    const auto sz = std::filesystem::file_size(path, ec);
    return !ec && sz > 0;
}

bool PathsReferToSameFile(const std::string& a, const std::string& b)
{
    if (a == b) {
        return true;
    }
    const std::filesystem::path pa = std::filesystem::path(a).lexically_normal();
    const std::filesystem::path pb = std::filesystem::path(b).lexically_normal();
    if (pa == pb) {
        return true;
    }
    std::error_code ec;
    return std::filesystem::equivalent(pa, pb, ec) && !ec;
}

int InferPrefillRowsFromFilename(const std::string& path)
{
    const std::string stem = std::filesystem::path(path).stem().string();
    const std::size_t sep = stem.find_last_of('_');
    if (sep != std::string::npos && sep + 1 < stem.size()) {
        std::size_t pos = sep + 1;
        if (stem[pos] == 's' || stem[pos] == 'S') {
            ++pos;
        }
        if (pos < stem.size() && std::all_of(stem.begin() + static_cast<std::ptrdiff_t>(pos), stem.end(),
                                             [](unsigned char c) { return std::isdigit(c) != 0; })) {
            const long v = std::strtol(stem.c_str() + pos, nullptr, 10);
            if (v > 1 && v <= 65536) {
                return static_cast<int>(v);
            }
        }
    }
    for (int known : {8192, 4096, 2048, 1024, 512, 256, 128}) {
        if (stem.find(std::to_string(known)) != std::string::npos) {
            return known;
        }
    }
    return 0;
}

void AddPrefillCandidate(const std::string& base_path, const ExtraPrefillCandidate& cand,
                         std::vector<ExtraPrefillCandidate>& out)
{
    if (!RegularNonEmptyFile(cand.path) || PathsReferToSameFile(cand.path, base_path)) {
        return;
    }
    const std::string norm = std::filesystem::path(cand.path).lexically_normal().string();
    for (const auto& existing : out) {
        if (PathsReferToSameFile(existing.path, norm)) {
            return;
        }
    }
    out.push_back(ExtraPrefillCandidate{norm, cand.hint_rows, cand.exact_hint, cand.is_large});
}

std::vector<int> BuildCandidatePrefillWidths(const ModelConfig& model)
{
    std::vector<int> widths = {128, 256, 512, 1024, 2048, 4096, 8192};
    for (int p : model.prefill_len) {
        if (p > 1) {
            widths.push_back(p);
        }
    }
    std::sort(widths.begin(), widths.end());
    widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
    return widths;
}

void DiscoverLargePrefillCandidates(const std::string& base_path, const std::filesystem::path& dir,
                                    const std::vector<int>& widths, int base_rows,
                                    std::vector<ExtraPrefillCandidate>& out)
{
    const char* disable_large = GetEnvWithFallback("CANN_LM_DISABLE_PREFILL_LARGE", "CANN_LLM_DISABLE_PREFILL_LARGE");
    if (disable_large != nullptr && std::strcmp(disable_large, "1") == 0) {
        return;
    }
    const char* env_large = GetEnvWithFallback("CANN_LM_PREFILL_LARGE_OMC", "CANN_LLM_PREFILL_LARGE_OMC");
    if (env_large != nullptr && env_large[0] != '\0') {
        const int inferred = InferPrefillRowsFromFilename(env_large);
        const int hint = (inferred > base_rows) ? inferred : std::max(8192, base_rows * 2);
        AddPrefillCandidate(base_path, {env_large, hint, inferred > base_rows, /*is_large=*/true}, out);
        return;
    }
    AddPrefillCandidate(base_path,
                        {(dir / "prefill_large.omc").string(), std::max(8192, base_rows * 2), false, /*is_large=*/true},
                        out);
    for (int w : widths) {
        if (w <= base_rows) {
            continue;
        }
        AddPrefillCandidate(
            base_path, {(dir / ("prefill_s" + std::to_string(w) + ".omc")).string(), w, true, /*is_large=*/true}, out);
        AddPrefillCandidate(
            base_path, {(dir / ("prefill_" + std::to_string(w) + ".omc")).string(), w, true, /*is_large=*/true}, out);
    }
}

void DiscoverSmallPrefillCandidates(const std::string& base_path, const std::filesystem::path& dir,
                                    const std::vector<int>& widths, int base_rows,
                                    std::vector<ExtraPrefillCandidate>& out)
{
    const char* disable_small = GetEnvWithFallback("CANN_LM_DISABLE_PREFILL_SMALL", "CANN_LLM_DISABLE_PREFILL_SMALL");
    if (disable_small != nullptr && std::strcmp(disable_small, "1") == 0) {
        return;
    }
    const char* env_small = GetEnvWithFallback("CANN_LM_PREFILL_SMALL_OMC", "CANN_LLM_PREFILL_SMALL_OMC");
    const char* env_sub = std::getenv("CANN_LM_PREFILL_SUB_OMC");
    const bool has_env_small = (env_small != nullptr && env_small[0] != '\0') ||
                               (env_sub != nullptr && env_sub[0] != '\0');
    if (env_small != nullptr && env_small[0] != '\0') {
        const int inferred = InferPrefillRowsFromFilename(env_small);
        const bool valid_inferred = (inferred > 1 && inferred < base_rows);
        const int hint = valid_inferred ? inferred : std::min(512, std::max(128, base_rows / 2));
        AddPrefillCandidate(base_path, {env_small, hint, valid_inferred, /*is_large=*/false}, out);
    }
    if (env_sub != nullptr && env_sub[0] != '\0') {
        const int inferred = InferPrefillRowsFromFilename(env_sub);
        const bool valid_inferred = (inferred > 1 && inferred < base_rows);
        AddPrefillCandidate(base_path, {env_sub, valid_inferred ? inferred : 0, valid_inferred, /*is_large=*/false},
                            out);
    }
    if (has_env_small) {
        return;
    }
    AddPrefillCandidate(
        base_path,
        {(dir / "prefill_small.omc").string(), std::min(512, std::max(128, base_rows / 2)), false, /*is_large=*/false},
        out);
    for (int w : widths) {
        if (w >= base_rows) {
            continue;
        }
        AddPrefillCandidate(
            base_path, {(dir / ("prefill_s" + std::to_string(w) + ".omc")).string(), w, true, /*is_large=*/false}, out);
        AddPrefillCandidate(
            base_path, {(dir / ("prefill_" + std::to_string(w) + ".omc")).string(), w, true, /*is_large=*/false}, out);
    }
}

std::vector<ExtraPrefillCandidate> DiscoverExtraPrefillCandidates(const ModelArtifact& artifact,
                                                                  const ModelConfig& model, int base_rows)
{
    std::vector<ExtraPrefillCandidate> out;
    if (artifact.prefill_omc.path.empty() || base_rows <= 0) {
        return out;
    }
    const std::filesystem::path dir = std::filesystem::path(artifact.prefill_omc.path).parent_path();
    const std::vector<int> widths = BuildCandidatePrefillWidths(model);
    DiscoverLargePrefillCandidates(artifact.prefill_omc.path, dir, widths, base_rows, out);
    DiscoverSmallPrefillCandidates(artifact.prefill_omc.path, dir, widths, base_rows, out);
    return out;
}

DSparkConfig BuildSpeculativeConfig(const ModelArtifact& artifact)
{
    DSparkConfig spec_cfg;
    spec_cfg.enabled = true;
    spec_cfg.verify_omc = artifact.speculative.verify_omc;
    spec_cfg.verify_weight = artifact.speculative.verify_weight;
    spec_cfg.draft_omc = artifact.speculative.draft_omc;
    spec_cfg.draft_weight = artifact.speculative.draft_weight;
    spec_cfg.context_omc = artifact.speculative.context_omc;
    spec_cfg.context_weight = artifact.speculative.context_weight;
    spec_cfg.context_prefill_omc = artifact.speculative.context_prefill_omc;
    spec_cfg.markov_w1_path = artifact.speculative.markov_w1;
    spec_cfg.markov_w2_path = artifact.speculative.markov_w2;
    spec_cfg.config_json_path = artifact.speculative.dspark_config_json;
    spec_cfg.verify_len = artifact.speculative.verify_len;
    spec_cfg.spec_max_prompt = artifact.speculative.spec_max_prompt;
    spec_cfg.ngram_n = artifact.speculative.ngram_n;
    return spec_cfg;
}

} // namespace

void AutoregressivePipelineExecutor::UnloadAllExecutors() noexcept
{
    if (active_speculator_ != nullptr) {
        active_speculator_->Unload();
        active_speculator_ = nullptr;
    } else {
        mtp3_.Unload();
    }
    scheduler_.ClearPrefillBuckets();
    static_cast<void>(verify_executor_.Unload());
    static_cast<void>(decode_executor_.Unload());
    for (auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor != nullptr) {
            static_cast<void>(bucket.executor->Unload());
        }
    }
    extra_prefill_buckets_.clear();
    static_cast<void>(prefill_executor_.Unload());
}

namespace {

bool ProfileMatchesHintRows(const GraphProfile& sp, int hint_rows)
{
    for (const auto& binding : sp.inputs) {
        const std::size_t rank = binding.shape.size();
        const std::size_t seq_axis = (rank == 1U) ? 0U : (rank == 4U ? 2U : 1U);
        if (seq_axis < rank && binding.shape[seq_axis] == hint_rows) {
            return true;
        }
    }
    return false;
}

void ConfigureBucketProfile(ModelConfig& mc, int base_rows, int hint_rows, bool is_large)
{
    const auto pf = mc.graph_execution.profiles.find("prefill");
    if (!is_large) {
        mc.graph_role = "sub_prefill";
        const bool has_sub = mc.graph_execution.profiles.count("sub_prefill") > 0;
        const bool need_derive = !has_sub ||
                                 (hint_rows > 0 &&
                                  !ProfileMatchesHintRows(mc.graph_execution.profiles.at("sub_prefill"), hint_rows));
        if (need_derive && pf != mc.graph_execution.profiles.end() && hint_rows > 0) {
            mc.graph_execution.profiles["sub_prefill"] = DeriveSubPrefillProfile(pf->second, base_rows, hint_rows);
        }
    } else {
        mc.graph_role = "prefill";
        if (pf != mc.graph_execution.profiles.end() && hint_rows > 0 && hint_rows != base_rows) {
            pf->second = DeriveSubPrefillProfile(pf->second, base_rows, hint_rows);
        }
    }
    if (hint_rows > 0) {
        mc.prefill_len = {hint_rows};
    }
}

int ProbeInputTensorRows(const ModelExecutor& exec, const char* name)
{
    const auto& idx = exec.InputNameIndex();
    const auto& ins = exec.InputTensors();
    const auto it = idx.find(name);
    if (it == idx.end() || it->second >= ins.size() || !ins[it->second]) {
        return 0;
    }
    const auto& dims = ins[it->second]->GetTensorDesc().dims;
    if (dims.size() >= 3 && dims[1] > 1) {
        return static_cast<int>(dims[1]);
    }
    if (dims.size() == 2) {
        return dims[0] > 1 ? static_cast<int>(dims[0]) : (dims[1] > 1 ? static_cast<int>(dims[1]) : 0);
    }
    return (dims.size() == 1 && dims[0] > 1) ? static_cast<int>(dims[0]) : 0;
}

int DetectBucketRows(const ModelExecutor& exec, int base_rows, int hint_rows, bool is_large)
{
    auto valid = [is_large, base_rows](int r) { return is_large ? (r > base_rows) : (r > 1 && r < base_rows); };
    int detected = (exec.SeqLen() > 0) ? exec.SeqLen() : hint_rows;
    if (valid(detected)) {
        return detected;
    }
    for (const char* nm : {"input_embed", "embeddings", "ple_embedding", "position_ids"}) {
        const int r = ProbeInputTensorRows(exec, nm);
        if (valid(r)) {
            return r;
        }
    }
    return 0;
}

std::size_t ResolveMinLargePrefill(const std::vector<int>& profiles, int main_seq, bool early_exit_buckets)
{
    if (profiles.size() < 2) {
        return 0;
    }
    const int largest = profiles[0];
    const int second_largest = profiles[1];
    if (!(largest > main_seq || (largest >= 4096 && largest >= second_largest * 2))) {
        return 0;
    }
    std::size_t min_large = 0;
    if (!early_exit_buckets) {
        min_large = std::max<std::size_t>(static_cast<std::size_t>(second_largest) + 1u,
                                          static_cast<std::size_t>(largest) * 3u / 4u);
    }
    if (const char* env_min = GetEnvWithFallback("CANN_LM_PREFILL_LARGE_MIN_TOKENS",
                                                 "CANN_LLM_PREFILL_LARGE_MIN_TOKENS");
        env_min && env_min[0] != '\0') {
        const long v = std::strtol(env_min, nullptr, 10);
        const int floor_seq = (largest > main_seq) ? main_seq : second_largest;
        if (v > floor_seq) {
            min_large = static_cast<std::size_t>(v);
        }
    }
    return min_large;
}

bool SharePrefillIoEnabled() noexcept
{
    const char* env = GetEnvWithFallback("CANN_LM_SHARE_PREFILL_IO", "CANN_LLM_SHARE_PREFILL_IO");
    return !(env != nullptr && std::strcmp(env, "0") == 0);
}

void CollectPrefillSharedIo(const ModelExecutor& exec,
                            std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& ext_in,
                            std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& ext_out)
{
    ext_in.clear();
    ext_out.clear();
    const auto& idx = exec.InputNameIndex();
    const auto& ins = exec.InputTensors();
    for (const char* name : {"input_embed", "embeddings", "ple_embedding", "rotary_cos_sin", "group_rotary_cos_sin"}) {
        const auto it = idx.find(name);
        if (it != idx.end() && it->second < ins.size() && ins[it->second] != nullptr) {
            ext_in[name] = ins[it->second];
        }
    }
    if (auto th = exec.TargetHidden(); th != nullptr) {
        ext_out["target_hidden"] = std::move(th);
    }
}

} // namespace

int AutoregressivePipelineExecutor::LoadOptionalPrefillBucket(ModelExecutor& exec, const PrefillBucketSpec& spec)
{
    ArtifactSource omc{};
    omc.path = spec.path;
    ModelConfig mc = parsed_->model;
    const int base_rows = (prefill_executor_.SeqLen() > 0) ? prefill_executor_.SeqLen() : parsed_->prefill_chunk_size;
    ConfigureBucketProfile(mc, base_rows, spec.hint_rows, spec.is_large);
    ModelExecutor::LoadOptions load_opts;
    load_opts.seq_len = (!spec.is_large && HasKvDeltaProfile(mc.graph_execution)) ? 0 : spec.hint_rows;
    load_opts.share_weights_model_id = spec.prefill_model_id;
    load_opts.defer_weights = spec.defer_weights;
    load_opts.external_inputs = spec.external_inputs;
    load_opts.external_outputs = spec.external_outputs;
    const Status st = exec.Load(omc, spec.weight, mc, load_opts);
    if (!st.ok()) {
        CANN_LLM_LOGW("pipeline.init: optional %s prefill bucket %s failed to load (st=%d), skipping",
                      spec.is_large ? "large" : "small", spec.path.c_str(), st.code);
        static_cast<void>(exec.Unload());
        return 0;
    }
    const int detected_rows = DetectBucketRows(exec, base_rows, spec.hint_rows, spec.is_large);
    if (detected_rows > 0) {
        CANN_LLM_LOGI("pipeline.init: loaded %s prefill bucket path=%s rows=%d (shared_id=%u)",
                      spec.is_large ? "large" : "small", spec.path.c_str(), detected_rows, spec.prefill_model_id);
        return detected_rows;
    }
    if (spec.is_large) {
        CANN_LLM_LOGW("pipeline.init: large prefill bucket rows<=base=%d, unloading", base_rows);
    }
    static_cast<void>(exec.Unload());
    return 0;
}

void AutoregressivePipelineExecutor::LoadSpeculativeExecutor(const ModelArtifact& artifact, uint32_t prefill_model_id)
{
    auto spec = std::make_unique<DSparkSpeculator>();
    const Status spec_st = spec->Initialize(BuildSpeculativeConfig(artifact), parsed_->model);
    const DSparkConfig& resolved_spec = spec->Config();
    const bool has_verify = !resolved_spec.verify_omc.path.empty() ||
                            (resolved_spec.verify_omc.data.data != nullptr && resolved_spec.verify_omc.data.size > 0);
    if (!spec_st.ok() || !has_verify) {
        if (!spec_st.ok()) {
            CANN_LLM_LOGW("pipeline.init: dspark speculator init failed (st=%d), degrading to native S=1 decode",
                          spec_st.code);
        }
        return;
    }
    const bool reuse_decode = static_cast<bool>(decode_executor_) && !resolved_spec.verify_omc.path.empty() &&
                              resolved_spec.verify_omc.data.data == nullptr &&
                              artifact.decode_omc.data.data == nullptr &&
                              resolved_spec.verify_omc.path == artifact.decode_omc.path &&
                              resolved_spec.verify_weight == artifact.decode_weight &&
                              CanReuseDecodeBindings(parsed_->model.graph_execution.profiles);
    auto verify_config = parsed_->model;
    verify_config.graph_role = "verify";
    const int load_seq = (ResolveInputAssembly(verify_config.graph_execution, "verify") == "kv_delta") ?
                             0 :
                             spec->VerifyLen();
    const Status vst = reuse_decode ? Status::SUCCESS :
                                      verify_executor_.Load(resolved_spec.verify_omc, resolved_spec.verify_weight,
                                                            verify_config, load_seq, prefill_model_id);
    if (!vst.ok()) {
        CANN_LLM_LOGW("pipeline.init: verify executor load failed (st=%d), degrading to native S=1 decode", vst.code);
        static_cast<void>(verify_executor_.Unload());
        return;
    }
    ModelExecutor& vexec = reuse_decode ? decode_executor_ : verify_executor_;
    if (vexec.SeqLen() >= 2) {
        spec->SyncVerifyLen(vexec.SeqLen());
    }
    speculator_ = std::move(spec);
    active_speculator_ = speculator_.get();
    scheduler_.AttachSpeculator(active_speculator_, &vexec);
}

void AutoregressivePipelineExecutor::TryAttachExtraPrefillBucket_(const PrefillBucketSpec& base_spec, bool exact_hint,
                                                                  ExtraPrefillShareState& state)
{
    if (exact_hint && state.loaded_rows.count(base_spec.hint_rows) > 0u) {
        return;
    }
    auto bucket_exec = std::make_unique<ModelExecutor>(kv_pool_, assembler_, nullptr);
    if (state_pool_ != nullptr) {
        static_cast<void>(bucket_exec->AttachStatePool(state_pool_));
    }
    const bool can_alias = state.share_io && !state.shared_in.empty() && base_spec.hint_rows > 0 &&
                           base_spec.hint_rows < state.largest_rows;
    PrefillBucketSpec spec = base_spec;
    spec.external_inputs = can_alias ? &state.shared_in : nullptr;
    spec.external_outputs = (can_alias && !state.shared_out.empty()) ? &state.shared_out : nullptr;
    const int detected_rows = LoadOptionalPrefillBucket(*bucket_exec, spec);
    if (detected_rows <= 0 || !state.loaded_rows.insert(detected_rows).second) {
        static_cast<void>(bucket_exec->Unload());
        return;
    }
    if (detected_rows > state.largest_rows) {
        state.largest_rows = detected_rows;
        if (state.share_io) {
            CollectPrefillSharedIo(*bucket_exec, state.shared_in, state.shared_out);
        }
    }
    extra_prefill_buckets_.push_back(ExtraPrefillBucket{std::move(bucket_exec), detected_rows, base_spec.path});
}

void AutoregressivePipelineExecutor::LoadExtraPrefillBuckets_(const ModelArtifact& artifact, int base_rows,
                                                              uint32_t prefill_model_id, bool defer_weights)
{
    auto candidates = DiscoverExtraPrefillCandidates(artifact, parsed_->model, base_rows);
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const ExtraPrefillCandidate& a, const ExtraPrefillCandidate& b) {
                         if (a.hint_rows != b.hint_rows) {
                             return a.hint_rows > b.hint_rows;
                         }
                         return a.is_large && !b.is_large;
                     });
    ExtraPrefillShareState state{};
    state.share_io = SharePrefillIoEnabled();
    state.largest_rows = (prefill_executor_.SeqLen() > 0) ? prefill_executor_.SeqLen() : base_rows;
    if (state.share_io) {
        CollectPrefillSharedIo(prefill_executor_, state.shared_in, state.shared_out);
    }
    if (base_rows > 0) {
        state.loaded_rows.insert(base_rows);
    }
    for (const auto& cand : candidates) {
        PrefillBucketSpec spec{cand.path,     artifact.prefill_weight, cand.hint_rows, prefill_model_id,
                               cand.is_large, defer_weights,           nullptr,        nullptr};
        TryAttachExtraPrefillBucket_(spec, cand.exact_hint, state);
    }
    std::sort(extra_prefill_buckets_.begin(), extra_prefill_buckets_.end(),
              [](const ExtraPrefillBucket& a, const ExtraPrefillBucket& b) { return a.rows < b.rows; });
}

Status AutoregressivePipelineExecutor::LoadDecodeAndDspark_(const ModelArtifact& artifact, int base_rows,
                                                            uint32_t prefill_model_id, bool defer_weights)
{
    const bool spec_active = artifact.speculative.enabled;
    const bool has_small_bucket = std::any_of(
        extra_prefill_buckets_.begin(), extra_prefill_buckets_.end(),
        [base_rows](const ExtraPrefillBucket& b) { return b.rows > 0 && b.rows < base_rows; });
    const bool share_verify_for_s1 = has_small_bucket && spec_active && (parsed_->decode_batch_size == 1);
    auto graph_config = parsed_->model;
    graph_config.graph_role = "decode";
    ModelExecutor::LoadOptions decode_opts{1, prefill_model_id, defer_weights, false};
    Status exec_st = Status::SUCCESS;
    if (!share_verify_for_s1) {
        exec_st = decode_executor_.Load(artifact.decode_omc, artifact.decode_weight, graph_config, decode_opts);
    }
    if (exec_st.ok() && spec_active) {
        LoadSpeculativeExecutor(artifact, prefill_model_id);
        if (!static_cast<bool>(decode_executor_) &&
            !decode_executor_.Load(artifact.decode_omc, artifact.decode_weight, graph_config, decode_opts).ok()) {
            static_cast<void>(decode_executor_.Unload());
        }
        if (speculator_) {
            speculator_->SetHasNativeS1Decode(static_cast<bool>(decode_executor_));
        }
    }
    if (exec_st.ok() && !static_cast<bool>(decode_executor_) && !static_cast<bool>(verify_executor_)) {
        exec_st = decode_executor_.Load(artifact.decode_omc, artifact.decode_weight, graph_config, decode_opts);
    }
    return exec_st;
}

#if defined(__linux__) || defined(__OHOS__)
namespace {
void DropPathPageCache(const std::string& raw_path, std::set<std::string>& visited);
} // namespace
#endif

Status AutoregressivePipelineExecutor::InitDeferredWeights_(const ModelArtifact& artifact, bool load_decode,
                                                            bool mtp3_enabled)
{
    Status exec_st = prefill_executor_.InitWeights(artifact.prefill_weight, parsed_->prefill_chunk_size);
    if (!exec_st.ok()) {
        return exec_st;
    }
#if defined(__linux__) || defined(__OHOS__)
    if (!artifact.prefill_weight.empty()) {
        std::set<std::string> wvisited;
        DropPathPageCache(artifact.prefill_weight, wvisited);
    }
#endif
    std::vector<ExtraPrefillBucket> surviving;
    surviving.reserve(extra_prefill_buckets_.size());
    for (auto& bucket : extra_prefill_buckets_) {
        const Status bw = bucket.executor->InitWeights(artifact.prefill_weight, bucket.rows);
        if (!bw.ok()) {
            CANN_LLM_LOGW("pipeline.init: extra prefill bucket %s (rows=%d) InitWeights failed (st=%d), disabling",
                          bucket.path.c_str(), bucket.rows, bw.code);
            static_cast<void>(bucket.executor->Unload());
            continue;
        }
        surviving.push_back(std::move(bucket));
    }
    extra_prefill_buckets_ = std::move(surviving);
    if (load_decode && static_cast<bool>(decode_executor_)) {
        exec_st = decode_executor_.InitWeights(artifact.decode_weight, 1);
    }
    if (exec_st.ok() && mtp3_enabled) {
        exec_st = mtp3_.InitWeights();
    }
    if (exec_st.ok()) {
        ReleaseIdlePrefillFeatureMaps_();
    }
    return exec_st;
}

void AutoregressivePipelineExecutor::ConfigureMultiGearPrefill_(uint32_t prefill_model_id)
{
    scheduler_.ClearPrefillBuckets();
    for (const auto& bucket : extra_prefill_buckets_) {
        scheduler_.AttachPrefillBucket(bucket.executor.get(), bucket.rows);
    }
    const int main_seq = (prefill_executor_.SeqLen() > 0) ? prefill_executor_.SeqLen() : parsed_->prefill_chunk_size;
    std::vector<int> prefill_profiles;
    if (main_seq > 0) {
        prefill_profiles.push_back(main_seq);
    }
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.rows > 0) {
            prefill_profiles.push_back(bucket.rows);
        }
    }
    std::sort(prefill_profiles.begin(), prefill_profiles.end(), std::greater<int>());
    prefill_profiles.erase(std::unique(prefill_profiles.begin(), prefill_profiles.end()), prefill_profiles.end());
    if (prefill_profiles.size() < 2) {
        return;
    }
    auto supports_early_exit = [](const ModelExecutor* exec) {
        return exec != nullptr && static_cast<bool>(*exec) && exec->SkipMask() &&
               exec->InputNameIndex().count("output_pos") > 0;
    };
    bool early_exit_buckets = supports_early_exit(&prefill_executor_);
    for (const auto& bucket : extra_prefill_buckets_) {
        if (!supports_early_exit(bucket.executor.get())) {
            early_exit_buckets = false;
            break;
        }
    }
    const std::size_t min_large = ResolveMinLargePrefill(prefill_profiles, main_seq, early_exit_buckets);
    preprocessor_.SetPrefillProfiles(prefill_profiles, min_large, early_exit_buckets);
    std::string profiles_str;
    for (std::size_t i = 0; i < prefill_profiles.size(); ++i) {
        profiles_str += (i > 0 ? "," : "") + std::to_string(prefill_profiles[i]);
    }
    CANN_LLM_LOGI("pipeline.init: multi-gear prefill enabled (profiles=[%s], base=%d, min_large=%zu, "
                  "early_exit=%d, shared_model_id=%u)",
                  profiles_str.c_str(), main_seq, min_large, early_exit_buckets ? 1 : 0, prefill_model_id);
}

Status AutoregressivePipelineExecutor::AbortExecutorLoad_(Status exec_st)
{
    CANN_LLM_LOGE("pipeline.init: executor load failed (st=%d), init aborted and executors unloaded", exec_st.code);
    UnloadAllExecutors();
    return exec_st;
}

namespace {

std::future<std::unique_ptr<PleEmbeddingTable>> LaunchAsyncPleInit(const std::string& ple_model_dir)
{
    return std::async(std::launch::async, [ple_model_dir]() -> std::unique_ptr<PleEmbeddingTable> {
        auto ple = std::make_unique<PleEmbeddingTable>();
        if (!ple_model_dir.empty()) {
            ple->SetModelDir(ple_model_dir);
        }
        if (const Status ple_st = ple->Init(); ple_st.ok()) {
            return ple;
        }
        CANN_LLM_LOGW("loader.load.ple: async PLE table init failed, will retry lazily");
        return nullptr;
    });
}

struct ParallelInitGuard {
    std::future<std::unique_ptr<PleEmbeddingTable>>& ple_f;
    std::future<Status>& emb_f;
    ~ParallelInitGuard();
};

ParallelInitGuard::~ParallelInitGuard()
{
    if (ple_f.valid()) {
        static_cast<void>(ple_f.get());
    }
    if (emb_f.valid()) {
        static_cast<void>(emb_f.get());
    }
}

#if defined(__linux__) || defined(__OHOS__)
void DropFilePageCache(const std::filesystem::path& file_path)
{
    const int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd >= 0) {
        static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED));
        ::close(fd);
    }
}

void DropDirectoryWeightCache(const std::filesystem::path& dir, bool weight_only)
{
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec || !entry.is_regular_file(ec)) {
            continue;
        }
        const auto ext = entry.path().extension().string();
        const bool is_target = (ext == ".weight" || ext == ".omc" || entry.path().filename() == "rotary.bin");
        const bool match = weight_only ? (ext == ".weight") : is_target;
        if (match) {
            DropFilePageCache(entry.path());
        }
    }
}

void DropPathPageCache(const std::string& raw_path, std::set<std::string>& visited)
{
    if (raw_path.empty() || !visited.insert(raw_path).second) {
        return;
    }
    std::error_code ec;
    const std::filesystem::path p(raw_path);
    if (std::filesystem::is_regular_file(p, ec)) {
        DropFilePageCache(p);
        return;
    }
    if (!std::filesystem::is_directory(p, ec)) {
        return;
    }
    DropDirectoryWeightCache(p, /*weight_only=*/false);
    DropDirectoryWeightCache(p / "ge_default", /*weight_only=*/true);
}
#endif

std::string ParentDirectoryOf(const std::string& path)
{
    const auto sep = path.find_last_of("/\\");
    return (sep == std::string::npos) ? std::string{} : path.substr(0, sep);
}

std::string ResolveRotaryDir(const std::string& model_dir, const ModelArtifact& artifact)
{
    if (!model_dir.empty()) {
        return model_dir;
    }
    if (!artifact.prefill_omc.path.empty()) {
        return ParentDirectoryOf(artifact.prefill_omc.path);
    }
    if (!artifact.decode_omc.path.empty()) {
        return ParentDirectoryOf(artifact.decode_omc.path);
    }
    if (!artifact.meta_json.path.empty()) {
        return ParentDirectoryOf(artifact.meta_json.path);
    }
    return {};
}

void TryLoadRotaryTableFromFile(const std::string& rotary_path, std::vector<uint16_t>& table, std::size_t& max_pos)
{
    std::ifstream ifs(rotary_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return;
    }
    const std::streamoff sz = ifs.tellg();
    constexpr std::size_t kRowBytes = kQwen4RotaryWords * sizeof(uint16_t);
    if (sz <= 0 || static_cast<std::size_t>(sz) % kRowBytes != 0) {
        return;
    }
    const auto ubytes = static_cast<std::size_t>(sz);
    table.resize(ubytes / sizeof(uint16_t));
    ifs.seekg(0, std::ios::beg);
    if (ifs.read(reinterpret_cast<char*>(table.data()), sz)) {
        max_pos = ubytes / kRowBytes;
        CANN_LLM_LOGI("pipeline.rotary: loaded %s (%zu positions)", rotary_path.c_str(), max_pos);
    } else {
        table.clear();
        max_pos = 0;
    }
#if defined(__linux__) || defined(__OHOS__)
    DropFilePageCache(std::filesystem::path(rotary_path));
#endif
}

} // namespace

Status AutoregressivePipelineExecutor::InitTwoPhaseDeferredResources_(const ModelArtifact& artifact, bool load_decode,
                                                                      bool mtp3_enabled)
{
    const bool needs_ple = NeedsPleEmbeddingTable_() && scheduler_.ple_table_ == nullptr;
    std::future<std::unique_ptr<PleEmbeddingTable>> ple_fut;
    if (needs_ple) {
        ple_fut = LaunchAsyncPleInit(scheduler_.model_dir_);
    }
    const EmbeddingLoadPlan embed_plan = BuildEmbeddingLoadPlan_(parsed_->embedding);
    std::future<Status> embed_fut = std::async(std::launch::async,
                                               [this, embed_plan]() { return ExecuteEmbeddingLoadPlan_(embed_plan); });
    ParallelInitGuard join_guard{ple_fut, embed_fut};

    const Status exec_st = InitDeferredWeights_(artifact, load_decode, mtp3_enabled);
    if (ple_fut.valid()) {
        auto ple = ple_fut.get();
        if (exec_st.ok() && ple != nullptr && scheduler_.ple_table_ == nullptr) {
            scheduler_.ple_table_ = std::move(ple);
        }
    }
    if (embed_fut.valid()) {
        embedding_preload_status_ = embed_fut.get();
        embedding_preloaded_ = true;
    }
    return exec_st;
}

ModelExecutor* AutoregressivePipelineExecutor::FindLargestPrefillExecutor_(int base_rows) noexcept
{
    ModelExecutor* largest_prefill = &prefill_executor_;
    int largest_rows = (prefill_executor_.SeqLen() > 0) ? prefill_executor_.SeqLen() : base_rows;
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor != nullptr && bucket.rows > largest_rows) {
            largest_prefill = bucket.executor.get();
            largest_rows = bucket.rows;
        }
    }
    return largest_prefill;
}

Status AutoregressivePipelineExecutor::LoadSecondaryExecutors_(const ModelArtifact& artifact,
                                                               const Mtp3Config& mtp3_cfg, uint32_t prefill_model_id,
                                                               int base_rows)
{
    const bool load_decode = !mtp3_cfg.enabled;
    const bool use_two_phase = mtp3_cfg.enabled;
    LoadExtraPrefillBuckets_(artifact, base_rows, prefill_model_id, use_two_phase);
    Status exec_st = Status::SUCCESS;
    if (load_decode) {
        exec_st = LoadDecodeAndDspark_(artifact, base_rows, prefill_model_id, use_two_phase);
    } else {
        CANN_LLM_LOGI("pipeline.init: MTP3 active, skipping decode.omc load to save RAM/handles");
    }
    if (exec_st.ok() && mtp3_cfg.enabled) {
        ModelExecutor* largest_prefill = FindLargestPrefillExecutor_(base_rows);
        Mtp3ConstructArgs mtp3_args{mtp3_cfg,    parsed_->model,   kv_pool_,       assembler_,
                                    state_pool_, prefill_model_id, largest_prefill};
        exec_st = mtp3_.ConstructGraphs(mtp3_args);
    }
    if (exec_st.ok() && use_two_phase) {
        exec_st = InitTwoPhaseDeferredResources_(artifact, load_decode, mtp3_cfg.enabled);
    }
    return exec_st;
}

namespace {

std::shared_ptr<ITensorBuffer> FindPrefillEmbedTensor(const ModelExecutor& exec)
{
    const auto& idx = exec.InputNameIndex();
    auto it = idx.find("input_embed");
    if (it == idx.end()) {
        it = idx.find("embeddings");
    }
    if (it == idx.end() || it->second >= exec.InputTensors().size()) {
        return nullptr;
    }
    return exec.InputTensors()[it->second];
}

bool PrefillExecutorsShareZeroCopyIo(const ModelExecutor& a, const ModelExecutor& b)
{
    return hiai::TensorsShareBacking(a.TargetHidden(), b.TargetHidden()) ||
           hiai::TensorsShareBacking(FindPrefillEmbedTensor(a), FindPrefillEmbedTensor(b));
}

} // namespace

bool AutoregressivePipelineExecutor::ZeroCopyPrefillConflictsWithLargerBucket_(const ModelExecutor* zc_prefill,
                                                                               std::size_t dp_rows) const
{
    if (zc_prefill == nullptr) {
        return false;
    }
    if (&prefill_executor_ != zc_prefill && prefill_executor_.SeqLen() > 0 &&
        static_cast<std::size_t>(prefill_executor_.SeqLen()) > dp_rows &&
        PrefillExecutorsShareZeroCopyIo(prefill_executor_, *zc_prefill)) {
        return true;
    }
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor == nullptr || bucket.executor.get() == zc_prefill || bucket.rows <= 0 ||
            static_cast<std::size_t>(bucket.rows) <= dp_rows) {
            continue;
        }
        if (PrefillExecutorsShareZeroCopyIo(*bucket.executor, *zc_prefill)) {
            return true;
        }
    }
    return false;
}

void AutoregressivePipelineExecutor::AttachMtp3Speculator_()
{
    if (!mtp3_.IsLoaded()) {
        return;
    }
    ModelExecutor* zc_prefill = nullptr;
    const std::size_t dp_rows = mtp3_.DraftPrefillRows();
    if (prefill_executor_.SeqLen() > 0 && static_cast<std::size_t>(prefill_executor_.SeqLen()) == dp_rows) {
        zc_prefill = &prefill_executor_;
    }
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor != nullptr && bucket.rows > 0 && static_cast<std::size_t>(bucket.rows) == dp_rows) {
            zc_prefill = bucket.executor.get();
            break;
        }
    }
    if (zc_prefill != nullptr) {
        if (ZeroCopyPrefillConflictsWithLargerBucket_(zc_prefill, dp_rows)) {
            CANN_LLM_LOGI("mtp3.zero_copy: skip prefill(rows=%zu) sharing IO backing with larger prefill bucket",
                          dp_rows);
        } else {
            mtp3_.AttachZeroCopyPrefillExecutor(zc_prefill);
        }
    }
    active_speculator_ = &mtp3_;
    scheduler_.AttachSpeculator(active_speculator_, nullptr);
}

void AutoregressivePipelineExecutor::InitPleTableEagerly_()
{
    if (!NeedsPleEmbeddingTable_() || scheduler_.ple_table_ != nullptr) {
        return;
    }
    auto ple = std::make_unique<PleEmbeddingTable>();
    if (!scheduler_.model_dir_.empty()) {
        ple->SetModelDir(scheduler_.model_dir_);
    }
    if (const Status ple_st = ple->Init(); ple_st.ok()) {
        scheduler_.ple_table_ = std::move(ple);
    } else {
        CANN_LLM_LOGW("loader.load.ple: eager PLE table init failed (st=%d), will retry lazily", ple_st.code);
    }
}

Status AutoregressivePipelineExecutor::LoadExecutors(const ModelArtifact& artifact, bool omc_configured)
{
    parsed_->model.embedding_per_group = (parsed_->embedding.quant_mode == EmbeddingQuantMode::PerGroup);
    parsed_->model.embedding_group_size = static_cast<int>(parsed_->embedding.group_size);
    if (!omc_configured) {
        return Status::SUCCESS;
    }
    if (!artifact.prefill_omc.path.empty()) {
        scheduler_.SetModelDir(std::filesystem::path(artifact.prefill_omc.path).parent_path().string());
    }
    const bool has_decode_artifact = !artifact.decode_omc.path.empty() ||
                                     (artifact.decode_omc.data.data != nullptr && artifact.decode_omc.data.size > 0);
    const Mtp3Config mtp3_cfg = Mtp3Speculator::ResolveConfig(artifact.prefill_omc.path, artifact.prefill_weight,
                                                              !has_decode_artifact, &artifact.speculative);
    if (!has_decode_artifact && !mtp3_cfg.enabled && !artifact.speculative.enabled) {
        CANN_LLM_LOGE("pipeline.init: neither decode_omc nor speculative MTP3 artifacts are available");
        return Status::INVALID_STATE;
    }
    auto graph_config = parsed_->model;
    graph_config.graph_role = "prefill";
    ModelExecutor::LoadOptions prefill_opts{parsed_->prefill_chunk_size, 0, mtp3_cfg.enabled, false};
    Status exec_st = prefill_executor_.Load(artifact.prefill_omc, artifact.prefill_weight, graph_config, prefill_opts);
    if (!exec_st.ok()) {
        return AbortExecutorLoad_(exec_st);
    }
    const int base_rows = (prefill_executor_.SeqLen() > 0) ? prefill_executor_.SeqLen() : parsed_->prefill_chunk_size;
    const uint32_t prefill_model_id = SharedWeightsId(artifact);
    exec_st = LoadSecondaryExecutors_(artifact, mtp3_cfg, prefill_model_id, base_rows);
    if (!exec_st.ok()) {
        return AbortExecutorLoad_(exec_st);
    }
    ConfigureMultiGearPrefill_(prefill_model_id);
    AttachMtp3Speculator_();
    InitPleTableEagerly_();
    ReleaseIdlePrefillFeatureMaps_();
    AdviseDropWeightPageCache_(artifact, mtp3_cfg);
    DiscoverCacheCapability(graph_config);
    LoadRotaryTableOnce_(artifact);
    return Status::SUCCESS;
}

bool AutoregressivePipelineExecutor::NeedsPleEmbeddingTable_() const noexcept
{
    auto has_ple_input = [](const ModelExecutor* exec) {
        return exec != nullptr && static_cast<bool>(*exec) &&
               exec->InputNameIndex().find("ple_embedding") != exec->InputNameIndex().end();
    };
    if (has_ple_input(&prefill_executor_)) {
        return true;
    }
    for (const auto& bucket : extra_prefill_buckets_) {
        if (has_ple_input(bucket.executor.get())) {
            return true;
        }
    }
    return false;
}

void AutoregressivePipelineExecutor::ReleaseIdlePrefillFeatureMaps_() noexcept
{
    if (static_cast<bool>(prefill_executor_)) {
        static_cast<void>(prefill_executor_.ReleaseFeatureMap());
    }
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor != nullptr && static_cast<bool>(*bucket.executor)) {
            static_cast<void>(bucket.executor->ReleaseFeatureMap());
        }
    }
    if (mtp3_.IsLoaded()) {
        mtp3_.ReleaseDraftPrefillFeatureMap();
    }
}

void AutoregressivePipelineExecutor::AdviseDropWeightPageCache_(const ModelArtifact& artifact,
                                                                const Mtp3Config& mtp3_cfg) const
{
#if defined(__linux__) || defined(__OHOS__)
    std::set<std::string> visited;
    DropPathPageCache(artifact.prefill_weight, visited);
    DropPathPageCache(artifact.decode_weight, visited);
    DropPathPageCache(mtp3_cfg.weight_path, visited);
    DropPathPageCache(artifact.speculative.verify_weight, visited);
    DropPathPageCache(artifact.speculative.draft_weight, visited);
    DropPathPageCache(artifact.speculative.context_weight, visited);
    DropPathPageCache(artifact.prefill_omc.path, visited);
    DropPathPageCache(artifact.decode_omc.path, visited);
    DropPathPageCache(mtp3_cfg.verify_omc_path, visited);
    DropPathPageCache(mtp3_cfg.mtp_draft_omc_path, visited);
    DropPathPageCache(mtp3_cfg.draft_prefill_omc_path, visited);
    for (const auto& bucket : extra_prefill_buckets_) {
        DropPathPageCache(bucket.path, visited);
    }
    if (parsed_ != nullptr) {
        DropPathPageCache(parsed_->tokenizer.tokenizer_file, visited);
    }
#else
    static_cast<void>(artifact);
    static_cast<void>(mtp3_cfg);
#endif
}

void AutoregressivePipelineExecutor::DiscoverCacheCapability(const ModelConfig& model)
{
    // Graph loading owns model validation. Cache discovery may only narrow reuse.
    CacheCompatibility compatibility;
    auto check_graph = [&compatibility, &model](const ModelExecutor* graph) -> bool {
        return graph == nullptr || !(*graph) ||
               compatibility.Check(model, graph->InputDescs(), graph->OutputDescs(), graph->LogitsShards().size());
    };
    if (!check_graph(&prefill_executor_) || !check_graph(&decode_executor_) || !check_graph(&verify_executor_)) {
        cache_capability_ = CacheCapability::None;
        return;
    }
    for (const auto& bucket : extra_prefill_buckets_) {
        if (!check_graph(bucket.executor.get())) {
            cache_capability_ = CacheCapability::None;
            return;
        }
    }
    // Checkpoint copies use GetData(), which synchronizes resident device writes before host access.
    // Multi-gear prefill buckets were verified above; MTP3 snapshots committed slot 0 plus draft metadata.
    const bool prefill_lens_valid = !parsed_->model.prefill_len.empty() &&
                                    std::all_of(parsed_->model.prefill_len.begin(), parsed_->model.prefill_len.end(),
                                                [](int len) { return len > 0; });
    const bool base_prefill_valid = !static_cast<bool>(prefill_executor_) || prefill_executor_.SeqLen() > 0;
    const bool committed_only = mtp3_.IsLoaded();
    const bool checkpointsAvailable = state_pool_ && !speculator_ && parsed_->decode_batch_size == 1 &&
                                      parsed_->model.sliding_window <= 0 && prefill_lens_valid &&
                                      parsed_->prefill_chunk_size > 0 && base_prefill_valid &&
                                      LinearCheckpoints::CanSnapshot(*state_pool_, committed_only);
    const bool legacy_mm_no_trim = (model.image_token_id >= 0 && model.model_type != "qwen4");
    cache_capability_ = compatibility.Capability(checkpointsAvailable, legacy_mm_no_trim);
}

bool AutoregressivePipelineExecutor::AnyExecutorHasRotaryInput_() const noexcept
{
    if ((static_cast<bool>(prefill_executor_) && prefill_executor_.HasRotaryInput()) ||
        (static_cast<bool>(decode_executor_) && decode_executor_.HasRotaryInput()) ||
        (static_cast<bool>(verify_executor_) && verify_executor_.HasRotaryInput())) {
        return true;
    }
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor != nullptr && static_cast<bool>(*bucket.executor) && bucket.executor->HasRotaryInput()) {
            return true;
        }
    }
    return false;
}

bool AutoregressivePipelineExecutor::TryBindOnDemandRotary_(const std::string& rotary_path, bool has_rotary_file,
                                                            std::size_t default_max_pos)
{
    if (!OnDemandRopeEnabled()) {
        return false;
    }
    if (!has_rotary_file) {
        rotary_max_pos_ = default_max_pos;
        scheduler_.SetRotaryTable(nullptr, rotary_max_pos_, &on_demand_rope_);
        CANN_LLM_LOGI("pipeline.rotary: using on-demand FP16 RNE RoPE (context=%zu, 0 B host table RAM)",
                      rotary_max_pos_);
        return true;
    }
    std::size_t probed_rows = 0u;
    if (!ProbeRotaryBinMatchesOnDemand(rotary_path, on_demand_rope_, &probed_rows)) {
        return false;
    }
    rotary_max_pos_ = probed_rows;
    scheduler_.SetRotaryTable(nullptr, rotary_max_pos_, &on_demand_rope_);
    CANN_LLM_LOGI("pipeline.rotary: verified %s matches on-demand FP16 RNE RoPE (context=%zu, 0 B host RAM)",
                  rotary_path.c_str(), rotary_max_pos_);
    return true;
}

void AutoregressivePipelineExecutor::LoadRotaryTableOnce_(const ModelArtifact& artifact)
{
    rotary_table_.clear();
    rotary_max_pos_ = 0;
    // Only allocate/load host rotary table when an executor actually consumes external rotary_cos_sin
    // (preserves 4d2eb1b's 0-RAM 256K on-demand RoPE savings on non-mrope OMCs).
    if (!AnyExecutorHasRotaryInput_()) {
        scheduler_.SetRotaryTable(nullptr, 0, nullptr);
        return;
    }
    const std::string dir = ResolveRotaryDir(scheduler_.model_dir_, artifact);
    const std::string rotary_path = dir.empty() ? std::string{} : (dir + "/rotary.bin");
    const bool has_rotary_file = !rotary_path.empty() && RegularNonEmptyFile(rotary_path);
    const std::size_t kv_max = (parsed_ != nullptr && parsed_->model.kv_cache_max_len > 0) ?
                                   static_cast<std::size_t>(parsed_->model.kv_cache_max_len) :
                                   0u;
    if (TryBindOnDemandRotary_(rotary_path, has_rotary_file, std::max<std::size_t>(kv_max, 262144u))) {
        return;
    }
    if (has_rotary_file) {
        TryLoadRotaryTableFromFile(rotary_path, rotary_table_, rotary_max_pos_);
    }
    if (rotary_table_.empty()) {
        const std::size_t max_pos = std::max<std::size_t>(kv_max, 4096u);
        rotary_table_ = BuildDefaultQwen4RotaryTable(max_pos);
        rotary_max_pos_ = rotary_table_.empty() ? 0u : max_pos;
        CANN_LLM_LOGI("pipeline.rotary: generated fallback FP16 rotary table (%zu positions)", rotary_max_pos_);
    }
    scheduler_.SetRotaryTable(rotary_table_.empty() ? nullptr : rotary_table_.data(), rotary_max_pos_, nullptr);
}

Status AutoregressivePipelineExecutor::FinishInitialization(bool omc_configured)
{
    // C-2：部署形态就绪性断言。不存在免 tokenizer 的部署形态——
    // preprocessor 对 prompt.text 无条件 encode，tokenizer 坏则失败必然推迟
    // 到首个请求才暴露。故部署形态（omc 已配置）下构造成功必须蕴含
    // tokenizer 可用（TokenizerReady() = 非 nullptr 且 vocab_size>0），
    // 与 ④ 的「构造成功 ⇒ 执行器已加载」对齐。断言位于 Load 之后
    // （D-4：MissingModelArtifact 类工件在 Load 提前终止，触及不到本断言）；
    // stub 形态（双图位全空）不断言（TC_107 语义保留）。
    if (omc_configured && !TokenizerReady()) {
        CANN_LLM_LOGE("pipeline.init: deployed form requires a usable tokenizer "
                      "(vocab_size > 0), init aborted and executors unloaded");
        UnloadAllExecutors();
        return Status::INVALID_STATE;
    }

    Status embed_st = embedding_preloaded_ ? embedding_preload_status_ : InitEmbedding_(parsed_->embedding);
    if (!embed_st.ok()) {
        CANN_LLM_LOGE("pipeline.init: embedding identity readiness check failed (st=%d), "
                      "init aborted and executors unloaded",
                      embed_st.code);
        UnloadAllExecutors();
        return embed_st;
    }
    // ⑥ sampler vocab_size 注入（parsed_->model 含 meta_json 解析的 vocab_size；
    //    host 无模型时 vocab_size=0 → Sample 返回 INVALID_STATE，pipeline 上游短路走不到）
    sampler_.Configure(parsed_->model);

    return Status::SUCCESS;
}

namespace {

struct TokJoinGuard {
    std::future<std::unique_ptr<TokenizerBase>>& fut;
    explicit TokJoinGuard(std::future<std::unique_ptr<TokenizerBase>>& f) : fut(f) {}
    TokJoinGuard(const TokJoinGuard&) = delete;
    TokJoinGuard& operator=(const TokJoinGuard&) = delete;
    TokJoinGuard(TokJoinGuard&&) noexcept = delete;
    TokJoinGuard& operator=(TokJoinGuard&&) noexcept = delete;
    ~TokJoinGuard()
    {
        if (fut.valid()) {
            static_cast<void>(fut.get());
        }
    }
};

bool HasConfiguredOmc(const ModelArtifact& artifact)
{
    return (artifact.prefill_omc.data.data != nullptr && artifact.prefill_omc.data.size > 0) ||
           !artifact.prefill_omc.path.empty() ||
           (artifact.decode_omc.data.data != nullptr && artifact.decode_omc.data.size > 0) ||
           !artifact.decode_omc.path.empty();
}

/// Strict UTF-8 validation matching `tokenizer_detail::ValidUtf8` so prefix-cached
/// tokenization preserves identical INVALID_ARGUMENT rejection on malformed UTF-8.
bool ValidUtf8Text(std::string_view s) noexcept
{
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const auto* end = p + s.size();
    while (p < end) {
        const unsigned char c = *p;
        if (c < 0x80u) {
            ++p;
            continue;
        }
        int len = 0;
        unsigned cp = 0;
        if ((c & 0xE0u) == 0xC0u) {
            len = 2;
            cp = c & 0x1Fu;
        } else if ((c & 0xF0u) == 0xE0u) {
            len = 3;
            cp = c & 0x0Fu;
        } else if ((c & 0xF8u) == 0xF0u) {
            len = 4;
            cp = c & 0x07u;
        } else {
            return false;
        }
        if (p + len > end) {
            return false;
        }
        for (int i = 1; i < len; ++i) {
            const unsigned char cc = p[i];
            if ((cc & 0xC0u) != 0x80u) {
                return false;
            }
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        constexpr unsigned kMinCodePoint[] = {0u, 0u, 0x80u, 0x800u, 0x10000u};
        if (cp < kMinCodePoint[len] || (cp >= 0xD800u && cp <= 0xDFFFu) || cp > 0x10FFFFu) {
            return false;
        }
        p += len;
    }
    return true;
}

/// Lightweight streaming SAX reader that extracts ONLY the top-level `added_tokens`
/// array from HF `tokenizer.json` and stops immediately when the array closes (avoiding
/// parsing the multi-MB `model.vocab` / `model.merges` tables).
class AddedTokensJsonSax {
public:
    bool null();
    bool boolean(bool);
    bool number_integer(std::int64_t v) { return HandleInt(v); }
    bool number_unsigned(std::uint64_t v);
    bool number_float(double, const std::string&);
    bool string(std::string& v);
    bool binary(nlohmann::json::binary_t&);
    bool start_object(std::size_t);
    bool key(std::string& k);
    bool end_object();
    bool start_array(std::size_t);
    bool end_array();
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&);

    bool parse_ok() const noexcept { return parse_ok_; }
    bool found_added() const noexcept { return found_added_; }
    const std::vector<std::pair<std::string, int>>& added_tokens() const noexcept { return added_tokens_; }

private:
    enum class State {
        Init,
        Root,
        RootKeyAdded,
        AddedArray,
        AddedElem,
        AddedId,
        AddedContent,
        Skip,
        Done,
    };

    bool HandleInt(std::int64_t v);
    void EnterSkip();
    void ExitSkipOnScalar();
    void ExitSkipOnEnd();

    State state_ = State::Init;
    State skip_return_ = State::Root;
    std::size_t skip_depth_ = 0;
    bool parse_ok_ = true;
    bool found_added_ = false;
    std::int64_t added_id_ = -1;
    std::string added_content_;
    bool has_added_content_ = false;
    std::vector<std::pair<std::string, int>> added_tokens_;
};

bool AddedTokensJsonSax::null()
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    switch (state_) {
        case State::RootKeyAdded:
            state_ = State::Root;
            return true;
        case State::AddedId:
            added_id_ = -1;
            state_ = State::AddedElem;
            return true;
        case State::AddedContent:
            added_content_.clear();
            has_added_content_ = false;
            state_ = State::AddedElem;
            return true;
        default:
            parse_ok_ = false;
            return false;
    }
}

bool AddedTokensJsonSax::boolean(bool)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::number_unsigned(std::uint64_t v)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    if (state_ == State::AddedId) {
        added_id_ = (v <= static_cast<std::uint64_t>(INT_MAX)) ? static_cast<std::int64_t>(v) : -1;
        state_ = State::AddedElem;
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::number_float(double, const std::string&)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::string(std::string& v)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    if (state_ == State::AddedContent) {
        added_content_ = v;
        has_added_content_ = true;
        state_ = State::AddedElem;
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::binary(nlohmann::json::binary_t&)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::start_object(std::size_t)
{
    if (state_ == State::Skip) {
        ++skip_depth_;
        return true;
    }
    if (state_ == State::Init) {
        state_ = State::Root;
        return true;
    }
    if (state_ == State::AddedArray) {
        added_id_ = -1;
        added_content_.clear();
        has_added_content_ = false;
        state_ = State::AddedElem;
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::key(std::string& k)
{
    if (state_ == State::Skip) {
        return true;
    }
    if (state_ == State::Root) {
        if (k == "added_tokens") {
            state_ = State::RootKeyAdded;
        } else {
            EnterSkip();
        }
        return true;
    }
    if (state_ == State::AddedElem) {
        if (k == "id") {
            state_ = State::AddedId;
        } else if (k == "content") {
            state_ = State::AddedContent;
        } else {
            EnterSkip();
        }
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::end_object()
{
    if (state_ == State::Skip) {
        ExitSkipOnEnd();
        return true;
    }
    if (state_ == State::AddedElem) {
        if (added_id_ >= 0 && added_id_ <= static_cast<std::int64_t>(INT_MAX) && has_added_content_) {
            added_tokens_.emplace_back(added_content_, static_cast<int>(added_id_));
        }
        added_id_ = -1;
        added_content_.clear();
        has_added_content_ = false;
        state_ = State::AddedArray;
        return true;
    }
    if (state_ == State::Root) {
        state_ = State::Done;
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::start_array(std::size_t)
{
    if (state_ == State::Skip) {
        ++skip_depth_;
        return true;
    }
    if (state_ == State::RootKeyAdded) {
        state_ = State::AddedArray;
        return true;
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::end_array()
{
    if (state_ == State::Skip) {
        ExitSkipOnEnd();
        return true;
    }
    if (state_ == State::AddedArray) {
        found_added_ = true;
        state_ = State::Done;
        return false; // Early stop: skip remaining keys (e.g. multi-MB `model`).
    }
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&)
{
    parse_ok_ = false;
    return false;
}

bool AddedTokensJsonSax::HandleInt(std::int64_t v)
{
    if (state_ == State::Skip) {
        ExitSkipOnScalar();
        return true;
    }
    if (state_ == State::AddedId) {
        added_id_ = v;
        state_ = State::AddedElem;
        return true;
    }
    parse_ok_ = false;
    return false;
}

void AddedTokensJsonSax::EnterSkip()
{
    skip_return_ = state_;
    skip_depth_ = 0;
    state_ = State::Skip;
}

void AddedTokensJsonSax::ExitSkipOnScalar()
{
    if (skip_depth_ == 0) {
        state_ = skip_return_;
    }
}

void AddedTokensJsonSax::ExitSkipOnEnd()
{
    if (skip_depth_ > 0) {
        --skip_depth_;
    }
    if (skip_depth_ == 0) {
        state_ = skip_return_;
    }
}

bool LoadAddedTokensFromJson(const std::string& path, std::vector<std::pair<std::string, int>>* out)
{
    out->clear();
    if (path.empty()) {
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    AddedTokensJsonSax sax;
    const bool completed = nlohmann::json::sax_parse(ifs, &sax);
    if (!sax.parse_ok() || (!completed && !sax.found_added())) {
        return false;
    }
    *out = sax.added_tokens();
    return true;
}

} // namespace

AutoregressivePipelineExecutor::AutoregressivePipelineExecutor(const ModelArtifact& artifact,
                                                               const EngineOptions& options)
    : parsed_(BuildParsedConfigs(artifact, options)),
      tokenizer_(nullptr),
      prefill_executor_(/*pool=*/nullptr, /*asm_=*/nullptr, /*dfx=*/nullptr),
      decode_executor_(/*pool=*/nullptr, /*asm_=*/nullptr, /*dfx=*/nullptr),
      verify_executor_(/*pool=*/nullptr, /*asm_=*/nullptr, /*dfx=*/nullptr),
      preprocessor_(/*tokenizer=*/nullptr, &text_embedding_, parsed_->prefill_chunk_size),
      scheduler_(&prefill_executor_, &decode_executor_, &preprocessor_, &text_embedding_, parsed_->decode_batch_size)
{
    std::future<std::unique_ptr<TokenizerBase>> tok_future = std::async(
        std::launch::async,
        [cfg = parsed_->tokenizer, algo = parsed_->algorithm]() { return MakeTokenizer(cfg, algo); });
    TokJoinGuard tok_guard{tok_future};

    LogConfigs();

    const bool omc_configured = HasConfiguredOmc(artifact);
    if (omc_configured && parsed_->config_fatal) {
        CANN_LLM_LOGE("pipeline.init: model meta_json invalid (%s), init aborted", parsed_->fatal_reason.c_str());
        init_status_ = Status::INVALID_ARGUMENT;
        return;
    }

    InitializePools();

    init_status_ = LoadExecutors(artifact, omc_configured);
    if (!init_status_.ok()) {
        return;
    }

    tokenizer_ = tok_guard.fut.get();
    preprocessor_.SetTokenizer(tokenizer_.get());
    scheduler_.SetTokenizer(tokenizer_.get());
    InitTokenizePrefixCache();

    init_status_ = FinishInitialization(omc_configured);
    if (!init_status_.ok()) {
        return;
    }
    worker_ = std::thread(&AutoregressivePipelineExecutor::RunLoop, this);
}

AutoregressivePipelineExecutor::~AutoregressivePipelineExecutor()
{
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(worker_mtx_);
        work_pending_ = true;
    }
    worker_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (scheduler_.ple_table_ != nullptr) {
        scheduler_.ple_table_->Reset();
    }
    if (active_speculator_ != nullptr) {
        active_speculator_->LogSummary();
        active_speculator_->Unload();
        active_speculator_ = nullptr;
    }
}

// ── 配置解析观测点（SR20260903001 M-08 §8：UT 载体，只读）─────────────────────

const ModelConfig& AutoregressivePipelineExecutor::ParsedModelConfig() const { return parsed_->model; }
const TokenizerConfig& AutoregressivePipelineExecutor::ParsedTokenizerConfig() const { return parsed_->tokenizer; }
const EmbeddingConfig& AutoregressivePipelineExecutor::ParsedEmbeddingConfig() const { return parsed_->embedding; }
int AutoregressivePipelineExecutor::ParsedPrefillChunkSize() const { return parsed_->prefill_chunk_size; }
int AutoregressivePipelineExecutor::ParsedDecodeBatchSize() const { return parsed_->decode_batch_size; }
DataType AutoregressivePipelineExecutor::ParsedKvCacheDtype() const { return parsed_->kv_cache_dtype; }
const KvCachePool* AutoregressivePipelineExecutor::ParsedKvPool() const { return kv_pool_.get(); }
const LinearStatePool* AutoregressivePipelineExecutor::ParsedStatePool() const { return state_pool_.get(); }
const StateCheckpointStore* AutoregressivePipelineExecutor::ParsedCheckpointStore() const
{
    return state_checkpoints_.get();
}
bool AutoregressivePipelineExecutor::TokenizerReady() const { return tokenizer_ && tokenizer_->vocab_size() > 0; }

Status AutoregressivePipelineExecutor::ConfigureIdentitySlot(std::size_t width, bool scale_slot_pre,
                                                             EmbeddingConfig& cfg)
{
    // decode 交叉校验（Q9：decode 图同带工位）：两图同源导出应当一致；不一致 ⇒
    // 必有一图会被填入错宽数据 ⇒ 构造致命
    const SlotProbe dec = ProbeInputSlot(decode_executor_, kTokenIdentitySlotName);
    if (dec.found && dec.width != width) {
        CANN_LLM_LOGE("loader.load.token_identity: decode row width %zu != prefill %zu "
                      "(same-source graphs must agree) — init aborted",
                      dec.width, width);
        return Status::INVALID_STATE;
    }
    // scale 工位（以图定读取与否；identity scale 段在 embedding_weights 单文件）。
    // 工位名 per_layer_token_identity_scale（c42 新转换器实名正拼；老转换器
    // …sacle 拼写工位不再探测，其图须重导出）
    const bool scale_slot_dec = ProbeInputSlot(decode_executor_, kTokenIdentityScaleSlotName).found;
    if (!scale_slot_pre && scale_slot_dec) {
        CANN_LLM_LOGE("loader.load.token_identity: decode graph has per_layer_token_identity_scale "
                      "slot but prefill does not (same-source graphs must agree) — decode scale "
                      "slot would have no source, init aborted");
        return Status::INVALID_STATE;
    }
    if (scale_slot_pre && !scale_slot_dec) {
        CANN_LLM_LOGW("loader.load.token_identity: prefill graph has per_layer_token_identity_scale "
                      "slot but decode does not — graphs not aligned (prefill fills, decode needs "
                      "none; harmless but worth checking graph export)");
    }
    // prefill 带 scale 工位而主表无 scale 段（scale_type=None）⇒ identity scale
    // 段无从定位 ⇒ 构造致命（工位无法正确填充）
    if (scale_slot_pre && cfg.scale_type == EmbeddingScaleType::None &&
        cfg.token_identity_scale_type != EmbeddingScaleType::None) {
        CANN_LLM_LOGE("loader.load.token_identity: graph has per_layer_token_identity_scale slot "
                      "but embedding scale segment is absent (embedding_scale_type=none) — scale "
                      "slot cannot be filled, init aborted");
        return Status::INVALID_STATE;
    }

    // 依图回填读取意图（LoadTokenIdentity 单信号：token_identity_scale_type ≠
    // None）：图缺 scale 工位 ⇒ 不读 identity scale 段（静默——正常形态）
    if (!scale_slot_pre) {
        cfg.token_identity_scale_type = EmbeddingScaleType::None;
    }
    cfg.token_identity_row_width = width;
    return Status::SUCCESS;
}

Status AutoregressivePipelineExecutor::InitEmbedding_(const EmbeddingConfig& config)
{
    // SR20260903001：embedding_config 段直供（U-8 通道取代，D-12）。须在 worker 线程
    // 启动前完成（RunLoop → Scheduler::Step → FillInputs 依赖已就绪的加载态）。
    //
    // ── L1 双段并行加载（perf_optimize.md §3.1，D1/D2）──
    // identity 段与主表段读同一文件的两个不相交偏移（identity_offset = 主表段
    // 大小，纯 config 可算，text_embedding.cpp 段几何推导不依赖主表已读入），
    // TextEmbedding 两方法成员集不相交（移动构造逐成员搬移即证据），并发调用无
    // 共享可写状态 ⇒ probe/校验（只依赖执行器已 Load，<1ms）全部前移到主表
    // Load 之前，identity 经 std::async 发起与主表段（958ms）并行，join 收口
    // 后按原语义逐字判定。收益 = max(958, 2395) ≈ 2.4s 替代串行 3.35s。
    //
    // ── per_layer_token_identity（gemma4）──
    // identity host 查表只服务 Embedding 部署形态（主表 Loaded ⇒ Scheduler 选
    // Embedding 路径，scheduler.cpp:143/257）。TokenId 形态 identity 由图内
    // 自理：host 不加载、不落位、零行为变化；主表 Load 失败降级 tokenId 时同
    // 连带跳过（同一文件已不可信，段完整性无从校验）。
    //
    // 启用判定以图为准（B-10 裁定）：prefill 图带 per_layer_token_identity
    // 工位 ⇒ 从 embedding_weights 单文件主表段之后偏移加载 identity 段
    // （identity scale 段位于主 scale 段之后）。图未声明
    // 工位的情形不致命（无填充需求）；图声明了工位而供给/供给段缺失 ⇒ 构造致命。
    //   - prefill 未命中 identity 工位 ⇒ 跳过整流（「executor 未加载」与「图缺
    //     工位」不可区分，stub/host 靠此放行；prefill 权威设计不变）。
    //   - scale 工位：两图工位一致（同源导出应当一致）；prefill 缺而 decode 带 ⇒
    //     构造致命（decode 工位将无来源）；两图齐缺 ⇒ 静默不读（正常形态，
    //     非 gemma4 identity 量化部署）；prefill 带而 decode 缺 ⇒ 一次性 WARN
    //     （prefill 可正常填充，decode 无填充需求，无害；诊断提示图不对齐）。

    return ExecuteEmbeddingLoadPlan_(BuildEmbeddingLoadPlan_(config));
}

AutoregressivePipelineExecutor::EmbeddingLoadPlan AutoregressivePipelineExecutor::BuildEmbeddingLoadPlan_(
    const EmbeddingConfig& config)
{
    EmbeddingLoadPlan plan;
    plan.cfg = config;
    const SlotProbe pre = ProbeInputSlot(prefill_executor_, kTokenIdentitySlotName);
    const bool scale_slot_pre = ProbeInputSlot(prefill_executor_, kTokenIdentityScaleSlotName).found;
    plan.pre_found = pre.found;
    if (pre.found && !config.table_path.empty()) {
        plan.precheck_status = ConfigureIdentitySlot(pre.width, scale_slot_pre, plan.cfg);
        if (plan.precheck_status.ok()) {
            plan.load_identity = true;
        }
    }
    return plan;
}

Status AutoregressivePipelineExecutor::ExecuteEmbeddingLoadPlan_(const EmbeddingLoadPlan& plan)
{
    if (!plan.precheck_status.ok()) {
        return plan.precheck_status;
    }
    std::future<Status> identity_async;
    Status identity_status = Status::SUCCESS;
    if (plan.load_identity) {
        CANN_LLM_LOGI("loader.load.token_identity: identity segment load launched in "
                      "parallel with main table (L1)");
        EmbeddingConfig cfg_copy = plan.cfg;
        identity_async = std::async(std::launch::async,
                                    [this, cfg_copy]() { return text_embedding_.LoadTokenIdentity(cfg_copy); });
    }
    if (!plan.cfg.table_path.empty()) {
        Status st = text_embedding_.Load(plan.cfg);
        if (!st.ok()) {
            CANN_LLM_LOGW("loader.load.embedding: table load failed (st=%d, path=%s), "
                          "degraded to tokenId path",
                          st.code, plan.cfg.table_path.c_str());
        }
    }
    if (identity_async.valid()) {
        identity_status = identity_async.get();
    }
    if (!text_embedding_.Loaded()) {
        return Status::SUCCESS;
    }
    if (!plan.pre_found) {
        CANN_LLM_LOGW("loader.load.token_identity: per_layer_token_identity slot not available on "
                      "prefill graph (executor not loaded / graph without slot), skip identity load");
        return Status::SUCCESS;
    }
    if (!identity_status.ok()) {
        CANN_LLM_LOGE("loader.load.token_identity: identity load failed (st=%d, path=%s) — "
                      "identity slots cannot be filled, init aborted",
                      identity_status.code, plan.cfg.table_path.c_str());
        return identity_status;
    }
    return Status::SUCCESS;
}

// ── Context 管理 ──────────────────────────────────────────────────────────────

hiai::Kv35Mode AutoregressivePipelineExecutor::ResolveKv35Mode_(int max_batch, int kv_max_len) const noexcept
{
#if defined(__OHOS__)
    if (parsed_ == nullptr) {
        return hiai::Kv35Mode::Off;
    }
    const auto& profiles = parsed_->model.graph_execution.profiles;
    const bool resident_required = std::any_of(
        profiles.begin(), profiles.end(), [](const auto& entry) { return entry.second.resident_kv == "required"; });
    const char* env = std::getenv("CANN_LM_KV35");
    const hiai::Kv35Mode mode = hiai::ResolveKv35Mode(env, max_batch, kv_max_len, resident_required);
    if (mode == hiai::Kv35Mode::Off && resident_required && max_batch == 1 &&
        hiai::IsSupportedKv35Capacity(kv_max_len)) {
        CANN_LLM_LOGW("kv35: resident_kv=required, keeping ordinary full allocation");
    }
    return mode;
#else
    static_cast<void>(max_batch);
    static_cast<void>(kv_max_len);
    return hiai::Kv35Mode::Off;
#endif
}

void AutoregressivePipelineExecutor::ConfigureContextKv35_(KvCachePool& pool) const noexcept
{
    const hiai::Kv35Mode kv35 = ResolveKv35Mode_(pool.max_batch_size(), pool.kv_cache_max_len());
    if (kv35 == hiai::Kv35Mode::Off) {
        return;
    }
    pool.ConfigureKv35(kv35);
    CANN_LLM_LOGI("kv35: mode=%d enabled for %dK QSA KV codes (initial=16K, dynamic grow)", static_cast<int>(kv35),
                  pool.kv_cache_max_len() / 1024);
}

Status AutoregressivePipelineExecutor::PopulateContextPool(KvCachePool& pool)
{
    if (!kv_pool_ || kv_pool_->KvLayerIds().empty()) {
        return Status::SUCCESS;
    }
    const auto& layers = kv_pool_->KvLayerIds();
    const bool any = std::any_of(layers.begin(), layers.end(),
                                 [this](int layer) { return kv_pool_->KvDesc(layer, false).has_value(); });
    if (!any) {
        CANN_LLM_LOGD("pipeline.create_context: template desc ledger empty — "
                      "zero-tensor context (host/stub form, Q12)");
        return Status::SUCCESS;
    }
    if (!kv_pool_->DescLedgerComplete()) {
        CANN_LLM_LOGE("pipeline.create_context: template desc ledger incomplete — "
                      "拒绝建 Context（all-or-nothing）");
        return Status::FAILURE;
    }
    ConfigureContextKv35_(pool);
    for (const int layer : kv_pool_->KvLayerIds()) {
        for (int kv = 0; kv < 2; ++kv) {
            const bool is_value = (kv == 1);
            std::optional<TensorDesc> d = kv_pool_->KvDesc(layer, is_value);
            if (!d) {
                CANN_LLM_LOGE("pipeline.create_context: template pool desc "
                              "missing (layer=%d, %s) — 账本不完整，拒绝",
                              layer, is_value ? "V" : "K");
                return Status::FAILURE;
            }
            Status ensure_status = pool.EnsureKvTensor(layer, is_value, *d);
            if (!ensure_status.ok()) {
                CANN_LLM_LOGE("pipeline.create_context: EnsureKvTensor failed "
                              "(layer=%d, %s, st=%d) — Context 不诞生"
                              "（all-or-nothing）",
                              layer, is_value ? "V" : "K", ensure_status.code);
                return ensure_status; // cache 不入注册表 = 已建层自然回滚
            }
        }
    }
    return Status::SUCCESS;
}

int AutoregressivePipelineExecutor::HiddenSize() const noexcept { return parsed_ ? parsed_->model.hidden_size : 0; }

std::string AutoregressivePipelineExecutor::ModelType() const
{
    return parsed_ ? parsed_->model.model_type : std::string{};
}

Status AutoregressivePipelineExecutor::CreateContext(Context* out)
{
    return CreateContextWithCachePolicy(out, CachePolicyMode::Default);
}

Status AutoregressivePipelineExecutor::CreateContextWithCachePolicy(Context* out, CachePolicyMode mode)
{
    const auto* policy = CachePolicy::Resolve(mode);
    const bool explicitPolicy = mode != CachePolicyMode::Default && mode != CachePolicyMode::Disabled;
    if (!out || (explicitPolicy && (!policy || cache_capability_ != CacheCapability::Checkpoint))) {
        return Status::INVALID_ARGUMENT;
    }

    ContextId id;
    id.value = next_context_id_.fetch_add(1, std::memory_order_relaxed);

    auto ctx = Context::CreateWithId(id);

    // ADR-0002 KV tensor 建点迁移：Context 池 KV tensor 在此实建（原 Load
    // 期 EnsureKvTensor 全部前移至此）。建池动作全程在 context_mtx_ 外——
    // 失败则 XX不入 context_caches_，已建 tensor 随 shared_ptr 析构
    // 自然回滚（all-or-nothing，Q11 裁定 a：任一层失败 Context 不诞生），
    // 不留半建池于注册表。
    // Each context owns its KV pool and optional recurrent checkpoints.
    ContextCache cache;
    cache.pool = std::make_shared<KvCachePool>(
        parsed_->decode_batch_size, parsed_->model.kv_cache_max_len, parsed_->model.num_hidden_layers,
        parsed_->model.num_attention_kv_heads, parsed_->model.num_attention_head_dims, parsed_->model.layer_types,
        parsed_->model.sliding_window, parsed_->model.init_token_len, PrefillMaxLen(parsed_->model.prefill_len),
        parsed_->model.sliding_window_head_dim); // 双池同参（BindFrom 同层表前提）
    if (!cache.pool) {
        return Status::FAILURE;
    }

    if (const auto status = PopulateContextPool(*cache.pool); !status.ok()) {
        return status;
    }

    if (speculator_ && speculator_->HasDraftKvInputs()) {
        if (const auto status = speculator_->CreateContextState(&cache.dspark_state); !status.ok()) {
            return status;
        }
    }

    cache.history = std::make_shared<HistoryPromptManager>();
    cache.mrope = std::make_shared<MRoPEContextState>();
    if (policy != nullptr) {
        cache.linear = std::make_shared<LinearCheckpoints>(*policy);
    }
    // Hybrid GDN/linear_attention models (e.g., Qwen4) support multi-turn prefix reuse
    // and checkpointed rollback via StateCheckpointStore in AlignPromptCache().
    const bool checkpoint_prompt_cache = !cache.linear && state_checkpoints_ && state_pool_ &&
                                         state_pool_->NumLinearLayers() > 0 &&
                                         (parsed_->model.image_token_id < 0 || parsed_->model.model_type == "qwen4");
    cache.history->SetEnabled(
        mode != CachePolicyMode::Disabled &&
        (cache.linear || cache_capability_ == CacheCapability::Trimmable || checkpoint_prompt_cache));
    // 锚定段台账镜像（design §3.3"台账侧同步维护"）：值随配置恒定，
    // 构造期一次写入。
    cache.history->SetInitTokenLen(static_cast<std::size_t>(parsed_->model.init_token_len));

    {
        std::lock_guard<std::mutex> lk(context_mtx_);
        contexts_[id] = ctx; // copy（Context 可复制，共享内部状态）
        context_caches_[id] = std::move(cache);
    }

    // CreateContext 不触碰换绑面（S4 例外：恒成功）；活动 Context 不因新
    // Context 诞生而改变（S1 只登记+建 tensor）。
    *out = ctx;
    return Status::SUCCESS;
}

Status AutoregressivePipelineExecutor::RebindContextResources(const ContextCache& cache, ContextId cid)
{
    if (speculator_ && speculator_->HasDraftKvInputs() &&
        (!cache.dspark_state || cache.dspark_state->draft_kv_tensors.size() != speculator_->DraftKvSlotCount())) {
        CANN_LLM_LOGE("pipeline.set_context: missing or malformed dspark context state (id=%llu)",
                      static_cast<unsigned long long>(cid.value));
        return Status::INVALID_STATE;
    }
    if (cache.pool) {
        if (const auto st = cache.pool->PrepareKv35Binding(); !st.ok()) {
            return st;
        }
    }
    const Status bind_status = kv_pool_ ? kv_pool_->BindFrom(*cache.pool) : Status::SUCCESS;
    const Status prefill_rebind = prefill_executor_.RebindKvPool(cache.pool);
    Status extra_prefill_rebind = Status::SUCCESS;
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor && bucket.rows > 0) {
            extra_prefill_rebind = bucket.executor->RebindKvPool(cache.pool);
            if (!extra_prefill_rebind.ok()) {
                break;
            }
        }
    }
    const Status decode_rebind = decode_executor_.RebindKvPool(cache.pool);
    const Status verify_rebind = verify_executor_.RebindKvPool(cache.pool);
    const Status spec_pool_rebind = active_speculator_ ? active_speculator_->RebindKvPool(cache.pool) : Status::SUCCESS;
    const Status spec_ctx_rebind = (speculator_ && speculator_->HasDraftKvInputs()) ?
                                       speculator_->BindContextState(cache.dspark_state) :
                                       Status::SUCCESS;
    for (const Status st : {bind_status, prefill_rebind, extra_prefill_rebind, decode_rebind, verify_rebind,
                            spec_pool_rebind, spec_ctx_rebind}) {
        if (!st.ok()) {
            CANN_LLM_LOGE("pipeline.set_context: rebind failed (bind=%d, prefill=%d, extra_prefill=%d, "
                          "decode=%d, verify=%d, spec_pool=%d, spec_ctx=%d, id=%llu)",
                          bind_status.code, prefill_rebind.code, extra_prefill_rebind.code, decode_rebind.code,
                          verify_rebind.code, spec_pool_rebind.code, spec_ctx_rebind.code,
                          static_cast<unsigned long long>(cid.value));
            return st;
        }
    }
    assembler_->RebindPool(cache.pool);
    return Status::SUCCESS;
}

Status AutoregressivePipelineExecutor::SetContext(ContextId cid)
{
    {
        std::lock_guard<std::mutex> scheduler_lock(scheduler_.mtx_);
        std::lock_guard<std::mutex> lk(context_mtx_);
        auto it = context_caches_.find(cid);
        if (it == context_caches_.end() || !it->second.pool) {
            CANN_LLM_LOGW("pipeline.set_context: context not found (id=%llu)",
                          static_cast<unsigned long long>(cid.value));
            return Status::NOT_FOUND;
        }
        if (active_context_ && *active_context_ == cid) {
            return Status::SUCCESS;
        }
        if (!active_generates_.empty() || scheduler_.HasActiveTasksLocked()) {
            CANN_LLM_LOGW("pipeline.set_context: requires idle executor (id=%llu, "
                          "in_flight=%zu) — S4",
                          static_cast<unsigned long long>(cid.value), active_generates_.size());
            return Status::INVALID_STATE;
        }
    }
    FlushPendingTurnCheckpoints_(/*skip_if_stopping=*/false);
    std::optional<ContextId> prev;
    {
        std::lock_guard<std::mutex> scheduler_lock(scheduler_.mtx_);
        std::lock_guard<std::mutex> lk(context_mtx_);
        // S3：未注册
        auto it = context_caches_.find(cid);
        if (it == context_caches_.end() || !it->second.pool) {
            CANN_LLM_LOGW("pipeline.set_context: context not found (id=%llu)",
                          static_cast<unsigned long long>(cid.value));
            return Status::NOT_FOUND;
        }
        // S5：目标即当前活动 → 幂等早退
        if (active_context_ && *active_context_ == cid) {
            return Status::SUCCESS;
        }
        // S4：有在飞请求 → 拒绝（Executor 全局口径）。
        if (!active_generates_.empty() || scheduler_.HasActiveTasksLocked()) {
            CANN_LLM_LOGW("pipeline.set_context: requires idle executor (id=%llu, "
                          "in_flight=%zu) — S4",
                          static_cast<unsigned long long>(cid.value), active_generates_.size());
            return Status::INVALID_STATE;
        }
        prev = active_context_;
        if (const Status st = RebindContextResources(it->second, cid); !st.ok()) {
            return st;
        }
        active_context_ = cid;
    }

    // REQ-11 变更日志（锁外；语义沿用现埋点，触发点自 worker 隐式换绑
    // 改为 SetContext 显式切换）
    CANN_LLM_LOGI("promptcache.rebind: ctx_old=%s ctx_new=%llu", prev ? std::to_string(prev->value).c_str() : "(none)",
                  static_cast<unsigned long long>(cid.value));
    return Status::SUCCESS;
}

Status AutoregressivePipelineExecutor::ValidateDestroyLocked_(ContextId cid, bool& should_continue) const
{
    should_continue = false;
    const bool registered = contexts_.count(cid) > 0;
    if (registered && active_generates_.count(cid) > 0) {
        CANN_LLM_LOGW("pipeline.destroy_context: in-flight requests exist (id=%llu) "
                      "— S7 拒绝，请先 CancelContext",
                      static_cast<unsigned long long>(cid.value));
        return Status::INVALID_STATE;
    }
    if (!registered) {
        return Status::SUCCESS; // S8：重销毁幂等
    }
    should_continue = true;
    return Status::SUCCESS;
}

void AutoregressivePipelineExecutor::DetachActiveContextLocked_()
{
    if (kv_pool_ != nullptr) {
        kv_pool_->ClearTensors(); // 模板池转发列表回"未指向"态
    }
    prefill_executor_.DetachKvPool(); // 执行器 KV 工位回空占位
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor != nullptr && bucket.rows > 0) {
            bucket.executor->DetachKvPool();
        }
    }
    decode_executor_.DetachKvPool(); // + pool_ 引用置空
    verify_executor_.DetachKvPool();
    if (active_speculator_ != nullptr) {
        static_cast<void>(active_speculator_->DetachKvPool());
    }
    active_context_.reset();
}

Status AutoregressivePipelineExecutor::DestroyContext(ContextId cid)
{
    // S7：在飞请求存在 → 显式拒绝（Q5 用户裁定；不再隐式 Cancel——带在飞
    // 销毁是调用方时序错误）。S8：已销毁幂等 SUCCESS。
    {
        std::lock_guard<std::mutex> scheduler_lock(scheduler_.mtx_);
        std::lock_guard<std::mutex> lk(context_mtx_);
        bool should_continue = false;
        const Status st = ValidateDestroyLocked_(cid, should_continue);
        if (!st.ok() || !should_continue) {
            return st;
        }
    }
    CancelPendingTurnCheckpoints_(cid);
    {
        std::lock_guard<std::mutex> scheduler_lock(scheduler_.mtx_);
        std::lock_guard<std::mutex> lk(context_mtx_);
        bool should_continue = false;
        const Status st = ValidateDestroyLocked_(cid, should_continue);
        if (!st.ok() || !should_continue) {
            return st;
        }
        // S6：销毁的正是活动 Context（无在飞）→ 允许；绑定清空回无活动态，
        // 不隐式 fallback 到其他存活 Context。空占位工位由 S2 门禁保证
        // 不可达 Run。非活动 Context 仅释放条目（shared_ptr 自然析构
        // KV tensor 显存）。
        if (active_context_ && *active_context_ == cid) {
            DetachActiveContextLocked_();
        }
        const bool owned_shared_state = state_pool_owner_ctx_.has_value() && *state_pool_owner_ctx_ == cid;
        if (owned_shared_state) {
            state_pool_owner_ctx_.reset();
        }
        contexts_.erase(cid);
        context_caches_.erase(cid);   // 池/台账 shared_ptr 随条目释放（REQ-7）
        active_generates_.erase(cid); // 防御清账（S7 已拒，正常不可达）
        if (owned_shared_state) {
            if (state_pool_ != nullptr) {
                static_cast<void>(state_pool_->ResetAllLanes());
            }
            RebuildPleAndResetMtp3_({});
        }
    }
    EraseMtp3CheckpointsForContext_(cid);
    if (state_checkpoints_ != nullptr) {
        state_checkpoints_->RemoveContextCheckpoints(cid.value);
    }
    return Status::SUCCESS;
}

Status AutoregressivePipelineExecutor::ConfigureContext(ContextId cid, const ContextOptions&)
{
    std::lock_guard<std::mutex> lk(context_mtx_);
    if (contexts_.find(cid) == contexts_.end()) {
        return Status::NOT_FOUND;
    }
    // ContextOptions 为空占位，当前无配置项
    return Status::SUCCESS;
}

Status AutoregressivePipelineExecutor::CancelContext(ContextId cid)
{
    // 防死锁（通道②接线后必守）：Scheduler 各终态点会调用 req->rollback_cache
    // 闭包 → ResolveCache_ 需拿 context_mtx_。若本函数持 context_mtx_ 同时调
    // scheduler_.CancelContext（内部持 scheduler mtx_），则与 worker 路径
    // （scheduler Step 先持 mtx_ 终态化 → 释放后 pipeline 走 context_mtx_）
    // 构成 ABBA。故先出锁判存在性，再无锁委托 Scheduler。
    {
        std::lock_guard<std::mutex> lk(context_mtx_);
        if (contexts_.find(cid) == contexts_.end()) {
            return Status::NOT_FOUND;
        }
    }
    static_cast<void>(scheduler_.CancelContext(cid));
    return Status::SUCCESS;
}

// ── 推理 ──────────────────────────────────────────────────────────────────────

Status AutoregressivePipelineExecutor::Generate(const Prompt& prompt, const SamplingParams& sp,
                                                const RequestOptions& ro, Result* out)
{
    RequestHandle handle;
    Status st = GenerateAsync(prompt, sp, ro, &handle, {});
    if (!st.ok()) {
        return st;
    }
    return handle.Wait(out);
}

Status AutoregressivePipelineExecutor::ReserveActiveContext(ContextId& cid)
{
    std::lock_guard<std::mutex> lk(context_mtx_);
    if (!active_context_) {
        CANN_LLM_LOGW("pipeline.submit: no active context — SetContext required "
                      "before Generate (S2)");
        return Status::INVALID_STATE;
    }
    cid = *active_context_;
    if (active_generates_.count(cid) > 0) {
        CANN_LLM_LOGW("pipeline.submit: concurrent generate on active context (id=%llu)",
                      static_cast<unsigned long long>(cid.value));
        return Status::INVALID_STATE;
    }
    active_generates_.insert(cid);
    return Status::SUCCESS;
}

void AutoregressivePipelineExecutor::EnsureRollbackCheckpoint_(ContextId cid, const ContextCache& cache,
                                                               PreparedRequest& prepared)
{
    if (prepared.pool_snapshot == 0 || !state_checkpoints_ ||
        prepared.history_snapshot.size() < prepared.pool_snapshot) {
        return;
    }
    std::vector<TokenId> committed(
        prepared.history_snapshot.begin(),
        prepared.history_snapshot.begin() + static_cast<std::ptrdiff_t>(prepared.pool_snapshot));
    const auto existing = state_checkpoints_->FindBestCheckpoint(cid.value, committed,
                                                                 static_cast<uint32_t>(prepared.pool_snapshot));
    if (existing && existing->token_pos == prepared.pool_snapshot) {
        prepared.rollback_checkpoint_id = existing->checkpoint_id;
    } else {
        if (mtp3_.IsLoaded()) {
            mtp3_.SyncCommittedSlotZero();
        }
        const int32_t cur_delta = cache.mrope ? cache.mrope->delta : 0;
        const auto* cur_imgs = cache.mrope ? &cache.mrope->images : nullptr;
        prepared.rollback_checkpoint_id = SaveStateCheckpoint_(cid, committed, /*pinned_anchor=*/false, cur_delta,
                                                               cur_imgs);
    }
}

namespace {

struct ScopedPlePrefetchPos {
    std::size_t& slot;
    std::size_t prev = 0;
    ScopedPlePrefetchPos(std::size_t& target, std::size_t pos) noexcept : slot(target), prev(target) { slot = pos; }
    ~ScopedPlePrefetchPos() noexcept { slot = prev; }
    ScopedPlePrefetchPos(const ScopedPlePrefetchPos&) = delete;
    ScopedPlePrefetchPos& operator=(const ScopedPlePrefetchPos&) = delete;
};

} // namespace

bool AutoregressivePipelineExecutor::TryStartFirstChunkPlePrefetch_(const PreparedRequest& prepared,
                                                                    std::size_t reusable_pos)
{
    PleEmbeddingTable* ple_table = scheduler_.ple_table_.get();
    const bool has_modality = !prepared.modality_rows.positions.empty();
    // PrepareRequest holds context_mtx_. Skip speculative prefetch rather than
    // blocking on the scheduler in the reverse order of cancellation cleanup.
    std::unique_lock<std::mutex> scheduler_lock(scheduler_.mtx_, std::try_to_lock);
    if (!scheduler_lock || ple_table == nullptr || !ple_table->Loaded() || scheduler_.HasActiveTasksLocked() ||
        has_modality || reusable_pos == 0 || reusable_pos >= prepared.prompt_ids.size()) {
        return false;
    }
    std::vector<std::vector<TokenId>> preview_chunks;
    if (!preprocessor_.SliceChunks(prepared.prompt_ids, reusable_pos, &preview_chunks).ok() || preview_chunks.empty() ||
        preview_chunks[0].size() < 64u) {
        return false;
    }
    const auto& chunk0 = preview_chunks[0];
    const auto [exec0, rows0] = scheduler_.SelectPrefillBucket(chunk0.size());
    static_cast<void>(rows0);
    if (exec0 == nullptr) {
        return false;
    }
    const auto& name_idx = exec0->InputNameIndex();
    const auto ple_it = name_idx.find("ple_embedding");
    if (ple_it == name_idx.end() || ple_it->second >= exec0->InputTensors().size()) {
        return false;
    }
    const auto& ple_tensor = exec0->InputTensors()[ple_it->second];
    if (ple_tensor == nullptr || ple_tensor->GetData() == nullptr) {
        return false;
    }
    // Align PLE N-gram tail to restored prefix [0..reusable_pos) and start zero-copy background
    // pread directly into exec0's ple_embedding buffer before checkpoint restore / submission.
    ple_table->Reset();
    const std::size_t tail = std::min<std::size_t>(2u, reusable_pos);
    ple_table->AdvanceTail(prepared.prompt_ids.data() + (reusable_pos - tail), tail);
    PleFillOptions fill_opts{};
    fill_opts.next_ids = chunk0.data();
    fill_opts.next_live_count = chunk0.size();
    fill_opts.zero_pad_tail = false;
    fill_opts.next_direct_tensor = ple_tensor;
    const Status st = ple_table->FillPleEmbedding(chunk0.data(), /*live_count=*/0, ple_tensor, fill_opts);
    if (!st.ok()) {
        ple_table->Reset();
        return false;
    }
    return true;
}

bool AutoregressivePipelineExecutor::TryRestoreStateCheckpoint_(ContextId cid, ContextCache& cache,
                                                                PreparedRequest& prepared)
{
    if (state_checkpoints_ == nullptr) {
        return false;
    }
    const auto ckpt = state_checkpoints_->FindBestCheckpoint(cid.value, prepared.prompt_ids,
                                                             static_cast<uint32_t>(prepared.reusable));
    if (!ckpt || ckpt->token_pos == 0 || ckpt->token_pos >= prepared.prompt_ids.size()) {
        return false;
    }
    std::vector<TokenId> prefix(prepared.prompt_ids.begin(),
                                prepared.prompt_ids.begin() + static_cast<std::ptrdiff_t>(ckpt->token_pos));
    const bool ple_prefetched = TryStartFirstChunkPlePrefetch_(prepared, ckpt->token_pos);
    int32_t restored_delta = 0;
    std::vector<Qwen4ImageSpan> restored_images;
    bool restored = false;
    {
        ScopedPlePrefetchPos guard(prefetched_ple_reusable_pos_,
                                   ple_prefetched ? static_cast<std::size_t>(ckpt->token_pos) : 0u);
        restored = RestoreStateCheckpoint_(cid, ckpt->checkpoint_id, prefix, &restored_delta, &restored_images);
    }
    if (!restored) {
        if (ple_prefetched && scheduler_.ple_table_ != nullptr) {
            scheduler_.ple_table_->Reset();
        }
        return false;
    }
    cache.history->Restore(prefix);
    prepared.reusable = ckpt->token_pos;
    prepared.history_snapshot = std::move(prefix);
    prepared.pool_snapshot = ckpt->token_pos;
    prepared.rollback_checkpoint_id = ckpt->checkpoint_id;
    prepared.mrope_prev_delta = restored_delta;
    if (cache.mrope != nullptr) {
        cache.mrope->delta = restored_delta;
        cache.mrope->images = std::move(restored_images);
    }
    CANN_LLM_LOGI("promptcache.match: restored GDN/PLE checkpoint ckpt=%llu pos=%u (ctx=%llu)",
                  static_cast<unsigned long long>(ckpt->checkpoint_id), ckpt->token_pos,
                  static_cast<unsigned long long>(cid.value));
    return true;
}

void AutoregressivePipelineExecutor::AlignStatePoolCache_(ContextId cid, ContextCache& cache, PreparedRequest& prepared)
{
    EnsureRollbackCheckpoint_(cid, cache, prepared);
    // Handle BOTH lcp == pool_snapshot (reusable < pool_snapshot due to last-token recompute) AND
    // lcp == history == pool_snapshot + 1 after max_tokens hit (reusable > pool_snapshot) without full rebuild
    // (ENG-19).
    const bool snap_to_pool = (prepared.mstats.lcp >= prepared.pool_snapshot && prepared.pool_snapshot > 0 &&
                               prepared.prompt_ids.size() > prepared.pool_snapshot &&
                               prepared.reusable != prepared.pool_snapshot) ||
                              prepared.reusable > prepared.pool_snapshot;
    if (snap_to_pool) {
        prepared.reusable = prepared.pool_snapshot;
        std::vector<TokenId> trimmed(
            prepared.history_snapshot.begin(),
            prepared.history_snapshot.begin() +
                static_cast<std::ptrdiff_t>(std::min(prepared.history_snapshot.size(), prepared.pool_snapshot)));
        cache.history->Restore(std::move(trimmed));
    }
    if (prepared.reusable == 0) {
        return;
    }
    if (prepared.reusable >= prepared.pool_snapshot) {
        static_cast<void>(TryStartFirstChunkPlePrefetch_(prepared, prepared.reusable));
        return;
    }
    if (TryRestoreStateCheckpoint_(cid, cache, prepared)) {
        return;
    }
    CANN_LLM_LOGI("promptcache.match: no valid GDN/PLE checkpoint <= %zu (pool_total=%zu, history=%zu, ctx=%llu) "
                  "— degrading to full rebuild",
                  prepared.reusable, prepared.pool_snapshot, prepared.mstats.history_len,
                  static_cast<unsigned long long>(cid.value));
    prepared.reusable = 0;
    prepared.rollback_checkpoint_id = 0;
    cache.history->Clear();
}

void AutoregressivePipelineExecutor::ApplyResumeSlot_(ContextCache& cache, PreparedRequest& prepared)
{
    if (prepared.reusable == 0) {
        if (prepared.mstats.history_len > 0) {
            cache.pool->ResetLedgerOnSlot(cache.history->KvSlotId());
        }
        return;
    }
    const int bound_slot = cache.history->KvSlotId();
    if (cache.pool->ResumeSlot(bound_slot, prepared.reusable).ok()) {
        prepared.prefill_slot = bound_slot;
        return;
    }
    prepared.reusable = 0;
    prepared.rollback_checkpoint_id = 0;
    if (cache.linear) {
        cache.linear->DropPoints();
    }
    cache.pool->ResetLedgerOnSlot(bound_slot);
    cache.history->Clear();
    if (cache.mrope) {
        cache.mrope->delta = 0;
        cache.mrope->images.clear();
    }
    if (state_pool_) {
        static_cast<void>(state_pool_->ResetLane(bound_slot));
        RebuildPleAndResetMtp3_({});
    } else if (scheduler_.ple_table_) {
        scheduler_.ple_table_->Reset();
    }
}

bool AutoregressivePipelineExecutor::HasSharedStatefulResources_() const noexcept
{
    return (state_pool_ && (state_pool_->NumLinearLayers() > 0 || !state_pool_->FullLayerIds().empty() ||
                            state_pool_->PleHistoryTensor() != nullptr)) ||
           (scheduler_.ple_table_ != nullptr) || mtp3_.IsLoaded();
}

// Caller holds context_mtx_ (PrepareRequest / PromptCacheTestPeer::AlignAndBuild).
void AutoregressivePipelineExecutor::SyncSharedStateOwnerForContext_(ContextId cid, ContextCache& cache)
{
    if (!HasSharedStatefulResources_()) {
        return;
    }
    bool need_invalidation = false;
    std::optional<ContextId> prev_owner;
    if (state_pool_owner_ctx_.has_value() && *state_pool_owner_ctx_ != cid) {
        prev_owner = state_pool_owner_ctx_;
        if (auto prev_it = context_caches_.find(*prev_owner); prev_it != context_caches_.end()) {
            prev_it->second.shared_state_dirty = true;
        }
        need_invalidation = true;
    }
    if (cache.shared_state_dirty) {
        need_invalidation = true;
        cache.shared_state_dirty = false;
    }
    state_pool_owner_ctx_ = cid;
    if (!need_invalidation) {
        return;
    }
    // Executor-global state_pool_ (GDN/QSA/PLE), ple_table_, and mtp3_ belong to another context (or were
    // dirtied while another context ran). Reset them and invalidate this context's prefix cache because
    // QsaScale/QsaIndex are not snapshotted in StateCheckpointStore (ENG-05).
    const SlotId bound_slot = cache.history ? cache.history->KvSlotId() : 0;
    if (state_pool_) {
        static_cast<void>(state_pool_->ResetAllLanes());
        InvalidateAllExecutorsCacheStatus_();
    }
    RebuildPleAndResetMtp3_({});
    if (cache.linear) {
        ClearLinearCache(cache, /*reset_shared_state=*/false);
    } else {
        if (cache.history) {
            cache.history->Clear();
        }
        if (cache.pool) {
            cache.pool->ResetLedgerOnSlot(bound_slot);
        }
        if (cache.mrope) {
            cache.mrope->delta = 0;
            cache.mrope->images.clear();
        }
    }
    EraseMtp3CheckpointsForContext_(cid);
    if (state_checkpoints_) {
        state_checkpoints_->RemoveContextCheckpoints(cid.value);
    }
    CANN_LLM_LOGI("promptcache.context_switch: reset shared state_pool/ple/mtp3 (prev_owner=%s, new_ctx=%llu)",
                  prev_owner ? std::to_string(prev_owner->value).c_str() : "(none)",
                  static_cast<unsigned long long>(cid.value));
}

namespace {

static constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

uint32_t Sha256Rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }

void Sha256ExpandSchedule(const uint8_t block[64], uint32_t w[64]) noexcept
{
    for (std::size_t i = 0; i < 16u; ++i) {
        const std::size_t base = i * 4u;
        w[i] = (static_cast<uint32_t>(block[base]) << 24) | (static_cast<uint32_t>(block[base + 1u]) << 16) |
               (static_cast<uint32_t>(block[base + 2u]) << 8) | static_cast<uint32_t>(block[base + 3u]);
    }
    for (std::size_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = Sha256Rotr(w[i - 15u], 7u) ^ Sha256Rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = Sha256Rotr(w[i - 2u], 17u) ^ Sha256Rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
}

void Sha256ProcessBlock(uint32_t h[8], const uint8_t block[64]) noexcept
{
    uint32_t w[64]{};
    Sha256ExpandSchedule(block, w);
    uint32_t a = h[0];
    uint32_t b = h[1];
    uint32_t c = h[2];
    uint32_t d = h[3];
    uint32_t e = h[4];
    uint32_t f = h[5];
    uint32_t g = h[6];
    uint32_t hh = h[7];
    for (std::size_t i = 0; i < 64u; ++i) {
        const uint32_t s1 = Sha256Rotr(e, 6u) ^ Sha256Rotr(e, 11u) ^ Sha256Rotr(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = Sha256Rotr(a, 2u) ^ Sha256Rotr(a, 13u) ^ Sha256Rotr(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

std::array<uint8_t, 32> Sha256Bytes(const uint8_t* data, std::size_t len) noexcept
{
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::size_t off = 0;
    while (len - off >= 64u) {
        Sha256ProcessBlock(h, data + off);
        off += 64u;
    }
    uint8_t tail[128]{};
    const std::size_t rem = len - off;
    if (rem > 0u && data != nullptr) {
        std::copy_n(data + off, rem, tail);
    }
    tail[rem] = 0x80u;
    const std::size_t total_blocks = (rem + 9u <= 64u) ? 1u : 2u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    const std::size_t len_off = total_blocks * 64u - 8u;
    for (std::size_t i = 0; i < 8u; ++i) {
        tail[len_off + i] = static_cast<uint8_t>((bit_len >> (56u - 8u * i)) & 0xFFu);
    }
    Sha256ProcessBlock(h, tail);
    if (total_blocks == 2u) {
        Sha256ProcessBlock(h, tail + 64u);
    }
    std::array<uint8_t, 32> digest{};
    for (std::size_t i = 0; i < 8u; ++i) {
        const std::size_t base = i * 4u;
        digest[base] = static_cast<uint8_t>((h[i] >> 24u) & 0xFFu);
        digest[base + 1u] = static_cast<uint8_t>((h[i] >> 16u) & 0xFFu);
        digest[base + 2u] = static_cast<uint8_t>((h[i] >> 8u) & 0xFFu);
        digest[base + 3u] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return digest;
}

std::size_t ExactISqrt(std::size_t n) noexcept
{
    if (n == 0) {
        return 0;
    }
    std::size_t lo = 1;
    std::size_t hi = std::min<std::size_t>(n, 1u << 16);
    while (lo <= hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (mid == n / mid && n % mid == 0) {
            return mid;
        }
        if (mid < n / mid) {
            lo = mid + 1;
        } else {
            if (mid == 0) {
                break;
            }
            hi = mid - 1;
        }
    }
    return 0;
}

struct Qwen4ImageSpanParams {
    int image_token_id = -1;
    int spatial_merge_size = 0;
    std::size_t hidden = 0;
};

struct Qwen4SpanBuildState {
    const Prompt& prompt;
    const ModalityRows& modality;
    int spatial_merge_size = 0;
    std::size_t row_bytes = 0;
    std::size_t emb_row_cursor = 0;
    std::size_t grid_idx = 0;
};

bool AppendSingleQwen4Span(Qwen4SpanBuildState& state, std::size_t pos, std::size_t count,
                           const std::array<int32_t, 3>& thw, std::vector<RequestImpl::Qwen4ImageSpan>& out)
{
    if (count == 0 || state.emb_row_cursor + count > state.modality.bytes.size() / state.row_bytes) {
        return false;
    }
    RequestImpl::Qwen4ImageSpan span;
    span.begin = pos;
    span.end = pos + count;
    span.grid_thw = thw;
    const std::size_t img_bytes = count * state.row_bytes;
    span.identity.size = static_cast<uint64_t>(img_bytes);
    span.identity.digest = Sha256Bytes(state.modality.bytes.data() + state.emb_row_cursor * state.row_bytes, img_bytes);
    out.push_back(span);
    state.emb_row_cursor += count;
    return true;
}

bool AppendQwen4GridImageRun(Qwen4SpanBuildState& state, std::size_t pos, std::size_t remaining,
                             std::vector<RequestImpl::Qwen4ImageSpan>& out)
{
    while (remaining > 0) {
        if (state.grid_idx >= state.prompt.mrope_grid_thw.size()) {
            return false;
        }
        const auto& thw = state.prompt.mrope_grid_thw[state.grid_idx++];
        if (thw[0] <= 0 || thw[1] <= 0 || thw[2] <= 0 || thw[1] % state.spatial_merge_size != 0 ||
            thw[2] % state.spatial_merge_size != 0) {
            return false;
        }
        const int64_t llm_h = thw[1] / state.spatial_merge_size;
        const int64_t llm_w = thw[2] / state.spatial_merge_size;
        const int64_t hw = llm_h * llm_w;
        if (hw <= 0 || thw[0] > static_cast<int64_t>(remaining) / hw) {
            return false;
        }
        const auto n = static_cast<std::size_t>(thw[0] * hw);
        if (n > remaining || !AppendSingleQwen4Span(state, pos, n, thw, out)) {
            return false;
        }
        pos += n;
        remaining -= n;
    }
    return true;
}

bool AppendQwen4SquareImageRun(Qwen4SpanBuildState& state, std::size_t pos, std::size_t remaining,
                               std::vector<RequestImpl::Qwen4ImageSpan>& out)
{
    const std::size_t side = ExactISqrt(remaining);
    if (side == 0) {
        return false;
    }
    const auto scaled = static_cast<int32_t>(side * static_cast<std::size_t>(state.spatial_merge_size));
    return AppendSingleQwen4Span(state, pos, remaining, {1, scaled, scaled}, out);
}

bool BuildQwen4ImageSpans(const Prompt& prompt, const std::vector<TokenId>& ids, const ModalityRows& modality,
                          const Qwen4ImageSpanParams& params, std::vector<RequestImpl::Qwen4ImageSpan>* out)
{
    if (out == nullptr || params.image_token_id < 0 || params.spatial_merge_size <= 0 || params.hidden == 0) {
        return false;
    }
    out->clear();
    Qwen4SpanBuildState state{prompt, modality, params.spatial_merge_size, params.hidden * sizeof(uint16_t), 0u, 0u};
    const auto image_tok = static_cast<TokenId>(params.image_token_id);
    std::size_t i = 0;
    while (i < ids.size()) {
        if (ids[i] != image_tok) {
            ++i;
            continue;
        }
        std::size_t run_end = i;
        while (run_end < ids.size() && ids[run_end] == image_tok) {
            ++run_end;
        }
        const bool ok = !prompt.mrope_grid_thw.empty() ? AppendQwen4GridImageRun(state, i, run_end - i, *out) :
                                                         AppendQwen4SquareImageRun(state, i, run_end - i, *out);
        if (!ok) {
            return false;
        }
        i = run_end;
    }
    if (!prompt.mrope_grid_thw.empty() && state.grid_idx != prompt.mrope_grid_thw.size()) {
        return false;
    }
    if (!prompt.image_keys.empty()) {
        if (prompt.image_keys.size() != out->size()) {
            return false;
        }
        for (std::size_t k = 0; k < out->size(); ++k) {
            (*out)[k].identity = prompt.image_keys[k];
        }
    }
    return true;
}

int32_t ComputeQwen4DeltaForPrefix(const std::vector<RequestImpl::Qwen4ImageSpan>& images, std::size_t prefix_len,
                                   int spatial_merge_size) noexcept
{
    if (spatial_merge_size <= 0) {
        return 0;
    }
    int64_t delta = 0;
    for (const auto& img : images) {
        if (img.end > prefix_len) {
            break;
        }
        const int64_t llm_t = img.grid_thw[0];
        const int64_t llm_h = img.grid_thw[1] / spatial_merge_size;
        const int64_t llm_w = img.grid_thw[2] / spatial_merge_size;
        const int64_t adv = std::max({llm_t, llm_h, llm_w});
        const int64_t phys = static_cast<int64_t>(img.end - img.begin);
        delta += (adv - phys);
    }
    return static_cast<int32_t>(delta);
}

std::vector<RequestImpl::Qwen4ImageSpan> FilterImagesUpTo(const std::vector<RequestImpl::Qwen4ImageSpan>& images,
                                                          std::size_t prefix_len)
{
    std::vector<RequestImpl::Qwen4ImageSpan> kept;
    for (const auto& img : images) {
        if (img.end <= prefix_len) {
            kept.push_back(img);
        }
    }
    return kept;
}

} // namespace

void AutoregressivePipelineExecutor::ClampReusableByQwen4Images_(ContextCache& cache, PreparedRequest& prepared)
{
    if (cache.mrope == nullptr || (!prepared.has_qwen4_images && cache.mrope->images.empty())) {
        return;
    }
    const auto& prev_imgs = cache.mrope->images;
    std::size_t image_cap = prepared.reusable;
    if (prepared.has_qwen4_images) {
        const auto& cur_imgs = prepared.qwen4_images;
        std::size_t idx = 0;
        while (idx < prev_imgs.size() && idx < cur_imgs.size() && prev_imgs[idx].Same(cur_imgs[idx]) &&
               prev_imgs[idx].end <= image_cap) {
            ++idx;
        }
        if (idx < prev_imgs.size()) {
            image_cap = std::min(image_cap, prev_imgs[idx].begin);
        }
        if (idx < cur_imgs.size()) {
            image_cap = std::min(image_cap, cur_imgs[idx].begin);
        }
    } else {
        // Pure-text continuation: never split an already-cached image mid-span.
        for (const auto& img : prev_imgs) {
            if (img.begin < image_cap && image_cap < img.end) {
                image_cap = img.begin;
                break;
            }
        }
    }
    if (image_cap < prepared.reusable) {
        prepared.reusable = image_cap;
        prepared.mstats.lcp = std::min(prepared.mstats.lcp, image_cap);
        auto tokens = cache.history->SnapshotTokens();
        if (tokens.size() > prepared.reusable) {
            tokens.resize(prepared.reusable);
            cache.history->Restore(std::move(tokens));
        }
    }
}

void AutoregressivePipelineExecutor::AlignLinearPromptCache_(ContextCache& cache, PreparedRequest& prepared,
                                                             int32_t& linear_resumed_delta)
{
    if (!prepared.has_qwen4_images && prepared.frames.empty() && cache.mrope != nullptr &&
        !cache.mrope->images.empty()) {
        for (const auto& f : cache.linear->frames) {
            if (f.end <= prepared.reusable) {
                prepared.frames.push_back(f);
            }
        }
    }
    const auto cap = cache.linear->Align(
        std::move(prepared.frames), std::min<size_t>(prepared.pool_snapshot, prepared.reusable), prepared.mstats.lcp);
    const bool committed_only = mtp3_.IsLoaded();
    LinearCheckpoints::DraftSnapshot draft;
    prepared.reusable = cache.linear->Resume(*state_pool_, cap, committed_only, &draft, &linear_resumed_delta);
    auto tokens = cache.history->SnapshotTokens();
    tokens.resize(prepared.reusable);
    if (prepared.reusable == 0) {
        RebuildPleAndResetMtp3_({});
        cache.history->Restore(std::move(tokens));
        return;
    }
    InvalidateAllExecutorsCacheStatus_();
    if (committed_only && active_speculator_ == &mtp3_) {
        Mtp3CheckpointMetadata meta;
        meta.token_pos = prepared.reusable;
        meta.prev_target_residual = std::move(draft.prev_target_residual);
        meta.draft_tail = std::move(draft.draft_tail);
        if (draft.valid && mtp3_.RestorePrefixFromCheckpoint(meta, tokens)) {
            RebuildPleOnly_(tokens);
        } else {
            CANN_LLM_LOGW("promptcache.linear: MTP3 draft prefix mismatch at pos=%zu, "
                          "degrading to full rebuild",
                          prepared.reusable);
            prepared.reusable = 0;
            tokens.clear();
            cache.linear->DropPoints();
            static_cast<void>(state_pool_->ResetLane(0));
            RebuildPleAndResetMtp3_({});
        }
    } else {
        RebuildPleOnly_(tokens);
    }
    cache.history->Restore(std::move(tokens));
}

void AutoregressivePipelineExecutor::UpdateMRoPEDeltaAfterAlign_(const ContextCache& cache, PreparedRequest& prepared,
                                                                 std::size_t orig_pool_snapshot,
                                                                 const MRoPEAlignResult& mrope_align)
{
    if (prepared.reusable == 0) {
        prepared.mrope_prev_delta = 0;
        if (cache.mrope != nullptr) {
            cache.mrope->delta = 0;
            cache.mrope->images.clear();
        }
        return;
    }
    if (cache.linear != nullptr) {
        prepared.mrope_prev_delta = mrope_align.linear_resumed_delta;
        if (cache.mrope != nullptr) {
            cache.mrope->delta = mrope_align.linear_resumed_delta;
            cache.mrope->images = FilterImagesUpTo(prepared.qwen4_images_snapshot, prepared.reusable);
        }
        return;
    }
    if (mrope_align.state_ckpt_restored) {
        return;
    }
    if (prepared.reusable >= orig_pool_snapshot) {
        prepared.mrope_prev_delta = prepared.mrope_delta_snapshot;
        return;
    }
    // Trimmable KV-only partial prefix trim: recompute exact delta from surviving cached images.
    const int merge = (parsed_ != nullptr) ? parsed_->model.spatial_merge_size : 2;
    prepared.mrope_prev_delta = ComputeQwen4DeltaForPrefix(prepared.qwen4_images_snapshot, prepared.reusable, merge);
}

void AutoregressivePipelineExecutor::AlignPromptCache(ContextId cid, ContextCache& cache, std::size_t keep_cap,
                                                      PreparedRequest& prepared)
{
    SyncSharedStateOwnerForContext_(cid, cache);
    prepared.linear_cache = (cache.linear != nullptr);
    prepared.history_snapshot = cache.history->SnapshotTokens();
    prepared.pool_snapshot = cache.pool->TotalWritten(cache.history->KvSlotId());
    if (cache.mrope != nullptr) {
        prepared.mrope_delta_snapshot = cache.mrope->delta;
        prepared.qwen4_images_snapshot = cache.mrope->images;
    }
    if (speculator_ != nullptr && cache.dspark_state != nullptr) {
        speculator_->SyncActiveContextState();
        prepared.dspark_snapshot = DSparkSpeculator::SnapshotContextState(*cache.dspark_state);
        prepared.has_dspark_snapshot = true;
    }
    prepared.reusable = cache.history->MatchCachedTokens(prepared.prompt_ids, keep_cap, &prepared.mstats);
    ClampReusableByQwen4Images_(cache, prepared);

    const std::size_t orig_pool_snapshot = prepared.pool_snapshot;
    MRoPEAlignResult mrope_align;
    if (cache.linear != nullptr) {
        AlignLinearPromptCache_(cache, prepared, mrope_align.linear_resumed_delta);
    } else if (state_pool_ != nullptr && state_pool_->NumLinearLayers() > 0) {
        const uint64_t prev_rb = prepared.rollback_checkpoint_id;
        AlignStatePoolCache_(cid, cache, prepared);
        mrope_align.state_ckpt_restored = (prepared.reusable > 0 && prepared.reusable < orig_pool_snapshot &&
                                           prepared.rollback_checkpoint_id != prev_rb);
    } else if (prepared.reusable > prepared.pool_snapshot) {
        prepared.reusable = prepared.pool_snapshot;
        auto tokens = cache.history->SnapshotTokens();
        if (tokens.size() > prepared.reusable) {
            tokens.resize(prepared.reusable);
            cache.history->Restore(std::move(tokens));
        }
    }
    if (cache.linear || HasSharedStatefulResources_()) {
        // Stateful checkpoint restoration aligns the state and KV cursors together.
        ApplyResumeSlot_(cache, prepared);
    } else if (prepared.reusable > 0) {
        // Keep ordinary KV intact until the worker actually starts this request.
        prepared.prefill_slot = cache.history->KvSlotId();
    }
    UpdateMRoPEDeltaAfterAlign_(cache, prepared, orig_pool_snapshot, mrope_align);

    if (speculator_ != nullptr && cache.dspark_state != nullptr) {
        speculator_->AlignContextStateForPromptCache(cache.dspark_state.get(), prepared.reusable,
                                                     prepared.prompt_ids.size());
    }
}

void AutoregressivePipelineExecutor::LogPromptMatch(ContextId cid, const PreparedRequest& prepared)
{
    // REQ-11 比对埋点（单点单条；hit = prepared.reusable > 0；input=0 = 空 prompt）。
    // wrapped 字段语义 = 台账长超 keep_cap（复用保真容量 = 各层环最小值：
    // 新契 min(kv_max, C=W+P)、旧契 kv_max，sliding_kv_seq_dim_rebind D6）
    // ——非仅 kv_max 环绕回；日志格式零变化。
    CANN_LLM_LOGI("promptcache.match: ctx=%llu hit=%d reusable=%zu history=%zu "
                  "input=%zu lcp=%zu wrapped=%d",
                  static_cast<unsigned long long>(cid.value), prepared.reusable > 0 ? 1 : 0, prepared.reusable,
                  prepared.mstats.history_len, prepared.prompt_ids.size(), prepared.mstats.lcp,
                  prepared.mstats.wrapped ? 1 : 0);
}

namespace {

void MergeSpecialTokenOverrides(const TokenizerConfig& cfg, std::vector<std::pair<std::string, int>>& merged)
{
    // Mirror SpecialTokenHandler::merged_added_tokens precedence (meta overrides vocab on literal match).
    for (const auto& kv : cfg.special_tokens) {
        const std::string& lit = kv.first;
        const int tid = kv.second;
        if (tid < 0) {
            continue;
        }
        auto it = std::find_if(merged.begin(), merged.end(), [&lit](const auto& e) { return e.first == lit; });
        if (it != merged.end()) {
            it->second = tid;
        } else {
            merged.emplace_back(lit, tid);
        }
    }
}

bool SanitizeAddedTokens(const std::vector<std::pair<std::string, int>>& merged,
                         std::vector<std::pair<std::string, int>>& clean)
{
    // Filter empty literals (ignored by ExtractAddedTokens), reject non-UTF8 or conflicting duplicate literals.
    clean.clear();
    clean.reserve(merged.size());
    for (const auto& entry : merged) {
        if (entry.first.empty()) {
            continue;
        }
        if (!ValidUtf8Text(entry.first)) {
            return false;
        }
        const std::string& lit = entry.first;
        auto dup = std::find_if(clean.begin(), clean.end(), [&lit](const auto& e) { return e.first == lit; });
        if (dup != clean.end()) {
            if (dup->second != entry.second) {
                return false;
            }
            continue;
        }
        clean.push_back(entry);
    }
    return true;
}

} // namespace

void AutoregressivePipelineExecutor::InitTokenizePrefixCache()
{
    tokenize_added_tokens_.clear();
    tokenize_added_first_byte_.fill(false);
    tokenize_max_added_len_ = 0;
    tokenize_added_loaded_ = false;
    tokenize_add_bos_ = false;
    tokenize_bos_id_ = -1;
    tokenize_add_eos_ = false;
    tokenize_eos_id_ = -1;
    tokenize_cache_ = TokenizePrefixCache{};

    if (!TokenizerReady() || parsed_->algorithm == Algorithm::SPM) {
        return;
    }

    const TokenizerConfig& cfg = parsed_->tokenizer;
    std::vector<std::pair<std::string, int>> merged;
    if (!LoadAddedTokensFromJson(cfg.tokenizer_file, &merged)) {
        return;
    }
    MergeSpecialTokenOverrides(cfg, merged);

    std::vector<std::pair<std::string, int>> clean;
    if (!SanitizeAddedTokens(merged, clean)) {
        return;
    }

    // Sort descending by byte length to match ExtractAddedTokens left-longest precedence.
    std::sort(clean.begin(), clean.end(), [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    for (const auto& entry : clean) {
        tokenize_added_first_byte_[static_cast<unsigned char>(entry.first[0])] = true;
    }
    tokenize_max_added_len_ = clean.empty() ? 0u : clean.front().first.size();
    tokenize_added_tokens_ = std::move(clean);
    tokenize_add_bos_ = cfg.add_bos && cfg.bos_token_id >= 0;
    tokenize_bos_id_ = cfg.bos_token_id;
    tokenize_add_eos_ = cfg.add_eos && cfg.eos_token_id >= 0;
    tokenize_eos_id_ = cfg.eos_token_id;
    tokenize_added_loaded_ = true;
}

bool AutoregressivePipelineExecutor::NoAddedTokenSpansAcrossLcp(std::string_view cur_text, std::size_t cut_byte,
                                                                std::size_t lcp_bytes) const noexcept
{
    if (tokenize_max_added_len_ == 0 || cut_byte == 0) {
        return true;
    }
    const std::size_t p_min = (lcp_bytes + 1u > tokenize_max_added_len_) ? (lcp_bytes + 1u - tokenize_max_added_len_) :
                                                                           0u;
    const std::size_t cur_len = cur_text.size();
    for (std::size_t p = p_min; p < cut_byte; ++p) {
        if (!tokenize_added_first_byte_[static_cast<unsigned char>(cur_text[p])]) {
            continue;
        }
        for (const auto& entry : tokenize_added_tokens_) {
            const std::size_t lit_len = entry.first.size();
            if (p + lit_len <= lcp_bytes) {
                // `tokenize_added_tokens_` is sorted descending by length; shorter literals also stay <= lcp_bytes.
                break;
            }
            if (p + lit_len <= cur_len && cur_text.compare(p, lit_len, entry.first) == 0) {
                return false;
            }
        }
    }
    return true;
}

AutoregressivePipelineExecutor::TokenizeReuseMatch AutoregressivePipelineExecutor::FindTokenizePrefixReuse_(
    std::string_view cur_text) const
{
    TokenizeReuseMatch match;
    if (tokenize_cache_.boundaries.empty()) {
        return match;
    }
    const std::string_view prev_text(tokenize_cache_.prompt_text);
    const std::size_t min_len = std::min(prev_text.size(), cur_text.size());
    const auto mm = std::mismatch(prev_text.begin(), prev_text.begin() + static_cast<std::ptrdiff_t>(min_len),
                                  cur_text.begin());
    const std::size_t lcp_bytes = static_cast<std::size_t>(mm.first - prev_text.begin());

    const auto upper = std::upper_bound(
        tokenize_cache_.boundaries.begin(), tokenize_cache_.boundaries.end(), lcp_bytes,
        [](std::size_t value, const TokenizeBoundary& b) { return value < b.byte_end; });
    std::size_t idx = static_cast<std::size_t>(upper - tokenize_cache_.boundaries.begin());
    while (idx > 0) {
        --idx;
        const TokenizeBoundary& cand = tokenize_cache_.boundaries[idx];
        if (cand.byte_end == 0 || cand.token_end > tokenize_cache_.token_ids.size()) {
            continue;
        }
        // Ensure UTF-8 codepoint boundary so ValidUtf8(cur_text) <=> ValidUtf8(cur_text[byte_end:]).
        if (cand.byte_end < cur_text.size() && (static_cast<unsigned char>(cur_text[cand.byte_end]) & 0xC0u) == 0x80u) {
            continue;
        }
        if (!NoAddedTokenSpansAcrossLcp(cur_text, cand.byte_end, lcp_bytes)) {
            continue;
        }
        match.byte_end = cand.byte_end;
        match.token_end = cand.token_end;
        match.boundary_count = idx + 1u;
        break;
    }
    return match;
}

Status AutoregressivePipelineExecutor::EncodePlainTokenSegment_(std::string_view segment, std::vector<int>& seg_ids,
                                                                std::vector<TokenId>& result)
{
    if (segment.empty()) {
        return Status::SUCCESS;
    }
    EncodeOptions seg_opts;
    seg_opts.add_special_tokens = false;
    seg_ids.clear();
    const Status st = tokenizer_->encode(segment, seg_opts, &seg_ids);
    if (!st.ok()) {
        CANN_LLM_LOGE("preprocess.prefill: encode failed (st=%d)", st.code);
        return st;
    }
    result.reserve(result.size() + seg_ids.size());
    for (int id : seg_ids) {
        result.push_back(static_cast<TokenId>(id));
    }
    return Status::SUCCESS;
}

const std::pair<std::string, int>* AutoregressivePipelineExecutor::MatchAddedTokenAt_(std::string_view text,
                                                                                      std::size_t pos) const noexcept
{
    if (!tokenize_added_first_byte_[static_cast<unsigned char>(text[pos])]) {
        return nullptr;
    }
    const std::size_t n = text.size();
    for (const auto& entry : tokenize_added_tokens_) {
        const std::size_t lit_len = entry.first.size();
        if (pos + lit_len <= n && text.compare(pos, lit_len, entry.first) == 0) {
            return &entry;
        }
    }
    return nullptr;
}

Status AutoregressivePipelineExecutor::EncodeTokenizeSuffix_(std::string_view suffix, std::size_t reuse_byte_end,
                                                             std::vector<TokenId>& result,
                                                             std::vector<TokenizeBoundary>& new_boundaries)
{
    std::vector<int> seg_ids;
    if (tokenize_added_tokens_.empty()) {
        return EncodePlainTokenSegment_(suffix, seg_ids, result);
    }
    std::size_t plain_start = 0;
    std::size_t pos = 0;
    const std::size_t n = suffix.size();
    while (pos < n) {
        const auto* entry = MatchAddedTokenAt_(suffix, pos);
        if (entry == nullptr) {
            ++pos;
            continue;
        }
        if (pos > plain_start) {
            if (const Status st = EncodePlainTokenSegment_(suffix.substr(plain_start, pos - plain_start), seg_ids,
                                                           result);
                !st.ok()) {
                return st;
            }
        }
        result.push_back(static_cast<TokenId>(entry->second));
        pos += entry->first.size();
        new_boundaries.push_back({reuse_byte_end + pos, result.size()});
        plain_start = pos;
    }
    return (n > plain_start) ? EncodePlainTokenSegment_(suffix.substr(plain_start, n - plain_start), seg_ids, result) :
                               Status::SUCCESS;
}

void AutoregressivePipelineExecutor::UpdateTokenizeCache_(const std::string& prompt_text,
                                                          const std::vector<TokenId>& ids,
                                                          std::vector<TokenizeBoundary> boundaries,
                                                          const TokenizeReuseMatch& reuse)
{
    tokenize_cache_.tokenizer_ptr = tokenizer_.get();
    tokenize_cache_.prompt_text = prompt_text;
    tokenize_cache_.token_ids = ids;
    tokenize_cache_.boundaries = std::move(boundaries);
    tokenize_cache_.valid = true;
    tokenize_cache_.last_reused_bytes = reuse.byte_end;
    tokenize_cache_.last_reused_tokens = reuse.token_end;
    tokenize_cache_.last_exact_hit = false;
}

Status AutoregressivePipelineExecutor::TokenizePrefillIncremental_(const Prompt& prompt, std::string_view cur_text,
                                                                   bool cache_matches_tok,
                                                                   std::vector<TokenId>* out_ids)
{
    const TokenizeReuseMatch reuse = cache_matches_tok ? FindTokenizePrefixReuse_(cur_text) : TokenizeReuseMatch{};
    const std::string_view suffix = cur_text.substr(reuse.byte_end);
    if (!ValidUtf8Text(suffix)) {
        CANN_LLM_LOGE("preprocess.prefill: invalid UTF-8 in prompt suffix");
        return Status::INVALID_ARGUMENT;
    }

    std::vector<TokenId> result;
    result.reserve(reuse.token_end + suffix.size() / 3u + 8u);
    std::vector<TokenizeBoundary> new_boundaries;
    new_boundaries.reserve(reuse.boundary_count + 16u);
    if (reuse.byte_end > 0) {
        result.assign(tokenize_cache_.token_ids.begin(),
                      tokenize_cache_.token_ids.begin() + static_cast<std::ptrdiff_t>(reuse.token_end));
        new_boundaries.assign(tokenize_cache_.boundaries.begin(),
                              tokenize_cache_.boundaries.begin() + static_cast<std::ptrdiff_t>(reuse.boundary_count));
    } else if (tokenize_add_bos_) {
        result.push_back(static_cast<TokenId>(tokenize_bos_id_));
    }
    if (const Status st = EncodeTokenizeSuffix_(suffix, reuse.byte_end, result, new_boundaries); !st.ok()) {
        return st;
    }
    if (tokenize_add_eos_) {
        result.push_back(static_cast<TokenId>(tokenize_eos_id_));
    }
    UpdateTokenizeCache_(prompt.text, result, std::move(new_boundaries), reuse);
    *out_ids = std::move(result);
    CANN_LLM_LOGD("preprocess.prefill.cache: reused_bytes=%zu/%zu reused_tokens=%zu/%zu boundaries=%zu", reuse.byte_end,
                  cur_text.size(), reuse.token_end, out_ids->size(), tokenize_cache_.boundaries.size());
    return Status::SUCCESS;
}

Status AutoregressivePipelineExecutor::TokenizePrefillCached(const Prompt& prompt, std::vector<TokenId>* out_ids)
{
    if (out_ids == nullptr) {
        return Status::INVALID_ARGUMENT;
    }
    out_ids->clear();
    if (!TokenizerReady()) {
        return preprocessor_.TokenizePrefill(prompt, out_ids);
    }

    const std::string_view cur_text(prompt.text);
    const bool cache_matches_tok = tokenize_cache_.valid && tokenize_cache_.tokenizer_ptr == tokenizer_.get();
    if (cache_matches_tok && cur_text == tokenize_cache_.prompt_text) {
        *out_ids = tokenize_cache_.token_ids;
        tokenize_cache_.last_reused_bytes = cur_text.size();
        tokenize_cache_.last_reused_tokens = out_ids->size();
        tokenize_cache_.last_exact_hit = true;
        CANN_LLM_LOGD("preprocess.prefill.cache: exact hit bytes=%zu tokens=%zu", cur_text.size(), out_ids->size());
        return Status::SUCCESS;
    }
    if (!tokenize_added_loaded_) {
        const Status st = preprocessor_.TokenizePrefill(prompt, out_ids);
        if (st.ok()) {
            UpdateTokenizeCache_(prompt.text, *out_ids, {}, TokenizeReuseMatch{});
        }
        return st;
    }
    return TokenizePrefillIncremental_(prompt, cur_text, cache_matches_tok, out_ids);
}

Status AutoregressivePipelineExecutor::ValidateMultimodalPrompt_(const Prompt& prompt, const ModelConfig& model,
                                                                 bool is_qwen4_mrope, bool has_linear,
                                                                 PreparedRequest& prepared)
{
    if (!prompt.embeddings.empty() &&
        (!SupportsLeadingMultimodalRows(model.graph_execution) ||
         !prepared.modality_rows.Prepare(prompt, prepared.prompt_ids, model.image_token_id,
                                         static_cast<std::size_t>(model.hidden_size)))) {
        return Status::INVALID_ARGUMENT;
    }
    if (!prompt.image_layout.empty() &&
        (prompt.embeddings.empty() || !prepared.modality_rows.BuildRotaryPositions(
                                          *tokenizer_, prepared.prompt_ids, prompt.image_layout,
                                          static_cast<TokenId>(model.image_token_id), model.kv_cache_max_len))) {
        CANN_LLM_LOGE("pipeline.submit: image geometry does not match the tokenized prompt");
        return Status::INVALID_ARGUMENT;
    }
    if (is_qwen4_mrope && !prompt.embeddings.empty()) {
        const Qwen4ImageSpanParams span_params{model.image_token_id, model.spatial_merge_size,
                                               static_cast<std::size_t>(model.hidden_size)};
        if (!BuildQwen4ImageSpans(prompt, prepared.prompt_ids, prepared.modality_rows, span_params,
                                  &prepared.qwen4_images)) {
            CANN_LLM_LOGE("pipeline.submit: qwen4 mrope_grid_thw or image spans do not match prompt");
            return Status::INVALID_ARGUMENT;
        }
        prepared.has_qwen4_images = true;
    }
    if (!prompt.mrope_position_ids.empty()) {
        const std::size_t cols = prompt.mrope_position_cols;
        if ((cols != prepared.prompt_ids.size() && cols != prepared.prompt_ids.size() + 1) ||
            prompt.mrope_position_ids.size() != 3 * cols) {
            return Status::INVALID_ARGUMENT;
        }
    }
    if (has_linear && !prompt.embeddings.empty() && !PrepareImageFrames(prompt, prepared)) {
        return Status::INVALID_ARGUMENT;
    }
    return Status::SUCCESS;
}

void AutoregressivePipelineExecutor::PopulateExplicitMRoPE_(const Prompt& prompt, PreparedRequest& prepared) const
{
    const std::size_t suffix_len = prepared.prompt_ids.size() - prepared.reusable;
    const std::size_t cols = prompt.mrope_position_cols;
    prepared.qwen4_mrope.pos_t.resize(suffix_len);
    prepared.qwen4_mrope.pos_h.resize(suffix_len);
    prepared.qwen4_mrope.pos_w.resize(suffix_len);
    for (std::size_t k = 0; k < suffix_len; ++k) {
        const std::size_t col = prepared.reusable + k;
        prepared.qwen4_mrope.pos_t[k] = prompt.mrope_position_ids[col];
        prepared.qwen4_mrope.pos_h[k] = prompt.mrope_position_ids[cols + col];
        prepared.qwen4_mrope.pos_w[k] = prompt.mrope_position_ids[2 * cols + col];
    }
    if (cols == prepared.prompt_ids.size() + 1) {
        const int32_t next_pos = prompt.mrope_position_ids[prepared.prompt_ids.size()];
        prepared.mrope_delta = next_pos - static_cast<int32_t>(prepared.prompt_ids.size());
    } else if (!prepared.prompt_ids.empty()) {
        const std::size_t last = prepared.prompt_ids.size() - 1;
        const int32_t mx = std::max({prompt.mrope_position_ids[last], prompt.mrope_position_ids[cols + last],
                                     prompt.mrope_position_ids[2 * cols + last]});
        prepared.mrope_delta = (mx + 1) - static_cast<int32_t>(prepared.prompt_ids.size());
    } else {
        prepared.mrope_delta = prepared.mrope_prev_delta;
    }
    prepared.qwen4_mrope.delta = prepared.mrope_delta;
}

Status AutoregressivePipelineExecutor::BuildQwen4MRoPEForRequest_(const Prompt& prompt, const ModelConfig& model,
                                                                  PreparedRequest& prepared)
{
    // Pure-text follow-up after an image turn is valid iff no image_token_id appears in the uncached suffix.
    if (prompt.embeddings.empty() && model.image_token_id >= 0) {
        const auto image_tok = static_cast<TokenId>(model.image_token_id);
        for (std::size_t p = prepared.reusable; p < prepared.prompt_ids.size(); ++p) {
            if (prepared.prompt_ids[p] == image_tok) {
                CANN_LLM_LOGE("pipeline.submit: uncached image_token_id at pos=%zu without embeddings", p);
                return Status::INVALID_ARGUMENT;
            }
        }
    }
    prepared.has_qwen4_mrope = true;
    prepared.mrope_section = model.mrope_section;
    prepared.qwen4_mrope_base = prepared.reusable;
    if (!prompt.mrope_position_ids.empty()) {
        PopulateExplicitMRoPE_(prompt, prepared);
        return Status::SUCCESS;
    }
    std::vector<std::array<int32_t, 3>> suffix_grid_thw;
    if (prepared.has_qwen4_images) {
        for (const auto& img : prepared.qwen4_images) {
            if (img.begin >= prepared.reusable) {
                suffix_grid_thw.push_back(img.grid_thw);
            }
        }
    }
    const std::size_t suffix_len = prepared.prompt_ids.size() - prepared.reusable;
    const TokenId* suffix_ptr = suffix_len > 0 ? (prepared.prompt_ids.data() + prepared.reusable) : nullptr;
    const Qwen4MRoPEBuildArgs mrope_args{
        suffix_ptr,       suffix_len,           prepared.reusable,       prepared.mrope_prev_delta,
        &suffix_grid_thw, model.image_token_id, model.spatial_merge_size};
    if (!BuildQwen4MRoPE(mrope_args, &prepared.qwen4_mrope)) {
        CANN_LLM_LOGE("pipeline.submit: BuildQwen4MRoPE failed (reusable=%zu, len=%zu)", prepared.reusable,
                      prepared.prompt_ids.size());
        return Status::INVALID_ARGUMENT;
    }
    prepared.mrope_delta = prepared.qwen4_mrope.delta;
    return Status::SUCCESS;
}

Status AutoregressivePipelineExecutor::PrepareRequest(const Prompt& prompt, ContextId cid, PreparedRequest& prepared)
{
    std::lock_guard<std::mutex> lock(context_mtx_);
    const auto it = context_caches_.find(cid);
    if (it == context_caches_.end()) {
        return Status::NOT_FOUND;
    }
    auto& cache = it->second;
    if (cache.pool == nullptr || cache.history == nullptr) {
        return Status::INVALID_STATE;
    }
    const auto& model = parsed_->model;
    const auto ring = model.sliding_window_head_dim > 0 ?
                          SlidingLayerWidth(model.sliding_window, PrefillMaxLen(model.prefill_len)) :
                          static_cast<std::size_t>(std::max(0, model.kv_cache_max_len));
    const auto keep_cap = std::min(ring, static_cast<std::size_t>(cache.pool->kv_cache_max_len()));

    if (const auto status = TokenizePrefillCached(prompt, &prepared.prompt_ids); !status.ok()) {
        return status;
    }
    if (prepared.prompt_ids.size() > static_cast<std::size_t>(model.max_io_tokens)) {
        CANN_LLM_LOGE("promptcache.capacity: input %zu > max_io_tokens %d (ctx=%llu) — rejected, cache untouched",
                      prepared.prompt_ids.size(), model.max_io_tokens, static_cast<unsigned long long>(cid.value));
        return Status::INVALID_ARGUMENT;
    }
    const bool has_rotary_emb = std::any_of(
        prompt.embeddings.begin(), prompt.embeddings.end(),
        [](const ModalityEmbedding& e) { return e.tag == ModalityTag::RotaryPositions; });
    const bool is_legacy_mm = !prompt.image_layout.empty() || has_rotary_emb;
    const bool is_qwen4_mrope = !is_legacy_mm && (model.model_type == "qwen4" || !prompt.mrope_grid_thw.empty() ||
                                                  !prompt.mrope_position_ids.empty() || AnyExecutorHasRotaryInput_());
    if (const auto status = ValidateMultimodalPrompt_(prompt, model, is_qwen4_mrope, cache.linear != nullptr, prepared);
        !status.ok()) {
        return status;
    }
    AlignPromptCache(cid, cache, keep_cap, prepared);
    if (is_qwen4_mrope) {
        return BuildQwen4MRoPEForRequest_(prompt, model, prepared);
    }
    return Status::SUCCESS;
}

bool AutoregressivePipelineExecutor::PrepareImageFrames(const Prompt& prompt, PreparedRequest& prepared)
{
    if (prepared.has_qwen4_images) {
        if (!prompt.image_keys.empty() && prompt.image_keys.size() != prepared.qwen4_images.size()) {
            return false;
        }
        for (size_t i = 0; i < prepared.qwen4_images.size(); ++i) {
            const auto& img = prepared.qwen4_images[i];
            ImageIdentity key = img.identity;
            if (!prompt.image_keys.empty() && prompt.image_keys[i].size != 0) {
                key = prompt.image_keys[i];
            }
            ImageLayout layout{};
            layout.thumbnail = {static_cast<uint32_t>(img.grid_thw[1]), static_cast<uint32_t>(img.grid_thw[2])};
            layout.slices = {static_cast<uint32_t>(img.grid_thw[0]), 0u};
            prepared.frames.push_back({img.begin, img.end, key, layout});
        }
        return true;
    }
    const auto& spans = prepared.modality_rows.frames;
    if (spans.size() != prompt.image_layout.size() ||
        (!prompt.image_keys.empty() && prompt.image_keys.size() != spans.size())) {
        return false;
    }
    if (spans.empty()) {
        prepared.frames.push_back({0, prepared.prompt_ids.size(), {}, {}});
    }
    for (size_t i = 0; i < spans.size(); ++i) {
        prepared.frames.push_back({spans[i].first, spans[i].second,
                                   prompt.image_keys.empty() ? ImageIdentity{} : prompt.image_keys[i],
                                   prompt.image_layout[i]});
    }
    return true;
}

void AutoregressivePipelineExecutor::AttachRollbackCallback_(const std::shared_ptr<RequestImpl>& req, ContextId cid,
                                                             PreparedRequest& prepared)
{
    RequestImpl* req_raw = req.get();
    req->rollback_cache = [this, cid, req_raw, snap_hist = req->history_snapshot,
                           snap_total = req->pool_total_written_snapshot, reusable_len = req->reusable_len,
                           rollback_ckpt = req->rollback_checkpoint_id, has_dspark_snap = req->has_dspark_snapshot,
                           snap_dspark = req->dspark_snapshot, snap_mrope_delta = prepared.mrope_delta_snapshot,
                           snap_qwen4_images = std::move(prepared.qwen4_images_snapshot)]() {
        if (req_raw->IsTerminal()) {
            return;
        }
        ContextCache cache = ResolveCache_(cid);
        if (cache.linear != nullptr) {
            if (cache.history != nullptr && cache.pool != nullptr) {
                ClearLinearCache(cache);
            }
            ClearActiveGenerate_(cid);
            return;
        }
        RollbackContextArgs args;
        args.cid = cid;
        args.snap_hist = &snap_hist;
        args.snap_total = snap_total;
        args.reusable_len = reusable_len;
        args.rollback_ckpt = rollback_ckpt;
        args.terminal = req_raw->finish_reason == FinishReason::Canceled ? RequestStatus::Canceled :
                                                                           RequestStatus::Failed;
        if (!HasSharedStatefulResources_() && cache.pool && cache.history) {
            const auto slot = cache.history->KvSlotId();
            if (req_raw->kv_slot_actual < 0 && cache.pool->TotalWritten(slot) == snap_total) {
                // A queued request has not changed the KV data or its cursor.
                cache.history->Restore(snap_hist);
                if (cache.mrope) {
                    cache.mrope->delta = snap_mrope_delta;
                    cache.mrope->images = snap_qwen4_images;
                }
                if (has_dspark_snap && speculator_ && cache.dspark_state) {
                    speculator_->RestoreContextState(cache.dspark_state.get(), snap_dspark);
                }
                ClearActiveGenerate_(cid);
                return;
            }
            // A forward may overwrite even a prior prefix in a sliding KV ring.
            args.reusable_len = 0;
            if (req_raw->kv_slot_actual >= 0 && req_raw->kv_slot_actual != slot) {
                cache.pool->ResetLedgerOnSlot(req_raw->kv_slot_actual);
            }
        }
        args.has_dspark_snap = has_dspark_snap;
        args.snap_dspark = snap_dspark;
        args.snap_mrope_delta = snap_mrope_delta;
        args.snap_qwen4_images = &snap_qwen4_images;
        RollbackContextCache_(args);
        ClearActiveGenerate_(cid);
    };
}

std::shared_ptr<RequestImpl> AutoregressivePipelineExecutor::BuildRequest(ContextId cid, const SamplingParams& sp,
                                                                          const RequestOptions& ro,
                                                                          const StreamCallback& callback,
                                                                          PreparedRequest& prepared)
{
    // 创建 RequestImpl（采样旋钮 + 请求级终止参数分层落位：
    // sp 纯采样；ro 的 max_tokens / stop 集归请求终止语义；另有 meta
    // eos_token_id 停止（RunLoop 直判不落请求字段——见停止检查段））
    auto req = std::make_shared<RequestImpl>();
    req->sampling_params = sp;
    req->context_id = cid;
    req->linear_cache = prepared.linear_cache;
    req->callback = callback;
    req->max_tokens = ro.max_tokens;
    // REQ-9 预算闸拷入（模型级 max_io_tokens → 请求级 io_budget；RunLoop
    // 每 token 采样后复验输入+生成总量）
    req->io_budget = static_cast<std::size_t>(parsed_->model.max_io_tokens);
    req->stop_token_ids = ro.stop_token_ids;
    req->eos_token_id = parsed_->tokenizer.eos_token_id;
    req->stop_strings = ro.stop_strings;
    // PromptCache 请求级记账（design §4.4）：快照 + 全量 ids（REQ-2.1
    // prefill 完成点追加台账用）+ 复用长
    req->history_snapshot = std::move(prepared.history_snapshot);
    req->pool_total_written_snapshot = prepared.pool_snapshot;
    req->rollback_checkpoint_id = prepared.rollback_checkpoint_id;
    req->dspark_snapshot = prepared.dspark_snapshot;
    req->has_dspark_snapshot = prepared.has_dspark_snapshot;
    req->prompt_ids = prepared.prompt_ids;
    req->modality_rows = std::move(prepared.modality_rows);
    req->qwen4_mrope = std::move(prepared.qwen4_mrope);
    req->qwen4_mrope_base = prepared.qwen4_mrope_base;
    req->has_qwen4_mrope = prepared.has_qwen4_mrope;
    req->mrope_prev_delta = prepared.mrope_prev_delta;
    req->mrope_delta = prepared.mrope_delta;
    req->mrope_section = prepared.mrope_section;
    req->qwen4_images = std::move(prepared.qwen4_images);
    req->has_qwen4_images = prepared.has_qwen4_images;
    req->reusable_len = prepared.reusable;
    req->kv_slot_prefilled = prepared.prefill_slot;
    AttachRollbackCallback_(req, cid, prepared);
    return req;
}

Status AutoregressivePipelineExecutor::SliceRequestChunks_(ContextId cid, const PreparedRequest& prepared,
                                                           std::vector<std::vector<TokenId>>& chunks)
{
    // The linear cache uses a single fixed graph. Force cuts at whole-image
    // boundaries, in addition to the graph limit, to make both sides restorable.
    auto linear = ResolveCache_(cid).linear;
    if (linear != nullptr &&
        linear->policy.SplitAtImages(prepared.reusable, prepared.prompt_ids.size(), linear->frames.size())) {
        const size_t image_slice_limit = (prefill_executor_.SeqLen() > 0) ?
                                             static_cast<size_t>(prefill_executor_.SeqLen()) :
                                             static_cast<size_t>(parsed_->prefill_chunk_size);
        linear->Slice(prepared.prompt_ids, prepared.reusable, image_slice_limit, chunks);
        return Status::SUCCESS;
    }
    return preprocessor_.SliceChunks(prepared.prompt_ids, prepared.reusable, &chunks);
}

Status AutoregressivePipelineExecutor::GenerateAsync(const Prompt& prompt, const SamplingParams& sp,
                                                     const RequestOptions& ro, RequestHandle* out,
                                                     StreamCallback callback)
{
    if (out == nullptr) {
        return Status::INVALID_ARGUMENT;
    }
    *out = RequestHandle{};

    ContextId cid;
    if (const auto status = ReserveActiveContext(cid); !status.ok()) {
        return status;
    }
    FlushPendingTurnCheckpoints_(/*skip_if_stopping=*/false);
    PreparedRequest prepared;
    if (const auto status = PrepareRequest(prompt, cid, prepared); !status.ok()) {
        ClearActiveGenerate_(cid);
        return status;
    }
    LogPromptMatch(cid, prepared);

    std::vector<std::vector<TokenId>> chunks;
    if (const auto status = SliceRequestChunks_(cid, prepared, chunks); !status.ok()) {
        if (scheduler_.ple_table_ != nullptr && !scheduler_.HasActiveTasks()) {
            scheduler_.ple_table_->Reset();
        }
        ClearActiveGenerate_(cid);
        return status;
    }
    auto req = BuildRequest(cid, sp, ro, callback, prepared);

    // 提交到 Scheduler（Submit 仅在入参为空时失败，null 卫哨不记日志）
    RequestId req_id;
    const auto st = scheduler_.Submit(std::move(chunks), req, &req_id);
    if (!st.ok()) {
        if (scheduler_.ple_table_ != nullptr && !scheduler_.HasActiveTasks()) {
            scheduler_.ple_table_->Reset();
        }
        ClearActiveGenerate_(cid);
        return st;
    }

    // 唤醒 worker
    {
        std::lock_guard<std::mutex> lk(worker_mtx_);
        work_pending_ = true;
    }
    worker_cv_.notify_one();

    *out = RequestHandle(req);
    return Status::SUCCESS;
}

// ── Worker RunLoop ────────────────────────────────────────────────────────────

AutoregressivePipelineExecutor::PrefillHistoryCommit AutoregressivePipelineExecutor::ApplyPrefillHistory_(
    const RequestImpl& req)
{
    PrefillHistoryCommit commit;
    commit.committed_delta = req.mrope_delta;
    std::lock_guard<std::mutex> lk(context_mtx_);
    auto it = context_caches_.find(req.context_id);
    if (it == context_caches_.end()) {
        return commit;
    }
    if (it->second.mrope != nullptr && req.has_qwen4_mrope) {
        it->second.mrope->delta = req.mrope_delta;
        it->second.mrope->images = req.has_qwen4_images ? req.qwen4_images :
                                                          FilterImagesUpTo(it->second.mrope->images, req.reusable_len);
        commit.committed_delta = it->second.mrope->delta;
        commit.committed_images = it->second.mrope->images;
    }
    if (it->second.history != nullptr && it->second.history->Enabled()) {
        commit.history_enabled = true;
        const std::size_t lo = std::min(req.reusable_len, req.prompt_ids.size());
        for (std::size_t i = lo; i < req.prompt_ids.size(); ++i) {
            it->second.history->AppendDecodedToken(req.prompt_ids[i]);
        }
        if (it->second.pool != nullptr && req.kv_slot_actual >= 0) {
            it->second.history->SetKvSlotId(req.kv_slot_actual);
        }
    }
    return commit;
}

void AutoregressivePipelineExecutor::RecordPrefillHistory(RequestImpl& req)
{
    // ── PromptCache 台账记账（spec REQ-2；worker 单线程）──
    // 2.1 prefill 段：末块完成点一次性追加本轮输入增量段
    //     [reusable, |prompt_ids|)。多块期间池逐块 Advance 在前、
    //     台账末块补记在后，末块末对齐——"比对点/终态一致"口径
    //     见 spec REQ-2（采样记账点与池 Advance 点存在固有相位
    //     差，非"任意时刻"相等；评审报告 (c)-1/(c)-4 同旗收敛）。
    //     空输入 / R3 禁用 = 无从记（Fix-3：禁用 Context 比对恒
    //     miss（MatchCachedTokens 早退），记账侧必须同口径门控——
    //     否则台账无界增长且下轮无法构建有效命中，违 REQ-10
    //     "禁用恒零回归"。Enabled() 门控兼作 kv_slot/init 链写入
    //     门：禁用链无台账⇒工位/锚定登记同样无意义）。
    if (req.history_prefill_applied || req.canceled.load(std::memory_order_acquire)) {
        return;
    }
    req.history_prefill_applied = true;
    PrefillHistoryCommit commit = ApplyPrefillHistory_(req);
    if (commit.history_enabled && state_pool_ != nullptr && state_checkpoints_ != nullptr && req.reusable_len == 0 &&
        req.history_snapshot.empty() && !req.prompt_ids.empty()) {
        std::lock_guard<std::mutex> lk(pending_ckpt_mtx_);
        pending_turn_ckpts_.push_back(PendingTurnCheckpoint{req.context_id, req.prompt_ids,
                                                            /*pinned_anchor=*/true, commit.committed_delta,
                                                            std::move(commit.committed_images)});
    }
}

void AutoregressivePipelineExecutor::RecordSampleHistory(const RequestImpl& req, TokenId token, bool eos_hit)
{
    // 2.2 decode 每步：采样输出 token 进 KV 后立即记（Fix-3：与 2.1
    //     同口径 Enabled() 门控——禁用 Context 生成侧同样不记，禁用
    //     语义 = 全链路零台账交互（REQ-10 台账恒 0））。
    //     eos 不入台账（D-4）：eos 是控制哨兵非内容 token，台账须与
    //     客户端可见内容对齐——终态台账长 = 池 total_written（原 +1
    //     相位差消除）；下轮 token 级重建含 eos 时按"末 token 强制
    //     重算"回退 1，至多损 1 token 复用（正确性无损，方案 §6）。
    //     首 token 即 eos（prefill 末块采样）同被本门控挡住：台账 =
    //     纯 prompt，与池对齐。prompt 侧 eos（2.1）不在此列——用户
    //     显式送进 prompt 的 eos 属输入内容，照常入账。
    {
        std::lock_guard<std::mutex> lk(context_mtx_);
        auto it = context_caches_.find(req.context_id);
        if (!req.canceled.load(std::memory_order_acquire) && it != context_caches_.end() && it->second.history &&
            it->second.history->Enabled() && !eos_hit) {
            it->second.history->AppendDecodedToken(token);
        }
    }
}

std::string AutoregressivePipelineExecutor::DecodeSample(TokenId token, bool eos_hit)
{
    // detokenize（skip_special_tokens 已从推理链路移除：终止字面量须保留在
    // 文本中，stop_strings 匹配才可达；剥离能力保留在 tokenizer 模块，引擎
    // 不用）。eos 命中时本步不 detokenize 亦不拼入（D-2：text 不含 eos
    // 字面量、token_ids 含——拼入恒空，直接跳过省一次查表）
    std::string text_piece;
    if (tokenizer_ && !eos_hit) {
        DecodeOptions dec_opts;
        dec_opts.skip_special_tokens = false;
        std::string* piece_out = &text_piece;
        Status dec_st = tokenizer_->decode({static_cast<int>(token)}, dec_opts, piece_out);
        if (!dec_st.ok()) {
            CANN_LLM_LOGW("postprocess.detokenize: decode failed (st=%d), text piece dropped", dec_st.code);
        }
    }
    return text_piece;
}

bool AutoregressivePipelineExecutor::FindFinishReason(RequestImpl& req, TokenId token, bool eos_hit,
                                                      FinishReason& reason)
{
    // 停止检查链（同 stop_hit 骨架先到先停）：请求级 stop_token_ids
    // （用户显式集，归因优先）→ meta eos_token_id（D-1：复用
    // StopToken；token_ids 含 / text 不含 / 不入台账）→ stop_strings
    // → max_tokens → io_budget
    bool stop_hit = false;
    FinishReason finish_reason = FinishReason::MaxTokens;

    if (!req.stop_token_ids.empty()) {
        auto it = std::find(req.stop_token_ids.begin(), req.stop_token_ids.end(), token);
        if (it != req.stop_token_ids.end()) {
            stop_hit = true;
            finish_reason = FinishReason::StopToken;
        }
    }

    // eos 检查（meta tokenizer_config.eos_token_id 命中即终止；与用户
    // 显式集同 FinishReason::StopToken，仅归因次序——显式集先查）
    if (!stop_hit && eos_hit) {
        stop_hit = true;
        finish_reason = FinishReason::StopToken;
    }

    // stop_string 检查
    if (!stop_hit && !req.stop_strings.empty()) {
        for (const auto& ss : req.stop_strings) {
            if (ss.size() <= req.text.size() && req.text.compare(req.text.size() - ss.size(), ss.size(), ss) == 0) {
                stop_hit = true;
                finish_reason = FinishReason::StopString;
                // 去掉停止部分
                req.text.resize(req.text.size() - ss.size());
                break;
            }
        }
    }

    // max_tokens 检查（请求级；≤0 = 默认上限）
    int max_tokens = req.max_tokens;
    if (max_tokens <= 0) {
        max_tokens = 1024;
    }

    if (!stop_hit && static_cast<int>(req.token_ids.size()) >= max_tokens) {
        stop_hit = true;
        finish_reason = FinishReason::MaxTokens;
    }

    // REQ-9 预算闸：输入 + 生成共占 max_io_tokens 总预算。prefill 末块
    // 出口采样的第 1 个 token 已计入 token_ids，此处每步复验——达限即
    // 终止本请求推理（生成总量 = max_io_tokens − prompt_len）。两闸正交
    // 共存（请求级 max_tokens 限生成量 / 模型级 io_budget 限输入+生成
    // 总量），同处 stop_hit 骨架先到先停。size_t 求和防 int 溢出
    // （生产链 GenerateAsync 恒拷入 > 0；缺省 SIZE_MAX = 绕过拷入的
    // 直构路径无预算不截断。首 token 边界 max_io_tokens == prompt_len
    // 时生成量恰 1）。预算终止 = Completed 成功终态（不进 R10 回退，
    // 成功账面保留供下轮复用）。
    if (!stop_hit && req.prompt_ids.size() + req.token_ids.size() >= req.io_budget) {
        CANN_LLM_LOGI("promptcache.budget: input %zu + generated %zu >= max_io_tokens %zu "
                      "(ctx=%llu) — request finished by budget",
                      req.prompt_ids.size(), req.token_ids.size(), req.io_budget,
                      static_cast<unsigned long long>(req.context_id.value));
        stop_hit = true;
        finish_reason = FinishReason::MaxTokens;
    }

    reason = finish_reason;
    return stop_hit;
}

void AutoregressivePipelineExecutor::QueueTurnCheckpoint_(const RequestImpl& req)
{
    if (!state_pool_ || !state_checkpoints_) {
        return;
    }
    std::vector<TokenId> ckpt_tokens;
    int32_t ckpt_delta = 0;
    std::vector<Qwen4ImageSpan> ckpt_images;
    {
        std::lock_guard<std::mutex> lk(context_mtx_);
        const auto it = context_caches_.find(req.context_id);
        if (it != context_caches_.end() && it->second.history && it->second.history->Enabled() && it->second.pool) {
            const SlotId bound_slot = it->second.history->KvSlotId();
            const std::size_t written = it->second.pool->TotalWritten(bound_slot);
            auto hist = it->second.history->SnapshotTokens();
            hist.resize(std::min(written, hist.size()));
            ckpt_tokens = std::move(hist);
            if (it->second.mrope) {
                ckpt_delta = it->second.mrope->delta;
                ckpt_images = FilterImagesUpTo(it->second.mrope->images, ckpt_tokens.size());
            }
        }
    }
    if (!ckpt_tokens.empty()) {
        std::lock_guard<std::mutex> lk(pending_ckpt_mtx_);
        const bool already_queued = !pending_turn_ckpts_.empty() &&
                                    pending_turn_ckpts_.back().context_id == req.context_id &&
                                    pending_turn_ckpts_.back().tokens == ckpt_tokens;
        if (!already_queued) {
            pending_turn_ckpts_.push_back(PendingTurnCheckpoint{req.context_id, std::move(ckpt_tokens),
                                                                /*pinned_anchor=*/false, ckpt_delta,
                                                                std::move(ckpt_images)});
        }
    }
}

void AutoregressivePipelineExecutor::EmitSample(RequestImpl& req, TokenId token, const std::string& text_piece,
                                                bool stop_hit, FinishReason finish_reason)
{
    // Budget exhaustion still produces a normal output token. Emit it
    // before publishing completion; stop/EOS tokens remain suppressed.
    if (req.callback && (!stop_hit || finish_reason == FinishReason::MaxTokens) &&
        !req.canceled.load(std::memory_order_acquire)) {
        try {
            req.callback(token, text_piece);
        } catch (const std::exception& e) {
            CANN_LLM_LOGW("postprocess.callback: user callback threw (%s), swallowed", e.what());
        } catch (...) {
            CANN_LLM_LOGW("postprocess.callback: user callback threw (unknown), swallowed");
        }
    }

    if (stop_hit && !req.canceled.load(std::memory_order_acquire)) {
        if (req.decode_start_us > 0) {
            const double ms = UsToMs(NowUs() - req.decode_start_us);
            CANN_LLM_LOGI("perf.decode.total: ctx=%llu tokens=%zu elapsed=%.3f ms "
                          "speed=%.1f tokens/s",
                          static_cast<unsigned long long>(req.context_id.value), req.token_ids.size(), ms,
                          ms > 0.0 ? req.token_ids.size() * 1000.0 / ms : 0.0);
        }
        if (mtp3_.IsLoaded()) {
            mtp3_.LogSummary();
        }
        QueueTurnCheckpoint_(req);
        if (state_checkpoints_ && mtp3_.IsLoaded()) {
            // A one-token request can finish before RunLoop drains its prompt.
            if (req.token_ids.size() == 1u) {
                FlushPendingTurnCheckpoints_(/*skip_if_stopping=*/false);
            }
            state_checkpoints_->WaitForPromptSpill();
        }
        if (speculator_ && speculator_->ProfileEnabled()) {
            const auto& ps = speculator_->ProfileStats();
            const double mean_commit = ps.spec_steps > 0 ? static_cast<double>(ps.spec_steps + ps.spec_accepted) /
                                                               static_cast<double>(ps.spec_steps) :
                                                           0.0;
            std::fprintf(stderr,
                         "SPEC_PROF steps=%zu drafts=%zu accepted=%zu mean_commit=%.4f ngram_hits=%zu "
                         "draft_calls=%zu draft_ms=%.3f markov_ms=%.3f prefill_ctx_ms=%.3f "
                         "context_ms=%.3f verify_ms=%.3f sample_ms=%.3f commit_kv_ms=%.3f\n",
                         ps.spec_steps, ps.spec_drafts, ps.spec_accepted, mean_commit, ps.ngram_hits, ps.draft_calls,
                         ps.draft_ms, ps.markov_ms, ps.prefill_context_ms, ps.context_ms, ps.verify_ms, ps.sample_ms,
                         ps.commit_kv_ms);
            speculator_->ResetProfileStats();
        }
        scheduler_.Detach(req);
        req.SetTerminalWithCleanup(RequestStatus::Completed, finish_reason,
                                   [this, &req] { ClearActiveGenerate_(req.context_id); });
    }
}

namespace {

void UpdateAdaptiveSpecThrottle(DSparkSpeculator* speculator, RequestImpl& req, std::size_t committed_count,
                                bool used_neural_draft)
{
    if (speculator == nullptr || !speculator->AdaptiveSpecEnabled() || req.neural_draft_throttled ||
        !used_neural_draft) {
        return;
    }
    const int cur_commit = static_cast<int>(committed_count);
    const int prev_commit = req.adaptive_prev_neural_commit;
    req.adaptive_prev_neural_commit = cur_commit;
    req.adaptive_committed += cur_commit;
    req.adaptive_epoch_committed += cur_commit;
    ++req.adaptive_eval_steps;
    const int epoch_committed = req.adaptive_epoch_committed;
    if ((req.adaptive_eval_steps % 4) == 0) {
        req.adaptive_epoch_committed = 0;
    }
    const DSparkSpeculator::AdaptiveThrottleSample sample{req.adaptive_eval_steps,
                                                          req.adaptive_committed,
                                                          req.prompt_ids.size(),
                                                          epoch_committed,
                                                          cur_commit,
                                                          prev_commit};
    if (speculator->ShouldThrottleAdaptive(sample)) {
        const double avg_commit = static_cast<double>(req.adaptive_committed) /
                                  static_cast<double>(req.adaptive_eval_steps);
        req.neural_draft_throttled = true;
        CANN_LLM_LOGI("dspark.adaptive_spec: throttled neural draft after %d steps (avg_commit=%.2f < %.2f)",
                      req.adaptive_eval_steps, avg_commit, speculator->AdaptiveMinCommit());
    }
}

struct TapSyncContext {
    int hidden_size = 0;
    std::size_t kv_start = 0;
    std::size_t token_count = 0;
    const std::vector<int32_t>* commit_rows = nullptr;
};

Status SyncDraftContextFromTaps(DSparkSpeculator& speculator, const ModelExecutor& spec_executor,
                                const TapSyncContext& ctx)
{
    const auto tap_indices = DSparkSpeculator::DetectTapOutputs(spec_executor.OutputDescs(), speculator.TapLayers(),
                                                                speculator.TapCount());
    if (tap_indices.empty() || ctx.hidden_size <= 0) {
        return Status::SUCCESS;
    }
    std::vector<uint16_t> taps;
    const DSparkSpeculator::TapExtractRange tap_range{0, ctx.token_count, ctx.hidden_size};
    const Status tst = (ctx.commit_rows != nullptr && !ctx.commit_rows->empty()) ?
                           DSparkSpeculator::ExtractTapRowsFp16(spec_executor, tap_indices, *ctx.commit_rows,
                                                                ctx.hidden_size, &taps) :
                           DSparkSpeculator::ExtractTapsFp16(spec_executor, tap_indices, tap_range, &taps);
    if (!tst.ok()) {
        return Status::SUCCESS;
    }
    return speculator.UpdateDraftContext(static_cast<int>(ctx.kv_start), static_cast<int>(ctx.token_count),
                                         taps.data());
}

std::size_t CountNonEosSyncRows(const RequestImpl& req, const std::vector<TokenId>& step_tokens, int eos_id)
{
    if (step_tokens.empty()) {
        return 0U;
    }
    const int eff_max = (req.max_tokens > 0) ? req.max_tokens : 1024;
    std::size_t count = 1U;
    for (std::size_t i = 0; i + 1U < step_tokens.size(); ++i) {
        const TokenId tid = step_tokens[i];
        if (eos_id >= 0 && tid == static_cast<TokenId>(eos_id)) {
            break;
        }
        ++count;
        const std::size_t next_gen = req.token_ids.size() + i + 1U;
        const bool stop_tok = std::find(req.stop_token_ids.begin(), req.stop_token_ids.end(), tid) !=
                              req.stop_token_ids.end();
        if (static_cast<int>(next_gen) >= eff_max || req.prompt_ids.size() + next_gen >= req.io_budget || stop_tok) {
            break;
        }
    }
    return count;
}

bool ReachesSpeculativeTerminal(const RequestImpl& req, const std::vector<TokenId>& step_tokens, TokenId eos_id)
{
    if (step_tokens.empty()) {
        return false;
    }
    const int eff_max = (req.max_tokens > 0) ? req.max_tokens : 1024;
    const std::size_t next_gen = req.token_ids.size() + step_tokens.size();
    if (static_cast<int>(next_gen) >= eff_max || req.prompt_ids.size() + next_gen >= req.io_budget) {
        return true;
    }
    for (const TokenId tid : step_tokens) {
        if (tid == eos_id ||
            std::find(req.stop_token_ids.begin(), req.stop_token_ids.end(), tid) != req.stop_token_ids.end()) {
            return true;
        }
    }
    return false;
}

bool ExtractSpeculativeVerifyTaps(ModelExecutor& spec_executor, const DSparkSpeculator& speculator,
                                  const TapSyncContext& ctx, std::vector<uint16_t>* taps)
{
    const auto tap_indices = DSparkSpeculator::DetectTapOutputs(spec_executor.OutputDescs(), speculator.TapLayers(),
                                                                speculator.TapCount());
    if (tap_indices.empty() || ctx.hidden_size <= 0) {
        return false;
    }
    if (ctx.commit_rows != nullptr) {
        return DSparkSpeculator::ExtractTapRowsFp16(spec_executor, tap_indices, *ctx.commit_rows, ctx.hidden_size, taps)
            .ok();
    }
    const DSparkSpeculator::TapExtractRange tap_range{0, ctx.token_count, ctx.hidden_size};
    return DSparkSpeculator::ExtractTapsFp16(spec_executor, tap_indices, tap_range, taps).ok();
}

void RouteVerifiedContextTaps(DSparkSpeculator& speculator, const StepOutput& out, const RequestImpl& req,
                              const std::vector<TokenId>& step_tokens, std::vector<uint16_t>&& taps)
{
    const bool next_bypasses_draft = out.is_tree && speculator.SpecTreeEnabled() &&
                                     speculator.WillNextTreeStepBypassDraft(req.prompt_ids, req.token_ids, step_tokens);
    if (next_bypasses_draft) {
        speculator.BufferDeferredContextTaps(static_cast<int>(out.spec_kv_start), static_cast<int>(step_tokens.size()),
                                             std::move(taps));
    } else {
        speculator.DispatchAsyncContextUpdate(static_cast<int>(out.spec_kv_start), static_cast<int>(step_tokens.size()),
                                              std::move(taps));
    }
}

Status CommitSpeculativeKvDelta(ModelExecutor& spec_executor, DSparkSpeculator* speculator, const StepOutput& out,
                                std::size_t token_count, const std::vector<int32_t>* commit_rows)
{
    const bool spec_prof = (speculator != nullptr && speculator->ProfileEnabled());
    const std::int64_t ct0 = spec_prof ? NowUs() : 0;
    const Status st = (commit_rows != nullptr) ? spec_executor.CommitKvDeltaRows(out.spec_kv_start, *commit_rows) :
                                                 spec_executor.CommitKvDelta(out.spec_kv_start, token_count);
    if (spec_prof) {
        speculator->MutableProfileStats().commit_kv_ms += UsToMs(NowUs() - ct0);
    }
    if (st.ok()) {
        if (auto pool = spec_executor.Pool(); pool && out.spec_kv_slot >= 0) {
            static_cast<void>(pool->Advance(out.spec_kv_slot, token_count));
        }
    }
    return st;
}

struct OverlapTapSyncArgs {
    const StepOutput* out = nullptr;
    const RequestImpl* req = nullptr;
    const TapSyncContext* sync_ctx = nullptr;
    const std::vector<TokenId>* step_tokens = nullptr;
    bool reaches_terminal = false;
};

bool TryOverlapKvDeltaTapSync(DSparkSpeculator& speculator, ModelExecutor& spec_executor,
                              const OverlapTapSyncArgs& args)
{
    std::vector<uint16_t> taps;
    if (!ExtractSpeculativeVerifyTaps(spec_executor, speculator, *args.sync_ctx, &taps)) {
        return false;
    }
    if (args.reaches_terminal) {
        speculator.BufferDeferredContextTaps(static_cast<int>(args.sync_ctx->kv_start),
                                             static_cast<int>(args.sync_ctx->token_count), std::move(taps));
    } else {
        RouteVerifiedContextTaps(speculator, *args.out, *args.req, *args.step_tokens, std::move(taps));
    }
    return true;
}

Status SyncPostCommitTaps(DSparkSpeculator& speculator, ModelExecutor& spec_executor, const TapSyncContext& sync_ctx,
                          bool reaches_terminal)
{
    if (!reaches_terminal) {
        return SyncDraftContextFromTaps(speculator, spec_executor, sync_ctx);
    }
    std::vector<uint16_t> taps;
    if (ExtractSpeculativeVerifyTaps(spec_executor, speculator, sync_ctx, &taps)) {
        speculator.BufferDeferredContextTaps(static_cast<int>(sync_ctx.kv_start),
                                             static_cast<int>(sync_ctx.token_count), std::move(taps));
    }
    return Status::SUCCESS;
}

void AdvancePoolForNonDeltaSpec(ModelExecutor& spec_executor, const StepOutput& out, std::size_t token_count)
{
    if (auto pool = spec_executor.Pool(); pool && out.spec_kv_slot >= 0) {
        static_cast<void>(pool->Advance(out.spec_kv_slot, token_count));
    }
}

} // namespace

Status AutoregressivePipelineExecutor::FinalizeSpeculativeTokens(const StepOutput& out, ModelExecutor& spec_executor,
                                                                 RequestImpl& req,
                                                                 const std::vector<TokenId>& step_tokens,
                                                                 const std::vector<int32_t>* commit_rows)
{
    UpdateAdaptiveSpecThrottle(speculator_.get(), req, step_tokens.size(), out.used_neural_draft);
    const std::vector<int32_t>* sel_rows = (out.is_tree && commit_rows != nullptr && !commit_rows->empty()) ?
                                               commit_rows :
                                               nullptr;
    const bool reaches_terminal = ReachesSpeculativeTerminal(req, step_tokens, parsed_->tokenizer.eos_token_id);
    const bool do_ctx_sync = speculator_ && !req.neural_draft_throttled && !speculator_->DraftKvNeuralBlocked() &&
                             speculator_->HasContextModel() && !step_tokens.empty();
    const std::size_t sync_count = reaches_terminal ?
                                       CountNonEosSyncRows(req, step_tokens, parsed_->tokenizer.eos_token_id) :
                                       step_tokens.size();
    const bool want_tap_sync = do_ctx_sync && sync_count > 0U;
    std::vector<int32_t> trimmed_rows;
    const std::vector<int32_t>* sync_rows = sel_rows;
    if (sel_rows != nullptr && sync_count < sel_rows->size()) {
        trimmed_rows.assign(sel_rows->begin(), sel_rows->begin() + static_cast<std::ptrdiff_t>(sync_count));
        sync_rows = &trimmed_rows;
    }
    const TapSyncContext sync_ctx{parsed_->model.hidden_size, out.spec_kv_start, sync_count, sync_rows};
    const bool has_kv_delta = spec_executor.HasKvDeltaOutputs();
    const OverlapTapSyncArgs overlap_args{&out, &req, &sync_ctx, &step_tokens, reaches_terminal};
    if (want_tap_sync && has_kv_delta && TryOverlapKvDeltaTapSync(*speculator_, spec_executor, overlap_args)) {
        const Status commit_st = CommitSpeculativeKvDelta(spec_executor, speculator_.get(), out, step_tokens.size(),
                                                          sel_rows);
        if (!commit_st.ok()) {
            speculator_->WaitAsyncCpuJob();
        }
        return commit_st;
    }
    Status st = has_kv_delta ?
                    CommitSpeculativeKvDelta(spec_executor, speculator_.get(), out, step_tokens.size(), sel_rows) :
                    Status::SUCCESS;
    if (!has_kv_delta) {
        AdvancePoolForNonDeltaSpec(spec_executor, out, step_tokens.size());
    }
    if (st.ok() && want_tap_sync) {
        st = SyncPostCommitTaps(*speculator_, spec_executor, sync_ctx, reaches_terminal);
    }
    return st;
}

Status AutoregressivePipelineExecutor::SampleSingleSpecRow(const StepOutput& out,
                                                           const std::vector<ITensorBuffer*>& shard_ptrs,
                                                           RequestImpl& req, int row, TokenId* out_tok)
{
    if (shard_ptrs.size() > 1) {
        return sampler_.SampleSharded(shard_ptrs, row, req.sampling_params, {req.token_ids, req.sampling_random},
                                      out_tok);
    }
    return sampler_.Sample(*out.logits, row, req.sampling_params, {req.token_ids, req.sampling_random}, out_tok);
}

Status AutoregressivePipelineExecutor::SampleTreeSpeculativeTokens(const StepOutput& out,
                                                                   const std::vector<ITensorBuffer*>& shard_ptrs,
                                                                   RequestImpl& req, std::vector<TokenId>* step_tokens,
                                                                   std::vector<int32_t>* commit_rows)
{
    const auto& plan = out.spec_tree_plan;
    const int n_nodes = plan.num_nodes;
    if (n_nodes <= 0) {
        return Status::INVALID_ARGUMENT;
    }
    commit_rows->clear();
    commit_rows->push_back(0);
    step_tokens->clear();
    int cur = 0;
    while (cur >= 0 && cur < n_nodes) {
        TokenId target_tok = 0;
        if (const Status st = SampleSingleSpecRow(out, shard_ptrs, req, cur, &target_tok); !st.ok()) {
            return st;
        }
        step_tokens->push_back(target_tok);
        int matched = -1;
        for (int c = cur + 1; c < n_nodes; ++c) {
            if (plan.parent[static_cast<std::size_t>(c)] == cur &&
                plan.tokens[static_cast<std::size_t>(c)] == target_tok) {
                matched = c;
                break;
            }
        }
        if (matched < 0) {
            break;
        }
        commit_rows->push_back(matched);
        cur = matched;
    }
    return Status::SUCCESS;
}

namespace {

std::string BuildStopStringTail(const RequestImpl& req, std::size_t& max_stop_len)
{
    max_stop_len = 0;
    for (const auto& ss : req.stop_strings) {
        max_stop_len = std::max(max_stop_len, ss.size());
    }
    if (max_stop_len == 0) {
        return {};
    }
    const std::size_t tail_keep = (max_stop_len > 1u) ? (max_stop_len - 1u) : 0u;
    return (req.text.size() > tail_keep) ? req.text.substr(req.text.size() - tail_keep) : req.text;
}

bool EndsWithAnyStopString(const std::string& acc, const std::vector<std::string>& stop_strings)
{
    for (const auto& ss : stop_strings) {
        if (!ss.empty() && ss.size() <= acc.size() && acc.compare(acc.size() - ss.size(), ss.size(), ss) == 0) {
            return true;
        }
    }
    return false;
}

bool IsStopTokenId(const RequestImpl& req, TokenId tok, int eos_id) noexcept
{
    if (eos_id >= 0 && tok == static_cast<TokenId>(eos_id)) {
        return true;
    }
    return std::find(req.stop_token_ids.begin(), req.stop_token_ids.end(), tok) != req.stop_token_ids.end();
}

bool HitsSpeculativeBudget(const RequestImpl& req, std::size_t step_idx, int eff_max) noexcept
{
    const std::size_t next_gen = req.token_ids.size() + step_idx + 1u;
    return (static_cast<int>(next_gen) >= eff_max) || (req.prompt_ids.size() + next_gen >= req.io_budget);
}

} // namespace

void AutoregressivePipelineExecutor::ClampSpeculativeStepTokens_(const RequestImpl& req,
                                                                 std::vector<TokenId>* step_tokens,
                                                                 std::vector<int32_t>* commit_rows,
                                                                 bool* stop_string_hit_out)
{
    if (stop_string_hit_out != nullptr) {
        *stop_string_hit_out = false;
    }
    if (step_tokens == nullptr || step_tokens->size() <= 1u) {
        return;
    }
    const int eos_id = parsed_->tokenizer.eos_token_id;
    const int eff_max = (req.max_tokens > 0) ? req.max_tokens : 1024;
    std::size_t max_stop_len = 0;
    std::string acc = BuildStopStringTail(req, max_stop_len);
    const bool check_strings = (max_stop_len > 0 && tokenizer_ != nullptr);
    for (std::size_t k = 0; k < step_tokens->size(); ++k) {
        const TokenId tok = (*step_tokens)[k];
        const bool stop_tok = IsStopTokenId(req, tok, eos_id);
        bool stop_str = false;
        if (!stop_tok && check_strings) {
            acc += DecodeSample(tok, false);
            stop_str = EndsWithAnyStopString(acc, req.stop_strings);
        }
        if (stop_tok || stop_str || HitsSpeculativeBudget(req, k, eff_max)) {
            if (stop_str && stop_string_hit_out != nullptr) {
                *stop_string_hit_out = true;
            }
            const std::size_t clamped = k + 1u;
            step_tokens->resize(clamped);
            if (commit_rows != nullptr && commit_rows->size() > clamped) {
                commit_rows->resize(clamped);
            }
            return;
        }
    }
}

Status AutoregressivePipelineExecutor::SampleChainSpeculativeTokens(const StepOutput& out,
                                                                    const std::vector<ITensorBuffer*>& shard_ptrs,
                                                                    RequestImpl& req, std::int64_t st0,
                                                                    std::vector<TokenId>* step_tokens)
{
    auto& spec_executor = verify_executor_ ? verify_executor_ : decode_executor_;
    const bool spec_prof = (speculator_ && speculator_->ProfileEnabled());
    const std::size_t verify_rows = out.spec_drafts.size() + 1;
    std::vector<TokenId> target_tokens(verify_rows, 0);
    const bool prefix_sample = speculator_ ? speculator_->EarlyVerifyExit() : false;
    std::size_t sampled_rows = 0;
    Status st = Status::SUCCESS;
    for (std::size_t r = 0; r < verify_rows; ++r) {
        st = SampleSingleSpecRow(out, shard_ptrs, req, static_cast<int>(r), &target_tokens[r]);
        if (!st.ok()) {
            break;
        }
        sampled_rows = r + 1;
        if (prefix_sample && r < out.spec_drafts.size() && target_tokens[r] != out.spec_drafts[r]) {
            break;
        }
    }
    if (prefix_sample) {
        target_tokens.resize(sampled_rows);
    }
    if (spec_prof) {
        speculator_->MutableProfileStats().sample_ms += UsToMs(NowUs() - st0);
    }
    if (!st.ok()) {
        return st;
    }
    DSparkVerifyOutcome outcome = DSparkSpeculator::EvaluateChainVerify(out.spec_drafts, target_tokens);
    *step_tokens = std::move(outcome.accepted_tokens);
    ClampSpeculativeStepTokens_(req, step_tokens, nullptr);
    if (spec_prof) {
        auto& ps = speculator_->MutableProfileStats();
        ps.spec_steps += 1;
        ps.spec_drafts += out.spec_drafts.size();
        ps.spec_accepted += step_tokens->empty() ? 0u : (step_tokens->size() - 1u);
    }
    return FinalizeSpeculativeTokens(out, spec_executor, req, *step_tokens, nullptr);
}

Status AutoregressivePipelineExecutor::SampleSpeculativeTokens(const StepOutput& out,
                                                               const std::vector<ITensorBuffer*>& shard_ptrs,
                                                               RequestImpl& req, std::vector<TokenId>* step_tokens)
{
    auto& spec_executor = verify_executor_ ? verify_executor_ : decode_executor_;
    const bool spec_prof = (speculator_ && speculator_->ProfileEnabled());
    const std::int64_t st0 = spec_prof ? NowUs() : 0;
    if (!out.is_tree) {
        return SampleChainSpeculativeTokens(out, shard_ptrs, req, st0, step_tokens);
    }
    std::vector<int32_t> commit_rows;
    const Status st = SampleTreeSpeculativeTokens(out, shard_ptrs, req, step_tokens, &commit_rows);
    if (spec_prof) {
        speculator_->MutableProfileStats().sample_ms += UsToMs(NowUs() - st0);
    }
    if (!st.ok()) {
        return st;
    }
    ClampSpeculativeStepTokens_(req, step_tokens, &commit_rows);
    if (spec_prof && !step_tokens->empty()) {
        auto& ps = speculator_->MutableProfileStats();
        ps.spec_steps += 1;
        ps.spec_drafts += static_cast<std::size_t>(std::max(0, out.spec_tree_plan.num_nodes - 1));
        ps.spec_accepted += step_tokens->size() - 1;
    }
    return FinalizeSpeculativeTokens(out, spec_executor, req, *step_tokens, &commit_rows);
}

static int ResolveSampleSlot(const StepOutput& out, int slot, const GraphExecutionInterface& graph)
{
    const auto& dims = out.logits->GetTensorDesc().dims;
    if (out.is_prefill || dims.size() != 3) {
        return slot;
    }
    const auto profile = graph.profiles.find("decode");
    if (profile == graph.profiles.end()) {
        return slot;
    }
    const int row = profile->second.sample_row;
    if (row == -1) {
        return dims[1] - 1;
    }
    return row < 0 ? slot : row;
}

Status AutoregressivePipelineExecutor::SampleAutoregressiveToken(const StepOutput& out, int slot,
                                                                 const std::vector<ITensorBuffer*>& shards,
                                                                 RequestImpl& req, std::vector<TokenId>& tokens)
{
    TokenId token = 0;
    const int row = ResolveSampleSlot(out, slot, parsed_->model.graph_execution);
    const Sampler::RequestState state{req.token_ids, req.sampling_random};
    const auto status = shards.size() > 1 ? sampler_.SampleSharded(shards, row, req.sampling_params, state, &token) :
                                            sampler_.Sample(*out.logits, row, req.sampling_params, state, &token);
    if (status.ok()) {
        tokens.push_back(token);
    }
    return status;
}

bool AutoregressivePipelineExecutor::SampleOutput(const StepOutput& out, int slot_idx, RequestImpl& req,
                                                  std::vector<TokenId>* step_tokens)
{
    if (!out.is_speculative && out.greedy_token >= 0) {
        step_tokens->push_back(static_cast<TokenId>(out.greedy_token));
        return true;
    }
    if (!out.logits) {
        CANN_LLM_LOGE("postprocess.sample: logits missing after forward");
        scheduler_.Detach(req);
        req.SetTerminal(RequestStatus::Failed, FinishReason::Error);
        return false;
    }

    std::vector<ITensorBuffer*> shard_ptrs;
    if (out.logits_shards.size() > 1) {
        shard_ptrs.reserve(out.logits_shards.size());
        for (const auto& s : out.logits_shards) {
            shard_ptrs.push_back(s.get());
        }
    }

    const std::int64_t sample_start = NowUs();
    Status st = Status::SUCCESS;
    if (out.is_speculative) {
        st = SampleSpeculativeTokens(out, shard_ptrs, req, step_tokens);
    } else {
        st = SampleAutoregressiveToken(out, slot_idx, shard_ptrs, req, *step_tokens);
    }
    CANN_LLM_LOGD("perf.sample: elapsed=%.3f ms, slot=%d, step=%zu, accepted=%zu", UsToMs(NowUs() - sample_start),
                  slot_idx, req.token_ids.size(), step_tokens->size());
    if (!st.ok() || step_tokens->empty()) {
        CANN_LLM_LOGE("postprocess.sample: sample failed (st=%d)", st.code);
        scheduler_.Detach(req);
        req.SetTerminal(RequestStatus::Failed, FinishReason::Error);
        return false;
    }

    return true;
}

void AutoregressivePipelineExecutor::CancelOutput(RequestImpl& req)
{
    scheduler_.Detach(req);
    scheduler_.CancelPrefetches();
    req.SetTerminal(RequestStatus::Canceled, FinishReason::Canceled);
}

bool AutoregressivePipelineExecutor::FinishDraftPrefill(StepOutput& out, RequestImpl& req)
{
    auto finish = std::exchange(out.finish_mtp_prefill, nullptr);
    const auto status = finish();
    if (!status.ok()) {
        CANN_LLM_LOGE("deferred MTP3 prefill failed (st=%d)", status.code);
        CancelPendingTurnCheckpoints_(req.context_id);
        scheduler_.Detach(req);
        req.SetTerminal(RequestStatus::Failed, FinishReason::Error);
        return false;
    }
    if (req.linear_cache) {
        SaveLinearCheckpointForRequest_(req);
    }
    return true;
}

void AutoregressivePipelineExecutor::ProcessSampledStepTokens_(StepOutput& out, int slot_idx, int eos_id,
                                                               RequestImpl& req,
                                                               const std::vector<TokenId>& step_tokens)
{
    for (const TokenId token : step_tokens) {
        CANN_LLM_LOGD("debug.sampled: step=%zu slot=%d token=%d", req.token_ids.size(), slot_idx,
                      static_cast<int>(token));
        req.token_ids.push_back(token);

        const bool eos_hit = (eos_id >= 0) && (token == static_cast<TokenId>(eos_id));
        const auto text_piece = DecodeSample(token, eos_hit);
        req.text += text_piece;
        FinishReason finish_reason = FinishReason::MaxTokens;
        const bool stop_hit = FindFinishReason(req, token, eos_hit, finish_reason);
        const bool is_explicit_stop = (finish_reason == FinishReason::StopToken ||
                                       finish_reason == FinishReason::StopString);
        const bool suppress_history = eos_hit || (stop_hit && is_explicit_stop);
        RecordSampleHistory(req, token, suppress_history);
        if (stop_hit && out.finish_mtp_prefill && !FinishDraftPrefill(out, req)) {
            return;
        }
        EmitSample(req, token, text_piece, stop_hit, finish_reason);
        if (!req.IsTerminal() && req.canceled.load(std::memory_order_acquire)) {
            CancelOutput(req);
            return;
        }
        if (out.finish_mtp_prefill && !FinishDraftPrefill(out, req)) {
            return;
        }
        if (stop_hit) {
            break;
        }
    }
}

void AutoregressivePipelineExecutor::ProcessOutput(StepOutput& out, int slot_idx, int eos_id)
{
    auto& req = out.slots[slot_idx];
    if (req == nullptr || req->IsTerminal()) {
        return;
    }

    if (req->canceled.load(std::memory_order_acquire)) {
        CancelOutput(*req);
        return;
    }

    // prefill 非末块出口：logits 是对本块末位 prompt 真值的预测（真值
    // 已在下一块输入中），采样/记账/token_ids/text 全部不适用——直接
    // 推进下一 Step（对齐参考实现"块循环层纯 Forward"分界，评审报告
    // (c)-4）。cancel/Failed 扫描在前，失败回退语义不受影响。
    if (out.is_prefill && req->linear_cache && !out.finish_mtp_prefill) {
        // Only valid Prefill rows advance the cursor. Never snapshot a Decode step.
        SaveLinearCheckpointForRequest_(*req);
    }
    if (out.is_prefill && !out.is_prefill_last) {
        return;
    }

    std::vector<TokenId> step_tokens;
    if (!out.spec_tokens.empty()) {
        step_tokens = out.spec_tokens;
    } else if (!SampleOutput(out, slot_idx, *req, &step_tokens)) {
        return;
    }
    if (out.is_prefill_last) {
        RecordPrefillHistory(*req);
    }
    ProcessSampledStepTokens_(out, slot_idx, eos_id, *req, step_tokens);
}

void AutoregressivePipelineExecutor::FailLinearRequests(const StepOutput& out)
{
    for (const auto& failed : out.slots) {
        if (failed && failed->linear_cache) {
            failed->SetTerminal(RequestStatus::Failed, FinishReason::Error);
        }
    }
}

void AutoregressivePipelineExecutor::RunLoop()
{
    static_cast<void>(ApplyConfiguredWorkerAffinity());
    // eos 停止判定配置（meta tokenizer_config.eos_token_id，D-1/D-2/D-4）：
    // -1 = 未配置 → 检查禁用。worker 单线程循环外读一次；不依赖 tokenizer_
    // 加载成败——special 通道与词表可用性解耦（SR20260903001 4.1.4）
    const int eos_id = parsed_->tokenizer.eos_token_id;
    while (!stop_.load(std::memory_order_acquire)) {
        StepOutput out;
        Status st = scheduler_.Step(&out, /*track_in_flight=*/true);

        if (st.code == Status::INVALID_STATE && out.slots.empty()) {
            // INVALID_STATE with slots is a failed forward and still needs terminal cleanup.
            std::unique_lock<std::mutex> lk(worker_mtx_);
            worker_cv_.wait_for(lk, std::chrono::milliseconds(100),
                                [this] { return work_pending_ || stop_.load(std::memory_order_acquire); });
            work_pending_ = false;
            continue;
        }

        if (!st.ok()) {
            FailLinearRequests(out);
            continue;
        }

        struct PostprocessGuard {
            Scheduler& sched;
            ~PostprocessGuard() { sched.EndStepPostprocess(); }
        } guard{scheduler_};
        for (int slot_idx = 0; slot_idx < static_cast<int>(out.slots.size()); ++slot_idx) {
            ProcessOutput(out, slot_idx, eos_id);
        }
        FlushPendingTurnCheckpoints_(/*skip_if_stopping=*/true);
    }
}

void AutoregressivePipelineExecutor::FlushPendingTurnCheckpoints_(bool skip_if_stopping)
{
    for (;;) {
        PendingTurnCheckpoint task;
        {
            std::unique_lock<std::mutex> lk(pending_ckpt_mtx_);
            pending_ckpt_cv_.wait(lk, [this] { return !saving_turn_ckpt_; });
            if (pending_turn_ckpts_.empty()) {
                return;
            }
            if (skip_if_stopping && stop_.load(std::memory_order_acquire)) {
                pending_turn_ckpts_.clear();
                pending_ckpt_cv_.notify_all();
                return;
            }
            task = std::move(pending_turn_ckpts_.front());
            pending_turn_ckpts_.pop_front();
            saving_turn_ckpt_ = true;
        }
        if (mtp3_.IsLoaded()) {
            mtp3_.SyncCommittedSlotZero();
        }
        static_cast<void>(SaveStateCheckpoint_(task.context_id, task.tokens, task.pinned_anchor, task.mrope_delta,
                                               &task.qwen4_images));
        {
            std::lock_guard<std::mutex> lk(pending_ckpt_mtx_);
            saving_turn_ckpt_ = false;
        }
        pending_ckpt_cv_.notify_all();
    }
}

void AutoregressivePipelineExecutor::CancelPendingTurnCheckpoints_(ContextId cid)
{
    std::unique_lock<std::mutex> lk(pending_ckpt_mtx_);
    pending_turn_ckpts_.erase(std::remove_if(pending_turn_ckpts_.begin(), pending_turn_ckpts_.end(),
                                             [cid](const PendingTurnCheckpoint& p) { return p.context_id == cid; }),
                              pending_turn_ckpts_.end());
    pending_ckpt_cv_.wait(lk, [this] { return !saving_turn_ckpt_; });
}

void AutoregressivePipelineExecutor::ClearActiveGenerate_(ContextId cid)
{
    bool idle = false;
    {
        std::lock_guard<std::mutex> lk(context_mtx_);
        active_generates_.erase(cid);
        idle = active_generates_.empty();
    }
    if (idle) {
        if (scheduler_.ple_table_) {
            scheduler_.ple_table_->CancelPrefetch();
            scheduler_.ple_table_->AdviseDropPageCache();
        }
        text_embedding_.AdviseDropPageCache();
    }
}

// ── PromptCache pipeline 侧接线（design §4.4）────────────────────────────────

AutoregressivePipelineExecutor::ContextCache AutoregressivePipelineExecutor::ResolveCache_(ContextId cid) const
{
    std::lock_guard<std::mutex> lk(context_mtx_);
    auto it = context_caches_.find(cid);
    return it != context_caches_.end() ? it->second : ContextCache{};
}

uint64_t AutoregressivePipelineExecutor::SaveStateCheckpoint_(ContextId cid, const std::vector<TokenId>& tokens,
                                                              bool pinned_anchor, int32_t mrope_delta,
                                                              const std::vector<Qwen4ImageSpan>* qwen4_images)
{
    if (!state_pool_ || !state_checkpoints_ || tokens.empty()) {
        return 0;
    }
    const std::size_t snap_bytes = state_pool_->SnapshotBytes(mtp3_.IsLoaded());
    if (snap_bytes == 0) {
        return 0;
    }
    std::vector<uint8_t> buf(snap_bytes);
    if (!state_pool_->SaveSnapshot(buf.data(), buf.size(), mtp3_.IsLoaded()).ok()) {
        return 0;
    }
    const BlockKey key = HashTokenSpan(BlockKey{}, tokens.data(), tokens.size());
    const bool overlap_spill = pinned_anchor && mtp3_.IsLoaded();
    const uint64_t ckpt_id = state_checkpoints_->SaveCheckpoint(cid.value, static_cast<uint32_t>(tokens.size()), key,
                                                                std::move(buf), pinned_anchor, overlap_spill);
    if (ckpt_id != 0) {
        std::vector<Qwen4ImageSpan> imgs = qwen4_images ? FilterImagesUpTo(*qwen4_images, tokens.size()) :
                                                          std::vector<Qwen4ImageSpan>{};
        std::lock_guard<std::mutex> lk(mtp3_ckpt_mtx_);
        ckpt_mrope_meta_[ckpt_id] = CheckpointMRoPEMeta{cid, mrope_delta, std::move(imgs)};
        if (mtp3_.IsLoaded()) {
            Mtp3CheckpointMetadata meta;
            if (mtp3_.CaptureCheckpointMetadata(tokens.size(), &meta)) {
                mtp3_ckpts_[ckpt_id] = {cid, std::move(meta)};
            }
        }
    }
    return ckpt_id;
}

void AutoregressivePipelineExecutor::EraseMtp3CheckpointsForContext_(ContextId cid)
{
    std::lock_guard<std::mutex> lk(mtp3_ckpt_mtx_);
    for (auto it = mtp3_ckpts_.begin(); it != mtp3_ckpts_.end();) {
        if (it->second.first == cid) {
            it = mtp3_ckpts_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = ckpt_mrope_meta_.begin(); it != ckpt_mrope_meta_.end();) {
        if (it->second.cid == cid) {
            it = ckpt_mrope_meta_.erase(it);
        } else {
            ++it;
        }
    }
}

void AutoregressivePipelineExecutor::RebuildPleOnly_(const std::vector<TokenId>& restored_tokens)
{
    if (scheduler_.ple_table_) {
        const bool keep_prefetched = (prefetched_ple_reusable_pos_ != 0u &&
                                      restored_tokens.size() == prefetched_ple_reusable_pos_);
        if (!keep_prefetched) {
            scheduler_.ple_table_->Reset();
            if (!restored_tokens.empty()) {
                const std::size_t tail = std::min<std::size_t>(2u, restored_tokens.size());
                scheduler_.ple_table_->AdvanceTail(restored_tokens.data() + (restored_tokens.size() - tail), tail);
            }
        }
    }
}

void AutoregressivePipelineExecutor::RebuildPleAndResetMtp3_(const std::vector<TokenId>& restored_tokens)
{
    RebuildPleOnly_(restored_tokens);
    if (active_speculator_ && active_speculator_->OwnsTargetDecode()) {
        active_speculator_->Reset();
    }
}

bool AutoregressivePipelineExecutor::TryRestoreMtp3CheckpointPrefix_(uint64_t checkpoint_id,
                                                                     const std::vector<TokenId>& restored_tokens)
{
    if (!mtp3_.IsLoaded() || active_speculator_ != &mtp3_) {
        return false;
    }
    Mtp3CheckpointMetadata meta;
    bool has_meta = false;
    {
        std::lock_guard<std::mutex> lk(mtp3_ckpt_mtx_);
        if (const auto it = mtp3_ckpts_.find(checkpoint_id); it != mtp3_ckpts_.end()) {
            meta = it->second.second;
            has_meta = true;
        }
    }
    if (!has_meta || !mtp3_.RestorePrefixFromCheckpoint(meta, restored_tokens)) {
        return false;
    }
    RebuildPleOnly_(restored_tokens);
    return true;
}

void AutoregressivePipelineExecutor::LoadCheckpointMRoPEMeta_(uint64_t checkpoint_id, int32_t* mrope_delta_out,
                                                              std::vector<Qwen4ImageSpan>* qwen4_images_out)
{
    if (mrope_delta_out == nullptr && qwen4_images_out == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtp3_ckpt_mtx_);
    if (const auto it = ckpt_mrope_meta_.find(checkpoint_id); it != ckpt_mrope_meta_.end()) {
        if (mrope_delta_out != nullptr) {
            *mrope_delta_out = it->second.mrope_delta;
        }
        if (qwen4_images_out != nullptr) {
            *qwen4_images_out = it->second.qwen4_images;
        }
        return;
    }
    if (mrope_delta_out != nullptr) {
        *mrope_delta_out = 0;
    }
    if (qwen4_images_out != nullptr) {
        qwen4_images_out->clear();
    }
}

bool AutoregressivePipelineExecutor::RestoreStateCheckpoint_(ContextId cid, uint64_t checkpoint_id,
                                                             const std::vector<TokenId>& restored_tokens,
                                                             int32_t* mrope_delta_out,
                                                             std::vector<Qwen4ImageSpan>* qwen4_images_out)
{
    if (state_pool_ == nullptr || state_checkpoints_ == nullptr || checkpoint_id == 0) {
        return false;
    }
    const std::size_t snap_bytes = state_pool_->SnapshotBytes(mtp3_.IsLoaded());
    if (snap_bytes == 0) {
        return false;
    }
    std::vector<uint8_t> buf(snap_bytes);
    if (!state_checkpoints_->LoadCheckpoint(checkpoint_id, buf.data(), buf.size())) {
        CANN_LLM_LOGW("promptcache.checkpoint: load failed (ckpt=%llu, ctx=%llu)",
                      static_cast<unsigned long long>(checkpoint_id), static_cast<unsigned long long>(cid.value));
        return false;
    }
    if (!state_pool_->RestoreSnapshot(buf.data(), buf.size(), mtp3_.IsLoaded()).ok()) {
        CANN_LLM_LOGW("promptcache.checkpoint: restore failed (ckpt=%llu, ctx=%llu)",
                      static_cast<unsigned long long>(checkpoint_id), static_cast<unsigned long long>(cid.value));
        return false;
    }
    InvalidateAllExecutorsCacheStatus_();
    // Preserve MTP3 draft KV [0..ckpt_pos) and restore prev_target_residual_/draft_tail_buf_ when restored_tokens
    // is still an exact prefix of live draft KV; otherwise fall back to full Reset() (ENG-20).
    if (!TryRestoreMtp3CheckpointPrefix_(checkpoint_id, restored_tokens)) {
        RebuildPleAndResetMtp3_(restored_tokens);
    }
    LoadCheckpointMRoPEMeta_(checkpoint_id, mrope_delta_out, qwen4_images_out);
    return true;
}

void AutoregressivePipelineExecutor::InvalidateAllExecutorsCacheStatus_() noexcept
{
    prefill_executor_.InvalidateCacheStatusTracking();
    for (const auto& bucket : extra_prefill_buckets_) {
        if (bucket.executor != nullptr) {
            bucket.executor->InvalidateCacheStatusTracking();
        }
    }
    decode_executor_.InvalidateCacheStatusTracking();
    verify_executor_.InvalidateCacheStatusTracking();
}

namespace {

int32_t ComputeLinearCheckpointMRoPEDelta(const RequestImpl& req, std::size_t end) noexcept
{
    if (!req.has_qwen4_mrope || end >= req.prompt_ids.size()) {
        return req.mrope_delta;
    }
    if (end <= req.qwen4_mrope_base) {
        return req.mrope_prev_delta;
    }
    const std::size_t n = std::min<std::size_t>(end - req.qwen4_mrope_base, req.qwen4_mrope.pos_t.size());
    int32_t next_pos = static_cast<int32_t>(req.qwen4_mrope_base) + req.mrope_prev_delta;
    for (std::size_t i = 0; i < n; ++i) {
        const int32_t m = std::max({req.qwen4_mrope.pos_t[i], req.qwen4_mrope.pos_h[i], req.qwen4_mrope.pos_w[i]});
        if (m + 1 > next_pos) {
            next_pos = m + 1;
        }
    }
    return next_pos - static_cast<int32_t>(end);
}

} // namespace

void AutoregressivePipelineExecutor::SaveLinearCheckpointForRequest_(const RequestImpl& req)
{
    auto cache = ResolveCache_(req.context_id);
    if (cache.linear == nullptr || cache.pool == nullptr || state_pool_ == nullptr) {
        return;
    }
    const size_t end = cache.pool->TotalWritten(0);
    if (req.has_qwen4_images) {
        for (const auto& img : req.qwen4_images) {
            if (img.begin < end && end < img.end) {
                return;
            }
        }
    }
    const int32_t delta_at_end = ComputeLinearCheckpointMRoPEDelta(req, end);
    SaveLinearCheckpoint_(req.context_id, delta_at_end);
}

void AutoregressivePipelineExecutor::SaveLinearCheckpoint_(ContextId cid, int32_t mrope_delta)
{
    auto cache = ResolveCache_(cid);
    if (!cache.linear || !cache.pool || !state_pool_) {
        return;
    }
    const size_t end = cache.pool->TotalWritten(0);
    const bool committed_only = mtp3_.IsLoaded();
    LinearCheckpoints::DraftSnapshot draft;
    if (committed_only) {
        mtp3_.SyncCommittedSlotZero();
        Mtp3CheckpointMetadata meta;
        if (mtp3_.CaptureCheckpointMetadata(end, &meta)) {
            draft.prev_target_residual = std::move(meta.prev_target_residual);
            draft.draft_tail = std::move(meta.draft_tail);
            draft.valid = true;
        }
    }
    cache.linear->Save(*state_pool_, end, committed_only, std::move(draft), mrope_delta);
}

void AutoregressivePipelineExecutor::ClearLinearCache(ContextCache& cache, bool reset_shared_state)
{
    cache.linear->Clear();
    cache.history->Clear();
    cache.pool->ResetLedgerOnSlot(0);
    if (cache.mrope) {
        cache.mrope->delta = 0;
        cache.mrope->images.clear();
    }
    if (reset_shared_state) {
        if (state_pool_) {
            static_cast<void>(state_pool_->ResetLane(0));
            InvalidateAllExecutorsCacheStatus_();
            RebuildPleAndResetMtp3_({});
        } else if (scheduler_.ple_table_) {
            scheduler_.ple_table_->Reset();
        }
    }
}

void AutoregressivePipelineExecutor::FullResetContextCache_(ContextCache& cache, SlotId bound_slot)
{
    cache.history->Clear();
    cache.pool->ResetLedgerOnSlot(bound_slot);
    if (cache.mrope != nullptr) {
        cache.mrope->delta = 0;
        cache.mrope->images.clear();
    }
    if (state_pool_ != nullptr) {
        static_cast<void>(state_pool_->ResetLane(bound_slot));
        InvalidateAllExecutorsCacheStatus_();
        RebuildPleAndResetMtp3_({});
    } else if (scheduler_.ple_table_ != nullptr) {
        scheduler_.ple_table_->Reset();
    }
}

void AutoregressivePipelineExecutor::RollbackStatePoolCache_(const RollbackContextArgs& args, ContextCache& cache,
                                                             SlotId bound_slot, std::size_t safe_prefix,
                                                             std::size_t cur_total)
{
    uint64_t target_ckpt = 0;
    std::size_t target_pos = 0;
    const auto& snap_hist = *args.snap_hist;
    if (args.rollback_ckpt != 0 && safe_prefix == args.snap_total) {
        target_ckpt = args.rollback_ckpt;
        target_pos = safe_prefix;
    } else if (state_checkpoints_ != nullptr) {
        std::vector<TokenId> safe_tokens(snap_hist.begin(),
                                         snap_hist.begin() + static_cast<std::ptrdiff_t>(safe_prefix));
        if (const auto ckpt = state_checkpoints_->FindBestCheckpoint(args.cid.value, safe_tokens,
                                                                     static_cast<uint32_t>(safe_prefix));
            ckpt && ckpt->token_pos > 0 && ckpt->token_pos <= safe_prefix) {
            target_ckpt = ckpt->checkpoint_id;
            target_pos = ckpt->token_pos;
        }
    }
    if (target_ckpt == 0 || target_pos == 0) {
        // ENG-13: rollback_ckpt == 0 && safe_prefix > 0 (no valid checkpoint <= safe_prefix) -> full reset!
        FullResetContextCache_(cache, bound_slot);
        return;
    }
    std::vector<TokenId> prefix(snap_hist.begin(), snap_hist.begin() + static_cast<std::ptrdiff_t>(target_pos));
    int32_t restored_delta = 0;
    std::vector<Qwen4ImageSpan> restored_images;
    if (!RestoreStateCheckpoint_(args.cid, target_ckpt, prefix, &restored_delta, &restored_images)) {
        FullResetContextCache_(cache, bound_slot);
        return;
    }
    cache.history->Restore(std::move(prefix));
    if (cache.mrope != nullptr) {
        cache.mrope->delta = restored_delta;
        cache.mrope->images = std::move(restored_images);
    }
    if (target_pos < cur_total) {
        static_cast<void>(cache.pool->RollbackTo(bound_slot, target_pos));
    }
}

void AutoregressivePipelineExecutor::RollbackKvOnlyCache_(const RollbackContextArgs& args, ContextCache& cache,
                                                          SlotId bound_slot, std::size_t safe_prefix,
                                                          std::size_t cur_total)
{
    const auto& snap_hist = *args.snap_hist;
    std::vector<TokenId> prefix(snap_hist.begin(), snap_hist.begin() + static_cast<std::ptrdiff_t>(safe_prefix));
    cache.history->Restore(std::move(prefix));
    if (cache.mrope != nullptr) {
        const std::vector<Qwen4ImageSpan> empty_imgs;
        const auto& snap_imgs = (args.snap_qwen4_images != nullptr) ? *args.snap_qwen4_images : empty_imgs;
        if (safe_prefix == args.snap_total) {
            cache.mrope->delta = args.snap_mrope_delta;
            cache.mrope->images = snap_imgs;
        } else {
            const int merge = (parsed_ != nullptr) ? parsed_->model.spatial_merge_size : 2;
            cache.mrope->images = FilterImagesUpTo(snap_imgs, safe_prefix);
            cache.mrope->delta = ComputeQwen4DeltaForPrefix(cache.mrope->images, safe_prefix, merge);
        }
    }
    if (safe_prefix < cur_total) {
        static_cast<void>(cache.pool->RollbackTo(bound_slot, safe_prefix));
    }
}

void AutoregressivePipelineExecutor::RollbackContextCache_(const RollbackContextArgs& args)
{
    // Drop any un-flushed turn checkpoints for this context BEFORE mutating/resetting state_pool_ (ENG-12).
    CancelPendingTurnCheckpoints_(args.cid);
    if (state_checkpoints_ && mtp3_.IsLoaded()) {
        state_checkpoints_->WaitForPromptSpill();
    }

    ContextCache cache = ResolveCache_(args.cid);
    if (cache.history == nullptr || cache.pool == nullptr || args.snap_hist == nullptr) {
        return;
    }
    if (cache.linear != nullptr) {
        ClearLinearCache(cache);
        return;
    }
    const SlotId bound_slot = cache.history->KvSlotId();
    const std::size_t cur_total = cache.pool->TotalWritten(bound_slot);
    // Physical KV & QsaScale/QsaIndex at [reusable_len, ...) may have been overwritten by a diverging prefill,
    // and ApplyResumeSlot_ already rewound TotalWritten to reusable_len before submission. NEVER restore history
    // or TotalWritten beyond safe_prefix (ENG-01).
    const std::size_t safe_prefix = std::min({args.snap_total, args.snap_hist->size(), args.reusable_len, cur_total});

    if (safe_prefix == 0) {
        FullResetContextCache_(cache, bound_slot);
    } else if (state_pool_ != nullptr && state_pool_->NumLinearLayers() > 0) {
        RollbackStatePoolCache_(args, cache, bound_slot, safe_prefix, cur_total);
    } else {
        RollbackKvOnlyCache_(args, cache, bound_slot, safe_prefix, cur_total);
    }
    if (args.has_dspark_snap && speculator_ != nullptr && cache.dspark_state != nullptr) {
        if (safe_prefix == args.snap_total) {
            speculator_->RestoreContextState(cache.dspark_state.get(), args.snap_dspark);
        } else {
            speculator_->AlignContextStateForPromptCache(cache.dspark_state.get(), cache.history->Size(),
                                                         cache.history->Size());
        }
    }
    CANN_LLM_LOGI("promptcache.rollback: ctx=%llu terminal=%d safe_prefix=%zu history=%zu pool_total=%zu",
                  static_cast<unsigned long long>(args.cid.value), static_cast<int>(args.terminal), safe_prefix,
                  cache.history->Size(), static_cast<std::size_t>(cache.pool->TotalWritten(bound_slot)));
}

void AutoregressivePipelineExecutor::RollbackHistoryIfNeeded_(const RequestImpl& req, RequestStatus terminal)
{
    if (terminal == RequestStatus::Completed) {
        return;
    }
    RollbackContextArgs args;
    args.cid = req.context_id;
    args.snap_hist = &req.history_snapshot;
    args.snap_total = req.pool_total_written_snapshot;
    args.reusable_len = req.reusable_len;
    args.rollback_ckpt = req.rollback_checkpoint_id;
    args.terminal = terminal;
    args.has_dspark_snap = req.has_dspark_snapshot;
    args.snap_dspark = req.dspark_snapshot;
    RollbackContextCache_(args);
}

// ── PipelineExecutorFactory ─────────────────────────────────────────────────

Status PipelineExecutorFactory::create(PipelineType type, const ModelArtifact& artifact, const EngineOptions& options,
                                       std::unique_ptr<PipelineExecutorBase>* out)
{
    if (!out) {
        return Status::INVALID_ARGUMENT;
    }
    if (type == PipelineType::Qwen4Full41) {
#if defined(CANN_LM_ENABLE_QWEN4_V68)
        auto pipeline = std::make_unique<Qwen4Full41PipelineExecutor>(artifact, options);
        if (!pipeline->InitStatus().ok()) {
            return pipeline->InitStatus();
        }
        *out = std::move(pipeline);
        return Status::SUCCESS;
#else
        return Status::INVALID_ARGUMENT;
#endif
    }
    if (type != PipelineType::Autoregressive) {
        return Status::INVALID_ARGUMENT;
    }
    // 加载失败即终止：构造内终止初始化并完成卸载的实例不写入
    // *out、不交出（局部 unique_ptr 析构收尾，KV 池等剩余资源随之确定性释放），
    // 错误码原样上抛（含权重 InitWeights 失败，如设备端 NPU 配额耗尽）。
    auto pipeline = std::make_unique<AutoregressivePipelineExecutor>(artifact, options);
    if (!pipeline->InitStatus().ok()) {
        return pipeline->InitStatus();
    }
    *out = std::move(pipeline);
    return Status::SUCCESS;
}

} // namespace cann_local_lm::engine
