// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// ModelExecutor 实现（v0.13：builtModel 改用 backend/api built_model.h——
// 参考 framework model_executor_for_generation.cpp 的 modelManager 流程）。
// Load: CreateModelManager → CreateBuiltModel → RestoreFromBuffer/RestoreFromFile
//       → SetName → Init → GetInput/OutputTensorDescs → GetModelID
//       → CreateTensor（经 TensorManager 代理）
// Forward: assembler 填 input_tensors_ + model_manager->Run(input_tensors_, output_tensors_)
// Unload: model_manager->DeInit()
// Status: engine Status 不改——边界 map_backend_status() 映射。
#include "core/component/model_executor/model_executor.h"
#include "securec.h"
#include "core/component/text_embedding/text_embedding.h" // 问题 1 方案 b：embed 工位名/别名解析（kEmbedSlotName 等）
#include "core/tensor_manager.h"
#include "infra/log.h"
#include "utils/debug_tensor_dump.h" // 推理前后 dump 工位（env 开关默认关）
#include "utils/perf_timer.h"        // NowUs/UsToMs：加载/推理耗时观测（perf.* 协议见其头注释）

#include "model/built_model.h" // hiai::IBuiltModel + CreateBuiltModel

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <utility>

namespace cann_local_lm::engine {

namespace {
void ReleaseLocked(std::shared_ptr<IModelManager>& model_manager)
{
    if (model_manager) {
        static_cast<void>(model_manager->DeinitWeights());
        model_manager->DeInit();
    }
    model_manager.reset();
}

// 原地更新族工位命名常量与解析（PAST_KEY_PREFIX/ParseKvInputLayer/
// IsInPlaceUpdateSlotName 等）已升入 model_executor.h（问题 3 方案 b），
// 供 CorrectTensorDescs 修正/保护与 UT 直接共用。

const char* DataTypeName(DataType t)
{
    switch (t) {
        case DataType::UINT8:
            return "UINT8";
        case DataType::FLOAT32:
            return "FLOAT32";
        case DataType::FLOAT16:
            return "FLOAT16";
        case DataType::INT32:
            return "INT32";
        case DataType::INT8:
            return "INT8";
        case DataType::INT16:
            return "INT16";
        case DataType::BOOL:
            return "BOOL";
        case DataType::INT64:
            return "INT64";
        case DataType::UINT32:
            return "UINT32";
        case DataType::DOUBLE:
            return "DOUBLE";
        case DataType::RESERVED:
            return "RESERVED";
    }
    return "unknown";
}

const char* FormatName(Format f)
{
    switch (f) {
        case Format::NCHW:
            return "NCHW";
        case Format::NHWC:
            return "NHWC";
        case Format::ND:
            return "ND";
        case Format::RESERVED:
            return "RESERVED";
    }
    return "unknown";
}

/// 打印 NDTensorDesc 列表（每个 desc 一行，格式统一）
std::string ShapeString(const std::vector<int32_t>& dims)
{
    std::string s = "[";
    for (std::size_t d = 0; d < dims.size(); ++d) {
        if (d) {
            s += ",";
        }
        s += std::to_string(dims[d]);
    }
    s += "]";
    return s;
}

void LogTensorDescs(const char* label, const std::vector<hiai::NDTensorDesc>& descs)
{
    CANN_LLM_LOGI("loader.load.%s_descs: count=%zu", label, descs.size());
    for (std::size_t i = 0; i < descs.size(); ++i) {
        const auto& d = descs[i];
        CANN_LLM_LOGD("    [%zu] name=%-24s shape=%-20s dtype=%-8s format=%s", i, d.tensorName.c_str(),
                      ShapeString(d.dims).c_str(), DataTypeName(d.dataType), FormatName(d.format));
    }
}
// ── TensorDesc 维度修正参数（仅 ModelExecutor 内部使用）──
struct ShapeCorrectionParams {
    int seq_len = 0;
    int batch_size = 0;
    int kv_cache_max_len = 0;
    int hidden_size = 0;
    int vocab_align_size = 0;
    bool embedding_per_group = false;
    int embedding_group_size = 0;
    int sliding_window = 0;
    int prefill_max = 0; ///< P = max(prefill_len)（新契 C=W+P 入参）
    /// 新图契约 flag（meta sliding_window_head_dim）：>0 = 新契——
    /// mask_sliding 列宽 = C = W+P（滑窗层 KV 槽空间）；0 = 旧契——列宽 kv_max。
    int sliding_window_head_dim = 0;
};

ShapeCorrectionParams DeriveCorrectionParams(const ModelConfig& config, int seq_len)
{
    ShapeCorrectionParams correction;
    correction.seq_len = seq_len;
    correction.batch_size = (seq_len > 1) ? 1 : config.batch_num;
    correction.kv_cache_max_len = config.kv_cache_max_len;
    correction.hidden_size = config.hidden_size;
    correction.vocab_align_size = static_cast<int>(config.vocab_align_size);
    correction.embedding_per_group = config.embedding_per_group;
    correction.embedding_group_size = config.embedding_group_size;
    correction.sliding_window = config.sliding_window;
    correction.prefill_max = PrefillMaxLen(config.prefill_len);
    correction.sliding_window_head_dim = config.sliding_window_head_dim;
    return correction;
}

/// 按 tensor 名称修正输入/输出 NDTensorDesc 的 dims。
/// 仅修正已知名称的工位；未匹配的工位保持 om 原始 dims 不变。
/// 原地更新族工位（past_key_in*/past_value_in*/past_key_values_*（HF 命名，
/// 问题 3 方案 b）/conv_state_in_layer_*/rstate_in_layer_*）跳过——由池绑定逻辑处理。
/// 输出侧 logits 通过 shape 特征识别（4D 且 dims[3] == vocab_align_size），
/// 修正后恢复为 3D [batch, 1, vocab_align_size]——GatherV2(output_pos) 单位置
/// 输出，第二维恒 1，不随 seq_len 扩张（decode 同形）。
bool CorrectMaskShape(TensorDesc& d, const ShapeCorrectionParams& params)
{
    if (params.kv_cache_max_len <= 0) {
        return false;
    }
    if (d.tensorName == "attention_mask" || d.tensorName == "mask_full") {
        d.dims = {params.batch_size, 1, params.seq_len, params.kv_cache_max_len};
        return true;
    }
    if (d.tensorName != "mask_sliding") {
        return false;
    }
    const auto width = params.sliding_window_head_dim > 0 ?
                           SlidingLayerWidth(params.sliding_window, params.prefill_max) :
                           static_cast<size_t>(params.kv_cache_max_len);
    d.dims = {params.batch_size, 1, params.seq_len, static_cast<int32_t>(width)};
    return true;
}

void CorrectInputShape(TensorDesc& d, const ShapeCorrectionParams& params)
{
    const auto& name = d.tensorName;
    if (IsEmbedSlotName(name) && params.hidden_size > 0) {
        d.dims = {params.batch_size, params.seq_len, params.hidden_size};
    } else if (name == "input_ids" || name == "position_ids") {
        d.dims = {params.batch_size, params.seq_len};
    } else if (name == "new_kv_cache_pos" || name == "sliding_kv_pos") {
        if (params.batch_size > 1) {
            d.dims = {params.batch_size, 1};
        } else {
            d.dims = {params.seq_len};
        }
    } else if (IsEmbedScaleSlotName(name)) {
        if (params.embedding_per_group && params.embedding_group_size > 0 && params.hidden_size > 0) {
            d.dims = {params.batch_size, params.seq_len, params.hidden_size / params.embedding_group_size, 1};
        } else {
            d.dims = {params.batch_size, params.seq_len, 1};
        }
    } else if (!d.dims.empty() &&
               (name == "enable_llm_config" || name == "indices" || name == "topk" || name == "output_pos")) {
        d.dims = {d.dims[0]};
    } else {
        static_cast<void>(CorrectMaskShape(d, params));
    }
}

void CorrectOutputShapes(const std::vector<TensorDesc>& in_descs, std::vector<TensorDesc>& out_descs,
                         const ShapeCorrectionParams& correction)
{
    // ── 输出侧修正 ──
    // 输出 tensor 没有名称，logits 通过 shape 特征识别：
    // om 图错误地将所有 tensor 描述为 4D，但 vocab 维度的值保留在 dims[3] 中。
    // 第二维恒 1（不随 seq_len 扩张）：om 图 logits 工位为 GatherV2(output_pos)
    // ——图内已按 output_pos 挑出单位置 logits，实际写出量 = batch×1×vocab_align
    // （om 占位 [1,1,1,vocab_align] 的 dims[2]=1 即位置数）。若按 seq_len 建形
    // 会超额申请输出 tensor（seq=128 时 64MB vs 实际 512KB）且与图写出量不符。
    for (auto& d : out_descs) {
        if (correction.vocab_align_size > 0 && d.dims.size() == 4 && d.dims[3] == correction.vocab_align_size) {
            std::vector<int32_t> old_dims = d.dims;
            d.dims = {correction.batch_size, 1, correction.vocab_align_size};
            CANN_LLM_LOGD("loader.load.correct_output: logits shape %s → %s", ShapeString(old_dims).c_str(),
                          ShapeString(d.dims).c_str());
        }
    }
    // 最后一个输出 tensor：修正为 2D，保留原始 dims[0] 和 dims[1]。
    // Qwen3.5 保护（support_qwen3.5.md §4.5-6）：末输出若与任一 KV/线性状态
    // 输入工位 dims+dtype 全等（即原地更新族的状态形输出，≥3 维），截断会
    // 破坏输出侧按形识别 → 跳过。工位族口径 = IsInPlaceUpdateSlotName
    // （问题 3 方案 b：HF 命名 past_key_values_<层>_<0|1> 同判，否则该类图
    // 末输出被误截 [1,1,2048,256] → [1,1]，hcl CheckOutputs 长度失配 st=1）。
    // 参考 = 输入工位 desc（自包含：修正先于池 tensor 绑定执行，而 KV/状态族
    // 输入工位不参与修正、dims 保持 om 原值，与池 tensor/图输出 dims 全等
    // ——Load 期一致性校验兜底）。
    if (!out_descs.empty()) {
        auto& last = out_descs.back();
        const bool stateful_shaped = std::any_of(in_descs.begin(), in_descs.end(), [&last](const TensorDesc& d) {
            return IsInPlaceUpdateSlotName(d.tensorName) && last.dims == d.dims && last.dataType == d.dataType;
        });
        if (last.dims.size() > 2 && !stateful_shaped) {
            std::vector<int32_t> old_dims = last.dims;
            last.dims = {last.dims[0], last.dims[1]};
            CANN_LLM_LOGD("loader.load.correct_output: last output shape %s → %s", ShapeString(old_dims).c_str(),
                          ShapeString(last.dims).c_str());
        }
    }
}

void CorrectTensorDescs(std::vector<hiai::NDTensorDesc>& in_descs, std::vector<hiai::NDTensorDesc>& out_descs,
                        const ShapeCorrectionParams& correction)
{
    for (auto& desc : in_descs) {
        if (IsInPlaceUpdateSlotName(desc.tensorName)) {
            continue;
        }
        const auto old_dims = desc.dims;
        CorrectInputShape(desc, correction);
        if (old_dims != desc.dims) {
            CANN_LLM_LOGD("loader.load.correct_input: '%s' shape %s → %s", desc.tensorName.c_str(),
                          ShapeString(old_dims).c_str(), ShapeString(desc.dims).c_str());
        }
    }
    CorrectOutputShapes(in_descs, out_descs, correction);
}

} // namespace

ModelExecutor::ModelExecutor(std::shared_ptr<KvCachePool> pool, std::shared_ptr<InputAssembler> assembler,
                             std::shared_ptr<DfxCollector> dfx)
    : pool_(std::move(pool)), assembler_(std::move(assembler)), dfx_(std::move(dfx))
{}

Status ModelExecutor::AttachPool(std::shared_ptr<KvCachePool> pool)
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    pool_ = std::move(pool);
    return Status::SUCCESS;
}

Status ModelExecutor::AttachAssembler(std::shared_ptr<InputAssembler> assembler)
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    assembler_ = std::move(assembler);
    return Status::SUCCESS;
}

Status ModelExecutor::AttachStatePool(std::shared_ptr<LinearStatePool> pool)
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    state_pool_ = std::move(pool);
    return Status::SUCCESS;
}

Status ModelExecutor::DetachKvPool()
{
    // DestroyContext(活动) 消费（ADR-0002）：KV 工位回空占位、池引用置空
    // （S2 门禁保证空工位不可达 Run；模板池侧 ClearTensors 由调用方同步）。
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    for (const auto& slot_entry : kv_input_slots_) {
        input_tensors_[slot_entry[0]] = nullptr;
    }
    for (const auto& slot_entry : kv_output_slots_) {
        output_tensors_[slot_entry[0]] = nullptr;
    }
    pool_.reset();
    return Status::SUCCESS;
}

Status ModelExecutor::RebindKvSlots(KvCachePool& pool, const std::vector<std::array<std::size_t, 3>>& slots,
                                    std::vector<std::shared_ptr<ITensorBuffer>>& tensors, bool output)
{
    // KV 族工位条目逐个替换（SetContext 工位刷新原语，ADR-0002：Load 期记的
    // kv_*_slots_ 下标 + 空占位，O(工位数) 指针替换）。新池 tensor 必须已
    // Ensure（CreateContext 按模板池 desc 账本实建，同源等形；空 = 半建池 =
    // all-or-nothing 已否决，此为二次防御）：取 tensor 时顺带复验其 desc 与
    // Load 期账本镜像 kv_slot_descs_ 一致（execution 侧第二道把关联）。
    for (std::size_t si = 0; si < slots.size(); ++si) {
        const auto& slot_entry = slots[si];
        auto t = slot_entry[2] ? pool.VTensor(static_cast<int>(slot_entry[1])) :
                                 pool.KTensor(static_cast<int>(slot_entry[1]));
        if (!t) {
            CANN_LLM_LOGE("executor.rebind: new pool %s tensor missing (layer=%zu)", slot_entry[2] ? "V" : "K",
                          slot_entry[1]);
            return Status::FAILURE;
        }
        if (si < kv_slot_descs_.size()) {
            const auto& cur = t->GetTensorDesc();
            const auto& ledger_desc = kv_slot_descs_[si];
            if (cur.dims != ledger_desc.dims || cur.dataType != ledger_desc.dataType) {
                CANN_LLM_LOGE("executor.rebind: new pool %s %stensor desc mismatch "
                              "(layer=%zu, dims/dtype differs from Load ledger)",
                              slot_entry[2] ? "V" : "K", output ? "output " : "", slot_entry[1]);
                return Status::INVALID_ARGUMENT;
            }
        }
        tensors[slot_entry[0]] = std::move(t);
    }
    return Status::SUCCESS;
}

Status ModelExecutor::RebindKvPool(std::shared_ptr<KvCachePool> new_pool)
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    if (!new_pool) {
        return Status::INVALID_ARGUMENT;
    }
    // 未 Load / 非 KV 型图：无 KV 工位可换绑——Attach 口径即可（无 tensor 面）。
    if (kv_input_slots_.empty() && kv_output_slots_.empty()) {
        pool_ = std::move(new_pool);
        return Status::SUCCESS;
    }
    // 层数/层表一致性防御：池复制下各 Context 池同源构造（同 meta），
    // 失配 = 构造期 bug，宁拒不混绑。比对锚 = 本执行器 Load 记账（kv_input_slots_
    // 数/2），不用旧 pool_——DestroyContext(活动) 后 pool_ 已置空（回无活动态），
    // 后续 SetContext 到新 Context 必须照常可绑（S6→新 Set 无中间态）。
    const int loaded_kv_layers = static_cast<int>(kv_input_slots_.size() / 2);
    if (new_pool->NumKvLayers() != loaded_kv_layers) {
        CANN_LLM_LOGE("executor.rebind: kv layer count mismatch (loaded=%d, new=%d)", loaded_kv_layers,
                      new_pool->NumKvLayers());
        return Status::INVALID_ARGUMENT;
    }
    if (const auto status = RebindKvSlots(*new_pool, kv_input_slots_, input_tensors_, false); !status.ok()) {
        return status;
    }
    if (const auto status = RebindKvSlots(*new_pool, kv_output_slots_, output_tensors_, true); !status.ok()) {
        return status;
    }
    pool_ = std::move(new_pool);
    return Status::SUCCESS;
}

Status ModelExecutor::RestoreGraph(const ArtifactSource& omc, std::shared_ptr<IBuiltModel>& built)
{
    // 2) CreateBuiltModel + Restore（图位双态：buffer 优先（D-15））。
    //    参考 model_executor_for_generation.cpp：buffer 态经 CreateLocalBuffer
    //    包装后 RestoreFromBuffer；path 态 RestoreFromFile。
    //    失败路径须 ReleaseLocked(model_manager_) 维持"model_manager_ 非空 ⇒ 已加载"不变量。
    built = hiai::CreateBuiltModel();
    if (!built) {
        CANN_LLM_LOGE("loader.load.built_model: CreateBuiltModel returned null");
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    if (omc.data.data != nullptr && omc.data.size > 0) {
        if (!omc.path.empty()) {
            CANN_LLM_LOGW("artifact.dual_state: omc buffer 优先，path 忽略（D-15）");
        }
        // CreateLocalBuffer 形参 void*（非拥有包装，shouldOwn=false）；
        // Restore 只读解析，const 视图侧 const_cast 桥接（对外 API Buffer.data 保持 const）。
        std::shared_ptr<IBuffer> buffer = hiai::CreateLocalBuffer(const_cast<void*>(omc.data.data), omc.data.size);
        if (!buffer) {
            CANN_LLM_LOGE("loader.load.restore: CreateLocalBuffer returned null");
            ReleaseLocked(model_manager_);
            return Status::FAILURE;
        }
        if (built->RestoreFromBuffer(buffer) != hiai::SUCCESS) {
            CANN_LLM_LOGE("loader.load.restore: RestoreFromBuffer failed (invalid omc buffer)");
            ReleaseLocked(model_manager_);
            return Status::FAILURE;
        }
    } else if (!omc.path.empty()) {
        if (built->RestoreFromFile(omc.path.c_str()) != hiai::SUCCESS) {
            CANN_LLM_LOGE("loader.load.restore: RestoreFromFile failed (path=%s)", omc.path.c_str());
            ReleaseLocked(model_manager_);
            return Status::FAILURE;
        }
    } else {
        CANN_LLM_LOGE("loader.load.restore: omc 图位双态均空（无图可加载）");
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }

    // SetName（须在 Restore 后：NDK 实现在 compilation 未构造时拒绝）。
    // 名字仅元数据（日志）：path 态取文件名，buffer 态（无 path）用默认名。
    std::string model_name = "llm_model";
    if (!omc.path.empty()) {
        const std::size_t slash = omc.path.find_last_of('/');
        model_name = (slash == std::string::npos) ? omc.path : omc.path.substr(slash + 1);
        if (model_name.empty()) {
            model_name = "llm_model";
        }
    }
    built->SetName(model_name);

    return Status::SUCCESS;
}

Status ModelExecutor::InitializeGraph(const ArtifactSource& omc, const std::string& weight,
                                      uint32_t share_weights_model_id, std::shared_ptr<IBuiltModel>& built)
{
    // 1) CreateModelManager（backend 工厂，NDK 通路；无参——设备路由在 backend
    //    内部经 NDK compilation 构建时处理）。
    model_manager_ = hiai::CreateModelManager();
    if (!model_manager_) {
        CANN_LLM_LOGE("loader.load.model_manager: CreateModelManager returned null");
        return Status::FAILURE;
    }

    const auto restoreStatus = RestoreGraph(omc, built);
    if (!restoreStatus.ok()) {
        return restoreStatus;
    }
    // 3) Init（backend：绑定 model+device；perfMode/bandMode 显式设置
    //    （EXTREME_HIGH/HIGH——perf 优先拉满；bandMode 仅支持 UNSET/HIGH），
    //    cache 策略仍留默认）。
    //    权重共享绑定：>0 在 Init 之前填入（SetInitOption 于 compilation 构造
    //    executor 前生效）；0 = 不绑定，默认加载路径不受老 ROM 缺符号影响。
    ModelInitOptions init_opts;
    init_opts.perfMode = hiai::PerfMode::EXTREME_HIGH;
    init_opts.bandMode = config_.image_token_id >= 0 ? hiai::PerfMode::UNSET : hiai::PerfMode::HIGH;
    init_opts.shareWeightsModelId = share_weights_model_id;
    if (share_weights_model_id != 0) {
        // 附记本模型 weightDir：分离部署（prefill/decode 各传各目录）与共用
        // 部署的加载归因排查（docs/separate_pd_weights.md §4.2）
        CANN_LLM_LOGI("loader.load.share_weights: binding to source model %u (weight=%s)", share_weights_model_id,
                      weight.c_str());
    }
    auto be_st = model_manager_->Init(init_opts, built, nullptr);
    if (be_st != hiai::SUCCESS) {
        CANN_LLM_LOGE("loader.load.init: backend Init failed (st=%d)", static_cast<int>(be_st));
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }

    return Status::SUCCESS;
}

Status ModelExecutor::RegisterKvInput(const TensorDesc& d, const ModelConfig& config, int layer, bool is_value)
{
    // 层型↔图一致（Qwen3.5，§4.5-4）：KV 工位层号须为建池层
    // （linear_attention 层无 KV 工位；layer_types 空 = 未声明层型，
    // 全层建池，现状行为）
    if (!config.layer_types.empty() && (layer >= static_cast<int>(config.layer_types.size()) ||
                                        config.layer_types[static_cast<std::size_t>(layer)] == "linear_attention")) {
        CANN_LLM_LOGE("loader.load.kv_input: layer %d is linear_attention per "
                      "layer_types - no KV slot (slot '%s')",
                      layer, d.tensorName.c_str());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    // KV desc 按图记账/复验（ADR-0002 + Cache_pool_simplify.md R1/R2/R3）——
    // EnsureKvDesc：首图 Load 记 desc 账本（不建 tensor 不开显存；om 图
    // 工位 desc 为形状唯一权威），次图复验 dims+dtype 严格一致（失配
    // INVALID_ARGUMENT）；附加 HF 期望分档校验在池内（kv_len/batch 维
    // 失配致命终止，heads/末维/dims≠4 告警一次后继续）。
    // 失败 → Load 失败 ⇒ pipeline 终止初始化。
    if (pool_) {
        Status ensured = pool_->EnsureKvDesc(layer, is_value, d);
        if (!ensured.ok()) {
            CANN_LLM_LOGE("loader.load.kv_input: EnsureKvDesc failed for '%s' "
                          "(layer=%d, st=%d)",
                          d.tensorName.c_str(), layer, ensured.code);
            ReleaseLocked(model_manager_);
            return ensured;
        }
    }
    // 空占位 + 记账（ADR-0002）：tensor 建点在 CreateContext；SetContext
    // 经 RebindKvPool 按本下标填实。无池（host/stub 无 KV 工位面）→
    // 同样只记空占位。
    input_tensors_.push_back(nullptr);
    kv_input_slots_.push_back({input_tensors_.size() - 1, static_cast<std::size_t>(layer),
                               is_value ? 1u : 0u}); // SetContext 换绑记账（R9 沿用）
    kv_slot_descs_.push_back(d);                     // Load 期 desc 账本镜像（换绑时复验）
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterStateInput(const TensorDesc& d, const ModelConfig& config, int state_layer,
                                         int state_kind)
{
    // 图带状态工位而配置未声明 Qwen3.5（layer_types 空 → 未建状态池）
    // → 显式报错，不静默兼容（§4.5-4）
    if (!state_pool_) {
        if (config.layer_types.empty()) {
            CANN_LLM_LOGE("loader.load.state_input: state slot '%s' but layer_types "
                          "absent (Qwen3.5 config not declared)",
                          d.tensorName.c_str());
            ReleaseLocked(model_manager_);
            return Status::INVALID_ARGUMENT;
        }
        CANN_LLM_LOGE("loader.load.state_input: state pool missing (slot '%s')", d.tensorName.c_str());
        ReleaseLocked(model_manager_);
        return Status::FAILURE; // 接线缺失（同 KV 池缺失口径）
    }
    const auto kind = state_kind == 0 ? LinearStatePool::StateKind::Conv : LinearStatePool::StateKind::R;
    // Ensure：无则按图 desc 惰性创建（创建即整体清零），有则校验双图
    // dims/dtype 一致（失配 INVALID_ARGUMENT）
    Status es = state_pool_->EnsureStateTensor(state_layer, kind, d);
    if (!es.ok()) {
        ReleaseLocked(model_manager_);
        return es;
    }
    auto t = state_kind == 0 ? state_pool_->ConvTensor(state_layer) : state_pool_->RTensor(state_layer);
    if (!t) { // 防御（Ensure 成功 ⇒ tensor 就绪）
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    input_tensors_.push_back(t);
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterGraphInput(const TensorDesc& d, const ModelConfig& config, SlotCounts& counts)
{
    bool is_value = false;
    const int layer = ParseKvInputLayer(d.tensorName, &is_value);
    if (layer == -2) {
        CANN_LLM_LOGE("loader.load.kv_input: malformed KV slot name '%s' "
                      "(expect past_key_in<layer> / past_key_values_<layer>_<0|1>)",
                      d.tensorName.c_str());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    if (layer >= 0) {
        if (auto status = RegisterKvInput(d, config, layer, is_value); !status.ok()) {
            return status;
        }
        ++counts.kv;
        return Status::SUCCESS;
    }
    // ── Qwen3.5 线性状态工位（§4.5-3）：conv_state_in_layer_<x> /
    //    rstate_in_layer_<x> → EnsureStateTensor（惰性创建/跨图校验）后绑池 tensor
    int state_kind = -1;
    const int state_layer = ParseStateInputLayer(d.tensorName, &state_kind);
    if (state_layer == -2) {
        CANN_LLM_LOGE("loader.load.state_input: malformed state slot name '%s' "
                      "(expect conv_state_in_layer_<layer> / rstate_in_layer_<layer>)",
                      d.tensorName.c_str());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    if (state_layer >= 0) {
        if (auto status = RegisterStateInput(d, config, state_layer, state_kind); !status.ok()) {
            return status;
        }
        auto& count = state_kind == 0 ? counts.conv : counts.recurrent;
        ++count;
        return Status::SUCCESS;
    }
    std::shared_ptr<ITensorBuffer> t;
    Status t_st = TensorManager::Instance().CreateTensor(d, static_cast<int>(model_id_), &t);
    if (!t_st.ok()) {
        CANN_LLM_LOGE("loader.load.create_tensor: input '%s' create failed (st=%d)", d.tensorName.c_str(), t_st.code);
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    input_tensors_.push_back(t);
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterGraphInputs(const std::vector<TensorDesc>& in_descs, const ModelConfig& config,
                                          SlotCounts& counts)
{
    for (const auto& d : in_descs) {
        if (auto status = RegisterGraphInput(d, config, counts); !status.ok()) {
            return status;
        }
    }
    return Status::SUCCESS;
}

Status ModelExecutor::ValidateGraphInputs(const std::vector<TensorDesc>& in_descs, const SlotCounts& counts)
{
    // KV 型 om：输入工位数须与池建池层数一致（meta_json ↔ om 图；
    // Qwen3.5 稀疏口径：NumKvLayers = 建池层数（full+sliding；linear 不建），
    // 空 layer_types 时
    // == num_hidden_layers，与旧稠密校验逐值一致，§4.5-4）
    if (counts.kv > 0 && (!pool_ || counts.kv != 2 * pool_->NumKvLayers())) {
        CANN_LLM_LOGE("loader.load.kv_input: KV slot count mismatch (om=%d, expect=2x%d)", counts.kv,
                      pool_ ? pool_->NumKvLayers() : -1);
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    // Qwen3.5 状态工位数校验（§4.5-4）：状态池在场 → conv/r 输入工位数须与
    // linear 层数一致（prefill/decode 双图均须声明全部 linear 层状态工位）。
    // 池不在场但有状态工位已在输入循环显式 INVALID_ARGUMENT。
    if (state_pool_ && 2 * state_pool_->NumLinearLayers() != counts.conv + counts.recurrent) {
        CANN_LLM_LOGE("loader.load.state_input: state slot count mismatch "
                      "(om conv=%d r=%d, expect=2x%d)",
                      counts.conv, counts.recurrent, state_pool_->NumLinearLayers());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    // 建立 name→index 映射（InputAssembler 按名查工位）
    for (std::size_t i = 0; i < in_descs.size(); ++i) {
        input_name_index_[in_descs[i].tensorName] = i;
    }
    return Status::SUCCESS;
}

bool ModelExecutor::MatchesKvShape(const TensorDesc& d) const
{
    for (std::size_t i = 0; i < kv_slot_descs_.size(); i += 2) {
        // 只比 K 位（is_value=0.desc 镜像序 = kv_input_slots_ 序 [k0,v0,...]）
        const auto& ledger_desc = kv_slot_descs_[i];
        if (d.dims == ledger_desc.dims && d.dataType == ledger_desc.dataType) {
            return true;
        }
    }
    return false;
}

ModelExecutor::StateShapes ModelExecutor::FindStateShapes() const
{
    StateShapes shapes;
    if (!state_pool_) {
        return shapes;
    }
    for (int layer : state_pool_->LinearLayerIds()) {
        if (!shapes.conv) {
            const auto tensor = state_pool_->ConvTensor(layer);
            shapes.conv = tensor ? &tensor->GetTensorDesc() : nullptr;
        }
        if (!shapes.recurrent) {
            const auto tensor = state_pool_->RTensor(layer);
            shapes.recurrent = tensor ? &tensor->GetTensorDesc() : nullptr;
        }
        if (shapes.conv && shapes.recurrent) {
            break;
        }
    }
    return shapes;
}

Status ModelExecutor::RegisterKvOutput(const TensorDesc& d, int index)
{
    const int nth = index / 2;
    if (!pool_ || nth >= pool_->NumKvLayers() || index >= static_cast<int>(kv_slot_descs_.size())) {
        CANN_LLM_LOGE("loader.load.kv_output: layer index out of range "
                      "(nth=%d, kv_layers=%d, ledger=%zu)",
                      nth, pool_ ? pool_->NumKvLayers() : -1, kv_slot_descs_.size());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    // 账本镜像第 index 位 = 输出序位应绑的 K/V desc
    // （kv_input_slots_ 记账序 [k0,v0,k1,v1,...]，输出按同序消歧——
    // 本校验兼防撞形：族形命中但序位 desc 不全等 → 显式报错）
    const auto& ledger_desc = kv_slot_descs_[static_cast<std::size_t>(index)];
    const bool is_v = index % 2 == 1;
    const int layer = static_cast<int>(kv_input_slots_[static_cast<std::size_t>(index)][1]);
    if (d.dims != ledger_desc.dims || d.dataType != ledger_desc.dataType) {
        CANN_LLM_LOGE("loader.load.kv_output: KV output shape mismatch at nth=%d "
                      "(layer=%d, slot '%s') - expect ledger dims on this slot",
                      nth, layer, d.tensorName.c_str());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    // 空占位 + 记账（ADR-0002）：SetContext 经 RebindKvPool 填实同层
    // K/V（与输入同 tensor 对象 = om 原地更新语义不变）
    output_tensors_.push_back(nullptr);
    kv_output_slots_.push_back({output_tensors_.size() - 1, static_cast<std::size_t>(layer),
                                is_v ? 1u : 0u}); // SetContext 换绑记账（R9 沿用）
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterStateOutput(const TensorDesc& d, const StateShapes& shapes, bool state_same_shape,
                                          SlotCounts& counts, bool& bound)
{
    int idx = -1;
    LinearStatePool::StateKind kind = LinearStatePool::StateKind::Conv;
    bool hit = false;
    if (shapes.conv && d.dims == shapes.conv->dims && d.dataType == shapes.conv->dataType) {
        if (state_same_shape) {
            const int seq = counts.conv + counts.recurrent;
            idx = seq / 2;
            kind = (seq % 2 == 0) ? LinearStatePool::StateKind::Conv : LinearStatePool::StateKind::R;
        } else {
            idx = counts.conv;
            kind = LinearStatePool::StateKind::Conv;
        }
        hit = true;
    } else if (shapes.recurrent && d.dims == shapes.recurrent->dims && d.dataType == shapes.recurrent->dataType) {
        idx = counts.recurrent;
        kind = LinearStatePool::StateKind::R;
        hit = true;
    }
    if (!hit) {
        return Status::SUCCESS;
    }
    const auto& ids = state_pool_->LinearLayerIds();
    if (idx < 0 || idx >= static_cast<int>(ids.size())) {
        CANN_LLM_LOGE("loader.load.state_output: layer index out of range "
                      "(idx=%d, linear_layers=%zu)",
                      idx, ids.size());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    const int layer = ids[static_cast<std::size_t>(idx)];
    std::shared_ptr<ITensorBuffer> t = kind == LinearStatePool::StateKind::Conv ? state_pool_->ConvTensor(layer) :
                                                                                  state_pool_->RTensor(layer);
    if (!t) {
        CANN_LLM_LOGE("loader.load.state_output: pool tensor missing (layer=%d)", layer);
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    output_tensors_.push_back(t);
    if (kind == LinearStatePool::StateKind::Conv) {
        ++counts.conv;
    } else {
        ++counts.recurrent;
    }
    bound = true;
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterGraphOutputs(const std::vector<TensorDesc>& out_descs, const SlotCounts& inputs,
                                           SlotCounts& counts)
{
    const bool kv_om = inputs.kv > 0;
    const bool state_om = inputs.conv + inputs.recurrent > 0;
    const auto shapes = state_om ? FindStateShapes() : StateShapes{};
    const bool same_shape = shapes.conv && shapes.recurrent && shapes.conv->dims == shapes.recurrent->dims &&
                            shapes.conv->dataType == shapes.recurrent->dataType;
    for (const auto& d : out_descs) {
        if (kv_om && pool_ && MatchesKvShape(d)) {
            if (auto status = RegisterKvOutput(d, counts.kv); !status.ok()) {
                return status;
            }
            ++counts.kv;
            continue;
        }
        bool bound = false;
        if (state_om && (shapes.conv || shapes.recurrent)) {
            if (auto status = RegisterStateOutput(d, shapes, same_shape, counts, bound); !status.ok()) {
                return status;
            }
        }
        if (bound) {
            continue;
        }
        std::shared_ptr<ITensorBuffer> t;
        Status t_st = TensorManager::Instance().CreateTensor(d, static_cast<int>(model_id_), &t);
        if (!t_st.ok()) {
            CANN_LLM_LOGE("loader.load.create_tensor: output '%s' create failed (st=%d)", d.tensorName.c_str(),
                          t_st.code);
            ReleaseLocked(model_manager_);
            return Status::FAILURE;
        }
        output_tensors_.push_back(t);
    }
    return Status::SUCCESS;
}

Status ModelExecutor::ValidateGraphOutputs(const SlotCounts& input, const SlotCounts& output)
{
    // 输出侧 KV 形工位数须与输入侧一致
    if (input.kv > 0 && output.kv != input.kv) {
        CANN_LLM_LOGE("loader.load.kv_output: KV-shaped output count mismatch (out=%d, in=%d)", output.kv, input.kv);
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    // Qwen3.5 状态形输出族内计数校验（§4.5-5）：conv/r 各自 输出 == 输入
    if (input.conv + input.recurrent > 0 && (output.conv != input.conv || output.recurrent != input.recurrent)) {
        CANN_LLM_LOGE("loader.load.state_output: state-shaped output count mismatch "
                      "(conv out=%d/in=%d, r out=%d/in=%d)",
                      output.conv, input.conv, output.recurrent, input.recurrent);
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    // 5b) logits 工位定位（Q13 裁定：恒钉 output[0] 为 logits 工位。
    //    真机 gemma4-quant 已以 debug dump 对账确认 0 号位即 logits；若实测
    //    非 logits（图布局变化），回退 shape 扫描并向用户回报（design §8.2 开放项）。
    logits_index_ = 0;

    return Status::SUCCESS;
}

Status ModelExecutor::LoadWeights(const std::string& weight, int seq_len, std::int64_t graph_start)
{
    // 6) 加载权重（图与权重分离模型；Init 只加载图结构，权重经 InitWeights 单独加载）
    if (!weight.empty()) {
        const std::int64_t weights_start = NowUs();
        CANN_LLM_LOGI("perf.load.graph: phase=%s elapsed=%.3f ms", seq_len > 1 ? "prefill" : "decode",
                      UsToMs(weights_start - graph_start));
        auto w_st = model_manager_->InitWeights(weight);
        if (w_st != hiai::SUCCESS) {
            CANN_LLM_LOGE("loader.load.init_weights: backend InitWeights failed (st=%d, weight=%s)",
                          static_cast<int>(w_st), weight.c_str());
            ReleaseLocked(model_manager_);
            return Status::FAILURE;
        }
        CANN_LLM_LOGI("perf.load.weights: phase=%s elapsed=%.3f ms", seq_len > 1 ? "prefill" : "decode",
                      UsToMs(NowUs() - weights_start));
    } else {
        // 无权重路径（图权重合一/测试形态）：graph 段耗时在此收口
        CANN_LLM_LOGI("perf.load.graph: phase=%s elapsed=%.3f ms", seq_len > 1 ? "prefill" : "decode",
                      UsToMs(NowUs() - graph_start));
    }

    return Status::SUCCESS;
}

Status ModelExecutor::RegisterGraphTensors(const std::shared_ptr<IBuiltModel>& built, const ModelConfig& config,
                                           int seq_len)
{
    // 4) GetInput/OutputTensorDescs（Init 后；空 → FAILURE——参考实现同）。
    auto in_descs = built->GetInputTensorDescs();
    auto out_descs = built->GetOutputTensorDescs();
    LogTensorDescs("input", in_descs);
    LogTensorDescs("output", out_descs);
    if (in_descs.empty() || out_descs.empty()) {
        CANN_LLM_LOGE("loader.load.descs: input/output tensor descs empty (invalid omc)");
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }

    // TensorDesc 维度修正：om 图导出的 dims 为占位值，根据 config + seq_len 修正。
    // seq_len <= 0 时跳过修正（保留 om 原始 dims）。
    if (seq_len > 0) {
        auto correction = DeriveCorrectionParams(config, seq_len);
        CorrectTensorDescs(in_descs, out_descs, correction);
        LogTensorDescs("input_corrected", in_descs);
        LogTensorDescs("output_corrected", out_descs);
    } else {
        CANN_LLM_LOGW("loader.load: seq_len=%d, skipping tensorDesc correction", seq_len);
    }

    model_id_ = model_manager_->GetModelID();
    SlotCounts counts;
    if (auto status = RegisterGraphInputs(in_descs, config, counts); !status.ok()) {
        return status;
    }
    if (auto status = ValidateGraphInputs(in_descs, counts); !status.ok()) {
        return status;
    }
    SlotCounts outputs;
    if (auto status = RegisterGraphOutputs(out_descs, counts, outputs); !status.ok()) {
        return status;
    }
    return ValidateGraphOutputs(counts, outputs);
}

Status ModelExecutor::Load(const ArtifactSource& omc, const std::string& weight, const ModelConfig& config, int seq_len,
                           uint32_t share_weights_model_id)
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    ReleaseLocked(model_manager_);
    input_tensors_.clear();
    output_tensors_.clear();
    input_name_index_.clear();
    kv_input_slots_.clear();
    kv_output_slots_.clear();
    kv_slot_descs_.clear();
    logits_index_ = 0;
    model_id_ = 0;

    // 容量校验（加载层，TC_106；解析层降级后回退的桩默认值须通过本域）
    if (config.kv_cache_max_len <= 0 || config.num_hidden_layers <= 0) {
        CANN_LLM_LOGW("loader.load: invalid config (kv_cache_max_len=%d, num_hidden_layers=%d)",
                      config.kv_cache_max_len, config.num_hidden_layers);
        return Status::INVALID_ARGUMENT;
    }

    // 加载耗时观测：graph 段 = 自此起至工位建立完毕（含
    // restore/init/descs/修正/tensor 申请/池绑定）；weights 段 = InitWeights。
    // 仅成功路径输出（失败路径的信息不完整、无观测价值，log.h 无级联抑制）。
    const std::int64_t graph_start = NowUs();

    std::shared_ptr<IBuiltModel> built;
    if (auto status = InitializeGraph(omc, weight, share_weights_model_id, built); !status.ok()) {
        return status;
    }
    if (auto status = RegisterGraphTensors(built, config, seq_len); !status.ok()) {
        return status;
    }
    if (auto status = LoadWeights(weight, seq_len, graph_start); !status.ok()) {
        return status;
    }
    config_ = config;
    return Status::SUCCESS;
}

Status ModelExecutor::Unload()
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    ReleaseLocked(model_manager_);
    input_tensors_.clear();
    output_tensors_.clear();
    input_name_index_.clear();
    kv_input_slots_.clear();
    kv_output_slots_.clear();
    kv_slot_descs_.clear();
    logits_index_ = 0;
    model_id_ = 0;
    return Status::SUCCESS;
}

Status ModelExecutor::GetConfig(ModelConfig* out) const
{
    if (!out) {
        return Status::INVALID_ARGUMENT;
    }
    if (!model_manager_) {
        CANN_LLM_LOGW("executor.config: not loaded");
        return Status::INVALID_STATE;
    }
    *out = config_;
    return Status::SUCCESS;
}

Status ModelExecutor::SetInputData(const std::shared_ptr<ITensorBuffer>& data)
{
    if (!data) {
        return Status::INVALID_ARGUMENT;
    }
    // v0.13：按 name→index 查 input_embed 工位（不硬编码下标）；
    // 问题 1 方案 b：omc 导出别名 embeddings 兜底（FindEmbedSlot）
    auto it = FindEmbedSlot(input_name_index_);
    if (it == input_name_index_.end() || it->second >= input_tensors_.size() || !input_tensors_[it->second]) {
        CANN_LLM_LOGW("executor.set_input: input slot 'input_embed'/'embeddings' missing "
                      "(model not loaded or no such input)");
        return Status::INVALID_STATE;
    }
    auto& buf = input_tensors_[it->second];
    void* dst = buf->GetData();
    const void* src = data->GetData();
    std::size_t n = std::min(data->GetSize(), buf->GetSize());
    if (n != 0 && dst && src && memcpy_s(dst, buf->GetSize(), src, n) != EOK) {
        return Status::FAILURE;
    }
    return Status::SUCCESS;
}

namespace {
void LogForwardTensors(const char* group, const char* label, const std::vector<std::shared_ptr<ITensorBuffer>>& tensors)
{
    CANN_LLM_LOGD("executor.forward.%s:", group);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& desc = tensors[i]->GetTensorDesc();
        CANN_LLM_LOGD("    %s[%zu] name=%-24s shape=%-20s dtype=%s", label, i, desc.tensorName.c_str(),
                      ShapeString(desc.dims).c_str(), DataTypeName(desc.dataType));
    }
}
} // namespace

Status ModelExecutor::Forward(const ForwardOptions& opts) { return ForwardImpl(opts, opts.chunk_len > 1); }

Status ModelExecutor::ForwardPrefill(const ForwardOptions& opts) { return ForwardImpl(opts, true); }

Status ModelExecutor::ConfigureGuardedGreedy(bool enabled)
{
    const auto head_mode = input_name_index_.find("m47_head_mode");
    if (head_mode != input_name_index_.end()) {
        if (head_mode->second >= input_tensors_.size()) {
            return Status::INVALID_ARGUMENT;
        }
        const auto& input = input_tensors_[head_mode->second];
        if (!input || input->GetTensorDesc().dataType != DataType::INT32 || input->GetSize() != sizeof(int32_t) ||
            !input->GetData() || output_tensors_.size() != 51) {
            return Status::INVALID_ARGUMENT;
        }
        const auto& token = output_tensors_[49];
        const auto& valid = output_tensors_[50];
        if (!token || !valid || token->GetTensorDesc().dataType != DataType::INT32 ||
            valid->GetTensorDesc().dataType != DataType::INT32 || token->GetSize() != 8 * sizeof(int32_t) ||
            valid->GetSize() != sizeof(int32_t) || !token->GetData() || !valid->GetData()) {
            return Status::INVALID_ARGUMENT;
        }
        *static_cast<int32_t*>(input->GetData()) = enabled ? 1 : 0;
    }
    return Status::SUCCESS;
}

Status ModelExecutor::ApplyRotaryPositions(const ForwardOptions& opts)
{
    if (opts.rotary_positions == nullptr && opts.position_offsets == nullptr) {
        return Status::SUCCESS;
    }
    const auto it = input_name_index_.find("position_ids");
    if (it == input_name_index_.end() || it->second >= input_tensors_.size()) {
        return Status::INVALID_ARGUMENT;
    }
    const auto& tensor = input_tensors_[it->second];
    if (!tensor || tensor->GetTensorDesc().dataType != DataType::INT32) {
        return Status::INVALID_ARGUMENT;
    }
    auto* positions = static_cast<std::int32_t*>(tensor->GetData());
    const auto count = opts.rotary_positions ? opts.chunk_len : opts.slots.size();
    if (!positions || count > tensor->GetSize() / sizeof(*positions)) {
        return Status::INVALID_ARGUMENT;
    }
    if (opts.rotary_positions != nullptr) {
        if (count != 0 &&
            memcpy_s(positions, tensor->GetSize(), opts.rotary_positions, count * sizeof(*positions)) != EOK) {
            return Status::FAILURE;
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            const auto value = static_cast<std::int64_t>(positions[i]) + opts.position_offsets[i];
            if (value < 0 || value > std::numeric_limits<std::int32_t>::max()) {
                return Status::INVALID_ARGUMENT;
            }
            positions[i] = static_cast<std::int32_t>(value);
        }
    }
    return Status::SUCCESS;
}

Status ModelExecutor::AssembleForwardInputs(const ForwardOptions& opts, bool isPrefill)
{
    if (!isPrefill) {
        return assembler_->AssembleDecode(opts.slots, input_tensors_, input_name_index_);
    }
    if (opts.slots.size() != 1) {
        CANN_LLM_LOGW("executor.forward: prefill chunk requires exactly 1 slot");
        return Status::INVALID_ARGUMENT;
    }
    return assembler_->AssemblePrefill(opts.slots[0], opts.chunk_len, input_tensors_, input_name_index_);
}

Status ModelExecutor::ForwardImpl(const ForwardOptions& opts, bool isPrefill)
{
    if (!static_cast<bool>(*this)) {
        CANN_LLM_LOGW("executor.forward: executor not ready (model not loaded or pool/assembler missing)");
        return Status::FAILURE; // A2:未加载返 FAILURE(非 INVALID_STATE)— bbit 契约只认 SUCCESS/FAILURE
    }
    if (opts.slots.empty()) {
        CANN_LLM_LOGW("executor.forward: empty slots");
        return Status::INVALID_ARGUMENT;
    }
    if (output_tensors_.empty()) {
        CANN_LLM_LOGW("executor.forward: no output tensors (not loaded?)");
        return Status::INVALID_STATE;
    }

    std::lock_guard<std::mutex> lk(forward_mutex_);

    if (const auto status = AssembleForwardInputs(opts, isPrefill); !status.ok()) {
        return status;
    }

    if (const auto status = ConfigureGuardedGreedy(opts.guarded_greedy); !status.ok()) {
        return status;
    }
    if (const auto status = ApplyRotaryPositions(opts); !status.ok()) {
        return status;
    }
    if (dfx_) {
        static_cast<void>(dfx_->OnForwardStart(input_tensors_, opts.slots, opts.dump));
    }
    LogForwardTensors("inputs", "input", input_tensors_);
    LogForwardTensors("outputs", "output", output_tensors_);
    // 推理前后 dump 输入/输出工位（CANN_LM_DEBUG_DUMP_TENSORS 开关，env 未设
    // 零行为变化；KV 工位需额外开 CANN_LM_DEBUG_DUMP_KV）。放在 Run 前/后：
    // 前 = 送进模型的输入（assembler 已填完），后 = 模型吐出的结果。轮次：每次
    // Forward 自增（未开 dump 不递增）；同一轮 in/out dump 同号，便于逐轮精度
    // 对比成套比对 dump_prefill_in_{r}_x.bin ↔ dump_prefill_out_{r}_y.bin。
    const char* dump_mode = isPrefill ? "prefill" : "decode";
    const std::size_t dump_round = NextDumpRound();
    DebugDumpTensors(input_tensors_, "in", dump_mode, dump_round, pool_);

    auto be_st = model_manager_->Run(input_tensors_, output_tensors_);

    DebugDumpTensors(output_tensors_, "out", dump_mode, dump_round, pool_);
    if (dfx_) {
        static_cast<void>(dfx_->OnForwardEnd(output_tensors_.empty() ? nullptr : output_tensors_[0], 0.0));
    }
    Status mapped = map_backend_status(be_st);
    if (!mapped.ok()) {
        CANN_LLM_LOGE("executor.forward: backend Run failed (st=%d)", static_cast<int>(be_st));
    }
    return mapped;
}

// ── ForwardRaw：精度验证通道 ─────────────────────────────────────────────────
// 跳过 InputAssembler，直接用 input_tensors_ 调 model_manager->Run()。golden 二进制文件
// 直接灌入输入工位后前向（调用方须自行填充全部输入工位），供 golden_verify 用。
Status ModelExecutor::ForwardRaw()
{
    if (!static_cast<bool>(*this)) {
        CANN_LLM_LOGW("executor.forward_raw: executor not ready (model not loaded or pool/assembler missing)");
        return Status::FAILURE;
    }
    if (output_tensors_.empty()) {
        CANN_LLM_LOGW("executor.forward_raw: no output tensors (not loaded?)");
        return Status::INVALID_STATE;
    }

    std::lock_guard<std::mutex> lk(forward_mutex_);

    // dump 输入工位（与 Forward 同口径，便于比对）
    const char* dump_mode = "raw";
    const std::size_t dump_round = NextDumpRound();
    DebugDumpTensors(input_tensors_, "in", dump_mode, dump_round, pool_);

    auto be_st = model_manager_->Run(input_tensors_, output_tensors_);

    DebugDumpTensors(output_tensors_, "out", dump_mode, dump_round, pool_);
    Status mapped = map_backend_status(be_st);
    if (!mapped.ok()) {
        CANN_LLM_LOGE("executor.forward_raw: backend Run failed (st=%d)", static_cast<int>(be_st));
    }
    return mapped;
}

std::size_t ModelExecutor::NextDumpRound()
{
    // 仅 dump 开启时递增（未开开关零行为变化）；调用点在 forward_mutex_
    // 持有区内，无并发。
    if (!DebugDumpEnabled()) {
        return dump_round_;
    }
    ++dump_round_;
    return dump_round_ - 1;
}

Status ModelExecutor::GuardedGreedyToken(int32_t* token) const
{
    if (!token) {
        return Status::INVALID_ARGUMENT;
    }
    *token = -1;
    if (input_name_index_.find("m47_head_mode") == input_name_index_.end()) {
        return Status::SUCCESS;
    }
    if (output_tensors_.size() != 51 || !output_tensors_[49] || !output_tensors_[50]) {
        return Status::INVALID_STATE;
    }
    const auto* result = static_cast<const int32_t*>(output_tensors_[49]->GetData());
    const auto* valid = static_cast<const int32_t*>(output_tensors_[50]->GetData());
    if (!result || !valid) {
        return Status::INVALID_STATE;
    }
    if (*valid == 0) {
        return Status::SUCCESS;
    }
    if (*valid != 1 || result[0] < 0 || result[0] >= 248094) {
        return Status::FAILURE;
    }
    *token = result[0];
    return Status::SUCCESS;
}

std::shared_ptr<ITensorBuffer> ModelExecutor::Logits() const
{
    if (output_tensors_.empty()) {
        return nullptr;
    }
    return logits_index_ < output_tensors_.size() ? output_tensors_[logits_index_] : output_tensors_[0];
}

std::shared_ptr<KvCachePool> ModelExecutor::Pool() const noexcept { return pool_; }

std::shared_ptr<LinearStatePool> ModelExecutor::StatePool() const noexcept { return state_pool_; }

const std::vector<std::shared_ptr<ITensorBuffer>>& ModelExecutor::InputTensors() const noexcept
{
    return input_tensors_;
}

const std::vector<std::shared_ptr<ITensorBuffer>>& ModelExecutor::OutputTensors() const noexcept
{
    return output_tensors_;
}

const std::unordered_map<std::string, std::size_t>& ModelExecutor::InputNameIndex() const noexcept
{
    return input_name_index_;
}

std::size_t ModelExecutor::InputTensorCount() const noexcept { return input_tensors_.size(); }
std::size_t ModelExecutor::OutputTensorCount() const noexcept { return output_tensors_.size(); }

ModelExecutor::operator bool() const noexcept
{
    return static_cast<bool>(model_manager_) && static_cast<bool>(pool_) && static_cast<bool>(assembler_);
}
// 注：pool_ 检查保留——host/stub 未 Load（model_manager_ 空）报 FAILURE 照旧；SetContext
// 后 pool_ 非空；DestroyContext(活动) 后 DetachKvPool 置空 pool_ → Forward
// 走"not ready"FAILURE（恰为 S6 后无活动态的正确门禁，bbit 契约兼容：bbit
// 形态 host 未 Load，model_manager_ 空先短路，不受影响）。

ModelExecutor::~ModelExecutor()
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    ReleaseLocked(model_manager_);
}

ModelExecutor::ModelExecutor(ModelExecutor&& other) noexcept
{
    std::lock_guard<std::mutex> lk(other.lifecycle_mutex_);
    model_manager_ = std::move(other.model_manager_);
    pool_ = std::move(other.pool_);
    state_pool_ = std::move(other.state_pool_);
    assembler_ = std::move(other.assembler_);
    dfx_ = std::move(other.dfx_);
    config_ = other.config_;
    input_tensors_ = std::move(other.input_tensors_);
    output_tensors_ = std::move(other.output_tensors_);
    input_name_index_ = std::move(other.input_name_index_);
    kv_input_slots_ = std::move(other.kv_input_slots_);
    kv_output_slots_ = std::move(other.kv_output_slots_);
    kv_slot_descs_ = std::move(other.kv_slot_descs_);
    logits_index_ = other.logits_index_;
    model_id_ = other.model_id_;
    dump_round_ = other.dump_round_;
    other.logits_index_ = 0;
    other.model_id_ = 0;
    other.dump_round_ = 0;
}

ModelExecutor& ModelExecutor::operator=(ModelExecutor&& other) noexcept
{
    if (this != &other) {
        std::lock_guard<std::mutex> lk1(lifecycle_mutex_);
        std::lock_guard<std::mutex> lk2(other.lifecycle_mutex_);
        ReleaseLocked(model_manager_);
        model_manager_ = std::move(other.model_manager_);
        pool_ = std::move(other.pool_);
        state_pool_ = std::move(other.state_pool_);
        assembler_ = std::move(other.assembler_);
        dfx_ = std::move(other.dfx_);
        config_ = other.config_;
        input_tensors_ = std::move(other.input_tensors_);
        output_tensors_ = std::move(other.output_tensors_);
        input_name_index_ = std::move(other.input_name_index_);
        kv_input_slots_ = std::move(other.kv_input_slots_);
        kv_output_slots_ = std::move(other.kv_output_slots_);
        kv_slot_descs_ = std::move(other.kv_slot_descs_);
        logits_index_ = other.logits_index_;
        model_id_ = other.model_id_;
        dump_round_ = other.dump_round_;
        other.logits_index_ = 0;
        other.model_id_ = 0;
        other.dump_round_ = 0;
    }
    return *this;
}

int ParseKvInputLayer(const std::string& name, bool* is_value)
{
    *is_value = false;
    const std::array<std::pair<const char*, bool>, 2> prefixes{std::pair{PAST_KEY_PREFIX, false},
                                                               std::pair{PAST_VALUE_PREFIX, true}};
    for (const auto& [prefix, val] : prefixes) {
        const std::size_t n = std::strlen(prefix);
        if (name.compare(0, n, prefix) != 0) {
            continue;
        }
        *is_value = val;
        const std::string suffix = name.substr(n);
        if (suffix.empty() ||
            !std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            return -2; // 前缀命中但层数后缀非纯数字
        }
        return std::atoi(suffix.c_str());
    }
    const std::size_t n = std::strlen(PAST_KEY_VALUES_PREFIX);
    if (name.compare(0, n, PAST_KEY_VALUES_PREFIX) == 0) {
        const std::string suffix = name.substr(n);
        const std::size_t sep = suffix.rfind('_');
        if (sep == std::string::npos || sep == 0) {
            return -2; // 后缀缺 <层>_<0|1> 双段结构
        }
        const std::string layer = suffix.substr(0, sep);
        const std::string kv = suffix.substr(sep + 1);
        if (!std::all_of(layer.begin(), layer.end(), [](unsigned char c) { return std::isdigit(c) != 0; }) ||
            (kv != "0" && kv != "1")) {
            return -2; // 层号非纯数字 / k-v 末位非 0|1
        }
        *is_value = (kv == "1");
        return std::atoi(layer.c_str());
    }
    return -1;
}

int ParseStateInputLayer(const std::string& name, int* kind)
{
    const std::array<std::pair<const char*, int>, 2> prefixes{std::pair{CONV_STATE_IN_PREFIX, 0},
                                                              std::pair{R_STATE_IN_PREFIX, 1}};
    for (const auto& [prefix, k] : prefixes) {
        const std::size_t n = std::strlen(prefix);
        if (name.compare(0, n, prefix) != 0) {
            continue;
        }
        *kind = k;
        const std::string suffix = name.substr(n);
        if (suffix.empty() ||
            !std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            return -2; // 前缀命中但层数后缀非纯数字
        }
        return std::atoi(suffix.c_str());
    }
    return -1;
}

bool SlidingHeadDimComboValid(int sliding_window, int sw_head_dim, const std::vector<int>& prefill_len) noexcept
{
    if (sw_head_dim < 0 || sliding_window < 0) {
        return false;
    }
    if (sw_head_dim == 0) {
        return true; // 旧契：无组合约束
    }
    if (sliding_window <= 0) {
        return false;
    }
    if (prefill_len.empty()) {
        return false;
    }
    for (const int p : prefill_len) {
        if (p <= 0) {
            return false;
        }
    }
    return true;
}

} // namespace cann_local_lm::engine
