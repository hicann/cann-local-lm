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
#include "pipeline/megakernel_verify_runner.h"
#include "core/component/text_embedding/modality_rows.h"
#include "securec.h"
#include "core/component/text_embedding/text_embedding.h" // 问题 1 方案 b：embed 工位名/别名解析（kEmbedSlotName 等）
#include "core/tensor_manager.h"
#include "infra/env_utils.h"
#include "infra/log.h"
#include "utils/data_type_utils.h"
#include "utils/debug_tensor_dump.h" // 推理前后 dump 工位（env 开关默认关）
#include "utils/perf_timer.h"        // NowUs/UsToMs：加载/推理耗时观测（perf.* 协议见其头注释）

#include "model/built_model.h" // hiai::IBuiltModel + CreateBuiltModel

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <future>
#include <map>
#include <utility>

namespace cann_local_lm::engine {

namespace {

constexpr char GUARDED_MODE_INPUT_CANONICAL[] = "guarded_greedy_mode";
constexpr char GUARDED_MODE_INPUT_HEAD[] = "guarded_head_mode";
constexpr char GUARDED_MODE_INPUT_LEGACY[] = "m47_head_mode";
constexpr char GUARDED_TOKEN_OUTPUT_NAME[] = "guarded_greedy_token";
constexpr char GUARDED_VALID_OUTPUT_NAME[] = "guarded_greedy_valid";
constexpr char GUARDED_TOKEN_OUTPUT_LEGACY[] = "m47_screened_token";
constexpr char GUARDED_VALID_OUTPUT_LEGACY[] = "m47_screened_status";
constexpr std::size_t GUARDED_TOKEN_TENSOR_INTS = 8;

struct GuardedIndices {
    std::size_t mode = SIZE_MAX;
    std::size_t token = SIZE_MAX;
    std::size_t valid = SIZE_MAX;
};

GuardedIndices ResolveGuardedIndices(const std::unordered_map<std::string, std::size_t>& input_name_index,
                                     const std::vector<hiai::NDTensorDesc>& output_descs,
                                     const std::vector<std::shared_ptr<ITensorBuffer>>& output_tensors)
{
    GuardedIndices out;
    for (const char* name : {GUARDED_MODE_INPUT_CANONICAL, GUARDED_MODE_INPUT_HEAD, GUARDED_MODE_INPUT_LEGACY}) {
        if (const auto it = input_name_index.find(name); it != input_name_index.end()) {
            out.mode = it->second;
            break;
        }
    }
    if (out.mode == SIZE_MAX) {
        return out;
    }
    for (std::size_t i = 0; i < output_descs.size(); ++i) {
        const auto& name = output_descs[i].tensorName;
        if (name == GUARDED_TOKEN_OUTPUT_NAME || name == GUARDED_TOKEN_OUTPUT_LEGACY) {
            out.token = i;
        } else if (name == GUARDED_VALID_OUTPUT_NAME || name == GUARDED_VALID_OUTPUT_LEGACY) {
            out.valid = i;
        }
    }
    if ((out.token == SIZE_MAX || out.valid == SIZE_MAX) && output_tensors.size() >= 2) {
        const std::size_t cand_tok = output_tensors.size() - 2;
        const std::size_t cand_val = output_tensors.size() - 1;
        const auto& tok = output_tensors[cand_tok];
        const auto& val = output_tensors[cand_val];
        if (tok && val && tok->GetTensorDesc().dataType == DataType::INT32 &&
            val->GetTensorDesc().dataType == DataType::INT32 && tok->GetSize() >= sizeof(int32_t) &&
            tok->GetSize() <= GUARDED_TOKEN_TENSOR_INTS * sizeof(int32_t) && val->GetSize() >= sizeof(int32_t) &&
            val->GetSize() <= GUARDED_TOKEN_TENSOR_INTS * sizeof(int32_t)) {
            out.token = cand_tok;
            out.valid = cand_val;
        }
    }
    return out;
}

bool IsHiddenOrResidualWidth(int32_t width, int hidden_size, int vocab_size, int vocab_align_size) noexcept
{
    if (width <= 0 || hidden_size <= 0) {
        return false;
    }
    if ((vocab_size > 0 && width == vocab_size) || (vocab_align_size > 0 && width == vocab_align_size)) {
        return false;
    }
    return width >= hidden_size && (width % hidden_size == 0) && (width / hidden_size) <= 8;
}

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
        default:
            return "unknown";
    }
}

/// 打印 NDTensorDesc 列表（每个 desc 一行，格式统一）
std::string ShapeString(const std::vector<int32_t>& dims)
{
    std::string s = "[";
    for (std::size_t d = 0; d < dims.size(); ++d) {
        if (d != 0) {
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

#ifndef CANN_LM_USE_CANN_ACL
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

#endif

std::vector<int32_t> SqueezeDims(const std::vector<int32_t>& dims)
{
    std::vector<int32_t> sq;
    sq.reserve(dims.size());
    for (int32_t v : dims) {
        if (v != 1) {
            sq.push_back(v);
        }
    }
    return sq;
}

LinearStatePool::StateKind StateKindFromCode(int state_kind) noexcept
{
    switch (state_kind) {
        case 1:
            return LinearStatePool::StateKind::R;
        case 2:
            return LinearStatePool::StateKind::QsaScale;
        case 3:
            return LinearStatePool::StateKind::QsaIndex;
        case 4:
            return LinearStatePool::StateKind::QsaTail;
        default:
            return LinearStatePool::StateKind::Conv;
    }
}

#ifndef CANN_LM_USE_CANN_ACL
bool IsStatefulOrPleOutput(const std::vector<TensorDesc>& in_descs, const TensorDesc& last)
{
    bool dummy_v = false;
    if (ParseKvDeltaOutputLayer(last.tensorName, &dummy_v) >= 0 || ParseLogitsShardIndex(last.tensorName) >= 0 ||
        last.tensorName.compare(0, 4, "tap_") == 0) {
        return true;
    }
    for (const auto& d : in_descs) {
        const bool ple_match = d.tensorName == "ple_history" && last.dataType == d.dataType && !last.dims.empty() &&
                               !d.dims.empty() && last.dims.back() == d.dims.back();
        const bool state_match = IsInPlaceUpdateSlotName(d.tensorName) && last.dims == d.dims &&
                                 last.dataType == d.dataType;
        if (ple_match || state_match) {
            return true;
        }
    }
    return false;
}

bool ShouldTruncateLastOutput(const std::vector<TensorDesc>& in_descs, const std::vector<TensorDesc>& out_descs,
                              const ShapeCorrectionParams& correction, bool verify_mode)
{
    if (verify_mode || out_descs.size() <= 1) {
        return false;
    }
    const auto& last = out_descs.back();
    if (last.dims.size() <= 2) {
        return false;
    }
    const bool is_vocab = correction.vocab_align_size > 0 && last.dims.back() == correction.vocab_align_size;
    const bool is_hidden = IsHiddenOrResidualWidth(last.dims.back(), correction.hidden_size, 0,
                                                   correction.vocab_align_size);
    const bool is_verify_3d = last.dims.size() == 3 &&
                              (last.dims[0] == correction.seq_len || last.dims[0] == correction.seq_len + 1);
    const bool is_verify_4d = last.dims.size() == 4 && last.dims[0] == correction.seq_len;
    return !is_vocab && !is_hidden && !is_verify_3d && !is_verify_4d && !IsStatefulOrPleOutput(in_descs, last);
}

void CorrectOutputShapes(const std::vector<TensorDesc>& in_descs, std::vector<TensorDesc>& out_descs,
                         const ShapeCorrectionParams& correction, bool verify_mode = false)
{
    for (auto& d : out_descs) {
        if (correction.vocab_align_size > 0 && d.dims.size() == 4 && d.dims[3] == correction.vocab_align_size) {
            std::vector<int32_t> old_dims = d.dims;
            const int32_t out_rows = (verify_mode && d.dims[2] > 0) ? d.dims[2] : ((d.dims[2] > 1) ? d.dims[2] : 1);
            d.dims = {correction.batch_size, out_rows, correction.vocab_align_size};
            CANN_LLM_LOGD("loader.load.correct_output: logits shape %s → %s", ShapeString(old_dims).c_str(),
                          ShapeString(d.dims).c_str());
        }
    }
    if (ShouldTruncateLastOutput(in_descs, out_descs, correction, verify_mode)) {
        auto& last = out_descs.back();
        std::vector<int32_t> old_dims = last.dims;
        last.dims = {last.dims[0], last.dims[1]};
        CANN_LLM_LOGD("loader.load.correct_output: last output shape %s → %s", ShapeString(old_dims).c_str(),
                      ShapeString(last.dims).c_str());
    }
}

void CorrectTensorDescs(std::vector<hiai::NDTensorDesc>& in_descs, std::vector<hiai::NDTensorDesc>& out_descs,
                        const ShapeCorrectionParams& correction, bool verify_mode = false)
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
    CorrectOutputShapes(in_descs, out_descs, correction, verify_mode);
}
#endif

struct KvDeltaMaskRange {
    std::size_t mask_rows = 0;
    std::size_t first = 0;
    std::size_t kv_max = 0;
    std::size_t abs_start_before = 0;
};

template <typename T>
void FillKvDeltaPrefillMask(T* base, const KvDeltaMaskRange& range, T attend_val, T block_val, const KvCachePool& pool)
{
    auto fill_span = [](T* dst, std::size_t count, T val) {
        if (count == 0) {
            return;
        }
        if constexpr (sizeof(T) == 1) {
            static_cast<void>(memset_s(dst, count, static_cast<int>(val), count));
        } else {
            std::fill(dst, dst + count, val);
        }
    };
    if (range.first > 0) {
        fill_span(base, range.first * range.kv_max, block_val);
    }
    for (std::size_t r = range.first; r < range.mask_rows; ++r) {
        const std::size_t q = range.abs_start_before + (r - range.first);
        T* row = base + r * range.kv_max;
        if (q >= range.kv_max - 1) {
            fill_span(row, range.kv_max, attend_val);
        } else if (pool.MapSlot(0) == 0 && pool.MapSlot(q) == q) {
            fill_span(row, q + 1, attend_val);
            fill_span(row + q + 1, range.kv_max - q - 1, block_val);
        } else {
            fill_span(row, range.kv_max, block_val);
            for (std::size_t j = 0; j <= q; ++j) {
                row[pool.MapSlot(j)] = attend_val;
            }
        }
    }
}

#if defined(__aarch64__)
std::size_t ReadCacheLineSize() noexcept
{
    std::uint64_t ctr = 0;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    const std::size_t dmin_log2 = static_cast<std::size_t>((ctr >> 16) & 0xFU);
    return dmin_log2 < 16 ? (static_cast<std::size_t>(4) << dmin_log2) : 64;
}

void CleanCpuCacheRange(const void* ptr, std::size_t bytes, std::size_t line_size) noexcept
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
    native_resident_kv_.clear();
    kv_delta_resident_ = false;
    pool_.reset();
    return Status::SUCCESS;
}

Status ModelExecutor::ReplaceInputTensor(std::size_t index, std::shared_ptr<ITensorBuffer> tensor)
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    if (index >= input_tensors_.size()) {
        return Status::INVALID_ARGUMENT;
    }
    input_tensors_[index] = std::move(tensor);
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
    if (mega_verify_ != nullptr) {
        pool_ = new_pool;
        return mega_verify_->RebindKvPool(std::move(new_pool));
    }
    // 未 Load / 非 KV 型图：无 KV 工位可换绑——Attach 口径即可（无 tensor 面）。
    if (kv_input_slots_.empty() && kv_output_slots_.empty()) {
        native_resident_kv_.clear();
        kv_delta_resident_ = false;
        persistent_nop_synced_ = false;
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
    native_resident_kv_.clear();
    kv_delta_resident_ = false;
    persistent_nop_synced_ = false;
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

namespace {

void ApplyEnvPerfMode(ModelInitOptions& init_opts)
{
    const char* perf_env = std::getenv("CANN_LM_PERF_MODE");
    if (!perf_env || perf_env[0] == '\0') {
        return;
    }
    switch (std::atoi(perf_env)) {
        case 0:
            init_opts.perfMode = hiai::PerfMode::UNSET;
            break;
        case 1:
            init_opts.perfMode = hiai::PerfMode::LOW;
            break;
        case 2:
            init_opts.perfMode = hiai::PerfMode::MIDDLE;
            break;
        case 3:
            init_opts.perfMode = hiai::PerfMode::HIGH;
            break;
        case 4:
            init_opts.perfMode = hiai::PerfMode::EXTREME_HIGH;
            break;
        case 103:
            init_opts.perfMode = hiai::PerfMode::HIGH_COMPUTE_UNIT;
            break;
        default:
            break;
    }
}

void ApplyEnvBandAndReuseMode(ModelInitOptions& init_opts)
{
    if (const char* band_env = std::getenv("CANN_LM_BAND_MODE"); band_env && band_env[0] != '\0') {
        switch (std::atoi(band_env)) {
            case 0:
                init_opts.bandMode = hiai::PerfMode::UNSET;
                break;
            case 1:
                init_opts.bandMode = hiai::PerfMode::LOW;
                break;
            case 2:
                init_opts.bandMode = hiai::PerfMode::MIDDLE;
                break;
            case 3:
                init_opts.bandMode = hiai::PerfMode::HIGH;
                break;
            default:
                break;
        }
    }
    if (const char* reuse_env = std::getenv("CANN_LM_MEMREUSE"); reuse_env && reuse_env[0] != '\0') {
        if (std::strcmp(reuse_env, "low") == 0) {
            init_opts.deviceMemoryReusePlan = hiai::DeviceMemoryReusePlan::LOW;
        } else if (std::strcmp(reuse_env, "high") == 0) {
            init_opts.deviceMemoryReusePlan = hiai::DeviceMemoryReusePlan::HIGH;
        } else if (std::strcmp(reuse_env, "off") == 0 || std::strcmp(reuse_env, "0") == 0 ||
                   std::strcmp(reuse_env, "none") == 0) {
            init_opts.deviceMemoryReusePlan = hiai::DeviceMemoryReusePlan::UNSET;
        }
    }
}

void ApplyEnvInitOptions(ModelInitOptions& init_opts)
{
    ApplyEnvPerfMode(init_opts);
    ApplyEnvBandAndReuseMode(init_opts);
}

#ifndef CANN_LM_USE_CANN_ACL
void NormalizeStaticMLogitsDesc(std::vector<TensorDesc>& out_descs, const ModelConfig& config)
{
    if (config.graph_execution.profiles.count(config.graph_role) != 0) {
        return;
    }
    if (ResolveInputAssembly(config.graph_execution, config.graph_role) != "static_m_native_kv" || out_descs.empty() ||
        config.vocab_size <= 0 || config.vocab_size > INT32_MAX) {
        return;
    }
    auto& logits = out_descs.front();
    std::size_t elements = 1;
    bool valid = !logits.dims.empty();
    for (auto dim : logits.dims) {
        if (dim <= 0 || elements > static_cast<std::size_t>(config.vocab_size) / static_cast<std::size_t>(dim)) {
            valid = false;
            break;
        }
        elements *= static_cast<std::size_t>(dim);
    }
    if (valid && elements == static_cast<std::size_t>(config.vocab_size) &&
        logits.dims.back() != static_cast<int32_t>(config.vocab_size)) {
        logits.dims = {1, 1, static_cast<int32_t>(config.vocab_size)};
    }
}
#endif

} // namespace

Status ModelExecutor::InitializeGraph(const ArtifactSource& omc, const std::string& weight, const ModelConfig& config,
                                      const LoadOptions& opts, std::shared_ptr<IBuiltModel>& built)
{
    model_manager_ = hiai::CreateModelManager();
    if (!model_manager_) {
        CANN_LLM_LOGE("loader.load.model_manager: CreateModelManager returned null");
        return Status::FAILURE;
    }

    const auto restoreStatus = RestoreGraph(omc, built);
    if (!restoreStatus.ok()) {
        return restoreStatus;
    }
    const bool kv_delta_mode = HasKvDeltaProfile(config.graph_execution);
    ModelInitOptions init_opts;
#ifdef CANN_LM_USE_CANN_ACL
    init_opts.weightDir = weight;
#endif
    init_opts.perfMode = hiai::PerfMode::EXTREME_HIGH;
    init_opts.bandMode = hiai::PerfMode::UNSET;
    const bool prefer_high_reuse = kv_delta_mode || opts.share_weights_model_id != 0 || opts.defer_weights;
    init_opts.deviceMemoryReusePlan = prefer_high_reuse ? hiai::DeviceMemoryReusePlan::HIGH :
                                                          hiai::DeviceMemoryReusePlan::UNSET;
    ApplyEnvInitOptions(init_opts);
    init_opts.shareWeightsModelId = opts.share_weights_model_id;
    init_opts.enableAsyncRun = opts.enable_async;
    if (opts.share_weights_model_id != 0) {
        CANN_LLM_LOGI("loader.load.share_weights: binding to source model %u (weight=%s)", opts.share_weights_model_id,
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
    const LinearStatePool::StateKind kind = StateKindFromCode(state_kind);
    // Ensure：无则按图 desc 惰性创建（创建即整体清零），有则校验双图
    // dims/dtype 一致（失配 INVALID_ARGUMENT）
    Status es = state_pool_->EnsureStateTensor(state_layer, kind, d);
    if (!es.ok()) {
        ReleaseLocked(model_manager_);
        return es;
    }
    std::shared_ptr<ITensorBuffer> t;
    if (state_kind == 0) {
        t = state_pool_->ConvTensor(state_layer);
    } else if (state_kind == 1) {
        t = state_pool_->RTensor(state_layer);
    } else {
        t = state_pool_->QsaTensor(state_layer, kind);
    }
    if (!t) { // 防御（Ensure 成功 ⇒ tensor 就绪）
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    input_tensors_.push_back(t);
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterSpecialStateInput(const TensorDesc& d, SlotCounts& counts, bool& handled)
{
    if (!state_pool_) {
        return Status::SUCCESS;
    }
    if (d.tensorName == "ple_history") {
        handled = true;
        const Status es = state_pool_->EnsurePleHistoryTensor(d);
        if (!es.ok()) {
            ReleaseLocked(model_manager_);
            return es;
        }
        auto t = state_pool_->PleHistoryTensor();
        if (!t) {
            ReleaseLocked(model_manager_);
            return Status::FAILURE;
        }
        input_tensors_.push_back(t);
        return Status::SUCCESS;
    }
    if (IsExtraPersistentStateInputName(d.tensorName)) {
        handled = true;
        const Status es = state_pool_->EnsureNamedStateTensor(d.tensorName, d);
        if (!es.ok()) {
            ReleaseLocked(model_manager_);
            return es;
        }
        auto t = state_pool_->NamedStateTensor(d.tensorName);
        if (!t) {
            ReleaseLocked(model_manager_);
            return Status::FAILURE;
        }
        input_tensors_.push_back(t);
        ++counts.extra_state;
        return Status::SUCCESS;
    }
    return Status::SUCCESS;
}

namespace {

std::size_t ComputeDescByteSize(const TensorDesc& d) noexcept
{
    const std::size_t elem = DataTypeElemSize(d.dataType);
    if (d.dims.empty() || elem == 0u) {
        return 0u;
    }
    std::size_t elems = 1u;
    for (int32_t dim : d.dims) {
        if (dim <= 0) {
            return 0u;
        }
        const auto udim = static_cast<std::size_t>(dim);
        if (elems > std::numeric_limits<std::size_t>::max() / udim) {
            return 0u;
        }
        elems *= udim;
    }
    return (elems > std::numeric_limits<std::size_t>::max() / elem) ? 0u : (elems * elem);
}

bool IsAliasableDraftBankName(const std::string& name) noexcept
{
    return name == "draft_key" || name == "draft_value" || name == "draft_scale" || name == "draft_index";
}

bool CanSubAliasPrefillInputName(const std::string& name) noexcept
{
    return name == "input_embed" || name == "embeddings" || name == "ple_embedding" || name == "rotary_cos_sin" ||
           name == "group_rotary_cos_sin";
}

bool IsEmbedSlotName(const std::string& name) noexcept { return name == "input_embed" || name == "embeddings"; }

std::shared_ptr<ITensorBuffer> LookupExternalBuffer(
    const std::string& name, const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& ext_map)
{
    if (const auto it = ext_map.find(name); it != ext_map.end() && it->second != nullptr) {
        return it->second;
    }
    if (IsEmbedSlotName(name)) {
        const char* alias = (name == "input_embed") ? "embeddings" : "input_embed";
        if (const auto it = ext_map.find(alias); it != ext_map.end() && it->second != nullptr) {
            return it->second;
        }
    }
    return nullptr;
}

bool SubAliasPrefillIoEnabled() noexcept
{
    const char* raw = std::getenv("CANN_LM_ENABLE_SUB_ALIAS_IO");
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

std::shared_ptr<ITensorBuffer> TryResolveExternalInput(
    const TensorDesc& d, const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_inputs)
{
    if (external_inputs == nullptr || external_inputs->empty()) {
        return nullptr;
    }
    const auto backing = LookupExternalBuffer(d.tensorName, *external_inputs);
    if (backing == nullptr) {
        return nullptr;
    }
    const auto& bd = backing->GetTensorDesc();
    if (bd.dataType != d.dataType) {
        return nullptr;
    }
    const std::size_t req_bytes = ComputeDescByteSize(d);
    if (req_bytes == 0u || backing->GetSize() < req_bytes) {
        return nullptr;
    }
    if (backing->GetSize() == req_bytes && (bd.dims == d.dims || SqueezeDims(bd.dims) == SqueezeDims(d.dims))) {
        return backing;
    }
    if (SubAliasPrefillIoEnabled() && CanSubAliasPrefillInputName(d.tensorName) && backing->GetSize() > req_bytes) {
        if (auto aliased = hiai::CreateAliasedNDTensorBuffer(d, backing, 0u); aliased != nullptr) {
            CANN_LLM_LOGI("loader.load.alias_io: aliased input '%s' (%zu B -> backing %zu B)", d.tensorName.c_str(),
                          req_bytes, backing->GetSize());
            return aliased;
        }
    }
    return nullptr;
}

std::shared_ptr<ITensorBuffer> FindExternalTargetHiddenBacking(
    const TensorDesc& d, const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_outputs)
{
    if (external_outputs == nullptr || external_outputs->empty()) {
        return nullptr;
    }
    if (!d.tensorName.empty()) {
        const auto it = external_outputs->find(d.tensorName);
        if (it != external_outputs->end() && it->second != nullptr) {
            return it->second;
        }
    }
    for (const char* key : {"target_hidden", "target_residual"}) {
        const auto it = external_outputs->find(key);
        if (it != external_outputs->end() && it->second != nullptr) {
            return it->second;
        }
    }
    return nullptr;
}

std::shared_ptr<ITensorBuffer> TryResolveExternalTargetHidden(
    const TensorDesc& d, const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_outputs)
{
    const auto backing = FindExternalTargetHiddenBacking(d, external_outputs);
    if (backing == nullptr || backing->GetTensorDesc().dataType != d.dataType) {
        return nullptr;
    }
    const std::size_t req_bytes = ComputeDescByteSize(d);
    if (req_bytes == 0u || backing->GetSize() < req_bytes) {
        return nullptr;
    }
    const auto& bd = backing->GetTensorDesc();
    if (backing->GetSize() == req_bytes && (bd.dims == d.dims || SqueezeDims(bd.dims) == SqueezeDims(d.dims))) {
        return backing;
    }
    if (SubAliasPrefillIoEnabled() && backing->GetSize() > req_bytes) {
        if (auto aliased = hiai::CreateAliasedNDTensorBuffer(d, backing, 0u); aliased != nullptr) {
            CANN_LLM_LOGI("loader.load.alias_io: aliased output TargetHidden (%zu B -> backing %zu B)", req_bytes,
                          backing->GetSize());
            return aliased;
        }
    }
    return nullptr;
}

bool IsDeferredMegaExternalInputName(const std::string& name) noexcept
{
    if (name == "kv_arena" || name == "kv_scale_arena" || name == "idx_arena" || name == "rope_table" ||
        name == "state" || name == "state_gm" || name == "cmd" || name == "cmd_gm") {
        return true;
    }
    if (name.size() == 2u && name[0] == 'w' && name[1] >= '0' && name[1] <= '9') {
        return true;
    }
    auto has_digit_suffix = [&name](const char* prefix) noexcept {
        const size_t plen = std::strlen(prefix);
        if (name.size() <= plen || name.compare(0u, plen, prefix) != 0) {
            return false;
        }
        for (size_t i = plen; i < name.size(); ++i) {
            if (name[i] < '0' || name[i] > '9') {
                return false;
            }
        }
        return true;
    };
    if (has_digit_suffix("k_") || has_digit_suffix("v_") || has_digit_suffix("k_cache_") ||
        has_digit_suffix("v_cache_") || has_digit_suffix("qsa_scale_") || has_digit_suffix("qsa_index_")) {
        return true;
    }
    const std::string kPrefix = "Qwen4MegaVerifyS4LocalLM_in_";
    if (name.rfind(kPrefix, 0u) == 0u) {
        const char* num = name.c_str() + kPrefix.size();
        char* end = nullptr;
        const unsigned long idx = std::strtoul(num, &end, 10);
        if (end != num && *end == '\0' && idx <= 45ul) {
            return true;
        }
    }
    return false;
}

} // namespace

Status ModelExecutor::CreatePlainInputTensor(const TensorDesc& d, bool zero_init, const LoadOptions& load_opts)
{
    if (hiai::IsWeightInput(d.tensorName)) {
        input_tensors_.push_back(nullptr);
        return Status::SUCCESS;
    }
    if (load_opts.defer_external_inputs) {
        if (load_opts.external_inputs != nullptr && !d.tensorName.empty()) {
            const auto it = load_opts.external_inputs->find(d.tensorName);
            if (it != load_opts.external_inputs->end() && it->second != nullptr) {
                input_tensors_.push_back(it->second);
                return Status::SUCCESS;
            }
        }
        if (IsDeferredMegaExternalInputName(d.tensorName)) {
            CANN_LLM_LOGI("loader.load.mega: defer external input '%s' (skip default ION alloc)", d.tensorName.c_str());
            input_tensors_.push_back(nullptr);
            return Status::SUCCESS;
        }
    }
    if (auto external = TryResolveExternalInput(d, load_opts.external_inputs); external != nullptr) {
        input_tensors_.push_back(std::move(external));
        return Status::SUCCESS;
    }
    std::shared_ptr<ITensorBuffer> t;
    const Status t_st = TensorManager::Instance().CreateTensor(d, static_cast<int>(model_id_), &t);
    if (!t_st.ok()) {
        CANN_LLM_LOGE("loader.load.create_tensor: input '%s' create failed (st=%d)", d.tensorName.c_str(), t_st.code);
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    if (zero_init && t != nullptr && t->GetData() != nullptr && t->GetSize() > 0u) {
        static_cast<void>(memset_s(t->GetData(), t->GetSize(), 0, t->GetSize()));
    }
    input_tensors_.push_back(std::move(t));
    return Status::SUCCESS;
}

namespace {

int LayerAt(const std::vector<int>& layers, int index)
{
    return index >= 0 && static_cast<size_t>(index) < layers.size() ? layers[index] : -2;
}

template <typename Counts>
void IncrementStateInputCount(int state_kind, Counts& counts) noexcept
{
    switch (state_kind) {
        case 0:
            ++counts.conv;
            break;
        case 1:
            ++counts.recurrent;
            break;
        case 2:
            ++counts.qsa_scale;
            break;
        case 3:
            ++counts.qsa_index;
            break;
        default:
            ++counts.qsa_tail;
            break;
    }
}

} // namespace

Status ModelExecutor::RegisterGraphInput(const TensorDesc& d, const ModelConfig& config, bool compact_layers,
                                         SlotCounts& counts, bool allow_standalone_kv, const LoadOptions& load_opts)
{
    bool is_value = false;
    int layer = ParseKvInputLayer(d.tensorName, &is_value);
    if (layer >= 0 && compact_layers && d.tensorName.find(PAST_KEY_VALUES_PREFIX) == 0) {
        layer = pool_ ? LayerAt(pool_->KvLayerIds(), layer) : -2;
    }
    if (layer == -2) {
        CANN_LLM_LOGE("loader.load.kv_input: malformed KV slot name '%s' "
                      "(expect past_key_in<layer> / past_key_values_<layer>_<0|1>)",
                      d.tensorName.c_str());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    if (layer >= 0 && !(allow_standalone_kv && pool_ == nullptr)) {
        if (auto status = RegisterKvInput(d, config, layer, is_value); !status.ok()) {
            return status;
        }
        ++counts.kv;
        return Status::SUCCESS;
    }
    // ── Qwen3.5 线性状态工位（§4.5-3）：conv_state_in_layer_<x> / rstate_in_layer_<x> ──
    int state_kind = -1;
    int state_layer = ParseStateInputLayer(d.tensorName, &state_kind);
    if (d.tensorName.find(DELTA_STATE_PREFIX) == 0) {
        state_layer = state_pool_ ? LayerAt(state_pool_->LinearLayerIds(), state_layer) : -2;
    }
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
        IncrementStateInputCount(state_kind, counts);
        return Status::SUCCESS;
    }
    bool handled = false;
    if (const Status st = RegisterSpecialStateInput(d, counts, handled); !st.ok() || handled) {
        return st;
    }
    return CreatePlainInputTensor(d, allow_standalone_kv && pool_ == nullptr && layer >= 0, load_opts);
}

Status ModelExecutor::RegisterGraphInputs(const std::vector<TensorDesc>& in_descs, const ModelConfig& config,
                                          SlotCounts& counts, bool allow_standalone_kv, const LoadOptions& load_opts)
{
    bool compact_layers = false;
    for (const auto& d : in_descs) {
        if (d.tensorName.find(DELTA_STATE_PREFIX) == 0) {
            compact_layers = true;
        } else if (d.tensorName.find(PAST_KEY_VALUES_PREFIX) == 0) {
            // An index outside the compact list identifies a graph with absolute KV layer numbers.
            bool is_value = false;
            if (pool_ && ParseKvInputLayer(d.tensorName, &is_value) >= pool_->NumKvLayers()) {
                compact_layers = false;
                break;
            }
        }
    }
    for (const auto& d : in_descs) {
        if (auto status = RegisterGraphInput(d, config, compact_layers, counts, allow_standalone_kv, load_opts);
            !status.ok()) {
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
    for (std::size_t i = 0; i < kv_slot_descs_.size(); ++i) {
        // Check both K and V slots so heterogeneous K (e.g. INT8 key_code) and V (FP16) both match.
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
    for (int layer : state_pool_->FullLayerIds()) {
        if (!shapes.qsa_scale) {
            if (auto t = state_pool_->QsaTensor(layer, LinearStatePool::StateKind::QsaScale)) {
                shapes.qsa_scale = &t->GetTensorDesc();
            }
        }
        if (!shapes.qsa_index) {
            if (auto t = state_pool_->QsaTensor(layer, LinearStatePool::StateKind::QsaIndex)) {
                shapes.qsa_index = &t->GetTensorDesc();
            }
        }
        if (!shapes.qsa_tail) {
            if (auto t = state_pool_->QsaTensor(layer, LinearStatePool::StateKind::QsaTail)) {
                shapes.qsa_tail = &t->GetTensorDesc();
            }
        }
        if (shapes.qsa_scale && shapes.qsa_index && shapes.qsa_tail) {
            break;
        }
    }
    if (auto t = state_pool_->PleHistoryTensor()) {
        shapes.ple_history = &t->GetTensorDesc();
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

namespace {

struct QsaOutputMatch {
    int idx = -1;
    LinearStatePool::StateKind kind = LinearStatePool::StateKind::QsaScale;
    bool hit = false;
    bool verify_tail_ckpt = false;
};

bool MatchesDescExact(const TensorDesc& d, const TensorDesc* ref, int count, int limit)
{
    return ref != nullptr && count < limit && d.dims == ref->dims && d.dataType == ref->dataType;
}

bool IsVerifyQsaTailShape(const TensorDesc& d, const TensorDesc* tail_ref)
{
    if (!tail_ref || d.dataType != tail_ref->dataType) {
        return false;
    }
    const auto ref_sq = SqueezeDims(tail_ref->dims);
    const auto out_sq = SqueezeDims(d.dims);
    return ref_sq.size() == 2 && out_sq.size() == 3 && out_sq[0] >= 5 && out_sq[0] <= 9 && out_sq[1] == ref_sq[0] &&
           out_sq[2] == ref_sq[1];
}

} // namespace

Status ModelExecutor::BindVerifyQsaTailOutput(const TensorDesc& d, bool& bound)
{
    std::shared_ptr<ITensorBuffer> t;
    const Status t_st = TensorManager::Instance().CreateTensor(d, static_cast<int>(model_id_), &t);
    if (!t_st.ok()) {
        CANN_LLM_LOGE("loader.load.create_tensor: qsa_tail_ckpt create failed (st=%d)", t_st.code);
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    verify_qsa_tail_outputs_.push_back(t);
    output_tensors_.push_back(t);
    bound = true;
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterQsaOutput(const TensorDesc& d, const StateShapes& shapes, const SlotCounts& inputs,
                                        SlotCounts& counts, bool& bound)
{
    QsaOutputMatch match;
    if (MatchesDescExact(d, shapes.qsa_scale, counts.qsa_scale, inputs.qsa_scale)) {
        match = {counts.qsa_scale, LinearStatePool::StateKind::QsaScale, true, false};
    } else if (MatchesDescExact(d, shapes.qsa_index, counts.qsa_index, inputs.qsa_index)) {
        match = {counts.qsa_index, LinearStatePool::StateKind::QsaIndex, true, false};
    } else if (MatchesDescExact(d, shapes.qsa_tail, counts.qsa_tail, inputs.qsa_tail)) {
        match = {counts.qsa_tail, LinearStatePool::StateKind::QsaTail, true, false};
    } else if (verify_mode_ && static_cast<int>(verify_qsa_tail_outputs_.size()) < inputs.qsa_tail &&
               IsVerifyQsaTailShape(d, shapes.qsa_tail)) {
        return BindVerifyQsaTailOutput(d, bound);
    }
    if (!match.hit) {
        return Status::SUCCESS;
    }
    const auto& ids = state_pool_->FullLayerIds();
    if (match.idx < 0 || match.idx >= static_cast<int>(ids.size())) {
        CANN_LLM_LOGE("loader.load.qsa_state_output: layer index out of range (idx=%d, full_layers=%zu)", match.idx,
                      ids.size());
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    const int layer = ids[static_cast<std::size_t>(match.idx)];
    auto t = state_pool_->QsaTensor(layer, match.kind);
    if (!t) {
        CANN_LLM_LOGE("loader.load.qsa_state_output: pool tensor missing (layer=%d)", layer);
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    output_tensors_.push_back(t);
    if (match.kind == LinearStatePool::StateKind::QsaScale) {
        ++counts.qsa_scale;
    } else if (match.kind == LinearStatePool::StateKind::QsaIndex) {
        ++counts.qsa_index;
    } else {
        ++counts.qsa_tail;
    }
    bound = true;
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterPleOutput(const TensorDesc& d, const StateShapes& shapes, int seq_len, bool& bound)
{
    if (!shapes.ple_history || d.dataType != shapes.ple_history->dataType) {
        return Status::SUCCESS;
    }
    const auto ple_ref_sq = SqueezeDims(shapes.ple_history->dims);
    const auto ple_out_sq = SqueezeDims(d.dims);
    const bool ple_match_2d = !ple_ref_sq.empty() && ple_out_sq == ple_ref_sq;
    const bool ple_match_3d = ple_out_sq.size() == 3 && ple_ref_sq.size() == 2 && ple_out_sq[0] >= 5 &&
                              ple_out_sq[0] <= 9 && ple_out_sq[1] == ple_ref_sq[0] && ple_out_sq[2] == ple_ref_sq[1];
    if (!ple_match_2d && !ple_match_3d) {
        return Status::SUCCESS;
    }
    TensorDesc d_out = d;
    d_out.tensorName = "ple_history_out";
    std::shared_ptr<ITensorBuffer> t;
    const Status t_st = TensorManager::Instance().CreateTensor(d_out, static_cast<int>(model_id_), &t);
    if (!t_st.ok()) {
        CANN_LLM_LOGE("loader.load.create_tensor: output 'ple_history_out' create failed (st=%d)", t_st.code);
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    ple_history_out_ = t;
    ple_history_slot_ = ple_match_3d ? (seq_len > 1 ? static_cast<std::size_t>(ple_out_sq[0] - 1) : 1u) : 0u;
    CANN_LLM_LOGI("loader.load.ple_out: matched %s slot=%zu bytes=%zu", ple_match_3d ? "3d" : "2d", ple_history_slot_,
                  t->GetSize());
    output_tensors_.push_back(t);
    bound = true;
    return Status::SUCCESS;
}

namespace {

bool MatchesKvDeltaShape(const TensorDesc& d, const TensorDesc& ref)
{
    return d.dataType == ref.dataType && d.dims.size() == 4u && ref.dims.size() == 4u && d.dims[0] == ref.dims[0] &&
           d.dims[1] == ref.dims[1] && d.dims[3] == ref.dims[3] && d.dims[2] > 0 && d.dims[2] < ref.dims[2];
}

int ResolveKvDeltaLayer(const TensorDesc& d, const std::vector<TensorDesc>& kv_descs,
                        const std::vector<std::array<std::size_t, 3>>& kv_in_slots, std::size_t bound_deltas,
                        bool* delta_is_v)
{
    const int named = ParseKvDeltaOutputLayer(d.tensorName, delta_is_v);
    if (named >= 0 || kv_descs.empty() || bound_deltas >= kv_descs.size() || !MatchesKvDeltaShape(d, kv_descs[0])) {
        return named;
    }
    *delta_is_v = (kv_in_slots[bound_deltas][2] != 0u);
    return static_cast<int>(kv_in_slots[bound_deltas][1]);
}

bool IsTargetHiddenOutput(const TensorDesc& d, const ModelConfig& config, int seq_len)
{
    if (d.dataType != DataType::FLOAT16) {
        return false;
    }
    const auto out_sq = SqueezeDims(d.dims);
    const bool name_match = d.tensorName.find("target_hidden") != std::string::npos ||
                            d.tensorName.find("target_residual") != std::string::npos;
    const bool width_match = !out_sq.empty() &&
                             IsHiddenOrResidualWidth(out_sq.back(), config.hidden_size,
                                                     static_cast<int>(config.vocab_size), config.vocab_align_size);
    const bool shape_match = (out_sq.size() == 2 && (seq_len <= 0 || out_sq[0] == seq_len)) ||
                             (seq_len == 1 && out_sq.size() == 1);
    return name_match || (shape_match && width_match);
}

} // namespace

Status ModelExecutor::RegisterAliasedDraftOutput(const OutputRegContext& ctx, const TensorDesc& d, bool& bound)
{
    if (!ctx.alias_external_outputs || ctx.in_descs == nullptr || ctx.used_draft_inputs == nullptr) {
        return Status::SUCCESS;
    }
    constexpr std::size_t kMinAliasDraftBytes = std::size_t{64} * std::size_t{1024};
    const auto out_sq = SqueezeDims(d.dims);
    const std::size_t n = std::min({ctx.in_descs->size(), input_tensors_.size(), ctx.used_draft_inputs->size()});
    for (std::size_t i = 0; i < n; ++i) {
        if ((*ctx.used_draft_inputs)[i] || !IsAliasableDraftBankName((*ctx.in_descs)[i].tensorName)) {
            continue;
        }
        const auto& in_t = input_tensors_[i];
        if (in_t == nullptr || in_t->GetSize() < kMinAliasDraftBytes) {
            continue;
        }
        const auto& bd = in_t->GetTensorDesc();
        if (bd.dataType == d.dataType && (bd.dims == d.dims || SqueezeDims(bd.dims) == out_sq)) {
            output_tensors_.push_back(in_t);
            (*ctx.used_draft_inputs)[i] = true;
            bound = true;
            return Status::SUCCESS;
        }
    }
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterPlainOutput(
    const TensorDesc& d, const ModelConfig& config, int seq_len, bool kv_om,
    const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_outputs)
{
    const bool is_target_hidden = target_hidden_index_ == SIZE_MAX && !output_tensors_.empty() &&
                                  IsTargetHiddenOutput(d, config, seq_len);
    std::shared_ptr<ITensorBuffer> t = is_target_hidden ? TryResolveExternalTargetHidden(d, external_outputs) : nullptr;
    if (t == nullptr) {
        const Status t_st = TensorManager::Instance().CreateTensor(d, static_cast<int>(model_id_), &t);
        if (!t_st.ok()) {
            CANN_LLM_LOGE("loader.load.create_tensor: output '%s' create failed (st=%d)", d.tensorName.c_str(),
                          t_st.code);
            ReleaseLocked(model_manager_);
            return Status::FAILURE;
        }
    }
    if (is_target_hidden) {
        target_hidden_index_ = output_tensors_.size();
    }
    output_tensors_.push_back(t);
    bool delta_is_v = false;
    const int delta_layer = kv_om ? ResolveKvDeltaLayer(d, kv_slot_descs_, kv_input_slots_,
                                                        kv_delta_output_slots_.size(), &delta_is_v) :
                                    -1;
    if (kv_om && delta_layer >= 0) {
        kv_delta_output_slots_.push_back(
            {output_tensors_.size() - 1, static_cast<std::size_t>(delta_layer), delta_is_v ? 1u : 0u});
    }
    return Status::SUCCESS;
}

Status ModelExecutor::TryBindSpecialOutput(const OutputRegContext& ctx, const TensorDesc& d, SlotCounts& counts,
                                           bool& bound)
{
    if (ctx.state_om && (ctx.shapes.conv != nullptr || ctx.shapes.recurrent != nullptr)) {
        if (const Status st = RegisterStateOutput(d, ctx.shapes, ctx.same_shape, counts, bound); !st.ok() || bound) {
            return st;
        }
    }
    if (ctx.qsa_state_om && state_pool_ != nullptr) {
        if (const Status st = RegisterQsaOutput(d, ctx.shapes, ctx.inputs, counts, bound); !st.ok() || bound) {
            return st;
        }
    }
    if (ctx.shapes.ple_history != nullptr) {
        if (const Status st = RegisterPleOutput(d, ctx.shapes, ctx.seq_len, bound); !st.ok() || bound) {
            return st;
        }
    }
    if (ctx.alias_external_outputs) {
        return RegisterAliasedDraftOutput(ctx, d, bound);
    }
    return Status::SUCCESS;
}

Status ModelExecutor::RegisterSingleOutput(const OutputRegContext& ctx, const TensorDesc& d, SlotCounts& counts)
{
    if (ctx.kv_om && pool_ != nullptr && counts.kv < ctx.inputs.kv && MatchesKvShape(d)) {
        const Status status = RegisterKvOutput(d, counts.kv);
        if (status.ok()) {
            ++counts.kv;
        }
        return status;
    }
    bool bound = false;
    const Status st = TryBindSpecialOutput(ctx, d, counts, bound);
    if (!st.ok() || bound) {
        return st;
    }
    return RegisterPlainOutput(d, *ctx.config, ctx.seq_len, ctx.kv_om, ctx.external_outputs);
}

Status ModelExecutor::RegisterGraphOutputs(const GraphOutputsRegArgs& args, SlotCounts& counts)
{
    std::vector<bool> used_draft_inputs(args.in_descs->size(), false);
    OutputRegContext ctx{};
    ctx.shapes = FindStateShapes();
    ctx.inputs = *args.inputs;
    ctx.config = args.config;
    ctx.in_descs = args.in_descs;
    ctx.external_outputs = args.load_opts->external_outputs;
    ctx.used_draft_inputs = &used_draft_inputs;
    ctx.seq_len = args.load_opts->seq_len;
    ctx.kv_om = args.inputs->kv > 0;
    ctx.state_om = (args.inputs->conv + args.inputs->recurrent) > 0;
    ctx.qsa_state_om = (args.inputs->qsa_scale + args.inputs->qsa_index + args.inputs->qsa_tail) > 0;
    ctx.same_shape = ctx.shapes.conv != nullptr && ctx.shapes.recurrent != nullptr &&
                     ctx.shapes.conv->dims == ctx.shapes.recurrent->dims &&
                     ctx.shapes.conv->dataType == ctx.shapes.recurrent->dataType;
    ctx.alias_external_outputs = args.load_opts->alias_external_outputs;
    skip_decode_mask_ = ctx.qsa_state_om;
    for (const auto& d : *args.out_descs) {
        if (const Status st = RegisterSingleOutput(ctx, d, counts); !st.ok()) {
            return st;
        }
    }
    return Status::SUCCESS;
}

Status ModelExecutor::ValidateOutputCounts(const SlotCounts& input, const SlotCounts& output, bool kv_delta_om,
                                           int qsa_tail_matched)
{
    if (input.kv > 0 && output.kv != 0 && output.kv != input.kv && !kv_delta_om) {
        CANN_LLM_LOGE("loader.load.kv_output: KV-shaped output count mismatch (out=%d, delta=%zu, in=%d)", output.kv,
                      kv_delta_output_slots_.size(), input.kv);
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    const bool state_mismatch = (output.conv != 0 && output.conv != input.conv) ||
                                (output.recurrent != 0 && output.recurrent != input.recurrent);
    if ((input.conv + input.recurrent) > 0 && state_mismatch) {
        CANN_LLM_LOGE(
            "loader.load.state_output: state-shaped output count mismatch (conv out=%d/in=%d, r out=%d/in=%d)",
            output.conv, input.conv, output.recurrent, input.recurrent);
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    const bool qsa_mismatch = (output.qsa_scale != 0 && output.qsa_scale != input.qsa_scale) ||
                              (output.qsa_index != 0 && output.qsa_index != input.qsa_index) ||
                              (qsa_tail_matched != 0 && qsa_tail_matched != input.qsa_tail);
    if ((input.qsa_scale + input.qsa_index + input.qsa_tail) > 0 && qsa_mismatch) {
        CANN_LLM_LOGE("loader.load.qsa_state_output: QSA state output count mismatch "
                      "(scale=%d/%d, index=%d/%d, tail=%d/%d)",
                      output.qsa_scale, input.qsa_scale, output.qsa_index, input.qsa_index, qsa_tail_matched,
                      input.qsa_tail);
        ReleaseLocked(model_manager_);
        return Status::INVALID_ARGUMENT;
    }
    return Status::SUCCESS;
}

Status ModelExecutor::ValidateGraphOutputs(const std::vector<TensorDesc>& out_descs, const SlotCounts& input,
                                           const SlotCounts& output, const ModelConfig& config)
{
    const bool kv_om = input.kv > 0;
    const bool state_om = input.conv + input.recurrent > 0;
    const bool qsa_state_om = (input.qsa_scale + input.qsa_index + input.qsa_tail) > 0;
    const bool kv_delta_om = kv_om && (static_cast<int>(kv_delta_output_slots_.size()) == input.kv);
    const int qsa_tail_matched = verify_mode_ ? static_cast<int>(verify_qsa_tail_outputs_.size()) : output.qsa_tail;
    if (const Status st = ValidateOutputCounts(input, output, kv_delta_om, qsa_tail_matched); !st.ok()) {
        return st;
    }
    const bool qsa_omitted = (input.qsa_scale > 0 && output.qsa_scale == 0) ||
                             (input.qsa_index > 0 && output.qsa_index == 0) ||
                             (input.qsa_tail > 0 && qsa_tail_matched == 0);
    const bool inplace_single_copy_io = (kv_om && output.kv == 0 && !kv_delta_om) ||
                                        (state_om && (output.conv == 0 || output.recurrent == 0)) ||
                                        (qsa_state_om && qsa_omitted);
    if (inplace_single_copy_io || input.extra_state > 0) {
        CANN_LLM_LOGI("loader.load.inplace_io: outputs=%zu kv=%d/%d conv=%d/%d r=%d/%d "
                      "qsa_scale=%d/%d qsa_index=%d/%d qsa_tail=%d/%d extra_state_in=%d",
                      output_tensors_.size(), output.kv, input.kv, output.conv, input.conv, output.recurrent,
                      input.recurrent, output.qsa_scale, input.qsa_scale, output.qsa_index, input.qsa_index,
                      qsa_tail_matched, input.qsa_tail, input.extra_state);
    }
    return BindLogitsOutputs(out_descs, config);
}

Status ModelExecutor::BindLogitsOutputs(const std::vector<TensorDesc>& out_descs, const ModelConfig& config)
{
    std::map<int, std::size_t> shard_map;
    for (std::size_t i = 0; i < out_descs.size(); ++i) {
        const int part = ParseLogitsShardIndex(out_descs[i].tensorName);
        if (part >= 0) {
            if (shard_map.count(part) != 0 || shard_map.count(-1) != 0) {
                return Status::INVALID_ARGUMENT;
            }
            shard_map[part] = i;
        } else if (out_descs[i].tensorName == "logits") {
            if (!shard_map.empty()) {
                return Status::INVALID_ARGUMENT;
            }
            shard_map[-1] = i;
        }
    }
    if (!shard_map.empty()) {
        for (const auto& kv : shard_map) {
            logits_indices_.push_back(kv.second);
        }
        logits_index_ = logits_indices_[0];
    } else if (config.graph_execution.profiles.count(config.graph_role) == 0) {
        logits_index_ = 0;
        if (!output_tensors_.empty()) {
            logits_indices_.push_back(0);
        }
    } else {
        logits_index_ = output_tensors_.size();
        if (config.graph_role == "prefill" || config.graph_role == "decode" || config.graph_role == "verify" ||
            config.graph_role == "draft") {
            return Status::INVALID_ARGUMENT;
        }
    }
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

namespace {

struct GraphDescPrepOptions {
    const ModelConfig* config = nullptr;
    int seq_len = 0;
    bool verify_mode = false;
};

int InferSeqLenFromInputs(const std::vector<TensorDesc>& in_descs) noexcept
{
    for (const auto& desc : in_descs) {
        if ((desc.tensorName == "input_embed" || desc.tensorName == "position_ids") && desc.dims.size() >= 2U &&
            desc.dims[1] > 0) {
            return static_cast<int>(desc.dims[1]);
        }
    }
    for (const auto& desc : in_descs) {
        if (desc.tensorName == "rotary_cos_sin" && desc.dims.size() >= 2U && desc.dims[0] > 0 &&
            desc.dims[1] == static_cast<int32_t>(kQwen4RotaryWords)) {
            return static_cast<int>(desc.dims[0]);
        }
    }
    return 0;
}

Status PrepareGraphDescs(std::vector<TensorDesc>& in_descs, std::vector<TensorDesc>& out_descs,
                         const GraphDescPrepOptions& opts, int* resolved_seq_out)
{
    const ModelConfig& config = *opts.config;
    if (!ApplyGraphProfile(in_descs, out_descs, config.graph_execution, config.graph_role)) {
        CANN_LLM_LOGE("loader.graph_profile: missing or incompatible binding for role=%s", config.graph_role.c_str());
        return Status::INVALID_ARGUMENT;
    }
    LogTensorDescs("input", in_descs);
    LogTensorDescs("output", out_descs);
    if (in_descs.empty() || out_descs.empty()) {
        CANN_LLM_LOGE("loader.load.descs: input/output tensor descs empty (invalid omc)");
        return Status::FAILURE;
    }
    const int inferred_seq = InferSeqLenFromInputs(in_descs);
    if (resolved_seq_out != nullptr) {
        *resolved_seq_out = (opts.seq_len > 0) ? opts.seq_len : inferred_seq;
    }
#ifndef CANN_LM_USE_CANN_ACL
    // AscendCL provides concrete OM dimensions. Only CANN_KIT placeholder shapes need correction.
    if (opts.seq_len > 0 && config.graph_execution.profiles.count(config.graph_role) == 0) {
        auto correction = DeriveCorrectionParams(config, opts.seq_len);
        CorrectTensorDescs(in_descs, out_descs, correction, opts.verify_mode);
        LogTensorDescs("input_corrected", in_descs);
        LogTensorDescs("output_corrected", out_descs);
    } else {
        CANN_LLM_LOGW("loader.load: seq_len=%d, skipping tensorDesc correction", opts.seq_len);
    }
    NormalizeStaticMLogitsDesc(out_descs, config);
#endif
    return Status::SUCCESS;
}

} // namespace

Status ModelExecutor::RegisterGraphTensors(const std::shared_ptr<IBuiltModel>& built, const ModelConfig& config,
                                           const LoadOptions& load_opts, bool allow_standalone_kv)
{
    // 4) GetInput/OutputTensorDescs（Init 后；空 → FAILURE——参考实现同）。
    auto in_descs = built->GetInputTensorDescs();
    auto out_descs = built->GetOutputTensorDescs();
    int resolved_seq = load_opts.seq_len;
    const GraphDescPrepOptions prep_opts{&config, load_opts.seq_len, verify_mode_};
    if (const Status prep_status = PrepareGraphDescs(in_descs, out_descs, prep_opts, &resolved_seq);
        !prep_status.ok()) {
        ReleaseLocked(model_manager_);
        return prep_status;
    }
    loaded_seq_len_ = resolved_seq;

    model_id_ = model_manager_->GetModelID();
    SlotCounts counts;
    Status status = RegisterGraphInputs(in_descs, config, counts, allow_standalone_kv, load_opts);
    if (status.ok()) {
        status = ValidateGraphInputs(in_descs, counts);
    }
    SlotCounts outputs;
    if (status.ok()) {
        const GraphOutputsRegArgs out_args{&in_descs, &out_descs, &counts, &config, &load_opts};
        status = RegisterGraphOutputs(out_args, outputs);
    }
    if (status.ok()) {
        status = ValidateGraphOutputs(out_descs, counts, outputs, config);
    }
    if (!status.ok()) {
        return status;
    }
    input_descs_ = std::move(in_descs);
    output_descs_ = std::move(out_descs);
    const GuardedIndices guarded = ResolveGuardedIndices(input_name_index_, output_descs_, output_tensors_);
    guarded_mode_input_index_ = guarded.mode;
    guarded_token_output_index_ = guarded.token;
    guarded_valid_output_index_ = guarded.valid;
    return Status::SUCCESS;
}

#ifdef __OHOS__
namespace {
bool BindWeightPorts(const std::vector<TensorDesc>& descs, std::vector<std::shared_ptr<ITensorBuffer>>& slots,
                     const std::string& dir)
{
    // At most two simultaneous readers, starting at opposite ends so they
    // normally work on different backing tensors. Join before publishing.
    auto bind = [&](size_t first, size_t end, bool reverse) {
        for (size_t j = first; j < end; ++j) {
            const size_t i = reverse ? end - 1 - (j - first) : j;
            const auto& d = descs[i];
            if (hiai::IsWeightInput(d.tensorName) || d.tensorName == "w8" || d.tensorName == "w9") {
                slots[i] = hiai::LoadWeightInput(d, dir);
                if (!slots[i]) {
                    CANN_LLM_LOGE("loader: failed weight port %s", d.tensorName.c_str());
                    return false;
                }
            }
        }
        return true;
    };
    const auto first = std::find_if(descs.begin(), descs.end(),
                                    [](const auto& d) { return hiai::IsWeightInput(d.tensorName); });
    const size_t mid = descs.size() - (descs.end() - first) / 2;
    auto upper = std::async(std::launch::async, bind, mid, descs.size(), true);
    const bool ok = bind(0, mid, false);
    return upper.get() && ok;
}
} // namespace
#endif

Status ModelExecutor::LoadWeightTail(const std::string& path, const std::string& dir)
{
#ifdef __OHOS__
    if (path.empty() || input_descs_.back().tensorName != "q4_link_0") {
        return Status::INVALID_ARGUMENT;
    }
    auto graph = hiai::CreateBuiltModel();
    auto manager = hiai::CreateModelManager();
    if (!graph || !manager || graph->RestoreFromFile((path + ".tail").c_str()) != hiai::SUCCESS) {
        return Status::FAILURE;
    }
    graph->SetName("q4_weight_tail");
    ModelInitOptions options;
    options.perfMode = hiai::PerfMode::EXTREME_HIGH;
    options.bandMode = hiai::PerfMode::UNSET;
    if (manager->Init(options, graph, nullptr) != hiai::SUCCESS) {
        return Status::FAILURE;
    }
    const auto descs = graph->GetInputTensorDescs();
    if (descs.empty() || descs.back().tensorName != "q4_link_1" || descs.size() > 200 ||
        descs.back().dims != input_descs_.back().dims ||
        graph->GetOutputTensorDescs().size() != output_tensors_.size()) {
        return Status::INVALID_ARGUMENT;
    }
    tail_inputs_.resize(descs.size());
    for (size_t i = 0; i + 1 < descs.size(); ++i) {
        if (hiai::IsWeightInput(descs[i].tensorName)) {
            continue;
        } else if (i < input_descs_.size() && descs[i].tensorName == input_descs_[i].tensorName && i == tail_common_) {
            ++tail_common_;
        } else {
            return Status::INVALID_ARGUMENT;
        }
    }
    if (!BindWeightPorts(descs, tail_inputs_, dir)) {
        return Status::FAILURE;
    }
    tail_inputs_.back() = input_tensors_.back();
    tail_inputs_.back()->SetCacheStatus(4);
    tail_manager_ = std::move(manager);
    return Status::SUCCESS;
#else
    return Status::INVALID_ARGUMENT;
#endif
}

hiai::Status ModelExecutor::RunLoadedGraph()
{
    auto st = model_manager_->Run(input_tensors_, output_tensors_);
    if (st != hiai::SUCCESS || !tail_manager_) {
        return st;
    }
    std::copy_n(input_tensors_.begin(), tail_common_, tail_inputs_.begin());
    return tail_manager_->Run(tail_inputs_, output_tensors_);
}

void ModelExecutor::ResetLoadedState()
{
    static_cast<void>(WaitRawAsync());
    mega_verify_.reset();
    verify_backend_ = VerifyBackend::kGraph;
    ReleaseLocked(tail_manager_);
    tail_inputs_.clear();
    tail_common_ = 0;
    ReleaseLocked(model_manager_);
    async_raw_in_flight_ = false;
    async_raw_sync_fallback_ = false;
    async_raw_fallback_status_ = Status::SUCCESS;
    native_resident_kv_.clear();
    kv_delta_resident_ = false;
    native_decode_mask_buffer_ = nullptr;
    persistent_nop_synced_ = false;
    active_profile_ = nullptr;
    input_tensors_.clear();
    output_tensors_.clear();
    input_descs_.clear();
    output_descs_.clear();
    input_name_index_.clear();
    kv_input_slots_.clear();
    kv_output_slots_.clear();
    kv_delta_output_slots_.clear();
    kv_slot_descs_.clear();
    ple_history_out_.reset();
    ple_history_slot_ = 0;
    verify_mode_ = false;
    target_hidden_index_ = SIZE_MAX;
    guarded_mode_input_index_ = SIZE_MAX;
    guarded_token_output_index_ = SIZE_MAX;
    guarded_valid_output_index_ = SIZE_MAX;
    verify_qsa_tail_outputs_.clear();
    logits_indices_.clear();
    logits_index_ = 0;
    model_id_ = 0;
    loaded_seq_len_ = 0;
    skip_decode_mask_ = false;
    fm_released_ = false;
}

bool ModelExecutor::ReleaseIdleFeatureMapEnabled() noexcept
{
    const char* env = GetEnvWithFallback("CANN_LM_RELEASE_IDLE_FM", "CANN_LLM_RELEASE_IDLE_FM");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
           std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0;
}

bool ModelExecutor::ReleaseFeatureMap() noexcept
{
    static std::atomic<bool> release_unsupported{false};
    if (!ReleaseIdleFeatureMapEnabled() || release_unsupported.load(std::memory_order_relaxed)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(forward_mutex_);
    if (model_manager_ == nullptr || fm_released_ || async_raw_in_flight_) {
        return fm_released_;
    }
    const hiai::Status st = model_manager_->ReleaseMemory(hiai::MemoryMode::FEATURE_MAP);
    if (st == hiai::SUCCESS) {
        fm_released_ = true;
        return true;
    }
    if (!release_unsupported.exchange(true, std::memory_order_relaxed)) {
        CANN_LLM_LOGW("executor.fm_release: ReleaseMemory(FEATURE_MAP) returned st=%d; keeping FM resident",
                      static_cast<int>(st));
    }
    return false;
}

Status ModelExecutor::EnsureFeatureMapReadyLocked()
{
    if (!fm_released_ || model_manager_ == nullptr) {
        return Status::SUCCESS;
    }
    const int64_t t0 = NowUs();
    const hiai::Status st = model_manager_->RecoverMemory(hiai::MemoryMode::FEATURE_MAP);
    if (st != hiai::SUCCESS) {
        CANN_LLM_LOGE("executor.fm_recover: RecoverMemory(FEATURE_MAP) failed (st=%d, seq=%d)", static_cast<int>(st),
                      loaded_seq_len_);
        return map_backend_status(st);
    }
    fm_released_ = false;
    CANN_LLM_LOGD("perf.executor.fm_recover: seq=%d elapsed=%.3f ms", loaded_seq_len_, UsToMs(NowUs() - t0));
    return Status::SUCCESS;
}

Status ModelExecutor::EnsureFeatureMapReady()
{
    std::lock_guard<std::mutex> lk(forward_mutex_);
    return EnsureFeatureMapReadyLocked();
}

Status ModelExecutor::PrepareForwardRunReadyLocked(bool kv_delta_mode, std::size_t abs_start_before,
                                                   std::size_t chunk_len)
{
    if (const Status res_st = PrepareResidentKvInputs(kv_delta_mode); !res_st.ok()) {
        return res_st;
    }
    if (pool_ != nullptr && !kv_input_slots_.empty() && pool_->IsKv35Dynamic()) {
        const bool has_scatter = input_name_index_.count("scatter_indices") > 0u;
        const std::size_t need_len = has_scatter ? static_cast<std::size_t>(pool_->kv_cache_max_len()) :
                                                   (abs_start_before + std::max<std::size_t>(chunk_len, 8u) + 128u);
        if (const Status kv_st = pool_->EnsureKv35Committed(need_len); !kv_st.ok()) {
            return kv_st;
        }
    }
    return EnsureFeatureMapReadyLocked();
}

Status ModelExecutor::PrepareRawRunReadyLocked()
{
    if (active_profile_ != nullptr && active_profile_->resident_kv != "off") {
        if (const Status res_st = PrepareResidentKvInputs(false); !res_st.ok()) {
            return res_st;
        }
    }
    if (pool_ != nullptr && !kv_input_slots_.empty() && pool_->IsKv35Dynamic()) {
        const int sl = SeqLen();
        const std::size_t raw_span = static_cast<std::size_t>(sl > 0 ? sl : 16);
        const std::size_t need_len = pool_->TotalWritten(0) + std::max<std::size_t>(raw_span, 16u) + 128u;
        if (const Status kv_st = pool_->EnsureKv35Committed(need_len); !kv_st.ok()) {
            return kv_st;
        }
    }
    return EnsureFeatureMapReadyLocked();
}

Status ModelExecutor::Load(const ArtifactSource& omc, const std::string& weight, const ModelConfig& config, int seq_len,
                           uint32_t share_weights_model_id)
{
    LoadOptions opts;
    opts.seq_len = seq_len;
    opts.share_weights_model_id = share_weights_model_id;
    return Load(omc, weight, config, opts);
}

namespace {

bool EndsWithStr(const std::string& s, const char* suffix) noexcept
{
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

} // namespace

void ModelExecutor::PopulateCompositeIo(
    const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& shared_in, const ModelExecutor* exit_exec)
{
    input_tensors_.clear();
    input_descs_.clear();
    input_name_index_.clear();
    for (const auto& kv : shared_in) {
        if (!kv.second) {
            continue;
        }
        const size_t slot = input_tensors_.size();
        input_name_index_[kv.first] = slot;
        if (kv.first == "rotary") {
            input_name_index_["rotary_cos_sin"] = slot;
        } else if (kv.first == "group_rotary") {
            input_name_index_["group_rotary_cos_sin"] = slot;
        } else if (kv.first == "extent") {
            input_name_index_["qsa_extent"] = slot;
        }
        input_tensors_.push_back(kv.second);
        TensorDesc d = kv.second->GetTensorDesc();
        d.tensorName = kv.first;
        input_descs_.push_back(std::move(d));
    }
    output_tensors_.clear();
    output_descs_.clear();
    if (exit_exec != nullptr) {
        output_tensors_ = exit_exec->OutputTensors();
        output_descs_ = exit_exec->OutputDescs();
        logits_index_ = 0u;
        logits_indices_ = {0u};
        target_hidden_index_ = exit_exec->TargetHidden() ? 1u : SIZE_MAX;
    }
    skip_decode_mask_ = true;
}

Status ModelExecutor::LoadMegakernelVerify(const std::string& mega_omc_path, const std::string& weight,
                                           const ModelConfig& config, const LoadOptions& opts)
{
    auto runner = std::make_unique<MegakernelVerifyRunner>();
    MegakernelVerifyConfig mcfg{};
    mcfg.omc_path = mega_omc_path;
    mcfg.weight_path = weight;
    mcfg.share_weights_model_id = opts.share_weights_model_id;
    mcfg.num_layers = static_cast<uint32_t>(config.num_hidden_layers > 0 ? config.num_hidden_layers : 40);
    mcfg.verify_rows = static_cast<uint32_t>(opts.seq_len > 0 ? opts.seq_len : 4);
    if (const Status st = runner->Load(mcfg, config, pool_, state_pool_); !st.ok()) {
        return st;
    }
    model_id_ = runner->SharedWeightsModelId();
    loaded_seq_len_ = static_cast<int>(mcfg.verify_rows);
    PopulateCompositeIo(runner->SharedInputs(), runner->Executor());
    mega_verify_ = std::move(runner);
    verify_backend_ = VerifyBackend::kMegakernel;
    config_ = config;
    RefreshActiveProfile();
    CANN_LLM_LOGI("loader.load.megakernel: loaded '%s' (model_id=%u, state_gm=%zu MiB, shared_in=%zu, outs=%zu)",
                  mega_omc_path.c_str(), model_id_, mega_verify_->StateGmBytes() / (1024u * 1024u),
                  input_tensors_.size(), output_tensors_.size());
    return Status::SUCCESS;
}
Status ModelExecutor::Load(const ArtifactSource& omc, const std::string& weight, const ModelConfig& config,
                           const LoadOptions& opts)
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    ResetLoadedState();
    verify_mode_ = opts.verify_mode;

    if (config.kv_cache_max_len <= 0 || config.num_hidden_layers <= 0) {
        CANN_LLM_LOGW("loader.load: invalid config (kv_cache_max_len=%d, num_hidden_layers=%d)",
                      config.kv_cache_max_len, config.num_hidden_layers);
        return Status::INVALID_ARGUMENT;
    }
    if (!opts.allow_partial_layers && EndsWithStr(omc.path, "mega_verify_s4.omc")) {
        return LoadMegakernelVerify(omc.path, weight, config, opts);
    }

    const std::int64_t graph_start = NowUs();

    std::shared_ptr<IBuiltModel> built;
    if (auto status = InitializeGraph(omc, weight, config, opts, built); !status.ok()) {
        return status;
    }
    if (auto status = RegisterGraphTensors(built, config, opts, allow_standalone_kv_); !status.ok()) {
        return status;
    }
    const bool tensor_weights = std::any_of(input_descs_.begin(), input_descs_.end(),
                                            [](const auto& d) { return hiai::IsWeightInput(d.tensorName); });
    if (tensor_weights) {
#ifdef __OHOS__
        if (!BindWeightPorts(input_descs_, input_tensors_, weight)) {
            ResetLoadedState();
            return Status::FAILURE;
        }
#else
        ResetLoadedState();
        return Status::INVALID_ARGUMENT;
#endif
    }
    if (input_name_index_.count("q4_link_0") && !LoadWeightTail(omc.path, weight).ok()) {
        CANN_LLM_LOGE("loader: cannot bind weight tail");
        ResetLoadedState();
        return Status::FAILURE;
    }
    if (auto status = LoadWeights(opts.defer_weights || tensor_weights ? std::string{} : weight, opts.seq_len,
                                  graph_start);
        !status.ok()) {
        return status;
    }
    config_ = config;
    RefreshActiveProfile();
    return Status::SUCCESS;
}

void ModelExecutor::SetMegakernelStepParams(int32_t pos, int32_t committed_slot, uint32_t live,
                                            const int32_t* in_toks) noexcept
{
    if (mega_verify_ != nullptr) {
        mega_verify_->SetStepParams(pos, committed_slot, live, in_toks);
    }
}

void* ModelExecutor::MegakernelPleValuePtr(size_t* max_bytes_out) const noexcept
{
    if (mega_verify_ != nullptr) {
        return mega_verify_->PleValueStagePtr(max_bytes_out);
    }
    if (max_bytes_out != nullptr) {
        *max_bytes_out = 0u;
    }
    return nullptr;
}

void ModelExecutor::FlushMegakernelPleValue(size_t bytes) noexcept
{
    if (mega_verify_ != nullptr) {
        mega_verify_->FlushPleValueStage(bytes);
    }
}

Status ModelExecutor::SyncMegakernelPrefillStates()
{
    return (mega_verify_ != nullptr) ? mega_verify_->SyncPrefillGdnStatesToStateGm() : Status::SUCCESS;
}

void ModelExecutor::RefreshActiveProfile() noexcept
{
    const auto it = config_.graph_execution.profiles.find(config_.graph_role);
    active_profile_ = (it == config_.graph_execution.profiles.end()) ? nullptr : &it->second;
}

Status ModelExecutor::InitWeights(const std::string& weight, int seq_len)
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    if (mega_verify_ != nullptr) {
        return mega_verify_->InitWeights(weight, seq_len);
    }
    if (std::any_of(input_descs_.begin(), input_descs_.end(),
                    [](const auto& d) { return hiai::IsWeightInput(d.tensorName); })) {
        return Status::SUCCESS;
    }
    if (weight.empty()) {
        return Status::SUCCESS;
    }
    if (!model_manager_) {
        CANN_LLM_LOGE("loader.init_weights: model_manager_ is null");
        return Status::FAILURE;
    }
    const std::int64_t weights_start = NowUs();
    const auto w_st = model_manager_->InitWeights(weight);
    if (w_st != hiai::SUCCESS) {
        CANN_LLM_LOGE("loader.load.init_weights: backend InitWeights failed (st=%d, weight=%s)", static_cast<int>(w_st),
                      weight.c_str());
        ReleaseLocked(model_manager_);
        return Status::FAILURE;
    }
    CANN_LLM_LOGI("perf.load.weights: phase=%s elapsed=%.3f ms", seq_len > 1 ? "prefill" : "decode",
                  UsToMs(NowUs() - weights_start));
    return Status::SUCCESS;
}

Status ModelExecutor::Unload()
{
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    ResetLoadedState();
    return Status::SUCCESS;
}

Status ModelExecutor::GetConfig(ModelConfig* out) const
{
    if (!out) {
        return Status::INVALID_ARGUMENT;
    }
    if (!model_manager_ && !mega_verify_) {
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
bool CopyPleHistoryOutput(const std::shared_ptr<ITensorBuffer>& src_buf, const std::shared_ptr<ITensorBuffer>& dst_buf,
                          std::size_t slot)
{
    if (!src_buf || !dst_buf) {
        return false;
    }
    const std::size_t dst_bytes = dst_buf->GetSize();
    const std::size_t src_off = slot * dst_bytes;
    if (dst_bytes == 0 || dst_buf->GetData() == nullptr || src_buf->GetData() == nullptr ||
        src_off + dst_bytes > src_buf->GetSize()) {
        return false;
    }
    const auto* src = static_cast<const uint8_t*>(src_buf->GetData()) + src_off;
    if (memcpy_s(dst_buf->GetData(), dst_bytes, src, dst_bytes) != EOK) {
        CANN_LLM_LOGE("executor.post_run: ple_history memcpy_s failed (bytes=%zu)", dst_bytes);
        return false;
    }
    // CPU wrote PleHistoryTensor; keep CacheStatus = 0 so HiAI flushes CPU writes to DDR before next NPU run (ENG-09).
    dst_buf->SetCacheStatus(0u);
    return true;
}

struct StateNopOptions {
    bool resident_interposed = false;
    bool skip_verify_ckpt = false;
    bool skip_ple_history_nop = false;
};

struct NopFlipStats {
    std::size_t flipped = 0;
    uint8_t sample_rb = 0;
};

void EnsureTensorNop(const std::shared_ptr<ITensorBuffer>& t)
{
    if (t && t->GetCacheStatus() != 4u) {
        t->SetCacheStatus(4u);
    }
}

void FlipTensorNop(const std::shared_ptr<ITensorBuffer>& t, NopFlipStats& stats)
{
    if (t && t->GetCacheStatus() == 0u) {
        t->SetCacheStatus(4u);
        stats.sample_rb = t->GetCacheStatus();
        ++stats.flipped;
    }
}

void FlipPersistentStatePoolNop(const std::shared_ptr<LinearStatePool>& state_pool, const StateNopOptions& opts,
                                NopFlipStats& stats)
{
    if (!state_pool) {
        return;
    }
    if (!opts.resident_interposed) {
        for (int layer : state_pool->LinearLayerIds()) {
            FlipTensorNop(state_pool->ConvTensor(layer), stats);
            FlipTensorNop(state_pool->RTensor(layer), stats);
        }
    }
    for (int layer : state_pool->FullLayerIds()) {
        FlipTensorNop(state_pool->QsaTensor(layer, LinearStatePool::StateKind::QsaScale), stats);
        FlipTensorNop(state_pool->QsaTensor(layer, LinearStatePool::StateKind::QsaIndex), stats);
        if (!opts.skip_verify_ckpt) {
            FlipTensorNop(state_pool->QsaTensor(layer, LinearStatePool::StateKind::QsaTail), stats);
        }
    }
    if (!opts.skip_verify_ckpt && !opts.skip_ple_history_nop) {
        FlipTensorNop(state_pool->PleHistoryTensor(), stats);
    }
    for (const auto& t : state_pool->AllNamedStateTensors()) {
        FlipTensorNop(t, stats);
    }
}

void RefreshDynamicStateNop(const std::shared_ptr<LinearStatePool>& state_pool, const StateNopOptions& opts)
{
    if (!state_pool) {
        return;
    }
    if (!opts.resident_interposed) {
        for (int layer : state_pool->LinearLayerIds()) {
            EnsureTensorNop(state_pool->ConvTensor(layer));
            EnsureTensorNop(state_pool->RTensor(layer));
        }
    }
    for (int layer : state_pool->FullLayerIds()) {
        EnsureTensorNop(state_pool->QsaTensor(layer, LinearStatePool::StateKind::QsaScale));
        EnsureTensorNop(state_pool->QsaTensor(layer, LinearStatePool::StateKind::QsaIndex));
        if (!opts.skip_verify_ckpt) {
            EnsureTensorNop(state_pool->QsaTensor(layer, LinearStatePool::StateKind::QsaTail));
        }
    }
    if (!opts.skip_verify_ckpt && !opts.skip_ple_history_nop) {
        EnsureTensorNop(state_pool->PleHistoryTensor());
    }
    for (const auto& t : state_pool->AllNamedStateTensors()) {
        EnsureTensorNop(t);
    }
}

void RefreshKvSlotsNop(const std::vector<std::array<std::size_t, 3>>& kv_input_slots,
                       const std::vector<std::shared_ptr<ITensorBuffer>>& input_tensors)
{
    for (const auto& entry : kv_input_slots) {
        EnsureTensorNop(input_tensors[entry[0]]);
    }
}
} // namespace

void ModelExecutor::PostRunSync()
{
    const bool cpu_wrote_ple_history = !verify_mode_ && ple_history_out_ && state_pool_ &&
                                       CopyPleHistoryOutput(ple_history_out_, state_pool_->PleHistoryTensor(),
                                                            ple_history_slot_);
    // Skip per-step CPU cache flush on persistent KV & LinearState tensors after first Run
    // (HIAI_CACHE_STATUS_NOP = 4); ResetLane flips back to UNSET (0).
    static const bool has_save_state = []() {
        const char* save_state_dir = std::getenv("CANN_LLM_SAVE_STATE_DIR");
        return save_state_dir != nullptr && save_state_dir[0] != '\0';
    }();
    if (has_save_state) {
        return;
    }
    const bool resident_interposed = hiai::IsResidentTensorSyncActive();
    const bool sync_kv = !resident_interposed && !HasKvDeltaOutputs() && native_resident_kv_.empty();
    const StateNopOptions nop_opts{resident_interposed, verify_mode_, cpu_wrote_ple_history};
    if (persistent_nop_synced_) {
        if (sync_kv) {
            RefreshKvSlotsNop(kv_input_slots_, input_tensors_);
        }
        RefreshDynamicStateNop(state_pool_, nop_opts);
        return;
    }
    NopFlipStats stats{};
    if (sync_kv) {
        for (const auto& entry : kv_input_slots_) {
            FlipTensorNop(input_tensors_[entry[0]], stats);
        }
    }
    FlipPersistentStatePoolNop(state_pool_, nop_opts, stats);
    persistent_nop_synced_ = true;
    if (stats.flipped > 0) {
        CANN_LLM_LOGI("executor.cache_nop: flipped %zu persistent KV/state tensors to NOP(4) (readback=%u)",
                      stats.flipped, static_cast<unsigned>(stats.sample_rb));
    }
}

Status ModelExecutor::Forward(const ForwardOptions& opts) { return ForwardImpl(opts, opts.chunk_len > 1); }

Status ModelExecutor::ForwardPrefill(const ForwardOptions& opts) { return ForwardImpl(opts, true); }

Status ModelExecutor::ConfigureGuardedGreedy(bool enabled)
{
    if (guarded_mode_input_index_ != SIZE_MAX) {
        if (guarded_mode_input_index_ >= input_tensors_.size() ||
            guarded_token_output_index_ >= output_tensors_.size() ||
            guarded_valid_output_index_ >= output_tensors_.size()) {
            return Status::INVALID_ARGUMENT;
        }
        const auto& input = input_tensors_[guarded_mode_input_index_];
        if (!input || input->GetTensorDesc().dataType != DataType::INT32 || input->GetSize() != sizeof(int32_t) ||
            !input->GetData()) {
            return Status::INVALID_ARGUMENT;
        }
        const auto& token = output_tensors_[guarded_token_output_index_];
        const auto& valid = output_tensors_[guarded_valid_output_index_];
        if (!token || !valid || token->GetTensorDesc().dataType != DataType::INT32 ||
            valid->GetTensorDesc().dataType != DataType::INT32 || token->GetSize() < sizeof(int32_t) ||
            valid->GetSize() < sizeof(int32_t) || !token->GetData() || !valid->GetData()) {
            return Status::INVALID_ARGUMENT;
        }
        *static_cast<int32_t*>(input->GetData()) = enabled ? 1 : 0;
    }
    return Status::SUCCESS;
}

namespace {

struct RotaryFillTarget {
    Qwen4RotarySource source{};
    uint16_t* dst = nullptr;
    std::size_t rows = 0;
    std::size_t kv_start = 0;
};

bool IsValidRotaryBuffer(const std::shared_ptr<ITensorBuffer>& buf)
{
    constexpr std::size_t kRowBytes = kQwen4RotaryWords * sizeof(uint16_t);
    return buf != nullptr && buf->GetData() != nullptr && buf->GetTensorDesc().dataType == DataType::FLOAT16 &&
           buf->GetSize() != 0 && buf->GetSize() % kRowBytes == 0;
}

Status FillPrefillMRoPERotary(const ForwardOptions& opts, const RotaryFillTarget& target)
{
    const std::size_t live = std::min(opts.chunk_len, target.rows);
    const bool has_3d = (opts.mrope_pos_t != nullptr && opts.mrope_pos_h != nullptr && opts.mrope_pos_w != nullptr);
    std::size_t tail_start = 0;
    if (has_3d) {
        const Qwen4MRoPERotaryArgs rotary_args{target.source.table, target.source.max_pos,  opts.mrope_pos_t,
                                               opts.mrope_pos_h,    opts.mrope_pos_w,       live,
                                               opts.mrope_section,  target.source.on_demand};
        if (!ComposeQwen4MRoPERotary(rotary_args, target.dst)) {
            return Status::FAILURE;
        }
        tail_start = live;
    } else if (opts.rotary_positions != nullptr) {
        for (std::size_t r = 0; r < live; ++r) {
            CopyQwen4RotaryRow1D(target.source, static_cast<int64_t>(opts.rotary_positions[r]),
                                 target.dst + r * kQwen4RotaryWords);
        }
        tail_start = live;
    }
    for (std::size_t r = tail_start; r < target.rows; ++r) {
        CopyQwen4RotaryRow1D(target.source, static_cast<int64_t>(target.kv_start + r) + opts.mrope_delta,
                             target.dst + r * kQwen4RotaryWords);
    }
    return Status::SUCCESS;
}

void FillVerifyOrDecodeRotary(const ForwardOptions& opts, const std::vector<std::size_t>& slot_starts,
                              const RotaryFillTarget& target)
{
    if (opts.verify_mode) {
        const std::size_t live = std::min(opts.chunk_len, target.rows);
        for (std::size_t r = 0; r < target.rows; ++r) {
            const std::size_t rel = (r < live) ? r : (live > 0 ? live - 1 : 0);
            const int64_t pos = static_cast<int64_t>(target.kv_start + rel) + opts.mrope_delta;
            CopyQwen4RotaryRow1D(target.source, pos, target.dst + r * kQwen4RotaryWords);
        }
        return;
    }
    // Decode step (batch >= 1)
    for (std::size_t r = 0; r < target.rows; ++r) {
        const std::size_t s = (r < slot_starts.size()) ? slot_starts[r] : target.kv_start;
        const int32_t off = (opts.position_offsets != nullptr && r < opts.slots.size()) ? opts.position_offsets[r] :
                                                                                          opts.mrope_delta;
        CopyQwen4RotaryRow1D(target.source, static_cast<int64_t>(s) + off, target.dst + r * kQwen4RotaryWords);
    }
}

Status ApplyGroupMRoPERotary(const std::shared_ptr<ITensorBuffer>& grp_buf, const ForwardOptions& opts, bool is_prefill,
                             const RotaryFillTarget& target)
{
    constexpr std::size_t kRowBytes = kQwen4RotaryWords * sizeof(uint16_t);
    if (!IsValidRotaryBuffer(grp_buf)) {
        return Status::INVALID_ARGUMENT;
    }
    const bool has_3d = (opts.mrope_pos_t != nullptr && opts.mrope_pos_h != nullptr && opts.mrope_pos_w != nullptr);
    const bool pass_3d = is_prefill && !opts.verify_mode && has_3d;
    int32_t decode_delta = opts.mrope_delta;
    if (!is_prefill && !opts.verify_mode && opts.position_offsets != nullptr && !opts.slots.empty()) {
        decode_delta = opts.position_offsets[0];
    }
    Qwen4GroupMRoPERotaryArgs grp_args{};
    grp_args.rotary_table = target.source.table;
    grp_args.on_demand_rope = target.source.on_demand;
    grp_args.max_pos = target.source.max_pos;
    grp_args.kv_start = target.kv_start;
    grp_args.live_rows = (is_prefill || opts.verify_mode) ? std::min(opts.chunk_len, target.rows) :
                                                            std::min(opts.slots.size(), target.rows);
    grp_args.graph_rows = target.rows;
    grp_args.group_rows = grp_buf->GetSize() / kRowBytes;
    grp_args.prev_mrope_delta = pass_3d ? opts.mrope_prev_delta : decode_delta;
    grp_args.mrope_delta = decode_delta;
    grp_args.mrope_section = opts.mrope_section;
    grp_args.full_pos_base = opts.mrope_full_pos_base;
    grp_args.full_pos_len = opts.mrope_full_pos_len;
    if (pass_3d) {
        grp_args.pos_t = opts.mrope_pos_t;
        grp_args.pos_h = opts.mrope_pos_h;
        grp_args.pos_w = opts.mrope_pos_w;
        grp_args.full_pos_t = opts.mrope_full_pos_t;
        grp_args.full_pos_h = opts.mrope_full_pos_h;
        grp_args.full_pos_w = opts.mrope_full_pos_w;
    }
    if (!ComposeQwen4GroupMRoPERotary(grp_args, static_cast<uint16_t*>(grp_buf->GetData()))) {
        return Status::FAILURE;
    }
    grp_buf->SetCacheStatus(0u);
    return Status::SUCCESS;
}

Status UpdatePositionIdsBuffer(const std::shared_ptr<ITensorBuffer>& tensor, const ForwardOptions& opts)
{
    if (!tensor || tensor->GetTensorDesc().dataType != DataType::INT32) {
        return Status::INVALID_ARGUMENT;
    }
    auto* positions = static_cast<std::int32_t*>(tensor->GetData());
    const std::size_t total_elems = tensor->GetSize() / sizeof(*positions);
    if (!positions) {
        return Status::INVALID_ARGUMENT;
    }
    if (opts.rotary_positions != nullptr) {
        const auto count = opts.chunk_len;
        if (count > total_elems) {
            return Status::INVALID_ARGUMENT;
        }
        if (count != 0 &&
            memcpy_s(positions, tensor->GetSize(), opts.rotary_positions, count * sizeof(*positions)) != EOK) {
            return Status::FAILURE;
        }
    } else if (opts.position_offsets != nullptr) {
        const auto count = opts.slots.size();
        if (count > total_elems) {
            return Status::INVALID_ARGUMENT;
        }
        for (std::size_t i = 0; i < count; ++i) {
            const auto value = static_cast<std::int64_t>(positions[i]) + opts.position_offsets[i];
            if (value < 0 || value > std::numeric_limits<std::int32_t>::max()) {
                return Status::INVALID_ARGUMENT;
            }
            positions[i] = static_cast<std::int32_t>(value);
        }
    } else if (opts.has_mrope_delta && opts.mrope_delta != 0) {
        // Legacy non-mrope OMC with Qwen4 mrope_delta: shift 1D position_ids while keeping new_kv_cache_pos physical.
        for (std::size_t i = 0; i < total_elems; ++i) {
            const auto value = std::max<std::int64_t>(0, static_cast<std::int64_t>(positions[i]) + opts.mrope_delta);
            const auto clamped = std::min<std::int64_t>(value, std::numeric_limits<std::int32_t>::max());
            positions[i] = static_cast<std::int32_t>(clamped);
        }
    }
    return Status::SUCCESS;
}

} // namespace

Status ModelExecutor::ResolveRotarySource(const ForwardOptions& opts, Qwen4RotarySource& source) const noexcept
{
    const std::size_t kv_cap = config_.kv_cache_max_len > 0 ? static_cast<std::size_t>(config_.kv_cache_max_len) : 0u;
    const std::size_t default_max_pos = std::max<std::size_t>(kv_cap, 262144u);
    source = Qwen4RotarySource{};
    if (opts.rotary_table != nullptr && opts.rotary_max_pos > 0u) {
        source.table = opts.rotary_table;
        source.max_pos = opts.rotary_max_pos;
    } else if (opts.on_demand_rope != nullptr) {
        source.on_demand = opts.on_demand_rope;
        source.max_pos = (opts.rotary_max_pos > 0u) ? opts.rotary_max_pos : default_max_pos;
    } else {
        source.on_demand = &fallback_on_demand_rope_;
        source.max_pos = default_max_pos;
    }
    return source.Valid() ? Status::SUCCESS : Status::INVALID_STATE;
}

Status ModelExecutor::ApplyExternalMRoPERotary(const ForwardOptions& opts, bool is_prefill,
                                               const std::vector<std::size_t>& slot_starts)
{
    const auto rot_it = input_name_index_.find("rotary_cos_sin");
    if (rot_it == input_name_index_.end() || rot_it->second >= input_tensors_.size()) {
        return Status::SUCCESS;
    }
    const auto& rot_buf = input_tensors_[rot_it->second];
    if (!IsValidRotaryBuffer(rot_buf)) {
        return Status::INVALID_ARGUMENT;
    }
    Qwen4RotarySource source{};
    if (const Status st = ResolveRotarySource(opts, source); !st.ok()) {
        return st;
    }
    constexpr std::size_t kRowBytes = kQwen4RotaryWords * sizeof(uint16_t);
    const RotaryFillTarget target{source, static_cast<uint16_t*>(rot_buf->GetData()), rot_buf->GetSize() / kRowBytes,
                                  slot_starts.empty() ? 0u : slot_starts[0]};
    if (is_prefill && !opts.verify_mode) {
        if (const Status st = FillPrefillMRoPERotary(opts, target); !st.ok()) {
            return st;
        }
    } else {
        FillVerifyOrDecodeRotary(opts, slot_starts, target);
    }
    rot_buf->SetCacheStatus(0u);
    const auto grp_it = input_name_index_.find("group_rotary_cos_sin");
    if (grp_it != input_name_index_.end() && grp_it->second < input_tensors_.size() &&
        input_tensors_[grp_it->second] != nullptr) {
        return ApplyGroupMRoPERotary(input_tensors_[grp_it->second], opts, is_prefill, target);
    }
    return Status::SUCCESS;
}

Status ModelExecutor::ApplyRotaryPositions(const ForwardOptions& opts, bool is_prefill,
                                           const std::vector<std::size_t>& slot_starts)
{
    const bool has_external_rotary = input_name_index_.find("rotary_cos_sin") != input_name_index_.end();
    if (has_external_rotary) {
        if (const Status st = ApplyExternalMRoPERotary(opts, is_prefill, slot_starts); !st.ok()) {
            return st;
        }
    }
    const auto it = input_name_index_.find("position_ids");
    if (it == input_name_index_.end()) {
        if (has_external_rotary || (opts.rotary_positions == nullptr && opts.position_offsets == nullptr)) {
            return Status::SUCCESS;
        }
        return Status::INVALID_ARGUMENT;
    }
    if (opts.rotary_positions == nullptr && opts.position_offsets == nullptr &&
        (!opts.has_mrope_delta || opts.mrope_delta == 0)) {
        return Status::SUCCESS;
    }
    if (it->second >= input_tensors_.size()) {
        return Status::INVALID_ARGUMENT;
    }
    return UpdatePositionIdsBuffer(input_tensors_[it->second], opts);
}

namespace {

struct StaticMNativeKvBuffers {
    std::shared_ptr<ITensorBuffer> mask;
    std::shared_ptr<ITensorBuffer> pos;
    std::shared_ptr<ITensorBuffer> np;
    std::shared_ptr<ITensorBuffer> scatter;
    std::shared_ptr<ITensorBuffer> actual;
    size_t rows = 0;
    size_t kv_heads = 0;
};

bool HasExpectedBuffer(const std::shared_ptr<ITensorBuffer>& buf, DataType dtype, size_t expected_bytes)
{
    return buf && buf->GetData() && buf->GetTensorDesc().dataType == dtype && buf->GetSize() == expected_bytes;
}

bool ValidateStaticMNativeKv(const StaticMNativeKvBuffers& b, size_t capacity, size_t count, size_t start)
{
    if (count == 0 || count > b.rows || b.rows - count > capacity || start > capacity || count > capacity - start) {
        return false;
    }
    return HasExpectedBuffer(b.mask, DataType::BOOL, b.rows * capacity) &&
           HasExpectedBuffer(b.pos, DataType::INT32, b.rows * 4) &&
           HasExpectedBuffer(b.np, DataType::INT32, b.rows * 4) &&
           HasExpectedBuffer(b.scatter, DataType::INT32, b.rows * b.kv_heads * 3 * sizeof(int32_t)) &&
           HasExpectedBuffer(b.actual, DataType::FLOAT32, 4);
}

void FillStaticMNativeKvRows(const StaticMNativeKvBuffers& b, size_t capacity, size_t count, size_t start,
                             bool single_decode)
{
    auto* m = static_cast<uint8_t*>(b.mask->GetData());
    auto* positions = static_cast<int32_t*>(b.pos->GetData());
    auto* slots = static_cast<int32_t*>(b.np->GetData());
    auto* indices = static_cast<int32_t*>(b.scatter->GetData());
    for (size_t row = 0; row < b.rows; ++row) {
        const bool valid = row >= b.rows - count;
        const size_t absolute = valid ? start + row - (b.rows - count) : capacity - (b.rows - count) + row;
        const size_t slot = single_decode ? start : absolute;
        positions[row] = static_cast<int32_t>(absolute);
        slots[row] = static_cast<int32_t>(slot);
        if (valid) {
            static_cast<void>(memset_s(m + row * capacity, capacity, 0, absolute + 1));
        }
        for (size_t h = 0; h < b.kv_heads; ++h) {
            int32_t* dst = indices + (row * b.kv_heads + h) * 3;
            dst[0] = 0;
            dst[1] = static_cast<int32_t>(h);
            dst[2] = static_cast<int32_t>(slot);
        }
    }
}

} // namespace

Status ModelExecutor::AssembleStaticMNativeKv(const ForwardOptions& opts)
{
    if (opts.slots.size() != 1 || !pool_ || config_.num_attention_kv_heads <= 0) {
        return Status::INVALID_ARGUMENT;
    }
    const size_t capacity = static_cast<size_t>(config_.kv_cache_max_len);
    const size_t count = opts.chunk_len;
    const size_t start = pool_->TotalWritten(opts.slots[0]);
    auto tensor = [this](const char* name) {
        auto it = input_name_index_.find(name);
        return it == input_name_index_.end() ? std::shared_ptr<ITensorBuffer>{} : input_tensors_[it->second];
    };
    StaticMNativeKvBuffers b{tensor("attention_mask"),  tensor("position_ids"),      tensor("new_kv_cache_pos"),
                             tensor("scatter_indices"), tensor("kv_and_actual_m_1"), 0};
    if (!b.mask || capacity == 0 || b.mask->GetSize() % capacity != 0) {
        return Status::INVALID_ARGUMENT;
    }
    b.rows = b.mask->GetSize() / capacity;
    b.kv_heads = static_cast<size_t>(config_.num_attention_kv_heads);
    if (!ValidateStaticMNativeKv(b, capacity, count, start)) {
        return Status::INVALID_ARGUMENT;
    }
    auto* m = static_cast<uint8_t*>(b.mask->GetData());
    const bool single_decode = (count == 1);
    if (!single_decode || native_decode_mask_buffer_ != m) {
        static_cast<void>(memset_s(m, b.mask->GetSize(), 1, b.mask->GetSize()));
        native_decode_mask_buffer_ = single_decode ? m : nullptr;
    } else {
        static_cast<void>(memset_s(m + (b.rows - 1) * capacity, capacity, 1, capacity));
    }
    FillStaticMNativeKvRows(b, capacity, count, start, single_decode);
    *static_cast<float*>(b.actual->GetData()) = static_cast<float>(count);
    return opts.verify_mode ? Status::SUCCESS : pool_->Advance(opts.slots[0], count);
}

bool ModelExecutor::ShouldAssembleKvDeltaPrefill(const ForwardOptions& opts, bool kv_delta_mode) const
{
    if (ResolveInputAssembly(config_.graph_execution, config_.graph_role) != "kv_delta" || opts.verify_mode ||
        !kv_delta_mode) {
        return false;
    }
    auto it_m = input_name_index_.find("attention_mask");
    if (it_m == input_name_index_.end() || it_m->second >= input_tensors_.size() || !input_tensors_[it_m->second]) {
        return false;
    }
    const auto& mt = input_tensors_[it_m->second];
    const std::size_t eb = DataTypeElemSize(mt->GetTensorDesc().dataType);
    const std::size_t km = pool_ ? static_cast<std::size_t>(pool_->kv_cache_max_len()) : 0;
    return eb > 0 && km > 0 && (mt->GetSize() / (km * eb)) > 1;
}

Status ModelExecutor::AssembleKvDeltaPrefill(const ForwardOptions& opts, std::size_t abs_start_before,
                                             std::size_t* src_row_offset)
{
    auto it_mask = input_name_index_.find("attention_mask");
    auto it_pos = input_name_index_.find("position_ids");
    if (opts.slots.size() != 1 || it_pos == input_name_index_.end() || it_pos->second >= input_tensors_.size() ||
        !input_tensors_[it_pos->second]) {
        return Status::INVALID_ARGUMENT;
    }
    const auto& mask_t = input_tensors_[it_mask->second];
    const auto& pos_t = input_tensors_[it_pos->second];
    const std::size_t kv_max = static_cast<std::size_t>(pool_->kv_cache_max_len());
    const DataType mask_dt = mask_t->GetTensorDesc().dataType;
    const std::size_t elem_bytes = DataTypeElemSize(mask_dt);
    const std::size_t mask_rows = mask_t->GetSize() / (kv_max * elem_bytes);
    if (opts.chunk_len == 0 || opts.chunk_len > mask_rows || !mask_t->GetData() || !pos_t->GetData() ||
        pos_t->GetTensorDesc().dataType != DataType::INT32 || pos_t->GetSize() < mask_rows * sizeof(int32_t) ||
        mask_t->GetSize() != mask_rows * kv_max * elem_bytes) {
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t first = mask_rows - opts.chunk_len;
    *src_row_offset = first;
    auto* positions = static_cast<int32_t*>(pos_t->GetData());
    for (std::size_t r = 0; r < mask_rows; ++r) {
        const std::size_t raw = (r < first) ? (abs_start_before + opts.chunk_len + r) :
                                              (abs_start_before + (r - first));
        positions[r] = static_cast<int32_t>((r < first) ? std::min(kv_max - 1, raw) : raw);
    }
    const KvDeltaMaskRange range{mask_rows, first, kv_max, abs_start_before};
    if (mask_dt == DataType::BOOL || mask_dt == DataType::UINT8 || mask_dt == DataType::INT8) {
        FillKvDeltaPrefillMask<uint8_t>(static_cast<uint8_t*>(mask_t->GetData()), range, 0, 1, *pool_);
    } else if (mask_dt == DataType::FLOAT16) {
        const uint16_t blk = FloatToHalfBits(-std::numeric_limits<float>::infinity());
        FillKvDeltaPrefillMask<uint16_t>(static_cast<uint16_t*>(mask_t->GetData()), range, static_cast<uint16_t>(0),
                                         blk, *pool_);
    } else if (mask_dt == DataType::FLOAT32) {
        FillKvDeltaPrefillMask<float>(static_cast<float*>(mask_t->GetData()), range, 0.0f, -FLT_MAX, *pool_);
    } else {
        return Status::INVALID_ARGUMENT;
    }
    return pool_->Advance(opts.slots[0], opts.chunk_len);
}

namespace {

void MarkInplaceKvOutputsResident(const GraphProfile* profile,
                                  const std::vector<std::array<std::size_t, 3>>& kv_delta_slots,
                                  const std::vector<std::shared_ptr<ITensorBuffer>>& outputs)
{
    if (!profile || !profile->inplace_kv) {
        return;
    }
    for (const auto& slot : kv_delta_slots) {
        const std::size_t out_idx = slot[0];
        if (out_idx < outputs.size() && out_idx < profile->outputs.size() && !profile->outputs[out_idx].cpu_read &&
            outputs[out_idx] && outputs[out_idx]->GetCacheStatus() != 4) {
            static_cast<void>(hiai::PrepareDeviceResidentKv(outputs[out_idx]));
        }
    }
}

} // namespace

Status ModelExecutor::PrepareResidentKvInputs(bool kv_delta_mode)
{
    const auto role_profile = config_.graph_execution.profiles.find(config_.graph_role);
    const GraphProfile* profile = role_profile == config_.graph_execution.profiles.end() ? nullptr :
                                                                                           &role_profile->second;
    const std::string policy = profile ? profile->resident_kv : "off";
    if (policy == "off") {
        return Status::SUCCESS;
    }
    bool resident = native_resident_kv_.size() == kv_input_slots_.size();
    for (std::size_t i = 0; resident && i < kv_input_slots_.size(); ++i) {
        resident = native_resident_kv_[i] == input_tensors_[kv_input_slots_[i][0]].get();
    }
    if (resident || kv_input_slots_.empty()) {
        return Status::SUCCESS;
    }
    if (policy == "required") {
        native_resident_kv_.clear();
        for (const auto& slot : kv_input_slots_) {
            const auto cache_status = hiai::PrepareDeviceResidentKv(input_tensors_[slot[0]]);
            if (cache_status != hiai::SUCCESS) {
                return map_backend_status(cache_status);
            }
            native_resident_kv_.push_back(input_tensors_[slot[0]].get());
        }
        MarkInplaceKvOutputsResident(profile, kv_delta_output_slots_, output_tensors_);
        kv_delta_resident_ = kv_delta_mode;
        return Status::SUCCESS;
    }
    native_resident_kv_.clear();
    if (input_tensors_[kv_input_slots_[0][0]]->GetCacheStatus() == 4) {
        for (const auto& slot : kv_input_slots_) {
            native_resident_kv_.push_back(input_tensors_[slot[0]].get());
        }
        kv_delta_resident_ = false;
        return Status::SUCCESS;
    }
    for (const auto& slot : kv_input_slots_) {
        if (hiai::PrepareDeviceResidentKv(input_tensors_[slot[0]]) != hiai::SUCCESS) {
            native_resident_kv_.clear();
            kv_delta_resident_ = false;
            return Status::SUCCESS;
        }
        native_resident_kv_.push_back(input_tensors_[slot[0]].get());
    }
    MarkInplaceKvOutputsResident(profile, kv_delta_output_slots_, output_tensors_);
    kv_delta_resident_ = true;
    return Status::SUCCESS;
}

Status ModelExecutor::SyncForwardOutputs(hiai::Status be_st, bool guarded_greedy) const
{
    const GraphProfile* profile = active_profile_;
    if (!profile) {
        const auto found = config_.graph_execution.profiles.find(config_.graph_role);
        profile = found == config_.graph_execution.profiles.end() ? nullptr : &found->second;
    }
    if (!profile || be_st != hiai::SUCCESS || output_tensors_.empty()) {
        return Status::SUCCESS;
    }
    const bool read_guarded = guarded_greedy && guarded_mode_input_index_ != SIZE_MAX;
    const bool skip_logits_sync = read_guarded && !DebugDumpEnabled();
    for (std::size_t index = 0; index < output_tensors_.size(); ++index) {
        const bool logits = !skip_logits_sync &&
                            std::find(logits_indices_.begin(), logits_indices_.end(), index) != logits_indices_.end();
        const bool tap = output_descs_[index].tensorName.compare(0, 4, "tap_") == 0;
        bool is_value = false;
        const bool delta = !profile->inplace_kv &&
                           (ParseKvDeltaOutputLayer(output_descs_[index].tensorName, &is_value) >= 0);
        const bool guarded = read_guarded &&
                             (index == guarded_token_output_index_ || index == guarded_valid_output_index_);
        if (!OutputNeedsCpuRead(profile, index, logits || tap || delta || guarded)) {
            continue;
        }
        const auto read_status = hiai::SyncTensorForCpuRead(output_tensors_[index]);
        if (read_status != hiai::SUCCESS) {
            return map_backend_status(read_status);
        }
    }
    return Status::SUCCESS;
}

Status ModelExecutor::AssembleForwardInputs(const ForwardOptions& opts, bool is_prefill, bool kv_delta_mode,
                                            std::size_t abs_start_before, std::size_t* kv_delta_src_row_offset)
{
    if (ResolveInputAssembly(config_.graph_execution, config_.graph_role) == "static_m_native_kv") {
        return AssembleStaticMNativeKv(opts);
    }
    if (ShouldAssembleKvDeltaPrefill(opts, kv_delta_mode)) {
        return AssembleKvDeltaPrefill(opts, abs_start_before, kv_delta_src_row_offset);
    }
    if (opts.verify_mode) {
        if (opts.slots.size() != 1) {
            return Status::INVALID_ARGUMENT;
        }
        if (!opts.tree_parents.empty()) {
            const InputAssembler::TreeVerifySpec tree_spec{opts.slots[0], opts.chunk_len, &opts.tree_parents,
                                                           &opts.tree_depths, kv_delta_mode};
            return assembler_->AssembleVerifyTree(tree_spec, input_tensors_, input_name_index_);
        }
        return assembler_->AssembleVerify(opts.slots[0], opts.chunk_len, input_tensors_, input_name_index_,
                                          kv_delta_mode);
    }
    if (is_prefill) {
        const InputAssembler::PrefillAssembleFlags flags{kv_delta_mode, skip_decode_mask_};
        return (opts.slots.size() == 1) ? assembler_->AssemblePrefill(opts.slots[0], opts.chunk_len, input_tensors_,
                                                                      input_name_index_, flags) :
                                          Status::INVALID_ARGUMENT;
    }
    return assembler_->AssembleDecode(opts.slots, input_tensors_, input_name_index_, kv_delta_mode, skip_decode_mask_);
}

namespace {

const char* ForwardDumpMode(bool verify_mode, bool is_prefill)
{
    if (verify_mode) {
        return "verify";
    }
    return is_prefill ? "prefill" : "decode";
}

} // namespace

Status ModelExecutor::ApplyForwardControls(const ForwardOptions& opts, bool is_prefill,
                                           const std::vector<std::size_t>& slot_starts)
{
    if (const auto status = ConfigureGuardedGreedy(opts.guarded_greedy); !status.ok()) {
        return status;
    }
    return ApplyRotaryPositions(opts, is_prefill, slot_starts);
}

std::vector<std::size_t> ModelExecutor::CollectSlotStarts(const std::vector<SlotId>& slots) const
{
    std::vector<std::size_t> slot_starts(slots.size(), 0);
    if (!pool_) {
        return slot_starts;
    }
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] >= 0) {
            slot_starts[i] = pool_->TotalWritten(slots[i]);
        }
    }
    return slot_starts;
}

void ModelExecutor::LogAndDumpForwardInputs(const ForwardOptions& opts, bool is_prefill, const char*& dump_mode,
                                            std::size_t& dump_round)
{
    if (dfx_) {
        static_cast<void>(dfx_->OnForwardStart(input_tensors_, opts.slots, opts.dump));
    }
    if (DebugDumpEnabled() && ResolveInputAssembly(config_.graph_execution, config_.graph_role) == "standard") {
        LogForwardTensors("inputs", "input", input_tensors_);
        LogForwardTensors("outputs", "output", output_tensors_);
    }
    dump_mode = ForwardDumpMode(opts.verify_mode, is_prefill);
    dump_round = NextDumpRound();
    DebugDumpTensors(input_tensors_, "in", dump_mode, dump_round, pool_);
}

Status ModelExecutor::ForwardImpl(const ForwardOptions& opts, bool isPrefill)
{
    if (!static_cast<bool>(*this)) {
        return Status::FAILURE;
    }
    if (opts.slots.empty() || output_tensors_.empty()) {
        return opts.slots.empty() ? Status::INVALID_ARGUMENT : Status::INVALID_STATE;
    }
    std::lock_guard<std::mutex> lk(forward_mutex_);
    const bool kv_delta_mode = HasKvDeltaOutputs();
    const std::vector<std::size_t> slot_starts = CollectSlotStarts(opts.slots);
    const std::size_t abs_start_before = slot_starts.empty() ? 0 : slot_starts[0];
    std::size_t kv_delta_src_row_offset = 0;
    if (const Status st = AssembleForwardInputs(opts, isPrefill, kv_delta_mode, abs_start_before,
                                                &kv_delta_src_row_offset);
        !st.ok()) {
        return st;
    }
    if (const auto status = ApplyForwardControls(opts, isPrefill, slot_starts); !status.ok()) {
        return status;
    }
    const char* dump_mode = nullptr;
    std::size_t dump_round = 0;
    LogAndDumpForwardInputs(opts, isPrefill, dump_mode, dump_round);
    if (const Status ready_st = PrepareForwardRunReadyLocked(kv_delta_mode, abs_start_before, opts.chunk_len);
        !ready_st.ok()) {
        return ready_st;
    }
    if (mega_verify_ != nullptr) {
        const Status run_st = mega_verify_->RunStep();
        if (!run_st.ok()) {
            return run_st;
        }
        return SyncForwardOutputs(hiai::SUCCESS, opts.guarded_greedy);
    }
    const auto be_st = RunLoadedGraph();
    if (const Status sync_st = SyncForwardOutputs(be_st, opts.guarded_greedy); !sync_st.ok()) {
        return sync_st;
    }
    if (be_st == hiai::SUCCESS) {
        PostRunSync();
    }
    DebugDumpTensors(output_tensors_, "out", dump_mode, dump_round, pool_);
    if (dfx_) {
        static_cast<void>(dfx_->OnForwardEnd(output_tensors_[0], 0.0));
    }
    const Status mapped = map_backend_status(be_st);
    if (!mapped.ok()) {
        CANN_LLM_LOGE("executor.forward: backend Run failed (st=%d)", static_cast<int>(be_st));
        return mapped;
    }
    return kv_delta_mode && !opts.verify_mode && !HasInplaceKv(config_.graph_execution, config_.graph_role) ?
               CommitKvDelta(abs_start_before, opts.chunk_len, kv_delta_src_row_offset) :
               mapped;
}

namespace {

bool HostProfileEnabled() noexcept
{
    static const bool enabled = []() {
        const char* v = std::getenv("CANN_LLM_PROFILE_HOST");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

std::string SummarizeNonNopTensors(const std::vector<hiai::NDTensorDesc>& descs,
                                   const std::vector<std::shared_ptr<ITensorBuffer>>& tensors, std::size_t& cnt,
                                   std::size_t& bytes)
{
    cnt = 0;
    bytes = 0;
    std::string names;
    std::size_t shown = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (!t || t->GetCacheStatus() == 4u) {
            continue;
        }
        ++cnt;
        bytes += t->GetSize();
        if (shown < 12u) {
            if (!names.empty()) {
                names += ", ";
            }
            const std::string nm = (i < descs.size() && !descs[i].tensorName.empty()) ? descs[i].tensorName :
                                                                                        ("#" + std::to_string(i));
            names += nm + "(" + std::to_string(t->GetSize()) +
                     "B,cs=" + std::to_string(static_cast<unsigned>(t->GetCacheStatus())) + ")";
            ++shown;
        }
    }
    return names;
}

} // namespace

void ModelExecutor::LogNonNopTensorsOnce(std::size_t call_idx) const
{
    if (call_idx != 1u) {
        return;
    }
    std::size_t in_cnt = 0;
    std::size_t in_bytes = 0;
    std::size_t out_cnt = 0;
    std::size_t out_bytes = 0;
    const std::string in_names = SummarizeNonNopTensors(input_descs_, input_tensors_, in_cnt, in_bytes);
    const std::string out_names = SummarizeNonNopTensors(output_descs_, output_tensors_, out_cnt, out_bytes);
    CANN_LLM_LOGI("perf.executor.non_nop: role=%s in=%zu/%zu(%zuB)[%s] out=%zu/%zu(%zuB)[%s]",
                  config_.graph_role.empty() ? "raw" : config_.graph_role.c_str(), in_cnt, input_tensors_.size(),
                  in_bytes, in_names.c_str(), out_cnt, output_tensors_.size(), out_bytes, out_names.c_str());
}

Status ModelExecutor::ForwardRaw()
{
    kv_delta_resident_ = false;
    if (mega_verify_ != nullptr) {
        std::lock_guard<std::mutex> lk(forward_mutex_);
        return mega_verify_->RunStep();
    }
    if (!model_manager_ || output_tensors_.empty()) {
        return !model_manager_ ? Status::FAILURE : Status::INVALID_STATE;
    }
    std::lock_guard<std::mutex> lk(forward_mutex_);
    const bool prof = HostProfileEnabled();
    const int64_t t0 = prof ? NowUs() : 0;
    const std::size_t dump_round = NextDumpRound();
    DebugDumpTensors(input_tensors_, "in", "raw", dump_round, pool_);
    if (const Status ready_st = PrepareRawRunReadyLocked(); !ready_st.ok()) {
        return ready_st;
    }
    const int64_t t_pre = prof ? NowUs() : 0;
    const auto be_st = RunLoadedGraph();
    const int64_t t_run = prof ? NowUs() : 0;
    if (active_profile_ != nullptr) {
        if (const Status sync_st = SyncForwardOutputs(be_st); !sync_st.ok()) {
            return sync_st;
        }
    }
    const int64_t t_sout = prof ? NowUs() : 0;
    if (be_st == hiai::SUCCESS) {
        PostRunSync();
    }
    const int64_t t_post = prof ? NowUs() : 0;
    if (prof) {
        last_raw_profile_.pre_us = t_pre - t0;
        last_raw_profile_.run_us = t_run - t_pre;
        last_raw_profile_.sync_out_us = t_sout - t_run;
        last_raw_profile_.post_run_us = t_post - t_sout;
        LogNonNopTensorsOnce(raw_prof_calls_);
        ++raw_prof_calls_;
    }
    DebugDumpTensors(output_tensors_, "out", "raw", dump_round, pool_);
    const Status mapped = map_backend_status(be_st);
    if (!mapped.ok()) {
        CANN_LLM_LOGE("executor.forward_raw: backend Run failed (st=%d)", static_cast<int>(be_st));
    }
    return mapped;
}

bool ModelExecutor::SupportsAsyncRaw() const noexcept
{
    return model_manager_ != nullptr && model_manager_->SupportsAsyncRun();
}

Status ModelExecutor::CompleteRawRun(hiai::Status be_st, const RawRunTiming& timing, const char* log_tag)
{
    const int64_t t_run = timing.prof ? NowUs() : 0;
    if (active_profile_ != nullptr) {
        if (const Status sync_st = SyncForwardOutputs(be_st); !sync_st.ok()) {
            return sync_st;
        }
    }
    const int64_t t_sout = timing.prof ? NowUs() : 0;
    if (be_st == hiai::SUCCESS) {
        PostRunSync();
    }
    const int64_t t_post = timing.prof ? NowUs() : 0;
    if (timing.prof) {
        last_raw_profile_.pre_us = timing.t_pre - timing.t0;
        last_raw_profile_.run_us = t_run - timing.t_pre;
        last_raw_profile_.sync_out_us = t_sout - t_run;
        last_raw_profile_.post_run_us = t_post - t_sout;
        LogNonNopTensorsOnce(raw_prof_calls_);
        ++raw_prof_calls_;
    }
    DebugDumpTensors(output_tensors_, "out", "raw", timing.dump_round, pool_);
    const Status mapped = map_backend_status(be_st);
    if (!mapped.ok()) {
        CANN_LLM_LOGE("%s (st=%d)", log_tag, static_cast<int>(be_st));
    }
    return mapped;
}

Status ModelExecutor::TryLaunchRawAsync(int32_t timeout_ms, const RawRunTiming& timing, bool& launched)
{
    launched = false;
    if (tail_manager_ || !model_manager_->SupportsAsyncRun()) {
        return Status::SUCCESS;
    }
    const auto be_st = model_manager_->RunAsync(input_tensors_, output_tensors_, timeout_ms);
    if (be_st == hiai::SUCCESS) {
        async_raw_in_flight_ = true;
        async_raw_sync_fallback_ = false;
        async_raw_prof_ = timing.prof;
        async_raw_t0_ = timing.t0;
        async_raw_t_pre_ = timing.t_pre;
        async_raw_dump_round_ = timing.dump_round;
        launched = true;
        return Status::SUCCESS;
    }
    if (be_st == hiai::UNSUPPORTED) {
        return Status::SUCCESS;
    }
    if (active_profile_ != nullptr) {
        static_cast<void>(SyncForwardOutputs(be_st));
    }
    const Status mapped = map_backend_status(be_st);
    CANN_LLM_LOGE("executor.forward_raw_async: backend RunAsync failed (st=%d)", static_cast<int>(be_st));
    return mapped;
}

Status ModelExecutor::ForwardRawAsync(int32_t timeout_ms)
{
    kv_delta_resident_ = false;
    if (mega_verify_ != nullptr) {
        std::lock_guard<std::mutex> lk(forward_mutex_);
        const Status st = mega_verify_->RunStep();
        if (!st.ok()) {
            return st;
        }
        async_raw_in_flight_ = true;
        async_raw_sync_fallback_ = true;
        async_raw_fallback_status_ = Status::SUCCESS;
        return Status::SUCCESS;
    }
    if (!model_manager_ || output_tensors_.empty()) {
        return !model_manager_ ? Status::FAILURE : Status::INVALID_STATE;
    }
    std::lock_guard<std::mutex> lk(forward_mutex_);
    if (async_raw_in_flight_) {
        CANN_LLM_LOGE("executor.forward_raw_async: previous async run still in flight");
        return Status::INVALID_STATE;
    }
    const bool prof = HostProfileEnabled();
    const int64_t t0 = prof ? NowUs() : 0;
    const std::size_t dump_round = NextDumpRound();
    DebugDumpTensors(input_tensors_, "in", "raw", dump_round, pool_);
    if (const Status ready_st = PrepareRawRunReadyLocked(); !ready_st.ok()) {
        return ready_st;
    }
    const RawRunTiming timing{prof, t0, prof ? NowUs() : 0, dump_round};
    bool launched = false;
    if (const Status launch_st = TryLaunchRawAsync(timeout_ms, timing, launched); !launch_st.ok() || launched) {
        return launch_st;
    }
    // Transparent synchronous fallback when async is disabled or unsupported.
    const auto be_st = RunLoadedGraph();
    const Status mapped = CompleteRawRun(be_st, timing, "executor.forward_raw_async: sync fallback Run failed");
    if (!mapped.ok()) {
        return mapped;
    }
    async_raw_in_flight_ = true;
    async_raw_sync_fallback_ = true;
    async_raw_fallback_status_ = mapped;
    return Status::SUCCESS;
}

Status ModelExecutor::WaitRawAsync()
{
    std::lock_guard<std::mutex> lk(forward_mutex_);
    if (!async_raw_in_flight_) {
        return Status::SUCCESS;
    }
    async_raw_in_flight_ = false;
    if (async_raw_sync_fallback_) {
        async_raw_sync_fallback_ = false;
        return async_raw_fallback_status_;
    }
    if (!model_manager_) {
        return Status::FAILURE;
    }
    const auto be_st = model_manager_->WaitAsync();
    const bool prof = async_raw_prof_;
    const int64_t t_run = prof ? NowUs() : 0;
    if (active_profile_ != nullptr) {
        if (const Status sync_st = SyncForwardOutputs(be_st); !sync_st.ok()) {
            return sync_st;
        }
    }
    const int64_t t_sout = prof ? NowUs() : 0;
    if (be_st == hiai::SUCCESS) {
        PostRunSync();
    }
    const int64_t t_post = prof ? NowUs() : 0;
    if (prof) {
        last_raw_profile_.pre_us = async_raw_t_pre_ - async_raw_t0_;
        last_raw_profile_.run_us = t_run - async_raw_t_pre_;
        last_raw_profile_.sync_out_us = t_sout - t_run;
        last_raw_profile_.post_run_us = t_post - t_sout;
        LogNonNopTensorsOnce(raw_prof_calls_);
        ++raw_prof_calls_;
    }
    DebugDumpTensors(output_tensors_, "out", "raw", async_raw_dump_round_, pool_);
    const Status mapped = map_backend_status(be_st);
    if (!mapped.ok()) {
        CANN_LLM_LOGE("executor.wait_raw_async: backend WaitAsync failed (st=%d)", static_cast<int>(be_st));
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
    if (guarded_mode_input_index_ == SIZE_MAX) {
        return Status::SUCCESS;
    }
    if (guarded_token_output_index_ >= output_tensors_.size() ||
        guarded_valid_output_index_ >= output_tensors_.size() || !output_tensors_[guarded_token_output_index_] ||
        !output_tensors_[guarded_valid_output_index_]) {
        return Status::INVALID_STATE;
    }
    const auto* result = static_cast<const int32_t*>(output_tensors_[guarded_token_output_index_]->GetData());
    const auto* valid = static_cast<const int32_t*>(output_tensors_[guarded_valid_output_index_]->GetData());
    if (!result || !valid) {
        return Status::INVALID_STATE;
    }
    if (*valid == 0) {
        return Status::SUCCESS;
    }
    const int64_t vocab_limit = (config_.vocab_size > 0) ? static_cast<int64_t>(config_.vocab_size) :
                                                           std::numeric_limits<int32_t>::max();
    if (*valid != 1 || result[0] < 0 || static_cast<int64_t>(result[0]) >= vocab_limit) {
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
    return logits_index_ < output_tensors_.size() ? output_tensors_[logits_index_] : nullptr;
}

std::vector<std::shared_ptr<ITensorBuffer>> ModelExecutor::LogitsShards() const
{
    std::vector<std::shared_ptr<ITensorBuffer>> shards;
    if (!logits_indices_.empty()) {
        shards.reserve(logits_indices_.size());
        for (std::size_t idx : logits_indices_) {
            if (idx < output_tensors_.size() && output_tensors_[idx]) {
                shards.push_back(output_tensors_[idx]);
            }
        }
        return shards;
    }
    if (auto l = Logits()) {
        shards.push_back(std::move(l));
    }
    return shards;
}

namespace {

void CopyAndCleanKvDelta(uint8_t* dst_ptr, const uint8_t* src_ptr, std::size_t bytes, bool clean_cpu_cache,
                         std::size_t cache_line)
{
    static_cast<void>(memcpy_s(dst_ptr, bytes, src_ptr, bytes));
#if defined(__aarch64__)
    if (clean_cpu_cache) {
        CleanCpuCacheRange(dst_ptr, bytes, cache_line);
    }
#else
    static_cast<void>(clean_cpu_cache);
    static_cast<void>(cache_line);
#endif
}

Status ScatterSingleKvDelta(const KvCachePool& pool, ITensorBuffer& src_buf, ITensorBuffer& dst_buf,
                            const ModelExecutor::KvDeltaScatterRange& range, std::size_t cache_line)
{
    const auto& src_desc = src_buf.GetTensorDesc();
    const auto& dst_desc = dst_buf.GetTensorDesc();
    if (src_desc.dims.size() != 4 || dst_desc.dims.size() != 4) {
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t kv_heads = static_cast<std::size_t>(src_desc.dims[1]);
    const std::size_t src_seq = static_cast<std::size_t>(src_desc.dims[2]);
    const std::size_t head_dim = static_cast<std::size_t>(src_desc.dims[3]);
    const std::size_t dst_cap = static_cast<std::size_t>(dst_desc.dims[2]);
    if (range.src_row_offset > src_seq || range.num_rows > (src_seq - range.src_row_offset) ||
        kv_heads != static_cast<std::size_t>(dst_desc.dims[1]) ||
        head_dim != static_cast<std::size_t>(dst_desc.dims[3])) {
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t elem_bytes = (src_desc.dataType == DataType::FLOAT32) ? sizeof(float) : sizeof(uint16_t);
    const std::size_t row_bytes = head_dim * elem_bytes;
    const auto* src_base = static_cast<const uint8_t*>(src_buf.GetData());
    auto* dst_base = static_cast<uint8_t*>(dst_buf.GetData());
    const bool linear_contiguous = (range.abs_start <= dst_cap) && (range.num_rows <= dst_cap - range.abs_start) &&
                                   (pool.MapSlot(range.abs_start) == range.abs_start) &&
                                   (pool.MapSlot(range.abs_start + range.num_rows - 1) ==
                                    range.abs_start + range.num_rows - 1);
    for (std::size_t h = 0; h < kv_heads; ++h) {
        const uint8_t* src_head = src_base + h * src_seq * row_bytes;
        uint8_t* dst_head = dst_base + h * dst_cap * row_bytes;
        if (linear_contiguous) {
            CopyAndCleanKvDelta(dst_head + range.abs_start * row_bytes, src_head + range.src_row_offset * row_bytes,
                                range.num_rows * row_bytes, range.clean_cpu_cache, cache_line);
            continue;
        }
        for (std::size_t r = 0; r < range.num_rows; ++r) {
            const std::size_t phys_pos = pool.MapSlot(range.abs_start + r);
            if (phys_pos >= dst_cap) {
                return Status::INVALID_ARGUMENT;
            }
            CopyAndCleanKvDelta(dst_head + phys_pos * row_bytes, src_head + (range.src_row_offset + r) * row_bytes,
                                row_bytes, range.clean_cpu_cache, cache_line);
        }
    }
    return Status::SUCCESS;
}

Status ScatterSingleKvDeltaRows(const KvCachePool& pool, ITensorBuffer& src_buf, ITensorBuffer& dst_buf,
                                const ModelExecutor::KvDeltaSparseRows& sparse, std::size_t cache_line)
{
    const auto& src_desc = src_buf.GetTensorDesc();
    const auto& dst_desc = dst_buf.GetTensorDesc();
    if (src_desc.dims.size() != 4 || dst_desc.dims.size() != 4 || !sparse.src_rows) {
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t kv_heads = static_cast<std::size_t>(src_desc.dims[1]);
    const std::size_t src_seq = static_cast<std::size_t>(src_desc.dims[2]);
    const std::size_t head_dim = static_cast<std::size_t>(src_desc.dims[3]);
    const std::size_t dst_cap = static_cast<std::size_t>(dst_desc.dims[2]);
    if (kv_heads != static_cast<std::size_t>(dst_desc.dims[1]) ||
        head_dim != static_cast<std::size_t>(dst_desc.dims[3])) {
        return Status::INVALID_ARGUMENT;
    }
    for (int32_t row_idx : *sparse.src_rows) {
        if (row_idx < 0 || static_cast<std::size_t>(row_idx) >= src_seq) {
            return Status::INVALID_ARGUMENT;
        }
    }
    const std::size_t elem_bytes = (src_desc.dataType == DataType::FLOAT32) ? sizeof(float) : sizeof(uint16_t);
    const std::size_t row_bytes = head_dim * elem_bytes;
    const auto* src_base = static_cast<const uint8_t*>(src_buf.GetData());
    auto* dst_base = static_cast<uint8_t*>(dst_buf.GetData());
    for (std::size_t h = 0; h < kv_heads; ++h) {
        const uint8_t* src_head = src_base + h * src_seq * row_bytes;
        uint8_t* dst_head = dst_base + h * dst_cap * row_bytes;
        for (std::size_t i = 0; i < sparse.src_rows->size(); ++i) {
            const std::size_t phys_pos = pool.MapSlot(sparse.abs_start + i);
            if (phys_pos >= dst_cap) {
                return Status::INVALID_ARGUMENT;
            }
            const auto src_r = static_cast<std::size_t>((*sparse.src_rows)[i]);
            CopyAndCleanKvDelta(dst_head + phys_pos * row_bytes, src_head + src_r * row_bytes, row_bytes,
                                sparse.clean_cpu_cache, cache_line);
        }
    }
    return Status::SUCCESS;
}

#if defined(__aarch64__)
void PrefetchKvPoolTarget(const KvCachePool& pool, ITensorBuffer* dst_t, std::size_t abs_start)
{
    if (!dst_t || !dst_t->GetData()) {
        return;
    }
    const auto& desc = dst_t->GetTensorDesc();
    if (desc.dims.size() != 4) {
        return;
    }
    const std::size_t kv_heads = static_cast<std::size_t>(desc.dims[1]);
    const std::size_t dst_cap = static_cast<std::size_t>(desc.dims[2]);
    const std::size_t head_dim = static_cast<std::size_t>(desc.dims[3]);
    const std::size_t elem_bytes = (desc.dataType == DataType::FLOAT32) ? sizeof(float) : sizeof(uint16_t);
    const std::size_t row_bytes = head_dim * elem_bytes;
    const std::size_t phys_pos = pool.MapSlot(abs_start);
    if (phys_pos >= dst_cap) {
        return;
    }
    const auto* base = static_cast<const uint8_t*>(dst_t->GetData());
    for (std::size_t h = 0; h < kv_heads; ++h) {
        const uint8_t* p = base + (h * dst_cap + phys_pos) * row_bytes;
        __builtin_prefetch(p, 1, 1);
        if (row_bytes > 64U) {
            __builtin_prefetch(p + 64U, 1, 1);
        }
    }
}
#endif

} // namespace

Status ModelExecutor::ScatterKvDeltaToPool(const KvCachePool& pool,
                                           const std::vector<std::shared_ptr<ITensorBuffer>>& delta_outputs,
                                           const std::vector<std::array<std::size_t, 3>>& delta_slots,
                                           const KvDeltaScatterRange& range)
{
    if (delta_slots.empty() || range.num_rows == 0) {
        return Status::SUCCESS;
    }
    if (pool.kv_cache_max_len() <= 0) {
        return Status::INVALID_STATE;
    }
#if defined(__aarch64__)
    const std::size_t cache_line = range.clean_cpu_cache ? ReadCacheLineSize() : 0;
#else
    const std::size_t cache_line = 0;
#endif
    for (std::size_t s_idx = 0; s_idx < delta_slots.size(); ++s_idx) {
#if defined(__aarch64__)
        if (s_idx + 2U < delta_slots.size()) {
            const auto& pf_e = delta_slots[s_idx + 2U];
            const auto pf_t = (pf_e[2] != 0) ? pool.VTensor(static_cast<int>(pf_e[1])) :
                                               pool.KTensor(static_cast<int>(pf_e[1]));
            PrefetchKvPoolTarget(pool, pf_t.get(), range.abs_start);
        }
#endif
        const auto& entry = delta_slots[s_idx];
        const std::size_t out_idx = entry[0];
        const int layer = static_cast<int>(entry[1]);
        const bool is_value = (entry[2] != 0);
        if (out_idx >= delta_outputs.size() || !delta_outputs[out_idx] || !delta_outputs[out_idx]->GetData()) {
            return Status::INVALID_STATE;
        }
        auto dst_t = is_value ? pool.VTensor(layer) : pool.KTensor(layer);
        if (!dst_t || !dst_t->GetData()) {
            return Status::INVALID_STATE;
        }
        if (const Status st = ScatterSingleKvDelta(pool, *delta_outputs[out_idx], *dst_t, range, cache_line);
            !st.ok()) {
            return st;
        }
    }
#if defined(__aarch64__)
    if (range.clean_cpu_cache) {
        __asm__ volatile("dsb sy" : : : "memory");
    }
#endif
    return Status::SUCCESS;
}

Status ModelExecutor::CommitKvDelta(std::size_t abs_start, std::size_t num_rows, std::size_t src_row_offset) const
{
    if (kv_delta_output_slots_.empty() || num_rows == 0) {
        return Status::SUCCESS;
    }
    if (!pool_) {
        return Status::INVALID_STATE;
    }
    const KvDeltaScatterRange range{abs_start, num_rows, src_row_offset, kv_delta_resident_};
    return ScatterKvDeltaToPool(*pool_, output_tensors_, kv_delta_output_slots_, range);
}

Status ModelExecutor::ScatterKvDeltaRowsToPool(const KvCachePool& pool,
                                               const std::vector<std::shared_ptr<ITensorBuffer>>& delta_outputs,
                                               const std::vector<std::array<std::size_t, 3>>& delta_slots,
                                               const KvDeltaSparseRows& sparse)
{
    if (delta_slots.empty() || !sparse.src_rows || sparse.src_rows->empty()) {
        return Status::SUCCESS;
    }
    if (pool.kv_cache_max_len() <= 0) {
        return Status::INVALID_STATE;
    }
#if defined(__aarch64__)
    const std::size_t cache_line = sparse.clean_cpu_cache ? ReadCacheLineSize() : 0;
#else
    const std::size_t cache_line = 0;
#endif
    for (std::size_t s_idx = 0; s_idx < delta_slots.size(); ++s_idx) {
#if defined(__aarch64__)
        if (s_idx + 2U < delta_slots.size()) {
            const auto& pf_e = delta_slots[s_idx + 2U];
            const auto pf_t = (pf_e[2] != 0) ? pool.VTensor(static_cast<int>(pf_e[1])) :
                                               pool.KTensor(static_cast<int>(pf_e[1]));
            PrefetchKvPoolTarget(pool, pf_t.get(), sparse.abs_start);
        }
#endif
        const auto& entry = delta_slots[s_idx];
        const std::size_t out_idx = entry[0];
        const int layer = static_cast<int>(entry[1]);
        const bool is_value = (entry[2] != 0);
        if (out_idx >= delta_outputs.size() || !delta_outputs[out_idx] || !delta_outputs[out_idx]->GetData()) {
            return Status::INVALID_STATE;
        }
        auto dst_t = is_value ? pool.VTensor(layer) : pool.KTensor(layer);
        if (!dst_t || !dst_t->GetData()) {
            return Status::INVALID_STATE;
        }
        if (const Status st = ScatterSingleKvDeltaRows(pool, *delta_outputs[out_idx], *dst_t, sparse, cache_line);
            !st.ok()) {
            return st;
        }
    }
#if defined(__aarch64__)
    if (sparse.clean_cpu_cache) {
        __asm__ volatile("dsb sy" : : : "memory");
    }
#endif
    return Status::SUCCESS;
}

Status ModelExecutor::CommitKvDeltaRows(std::size_t abs_start, const std::vector<int32_t>& src_rows) const
{
    if (kv_delta_output_slots_.empty() || src_rows.empty()) {
        return Status::SUCCESS;
    }
    if (!pool_) {
        return Status::INVALID_STATE;
    }
    const KvDeltaSparseRows sparse{abs_start, &src_rows, kv_delta_resident_};
    return ScatterKvDeltaRowsToPool(*pool_, output_tensors_, kv_delta_output_slots_, sparse);
}

std::shared_ptr<ITensorBuffer> ModelExecutor::TargetHidden() const
{
    if (target_hidden_index_ >= output_tensors_.size()) {
        return nullptr;
    }
    return output_tensors_[target_hidden_index_];
}

Status ModelExecutor::BindInputBuffer(const std::string& name, const std::shared_ptr<ITensorBuffer>& buf)
{
    const auto it = input_name_index_.find(name);
    if (it == input_name_index_.end() || it->second >= input_tensors_.size() || !buf) {
        return Status::INVALID_ARGUMENT;
    }
    input_tensors_[it->second] = buf;
    return Status::SUCCESS;
}

Status ModelExecutor::BindOutputBuffer(std::size_t idx, const std::shared_ptr<ITensorBuffer>& buf)
{
    if (idx >= output_tensors_.size() || !buf) {
        return Status::INVALID_ARGUMENT;
    }
    output_tensors_[idx] = buf;
    if (mega_verify_ != nullptr && mega_verify_->Executor() != nullptr) {
        static_cast<void>(mega_verify_->Executor()->BindOutputBuffer(idx, buf));
    }
    return Status::SUCCESS;
}

Status ModelExecutor::SetScalarInput(const std::string& name, int32_t value)
{
    const auto it = input_name_index_.find(name);
    if (it == input_name_index_.end() || it->second >= input_tensors_.size()) {
        return Status::INVALID_ARGUMENT;
    }
    const auto& t = input_tensors_[it->second];
    if (!t || !t->GetData() || t->GetSize() < sizeof(int32_t)) {
        return Status::INVALID_STATE;
    }
    if (memcpy_s(t->GetData(), t->GetSize(), &value, sizeof(int32_t)) != EOK) {
        return Status::FAILURE;
    }
    t->SetCacheStatus(0u);
    return Status::SUCCESS;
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

void ModelExecutor::InvalidateCacheStatusTracking() noexcept
{
    persistent_nop_synced_ = false;
    if (mega_verify_ != nullptr) {
        mega_verify_->InvalidateCacheStatusTracking();
    }
}

ModelExecutor::operator bool() const noexcept
{
    return (static_cast<bool>(model_manager_) || mega_verify_ != nullptr) && static_cast<bool>(pool_) &&
           static_cast<bool>(assembler_);
}
// 注：pool_ 检查保留——host/stub 未 Load（model_manager_ 空）报 FAILURE 照旧；SetContext
// 后 pool_ 非空；DestroyContext(活动) 后 DetachKvPool 置空 pool_ → Forward
// 走"not ready"FAILURE（恰为 S6 后无活动态的正确门禁，bbit 契约兼容：bbit
// 形态 host 未 Load，model_manager_ 空先短路，不受影响）。

ModelExecutor::~ModelExecutor()
{
    static_cast<void>(WaitRawAsync());
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    ReleaseLocked(model_manager_);
}

ModelExecutor::ModelExecutor(ModelExecutor&& other) noexcept
{
    static_cast<void>(other.WaitRawAsync());
    std::lock_guard<std::mutex> lk(other.lifecycle_mutex_);
    tail_manager_ = std::move(other.tail_manager_);
    tail_inputs_ = std::move(other.tail_inputs_);
    tail_common_ = std::exchange(other.tail_common_, 0);
    model_manager_ = std::move(other.model_manager_);
    pool_ = std::move(other.pool_);
    state_pool_ = std::move(other.state_pool_);
    assembler_ = std::move(other.assembler_);
    dfx_ = std::move(other.dfx_);
    native_resident_kv_ = std::move(other.native_resident_kv_);
    native_decode_mask_buffer_ = other.native_decode_mask_buffer_;
    kv_delta_resident_ = other.kv_delta_resident_;
    allow_standalone_kv_ = other.allow_standalone_kv_;
    persistent_nop_synced_ = other.persistent_nop_synced_;
    config_ = other.config_;
    RefreshActiveProfile();
    input_tensors_ = std::move(other.input_tensors_);
    output_tensors_ = std::move(other.output_tensors_);
    input_descs_ = std::move(other.input_descs_);
    output_descs_ = std::move(other.output_descs_);
    input_name_index_ = std::move(other.input_name_index_);
    kv_input_slots_ = std::move(other.kv_input_slots_);
    kv_output_slots_ = std::move(other.kv_output_slots_);
    kv_delta_output_slots_ = std::move(other.kv_delta_output_slots_);
    kv_slot_descs_ = std::move(other.kv_slot_descs_);
    ple_history_out_ = std::move(other.ple_history_out_);
    verify_qsa_tail_outputs_ = std::move(other.verify_qsa_tail_outputs_);
    logits_indices_ = std::move(other.logits_indices_);
    ple_history_slot_ = other.ple_history_slot_;
    verify_mode_ = other.verify_mode_;
    target_hidden_index_ = other.target_hidden_index_;
    guarded_mode_input_index_ = other.guarded_mode_input_index_;
    guarded_token_output_index_ = other.guarded_token_output_index_;
    guarded_valid_output_index_ = other.guarded_valid_output_index_;
    logits_index_ = other.logits_index_;
    model_id_ = other.model_id_;
    loaded_seq_len_ = other.loaded_seq_len_;
    skip_decode_mask_ = other.skip_decode_mask_;
    fm_released_ = other.fm_released_;
    dump_round_ = other.dump_round_;
    other.ResetLoadedState();
}

ModelExecutor& ModelExecutor::operator=(ModelExecutor&& other) noexcept
{
    if (this != &other) {
        std::lock_guard<std::mutex> lk1(lifecycle_mutex_);
        std::lock_guard<std::mutex> lk2(other.lifecycle_mutex_);
        ReleaseLocked(model_manager_);
        tail_manager_ = std::move(other.tail_manager_);
        tail_inputs_ = std::move(other.tail_inputs_);
        tail_common_ = std::exchange(other.tail_common_, 0);
        model_manager_ = std::move(other.model_manager_);
        pool_ = std::move(other.pool_);
        state_pool_ = std::move(other.state_pool_);
        assembler_ = std::move(other.assembler_);
        dfx_ = std::move(other.dfx_);
        native_resident_kv_ = std::move(other.native_resident_kv_);
        native_decode_mask_buffer_ = other.native_decode_mask_buffer_;
        kv_delta_resident_ = other.kv_delta_resident_;
        allow_standalone_kv_ = other.allow_standalone_kv_;
        persistent_nop_synced_ = other.persistent_nop_synced_;
        config_ = other.config_;
        RefreshActiveProfile();
        input_tensors_ = std::move(other.input_tensors_);
        output_tensors_ = std::move(other.output_tensors_);
        input_descs_ = std::move(other.input_descs_);
        output_descs_ = std::move(other.output_descs_);
        input_name_index_ = std::move(other.input_name_index_);
        kv_input_slots_ = std::move(other.kv_input_slots_);
        kv_output_slots_ = std::move(other.kv_output_slots_);
        kv_delta_output_slots_ = std::move(other.kv_delta_output_slots_);
        kv_slot_descs_ = std::move(other.kv_slot_descs_);
        ple_history_out_ = std::move(other.ple_history_out_);
        verify_qsa_tail_outputs_ = std::move(other.verify_qsa_tail_outputs_);
        logits_indices_ = std::move(other.logits_indices_);
        ple_history_slot_ = other.ple_history_slot_;
        verify_mode_ = other.verify_mode_;
        target_hidden_index_ = other.target_hidden_index_;
        guarded_mode_input_index_ = other.guarded_mode_input_index_;
        guarded_token_output_index_ = other.guarded_token_output_index_;
        guarded_valid_output_index_ = other.guarded_valid_output_index_;
        logits_index_ = other.logits_index_;
        model_id_ = other.model_id_;
        loaded_seq_len_ = other.loaded_seq_len_;
        skip_decode_mask_ = other.skip_decode_mask_;
        fm_released_ = other.fm_released_;
        dump_round_ = other.dump_round_;
        other.ResetLoadedState();
    }
    return *this;
}

int ParsePackedKvInputLayer(const std::string& name)
{
    const std::size_t n = std::strlen(PACKED_KV_PREFIX);
    if (name.compare(0, n, PACKED_KV_PREFIX) != 0) {
        return -1;
    }
    const std::string suffix = name.substr(n);
    if (suffix.empty() ||
        !std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
        return -1;
    }
    return std::atoi(suffix.c_str());
}

int ParseKvDeltaOutputLayer(const std::string& name, bool* is_value)
{
    if (is_value != nullptr) {
        *is_value = false;
    }
    const std::size_t n = std::strlen(PACKED_KV_PREFIX);
    if (name.compare(0, n, PACKED_KV_PREFIX) != 0) {
        return -1;
    }
    const std::string suffix = name.substr(n);
    const std::size_t sep = suffix.rfind('_');
    if (sep == std::string::npos || sep == 0) {
        return -1;
    }
    const std::string layer = suffix.substr(0, sep);
    const std::string kv = suffix.substr(sep + 1);
    if (!std::all_of(layer.begin(), layer.end(), [](unsigned char c) { return std::isdigit(c) != 0; }) ||
        (kv != "k" && kv != "v")) {
        return -1;
    }
    if (is_value != nullptr) {
        *is_value = (kv == "v");
    }
    return std::atoi(layer.c_str());
}

int ParseLogitsShardIndex(const std::string& name)
{
    const std::size_t n = std::strlen(LOGITS_PART_PREFIX);
    if (name.compare(0, n, LOGITS_PART_PREFIX) != 0) {
        return -1;
    }
    const std::string suffix = name.substr(n);
    if (suffix.empty() ||
        !std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
        return -1;
    }
    return std::atoi(suffix.c_str());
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
    const int packed = ParsePackedKvInputLayer(name);
    if (packed >= 0) {
        *is_value = (packed % 2) == 1;
        return packed / 2;
    }
    return -1;
}

int ParseStateInputLayer(const std::string& name, int* kind)
{
    const std::array<std::pair<const char*, int>, 7> prefixes{{
        {CONV_STATE_IN_PREFIX, 0},
        {R_STATE_IN_PREFIX, 1},
        {DELTA_CONV_STATE_IN_PREFIX, 0},
        {DELTA_R_STATE_IN_PREFIX, 1},
        {QSA_SCALE_IN_PREFIX, 2},
        {QSA_INDEX_IN_PREFIX, 3},
        {QSA_TAIL_IN_PREFIX, 4},
    }};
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

bool IsExtraPersistentStateInputName(const std::string& name)
{
    if (name.find(PERSISTENT_STATE_PREFIX) == 0) {
        return true;
    }
    static constexpr char kMarker[] = "_in_layer_";
    const std::size_t pos = name.rfind(kMarker);
    if (pos == std::string::npos || pos == 0) {
        return false;
    }
    const std::string suffix = name.substr(pos + std::strlen(kMarker));
    return !suffix.empty() &&
           std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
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
