// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// ═══════════════════════════════════════════════════════════════════════════
// ModelExecutor（v0.13：Session/SetContext——Load 期 KV 工位 desc 记账 + 空占位，
// RebindKvPool 保留为 SetContext 内部工位刷新原语，ADR-0002）。
// 前向壳 + 控制面：Load(CreateBuiltModel+Restore + Init + CreateTensor) / Forward(model_manager->Run) /
// Unload(model_manager->DeInit) 输入/输出 tensor 用私有 input_tensors_/output_tensors_（ITensorBuffer，经 TensorManager
// 代理申请） single-flight；prefill/decode 两实例经模板池薄壳转发面共享活动 Context KV （Load 期不建 KV 显存，创建点在
// CreateContext；F1：vector 直持 shared_ptr，
//  SetContext 必须显式 RebindKvPool 刷新工位）。LoRA：搁置。
// ═══════════════════════════════════════════════════════════════════════════
#pragma once
#include "core/component/model_executor/graph_interface.h"

#include "api/cpp/types.h" // ArtifactSource/ModelArtifact（M-01）
#include "core/component/dfx_collector/dfx_collector.h"
#include "core/component/input_assembler/input_assembler.h"
#include "core/component/kv_cache_pool/kv_cache_pool.h"
#include "core/component/linear_state_pool/linear_state_pool.h" // Qwen3.5 状态池
#include "core/component/mtp3_speculator/rope_256k.h"
#include "core/component/text_embedding/modality_rows.h"
#include "core/tensor_manager.h" // backend 类型 + TensorManager + map_backend_status
#include "infra/status.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace cann_local_lm::engine {

class MegakernelVerifyRunner;
enum class VerifyBackend : uint8_t;
/// 模型执行器配置承载结构体（SR20260903001：自 tensor_manager.h 迁入，D-06）。
/// 字段集承接 meta_json model_config 段 schema（原 docs/model_executor/
/// model_config.md 15 字段 + init_token_len + sliding_window_head_dim，
/// 共 17 字段——2026-10-27 增 sw_hd，sliding_kv_seq_dim_rebind S1）。
struct ModelConfig {
    GraphExecutionInterface graph_execution;
    std::string graph_role;
    int hidden_size = 0;
    /// 单请求总 token 预算（REQ-9 预算闸基准）：输入 + 生成共享。meta 缺省
    /// （键缺失/null）⇒ 默认 4096；显式配置 ≤0 ⇒ 段降级、已部署形态 Init 以
    /// meta_json invalid 终止（解析层把关，TC_204 先例同口径）。
    int max_io_tokens = 4096;
    std::string model_type;                          // 承载不校验（本期不驱动分支）
    int image_token_id = -1;                         // Image placeholder; defaults to 248056 for qwen4.
    int video_token_id = -1;                         // Video placeholder; defaults to 248057 for qwen4.
    int vision_start_token_id = -1;                  // Vision start marker; defaults to 248053 for qwen4.
    int vision_end_token_id = -1;                    // Vision end marker; defaults to 248054 for qwen4.
    int spatial_merge_size = 2;                      // Vision spatial merge size (default 2).
    std::array<int, 3> mrope_section = {11, 11, 10}; // Interleaved M-RoPE [T, H, W] freq counts.
    bool mrope_interleaved = false;                  // Interleaved 3D M-RoPE; defaults to true for qwen4.
    int num_hidden_layers = 0;                       // KV 缓存层数
    std::vector<int> prefill_len;                    // prefill 长度档位（本期取 [0]）
    std::vector<int> decode_len;                     // decode 长度档位（承载）
    int pad_token_id = 0;                            // 跨段：tokenizer_config 消费
    size_t vocab_size = 0;                           // 跨段：embedding_config 消费
    size_t vocab_align_size = 0;
    int kv_cache_max_len = 0;    // KV 池序列容量权威来源
    std::string kv_cache_format; // 承载不校验
    // ── KV cache tensor 形状/类型（KvCachePool 定容 + 显存申请）──
    int num_attention_kv_heads = 0;  // 缺省由解析层补桩默认 4
    int num_attention_head_dims = 0; // 缺省由解析层补桩默认 8
    int batch_num = 0;               // decode_batch_size 最高优先级来源
    std::string kv_cache_type;       // KV tensor dtype 名（缺省/未知回退 FLOAT16）
    // ── Qwen3.5 层型映射表（support_qwen3.5.md §4.1）──
    /// meta_json model_config.layer_types。空 = 非 Qwen3.5 / 未声明 → 全部层视为
    /// full_attention（现状行为）；非空时元素个数 == num_hidden_layers，取值
    /// "full_attention" | "linear_attention"。KV 池稀疏化与 LinearStatePool 消费。
    std::vector<std::string> layer_types;
    // ── Gemma4 滑动窗口（docs/mask_fill.md D7）──
    /// meta_json model_config.sliding_window。0/缺省 = 无滑窗（mask_sliding 与
    /// mask_full 同值，非 gemma4 图零影响）；>0 = sliding_attention 层窗口宽
    /// （gemma4-e2b = 512）。InputAssembler 消费（mask_sliding 填充）。
    int sliding_window = 0;
    // ── Gemma4 滑窗层 KV 形状（sliding_kv_seq_dim_rebind 新图契约 flag）──
    /// meta_json model_config.sliding_window_head_dim。0/缺省 = 旧契：滑窗层
    /// 序列轴期望 kv_cache_max_len、末维期望 head_dim（与 full 层同形，
    /// mask_sliding 走 kv_max 大环）；>0 = 新契：滑窗层序列轴期望 =
    /// sliding_window + max(prefill_len)、末维期望 = 本值；mask_sliding 列宽
    /// 随之 = W+P。KvCachePool（R3 期望）/CorrectTensorDescs（修形）/
    /// InputAssembler（填充）/pipeline keep_cap 消费。
    int sliding_window_head_dim = 0;
    /// meta_json model_config.init_token_len。0/缺省 = 无锚定段（全缓冲圆环，
    /// MapSlot 纯模绕回——R5 退化分支，零行为变化）；0 < v < kv_cache_max_len =
    /// 锚定段 [0,v) 永不覆写（MapSlot 环形枝点）、miss 重建时恢复本配置值。
    /// KvCachePool 构造消费（模板池 + 每 Context 池同参）。
    int init_token_len = 0;
    // ── Embedding dequant scale 维度修正（跨段：embedding_config 消费）──
    bool embedding_per_group = false; // PerGroup=true; PerToken=false
    int embedding_group_size = 0;     // PerGroup 必填；PerToken 忽略
};

/// Forward 控制参数。
struct ForwardOptions {
    int batch = 1;             ///< prefill=1；decode ≤ max_batch_size
    std::size_t chunk_len = 1; ///< 本步 token 数（prefill=chunk；decode=1；verify=S）
    const std::uint32_t* rotary_positions = nullptr;
    const std::int32_t* position_offsets = nullptr;
    std::vector<SlotId> slots; ///< 本次 batch 对应的 KV 槽
    bool dump = false;         ///< dfx 开关
    bool guarded_greedy = false;
    bool verify_mode = false;          ///< true = 投机验证路径（调 AssembleVerify，不推进 KV 光标）
    std::vector<int32_t> tree_parents; ///< 非空时启用 2D 树投机掩码组装
    std::vector<int32_t> tree_depths;  ///< 树节点深度（position_ids = abs_start + depth）
    // Qwen4 M-RoPE / external rotary inputs ("rotary_cos_sin", "group_rotary_cos_sin"):
    const uint16_t* rotary_table = nullptr;
    const OnDemandRope* on_demand_rope = nullptr;
    std::size_t rotary_max_pos = 0;
    const int32_t* mrope_pos_t = nullptr;      ///< Optional chunk 3D T positions [chunk_len].
    const int32_t* mrope_pos_h = nullptr;      ///< Optional chunk 3D H positions [chunk_len].
    const int32_t* mrope_pos_w = nullptr;      ///< Optional chunk 3D W positions [chunk_len].
    const int32_t* mrope_full_pos_t = nullptr; ///< Optional full-suffix 3D positions for cross-chunk group anchor.
    const int32_t* mrope_full_pos_h = nullptr;
    const int32_t* mrope_full_pos_w = nullptr;
    std::size_t mrope_full_pos_base = 0;
    std::size_t mrope_full_pos_len = 0;
    int32_t mrope_prev_delta = 0;
    int32_t mrope_delta = 0;
    std::array<int, 3> mrope_section = {11, 11, 10};
    bool has_mrope_delta = false;
};

// ── 原地更新族（KV/线性状态）输入工位命名解析 ──
// 引擎旧约定族：past_key_in<层> / past_value_in<层>；
// HF 命名族：past_key_values_<层>_<0|1>（omc 导出名原样，末位 0=key / 1=value，
// 与 HF past_key_values[i][0|1] 同构——10101015_debug.log input[3]/[4] 实名）。
// 两族同语义，Load 工位绑定、CorrectTensorDescs 修正/保护统一在此解析；
// 置于头文件与 kEmbedSlotName 同口径（tests/ut 可直接锁语义——model_executor_ut
// 为 hiai WIP 预损坏目标，独立 UT 仅能经头文件缝隙触达本命名族）。
inline constexpr char PAST_KEY_PREFIX[] = "past_key_in";
inline constexpr char PAST_VALUE_PREFIX[] = "past_value_in";
inline constexpr char PAST_KEY_VALUES_PREFIX[] = "past_key_values_";
inline constexpr char PACKED_KV_PREFIX[] = "kv_";
inline constexpr char LOGITS_PART_PREFIX[] = "logits_part";
inline constexpr char CONV_STATE_IN_PREFIX[] = "conv_state_in_layer_";
inline constexpr char R_STATE_IN_PREFIX[] = "rstate_in_layer_";
#define CANN_LM_DELTA_STATE_PREFIX "delta_states_"
inline constexpr char DELTA_STATE_PREFIX[] = CANN_LM_DELTA_STATE_PREFIX;
inline constexpr char DELTA_CONV_STATE_IN_PREFIX[] = CANN_LM_DELTA_STATE_PREFIX "0_";
inline constexpr char DELTA_R_STATE_IN_PREFIX[] = CANN_LM_DELTA_STATE_PREFIX "1_";
#undef CANN_LM_DELTA_STATE_PREFIX
inline constexpr char QSA_SCALE_IN_PREFIX[] = "qsa_scale_in_layer_";
inline constexpr char QSA_INDEX_IN_PREFIX[] = "qsa_index_in_layer_";
inline constexpr char QSA_TAIL_IN_PREFIX[] = "qsa_tail_in_layer_";
inline constexpr char PERSISTENT_STATE_PREFIX[] = "persistent_state_";

/// Interleaved KV input slot name parser (`kv_0..kv_{2L-1}`, even=K, odd=V).
/// Returns slot index >= 0 on match; -1 otherwise (e.g. `kv_0_k` or unrelated names).
int ParsePackedKvInputLayer(const std::string& name);

/// KV-delta output slot name parser (`kv_<layer>_k` / `kv_<layer>_v`).
/// Returns layer >= 0 on match (sets *is_value: false=K, true=V); -1 otherwise.
int ParseKvDeltaOutputLayer(const std::string& name, bool* is_value);

/// Sharded logits output name parser (`logits_part0`, `logits_part1`, ...).
/// Returns shard index >= 0 on match; -1 otherwise.
int ParseLogitsShardIndex(const std::string& name);

/// KV 输入工位名解析 → 全局层号。
/// 覆盖旧约定族 past_key_in<层>/past_value_in<层> 与 HF 命名族
/// past_key_values_<层>_<0|1>（0=key / 1=value）。
/// 返回：layer（≥0 命中）；-1 非该族（常规工位）；-2 命中但后缀非法。
/// *is_value：true = value 工位，false = key 工位。
int ParseKvInputLayer(const std::string& name, bool* is_value);

/// Qwen3.5/Qwen4 状态输入工位名解析（support_qwen3.5.md §4.5-2 + QSA 原生持久化槽）。
/// kind：0 = conv_state，1 = rstate，2 = qsa_scale，3 = qsa_index，4 = qsa_tail。
/// 返回：layer（≥0 命中，delta_states_* 为线性层列表下标，其他为全局层号）；-1 非该族前缀；-2 命中但层数后缀非法。
int ParseStateInputLayer(const std::string& name, int* kind);

/// 扩展命名持久化状态 Data 工位判定：匹配 `persistent_state_*` 或任意 `<prefix>_in_layer_<digits>`。
bool IsExtraPersistentStateInputName(const std::string& name);

/// 原地更新族（KV 旧约定族 + HF 命名族 + Qwen3.5/Qwen4 状态族 + 扩展持久化状态族）工位名判定。
/// CorrectTensorDescs 的输入侧跳过与末输出保护共用此口径（问题 3 方案 b：
/// HF 命名 past_key_values_* 同判，防末输出被 2D 截断误伤 KV 形输出）。
inline bool IsInPlaceUpdateSlotName(const std::string& name)
{
    return name.find(PAST_KEY_PREFIX) == 0 || name.find(PAST_VALUE_PREFIX) == 0 ||
           name.find(PAST_KEY_VALUES_PREFIX) == 0 || ParsePackedKvInputLayer(name) >= 0 ||
           name.find(CONV_STATE_IN_PREFIX) == 0 || name.find(R_STATE_IN_PREFIX) == 0 ||
           name.find(DELTA_STATE_PREFIX) == 0 || name.find(QSA_SCALE_IN_PREFIX) == 0 ||
           name.find(QSA_INDEX_IN_PREFIX) == 0 || name.find(QSA_TAIL_IN_PREFIX) == 0 ||
           IsExtraPersistentStateInputName(name);
}

/// 配置 prefill 档位上界（sliding_kv_seq_dim_rebind D1）：P = max(prefill_len)；
/// 空数组 → 0（新契 D10 校验已挡空组合，此处回退仅防御）。
/// 单源：KvCachePool 期望 / mask 列宽 / keep_cap 三处共用，防口径漂移。
inline int PrefillMaxLen(const std::vector<int>& prefill_len) noexcept
{
    if (prefill_len.empty()) {
        return 0;
    }
    return *std::max_element(prefill_len.begin(), prefill_len.end());
}

/// 新契越界组合校验（sliding_kv_seq_dim_rebind D10 宁拒勿错）——meta 解析
/// 双路径单源（pipeline_executor ParseModelSection 与 golden_verify
/// ParseModelConfig 共用，防两处手工同步漂移）：字段自检（sw>0、sw_hd≥0）
/// 之后调用；sw_hd>0（新契）须 sw>0 且 prefill 档非空全正，否则 C=W+P
/// 算不出——静默兜底会让配置者拿到错误形状期望。合法 → true，越界 → false
/// （调用方按段降级处理）。
bool SlidingHeadDimComboValid(int sliding_window, int sw_head_dim, const std::vector<int>& prefill_len) noexcept;

/// 滑窗层 KV 序列容量 + mask 列宽（sliding_kv_seq_dim_rebind 唯一口径 D4/D5）：
/// 仅新契（sliding_window_head_dim>0，由调用方判定）调用；sw>0 且 P>0 →
/// C = W + P（attend 窗宽仍 W；C 恒 > W，纯模环 j%C，attend 槽恒存本代内容
/// ——方案 §2.2 三段论证：块内互异 + 本块覆写不到窗口旧位 + 跨块同理）；
/// 任一非正 → 0（防御；新契 D10 已挡空组合）。旧契（sw_head_dim=0）无滑窗
/// 小环概念——滑窗层与 full 层同槽域 kv_max，消费点直用 kv_max，不经本助手。
inline std::size_t SlidingLayerWidth(int sliding_window, int prefill_max) noexcept
{
    if (sliding_window > 0 && prefill_max > 0) {
        return static_cast<std::size_t>(sliding_window) + static_cast<std::size_t>(prefill_max);
    }
    return 0;
}

/// 具体类。PrefillExecutor 与 DecodeExecutor 是该类的两个实例，非子类。
class ModelExecutor {
public:
    ModelExecutor(std::shared_ptr<KvCachePool> pool, std::shared_ptr<InputAssembler> assembler,
                  std::shared_ptr<DfxCollector> dfx);

    Status AttachPool(std::shared_ptr<KvCachePool> pool);
    Status AttachAssembler(std::shared_ptr<InputAssembler> assembler);
    /// Qwen3.5 线性状态池接线（support_qwen3.5.md §4.5-1）。可空 = 非 Qwen3.5
    /// （不作为就绪条件；图带状态工位而池缺失时 Load 显式报错）。生命周期锁内赋值。
    Status AttachStatePool(std::shared_ptr<LinearStatePool> pool);

    /// 工位重绑（Session/SetContext 内部原语，ADR-0002 + F1 事实修正）：
    /// 把 input_tensors_/output_tensors_ 中 KV 族条目（Load 期记 kv_input_slots_/
    /// kv_output_slots_ 下标）逐条替换到 new_pool 的同层 K/V tensor——执行器
    /// vector 直持 shared_ptr（F1："模板池薄壳指向"不会自动刷新 vector），
    /// SetContext 必须**显式调用本原语**刷新工位。O(KV 工位数) 指针替换，不拷数据。
    /// 前提：new_pool 与当前池层数/层表一致（池同源构造保证）；Load 期 KV 工位为
    /// 空占位（ADR-0002）——本原语在 SetContext（无在飞窗口）填实。LinearStatePool
    /// 为 pipeline 级共享，不在重绑面。
    Status RebindKvPool(std::shared_ptr<KvCachePool> new_pool);

    /// KV 工位清空占位（DestroyContext(活动) 消费，ADR-0002）：把 input_tensors_/
    /// output_tensors_ 中 KV 族条目逐条置空占位、pool_ 引用置空——回"未指向"态。
    /// S2（无活动 Context Generate 拒绝）保证空占位工位不可能被 Run 消费。
    Status DetachKvPool();
    /// Zero-copy replacement of a single input tensor slot (used by DSparkSpeculator per-ContextId Draft KV rebind).
    Status ReplaceInputTensor(std::size_t index, std::shared_ptr<ITensorBuffer> tensor);

    // ── 控制面 ──
    /// Load：单图位双态入口（prefill/decode 执行器各传各自 omc 图位，D-10）。
    /// 流程（参考 framework model_executor_for_generation.cpp）：
    /// CreateModelManager → CreateBuiltModel → Restore（双态，D-15：buffer 优先，
    /// 经 CreateLocalBuffer 包装后 RestoreFromBuffer；否则 RestoreFromFile）
    /// → SetName → Init → GetInput/OutputTensorDescs。
    /// weight 路径非空则 InitWeights（图与权重分离）。
    /// lifecycle_mutex 串行。单活跃：已加载先 DeInit。
    /// 错误：kv_cache_max_len<=0 或 num_hidden_layers<=0 → INVALID_ARGUMENT（TC_106）；
    ///       CreateModelManager/CreateBuiltModel 返空→FAILURE；Restore/Init 失败→FAILURE
    /// seq_len：序列长度，兼做 prefill/decode 模式判别（>1=prefill, ==1=decode），
    ///          用于修正 om 图 tensorDesc 中的占位维度。
    /// share_weights_model_id：权重共享绑定（decode 执行器消费）。>0 = 源模型
    ///    （prefill）ModelId() 返回值，Load 内在 model_manager Init 之前填入
    ///    ModelInitOptions::shareWeightsModelId。绑定后本模型照常按自身 weight
    ///    实参 InitWeights；哪些权值复用源模型已加载份由底层同源规则决定
    ///    （部分共享），上层无需感知（docs/separate_pd_weights.md §4.2）；
    ///    0 = 不绑定（默认，行为不变）。绑定失败（老 ROM 缺符号）快速失败：Load 返 FAILURE。
    struct LoadOptions {
        int seq_len = 0;
        uint32_t share_weights_model_id = 0;
        bool defer_weights = false;
        bool verify_mode = false;
        bool enable_async = false;
        /// Optional external buffers reused by input name during Load (zero allocation).
        const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_inputs = nullptr;
        /// Optional external buffers reused by output role/name (e.g. TargetHidden sub-view).
        const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_outputs = nullptr;
        /// When true, alias unused large (>= 64 KiB) `draft_*` input buffers onto matching outputs.
        bool alias_external_outputs = false;
        /// When true, allow graphs that only cover a subset of model layers.
        bool allow_partial_layers = false;
        /// When true, skip default ION allocation for external Megakernel weight/KV/RoPE ports (in_0..in_13).
        bool defer_external_inputs = false;
    };

    void SetAllowStandaloneKv(bool allow) noexcept { allow_standalone_kv_ = allow; }

    Status Load(const ArtifactSource& omc, const std::string& weight, const ModelConfig& config,
                const LoadOptions& opts);
    Status Load(const ArtifactSource& omc, const std::string& weight, const ModelConfig& config, int seq_len,
                uint32_t share_weights_model_id = 0);
    /// Two-phase load: initialize external weights after all graph executors are constructed.
    Status InitWeights(const std::string& weight, int seq_len);
    Status Unload();

    /// Whether idle-gear NPU feature-map release is enabled (CANN_LM_RELEASE_IDLE_FM, default ON).
    static bool ReleaseIdleFeatureMapEnabled() noexcept;
    /// Release NPU intermediate feature-map memory while this executor is idle (graceful no-op if unsupported).
    bool ReleaseFeatureMap() noexcept;
    /// Recover NPU feature-map memory on demand before running this executor.
    Status EnsureFeatureMapReady();
    bool IsFeatureMapReleased() const noexcept { return fm_released_; }
    Status GetConfig(ModelConfig* out) const;
    /// Zero-copy read-only view of the loaded ModelConfig (nullptr if not loaded).
    const ModelConfig* Config() const noexcept { return (model_manager_ || mega_verify_) ? &config_ : nullptr; }
    VerifyBackend ActiveVerifyBackend() const noexcept { return verify_backend_; }
    bool IsMegakernelVerify() const noexcept { return mega_verify_ != nullptr; }
    void SetMegakernelStepParams(int32_t pos, int32_t committed_slot, uint32_t live,
                                 const int32_t* in_toks = nullptr) noexcept;
    void* MegakernelPleValuePtr(size_t* max_bytes_out) const noexcept;
    void FlushMegakernelPleValue(size_t bytes) noexcept;
    Status SyncMegakernelPrefillStates();
    void InvalidateCacheStatusTracking() noexcept;

    // ── 前向面 ──
    Status SetInputData(const std::shared_ptr<ITensorBuffer>& data);
    Status Forward(const ForwardOptions& opts);
    Status ForwardPrefill(const ForwardOptions& opts);
    // 精度验证通道：跳过 InputAssembler，直接用已填充的 input_tensors_ 调
    // model_manager->Run()。golden 二进制文件直接灌入输入工位后前向，不经过 assembler
    // 填 position_ids/attention_mask/KV 光标等。调用方须自行填充全部输入工位。
    Status ForwardRaw();
    /// Async raw execution for CPU/NPU overlap (falls back transparently to ForwardRaw if unsupported).
    Status ForwardRawAsync(int32_t timeout_ms = 30000);
    Status WaitRawAsync();
    bool SupportsAsyncRaw() const noexcept;
    std::shared_ptr<ITensorBuffer> Logits() const;
    std::shared_ptr<ITensorBuffer> TargetHidden() const;
    std::shared_ptr<ITensorBuffer> VerifyPleHistoryOutput() const noexcept { return ple_history_out_; }
    const std::vector<std::shared_ptr<ITensorBuffer>>& VerifyQsaTailOutputs() const noexcept
    {
        return verify_qsa_tail_outputs_;
    }
    Status BindInputBuffer(const std::string& name, const std::shared_ptr<ITensorBuffer>& buf);
    Status BindOutputBuffer(std::size_t idx, const std::shared_ptr<ITensorBuffer>& buf);
    Status SetScalarInput(const std::string& name, int32_t value);
    Status GuardedGreedyToken(int32_t* token) const;
    /// All detected logits output buffers (single `{Logits()}` for upstream graphs, or sorted
    /// `{logits_part0, logits_part1, ...}` for sharded lm_head single-graphs).
    std::vector<std::shared_ptr<ITensorBuffer>> LogitsShards() const;

    /// True if this graph emits compact KV-delta outputs (`kv_<L>_k` / `kv_<L>_v`) rather than in-place KV.
    bool HasKvDeltaOutputs() const noexcept { return !kv_delta_output_slots_.empty(); }

    /// Scatter rows `[0..num_rows-1]` starting at `src_row_offset` from KV-delta outputs into `pool_` at
    /// logical positions `[abs_start..abs_start+num_rows-1]` (mapped via `pool_->MapSlot`). No-op when
    /// `!HasKvDeltaOutputs()`.
    Status CommitKvDelta(std::size_t abs_start, std::size_t num_rows, std::size_t src_row_offset = 0) const;

    /// Scatter only accepted tree node rows `src_rows[0..K-1]` from KV-delta outputs into contiguous `pool_`
    /// positions `[abs_start..abs_start+K-1]` (zero pollution from rejected sibling branches).
    Status CommitKvDeltaRows(std::size_t abs_start, const std::vector<int32_t>& src_rows) const;

    struct KvDeltaScatterRange {
        std::size_t abs_start = 0;
        std::size_t num_rows = 0;
        std::size_t src_row_offset = 0;
        bool clean_cpu_cache = false;
    };

    struct KvDeltaSparseRows {
        std::size_t abs_start = 0;
        const std::vector<int32_t>* src_rows = nullptr;
        bool clean_cpu_cache = false;
    };

    /// Pure helper to scatter compact `[1, kv_heads, S, head_dim]` KV-delta buffers into a `KvCachePool`.
    static Status ScatterKvDeltaToPool(const KvCachePool& pool,
                                       const std::vector<std::shared_ptr<ITensorBuffer>>& delta_outputs,
                                       const std::vector<std::array<std::size_t, 3>>& delta_slots,
                                       const KvDeltaScatterRange& range);

    static Status ScatterKvDeltaRowsToPool(const KvCachePool& pool,
                                           const std::vector<std::shared_ptr<ITensorBuffer>>& delta_outputs,
                                           const std::vector<std::array<std::size_t, 3>>& delta_slots,
                                           const KvDeltaSparseRows& sparse);

    int SeqLen() const noexcept { return loaded_seq_len_; }

    // ── 输入工位只读暴露（C-02，SR20260828001：TextEmbedding::FillInputs 消费）──
    /// 输入工位 bundle 只读访问（Load 后有效；Unload 后为空）。
    const std::vector<std::shared_ptr<ITensorBuffer>>& InputTensors() const noexcept;
    std::vector<std::shared_ptr<ITensorBuffer>>& InputTensorsMutable() noexcept { return input_tensors_; }
    /// name→index 映射只读访问（Load 后有效；Unload 后为空）。
    const std::unordered_map<std::string, std::size_t>& InputNameIndex() const noexcept;
    /// 输出工位 bundle 只读访问（Load 后有效；含 KV 形输出绑定的池 tensor）。
    const std::vector<std::shared_ptr<ITensorBuffer>>& OutputTensors() const noexcept;
    /// 输入/输出工位描述符只读访问（Load 后有效，供投机 tap_0..tap_{K-1} 自动探测等消费）。
    const std::vector<hiai::NDTensorDesc>& InputDescs() const noexcept { return input_descs_; }
    const std::vector<hiai::NDTensorDesc>& OutputDescs() const noexcept { return output_descs_; }

    std::shared_ptr<KvCachePool> Pool() const noexcept;
    /// 线性状态池只读暴露（未 Attach → 空；Scheduler ResetLane 接线消费）。
    std::shared_ptr<LinearStatePool> StatePool() const noexcept;
    /// 本模型权重共享源 id 暴露（供 decode 执行器绑定为 share_weights_model_id）。
    /// Load 成功后有效（model_manager Init 后经 GetModelID 取值）；Unload/重载清零。
    /// 0 = 未加载 / 取值失败 = 不绑定。
    uint32_t ModelId() const noexcept { return model_id_; }
    bool HasRotaryInput() const noexcept { return input_name_index_.find("rotary_cos_sin") != input_name_index_.end(); }
    bool SkipMask() const noexcept { return skip_decode_mask_; }

    struct RawProfileStats {
        int64_t pre_us = 0;
        int64_t run_us = 0;
        int64_t sync_out_us = 0;
        int64_t post_run_us = 0;
    };

    const RawProfileStats& LastRawProfile() const noexcept { return last_raw_profile_; }
    explicit operator bool() const noexcept;
    std::size_t InputTensorCount() const noexcept;
    std::size_t OutputTensorCount() const noexcept;

    ~ModelExecutor();
    ModelExecutor(const ModelExecutor&) = delete;
    ModelExecutor& operator=(const ModelExecutor&) = delete;
    ModelExecutor(ModelExecutor&&) noexcept;
    ModelExecutor& operator=(ModelExecutor&&) noexcept;

private:
    Status ConfigureGuardedGreedy(bool enabled);
    Status ApplyForwardControls(const ForwardOptions& opts, bool is_prefill,
                                const std::vector<std::size_t>& slot_starts);
    Status ApplyRotaryPositions(const ForwardOptions& opts, bool is_prefill,
                                const std::vector<std::size_t>& slot_starts);
    Status ResolveRotarySource(const ForwardOptions& opts, Qwen4RotarySource& source) const noexcept;
    Status ApplyExternalMRoPERotary(const ForwardOptions& opts, bool is_prefill,
                                    const std::vector<std::size_t>& slot_starts);
    Status AssembleForwardInputs(const ForwardOptions& opts, bool is_prefill, bool kv_delta_mode,
                                 std::size_t abs_start_before, std::size_t* kv_delta_src_row_offset);
    std::vector<std::size_t> CollectSlotStarts(const std::vector<SlotId>& slots) const;
    void LogAndDumpForwardInputs(const ForwardOptions& opts, bool is_prefill, const char*& dump_mode,
                                 std::size_t& dump_round);
    Status EnsureFeatureMapReadyLocked();
    Status PrepareForwardRunReadyLocked(bool kv_delta_mode, std::size_t abs_start_before, std::size_t chunk_len);
    Status PrepareRawRunReadyLocked();
    Status ForwardImpl(const ForwardOptions& opts, bool isPrefill);
    struct RawRunTiming {
        bool prof = false;
        int64_t t0 = 0;
        int64_t t_pre = 0;
        std::size_t dump_round = 0;
    };
    Status CompleteRawRun(hiai::Status be_st, const RawRunTiming& timing, const char* log_tag);
    Status TryLaunchRawAsync(int32_t timeout_ms, const RawRunTiming& timing, bool& launched);
    Status AssembleStaticMNativeKv(const ForwardOptions& opts);
    bool ShouldAssembleKvDeltaPrefill(const ForwardOptions& opts, bool kv_delta_mode) const;
    Status AssembleKvDeltaPrefill(const ForwardOptions& opts, std::size_t abs_start_before,
                                  std::size_t* src_row_offset);
    Status PrepareResidentKvInputs(bool kv_delta_mode);
    Status SyncForwardOutputs(hiai::Status be_st, bool guarded_greedy = false) const;
    struct SlotCounts {
        int kv = 0;
        int conv = 0;
        int recurrent = 0;
        int qsa_scale = 0;
        int qsa_index = 0;
        int qsa_tail = 0;
        int extra_state = 0;
    };
    struct StateShapes {
        const TensorDesc* conv = nullptr;
        const TensorDesc* recurrent = nullptr;
        const TensorDesc* qsa_scale = nullptr;
        const TensorDesc* qsa_index = nullptr;
        const TensorDesc* qsa_tail = nullptr;
        const TensorDesc* ple_history = nullptr;
    };

    Status RestoreGraph(const ArtifactSource& omc, std::shared_ptr<hiai::IBuiltModel>& built);
    Status InitializeGraph(const ArtifactSource& omc, const std::string& weight, const ModelConfig& config,
                           const LoadOptions& opts, std::shared_ptr<hiai::IBuiltModel>& built);
    Status RegisterKvInput(const TensorDesc& d, const ModelConfig& config, int layer, bool is_value);
    Status RegisterStateInput(const TensorDesc& d, const ModelConfig& config, int state_layer, int state_kind);
    Status RebindKvSlots(KvCachePool& pool, const std::vector<std::array<std::size_t, 3>>& slots,
                         std::vector<std::shared_ptr<ITensorBuffer>>& tensors, bool output);
    Status RegisterSpecialStateInput(const TensorDesc& d, SlotCounts& counts, bool& handled);
    Status CreatePlainInputTensor(const TensorDesc& d, bool zero_init, const LoadOptions& load_opts);
    Status RegisterGraphInput(const TensorDesc& d, const ModelConfig& config, bool compact_layers, SlotCounts& counts,
                              bool allow_standalone_kv, const LoadOptions& load_opts);
    Status RegisterGraphInputs(const std::vector<TensorDesc>& in_descs, const ModelConfig& config, SlotCounts& counts,
                               bool allow_standalone_kv, const LoadOptions& load_opts);
    Status ValidateGraphInputs(const std::vector<TensorDesc>& in_descs, const SlotCounts& counts);
    bool MatchesKvShape(const TensorDesc& d) const;
    StateShapes FindStateShapes() const;
    Status RegisterKvOutput(const TensorDesc& d, int index);
    Status RegisterStateOutput(const TensorDesc& d, const StateShapes& shapes, bool same_shape, SlotCounts& counts,
                               bool& bound);
    Status BindVerifyQsaTailOutput(const TensorDesc& d, bool& bound);
    Status RegisterQsaOutput(const TensorDesc& d, const StateShapes& shapes, const SlotCounts& inputs,
                             SlotCounts& counts, bool& bound);
    struct OutputRegContext {
        StateShapes shapes{};
        SlotCounts inputs{};
        const ModelConfig* config = nullptr;
        const std::vector<TensorDesc>* in_descs = nullptr;
        const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_outputs = nullptr;
        std::vector<bool>* used_draft_inputs = nullptr;
        int seq_len = 0;
        bool kv_om = false;
        bool state_om = false;
        bool qsa_state_om = false;
        bool same_shape = false;
        bool alias_external_outputs = false;
    };
    struct GraphOutputsRegArgs {
        const std::vector<TensorDesc>* in_descs = nullptr;
        const std::vector<TensorDesc>* out_descs = nullptr;
        const SlotCounts* inputs = nullptr;
        const ModelConfig* config = nullptr;
        const LoadOptions* load_opts = nullptr;
    };
    Status RegisterPleOutput(const TensorDesc& d, const StateShapes& shapes, int seq_len, bool& bound);
    Status RegisterAliasedDraftOutput(const OutputRegContext& ctx, const TensorDesc& d, bool& bound);
    Status RegisterPlainOutput(
        const TensorDesc& d, const ModelConfig& config, int seq_len, bool kv_om,
        const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>* external_outputs = nullptr);
    Status TryBindSpecialOutput(const OutputRegContext& ctx, const TensorDesc& d, SlotCounts& counts, bool& bound);
    Status RegisterSingleOutput(const OutputRegContext& ctx, const TensorDesc& d, SlotCounts& counts);
    Status RegisterGraphOutputs(const GraphOutputsRegArgs& args, SlotCounts& counts);
    Status ValidateOutputCounts(const SlotCounts& input, const SlotCounts& output, bool kv_delta_om,
                                int qsa_tail_matched);
    Status ValidateGraphOutputs(const std::vector<TensorDesc>& out_descs, const SlotCounts& input,
                                const SlotCounts& output, const ModelConfig& config);
    Status BindLogitsOutputs(const std::vector<TensorDesc>& out_descs, const ModelConfig& config);
    Status RegisterGraphTensors(const std::shared_ptr<hiai::IBuiltModel>& built, const ModelConfig& config,
                                const LoadOptions& load_opts, bool allow_standalone_kv);
    Status LoadWeights(const std::string& weight, int seq_len, std::int64_t graph_start);
    Status LoadWeightTail(const std::string& path, const std::string& dir);
    hiai::Status RunLoadedGraph();
    std::shared_ptr<IModelManager> tail_manager_;
    std::vector<std::shared_ptr<ITensorBuffer>> tail_inputs_;
    size_t tail_common_ = 0;
    void ResetLoadedState();
    void RefreshActiveProfile() noexcept;
    void PostRunSync();

    /// dump 轮次分配：dump 开启时自增并返回新轮次号（forward_mutex_ 已被
    /// Forward/ForwardRaw 持有，此处无需再取锁）；未开启返回当前值不自增。
    std::size_t NextDumpRound();

    std::shared_ptr<IModelManager> model_manager_; ///< Load 时经 hiai::CreateModelManager() 创建并持有
    std::shared_ptr<KvCachePool> pool_;
    std::shared_ptr<LinearStatePool> state_pool_; ///< Qwen3.5 线性状态池（可空 = 非 Qwen3.5）
    std::shared_ptr<InputAssembler> assembler_;
    std::shared_ptr<DfxCollector> dfx_;
    std::vector<const ITensorBuffer*> native_resident_kv_;
    void* native_decode_mask_buffer_ = nullptr;
    bool kv_delta_resident_ = false;
    bool allow_standalone_kv_ = false;
    bool persistent_nop_synced_ = false;
    ModelConfig config_{};
    const GraphProfile* active_profile_ = nullptr;

    std::vector<std::shared_ptr<ITensorBuffer>> input_tensors_;
    std::vector<std::shared_ptr<ITensorBuffer>> output_tensors_;
    std::vector<hiai::NDTensorDesc> input_descs_;
    std::vector<hiai::NDTensorDesc> output_descs_;
    std::unordered_map<std::string, std::size_t> input_name_index_; ///< name→index 映射（Load 后建）
    /// KV 工位在 input/output_tensors_ 中的下标（Load 期记录，RebindKvPool/
    /// DetachKvPool 消费；ADR-0002：Load 期对应槽位为空占位，SetContext 换绑填实）。
    std::vector<std::array<std::size_t, 3>> kv_input_slots_;  ///< [tensor 下标, 全局层号, is_value]
    std::vector<std::array<std::size_t, 3>> kv_output_slots_; ///< [tensor 下标, 全局层号, is_value]
    std::vector<std::array<std::size_t, 3>>
        kv_delta_output_slots_; ///< [tensor 下标, 全局层号, is_value] for kv_<L>_k/v
    /// Load 期已记账 KV desc 账本镜像（seq = kv_input_slots_ 同序；SetContext
    /// 换绑时复验新池 tensor desc 与账本一致——半建池防御的执行器侧二次把关）。
    std::vector<TensorDesc> kv_slot_descs_;
    std::shared_ptr<ITensorBuffer> ple_history_out_; ///< unaliased (9,8192) or (5,9,8192) output copied to pool
    std::size_t ple_history_slot_ = 0;               ///< checkpoint slot (0 for 2D; sq[0]-1 prefill / 1 decode for 3D)
    Status LoadMegakernelVerify(const std::string& mega_omc_path, const std::string& weight, const ModelConfig& config,
                                const LoadOptions& opts);
    void PopulateCompositeIo(const std::unordered_map<std::string, std::shared_ptr<ITensorBuffer>>& shared_in,
                             const ModelExecutor* exit_exec);

    std::unique_ptr<MegakernelVerifyRunner> mega_verify_;
    VerifyBackend verify_backend_ = static_cast<VerifyBackend>(0u);
    bool verify_mode_ = false;
    std::size_t target_hidden_index_ = SIZE_MAX;
    std::size_t guarded_mode_input_index_ = SIZE_MAX;
    std::size_t guarded_token_output_index_ = SIZE_MAX;
    std::size_t guarded_valid_output_index_ = SIZE_MAX;
    std::vector<std::shared_ptr<ITensorBuffer>> verify_qsa_tail_outputs_;
    std::vector<std::size_t> logits_indices_; ///< 排序后的 logits 分片下标（单图默认为 {0}）
    std::size_t logits_index_ = 0;            ///< logits 工位下标（Q13 裁定：定 0 号位 output[0]）
    uint32_t model_id_ = 0; ///< model_manager Init 后 GetModelID 取值（权重共享源 id；Load 成功后有效）
    int loaded_seq_len_ = 0; ///< Load 期解析后的实际图序列长度（prefill=512/256, verify=8/16, decode=1）
    bool skip_decode_mask_ = false; ///< QSA 图不消费 attention_mask，decode/prefill 免填充 mask
    bool fm_released_ = false;      ///< True while NPU FEATURE_MAP memory is released.
    OnDemandRope fallback_on_demand_rope_{};
    /// dump 轮次计数（debug_tensor_dump 文件名用）：每次前向自增，同一轮
    /// in/out dump 同号。仅 DebugDumpEnabled() 时递增——未开开关零行为。
    std::size_t dump_round_ = 0;
    void LogNonNopTensorsOnce(std::size_t call_idx) const;
    std::size_t raw_prof_calls_ = 0;
    RawProfileStats last_raw_profile_{};
    bool async_raw_in_flight_ = false;
    bool async_raw_sync_fallback_ = false;
    Status async_raw_fallback_status_{Status::SUCCESS};
    bool async_raw_prof_ = false;
    int64_t async_raw_t0_ = 0;
    int64_t async_raw_t_pre_ = 0;
    std::size_t async_raw_dump_round_ = 0;

    std::mutex forward_mutex_;   ///< single-flight
    std::mutex lifecycle_mutex_; ///< load/unload 串行
};

} // namespace cann_local_lm::engine
