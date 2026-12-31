// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "core/component/kv_cache_pool/kv_cache_pool.h"
#include "core/tensor_manager.h" // ITensorBuffer + TensorDesc + using 声明
#include "infra/status.h"

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cann_local_lm::engine {

/// 输入组装器（DESIGN M-03 / v0.13 + gemma4 扩展 docs/mask_fill.md）。
/// 按 name→index 填 position_ids/new_kv_cache_pos；mask 工位双模式（按 name_index
/// 动态分派，图说了算）：
///  - 旧图单 attention_mask（float：0.0=attend / -FLT_MAX=屏蔽，kv 维=本步实际长度）；
///  - gemma4 图 mask_full+mask_sliding（BOOL：0=attend / 1=屏蔽，kv 维=静态
///    槽域宽：新契 C=W+P 纯模小环 / 旧契 kv_max 大环——sliding_kv_seq_dim_rebind
///    D5；整 buffer 每步全量重写——先全置 1 再清 attend 区间）。
///
/// 可选工位 output_pos（gemma4 图内 logits.index_select 裁剪行号，prefill 填
/// chunk_len-1 / decode 填 0，dtype 按 om 工位读出 INT32/INT64）：图带才填，
/// 缺工位跳过——旧图/output_pos 已常量折叠进图的导出零行为变化。
///
/// 可选工位 sliding_kv_pos（1027 新图滑窗层专用 scatter 写位，与
/// new_kv_cache_pos 成对）：填充口径与 new_kv_cache_pos 同构、环宽独立为
/// 滑窗小环 C=W+P（Sliding 纯模 %C，与 mask_sliding 列轴同源）——prefill
/// 逐行 (abs+i)%C（padding 行续 arange、撞末真实写位 clamp）、decode per lane
/// abs%C（inactive lane 复制 lane 0）。图带而新契宽算不出（C=0）→
/// INVALID_ARGUMENT 宁拒（残值未写 = 图把整块滑窗 KV scatter 到槽 0，
/// tmp_docs/problems/…sliding_kv_pos_unwired）；旧图缺工位零行为变化。
class InputAssembler {
public:
    /// pool：KV 池（查光标/推进）；max_batch_size：decode padding 目标（prefill 实例可传 1）；
    /// sliding_window：gemma4 滑窗宽（meta_json model_config.sliding_window；0=无滑窗，
    /// mask_sliding 退化 kv_max 全因果与 mask_full 同值；非 gemma4 图不受影响——
    /// 按工位名分派）。
    /// prefill_max / sliding_window_head_dim（sliding_kv_seq_dim_rebind 新图契约）：
    /// sw_head_dim>0（新契）→ mask_sliding 列宽 = C = sw + prefill_max、纯模环
    /// j%C（Sliding）；=0（旧契）→ 列宽 = kv_max、锚定环 MapSlot（Anchored），
    /// 滑窗截断 window=sliding_window 照常生效（pre-b688221 语义）。
    InputAssembler(std::shared_ptr<KvCachePool> pool, int max_batch_size, int sliding_window = 0, int prefill_max = 0,
                   int sliding_window_head_dim = 0);

    /// 组装 prefill 输入：按 name_index 查找 position_ids/new_kv_cache_pos 与 mask 工位
    /// （attention_mask 或 mask_full+mask_sliding 二选一），
    /// 从 KV 池获取光标位置填入 tensor，推进 slot 光标 chunk_len。
    /// gemma4 bool 图（P0 修复，Python 标杆 run_gemma4_gen.py build_prefill）：
    /// position_ids/new_kv_cache_pos 按图行数【全行】确定性填充——真实行
    /// cursor+i，padding 行续 arange 落未来未写区（kv_max 非 rows 整倍数时截到
    /// kv_max-1）；dtype 限 INT32、容量显式校验。om 图逐行按 new_kv_cache_pos[row]
    /// scatter 写 KV（input tensors 跨 Forward 复用），残值尾行 = 错误写入位。
    /// 错误：name_index 缺 position_ids/new_kv_cache_pos 或 mask 工位组合非法
    ///       （都缺/只有其一/并存）、slot<0 / chunk_len==0、rows<chunk_len、
    ///       pos 工位 dtype≠INT32 或容量不足、图带 sliding_kv_pos 而新契宽
    ///       C=W+P 算不出 → INVALID_ARGUMENT；
    ///       kv_max==0（容量塌零，TC_602 契约）→ FAILURE。真实块超 kv 容量
    ///       的输入上界由 GenerateAsync 提交期 max_io_tokens 预算闸承担
    ///       （spec REQ-9）；块内绕回与恰满短块均放行
    ///       （padding 行续 arange 落未来未写区，尾值 clamp，非 FAILURE）。
    struct PrefillAssembleFlags {
        bool allow_missing_kv_pos = false;
        bool skip_mask = false;
    };

    Status AssemblePrefill(SlotId slot, std::size_t chunk_len, std::vector<std::shared_ptr<ITensorBuffer>>& tensors,
                           const std::unordered_map<std::string, std::size_t>& name_index,
                           PrefillAssembleFlags flags = {false, false});

    /// 组装 decode 输入：各 active slot 从 KV 池获取光标，填 position_ids/new_kv_cache_pos
    /// 与 mask 工位（同上双模式），推进各 slot 光标 1。
    /// gemma4 bool 图（P1 修复）：pos 族按图 batch 维【全 lane】确定性填充——
    /// active lane = 本槽光标，inactive lane 复制 lane 0（pos 写入位须合法，
    /// 防残值被 scatter 消费）；mask 侧 inactive lane 保持全 1（golden 对齐，
    /// padding 行不复制有效行）。
    /// 错误：name_index 缺 position_ids/new_kv_cache_pos 或 mask 工位组合非法、
    ///       rows<batch、pos 工位 dtype/容量不符、图带 sliding_kv_pos 而新契宽
    ///       C=W+P 算不出 → INVALID_ARGUMENT；
    ///       slots 空 → INVALID_ARGUMENT；任一 active 槽光标 ≥ kv_max（无位
    ///       可写，原 Advance 后置失败等价终态）→ FAILURE。
    Status AssembleDecode(const std::vector<SlotId>& slots, std::vector<std::shared_ptr<ITensorBuffer>>& tensors,
                          const std::unordered_map<std::string, std::size_t>& name_index,
                          bool allow_missing_kv_pos = false, bool skip_mask = false);

    /// Assemble parallel speculative verification inputs for a single slot (`verify_len` = S, e.g. 8).
    /// Fills `position_ids` (`[1, S]`), optional `new_kv_cache_pos` (`[1, S]`/`[S]`), optional `sliding_kv_pos`,
    /// and causal `attention_mask` (`[1, 1, rows, kv_max]` float/fp16/bool) or `mask_full`+`mask_sliding`.
    /// Does NOT advance `pool_`: the caller advances `pool_->Advance(slot, accepted)` after verification
    /// so rejected speculative KV slots are cleanly overwritten on the next step.
    Status AssembleVerify(SlotId slot, std::size_t verify_len, std::vector<std::shared_ptr<ITensorBuffer>>& tensors,
                          const std::unordered_map<std::string, std::size_t>& name_index,
                          bool allow_missing_kv_pos = false);

    struct TreeVerifySpec {
        SlotId slot = -1;
        std::size_t verify_len = 0;
        const std::vector<int32_t>* tree_parents = nullptr;
        const std::vector<int32_t>* tree_depths = nullptr;
        bool allow_missing_kv_pos = false;
    };

    /// Assemble lossless 2D tree speculative verification inputs (`position_ids[r] = abs_start + tree_depths[r]`,
    /// `new_kv_cache_pos[r] = MapSlot(abs_start + r)`, and ancestor-chain `attention_mask`).
    Status AssembleVerifyTree(const TreeVerifySpec& spec, std::vector<std::shared_ptr<ITensorBuffer>>& tensors,
                              const std::unordered_map<std::string, std::size_t>& name_index);

    int max_batch_size() const noexcept { return max_batch_size_; }

    /// 工位池换绑（PromptCache R9 配套）：RebindKvPool 切 Context 池时同步
    /// 更新本组件持有的池引用——记账推进（Advance）、物理槽映射（MapSlot）、
    /// 光标读取（TotalWritten/NextPosition）全部以当前活跃 Context 池为权威。
    /// 幂等（同池再绑 = no-op）；生命周期由调用方（pipeline worker 串行）保证。
    void RebindPool(std::shared_ptr<KvCachePool> pool) noexcept
    {
        pool_ = std::move(pool);
        InvalidateTreeMaskCache();
        InvalidateLinearMaskCache();
    }

private:
    using TensorList = std::vector<std::shared_ptr<ITensorBuffer>>;
    using TensorIndex = std::unordered_map<std::string, std::size_t>;
    struct GraphInputs;
    struct PrefillGeometry;
    struct DecodeGeometry;
    struct ResolveOptions;
    struct SlotIndices;

    static Status ValidateInternalMaskInputs(const std::shared_ptr<ITensorBuffer>& position,
                                             const std::shared_ptr<ITensorBuffer>& rotary,
                                             const std::shared_ptr<ITensorBuffer>& output);
    static std::size_t InferGraphRows(const GraphInputs& graph) noexcept;
    static Status ResolveGraphRows(const GraphInputs& graph, std::size_t kvMax, bool allowInternalMask,
                                   std::size_t* outRows);
    static Status BindPositionSlots(const TensorList& tensors, const SlotIndices& slots, const ResolveOptions& opts,
                                    GraphInputs& graph);
    static Status BindMaskSlots(const TensorList& tensors, const SlotIndices& slots, const ResolveOptions& opts,
                                GraphInputs& graph);
    static Status ResolveGraphInputs(const TensorList& tensors, const TensorIndex& index, const ResolveOptions& opts,
                                     GraphInputs& graph);
    static Status WritePositionPair(const GraphInputs& graph, const int32_t* pos, const int32_t* npos,
                                    std::size_t rows);
    Status FillDualBoolPrefillPositions(const GraphInputs& graph, const PrefillGeometry& geometry);
    Status FillPrefillPositions(const GraphInputs& graph, const PrefillGeometry& geometry);
    Status FillPrefillStep(const GraphInputs& graph, TensorList& tensors, const TensorIndex& name_index,
                           const PrefillGeometry& geometry, bool skip_mask);
    Status FillPrefillMasks(const GraphInputs& graph, const PrefillGeometry& geometry, bool skipMask = false);
    static Status RepeatFloatPrefillInputs(const TensorList& tensors, const TensorIndex& index,
                                           const PrefillGeometry& geometry);
    Status FillPrefillSliding(const TensorList& tensors, const TensorIndex& index,
                              const PrefillGeometry& geometry) const;
    static Status FillDecodePositions(const GraphInputs& graph, const std::vector<std::size_t>& absPos,
                                      const std::vector<std::size_t>& cursors, std::size_t rows);
    Status FillDecodeSliding(const TensorList& tensors, const TensorIndex& index,
                             const std::vector<std::size_t>& absPos, std::size_t rows) const;
    Status FillDecodeGraph(const std::vector<SlotId>& slots, const TensorList& tensors, const TensorIndex& index,
                           const GraphInputs& graph, const DecodeGeometry& geometry);
    bool TryIncrementalLinearMask(const std::shared_ptr<ITensorBuffer>& mask, const std::vector<int32_t>& logPositions,
                                  std::size_t rows, std::size_t kvMax);
    void UpdateLinearMaskCache(const std::shared_ptr<ITensorBuffer>& mask, const std::vector<int32_t>& logPositions,
                               std::size_t rows, std::size_t kvMax);
    Status FillMasks(const GraphInputs& graph, const std::vector<int32_t>& logPositions, std::size_t rows,
                     std::size_t kvMax, bool skipMask = false);
    Status FillTreePositions(const GraphInputs& graph, const TreeVerifySpec& spec, const PrefillGeometry& geometry);
    Status FillTreeMasks(const GraphInputs& graph, const TreeVerifySpec& spec, const PrefillGeometry& geometry);
    Status AdvanceSlot(SlotId slot, std::size_t count, const char* phase);
    void InvalidateTreeMaskCache() noexcept
    {
        cached_tree_mask_buf_.reset();
        cached_tree_mask_clean_prefix_ = 0;
        cached_tree_mask_dirty_end_ = 0;
        cached_tree_mask_rows_ = 0;
        cached_tree_mask_valid_rows_ = 0;
    }
    void InvalidateLinearMaskCache() noexcept
    {
        cached_linear_mask_buf_.reset();
        cached_linear_mask_rows_ = 0;
        cached_linear_mask_width_ = 0;
        cached_linear_mask_valid_rows_ = 0;
        cached_linear_mask_q_.clear();
    }

    std::shared_ptr<KvCachePool> pool_;
    int max_batch_size_;
    int sliding_window_ = 0; ///< gemma4 滑窗宽 W（0=无）
    int prefill_max_ = 0;    ///< P = max(prefill_len)（新契 C=W+P 入参）
    /// 新图契约 flag（meta sliding_window_head_dim）：>0 = 新契——mask_sliding
    /// 列宽 C=W+P、Sliding 纯模 j%C；0 = 旧契——列宽 kv_max、Anchored 锚定环。
    int sw_head_dim_ = 0;
    /// P2 告警去重：图带 mask_sliding 工位但 sliding_window=0（meta 缺失）→ 滑窗层
    /// 静默退化全因果；实例生命周期内只 WARN 一次（跨 prefill/decode 共享实例去重）。
    bool warned_window_ = false;
    std::weak_ptr<ITensorBuffer> cached_tree_mask_buf_;
    std::size_t cached_tree_mask_clean_prefix_ = 0;
    std::size_t cached_tree_mask_dirty_end_ = 0;
    std::size_t cached_tree_mask_rows_ = 0;
    std::size_t cached_tree_mask_valid_rows_ = 0;
    std::weak_ptr<ITensorBuffer> cached_linear_mask_buf_;
    std::size_t cached_linear_mask_rows_ = 0;
    std::size_t cached_linear_mask_width_ = 0;
    std::size_t cached_linear_mask_valid_rows_ = 0;
    DataType cached_linear_mask_dtype_ = DataType::FLOAT32;
    std::vector<int32_t> cached_linear_mask_q_;
};

} // namespace cann_local_lm::engine
