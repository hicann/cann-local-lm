// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// InputAssembler 实现（v0.13：按 name→index 填 position_ids/new_kv_cache_pos/attention_mask；
// gemma4 双 bool mask 扩展见 docs/mask_fill.md / mask_fill_detail.md）。
// gemma4 可选工位 output_pos（logits 裁剪行号）填充见 docs/mask_fill.md §4——图带则填。
// 设计来源：docs/model_executor/INPUT_INFO.md、docs/mask_fill.md
#include "core/component/input_assembler/input_assembler.h"
#include "securec.h"

#include "core/component/model_executor/model_executor.h" // SlidingLayerWidth/PrefillMaxLen（新契 C=W+P 单源）
#include "core/component/text_embedding/text_embedding.h"
#include "infra/log.h"
#include "utils/data_type_utils.h" // DataTypeName（gemma4 mask/output_pos dtype 校验日志）

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <limits> // std::numeric_limits（MaskTraits<fp16_t> 屏蔽哨兵 -inf）
#include <optional>
#include <utility>

namespace cann_local_lm::engine {

namespace {

/// 按 name 查 index；不存在返 -1
std::ptrdiff_t find_index(const std::unordered_map<std::string, std::size_t>& name_index, const std::string& name)
{
    auto it = name_index.find(name);
    return it != name_index.end() ? static_cast<std::ptrdiff_t>(it->second) : -1;
}

/// 写 int32 数组到 ITensorBuffer（min 截断）
void write_i32(const std::shared_ptr<ITensorBuffer>& t, const std::vector<int32_t>& values)
{
    if (!t || !t->GetData()) {
        return;
    }
    std::size_t bytes = std::min(values.size() * sizeof(int32_t), t->GetSize());
    if (bytes != 0 && memcpy_s(t->GetData(), t->GetSize(), values.data(), bytes) != EOK) {
        CANN_LLM_LOGE("assembler.i32: copy failed");
    }
}

/// pos 族工位写入（position_ids/new_kv_cache_pos；gemma 图 58b5d1f 约定 INT32）：
/// dtype 防线 + 显式容量校验，禁止 min 截断——om 图逐行按 new_kv_cache_pos[row]
/// scatter 写 KV（input tensors 跨 Forward 复用），截断 = 尾行保残值被当 KV 写入位，
/// 带病运行必覆写真实 KV / 越界写。宁拒勿错（与 WriteBoolMask 同拒绝口径）。
Status WritePosValuesRaw(const std::shared_ptr<ITensorBuffer>& t, const int32_t* data, std::size_t count,
                         bool requireFullBuffer = false)
{
    if (!t || !t->GetData()) {
        return Status::INVALID_STATE;
    }
    const DataType dt = t->GetTensorDesc().dataType;
    if (dt != DataType::INT32) {
        CANN_LLM_LOGE("assembler.pos: pos slot dtype must be INT32, got %s", DataTypeName(dt));
        return Status::INVALID_ARGUMENT;
    }
    const std::size_t need = count * sizeof(int32_t);
    if (t->GetSize() < need || (requireFullBuffer && t->GetSize() != need)) {
        CANN_LLM_LOGE("assembler.pos: pos slot capacity %zu bytes does not fit %zu values (%zu bytes)", t->GetSize(),
                      count, need);
        return Status::INVALID_ARGUMENT;
    }
    if (need != 0 && memcpy_s(t->GetData(), t->GetSize(), data, need) != EOK) {
        return Status::FAILURE;
    }
    return Status::SUCCESS;
}

Status WritePosValues(const std::shared_ptr<ITensorBuffer>& t, const std::vector<int32_t>& values,
                      bool requireFullBuffer = false)
{
    return WritePosValuesRaw(t, values.data(), values.size(), requireFullBuffer);
}

/// bool mask 写入映射环（sliding_kv_seq_dim_rebind D5）：
/// Anchored = kv_max 锚定环——物理槽经 pool->MapSlot(j)（锚定式绕回），
/// mask_full / 旧契 mask_sliding 消费；Sliding = 滑窗小环——物理槽 =
/// 逻辑位纯模 j % width（新契 mask_sliding 消费）。Sliding 纯模不锚定：
/// 任一 width 连续逻辑位 mod width 互不重复（新契 width=C=W+P>W，窗口 W 列
/// mod C 恰 W 列、不满环；锚定/收窄才会在绕回窗口内产生双逻辑位撞槽）。
enum class MaskRing { Anchored, Sliding };

/// mask 哨兵值 traits（模板化统一入口 S1，mask_dtype_template_support 方案）：
/// 每种 dtype 的 attend/block 常量 + 元素步长。新增 dtype 只加一个特化即可
/// 扩展 mask 支持（R2）。哨兵值是 dtype 强相关的常量，traits 特化是 C++ 惯用法。
template <typename T>
struct MaskTraits; // 主模板不定义——仅特化可用，未特化 dtype 编译期即拒

template <>
struct MaskTraits<uint8_t> { // BOOL / INT8 共用 1 字节位模式
    static uint8_t Attend() { return 0; }
    static uint8_t Block() { return 1; }
    static constexpr std::size_t ELEM = 1;
};

template <>
struct MaskTraits<float> { // FLOAT32
    static float Attend() { return 0.0f; }
    static float Block() { return -FLT_MAX; }
    static constexpr std::size_t ELEM = sizeof(float);
};

template <>
struct MaskTraits<fp16_t> { // FLOAT16（data_type_utils.h 软件 half 类型）
    // R4：屏蔽哨兵用 -inf 位模式（0xFC00）而非 -65504.0h——softmax exp(-inf)=0
    // 是数学精确屏蔽；-65504 经 fp16→fp32 累加仍有非零残值，长序列下 attend
    // 集污染风险。
    static fp16_t Attend() { return fp16_t(0.0f); }
    static fp16_t Block() { return fp16_t(-std::numeric_limits<float>::infinity()); }
    static constexpr std::size_t ELEM = sizeof(fp16_t); // = 2
};

/// mask 写入模板（模板化统一入口 S2，承载原 WriteBoolMask/WriteFloatMask
/// 同构流程）：整 buffer 填屏蔽哨兵 → 逐有效行按 attend 窗口 [lo, q] 逐逻辑位
/// 经 ring 映射落物理槽写 attend 哨兵。padding 行 [q_abs.size(), rows) 保持
/// 全屏蔽。window=0 全因果（lo=0）；window>0 且 ≤width 滑窗（lo=q-window+1）；
/// window > width 退化全因果（banded=false）。ring=Anchored 走 pool->MapSlot
/// （kv_max 锚定环），Sliding 走 j%width 纯模（滑窗小环）。非滑窗且
/// q>=width-1 时逻辑位集覆盖全环，整行全 attend 短路。
/// 校验：GetSize 须严格 == rows × width × ELEM——部分写 = stale 哨兵混合 =
/// 错误 attend 集，禁截断（与旧两函数同拒绝口径）。
struct MaskGeometry {
    std::size_t rows;
    std::size_t width;
    int window;
    MaskRing ring;
};

template <typename T>
void FillMaskRowTyped(T* row, int32_t q, const MaskGeometry& geometry, const KvCachePool* pool)
{
    const auto width = geometry.width;
    const bool banded = (geometry.window > 0) && (static_cast<std::size_t>(geometry.window) <= width);
    const T block_val = MaskTraits<T>::Block();
    const T attend_val = MaskTraits<T>::Attend();
    if (q < 0) {
        std::fill(row, row + width, block_val);
        return;
    }
    const std::size_t q_pos = static_cast<std::size_t>(q);
    if (!banded && q_pos >= width - 1) {
        std::fill(row, row + width, attend_val);
        return;
    }
    if (!banded && geometry.ring == MaskRing::Anchored &&
        (!pool || (pool->MapSlot(0) == 0 && pool->MapSlot(q_pos) == q_pos))) {
        std::fill(row, row + q_pos + 1, attend_val);
        std::fill(row + q_pos + 1, row + width, block_val);
        return;
    }
    std::fill(row, row + width, block_val);
    const int32_t lo = banded ? std::max<int32_t>(0, q - geometry.window + 1) : 0;
    for (int32_t j = lo; j <= q; ++j) {
        const std::size_t slot = (geometry.ring == MaskRing::Sliding) ?
                                     static_cast<std::size_t>(j) % width :
                                     (pool ? pool->MapSlot(static_cast<std::size_t>(j)) : static_cast<std::size_t>(j));
        row[slot] = attend_val;
    }
}

template <typename T>
Status WriteMaskTyped(const std::shared_ptr<ITensorBuffer>& t, const std::vector<int32_t>& q_abs,
                      const MaskGeometry& geometry, const KvCachePool* pool)
{
    const auto& [rows, width, window, ring] = geometry;
    static_cast<void>(window);
    static_cast<void>(ring);
    if (!t || !t->GetData() || width == 0) {
        return Status::INVALID_STATE;
    }
    constexpr std::size_t ELEM = MaskTraits<T>::ELEM;
    const std::size_t expect = rows * width * ELEM;
    if (t->GetSize() != expect) {
        CANN_LLM_LOGE("assembler.mask: size mismatch (rows=%zu x width=%zu x %zu bytes = %zu, got %zu)", rows, width,
                      ELEM, expect, t->GetSize());
        return Status::INVALID_ARGUMENT;
    }
    if (q_abs.size() > rows) {
        CANN_LLM_LOGE("assembler.mask: valid rows %zu > slot rows %zu", q_abs.size(), rows);
        return Status::INVALID_ARGUMENT;
    }
    auto* base = static_cast<T*>(t->GetData());
    if (q_abs.size() < rows) {
        std::fill(base + q_abs.size() * width, base + rows * width, MaskTraits<T>::Block());
    }
    for (std::size_t r = 0; r < q_abs.size(); ++r) {
        FillMaskRowTyped(base + r * width, q_abs[r], geometry, pool);
    }
    return Status::SUCCESS;
}

/// mask 写入统一入口（模板化统一入口 S3）：按工位 dtype 分派到对应
/// WriteMaskTyped 实例化。新增 dtype 只在此 switch 加一个 case（R1）。
/// BOOL/INT8 共用 uint8_t 实例化（INT8 WARN 同旧路径）；FLOAT16 走 fp16_t
/// 软件类型（data_type_utils.h）；未列出 dtype → INVALID_ARGUMENT。
struct LinearMaskUpdateParams {
    const std::vector<int32_t>* q_abs = nullptr;
    const std::vector<int32_t>* prev_q = nullptr;
    std::size_t rows = 0;
    std::size_t width = 0;
    std::size_t prev_valid_rows = 0;
};

std::size_t ClampMaskEnd(int32_t q, std::size_t width) noexcept
{
    return (q < 0) ? 0u : std::min<std::size_t>(static_cast<std::size_t>(q) + 1u, width);
}

template <typename T>
bool VerifyLinearMaskSentinel(const T* base, const LinearMaskUpdateParams& p)
{
    const auto& prev_q = *p.prev_q;
    if (p.prev_valid_rows == 0 || prev_q.empty() || prev_q[0] < 0) {
        return true;
    }
    const T attend_val = MaskTraits<T>::Attend();
    const T block_val = MaskTraits<T>::Block();
    const std::size_t pq0 = std::min<std::size_t>(static_cast<std::size_t>(prev_q[0]), p.width - 1u);
    if (std::memcmp(&base[0], &attend_val, sizeof(T)) != 0) {
        return false;
    }
    return pq0 + 1u >= p.width || std::memcmp(&base[p.width - 1u], &block_val, sizeof(T)) == 0;
}

template <typename T>
bool TryUpdateLinearMaskIncremental(const std::shared_ptr<ITensorBuffer>& t, const LinearMaskUpdateParams& p)
{
    constexpr std::size_t ELEM = MaskTraits<T>::ELEM;
    if (!t || !t->GetData() || !p.q_abs || !p.prev_q || t->GetSize() != p.rows * p.width * ELEM) {
        return false;
    }
    const auto& q_abs = *p.q_abs;
    const auto& prev_q = *p.prev_q;
    if (q_abs.size() > p.rows) {
        return false;
    }
    auto* base = static_cast<T*>(t->GetData());
    if (!VerifyLinearMaskSentinel(base, p)) {
        return false;
    }
    const T attend_val = MaskTraits<T>::Attend();
    const T block_val = MaskTraits<T>::Block();
    for (std::size_t r = 0; r < q_abs.size(); ++r) {
        T* row = base + r * p.width;
        const std::size_t cur_end = ClampMaskEnd(q_abs[r], p.width);
        const std::size_t prev_end = (r < p.prev_valid_rows && r < prev_q.size()) ? ClampMaskEnd(prev_q[r], p.width) :
                                                                                    0u;
        if (cur_end > prev_end) {
            std::fill(row + prev_end, row + cur_end, attend_val);
        } else if (cur_end < prev_end) {
            std::fill(row + cur_end, row + prev_end, block_val);
        }
    }
    for (std::size_t r = q_abs.size(); r < p.prev_valid_rows; ++r) {
        if (r < prev_q.size() && prev_q[r] >= 0) {
            const std::size_t prev_end = ClampMaskEnd(prev_q[r], p.width);
            std::fill(base + r * p.width, base + r * p.width + prev_end, block_val);
        }
    }
    return true;
}

bool TryDispatchLinearMaskIncremental(DataType dt, const std::shared_ptr<ITensorBuffer>& mask,
                                      const LinearMaskUpdateParams& params)
{
    switch (dt) {
        case DataType::BOOL:
        case DataType::INT8:
            return TryUpdateLinearMaskIncremental<uint8_t>(mask, params);
        case DataType::FLOAT32:
            return TryUpdateLinearMaskIncremental<float>(mask, params);
        case DataType::FLOAT16:
            return TryUpdateLinearMaskIncremental<fp16_t>(mask, params);
        default:
            return false;
    }
}

bool IsSupportedMaskDtype(DataType dt) noexcept
{
    return dt == DataType::BOOL || dt == DataType::INT8 || dt == DataType::FLOAT32 || dt == DataType::FLOAT16;
}

bool IsLinearMaskEligible(const std::shared_ptr<ITensorBuffer>& full_mask, const std::vector<int32_t>& logPositions,
                          std::size_t rows, std::size_t kvMax, const KvCachePool* pool)
{
    if (kvMax < 1024u || rows > 16u || logPositions.empty() || !full_mask || full_mask->GetData() == nullptr) {
        return false;
    }
    int32_t max_q = -1;
    for (int32_t q : logPositions) {
        if (q < 0) {
            return false;
        }
        if (q > max_q) {
            max_q = q;
        }
    }
    const std::size_t mq = static_cast<std::size_t>(max_q);
    return mq < kvMax && (!pool || (pool->MapSlot(0) == 0 && pool->MapSlot(mq) == mq));
}

Status WriteMask(const std::shared_ptr<ITensorBuffer>& t, const std::vector<int32_t>& q_abs,
                 const MaskGeometry& geometry, const KvCachePool* pool)
{
    const auto width = geometry.width;
    if (!t || !t->GetData() || width == 0) {
        return Status::INVALID_STATE;
    }
    const DataType dt = t->GetTensorDesc().dataType;
    switch (dt) {
        case DataType::BOOL:
        case DataType::INT8:
            if (dt == DataType::INT8) {
                CANN_LLM_LOGW("assembler.mask: dtype INT8 (expect BOOL), write 0/1 as-is");
            }
            return WriteMaskTyped<uint8_t>(t, q_abs, geometry, pool);
        case DataType::FLOAT32:
            return WriteMaskTyped<float>(t, q_abs, geometry, pool);
        case DataType::FLOAT16:
            return WriteMaskTyped<fp16_t>(t, q_abs, geometry, pool);
        default:
            CANN_LLM_LOGE("assembler.mask: unsupported dtype %s "
                          "(supported: BOOL/INT8/FLOAT32/FLOAT16)",
                          DataTypeName(dt));
            return Status::INVALID_ARGUMENT;
    }
}

struct TreeMaskIncrementalHint {
    bool active = false;
    std::size_t prev_prefix = 0;
    std::size_t prev_dirty_end = 0;
    std::size_t prev_valid_rows = 0;
};

struct TreeMaskParams {
    std::size_t abs_start = 0;
    std::size_t num_nodes = 0;
    const std::vector<int32_t>* parents = nullptr;
    MaskGeometry geom{};
    TreeMaskIncrementalHint inc{};
};

template <typename T>
void FillTreeRowAncestors(T* row, std::size_t r, const TreeMaskParams& tp, const KvCachePool* pool)
{
    const T attend_val = MaskTraits<T>::Attend();
    const std::size_t width = tp.geom.width;
    const bool banded = (tp.geom.window > 0) && (static_cast<std::size_t>(tp.geom.window) <= width);
    const std::size_t prefix_lo = (banded && tp.abs_start > static_cast<std::size_t>(tp.geom.window)) ?
                                      (tp.abs_start - static_cast<std::size_t>(tp.geom.window)) :
                                      0U;
    for (std::size_t j = prefix_lo; j < tp.abs_start; ++j) {
        const std::size_t col = (tp.geom.ring == MaskRing::Sliding) ? (j % width) : (pool ? pool->MapSlot(j) : j);
        if (col < width) {
            row[col] = attend_val;
        }
    }
    int32_t cur = static_cast<int32_t>(r);
    std::size_t guard = 0;
    while (cur >= 0 && static_cast<std::size_t>(cur) < tp.num_nodes && guard < tp.num_nodes) {
        const std::size_t logical = tp.abs_start + static_cast<std::size_t>(cur);
        const std::size_t col = (tp.geom.ring == MaskRing::Sliding) ? (logical % width) :
                                                                      (pool ? pool->MapSlot(logical) : logical);
        if (col < width) {
            row[col] = attend_val;
        }
        cur = (*tp.parents)[static_cast<std::size_t>(cur)];
        ++guard;
    }
}

template <typename T>
void FillLinearTreeMaskRows(T* base, const TreeMaskParams& tp)
{
    const std::size_t width = tp.geom.width;
    const T attend_val = MaskTraits<T>::Attend();
    const T block_val = MaskTraits<T>::Block();
    if (tp.inc.active) {
        const std::size_t clear_hi = std::min(width, std::max(tp.inc.prev_dirty_end, tp.abs_start + tp.num_nodes));
        for (std::size_t r = tp.num_nodes; r < tp.inc.prev_valid_rows; ++r) {
            T* row = base + r * width;
            std::fill(row, row + std::min(width, tp.inc.prev_dirty_end), block_val);
        }
        for (std::size_t r = 0; r < tp.num_nodes; ++r) {
            T* row = base + r * width;
            const std::size_t pref_lo = (r < tp.inc.prev_valid_rows) ? tp.inc.prev_prefix : 0U;
            if (tp.abs_start > pref_lo) {
                std::fill(row + pref_lo, row + tp.abs_start, attend_val);
            }
            if (clear_hi > tp.abs_start) {
                std::fill(row + tp.abs_start, row + clear_hi, block_val);
            }
            int32_t cur = static_cast<int32_t>(r);
            std::size_t guard = 0;
            while (cur >= 0 && static_cast<std::size_t>(cur) < tp.num_nodes && guard < tp.num_nodes) {
                row[tp.abs_start + static_cast<std::size_t>(cur)] = attend_val;
                cur = (*tp.parents)[static_cast<std::size_t>(cur)];
                ++guard;
            }
        }
        return;
    }
    if (tp.num_nodes < tp.geom.rows) {
        std::fill(base + tp.num_nodes * width, base + tp.geom.rows * width, block_val);
    }
    for (std::size_t r = 0; r < tp.num_nodes; ++r) {
        T* row = base + r * width;
        if (tp.abs_start > 0) {
            std::fill(row, row + tp.abs_start, attend_val);
        }
        std::fill(row + tp.abs_start, row + width, block_val);
        int32_t cur = static_cast<int32_t>(r);
        std::size_t guard = 0;
        while (cur >= 0 && static_cast<std::size_t>(cur) < tp.num_nodes && guard < tp.num_nodes) {
            row[tp.abs_start + static_cast<std::size_t>(cur)] = attend_val;
            cur = (*tp.parents)[static_cast<std::size_t>(cur)];
            ++guard;
        }
    }
}

template <typename T>
Status WriteTreeMaskTyped(const std::shared_ptr<ITensorBuffer>& t, const TreeMaskParams& tp, const KvCachePool* pool)
{
    if (!t || !t->GetData() || tp.geom.width == 0 || !tp.parents) {
        return Status::INVALID_STATE;
    }
    const std::size_t width = tp.geom.width;
    constexpr std::size_t ELEM = MaskTraits<T>::ELEM;
    const std::size_t expect = tp.geom.rows * width * ELEM;
    if (t->GetSize() != expect || tp.num_nodes > tp.geom.rows || tp.parents->size() < tp.num_nodes) {
        return Status::INVALID_ARGUMENT;
    }
    auto* base = static_cast<T*>(t->GetData());
    const bool banded = (tp.geom.window > 0) && (static_cast<std::size_t>(tp.geom.window) <= width);
    const std::size_t end_logical = (tp.num_nodes > 0) ? (tp.abs_start + tp.num_nodes - 1) : tp.abs_start;
    const bool linear_slots = !banded && tp.geom.ring == MaskRing::Anchored && (end_logical < width) &&
                              (!pool || (pool->MapSlot(0) == 0 && pool->MapSlot(end_logical) == end_logical));
    if (linear_slots) {
        FillLinearTreeMaskRows(base, tp);
        return Status::SUCCESS;
    }
    std::fill(base, base + tp.geom.rows * width, MaskTraits<T>::Block());
    for (std::size_t r = 0; r < tp.num_nodes; ++r) {
        FillTreeRowAncestors(base + r * width, r, tp, pool);
    }
    return Status::SUCCESS;
}

Status WriteTreeMask(const std::shared_ptr<ITensorBuffer>& t, const TreeMaskParams& tp, const KvCachePool* pool)
{
    if (!t || !t->GetData() || tp.geom.width == 0) {
        return Status::INVALID_STATE;
    }
    const DataType dt = t->GetTensorDesc().dataType;
    switch (dt) {
        case DataType::BOOL:
        case DataType::INT8:
            return WriteTreeMaskTyped<uint8_t>(t, tp, pool);
        case DataType::FLOAT32:
            return WriteTreeMaskTyped<float>(t, tp, pool);
        case DataType::FLOAT16:
            return WriteTreeMaskTyped<fp16_t>(t, tp, pool);
        default:
            return Status::INVALID_ARGUMENT;
    }
}

/// mask 工位模式（docs/mask_fill.md §5.4）：按三个工位名在场情况分派。
enum class MaskMode {
    FloatSingle,     ///< 旧路径：单 attention_mask（float，qwen）
    DualBoolSliding, ///< gemma4：mask_full + mask_sliding（bool）
    None,            ///< 无 mask 工位（如 QSA 256K 省去 512 MiB attention_mask 的图，仅 skip_mask 允许）
    Invalid,         ///< 都缺（未允许无 mask）/ 只有其一 / 三者并存 → INVALID_ARGUMENT
};

MaskMode DetectMaskMode(std::ptrdiff_t idx_attn, std::ptrdiff_t idx_full, std::ptrdiff_t idx_sliding,
                        bool allowMaskless = false)
{
    const bool has_attn = idx_attn >= 0;
    const bool has_full = idx_full >= 0;
    const bool has_sliding = idx_sliding >= 0;
    if (allowMaskless && !has_attn && !has_full && !has_sliding) {
        return MaskMode::None;
    }
    if (has_attn && !has_full && !has_sliding) {
        return MaskMode::FloatSingle;
    }
    if (!has_attn && has_full && has_sliding) {
        return MaskMode::DualBoolSliding;
    }
    return MaskMode::Invalid;
}

/// output_pos 工位写入（gemma4 logits 裁剪行号；dtype 以 om 工位读出为准）：
/// INT32/INT64 单元素直写；其他 dtype → INVALID_ARGUMENT（行号是整数索引，
/// 妥协写入 = 位型垃圾行号，宁拒勿错）。容量按 min 语义（>= 单元素即可；
/// GetSize 是字节容量可含对齐填充，与 write_i32 口径一致）。
Status WriteOutputPos(const std::shared_ptr<ITensorBuffer>& t, std::int64_t value)
{
    if (!t || !t->GetData()) {
        return Status::INVALID_STATE;
    }
    const DataType dt = t->GetTensorDesc().dataType;
    switch (dt) {
        case DataType::INT32: {
            if (t->GetSize() < sizeof(int32_t)) {
                return Status::INVALID_ARGUMENT;
            }
            const int32_t v = static_cast<int32_t>(value);
            return memcpy_s(t->GetData(), t->GetSize(), &v, sizeof(v)) == EOK ? Status::SUCCESS : Status::FAILURE;
        }
        case DataType::INT64: {
            if (t->GetSize() < sizeof(int64_t)) {
                return Status::INVALID_ARGUMENT;
            }
            return memcpy_s(t->GetData(), t->GetSize(), &value, sizeof(value)) == EOK ? Status::SUCCESS :
                                                                                        Status::FAILURE;
        }
        default:
            CANN_LLM_LOGE("assembler.output_pos: dtype must be INT32/INT64, got %s", DataTypeName(dt));
            return Status::INVALID_ARGUMENT;
    }
}

/// 可选工位 output_pos 填充（docs/mask_fill.md §4 工位家族）：图带则填行号，
/// 不带跳过（旧图 / output_pos 常量折叠图零行为变化）。在场但 index 越界 /
/// buffer 空 → 报错上抛：带着残值行号前向 = prefill 采到错误位置的 logits。
Status FillOutputPos(const std::vector<std::shared_ptr<ITensorBuffer>>& tensors,
                     const std::unordered_map<std::string, std::size_t>& name_index, std::int64_t value)
{
    const std::ptrdiff_t idx = find_index(name_index, "output_pos");
    if (idx < 0) {
        return Status::SUCCESS; // 图未声明该工位：无填充需求
    }
    if (static_cast<std::size_t>(idx) >= tensors.size()) {
        CANN_LLM_LOGE("assembler.output_pos: slot index out of range "
                      "(index=%d, tensors=%zu)",
                      static_cast<int>(idx), tensors.size());
        return Status::INVALID_ARGUMENT;
    }
    return WriteOutputPos(tensors[idx], value);
}

/// mask 工位择位（bool 双 mask 取 mask_full / float 单 mask 取 attention_mask；
/// AssemblePrefill/AssembleDecode rows 推导共用口径——与 WriteBoolMask/
/// WriteFloatMask 复验严格相等）。
std::ptrdiff_t PickMaskSlot(MaskMode mode, std::ptrdiff_t idx_full, std::ptrdiff_t idx_attn)
{
    return mode == MaskMode::DualBoolSliding ? idx_full : idx_attn;
}

/// mask 元素步长（字节）：按工位 dtype 单源推导（R5，替代旧按 MaskMode 间接
/// 推导）。GetSize 是字节数——先除元素步长再除 kv_max，否则 float 行数虚大
/// 4 倍（UT host 首跑实证）。fp16 = 2 字节同理。
std::size_t ElemSize(MaskMode /*mode*/, DataType dt) { return DataTypeElemSize(dt); }

/// 可选工位 sliding_kv_pos（新图滑窗层专用 scatter 写位）填充值序列构造：
/// 与 new_kv_cache_pos 成对（同 per-token 写位形态），仅环不同——full 层走
/// pool->MapSlot（kv_max 锚定环），滑窗层走纯模 j % C（C = W+P，Sliding 同源
/// 口径，WriteBoolMask Sliding 分支/mask_sliding 列轴逐值对偶）。
/// 每行 i 填 (abs_start + i) % C；count = 图行数（prefill padding 行续 arange
/// 落小环未来未写位，与 new_kv_cache_pos padding 口径同构）；padding 行与
/// 本块末真实写位撞槽时 clamp 到末真实写位（ring 宽 < padding 行数时防砸，
/// 与 new_kv_cache_pos 的 clamp 分支同构——两环独立各算各的末位）。
/// C=0（旧契滑窗环不可算——sw_hd=0 或 W/P 非正防御态）→ nullopt：构值层不
/// 拒——"图带工位但配置无新契"的 INVALID_ARGUMENT 宁拒守卫在 WriteSlidingPos
/// 壳单源承担。return：values[i] = 行 i 的滑窗层 KV 写位（< C）。
std::optional<std::vector<int32_t>> SlidingPosValues(std::size_t abs_start, std::size_t count, std::size_t chunk_len,
                                                     std::size_t C)
{
    if (C == 0) {
        return std::nullopt;
    }
    std::vector<int32_t> v(count);
    const std::size_t last_real = (abs_start + chunk_len - 1) % C;
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t p = (abs_start + i) % C;
        if (i >= chunk_len && p == last_real && chunk_len > 0) {
            // padding 行绕满小环后首槽重新对上末真实写位 → clamp（C ≥ 1 恒
            // 可达；与 anchored 环 clamp 同构，多行同位互写无实害）
            p = last_real;
        }
        v[i] = static_cast<int32_t>(p);
    }
    return v;
}

/// 可选工位 sliding_kv_pos 落写壳（prefill/decode 单源共享）：守卫三连——
/// 图未声明（idx<0）→ SUCCESS 跳过（旧图零行为变化）；index 越界 →
/// INVALID_ARGUMENT；C==0（图带工位但新契配置缺失：sw_head_dim=0 /
/// sliding_window<=0 / prefill_len 空 → SlidingLayerWidth=0）→
/// INVALID_ARGUMENT——工位在场但残值未写 = 图把整块滑窗层 KV 全 scatter 到
/// 槽 0（真机乱码根因，tmp_docs/problems/…sliding_kv_pos_unwired），宁拒。
/// 通过后 WritePosValues 落写（dtype INT32/容量防线内置）。
Status WriteSlidingPos(const std::vector<std::shared_ptr<ITensorBuffer>>& tensors,
                       const std::unordered_map<std::string, std::size_t>& name_index,
                       const std::vector<int32_t>& values, std::size_t C)
{
    const std::ptrdiff_t idx = find_index(name_index, "sliding_kv_pos");
    if (idx < 0) {
        return Status::SUCCESS; // 图未声明该工位：无填充需求
    }
    if (static_cast<std::size_t>(idx) >= tensors.size()) {
        CANN_LLM_LOGE("assembler.sliding_pos: slot index out of range "
                      "(index=%d, tensors=%zu)",
                      static_cast<int>(idx), tensors.size());
        return Status::INVALID_ARGUMENT;
    }
    if (C == 0) {
        CANN_LLM_LOGE("assembler.sliding_pos: slot present but sliding ring width "
                      "unavailable (sliding_window_head_dim unset / sliding_window<=0 "
                      "/ prefill_len empty) — refusing to forward residue write "
                      "positions");
        return Status::INVALID_ARGUMENT;
    }
    return WritePosValues(tensors[idx], values);
}

} // namespace

InputAssembler::InputAssembler(std::shared_ptr<KvCachePool> pool, int max_batch_size, int sliding_window,
                               int prefill_max, int sliding_window_head_dim)
    : pool_(std::move(pool)),
      max_batch_size_(max_batch_size),
      sliding_window_(sliding_window > 0 ? sliding_window : 0),
      prefill_max_(prefill_max > 0 ? prefill_max : 0),
      sw_head_dim_(sliding_window_head_dim > 0 ? sliding_window_head_dim : 0)
{}

struct InputAssembler::GraphInputs {
    MaskMode mode = MaskMode::Invalid;
    std::shared_ptr<ITensorBuffer> position;
    std::shared_ptr<ITensorBuffer> rotary;
    std::shared_ptr<ITensorBuffer> newPosition;
    std::shared_ptr<ITensorBuffer> fullMask;
    std::shared_ptr<ITensorBuffer> slidingMask;
    bool internalMask = false;
};

std::size_t InputAssembler::InferGraphRows(const GraphInputs& graph) noexcept
{
    if (graph.position) {
        return graph.position->GetSize() / sizeof(int32_t);
    }
    if (graph.newPosition) {
        return graph.newPosition->GetSize() / sizeof(int32_t);
    }
    if (graph.rotary) {
        constexpr std::size_t kRotaryRowBytes = 128u * sizeof(uint16_t);
        return graph.rotary->GetSize() / kRotaryRowBytes;
    }
    return 0;
}

struct InputAssembler::PrefillGeometry {
    std::size_t abs_start;
    std::size_t rows;
    std::size_t chunk_len;
    std::size_t kv_max;
    bool repeatLastRow;
};

Status InputAssembler::ValidateInternalMaskInputs(const std::shared_ptr<ITensorBuffer>& position,
                                                  const std::shared_ptr<ITensorBuffer>& rotary,
                                                  const std::shared_ptr<ITensorBuffer>& output)
{
    if (!output || output->GetTensorDesc().dataType != DataType::INT32 || output->GetSize() != sizeof(int32_t)) {
        return Status::INVALID_ARGUMENT;
    }
    if (position) {
        if (position->GetTensorDesc().dataType != DataType::INT32) {
            return Status::INVALID_ARGUMENT;
        }
        return Status::SUCCESS;
    }
    constexpr std::size_t kRotaryRowBytes = 128u * sizeof(uint16_t);
    if (!rotary || rotary->GetTensorDesc().dataType != DataType::FLOAT16 || rotary->GetSize() == 0 ||
        rotary->GetSize() % kRotaryRowBytes != 0) {
        return Status::INVALID_ARGUMENT;
    }
    return Status::SUCCESS;
}

struct InputAssembler::ResolveOptions {
    const char* phase = "";
    bool allow_missing_kv_pos = false;
    bool allow_maskless = false;
};

struct InputAssembler::SlotIndices {
    std::ptrdiff_t pos = -1;
    std::ptrdiff_t rotary = -1;
    std::ptrdiff_t newPos = -1;
    std::ptrdiff_t attention = -1;
    std::ptrdiff_t full = -1;
    std::ptrdiff_t sliding = -1;
    std::ptrdiff_t output = -1;
};

Status InputAssembler::ResolveGraphRows(const GraphInputs& graph, std::size_t kvMax, bool allowInternalMask,
                                        std::size_t* outRows)
{
    if ((allowInternalMask && graph.internalMask) || graph.mode == MaskMode::None) {
        *outRows = InferGraphRows(graph);
        return (*outRows == 0) ? Status::INVALID_STATE : Status::SUCCESS;
    }
    if (!graph.fullMask) {
        return Status::INVALID_STATE;
    }
    *outRows = graph.fullMask->GetSize() / (kvMax * ElemSize(graph.mode, graph.fullMask->GetTensorDesc().dataType));
    return Status::SUCCESS;
}

Status InputAssembler::BindPositionSlots(const TensorList& tensors, const SlotIndices& slots,
                                         const ResolveOptions& opts, GraphInputs& graph)
{
    const auto hasValidTensor = [&tensors](std::ptrdiff_t i) {
        return i >= 0 && static_cast<std::size_t>(i) < tensors.size() && tensors[i] != nullptr;
    };
    const bool hasRotary = hasValidTensor(slots.rotary);
    const bool posOk = (slots.pos < 0) ? hasRotary : hasValidTensor(slots.pos);
    const bool newPosOk = (slots.newPos < 0) ? opts.allow_missing_kv_pos : hasValidTensor(slots.newPos);
    if (!posOk || !newPosOk) {
        CANN_LLM_LOGE("executor.assemble.%s: slot index out of range (tensors=%zu)", opts.phase, tensors.size());
        return Status::INVALID_ARGUMENT;
    }
    graph.position = slots.pos >= 0 ? tensors[slots.pos] : nullptr;
    graph.rotary = hasRotary ? tensors[slots.rotary] : nullptr;
    graph.newPosition = slots.newPos >= 0 ? tensors[slots.newPos] : nullptr;
    return Status::SUCCESS;
}

Status InputAssembler::BindMaskSlots(const TensorList& tensors, const SlotIndices& slots, const ResolveOptions& opts,
                                     GraphInputs& graph)
{
    if (graph.mode == MaskMode::None) {
        return Status::SUCCESS;
    }
    const auto validIndex = [&tensors](std::ptrdiff_t i) {
        return i >= 0 && static_cast<std::size_t>(i) < tensors.size();
    };
    const auto mainMask = PickMaskSlot(graph.mode, slots.full, slots.attention);
    if (!validIndex(graph.internalMask ? slots.output : mainMask) ||
        (graph.mode == MaskMode::DualBoolSliding && !validIndex(slots.sliding))) {
        CANN_LLM_LOGE("executor.assemble.%s: slot index out of range (tensors=%zu)", opts.phase, tensors.size());
        return Status::INVALID_ARGUMENT;
    }
    if (graph.internalMask) {
        return ValidateInternalMaskInputs(graph.position, graph.rotary, tensors[slots.output]);
    }
    graph.fullMask = tensors[mainMask];
    if (graph.mode == MaskMode::DualBoolSliding) {
        graph.slidingMask = tensors[slots.sliding];
    }
    return Status::SUCCESS;
}

Status InputAssembler::ResolveGraphInputs(const TensorList& tensors, const TensorIndex& index,
                                          const ResolveOptions& opts, GraphInputs& graph)
{
    const SlotIndices slots{find_index(index, "position_ids"),     find_index(index, "rotary_cos_sin"),
                            find_index(index, "new_kv_cache_pos"), find_index(index, "attention_mask"),
                            find_index(index, "mask_full"),        find_index(index, "mask_sliding"),
                            find_index(index, "output_pos")};
    graph.internalMask = std::strcmp(opts.phase, "prefill") == 0 && slots.attention < 0 && slots.full < 0 &&
                         slots.sliding < 0 && slots.output >= 0;
    graph.mode = DetectMaskMode(slots.attention, slots.full, slots.sliding, opts.allow_maskless && !graph.internalMask);
    if (graph.mode == MaskMode::Invalid && !graph.internalMask) {
        CANN_LLM_LOGE("executor.assemble.%s: invalid mask slots (attention_mask=%d, mask_full=%d, "
                      "mask_sliding=%d; need exactly one of: attention_mask | mask_full+mask_sliding)",
                      opts.phase, static_cast<int>(slots.attention), static_cast<int>(slots.full),
                      static_cast<int>(slots.sliding));
        return Status::INVALID_ARGUMENT;
    }
    if (const Status st = BindPositionSlots(tensors, slots, opts, graph); !st.ok()) {
        return st;
    }
    return BindMaskSlots(tensors, slots, opts, graph);
}

Status InputAssembler::WritePositionPair(const GraphInputs& graph, const int32_t* pos, const int32_t* npos,
                                         std::size_t rows)
{
    const Status pos_status = graph.position ? WritePosValuesRaw(graph.position, pos, rows, true) : Status::SUCCESS;
    return (pos_status.ok() && graph.newPosition) ? WritePosValuesRaw(graph.newPosition, npos, rows, true) : pos_status;
}

Status InputAssembler::FillDualBoolPrefillPositions(const GraphInputs& graph, const PrefillGeometry& geometry)
{
    // position_ids / new_kv_cache_pos 全行确定性填充（P0，Python 标杆 run_gemma4_gen.py build_prefill）
    const auto& [abs_start, rows, chunk_len, kv_max, repeatLastRow] = geometry;
    static_cast<void>(repeatLastRow);
    std::vector<int32_t> pos_values(rows);
    const std::size_t last_real_slot = pool_->MapSlot(abs_start + chunk_len - 1);
    bool clamped = false;
    for (std::size_t i = 0; i < rows; ++i) {
        std::size_t p = pool_->MapSlot(abs_start + i); // 尾行续 arange（环形）
        if (i >= chunk_len && p == last_real_slot) {
            p = last_real_slot;
            clamped = true;
        }
        pos_values[i] = static_cast<int32_t>(p);
    }
    if (clamped) {
        CANN_LLM_LOGW("executor.assemble.prefill: ring width < padding rows (kv_max=%zu, rows=%zu, chunk_len=%zu)",
                      kv_max, rows, chunk_len);
    }
    return WritePositionPair(graph, pos_values.data(), pos_values.data(), rows);
}

Status InputAssembler::FillPrefillPositions(const GraphInputs& graph, const PrefillGeometry& geometry)
{
    if (graph.mode == MaskMode::DualBoolSliding) {
        return FillDualBoolPrefillPositions(graph, geometry);
    }
    const auto fillArrays = [this, &geometry](int32_t* pos_out, int32_t* npos_out) {
        for (std::size_t i = 0; i < geometry.rows; ++i) {
            const auto abs = geometry.abs_start + i;
            const auto pos = (i < geometry.chunk_len) ?
                                 abs :
                                 (geometry.repeatLastRow ? geometry.abs_start + geometry.chunk_len - 1 :
                                                           std::min(abs, geometry.kv_max - 1));
            pos_out[i] = static_cast<int32_t>(pos);
            npos_out[i] = static_cast<int32_t>(pool_->MapSlot(pos));
        }
    };
    if (geometry.rows <= 16u) {
        std::array<int32_t, 16> pos_stack{};
        std::array<int32_t, 16> npos_stack{};
        fillArrays(pos_stack.data(), npos_stack.data());
        return WritePositionPair(graph, pos_stack.data(), npos_stack.data(), geometry.rows);
    }
    std::vector<int32_t> pos_values(geometry.rows);
    std::vector<int32_t> npos_values(geometry.rows);
    fillArrays(pos_values.data(), npos_values.data());
    return WritePositionPair(graph, pos_values.data(), npos_values.data(), geometry.rows);
}

bool InputAssembler::TryIncrementalLinearMask(const std::shared_ptr<ITensorBuffer>& mask,
                                              const std::vector<int32_t>& logPositions, std::size_t rows,
                                              std::size_t kvMax)
{
    const DataType full_dt = mask ? mask->GetTensorDesc().dataType : DataType::FLOAT32;
    if (cached_linear_mask_buf_.lock() != mask || cached_linear_mask_rows_ != rows ||
        cached_linear_mask_width_ != kvMax || cached_linear_mask_dtype_ != full_dt) {
        return false;
    }
    const LinearMaskUpdateParams params{&logPositions, &cached_linear_mask_q_, rows, kvMax,
                                        cached_linear_mask_valid_rows_};
    return TryDispatchLinearMaskIncremental(full_dt, mask, params);
}

void InputAssembler::UpdateLinearMaskCache(const std::shared_ptr<ITensorBuffer>& mask,
                                           const std::vector<int32_t>& logPositions, std::size_t rows,
                                           std::size_t kvMax)
{
    const DataType full_dt = mask ? mask->GetTensorDesc().dataType : DataType::FLOAT32;
    if (!IsSupportedMaskDtype(full_dt)) {
        InvalidateLinearMaskCache();
        return;
    }
    cached_linear_mask_buf_ = mask;
    cached_linear_mask_rows_ = rows;
    cached_linear_mask_width_ = kvMax;
    cached_linear_mask_valid_rows_ = logPositions.size();
    cached_linear_mask_dtype_ = full_dt;
    cached_linear_mask_q_ = logPositions;
}

Status InputAssembler::FillMasks(const GraphInputs& graph, const std::vector<int32_t>& logPositions, std::size_t rows,
                                 std::size_t kvMax, bool skipMask)
{
    if (graph.mode == MaskMode::None || (skipMask && graph.mode == MaskMode::FloatSingle)) {
        return Status::SUCCESS;
    }
    if (graph.mode == MaskMode::DualBoolSliding && sliding_window_ == 0 && !warned_window_) {
        warned_window_ = true;
        CANN_LLM_LOGW("assembler.mask: graph has mask_sliding slot but sliding_window=0 "
                      "(meta_json missing?) — sliding layers degrade to full causal");
    }
    const bool linear_slots = IsLinearMaskEligible(graph.fullMask, logPositions, rows, kvMax, pool_.get());
    Status status = Status::SUCCESS;
    const bool updated_inc = linear_slots && TryIncrementalLinearMask(graph.fullMask, logPositions, rows, kvMax);
    if (!updated_inc) {
        status = WriteMask(graph.fullMask, logPositions, {rows, kvMax, 0, MaskRing::Anchored}, pool_.get());
    }
    if (status.ok() && linear_slots) {
        UpdateLinearMaskCache(graph.fullMask, logPositions, rows, kvMax);
    } else {
        InvalidateLinearMaskCache();
    }
    if (!status.ok() || graph.mode == MaskMode::FloatSingle) {
        return status;
    }
    const bool useSlidingRing = sw_head_dim_ > 0;
    const auto width = useSlidingRing ? SlidingLayerWidth(sliding_window_, prefill_max_) : kvMax;
    const auto ring = useSlidingRing ? MaskRing::Sliding : MaskRing::Anchored;
    return WriteMask(graph.slidingMask, logPositions, {rows, width, sliding_window_, ring}, pool_.get());
}

Status InputAssembler::FillPrefillSliding(const TensorList& tensors, const TensorIndex& index,
                                          const PrefillGeometry& geometry) const
{
    const auto width = sw_head_dim_ > 0 ? SlidingLayerWidth(sliding_window_, prefill_max_) : 0;
    if (width == 0) {
        return WriteSlidingPos(tensors, index, {}, width);
    }
    const auto values = SlidingPosValues(geometry.abs_start, geometry.rows, geometry.chunk_len, width);
    return values ? WriteSlidingPos(tensors, index, *values, width) : Status::SUCCESS;
}

Status InputAssembler::FillDecodePositions(const GraphInputs& graph, const std::vector<std::size_t>& absPos,
                                           const std::vector<std::size_t>& cursors, std::size_t rows)
{
    const bool gemma = graph.mode == MaskMode::DualBoolSliding;
    const auto usedRows = gemma ? rows : absPos.size();
    std::vector<int32_t> positions(usedRows);
    std::vector<int32_t> writePositions(usedRows);
    for (std::size_t i = 0; i < usedRows; ++i) {
        const auto index = i < absPos.size() ? i : 0;
        positions[i] = static_cast<int32_t>(absPos[index]);
        writePositions[i] = static_cast<int32_t>(cursors[index]);
    }
    if (!gemma) {
        if (graph.position) {
            write_i32(graph.position, positions);
        }
        if (graph.newPosition) {
            write_i32(graph.newPosition, writePositions);
        }
        return Status::SUCCESS;
    }
    const auto status = graph.position ? WritePosValues(graph.position, positions) : Status::SUCCESS;
    return (status.ok() && graph.newPosition) ? WritePosValues(graph.newPosition, writePositions) : status;
}

Status InputAssembler::FillDecodeSliding(const TensorList& tensors, const TensorIndex& index,
                                         const std::vector<std::size_t>& absPos, std::size_t rows) const
{
    const auto width = sw_head_dim_ > 0 ? SlidingLayerWidth(sliding_window_, prefill_max_) : 0;
    std::vector<int32_t> values(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto position = absPos[i < absPos.size() ? i : 0];
        values[i] = width > 0 ? static_cast<int32_t>(position % width) : 0;
    }
    return WriteSlidingPos(tensors, index, values, width);
}

namespace {

Status RepeatLastPrefillRow(const std::shared_ptr<ITensorBuffer>& tensor, std::size_t rows, std::size_t chunkLen)
{
    if (!tensor || !tensor->GetData() || tensor->GetSize() == 0 || tensor->GetSize() % rows != 0) {
        return Status::INVALID_ARGUMENT;
    }
    const auto rowBytes = tensor->GetSize() / rows;
    auto* data = static_cast<char*>(tensor->GetData());
    const auto* last = data + (chunkLen - 1) * rowBytes;
    for (std::size_t row = chunkLen; row < rows; ++row) {
        if (memcpy_s(data + row * rowBytes, rowBytes, last, rowBytes) != EOK) {
            return Status::FAILURE;
        }
    }
    return Status::SUCCESS;
}

} // namespace

Status InputAssembler::RepeatFloatPrefillInputs(const TensorList& tensors, const TensorIndex& index,
                                                const PrefillGeometry& geometry)
{
    // Copy the same attention row and token or embeddings as well as positions.
    // This keeps every duplicate row's computation identical to the last real row.
    constexpr const char* ROW_INPUTS[] = {
        "attention_mask",    "input_ids",          kEmbedSlotName,         kEmbedSlotAlias,
        kEmbedScaleSlotName, kEmbedScaleSlotAlias, kTokenIdentitySlotName, kTokenIdentityScaleSlotName,
        "sliding_kv_pos"};
    for (auto name : ROW_INPUTS) {
        const auto i = index.find(name);
        if (i == index.end()) {
            continue;
        }
        if (i->second >= tensors.size()) {
            return Status::INVALID_ARGUMENT;
        }
        const auto status = RepeatLastPrefillRow(tensors[i->second], geometry.rows, geometry.chunk_len);
        if (!status.ok()) {
            return status;
        }
    }
    return Status::SUCCESS;
}

Status InputAssembler::AssembleVerify(SlotId slot, std::size_t verify_len, TensorList& tensors,
                                      const TensorIndex& name_index, bool allow_missing_kv_pos)
{
    InvalidateTreeMaskCache();
    if (!pool_) {
        return Status::INVALID_STATE;
    }
    if (slot < 0 || verify_len == 0) {
        return Status::INVALID_ARGUMENT;
    }
    GraphInputs graph;
    if (const auto st = ResolveGraphInputs(tensors, name_index, {"verify", allow_missing_kv_pos, false}, graph);
        !st.ok()) {
        return st;
    }
    const std::size_t abs_start = pool_->TotalWritten(slot);
    const std::size_t kv_max = static_cast<std::size_t>(pool_->kv_cache_max_len());
    if (kv_max == 0 || !graph.fullMask) {
        return kv_max == 0 ? Status::FAILURE : Status::INVALID_STATE;
    }
    const std::size_t rows = graph.fullMask->GetSize() /
                             (kv_max * ElemSize(graph.mode, graph.fullMask->GetTensorDesc().dataType));
    if (rows < verify_len) {
        return Status::INVALID_ARGUMENT;
    }
    const PrefillGeometry geom{abs_start, rows, verify_len, kv_max, false};
    if (const auto st = FillPrefillPositions(graph, geom); !st.ok()) {
        return st;
    }
    if (const auto st = FillPrefillSliding(tensors, name_index, geom); !st.ok()) {
        return st;
    }
    if (const auto st = FillPrefillMasks(graph, geom); !st.ok()) {
        return st;
    }
    return FillOutputPos(tensors, name_index, 0);
}

Status InputAssembler::FillTreePositions(const GraphInputs& graph, const TreeVerifySpec& spec,
                                         const PrefillGeometry& geometry)
{
    int32_t max_depth = 0;
    for (std::size_t i = 0; i < spec.verify_len; ++i) {
        if ((*spec.tree_depths)[i] > max_depth) {
            max_depth = (*spec.tree_depths)[i];
        }
    }
    std::vector<int32_t> pos_values(geometry.rows);
    std::vector<int32_t> npos_values(geometry.rows);
    for (std::size_t i = 0; i < geometry.rows; ++i) {
        const std::size_t raw_pos = (i < spec.verify_len) ?
                                        (geometry.abs_start +
                                         static_cast<std::size_t>(std::max<int32_t>(0, (*spec.tree_depths)[i]))) :
                                        (geometry.abs_start + static_cast<std::size_t>(max_depth + 1) +
                                         (i - spec.verify_len));
        pos_values[i] = static_cast<int32_t>(std::min(raw_pos, geometry.kv_max - 1));
        npos_values[i] = static_cast<int32_t>(pool_->MapSlot(std::min(geometry.abs_start + i, geometry.kv_max - 1)));
    }
    const Status pos_st = graph.position ? WritePosValues(graph.position, pos_values, true) : Status::SUCCESS;
    return (pos_st.ok() && graph.newPosition) ? WritePosValues(graph.newPosition, npos_values, true) : pos_st;
}

Status InputAssembler::FillTreeMasks(const GraphInputs& graph, const TreeVerifySpec& spec,
                                     const PrefillGeometry& geometry)
{
    TreeMaskIncrementalHint hint{};
    const bool single_anchored = (graph.mode == MaskMode::FloatSingle) && (spec.verify_len > 0) &&
                                 (geometry.abs_start + spec.verify_len <= geometry.kv_max) &&
                                 (!pool_ ||
                                  (pool_->MapSlot(0) == 0 && pool_->MapSlot(geometry.abs_start + spec.verify_len - 1) ==
                                                                 geometry.abs_start + spec.verify_len - 1));
    if (single_anchored && graph.fullMask) {
        const auto prev_buf = cached_tree_mask_buf_.lock();
        if (prev_buf == graph.fullMask && cached_tree_mask_rows_ == geometry.rows &&
            geometry.abs_start >= cached_tree_mask_clean_prefix_ && cached_tree_mask_dirty_end_ <= geometry.kv_max &&
            cached_tree_mask_valid_rows_ <= geometry.rows) {
            hint.active = true;
            hint.prev_prefix = cached_tree_mask_clean_prefix_;
            hint.prev_dirty_end = cached_tree_mask_dirty_end_;
            hint.prev_valid_rows = cached_tree_mask_valid_rows_;
        }
    }
    const TreeMaskParams full_tp{geometry.abs_start, spec.verify_len, spec.tree_parents,
                                 MaskGeometry{geometry.rows, geometry.kv_max, 0, MaskRing::Anchored}, hint};
    const Status st = WriteTreeMask(graph.fullMask, full_tp, pool_.get());
    if (st.ok() && single_anchored && graph.fullMask) {
        cached_tree_mask_buf_ = graph.fullMask;
        cached_tree_mask_clean_prefix_ = geometry.abs_start;
        cached_tree_mask_dirty_end_ = geometry.abs_start + spec.verify_len;
        cached_tree_mask_rows_ = geometry.rows;
        cached_tree_mask_valid_rows_ = spec.verify_len;
    } else {
        InvalidateTreeMaskCache();
    }
    if (!st.ok() || graph.mode == MaskMode::FloatSingle) {
        return st;
    }
    const bool use_sliding = sw_head_dim_ > 0;
    const std::size_t width = use_sliding ? SlidingLayerWidth(sliding_window_, prefill_max_) : geometry.kv_max;
    const MaskRing ring = use_sliding ? MaskRing::Sliding : MaskRing::Anchored;
    const TreeMaskParams slide_tp{geometry.abs_start,
                                  spec.verify_len,
                                  spec.tree_parents,
                                  MaskGeometry{geometry.rows, width, sliding_window_, ring},
                                  {}};
    return WriteTreeMask(graph.slidingMask, slide_tp, pool_.get());
}

Status InputAssembler::AssembleVerifyTree(const TreeVerifySpec& spec, TensorList& tensors,
                                          const TensorIndex& name_index)
{
    InvalidateLinearMaskCache();
    if (!pool_) {
        return Status::INVALID_STATE;
    }
    if (spec.slot < 0 || spec.verify_len == 0 || !spec.tree_parents || !spec.tree_depths ||
        spec.tree_parents->size() < spec.verify_len || spec.tree_depths->size() < spec.verify_len) {
        return Status::INVALID_ARGUMENT;
    }
    GraphInputs graph;
    if (const auto st = ResolveGraphInputs(tensors, name_index, {"verify_tree", spec.allow_missing_kv_pos, false},
                                           graph);
        !st.ok()) {
        return st;
    }
    const std::size_t abs_start = pool_->TotalWritten(spec.slot);
    const std::size_t kv_max = static_cast<std::size_t>(pool_->kv_cache_max_len());
    if (kv_max == 0 || !graph.fullMask) {
        return kv_max == 0 ? Status::FAILURE : Status::INVALID_STATE;
    }
    const std::size_t rows = graph.fullMask->GetSize() /
                             (kv_max * ElemSize(graph.mode, graph.fullMask->GetTensorDesc().dataType));
    if (rows < spec.verify_len) {
        return Status::INVALID_ARGUMENT;
    }
    const PrefillGeometry geom{abs_start, rows, spec.verify_len, kv_max, false};
    if (const auto st = FillTreePositions(graph, spec, geom); !st.ok()) {
        return st;
    }
    if (const auto st = FillPrefillSliding(tensors, name_index, geom); !st.ok()) {
        return st;
    }
    if (const auto st = FillTreeMasks(graph, spec, geom); !st.ok()) {
        return st;
    }
    return FillOutputPos(tensors, name_index, 0);
}

Status InputAssembler::FillPrefillStep(const GraphInputs& graph, TensorList& tensors, const TensorIndex& name_index,
                                       const PrefillGeometry& geometry, bool skip_mask)
{
    if (const Status st = FillPrefillPositions(graph, geometry); !st.ok()) {
        return st;
    }
    if (const Status st = FillPrefillSliding(tensors, name_index, geometry); !st.ok()) {
        return st;
    }
    if (const Status st = FillPrefillMasks(graph, geometry, skip_mask); !st.ok()) {
        return st;
    }
    if (geometry.repeatLastRow) {
        if (const Status st = RepeatFloatPrefillInputs(tensors, name_index, geometry); !st.ok()) {
            return st;
        }
    }
    return FillOutputPos(tensors, name_index, static_cast<std::int64_t>(geometry.chunk_len - 1));
}

Status InputAssembler::AssemblePrefill(SlotId slot, std::size_t chunk_len, TensorList& tensors,
                                       const TensorIndex& name_index, PrefillAssembleFlags flags)
{
    InvalidateTreeMaskCache();
    if (!pool_ || slot < 0 || chunk_len == 0) {
        return pool_ ? Status::INVALID_ARGUMENT : Status::INVALID_STATE;
    }
    GraphInputs graph;
    const ResolveOptions opts{"prefill", flags.allow_missing_kv_pos, flags.skip_mask};
    if (const auto status = ResolveGraphInputs(tensors, name_index, opts, graph); !status.ok()) {
        return status;
    }
    const auto absStart = pool_->TotalWritten(slot);
    const auto kvMax = static_cast<std::size_t>(pool_->kv_cache_max_len());
    if (kvMax == 0) {
        CANN_LLM_LOGE("executor.assemble.prefill: empty KV capacity (slot=%d)", static_cast<int>(slot));
        return Status::FAILURE;
    }
    std::size_t rows = 0;
    if (const auto status = ResolveGraphRows(graph, kvMax, true, &rows); !status.ok()) {
        return status;
    }
    if (rows < chunk_len) {
        CANN_LLM_LOGE("executor.assemble.prefill: mask rows=%zu < chunk_len=%zu (kv_max=%zu)", rows, chunk_len, kvMax);
        return Status::INVALID_ARGUMENT;
    }
    const bool repeatLastRow = graph.mode == MaskMode::FloatSingle && rows > chunk_len &&
                               (absStart >= kvMax || chunk_len >= kvMax - absStart);
    const PrefillGeometry geometry{absStart, rows, chunk_len, kvMax, repeatLastRow};
    const Status status = FillPrefillStep(graph, tensors, name_index, geometry, flags.skip_mask);
    return status.ok() ? AdvanceSlot(slot, chunk_len, "prefill") : status;
}

Status InputAssembler::FillPrefillMasks(const GraphInputs& graph, const PrefillGeometry& geometry, bool skipMask)
{
    if (graph.internalMask || graph.mode == MaskMode::None || (skipMask && graph.mode == MaskMode::FloatSingle)) {
        return Status::SUCCESS;
    }
    std::vector<int32_t> positions(geometry.chunk_len);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        positions[i] = static_cast<int32_t>(geometry.abs_start + i);
    }
    return FillMasks(graph, positions, geometry.rows, geometry.kv_max, skipMask);
}

Status InputAssembler::AdvanceSlot(SlotId slot, std::size_t count, const char* phase)
{
    const auto status = pool_->Advance(slot, count);
    if (!status.ok()) {
        CANN_LLM_LOGE("executor.assemble.%s: kv advance failed (slot=%d, kv capacity exceeded?)", phase,
                      static_cast<int>(slot));
    }
    return status;
}

struct InputAssembler::DecodeGeometry {
    std::size_t kvMax;
    std::vector<std::size_t> absPos;
    std::vector<std::size_t> cursors;
    bool skipMask = false;
};

Status InputAssembler::AssembleDecode(const std::vector<SlotId>& slots, TensorList& tensors,
                                      const TensorIndex& name_index, bool allow_missing_kv_pos, bool skip_mask)
{
    InvalidateTreeMaskCache();
    if (!pool_) {
        return Status::INVALID_STATE;
    }
    if (slots.empty()) {
        return Status::INVALID_ARGUMENT;
    }
    GraphInputs graph;
    const ResolveOptions opts{"decode", allow_missing_kv_pos, skip_mask};
    if (const auto status = ResolveGraphInputs(tensors, name_index, opts, graph); !status.ok()) {
        return status;
    }
    const auto kvMax = static_cast<std::size_t>(pool_->kv_cache_max_len());
    std::vector<std::size_t> absPos(slots.size());
    std::vector<std::size_t> cursors(slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] < 0) {
            return Status::INVALID_ARGUMENT;
        }
        absPos[i] = pool_->TotalWritten(slots[i]);
        cursors[i] = pool_->NextPosition(slots[i]);
    }
    return FillDecodeGraph(slots, tensors, name_index, graph,
                           {kvMax, std::move(absPos), std::move(cursors), skip_mask});
}

Status InputAssembler::FillDecodeGraph(const std::vector<SlotId>& slots, const TensorList& tensors,
                                       const TensorIndex& index, const GraphInputs& graph,
                                       const DecodeGeometry& geometry)
{
    const auto& [kvMax, absPos, cursors, skipMask] = geometry;
    if (kvMax == 0) {
        CANN_LLM_LOGE("executor.assemble.decode: empty KV capacity");
        return Status::FAILURE;
    }
    std::size_t rows = 0;
    if (const auto status = ResolveGraphRows(graph, kvMax, false, &rows); !status.ok()) {
        return status;
    }
    if (rows < slots.size()) {
        CANN_LLM_LOGE("executor.assemble.decode: mask rows=%zu < batch=%zu (kv_max=%zu)", rows, slots.size(), kvMax);
        return Status::INVALID_ARGUMENT;
    }
    if (const auto status = FillDecodePositions(graph, absPos, cursors, rows); !status.ok()) {
        return status;
    }
    if (const auto status = FillDecodeSliding(tensors, index, absPos, rows); !status.ok()) {
        return status;
    }
    if (graph.mode != MaskMode::None && !(skipMask && graph.mode == MaskMode::FloatSingle)) {
        const std::vector<int32_t> logPositions(absPos.begin(), absPos.end());
        if (const auto status = FillMasks(graph, logPositions, rows, kvMax, skipMask); !status.ok()) {
            return status;
        }
    }
    if (const auto status = FillOutputPos(tensors, index, 0); !status.ok()) {
        return status;
    }
    for (const SlotId slot : slots) {
        if (const auto status = AdvanceSlot(slot, 1, "decode"); !status.ok()) {
            return status;
        }
    }
    return Status::SUCCESS;
}

} // namespace cann_local_lm::engine
