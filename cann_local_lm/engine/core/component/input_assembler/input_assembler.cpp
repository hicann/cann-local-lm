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
Status WritePosValues(const std::shared_ptr<ITensorBuffer>& t, const std::vector<int32_t>& values,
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
    const std::size_t need = values.size() * sizeof(int32_t);
    if (t->GetSize() < need || (requireFullBuffer && t->GetSize() != need)) {
        CANN_LLM_LOGE("assembler.pos: pos slot capacity %zu bytes does not fit %zu values (%zu bytes)", t->GetSize(),
                      values.size(), need);
        return Status::INVALID_ARGUMENT;
    }
    if (need != 0 && memcpy_s(t->GetData(), t->GetSize(), values.data(), need) != EOK) {
        return Status::FAILURE;
    }
    return Status::SUCCESS;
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
Status WriteMaskTyped(const std::shared_ptr<ITensorBuffer>& t, const std::vector<int32_t>& q_abs,
                      const MaskGeometry& geometry, const KvCachePool* pool)
{
    const auto& [rows, width, window, ring] = geometry;
    if (!t || !t->GetData() || width == 0) {
        return Status::INVALID_STATE;
    }
    constexpr std::size_t ELEM = MaskTraits<T>::ELEM;
    const std::size_t expect = rows * width * ELEM;
    if (t->GetSize() != expect) {
        CANN_LLM_LOGE("assembler.mask: size mismatch "
                      "(rows=%zu × width=%zu × %zu bytes = %zu, got %zu)",
                      rows, width, ELEM, expect, t->GetSize());
        return Status::INVALID_ARGUMENT;
    }
    if (q_abs.size() > rows) {
        CANN_LLM_LOGE("assembler.mask: valid rows %zu > slot rows %zu", q_abs.size(), rows);
        return Status::INVALID_ARGUMENT;
    }
    // 防御复验：分带窗口须不超列宽（新契 width=C=W+P 恒 > window=W、旧契
    // width=kv_max 承载 window=W——sliding_kv_seq_dim_rebind D5）。window >
    // width 照抄旧退化口径（banded=false 全因果），不静默错窗。
    const bool banded = (window > 0) && (static_cast<std::size_t>(window) <= width);
    auto* base = static_cast<T*>(t->GetData());
    const T block_val = MaskTraits<T>::Block();
    const T attend_val = MaskTraits<T>::Attend();
    std::fill(base, base + rows * width, block_val); // 屏蔽；padding 行由此保持
    for (std::size_t r = 0; r < q_abs.size(); ++r) {
        const int32_t q = q_abs[r];
        if (q < 0) {
            continue; // 防御：负绝对位（不可达）不 attend
        }
        T* row = base + r * width;
        if (!banded && static_cast<std::size_t>(q) >= width - 1) {
            // 逻辑位集覆盖全环（绕回满圈 / 全因果长序列）：整行全 attend，短路
            std::fill(row, row + width, attend_val);
            continue;
        }
        const int32_t lo = banded ? std::max<int32_t>(0, q - window + 1) : 0;
        for (int32_t j = lo; j <= q; ++j) {
            const std::size_t slot = (ring == MaskRing::Sliding) ? static_cast<std::size_t>(j) % width :
                                                                   (pool ? pool->MapSlot(static_cast<std::size_t>(j)) :
                                                                           static_cast<std::size_t>(j));
            row[slot] = attend_val; // attend（逻辑位→物理槽）
        }
    }
    return Status::SUCCESS;
}

/// mask 写入统一入口（模板化统一入口 S3）：按工位 dtype 分派到对应
/// WriteMaskTyped 实例化。新增 dtype 只在此 switch 加一个 case（R1）。
/// BOOL/INT8 共用 uint8_t 实例化（INT8 WARN 同旧路径）；FLOAT16 走 fp16_t
/// 软件类型（data_type_utils.h）；未列出 dtype → INVALID_ARGUMENT。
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

/// mask 工位模式（docs/mask_fill.md §5.4）：按三个工位名在场情况分派。
enum class MaskMode {
    FloatSingle, ///< 旧路径：单 attention_mask（float，qwen）
    GemmaBool,   ///< gemma4：mask_full + mask_sliding（bool）
    Invalid,     ///< 都缺 / 只有其一 / 三者并存 → INVALID_ARGUMENT
};

MaskMode DetectMaskMode(std::ptrdiff_t idx_attn, std::ptrdiff_t idx_full, std::ptrdiff_t idx_sliding)
{
    const bool has_attn = idx_attn >= 0;
    const bool has_full = idx_full >= 0;
    const bool has_sliding = idx_sliding >= 0;
    if (has_attn && !has_full && !has_sliding) {
        return MaskMode::FloatSingle;
    }
    if (!has_attn && has_full && has_sliding) {
        return MaskMode::GemmaBool;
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
    return mode == MaskMode::GemmaBool ? idx_full : idx_attn;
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
    std::shared_ptr<ITensorBuffer> newPosition;
    std::shared_ptr<ITensorBuffer> fullMask;
    std::shared_ptr<ITensorBuffer> slidingMask;
    bool internalMask = false;
};

struct InputAssembler::PrefillGeometry {
    std::size_t abs_start;
    std::size_t rows;
    std::size_t chunk_len;
    std::size_t kv_max;
    bool repeatLastRow;
};

Status InputAssembler::ValidateInternalMaskInputs(const std::shared_ptr<ITensorBuffer>& position,
                                                  const std::shared_ptr<ITensorBuffer>& output)
{
    if (!position || position->GetTensorDesc().dataType != DataType::INT32 || !output ||
        output->GetTensorDesc().dataType != DataType::INT32 || output->GetSize() != sizeof(int32_t)) {
        return Status::INVALID_ARGUMENT;
    }
    return Status::SUCCESS;
}

Status InputAssembler::ResolveGraphInputs(const TensorList& tensors, const TensorIndex& index, const char* phase,
                                          GraphInputs& graph)
{
    const auto pos = find_index(index, "position_ids");
    const auto newPos = find_index(index, "new_kv_cache_pos");
    const auto attention = find_index(index, "attention_mask");
    const auto full = find_index(index, "mask_full");
    const auto sliding = find_index(index, "mask_sliding");
    if (pos < 0 || newPos < 0) {
        CANN_LLM_LOGE("executor.assemble.%s: missing input slot(s) (position_ids=%d, new_kv_cache_pos=%d)", phase,
                      static_cast<int>(pos), static_cast<int>(newPos));
        return Status::INVALID_ARGUMENT;
    }
    graph.mode = DetectMaskMode(attention, full, sliding);
    const auto output = find_index(index, "output_pos");
    graph.internalMask = std::strcmp(phase, "prefill") == 0 && attention < 0 && full < 0 && sliding < 0 && output >= 0;
    if (graph.mode == MaskMode::Invalid && !graph.internalMask) {
        CANN_LLM_LOGE("executor.assemble.%s: invalid mask slots (attention_mask=%d, mask_full=%d, "
                      "mask_sliding=%d; need exactly one of: attention_mask | mask_full+mask_sliding)",
                      phase, static_cast<int>(attention), static_cast<int>(full), static_cast<int>(sliding));
        return Status::INVALID_ARGUMENT;
    }
    const auto validIndex = [&tensors](std::ptrdiff_t i) {
        return i >= 0 && static_cast<std::size_t>(i) < tensors.size();
    };
    const auto mainMask = PickMaskSlot(graph.mode, full, attention);
    if (!validIndex(pos) || !validIndex(newPos) || !validIndex(graph.internalMask ? output : mainMask) ||
        (graph.mode == MaskMode::GemmaBool && !validIndex(sliding))) {
        CANN_LLM_LOGE("executor.assemble.%s: slot index out of range (tensors=%zu)", phase, tensors.size());
        return Status::INVALID_ARGUMENT;
    }
    graph.position = tensors[pos];
    graph.newPosition = tensors[newPos];
    if (graph.internalMask) {
        const auto& outputPos = tensors[output];
        return ValidateInternalMaskInputs(graph.position, outputPos);
    } else {
        graph.fullMask = tensors[mainMask];
    }
    if (graph.mode == MaskMode::GemmaBool) {
        graph.slidingMask = tensors[sliding];
    }
    return Status::SUCCESS;
}

Status InputAssembler::FillPrefillPositions(const GraphInputs& graph, const PrefillGeometry& geometry)
{
    const auto& [abs_start, rows, chunk_len, kv_max, repeatLastRow] = geometry;
    if (graph.mode == MaskMode::GemmaBool) {
        // position_ids / new_kv_cache_pos 全行确定性填充（P0，Python 标杆
        // run_gemma4_gen.py build_prefill：arange(start_pos, start_pos+seq) 一行
        // 不遗——input_tensors_ 跨 Forward 复用，图逐行按 new_kv_cache_pos[row]
        // scatter 写 KV，尾行残值 = 上一 chunk/请求的写入位 → 覆写本请求前面的
        // 真实 KV / 越界写）。
        //   - 真实行 [0, chunk_len)：position_ids = 绝对位 abs_start+i（R4）；
        //     new_kv_cache_pos = MapSlot(abs_start+i)（物理槽，环形跳变合法值，
        //     f4a0d60 全行确定性重写防线下无残值）。
        //   - padding 行 [chunk_len, rows)：续 arange（MapSlot 环形）落圆环
        //     未来未写位，后续真实写入前被 mask 不可达、写入时即被覆盖。
        // 错位配置（kv_max 非 rows 整倍数，abs_start+rows 绝对值越 kv_max）：
        // 尾值 clamp 到 MapSlot(abs_start+chunk_len-1)（本块末真实写位；多行
        // 同位互写无实害）+ WARN。
        std::vector<int32_t> pos_values(rows);
        const std::size_t last_real_slot = pool_->MapSlot(abs_start + chunk_len - 1);
        bool clamped = false;
        for (std::size_t i = 0; i < rows; ++i) {
            std::size_t p = pool_->MapSlot(abs_start + i); // 尾行续 arange（环形）
            if (i >= chunk_len && p == last_real_slot) {
                // 绕回小环且 ring 宽 < rows-chunk_len：padding 覆满一圈后首槽
                // 重新对上末真实写位 → clamp 防砸（ring ≥ rows-chunk_len 的常
                // 规配置天然不触发）。
                p = last_real_slot;
                clamped = true;
            }
            pos_values[i] = static_cast<int32_t>(p);
        }
        if (clamped) {
            CANN_LLM_LOGW("executor.assemble.prefill: ring width < padding rows (kv_max=%zu, "
                          "rows=%zu, chunk_len=%zu) — padding tail clamped to last real slot "
                          "%zu",
                          kv_max, rows, chunk_len, last_real_slot);
        }
        Status pos_status = WritePosValues(graph.position, pos_values, true);
        if (!pos_status.ok()) {
            return pos_status;
        }
        pos_status = WritePosValues(graph.newPosition, pos_values, true);
        if (!pos_status.ok()) {
            return pos_status;
        }
    } else {
        // Float graphs use absolute RoPE positions and physical KV slots.
        // Use masked-off future slots when available. With a full cache, padding
        // repeats the final real row so duplicate scatter writes have identical values.
        std::vector<int32_t> pos_values(rows);
        std::vector<int32_t> npos_values(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            const auto abs = abs_start + i;
            auto pos = abs;
            if (i >= chunk_len) {
                pos = repeatLastRow ? abs_start + chunk_len - 1 : std::min(abs, kv_max - 1);
            }
            pos_values[i] = static_cast<int32_t>(pos);
            npos_values[i] = static_cast<int32_t>(pool_->MapSlot(pos));
        }
        Status pos_status = WritePosValues(graph.position, pos_values, true);
        if (!pos_status.ok()) {
            return pos_status;
        }
        return WritePosValues(graph.newPosition, npos_values, true);
    }

    return Status::SUCCESS;
}

Status InputAssembler::FillMasks(const GraphInputs& graph, const std::vector<int32_t>& logPositions, std::size_t rows,
                                 std::size_t kvMax)
{
    if (graph.mode == MaskMode::GemmaBool && sliding_window_ == 0 && !warned_window_) {
        warned_window_ = true;
        CANN_LLM_LOGW("assembler.mask: graph has mask_sliding slot but sliding_window=0 "
                      "(meta_json missing?) — sliding layers degrade to full causal");
    }
    const auto status = WriteMask(graph.fullMask, logPositions, {rows, kvMax, 0, MaskRing::Anchored}, pool_.get());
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
    const bool gemma = graph.mode == MaskMode::GemmaBool;
    const auto usedRows = gemma ? rows : absPos.size();
    std::vector<int32_t> positions(usedRows);
    std::vector<int32_t> writePositions(usedRows);
    for (std::size_t i = 0; i < usedRows; ++i) {
        const auto index = i < absPos.size() ? i : 0;
        positions[i] = static_cast<int32_t>(absPos[index]);
        writePositions[i] = static_cast<int32_t>(cursors[index]);
    }
    if (!gemma) {
        write_i32(graph.position, positions);
        write_i32(graph.newPosition, writePositions);
        return Status::SUCCESS;
    }
    const auto status = WritePosValues(graph.position, positions);
    return status.ok() ? WritePosValues(graph.newPosition, writePositions) : status;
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
    constexpr const char* rowInputs[] = {
        "attention_mask",    "input_ids",          kEmbedSlotName,         kEmbedSlotAlias,
        kEmbedScaleSlotName, kEmbedScaleSlotAlias, kTokenIdentitySlotName, kTokenIdentityScaleSlotName,
        "sliding_kv_pos"};
    for (auto name : rowInputs) {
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

Status InputAssembler::AssemblePrefill(SlotId slot, std::size_t chunk_len, TensorList& tensors,
                                       const TensorIndex& name_index)
{
    if (!pool_ || slot < 0 || chunk_len == 0) {
        return pool_ ? Status::INVALID_ARGUMENT : Status::INVALID_STATE;
    }
    GraphInputs graph;
    if (const auto status = ResolveGraphInputs(tensors, name_index, "prefill", graph); !status.ok()) {
        return status;
    }
    const auto absStart = pool_->TotalWritten(slot);
    const auto kvMax = static_cast<std::size_t>(pool_->kv_cache_max_len());
    if (kvMax == 0) {
        CANN_LLM_LOGE("executor.assemble.prefill: empty KV capacity (slot=%d)", static_cast<int>(slot));
        return Status::FAILURE;
    }
    if (!graph.internalMask && !graph.fullMask) {
        return Status::INVALID_STATE;
    }
    const auto rows = graph.internalMask ? graph.position->GetSize() / sizeof(int32_t) :
                                           graph.fullMask->GetSize() /
                                               (kvMax * ElemSize(graph.mode, graph.fullMask->GetTensorDesc().dataType));
    if (rows < chunk_len) {
        CANN_LLM_LOGE("executor.assemble.prefill: mask rows=%zu < chunk_len=%zu (kv_max=%zu)", rows, chunk_len, kvMax);
        return Status::INVALID_ARGUMENT;
    }
    const bool repeatLastRow = graph.mode == MaskMode::FloatSingle && rows > chunk_len &&
                               (absStart >= kvMax || chunk_len >= kvMax - absStart);
    const PrefillGeometry geometry{absStart, rows, chunk_len, kvMax, repeatLastRow};
    if (const auto status = FillPrefillPositions(graph, geometry); !status.ok()) {
        return status;
    }
    if (const auto status = FillPrefillSliding(tensors, name_index, geometry); !status.ok()) {
        return status;
    }
    if (const auto status = FillPrefillMasks(graph, geometry); !status.ok()) {
        return status;
    }
    if (const auto status = repeatLastRow ? RepeatFloatPrefillInputs(tensors, name_index, geometry) : Status::SUCCESS;
        !status.ok()) {
        return status;
    }
    if (const auto status = FillOutputPos(tensors, name_index, static_cast<std::int64_t>(chunk_len - 1));
        !status.ok()) {
        return status;
    }
    return AdvanceSlot(slot, chunk_len, "prefill");
}

Status InputAssembler::FillPrefillMasks(const GraphInputs& graph, const PrefillGeometry& geometry)
{
    if (graph.internalMask) {
        return Status::SUCCESS;
    }
    std::vector<int32_t> positions(geometry.chunk_len);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        positions[i] = static_cast<int32_t>(geometry.abs_start + i);
    }
    return FillMasks(graph, positions, geometry.rows, geometry.kv_max);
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
};

Status InputAssembler::AssembleDecode(const std::vector<SlotId>& slots, TensorList& tensors,
                                      const TensorIndex& name_index)
{
    if (!pool_) {
        return Status::INVALID_STATE;
    }
    if (slots.empty()) {
        return Status::INVALID_ARGUMENT;
    }
    GraphInputs graph;
    if (const auto status = ResolveGraphInputs(tensors, name_index, "decode", graph); !status.ok()) {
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
    return FillDecodeGraph(slots, tensors, name_index, graph, {kvMax, std::move(absPos), std::move(cursors)});
}

Status InputAssembler::FillDecodeGraph(const std::vector<SlotId>& slots, const TensorList& tensors,
                                       const TensorIndex& index, const GraphInputs& graph,
                                       const DecodeGeometry& geometry)
{
    const auto& [kvMax, absPos, cursors] = geometry;
    if (kvMax == 0) {
        CANN_LLM_LOGE("executor.assemble.decode: empty KV capacity");
        return Status::FAILURE;
    }
    if (!graph.fullMask) {
        return Status::INVALID_STATE;
    }
    const auto rows = graph.fullMask->GetSize() /
                      (kvMax * ElemSize(graph.mode, graph.fullMask->GetTensorDesc().dataType));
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
    const std::vector<int32_t> logPositions(absPos.begin(), absPos.end());
    if (const auto status = FillMasks(graph, logPositions, rows, kvMax); !status.ok()) {
        return status;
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
