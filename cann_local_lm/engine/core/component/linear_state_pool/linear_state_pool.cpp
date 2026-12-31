// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// LinearStatePool 实现（support_qwen3.5.md §4.4）。
#include "core/component/linear_state_pool/linear_state_pool.h"
#include "infra/log.h"
#include "securec.h"

#include <algorithm>
#include <cstring>

namespace cann_local_lm::engine {

namespace {

struct StateMeta {
    const char* kind_name;
    const char* name_prefix;
};

StateMeta StateKindMeta(LinearStatePool::StateKind kind) noexcept
{
    switch (kind) {
        case LinearStatePool::StateKind::Conv:
            return {"conv", "conv_state_layer_"};
        case LinearStatePool::StateKind::R:
            return {"r", "rstate_layer_"};
        case LinearStatePool::StateKind::QsaScale:
            return {"qsa_scale", "qsa_scale_layer_"};
        case LinearStatePool::StateKind::QsaIndex:
            return {"qsa_index", "qsa_index_layer_"};
        case LinearStatePool::StateKind::QsaTail:
            return {"qsa_tail", "qsa_tail_layer_"};
        default:
            return {"r", "rstate_layer_"};
    }
}

int QsaSlotIndex(LinearStatePool::StateKind kind) noexcept
{
    switch (kind) {
        case LinearStatePool::StateKind::QsaScale:
            return 0;
        case LinearStatePool::StateKind::QsaIndex:
            return 1;
        case LinearStatePool::StateKind::QsaTail:
            return 2;
        default:
            return -1;
    }
}

Status ZeroTensorAndClearNop(const std::shared_ptr<ITensorBuffer>& t)
{
    if (!t) {
        return Status::SUCCESS;
    }
    if (hiai::SetStateTensorBufferZero(*t) != hiai::SUCCESS) {
        return Status::FAILURE;
    }
    if (t->GetCacheStatus() == 4u) {
        t->SetCacheStatus(0u);
    }
    return Status::SUCCESS;
}

Status ResetLinearGroupLane(const std::shared_ptr<ITensorBuffer>& t, std::size_t group, SlotId slot)
{
    if (!t) {
        return Status::SUCCESS;
    }
    const auto& dims = t->GetTensorDesc().dims;
    if (dims.empty() || dims[0] <= 0) {
        CANN_LLM_LOGW("state_pool.reset_lane: invalid batch dim (layer group %zu)", group);
        return Status::SUCCESS;
    }
    const auto batch = static_cast<SlotId>(dims[0]);
    if (slot < 0 || slot >= batch) {
        CANN_LLM_LOGW("state_pool.reset_lane: slot %d out of range [0,%d) — skip", slot, batch);
        return Status::SUCCESS;
    }
    // lane 步长 = 实际 buffer 大小 / batch（dims[0]；§8 Q3）
    const std::size_t lane_bytes = t->GetSize() / static_cast<std::size_t>(batch);
    const auto offset = static_cast<std::size_t>(slot) * lane_bytes;
    if (hiai::SetStateTensorBufferZero(*t, offset, lane_bytes) != hiai::SUCCESS) {
        return Status::FAILURE;
    }
    if (t->GetCacheStatus() == 4u) {
        t->SetCacheStatus(0u);
    }
    return Status::SUCCESS;
}

} // namespace

LinearStatePool::LinearStatePool(const std::vector<std::string>& layer_types)
{
    for (int i = 0; i < static_cast<int>(layer_types.size()); ++i) {
        // 解析层已校验取值 ∈ {"full_attention","linear_attention"}（§4.2）；
        // 此处只关心 linear，其余（含空表）一律视为 full。
        if (layer_types[static_cast<std::size_t>(i)] == "linear_attention") {
            linear_layer_ids_.push_back(i);
        } else {
            full_layer_ids_.push_back(i);
        }
    }
    tensors_.resize(linear_layer_ids_.size());
    qsa_tensors_.resize(full_layer_ids_.size());
}

int LinearStatePool::NumLinearLayers() const noexcept { return static_cast<int>(linear_layer_ids_.size()); }

const std::vector<int>& LinearStatePool::LinearLayerIds() const noexcept { return linear_layer_ids_; }

int LinearStatePool::NumFullLayers() const noexcept { return static_cast<int>(full_layer_ids_.size()); }

const std::vector<int>& LinearStatePool::FullLayerIds() const noexcept { return full_layer_ids_; }

int LinearStatePool::GroupIndex(int layer) const noexcept
{
    for (std::size_t i = 0; i < linear_layer_ids_.size(); ++i) {
        if (linear_layer_ids_[i] == layer) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

int LinearStatePool::FullGroupIndex(int layer) const noexcept
{
    for (std::size_t i = 0; i < full_layer_ids_.size(); ++i) {
        if (full_layer_ids_[i] == layer) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

std::shared_ptr<ITensorBuffer> LinearStatePool::ConvTensor(int layer) const
{
    std::lock_guard<std::mutex> lk(mtx_);
    const int group = GroupIndex(layer);
    return group < 0 ? nullptr : tensors_[static_cast<std::size_t>(group)].first;
}

std::shared_ptr<ITensorBuffer> LinearStatePool::RTensor(int layer) const
{
    std::lock_guard<std::mutex> lk(mtx_);
    const int group = GroupIndex(layer);
    return group < 0 ? nullptr : tensors_[static_cast<std::size_t>(group)].second;
}

std::shared_ptr<ITensorBuffer> LinearStatePool::QsaTensor(int layer, StateKind kind) const
{
    std::lock_guard<std::mutex> lk(mtx_);
    const int group = FullGroupIndex(layer);
    const int idx = QsaSlotIndex(kind);
    if (group < 0 || idx < 0) {
        return nullptr;
    }
    return qsa_tensors_[static_cast<std::size_t>(group)][static_cast<std::size_t>(idx)];
}

std::shared_ptr<ITensorBuffer> LinearStatePool::PleHistoryTensor() const
{
    std::lock_guard<std::mutex> lk(mtx_);
    return ple_history_;
}

std::shared_ptr<ITensorBuffer> LinearStatePool::NamedStateTensor(const std::string& name) const
{
    std::lock_guard<std::mutex> lk(mtx_);
    const auto it = named_states_.find(name);
    return it == named_states_.end() ? nullptr : it->second;
}

std::vector<std::shared_ptr<ITensorBuffer>> LinearStatePool::AllNamedStateTensors() const
{
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<std::shared_ptr<ITensorBuffer>> out;
    out.reserve(named_states_.size());
    for (const auto& kv : named_states_) {
        if (kv.second) {
            out.push_back(kv.second);
        }
    }
    return out;
}

Status LinearStatePool::EnsureNamedStateTensor(const std::string& name, const TensorDesc& desc)
{
    if (name.empty() || desc.dims.empty() || desc.dataType == DataType::RESERVED) {
        return Status::INVALID_ARGUMENT;
    }
    for (const int32_t d : desc.dims) {
        if (d <= 0) {
            return Status::INVALID_ARGUMENT;
        }
    }
    std::lock_guard<std::mutex> lk(mtx_);
    const auto it = named_states_.find(name);
    if (it != named_states_.end() && it->second) {
        const auto& cur = it->second->GetTensorDesc();
        if (cur.dims != desc.dims || cur.dataType != desc.dataType) {
            CANN_LLM_LOGE("state_pool.ensure: named state '%s' dims/dtype mismatch across graphs", name.c_str());
            return Status::INVALID_ARGUMENT;
        }
        return Status::SUCCESS;
    }
    TensorDesc d = desc;
    d.tensorName = name;
    auto t = hiai::CreateStateTensorBuffer(d);
    if (!t || hiai::SetStateTensorBufferZero(*t) != hiai::SUCCESS) {
        CANN_LLM_LOGE("state_pool.ensure: failed to initialize state '%s'", d.tensorName.c_str());
        return Status::FAILURE;
    }
    CANN_LLM_LOGI("state_pool.ensure: named state '%s' tensor created (bytes=%zu)", name.c_str(), t->GetSize());
    named_states_[name] = std::move(t);
    return Status::SUCCESS;
}

Status LinearStatePool::EnsurePleHistoryTensor(const TensorDesc& desc)
{
    std::lock_guard<std::mutex> lk(mtx_);
    if (ple_history_) {
        const auto& cur = ple_history_->GetTensorDesc();
        if (cur.dims != desc.dims || cur.dataType != desc.dataType) {
            CANN_LLM_LOGE("state_pool.ensure: ple_history dims/dtype mismatch across graphs");
            return Status::INVALID_ARGUMENT;
        }
        return Status::SUCCESS;
    }
    if (desc.dims.empty() || desc.dataType == DataType::RESERVED) {
        return Status::INVALID_ARGUMENT;
    }
    TensorDesc d = desc;
    d.tensorName = "ple_history";
    auto t = hiai::CreateStateTensorBuffer(d);
    if (!t || hiai::SetStateTensorBufferZero(*t) != hiai::SUCCESS) {
        CANN_LLM_LOGE("state_pool.ensure: failed to initialize state '%s'", d.tensorName.c_str());
        return Status::FAILURE;
    }
    ple_history_ = std::move(t);
    CANN_LLM_LOGI("state_pool.ensure: ple_history tensor created (bytes=%zu)", ple_history_->GetSize());
    return Status::SUCCESS;
}

namespace {

void ShareQsaLayerSlot(std::array<std::shared_ptr<ITensorBuffer>, 3>& dst_layer,
                       const std::array<std::shared_ptr<ITensorBuffer>, 3>& src_layer) noexcept
{
    for (std::size_t k = 0; k < dst_layer.size(); ++k) {
        if (dst_layer[k] == nullptr && src_layer[k] != nullptr) {
            dst_layer[k] = src_layer[k];
        }
    }
}

} // namespace

void LinearStatePool::ShareQsaAndPleFrom(const LinearStatePool& src)
{
    if (this == &src) {
        return;
    }
    std::scoped_lock lk(mtx_, src.mtx_);
    if (full_layer_ids_ == src.full_layer_ids_ && qsa_tensors_.size() == src.qsa_tensors_.size()) {
        for (std::size_t i = 0; i < qsa_tensors_.size(); ++i) {
            ShareQsaLayerSlot(qsa_tensors_[i], src.qsa_tensors_[i]);
        }
    }
    if (ple_history_ == nullptr && src.ple_history_ != nullptr) {
        ple_history_ = src.ple_history_;
    }
}

std::size_t LinearStatePool::TensorCount() const noexcept
{
    std::lock_guard<std::mutex> lk(mtx_);
    std::size_t n = 0;
    for (const auto& pr : tensors_) {
        n += (pr.first ? 1u : 0u) + (pr.second ? 1u : 0u);
    }
    for (const auto& arr : qsa_tensors_) {
        for (const auto& t : arr) {
            n += t ? 1u : 0u;
        }
    }
    n += named_states_.size();
    return n;
}

Status LinearStatePool::EnsureStateTensor(int layer, StateKind kind, const TensorDesc& desc)
{
    std::lock_guard<std::mutex> lk(mtx_);
    const int qsa_idx = QsaSlotIndex(kind);
    const StateMeta meta = StateKindMeta(kind);
    std::shared_ptr<ITensorBuffer>* slot_ptr = nullptr;
    int linear_group = -1;
    if (qsa_idx < 0) {
        linear_group = GroupIndex(layer);
        if (linear_group < 0) {
            CANN_LLM_LOGE("state_pool.ensure: layer %d is not linear_attention "
                          "(pool linear layers = %d) —— 图带状态工位而配置未声明",
                          layer, NumLinearLayers());
            return Status::INVALID_ARGUMENT;
        }
        slot_ptr = (kind == StateKind::Conv) ? &tensors_[static_cast<std::size_t>(linear_group)].first :
                                               &tensors_[static_cast<std::size_t>(linear_group)].second;
    } else {
        const int full_group = FullGroupIndex(layer);
        if (full_group < 0) {
            CANN_LLM_LOGE("state_pool.ensure: layer %d is not full_attention (pool full layers = %d)", layer,
                          NumFullLayers());
            return Status::INVALID_ARGUMENT;
        }
        slot_ptr = &qsa_tensors_[static_cast<std::size_t>(full_group)][static_cast<std::size_t>(qsa_idx)];
    }
    auto& slot = *slot_ptr;

    // 已就绪 → 跨图一致性校验后复用（prefill/verify 双图状态形状把关点）
    if (slot) {
        const auto& cur = slot->GetTensorDesc();
        if (cur.dims != desc.dims || cur.dataType != desc.dataType) {
            CANN_LLM_LOGE("state_pool.ensure: layer %d kind %s dims/dtype mismatch "
                          "(existing vs graph desc) —— 双图状态形状不一致",
                          layer, meta.kind_name);
            return Status::INVALID_ARGUMENT;
        }
        return Status::SUCCESS; // 一致 → 复用
    }

    return CreateStateTensor(layer, kind, desc, slot);
}

Status LinearStatePool::CreateStateTensor(int layer, StateKind kind, const TensorDesc& desc,
                                          std::shared_ptr<ITensorBuffer>& slot)
{
    const StateMeta meta = StateKindMeta(kind);
    const char* kind_name = meta.kind_name;
    // 惰性创建：desc 合法性（dims 非空、全 >0、dtype 非 RESERVED）
    if (desc.dims.empty() || desc.dataType == DataType::RESERVED) {
        CANN_LLM_LOGE("state_pool.ensure: layer %d kind %s invalid desc "
                      "(dims empty or dtype RESERVED)",
                      layer, kind_name);
        return Status::INVALID_ARGUMENT;
    }
    for (const int32_t d : desc.dims) {
        if (d <= 0) {
            CANN_LLM_LOGE("state_pool.ensure: layer %d kind %s non-positive dim", layer, kind_name);
            return Status::INVALID_ARGUMENT;
        }
    }
    TensorDesc d = desc; // 形状/dtype 以图工位 desc 为权威（§5 D1）
    d.tensorName = std::string(meta.name_prefix) + std::to_string(layer);
    auto t = hiai::CreateStateTensorBuffer(d);
    if (!t || hiai::SetStateTensorBufferZero(*t) != hiai::SUCCESS) {
        CANN_LLM_LOGE("state_pool.ensure: failed to initialize layer %d kind %s", layer, kind_name);
        return Status::FAILURE;
    }
    slot = std::move(t);
    CANN_LLM_LOGI("state_pool.ensure: layer %d kind %s tensor created (dims[0]=%d, "
                  "bytes=%zu)",
                  layer, kind_name, desc.dims[0], slot->GetSize());
    return Status::SUCCESS;
}

Status LinearStatePool::ResetLane(SlotId slot)
{
    std::lock_guard<std::mutex> lk(mtx_);
    for (std::size_t group = 0; group < tensors_.size(); ++group) {
        if (const Status st = ResetLinearGroupLane(tensors_[group].first, group, slot); !st.ok()) {
            return st;
        }
        if (const Status st = ResetLinearGroupLane(tensors_[group].second, group, slot); !st.ok()) {
            return st;
        }
    }
    // QSA native persistent tensors are batch=1 unbatched shapes ([2,cap], [2560,128], [4,128]):
    // clear entire buffer and restore cache status from NOP(4) -> UNSET(0).
    for (auto& arr : qsa_tensors_) {
        for (auto& t : arr) {
            if (const Status st = ZeroTensorAndClearNop(t); !st.ok()) {
                return st;
            }
        }
    }
    if (const Status st = ZeroTensorAndClearNop(ple_history_); !st.ok()) {
        return st;
    }
    for (auto& kv : named_states_) {
        if (const Status st = ZeroTensorAndClearNop(kv.second); !st.ok()) {
            return st;
        }
    }
    return Status::SUCCESS;
}

Status LinearStatePool::ResetAllLanes()
{
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto& pr : tensors_) {
        if (const Status st = ZeroTensorAndClearNop(pr.first); !st.ok()) {
            return st;
        }
        if (const Status st = ZeroTensorAndClearNop(pr.second); !st.ok()) {
            return st;
        }
    }
    for (auto& arr : qsa_tensors_) {
        for (auto& t : arr) {
            if (const Status st = ZeroTensorAndClearNop(t); !st.ok()) {
                return st;
            }
        }
    }
    if (const Status st = ZeroTensorAndClearNop(ple_history_); !st.ok()) {
        return st;
    }
    for (auto& kv : named_states_) {
        if (const Status st = ZeroTensorAndClearNop(kv.second); !st.ok()) {
            return st;
        }
    }
    return Status::SUCCESS;
}

std::vector<LinearStatePool::SnapshotSpan> LinearStatePool::CollectSnapshotTensorsLocked(bool committed_only) const
{
    std::vector<SnapshotSpan> out;
    out.reserve(tensors_.size() * 2u + qsa_tensors_.size() + named_states_.size() + 1u);
    auto add_linear = [&out, committed_only](const std::shared_ptr<ITensorBuffer>& tensor) {
        const auto& dims = tensor->GetTensorDesc().dims;
        const auto size = tensor->GetSize();
        const bool single_slot = committed_only && !dims.empty() && dims.front() > 1 && size % dims.front() == 0;
        out.push_back({tensor, single_slot ? size / dims.front() : size});
    };
    for (const auto& pr : tensors_) {
        if (pr.first) {
            add_linear(pr.first);
        }
        if (pr.second) {
            add_linear(pr.second);
        }
    }
    for (const auto& arr : qsa_tensors_) {
        if (arr[2]) {
            out.push_back({arr[2], arr[2]->GetSize()});
        }
    }
    if (ple_history_) {
        out.push_back({ple_history_, ple_history_->GetSize()});
    }
    if (!named_states_.empty()) {
        std::vector<std::string> keys;
        keys.reserve(named_states_.size());
        for (const auto& kv : named_states_) {
            if (kv.second) {
                keys.push_back(kv.first);
            }
        }
        std::sort(keys.begin(), keys.end());
        for (const auto& key : keys) {
            out.push_back({named_states_.at(key), named_states_.at(key)->GetSize()});
        }
    }
    return out;
}

std::size_t LinearStatePool::SnapshotBytes(bool committed_only) const noexcept
{
    std::lock_guard<std::mutex> lk(mtx_);
    std::size_t total = 0;
    for (const auto& t : CollectSnapshotTensorsLocked(committed_only)) {
        total += t.bytes;
    }
    return total;
}

Status LinearStatePool::SaveSnapshot(void* dst, std::size_t byte_len, bool committed_only) const
{
    std::lock_guard<std::mutex> lk(mtx_);
    const auto tensors = CollectSnapshotTensorsLocked(committed_only);
    std::size_t total = 0;
    for (const auto& t : tensors) {
        total += t.bytes;
    }
    if (total == 0) {
        return Status::INVALID_STATE;
    }
    if (!dst || byte_len != total) {
        return Status::INVALID_ARGUMENT;
    }
    auto* out = static_cast<uint8_t*>(dst);
    std::size_t offset = 0;
    for (const auto& [t, sz] : tensors) {
        if (sz == 0) {
            continue;
        }
#ifdef CANN_LM_USE_CANN_ACL
        if (hiai::ReadStateTensorBuffer(*t, out + offset, sz) != hiai::SUCCESS) {
            return Status::FAILURE;
        }
#else
        if (t->GetCacheStatus() != 0u && hiai::InvalidateTensorRangeForCpuRead(t, 0u, sz) != hiai::SUCCESS) {
            CANN_LLM_LOGE("state_pool.save_snapshot: NPU->CPU cache invalidate failed (status=%u)",
                          static_cast<unsigned>(t->GetCacheStatus()));
            return Status::FAILURE;
        }
        if (!t->GetData() || memcpy_s(out + offset, total - offset, t->GetData(), sz) != EOK) {
            return Status::FAILURE;
        }
#endif
        offset += sz;
    }
    return Status::SUCCESS;
}

Status LinearStatePool::RestoreSnapshot(const void* src, std::size_t byte_len, bool committed_only)
{
    std::lock_guard<std::mutex> lk(mtx_);
    const auto tensors = CollectSnapshotTensorsLocked(committed_only);
    std::size_t total = 0;
    for (const auto& t : tensors) {
        total += t.bytes;
    }
    if (total == 0) {
        return Status::INVALID_STATE;
    }
    if (!src || byte_len != total) {
        return Status::INVALID_ARGUMENT;
    }
    const auto* in = static_cast<const uint8_t*>(src);
    std::size_t offset = 0;
    for (const auto& [t, sz] : tensors) {
        if (sz > 0) {
#ifdef CANN_LM_USE_CANN_ACL
            if (hiai::WriteStateTensorBuffer(*t, in + offset, sz) != hiai::SUCCESS) {
#else
            if (!t->GetData() || memcpy_s(t->GetData(), sz, in + offset, sz) != EOK) {
#endif
                return Status::FAILURE;
            }
            offset += sz;
        }
        if (t->GetCacheStatus() != 0u) {
            t->SetCacheStatus(0u);
        }
    }
    return Status::SUCCESS;
}

} // namespace cann_local_lm::engine
