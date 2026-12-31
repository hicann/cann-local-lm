// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "pipeline/cache_compatibility.h"

#include <algorithm>
#include <cctype>
#include <string_view>

namespace cann_local_lm::engine {
namespace {

bool IsValidDesc(const hiai::NDTensorDesc& desc)
{
    return !desc.dims.empty() && std::all_of(desc.dims.begin(), desc.dims.end(), [](int n) { return n > 0; }) &&
           desc.dataType != hiai::DataType::RESERVED;
}

bool IsPleHistoryName(const std::string& name)
{
    return name == "ple_history_in" || name == "ple_history" || name == "ple_history_out";
}

bool IsTargetHiddenOutputName(const std::string& name) { return name == "target_hidden" || name == "target_residual"; }

bool IsGuardedModeInput(const std::string& name)
{
    return name == "guarded_greedy_mode" || name == "guarded_head_mode" || name == "m47_head_mode";
}

} // namespace

bool CacheCompatibility::AuxiliaryInput(const std::string& name)
{
    static constexpr std::string_view names[] = {"input_ids",
                                                 "position_ids",
                                                 "positions",
                                                 "rotary_cos_sin",
                                                 "group_rotary_cos_sin",
                                                 "attention_mask",
                                                 "mask_full",
                                                 "mask_sliding",
                                                 "new_kv_cache_pos",
                                                 "sliding_kv_pos",
                                                 "output_pos",
                                                 "indices",
                                                 "enable_llm_config",
                                                 "topk",
                                                 "guarded_greedy_mode",
                                                 "guarded_head_mode",
                                                 "m47_head_mode",
                                                 "ple_embedding",
                                                 "kv_write_pos",
                                                 "kv_extent",
                                                 "draft_extent",
                                                 "kv_cache_len",
                                                 "cache_position",
                                                 "step_idx",
                                                 "active_len",
                                                 kTokenIdentitySlotName,
                                                 kTokenIdentityScaleSlotName};
    return IsEmbedSlotName(name) || IsEmbedScaleSlotName(name) ||
           std::find(std::begin(names), std::end(names), name) != std::end(names);
}

bool CacheCompatibility::StateName(std::string name)
{
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
    // Generated names can contain operator names (e.g. output_1_Cast_tail_gdn_layer).
    // An operator name in the middle does not declare a new state slot.
    if (name.rfind("gdn", 0) == 0 || name.rfind("ple_history", 0) == 0 || name.rfind("qsa_", 0) == 0) {
        return true;
    }
    for (auto marker : {"state", "cache", "past_", "recurrent", "memory", "kv_"}) {
        if (name.find(marker) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// Intersect all exposed state capabilities. No append-only backend exists
// yet: never assume an unsupported recurrent state can safely continue.
CacheCapability CacheCompatibility::Capability(bool checkpointsAvailable, bool multimodal) const noexcept
{
    if (!initialized_ || !compatible_ || reference_.empty()) {
        return CacheCapability::None;
    }
    auto result = CacheCapability::Trimmable;
    for (const auto& item : reference_) {
        const auto kind = item.first.second;
        if (kind == Kind::Key || kind == Kind::Value) {
            continue;
        }
        if (kind != Kind::Conv && kind != Kind::Recurrent && kind != Kind::QsaScale && kind != Kind::QsaIndex &&
            kind != Kind::QsaTail && kind != Kind::PleHistory) {
            return CacheCapability::None;
        }
        if (!checkpointsAvailable) {
            return CacheCapability::None;
        }
        result = std::min(result, CacheCapability::Checkpoint);
    }
    // Only the linear checkpoint path currently verifies whole-image identity.
    if (multimodal && result == CacheCapability::Trimmable) {
        return CacheCapability::None;
    }
    return result;
}

// A mismatch prevents reuse without changing the graph loader contract.
bool CacheCompatibility::Check(const ModelConfig& model, const std::vector<Desc>& inputs,
                               const std::vector<Desc>& outputs, size_t logits)
{
    const auto layers = static_cast<size_t>(model.num_hidden_layers);
    bool supported = false;
    if (model.num_hidden_layers >= 0 && (model.layer_types.empty() || model.layer_types.size() == layers)) {
        Slots slots;
        bool guarded = false;
        const bool valid = std::all_of(inputs.begin(), inputs.end(), [&model, &slots, &guarded](const auto& input) {
            return RegisterInput(model, input, slots, guarded);
        });
        supported = valid && !slots.empty() && ValidateSlots(model, slots) && MatchReference(slots) &&
                    CheckOutputs(slots, outputs, logits, guarded);
    }
    compatible_ = compatible_ && supported;
    return supported;
}

bool CacheCompatibility::ResolveSlotKind(bool is_linear, int kv, int kind, bool value, Kind& out)
{
    if (kv >= 0) {
        if (is_linear) {
            return false;
        }
        out = value ? Kind::Value : Kind::Key;
        return true;
    }
    if (kind == 0 || kind == 1) {
        if (!is_linear) {
            return false;
        }
        out = (kind == 0) ? Kind::Conv : Kind::Recurrent;
        return true;
    }
    if (kind >= 2 && kind <= 4) {
        if (is_linear) {
            return false;
        }
        out = (kind == 2) ? Kind::QsaScale : (kind == 3 ? Kind::QsaIndex : Kind::QsaTail);
        return true;
    }
    return false;
}

bool CacheCompatibility::RegisterInput(const ModelConfig& model, const Desc& input, Slots& slots, bool& guarded)
{
    const auto& name = input.tensorName;
    if (name == "ple_history_in" || name == "ple_history") {
        if (!IsValidDesc(input)) {
            return false;
        }
        return slots.emplace(Slot{-1, Kind::PleHistory}, input).second;
    }
    bool value = false;
    int kind = -1;
    const int kv = ParseKvInputLayer(name, &value);
    const int state_layer = ParseStateInputLayer(name, &kind);
    if (kv == -2 || state_layer == -2) {
        return false;
    }
    if (kv < 0 && state_layer < 0) {
        guarded = guarded || IsGuardedModeInput(name);
        return AuxiliaryInput(name);
    }
    const int layer = kv >= 0 ? kv : state_layer;
    if (layer >= model.num_hidden_layers) {
        return false;
    }
    const bool isLinear = !model.layer_types.empty() && model.layer_types.at(layer) == "linear_attention";
    Kind type = Kind::Key;
    if (!ResolveSlotKind(isLinear, kv, kind, value, type) || !IsValidDesc(input)) {
        return false;
    }
    return slots.emplace(Slot{layer, type}, input).second;
}

bool CacheCompatibility::ValidateSlots(const ModelConfig& model, const Slots& slots)
{
    const auto layers = static_cast<size_t>(model.num_hidden_layers);
    size_t core_slots = 0;
    std::map<int, int> qsa_per_layer;
    for (const auto& [slot, _] : slots) {
        const auto kind = slot.second;
        if (kind == Kind::Key || kind == Kind::Value || kind == Kind::Conv || kind == Kind::Recurrent) {
            ++core_slots;
        } else if (kind == Kind::QsaScale || kind == Kind::QsaIndex || kind == Kind::QsaTail) {
            ++qsa_per_layer[slot.first];
        }
    }
    if (core_slots != 2 * layers) {
        return false;
    }
    for (const auto& [layer, count] : qsa_per_layer) {
        (void)layer;
        if (count != 3) {
            return false;
        }
    }
    return true;
}

bool CacheCompatibility::MatchReference(const Slots& slots)
{
    if (!initialized_) {
        reference_ = slots;
        initialized_ = true;
        return true;
    }
    if (slots.size() != reference_.size()) {
        return false;
    }
    return std::all_of(slots.begin(), slots.end(), [this](const auto& item) {
        const auto it = reference_.find(item.first);
        const auto& d = item.second;
        return it != reference_.end() && d.dims == it->second.dims && d.dataType == it->second.dataType &&
               d.format == it->second.format;
    });
}

CacheCompatibility::Slots::const_iterator CacheCompatibility::FindOutput(const Slots& slots, const Desc& output)
{
    const auto& name = output.tensorName;
    if (IsPleHistoryName(name)) {
        const auto it = slots.find({-1, Kind::PleHistory});
        if (it != slots.end() && it->second.dims == output.dims && it->second.dataType == output.dataType) {
            return it;
        }
        return slots.end();
    }
    bool value = false;
    const int delta = ParseKvDeltaOutputLayer(name, &value);
    if (delta >= 0) {
        return slots.find({delta, value ? Kind::Value : Kind::Key});
    }
    auto input = name;
    const auto pos = input.find("_out");
    if (pos != std::string::npos) {
        input.replace(pos, 4, "_in");
    }
    return std::find_if(slots.begin(), slots.end(), [&input, &output, &name](const auto& item) {
        const auto& original = item.second;
        return (original.tensorName == input || original.tensorName == name) && original.dims == output.dims &&
               original.dataType == output.dataType;
    });
}

bool CacheCompatibility::CheckOutputs(const Slots& slots, const std::vector<Desc>& outputs, size_t logits, bool guarded)
{
    // The loader validates the shapes of unnamed in-place outputs.
    std::set<Slot> namedOutputs;
    size_t taps = 0;
    size_t target_hidden = 0;
    for (const auto& output : outputs) {
        const auto& name = output.tensorName;
        if (name.rfind("tap_", 0) == 0) {
            ++taps;
            continue;
        }
        if (IsTargetHiddenOutputName(name)) {
            ++target_hidden;
            continue;
        }
        if (name.empty() || !StateName(name)) {
            continue;
        }
        const auto found = FindOutput(slots, output);
        if (found == slots.end() || !namedOutputs.insert(found->first).second) {
            return false;
        }
    }
    const size_t non_state_outputs = logits + taps + target_hidden + (guarded ? 2u : 0u);
    const bool mirrored = (outputs.size() == slots.size() + non_state_outputs);
    const bool inplace_single_copy = (outputs.size() == namedOutputs.size() + non_state_outputs);
    return mirrored || inplace_single_copy;
}
} // namespace cann_local_lm::engine
