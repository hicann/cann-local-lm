// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "core/component/model_executor/draft_layout.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cann_local_lm::engine {

struct TensorBinding {
    std::string source;
    std::string name;
    std::vector<int32_t> shape;
    int data_type = -1;
    bool cpu_read = true;
};

struct GraphProfile {
    std::vector<TensorBinding> inputs;
    std::vector<TensorBinding> outputs;
    int kv_capacity = 0;
    bool trailing_taps = false;
    // Row and cache policy belong to the graph role, not to a model family.
    bool trailing_tokens = false;
    int sample_row = -2;             // -2: caller slot, -1: final row, >=0: absolute row
    std::string resident_kv = "off"; // off, optional, required
    bool inplace_kv = false;         // kernel writes decode K/V directly into input KV buffers
    std::string input_assembly;
    DraftLayout draft_layout;
};

struct GraphExecutionInterface {
    std::map<std::string, GraphProfile> profiles;
};

inline std::string ResolveInputAssembly(const GraphExecutionInterface& config, const std::string& role)
{
    const auto profile = config.profiles.find(role);
    if (profile != config.profiles.end() && !profile->second.input_assembly.empty()) {
        return profile->second.input_assembly;
    }
    return "standard";
}

inline bool HasKvDeltaProfile(const GraphExecutionInterface& config)
{
    for (const auto& entry : config.profiles) {
        if (entry.second.input_assembly == "kv_delta") {
            return true;
        }
    }
    return false;
}

inline bool HasInplaceKv(const GraphExecutionInterface& config, const std::string& role)
{
    const auto profile = config.profiles.find(role);
    return profile != config.profiles.end() && profile->second.inplace_kv;
}

inline void ScaleBindingsSeqAxis(std::vector<TensorBinding>& bindings, int from_seq, int to_seq)
{
    for (auto& binding : bindings) {
        const std::size_t rank = binding.shape.size();
        const std::size_t seq_axis = (rank == 1U) ? 0U : (rank == 4U ? 2U : 1U);
        if (seq_axis < rank && binding.shape[seq_axis] == from_seq) {
            binding.shape[seq_axis] = to_seq;
        }
    }
}

inline GraphProfile DeriveSubPrefillProfile(const GraphProfile& base, int from_seq, int to_seq)
{
    GraphProfile scaled = base;
    if (from_seq > 0 && to_seq > 0 && from_seq != to_seq) {
        ScaleBindingsSeqAxis(scaled.inputs, from_seq, to_seq);
        ScaleBindingsSeqAxis(scaled.outputs, from_seq, to_seq);
    }
    return scaled;
}

inline bool SupportsLeadingMultimodalRows(const GraphExecutionInterface& config)
{
    const auto leading = [&config](const char* role) {
        const auto profile = config.profiles.find(role);
        return profile == config.profiles.end() ||
               (!profile->second.trailing_tokens && ResolveInputAssembly(config, role) == "standard");
    };
    return leading("prefill") && leading("decode");
}

inline bool OutputNeedsCpuRead(const GraphProfile* profile, std::size_t index, bool semantic_cpu)
{
    return semantic_cpu || (profile && index < profile->outputs.size() && profile->outputs[index].cpu_read);
}

inline std::size_t InterfaceElements(const std::vector<int32_t>& dimensions)
{
    return std::accumulate(dimensions.begin(), dimensions.end(), dimensions.empty() ? std::size_t{0} : 1,
                           [](std::size_t product, int32_t dimension) {
                               return dimension > 0 && product <= std::numeric_limits<std::size_t>::max() / dimension ?
                                          product * dimension :
                                          0;
                           });
}

template <class Json>
bool ReadGraphInteger(const Json& item, int minimum, int maximum, int& result)
{
    if (!item.is_number_integer()) {
        return false;
    }
    if (item.is_number_unsigned() && item.template get<uint64_t>() > static_cast<uint64_t>(maximum)) {
        return false;
    }
    const auto value = item.template get<int64_t>();
    if (value < minimum || value > maximum) {
        return false;
    }
    result = static_cast<int>(value);
    return true;
}

template <class Json>
bool ReadTensorBinding(const Json& item, TensorBinding& binding)
{
    if (!item.is_object() || !item.contains("source") || !item["source"].is_string() || !item.contains("name") ||
        !item["name"].is_string() || !item.contains("shape") || !item["shape"].is_array() ||
        !item.contains("data_type")) {
        return false;
    }
    binding.source = item["source"].template get<std::string>();
    binding.name = item["name"].template get<std::string>();
    if (!ReadGraphInteger(item["data_type"], 0, 9, binding.data_type)) {
        return false;
    }
    if (item.contains("cpu_read")) {
        if (!item["cpu_read"].is_boolean()) {
            return false;
        }
        binding.cpu_read = item["cpu_read"].template get<bool>();
    }
    for (const auto& dimension : item["shape"]) {
        int size = 0;
        if (!ReadGraphInteger(dimension, 1, std::numeric_limits<int32_t>::max(), size)) {
            return false;
        }
        binding.shape.push_back(size);
    }
    return !binding.source.empty() && !binding.name.empty() && InterfaceElements(binding.shape) != 0;
}

template <class Json>
bool ReadTensorBindings(const Json& items, std::vector<TensorBinding>& result)
{
    if (!items.is_array() || items.empty()) {
        return false;
    }
    std::set<std::string> names;
    for (const auto& item : items) {
        TensorBinding binding;
        if (!ReadTensorBinding(item, binding) || !names.insert(binding.name).second) {
            return false;
        }
        result.push_back(std::move(binding));
    }
    return true;
}

template <class Json>
bool ReadGraphAssembly(const Json& value, const std::string& role, GraphProfile& profile)
{
    if (value.contains("draft_layout") &&
        (role != "draft" || !ReadDraftLayout(value["draft_layout"], profile.draft_layout))) {
        return false;
    }
    if (!value.contains("input_assembly")) {
        return true;
    }
    if ((role != "prefill" && role != "sub_prefill" && role != "decode" && role != "verify") ||
        !value["input_assembly"].is_string()) {
        return false;
    }
    profile.input_assembly = value["input_assembly"].template get<std::string>();
    return profile.input_assembly == "standard" || profile.input_assembly == "static_m_native_kv" ||
           profile.input_assembly == "kv_delta";
}

template <class Json>
bool ReadGraphRows(const Json& value, const std::string& role, GraphProfile& profile)
{
    if (value.contains("trailing_taps")) {
        if (!value["trailing_taps"].is_boolean()) {
            return false;
        }
        profile.trailing_taps = value["trailing_taps"].template get<bool>();
    }
    if (value.contains("trailing_tokens")) {
        if ((role != "prefill" && role != "sub_prefill" && role != "decode") ||
            !value["trailing_tokens"].is_boolean()) {
            return false;
        }
        profile.trailing_tokens = value["trailing_tokens"].template get<bool>();
    }
    return !value.contains("sample_row") ||
           (role == "decode" &&
            ReadGraphInteger(value["sample_row"], -2, std::numeric_limits<int32_t>::max(), profile.sample_row));
}

template <class Json>
bool ReadGraphKv(const Json& value, GraphProfile& profile)
{
    if (value.contains("kv_capacity") &&
        !ReadGraphInteger(value["kv_capacity"], 1, std::numeric_limits<int32_t>::max(), profile.kv_capacity)) {
        return false;
    }
    if (value.contains("inplace_kv")) {
        if (!value["inplace_kv"].is_boolean()) {
            return false;
        }
        profile.inplace_kv = value["inplace_kv"].template get<bool>();
    }
    if (!value.contains("resident_kv")) {
        return true;
    }
    if (!value["resident_kv"].is_string()) {
        return false;
    }
    profile.resident_kv = value["resident_kv"].template get<std::string>();
    return profile.resident_kv == "off" || profile.resident_kv == "optional" || profile.resident_kv == "required";
}

template <class Json>
bool ReadGraphProfiles(const Json& graph, GraphExecutionInterface& result)
{
    const auto& profiles = graph["profiles"];
    if (!profiles.is_object()) {
        return false;
    }
    const std::set<std::string> roles{"prefill", "sub_prefill", "decode",         "verify",
                                      "draft",   "context",     "context_prefill"};
    for (auto item = profiles.begin(); item != profiles.end(); ++item) {
        const auto& value = item.value();
        const auto& role = item.key();
        GraphProfile profile;
        if (!roles.count(role) || !value.is_object() || !value.contains("inputs") || !value.contains("outputs") ||
            !ReadTensorBindings(value["inputs"], profile.inputs) ||
            !ReadTensorBindings(value["outputs"], profile.outputs) || !ReadGraphAssembly(value, role, profile) ||
            !ReadGraphRows(value, role, profile) || !ReadGraphKv(value, profile)) {
            return false;
        }
        result.profiles.emplace(role, std::move(profile));
    }
    return true;
}

template <class Json>
bool ParseGraphExecutionInterface(const Json& section, GraphExecutionInterface* result)
{
    if (!result || !section.is_object()) {
        return false;
    }
    GraphExecutionInterface parsed;
    const auto graph = section.find("graph_execution");
    if (graph != section.end() && !graph->is_object()) {
        return false;
    }
    try {
        if (graph != section.end()) {
            if (!graph->contains("profiles") || !ReadGraphProfiles(*graph, parsed)) {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    *result = std::move(parsed);
    return true;
}

template <class Descriptor>
bool BindGraphTensors(std::vector<Descriptor>& tensors, const std::vector<TensorBinding>& bindings)
{
    if (tensors.size() != bindings.size()) {
        return false;
    }
    for (std::size_t index = 0; index < tensors.size(); ++index) {
        const auto& binding = bindings[index];
        const auto& tensor = tensors[index];
        if (tensor.tensorName != binding.source || static_cast<int>(tensor.dataType) != binding.data_type ||
            InterfaceElements(tensor.dims) == 0 || InterfaceElements(tensor.dims) != InterfaceElements(binding.shape)) {
            return false;
        }
    }
    for (std::size_t index = 0; index < tensors.size(); ++index) {
        tensors[index].tensorName = bindings[index].name;
        tensors[index].dims = bindings[index].shape;
    }
    return true;
}

template <class Descriptor>
bool ApplyGraphProfile(std::vector<Descriptor>& inputs, std::vector<Descriptor>& outputs,
                       const GraphExecutionInterface& config, const std::string& role)
{
    const auto profile = config.profiles.find(role);
    if (profile == config.profiles.end()) {
        return true;
    }
    auto candidate_inputs = inputs;
    auto candidate_outputs = outputs;
    if (!BindGraphTensors(candidate_inputs, profile->second.inputs) ||
        !BindGraphTensors(candidate_outputs, profile->second.outputs)) {
        return false;
    }
    inputs = std::move(candidate_inputs);
    outputs = std::move(candidate_outputs);
    return true;
}

} // namespace cann_local_lm::engine
