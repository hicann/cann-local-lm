// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/component/model_executor/graph_interface.h"
#include "core/component/dspark_speculator/markov_mode.h"
#include <nlohmann/json.hpp>
#include <cassert>
#include <iostream>
#include <limits>

using namespace cann_local_lm::engine;
using Json = nlohmann::json;

struct Descriptor {
    std::string tensorName;
    std::vector<int32_t> dims;
    int dataType = 2;
};

Json TestGraphBindings()
{
    const Json inputs = Json::array(
        {{{"source", "physical"}, {"name", "input_embed"}, {"shape", {1, 3, 7}}, {"data_type", 2}}});
    const Json outputs = Json::array(
        {{{"source", "scores"}, {"name", "logits_part0"}, {"shape", {1, 3, 11}}, {"data_type", 2}}});
    return {{"inputs", inputs}, {"outputs", outputs}};
}

void CheckGenericProfiles()
{
    Json section;
    auto& draft = section["graph_execution"]["profiles"]["draft"];
    draft = TestGraphBindings();
    draft["kv_capacity"] = 97;
    GraphExecutionInterface config;
    assert(ParseGraphExecutionInterface(section, &config));
    std::vector<Descriptor> in{{"physical", {21}}};
    std::vector<Descriptor> out{{"scores", {33}}};
    assert(ApplyGraphProfile(in, out, config, "draft"));
    assert(in[0].tensorName == "input_embed" && in[0].dims == std::vector<int32_t>({1, 3, 7}));
    assert(out[0].tensorName == "logits_part0");
    in = {{"physical", {21}}};
    out = {{"scores", {32}}};
    assert(!ApplyGraphProfile(in, out, config, "draft"));
    assert(in[0].tensorName == "physical");
    assert(ApplyGraphProfile(in, out, config, "context"));
    out = {{"scores", {33}, 1}};
    assert(!ApplyGraphProfile(in, out, config, "draft"));
    in[0].tensorName = "unexpected";
    out[0].dataType = 2;
    assert(!ApplyGraphProfile(in, out, config, "draft"));
    section["graph_execution"]["profiles"]["draft"]["inputs"][0]["shape"] = {0};
    assert(!ParseGraphExecutionInterface(section, &config));
    section["graph_execution"]["profiles"]["draft"]["inputs"][0]["shape"] = {2147483648LL};
    assert(!ParseGraphExecutionInterface(section, &config));
}

void CheckDecodeProfile()
{
    Json section;
    auto& profile = section["graph_execution"]["profiles"]["decode"];
    profile = TestGraphBindings();
    profile["trailing_tokens"] = true;
    profile["sample_row"] = -1;
    profile["resident_kv"] = "required";
    GraphExecutionInterface config;
    assert(ParseGraphExecutionInterface(section, &config));
    const auto& decode = config.profiles.at("decode");
    assert(decode.trailing_tokens && decode.sample_row == -1 && decode.resident_kv == "required");
    assert(!decode.inplace_kv && !HasInplaceKv(config, "decode"));
    assert(ResolveInputAssembly(config, "decode") == "standard");
    section["graph_execution"]["profiles"]["decode"]["inplace_kv"] = true;
    assert(ParseGraphExecutionInterface(section, &config));
    assert(HasInplaceKv(config, "decode") && !HasInplaceKv(config, "prefill"));
    section["graph_execution"]["profiles"]["decode"]["inplace_kv"] = "yes";
    assert(!ParseGraphExecutionInterface(section, &config));
    section["graph_execution"]["profiles"]["decode"]["inplace_kv"] = false;
    for (const auto& assembly : {"standard", "static_m_native_kv", "kv_delta"}) {
        section["graph_execution"]["profiles"]["decode"]["input_assembly"] = assembly;
        assert(ParseGraphExecutionInterface(section, &config));
        assert(ResolveInputAssembly(config, "decode") == assembly);
    }
    section["graph_execution"]["profiles"]["decode"]["input_assembly"] = "guess";
    assert(!ParseGraphExecutionInterface(section, &config));
    section["graph_execution"]["profiles"]["decode"]["input_assembly"] = "standard";
    section["graph_execution"]["profiles"]["decode"]["resident_kv"] = "auto";
    assert(!ParseGraphExecutionInterface(section, &config));
    section["graph_execution"]["profiles"]["decode"]["resident_kv"] = "optional";
    section["graph_execution"]["profiles"]["decode"]["sample_row"] = -3;
    assert(!ParseGraphExecutionInterface(section, &config));
    profile["sample_row"] = std::numeric_limits<uint64_t>::max();
    assert(!ParseGraphExecutionInterface(section, &config));
}

void CheckIndependentMarkovModes()
{
    for (const auto& value : {std::pair<const char*, MarkovMode>{"int8", MarkovMode::Int8},
                              {"fp16_full", MarkovMode::Fp16Full},
                              {"fp16_pruned", MarkovMode::Fp16Pruned}}) {
        MarkovMode mode = MarkovMode::Int8;
        assert(ReadMarkovMode(Json{{"markov_mode", value.first}}, mode));
        assert(mode == value.second && ValidMarkovMode(mode, 256, 2));
        assert(!ValidMarkovMode(mode, 0, 2));
        assert(!ValidMarkovMode(mode, 256, 0));
    }
    MarkovMode mode = MarkovMode::Fp16Full;
    assert(!ReadMarkovMode(Json{{"markov_mode", "auto"}}, mode));
    assert(mode == MarkovMode::Fp16Full);
    assert(!ReadMarkovMode(Json{{"markov_mode", 1}}, mode));
    assert(ValidMarkovMode(MarkovMode::Int8, 4, 1));
    assert(!ValidMarkovMode(MarkovMode::Fp16Full, 4, 1));
    assert(!ValidMarkovMode(MarkovMode::Fp16Full, 256, 3));
    assert(ValidMarkovMode(MarkovMode::Fp16Pruned, 256, 4));
    assert(!ValidMarkovMode(MarkovMode::Fp16Pruned, 256, 9));
}

void CheckDraftLayout()
{
    DraftLayout layout;
    Json description = {{"valid_rows", "trailing"}, {"anchor_row", -1}, {"logits_row", -1}, {"padding_token_id", 9}};
    assert(ReadDraftLayout(description, layout));
    DraftRows plan;
    assert(ResolveDraftRows(layout, 6, 3, plan));
    assert(plan.first == 3 && plan.anchor == 3 && plan.logits == 3);
    std::vector<uint32_t> tokens;
    assert(AssembleDraftTokens(layout, 6, 3, 5U, std::make_pair(7U, &tokens)));
    assert(tokens == std::vector<uint32_t>({9, 9, 9, 5, 7, 7}));
    description["valid_rows"] = "leading";
    description["anchor_row"] = 1;
    description["logits_row"] = 2;
    assert(ReadDraftLayout(description, layout));
    assert(AssembleDraftTokens(layout, 6, 3, 5U, std::make_pair(7U, &tokens)));
    assert(tokens == std::vector<uint32_t>({7, 5, 7, 9, 9, 9}));
    assert(ResolveDraftRows(layout, 6, 3, plan) && plan.logits == 2);
    const auto previous = tokens;
    assert(!AssembleDraftTokens(layout, 2, 3, 5U, std::make_pair(7U, &tokens)));
    assert(tokens == previous);
    assert(!ResolveDraftRows(layout, 6, 0, plan));
    layout.anchor_row = 6;
    assert(!ResolveDraftRows(layout, 6, 3, plan));
    description["padding_token_id"] = -1;
    assert(!ReadDraftLayout(description, layout));
    description["padding_token_id"] = 0;
    description["logits_row"] = 18446744073709551615ULL;
    assert(!ReadDraftLayout(description, layout));
}

void CheckOutputReadBindings()
{
    GraphProfile profile;
    TensorBinding state;
    TensorBinding logits;
    TensorBinding tap;
    state.name = "kv_0_k";
    state.cpu_read = false;
    logits.name = "logits_part0";
    tap.name = "tap_1";
    profile.outputs = {state, tap, logits};
    assert(!OutputNeedsCpuRead(&profile, 0, false));
    assert(OutputNeedsCpuRead(&profile, 0, true));
    assert(OutputNeedsCpuRead(&profile, 1, false));
    assert(OutputNeedsCpuRead(&profile, 2, false));
    assert(!OutputNeedsCpuRead(&profile, 3, false));
    std::swap(profile.outputs[0], profile.outputs[2]);
    assert(OutputNeedsCpuRead(&profile, 0, false));
    assert(!OutputNeedsCpuRead(&profile, 2, false));
    assert(OutputNeedsCpuRead(nullptr, 7, true));
    assert(!OutputNeedsCpuRead(nullptr, 0, false));
}

void CheckMultimodalLeadingRows()
{
    GraphExecutionInterface graph;
    assert(SupportsLeadingMultimodalRows(graph));
    graph.profiles["verify"].input_assembly = "static_m_native_kv";
    assert(SupportsLeadingMultimodalRows(graph));

    auto& prefill = graph.profiles["prefill"];
    prefill.trailing_tokens = true;
    assert(!SupportsLeadingMultimodalRows(graph));
    prefill.trailing_tokens = false;
    prefill.input_assembly = "kv_delta";
    assert(!SupportsLeadingMultimodalRows(graph));
    prefill.input_assembly = "standard";
    graph.profiles["decode"].trailing_tokens = true;
    assert(!SupportsLeadingMultimodalRows(graph));
    graph.profiles["decode"].trailing_tokens = false;
    assert(SupportsLeadingMultimodalRows(graph));
}

int main()
{
    GraphExecutionInterface standard;
    assert(ParseGraphExecutionInterface(Json::object(), &standard));
    std::vector<Descriptor> in{{"original", {5}}};
    std::vector<Descriptor> out{{"original_output", {9}}};
    assert(ApplyGraphProfile(in, out, standard, "decode"));
    assert(in[0].tensorName == "original");
    for (const auto& invalid : {Json{{"graph_execution", nullptr}}, Json{{"graph_execution", Json::object()}},
                                Json{{"graph_execution", {{"profiles", Json::array()}}}}}) {
        GraphExecutionInterface parsed;
        assert(!ParseGraphExecutionInterface(invalid, &parsed));
    }
    assert(InterfaceElements({2147483647, 2147483647, 2147483647}) == 0);
    CheckGenericProfiles();
    CheckDecodeProfile();
    CheckMultimodalLeadingRows();
    CheckIndependentMarkovModes();
    CheckDraftLayout();
    CheckOutputReadBindings();
    std::cout << "GRAPH_INTERFACE_DRY_PASS explicit_roles shapes dtype transactional_binding default_path\n";
}
