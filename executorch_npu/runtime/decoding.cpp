/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "executorch_npu/decoding.h"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>

namespace executorch_npu::speculative {
namespace {
void Require(bool condition, const char *message) {
  if (!condition) throw std::invalid_argument(message);
}

size_t Count(const nlohmann::json &value, const char *key) {
  Require(value.at(key).is_number_integer() && value.at(key).get<int64_t>() >= 0, "invalid decoding count");
  const auto result = value.at(key).get<size_t>();
  Require(result <= 1024, "decoding count exceeds supported limit");
  return result;
}

void ValidateCommitRules(const nlohmann::json &rules) {
  Require(rules.is_array(), "commit_rules must be an array");
  std::set<std::string> targets;
  Require(!rules.empty(), "missing DFlash commit rules");
  std::set<std::string> sources;
  for (const auto &rule : rules) {
    Require(rule.is_object(), "commit rule must be an object");
    const std::set<std::string> fields{"target",       "source",           "shape", "axis", "append",
                                       "source_width", "source_at_prefix", "dtype"};
    for (const auto &item : rule.items()) Require(fields.count(item.key()), "unknown commit rule field");
    const auto target = rule.at("target").get<std::string>(), source = rule.at("source").get<std::string>();
    Require(!target.empty() && !source.empty() && target != source && targets.insert(target).second &&
                sources.insert(source).second,
            "invalid commit state identity");
    Require(
        rule.at("dtype") == "bfloat16" && rule.at("append").is_boolean() && rule.at("source_at_prefix").is_boolean(),
        "invalid commit state type");
    const auto &shape = rule.at("shape");
    Require(shape.is_array() && !shape.empty(), "invalid commit shape");
    Require(rule.at("axis").is_number_integer() && rule.at("axis").get<int64_t>() >= 0 &&
                rule.at("axis").get<size_t>() < shape.size(),
            "invalid commit axis");
    Require(rule.at("source_width").is_number_integer() && rule.at("source_width").get<int64_t>() > 0,
            "invalid scratch width");
    size_t bytes = 2;
    for (const auto &dimension : shape) {
      Require(dimension.is_number_integer() && dimension.get<int64_t>() > 0, "invalid state dimension");
      Require(dimension.get<size_t>() <= std::numeric_limits<size_t>::max() / bytes, "state size overflow");
      bytes *= dimension.get<size_t>();
    }
    const size_t row_bytes = bytes / shape[rule.at("axis").get<size_t>()].get<size_t>();
    Require(rule.at("source_width").get<size_t>() <= std::numeric_limits<size_t>::max() / row_bytes,
            "scratch size overflow");
    Require(!rule.at("source_at_prefix").get<bool>(), "DFlash snapshots use verifier rows");
    Require(rule.at("append").get<bool>() || shape[rule.at("axis").get<size_t>()] == 1,
            "snapshot destination width must be one");
  }
  for (const auto &source : sources) Require(!targets.count(source), "scratch aliases a committed state");
}
}  // namespace

nlohmann::json DecodingConfig::ToJson() const {
  return {{"structure", "chain"},
          {"provider", "dflash"},
          {"acceptance", "greedy"},
          {"max_draft_tokens", max_draft_tokens},
          {"depth", max_draft_tokens},
          {"children", 1},
          {"verify_width", verify_width},
          {"block_size", block_size},
          {"mask_token_id", mask_token_id},
          {"feature_layers", feature_layers},
          {"methods", methods},
          {"commit_rules", commit_rules},
          {"package", package}};
}

DecodingConfig ParseDecoding(const nlohmann::json &value) {
  Require(value.is_object() && value.at("structure") == "chain" && value.at("provider") == "dflash" &&
              value.at("acceptance") == "greedy",
          "expected a greedy DFlash chain");
  DecodingConfig config;
  config.max_draft_tokens = Count(value, "max_draft_tokens");
  config.verify_width = Count(value, "verify_width");
  config.block_size = Count(value, "block_size");
  Require(config.max_draft_tokens > 0 && config.max_draft_tokens < config.block_size && config.block_size <= 1023 &&
              config.verify_width >= 1 && config.verify_width <= config.max_draft_tokens + 1 &&
              Count(value, "depth") == config.max_draft_tokens && Count(value, "children") == 1,
          "invalid DFlash block or verification width");
  const auto &mask = value.at("mask_token_id");
  Require(mask.is_number_integer() && mask.get<int64_t>() >= 0, "invalid DFlash mask token");
  config.mask_token_id = mask.get<int64_t>();
  const auto &layers = value.at("feature_layers");
  Require(layers.is_array() && !layers.empty(), "missing target feature layers");
  std::set<size_t> indices;
  for (const auto &layer : layers) {
    Require(layer.is_number_integer() && layer.get<int64_t>() >= 0 && indices.insert(layer.get<size_t>()).second,
            "invalid DFlash feature layer");
    config.feature_layers.push_back(layer.get<size_t>());
  }
  config.methods = value.at("methods").get<decltype(config.methods)>();
  std::set<std::string> physical;
  for (const auto *method : {"prefill", "verify", "verify_single", "draft_block"}) {
    Require(config.methods.count(method) && !config.methods.at(method).empty() &&
                physical.insert(config.methods.at(method)).second,
            "invalid DFlash method mapping");
  }
  Require(physical.size() == config.methods.size(), "unexpected DFlash method");
  config.commit_rules = value.at("commit_rules");
  for (auto &rule : config.commit_rules) {
    if (!rule.contains("dtype")) rule["dtype"] = "bfloat16";
    if (!rule.contains("source_at_prefix")) rule["source_at_prefix"] = false;
  }
  ValidateCommitRules(config.commit_rules);
  config.package = value.at("package");
  Require(config.package.is_object() && config.package.at("execution_abi") == "stateful", "invalid package ABI");
  return config;
}
}  // namespace executorch_npu::speculative
