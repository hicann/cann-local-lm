/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "dflash_package.h"
#include "executorch_npu/manifest.h"

#include <algorithm>
#include <set>
#include <string_view>
#include <stdexcept>
#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>

namespace executorch_npu::speculative {
namespace {
using executorch::extension::FileDataLoader;
using executorch::runtime::Program;
constexpr char kPte[] = "model.pte";
constexpr char kPtd[] = "ascend.weights.package.ge_aot.ptd";
constexpr char kManifestKey[] = "ascend.speculative.manifest";

void ValidateMetadata(const Package &package) {
  const auto &m = package.decoding.package;
  const auto &config = package.decoding;
  for (const auto *key : {"target", "soc", "model_type"}) {
    if (!m.at(key).is_string() || m.at(key).get<std::string>().empty())
      throw std::invalid_argument("missing package identity");
  }
  if (m.at("precision") != "bfloat16") throw std::invalid_argument("unsupported package precision");
  for (const auto *key : {"max_seq_len", "capacity", "vocab_size", "window"}) {
    if (!m.at(key).is_number_integer() || m.at(key).get<int64_t>() < (std::string(key) == "window" ? 0 : 2))
      throw std::invalid_argument("invalid package dimension");
  }
  const auto maximum = m.at("max_seq_len").get<size_t>(), capacity = m.at("capacity").get<size_t>();
  const size_t extra = std::max(config.verify_width, config.block_size);
  if (capacity > 1048576 || maximum > capacity || capacity - maximum != extra || config.max_draft_tokens >= maximum)
    throw std::invalid_argument("package cache capacity differs from decoding contract");
  const auto vocabulary = m.at("vocab_size").get<int64_t>();
  const auto &minimum = m.at("prefill_min_length");
  if (!minimum.is_number_integer() || minimum.get<int64_t>() < 1 || minimum.get<size_t>() >= maximum)
    throw std::invalid_argument("invalid package prefill minimum length");
  if (config.mask_token_id >= vocabulary) throw std::invalid_argument("mask outside vocabulary");
  if (!m.at("eos_ids").is_array()) throw std::invalid_argument("EOS IDs must be an array");
  for (const auto &token : m.at("eos_ids")) {
    if (!token.is_number_integer() || token.get<int64_t>() < 0 || token.get<int64_t>() >= vocabulary)
      throw std::invalid_argument("invalid EOS token ID");
  }
}

Manifest ReadDiscoveryManifest(const Program &program) {
  const auto data_map = program.get_named_data_map();
  if (!data_map.ok()) {
    throw std::runtime_error("cannot read PTE named data map");
  }
  const auto count = (*data_map)->get_num_keys();
  if (!count.ok()) throw std::runtime_error("cannot enumerate PTE named data");
  std::set<std::string_view> keys;
  for (uint32_t i = 0; i < *count; ++i) {
    const auto key = (*data_map)->get_key(i);
    if (!key.ok() || !keys.emplace(*key).second) throw std::runtime_error("invalid PTE named data key");
  }
  if (!keys.count(kManifestKey)) throw std::invalid_argument("missing DFlash manifest in PTE");
  const auto bytes = (*data_map)->get_data(kManifestKey);
  if (!bytes.ok()) throw std::runtime_error("cannot load embedded decoding manifest");
  Manifest manifest;
  std::string error;
  if (!ParseManifest(bytes->data(), bytes->size(), &manifest, &error)) throw std::invalid_argument(error);
  if (!keys.count(manifest.model.named_data_key)) throw std::invalid_argument("missing prefill OM in PTE");
  return manifest;
}

void RequireWeights(const Package &package) {
  const auto path = package.directory / kPtd;
  if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) == 0)
    throw std::invalid_argument("missing or empty paired PTD: " + path.string());
}
}  // namespace

Package ReadPackage(const std::filesystem::path &directory) {
  executorch::runtime::runtime_init();
  auto loader = FileDataLoader::from((directory / kPte).c_str());
  if (!loader.ok()) throw std::runtime_error("cannot open PTE in " + directory.string());
  auto program = Program::load(&loader.get(), Program::Verification::InternalConsistency);
  if (!program.ok()) throw std::invalid_argument("invalid PTE in " + directory.string());
  auto manifest = ReadDiscoveryManifest(*program);

  if (!manifest.decoding || !manifest.decoding->package.is_object())
    throw std::invalid_argument("missing decoding.package in embedded manifest");
  auto &config = *manifest.decoding;
  if (manifest.method != config.methods.at("prefill") || manifest.delegate_index != 0)
    throw std::invalid_argument("discovery manifest must describe the prefill delegate");
  Package package{directory, std::move(config)};
  if (package.decoding.package.at("version") != 1 || package.decoding.package.at("soc") != manifest.acl_soc_name)
    throw std::invalid_argument("invalid package version or target SoC");
  ValidateMetadata(package);

  std::set<std::string> methods;
  for (size_t i = 0; i < program->num_methods(); ++i) {
    const auto name = program->get_method_name(i);
    if (!name.ok()) throw std::invalid_argument("invalid PTE method name");
    methods.emplace(*name);
  }
  if (methods.size() != package.decoding.methods.size())
    throw std::invalid_argument("PTE methods differ from manifest");
  for (const auto &mapping : package.decoding.methods) {
    if (!methods.count(mapping.second)) throw std::invalid_argument("missing PTE method: " + mapping.second);
  }
  RequireWeights(package);
  return package;
}

}  // namespace executorch_npu::speculative
