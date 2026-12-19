/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/platform/runtime.h>

#include "dflash_decode.h"
#include "dflash_package.h"
#include "executorch_npu/decoding.h"
#include "executorch_npu/sha256.h"
#include "executorch_npu/state.h"
#include "file_utils.h"
#include "session_cases.h"

namespace {
using Json = nlohmann::json;
using namespace executorch_npu::speculative;
using executorch::aten::ScalarType;
using executorch::aten::SizesType;
using executorch::extension::from_blob;
using executorch::extension::TensorPtr;
using executorch::extension::module::Module;
using executorch::runtime::BackendOptions;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::LoadBackendOptionsMap;
void Check(Error error, const char *operation) {
  if (error != Error::Ok) throw std::runtime_error(operation);
}
void CheckState(executorch_npu::StateStatus status, const char *operation) {
  if (status != executorch_npu::StateStatus::kOk) throw std::runtime_error(operation);
}

struct HostTensor {
  std::vector<uint8_t> data;
  std::vector<SizesType> shape;
  ScalarType dtype = ScalarType::Long;
};

// initializer_list elements are const and would copy every tensor payload,
// including both [prompt_length, capacity] attention masks, into the vector.
template <typename... Tensors>
std::vector<HostTensor> HostInputs(Tensors &&...tensors) {
  std::vector<HostTensor> inputs;
  inputs.reserve(sizeof...(tensors));
  (inputs.emplace_back(std::forward<Tensors>(tensors)), ...);
  return inputs;
}

HostTensor Longs(const std::vector<int64_t> &values, std::vector<SizesType> shape) {
  HostTensor tensor{{}, std::move(shape), ScalarType::Long};
  tensor.data.resize(values.size() * sizeof(int64_t));
  std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
  return tensor;
}
HostTensor Scalar(int64_t value) {
  return Longs({value}, {1});
}
HostTensor Mask(std::vector<uint8_t> values, size_t rows, size_t capacity) {
  return HostTensor{
      std::move(values), {1, 1, static_cast<SizesType>(rows), static_cast<SizesType>(capacity)}, ScalarType::Bool};
}

struct InputLayout {
  std::vector<SizesType> shape;
  ScalarType dtype;
  size_t nbytes;
};

class GraphExecutor {
 public:
  GraphExecutor(const std::filesystem::path &directory, int device, const std::string &name,
                const DecodingConfig &decoding)
      : module_((directory / "model.pte").string(), (directory / "ascend.weights.package.ge_aot.ptd").string(),
                Module::LoadMode::File, nullptr, nullptr, nullptr, true),
        names_(decoding.methods),
        decoding_fingerprint_(executorch_npu::DecodingFingerprint(decoding)) {
    BackendOptions<3> ascend;
    Check(ascend.set_option("device_id", device), "device backend option");
    Check(ascend.set_option("state_namespace", name.c_str()), "namespace backend option");
    Check(ascend.set_option("decoding_config_sha256", decoding_fingerprint_.c_str()), "decoding backend option");
    LoadBackendOptionsMap options;
    Check(options.set_options("AscendBackend", ascend.view()), "Ascend backend options");
    Check(module_.load(options), "load speculative PTE");
  }

  void Load(const std::string &method) {
    Get(method);
  }

  std::vector<EValue> Run(const std::string &method, std::vector<HostTensor> ordinary) {
    const auto &inputs = Get(method);
    if (ordinary.size() > inputs.size()) throw std::runtime_error("method input count mismatch");
    std::vector<TensorPtr> tensors;
    std::vector<EValue> values;
    tensors.reserve(inputs.size());
    values.reserve(inputs.size());
    size_t placeholder_size = state_placeholder_.size();
    for (size_t i = ordinary.size(); i < inputs.size(); ++i)
      placeholder_size = std::max(placeholder_size, inputs[i].nbytes);
    state_placeholder_.resize(placeholder_size);
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto &layout = inputs[i];
      if (i < ordinary.size()) {
        auto &input = ordinary[i];
        ValidateInput(method, i, input, layout);
        tensors.push_back(from_blob(input.data.data(), input.shape, input.dtype));
      } else {
        // Explicit read-only state operands need valid EValues. The delegate binds
        // their data from the request's device state. All may share one zero buffer.
        tensors.push_back(from_blob(state_placeholder_.data(), layout.shape, layout.dtype));
      }
      values.emplace_back(*tensors.back());
    }
    auto result = module_.execute(Name(method), values);
    if (!result.ok()) throw std::runtime_error("execute failed: " + method);
    return result.get();
  }

 private:
  void ValidateInput(const std::string &method, size_t index, const HostTensor &input,
                     const InputLayout &layout) const {
    auto shape = input.shape;
    const bool dynamic = method == "prefill" && index < 4;
    size_t nbytes = layout.nbytes;
    if (dynamic) {
      const size_t axis = index == 0 ? 1 : index == 1 ? 0 : 2;
      if (shape.size() != layout.shape.size() || shape.size() <= axis || shape[axis] <= 0)
        throw std::runtime_error("invalid prefill input shape");
      nbytes = nbytes / static_cast<size_t>(layout.shape[axis]) * static_cast<size_t>(shape[axis]);
      shape[axis] = layout.shape[axis];
    }
    if (shape != layout.shape || input.dtype != layout.dtype || input.data.size() != nbytes)
      throw std::runtime_error("method tensor ABI mismatch: " + method + " input " + std::to_string(index));
  }

  const std::vector<InputLayout> &Get(const std::string &name) {
    auto found = methods_.find(name);
    if (found != methods_.end()) return found->second;
    Check(module_.load_method(Name(name)), "load speculative method");
    auto metadata = module_.method_meta(Name(name));
    if (!metadata.ok()) throw std::runtime_error("missing method metadata: " + name);
    std::vector<InputLayout> inputs;
    for (size_t i = 0; i < metadata->num_inputs(); ++i) {
      auto info = metadata->input_tensor_meta(i);
      if (!info.ok()) throw std::runtime_error("all speculative inputs must be tensors");
      InputLayout input{{}, info->scalar_type(), info->nbytes()};
      for (auto dimension : info->sizes()) {
        if (dimension <= 0) throw std::runtime_error("speculative ABI requires fixed input shapes");
        input.shape.push_back(dimension);
      }
      inputs.push_back(std::move(input));
    }
    return methods_.emplace(name, std::move(inputs)).first->second;
  }
  std::string Name(const std::string &name) const {
    return names_.at(name);
  }
  Module module_;
  std::map<std::string, std::string> names_;
  std::string decoding_fingerprint_;
  std::map<std::string, std::vector<InputLayout>> methods_;
  std::vector<uint8_t> state_placeholder_;
};

struct StateLayout {
  std::string target;
  std::string scratch;
  std::vector<int64_t> shape;
  size_t axis;
  bool append;
  size_t source_width = 0;
};

class AscendExecution final : public Execution {
 public:
  AscendExecution(const Package &package, int device, std::string name, executorch_npu::SessionTimer &timer)
      : config_(package.decoding.package), decoding_(package.decoding), device_(device), name_(std::move(name)) {
    budget_ = decoding_.verify_width;
    capacity_ = config_.at("capacity").get<size_t>();
    if (timer.Enabled()) timer.Start();
    CheckState(executorch_npu::CreateStateNamespace(device_, name_.c_str()), "namespace already in use");
    try {
      InitializeStates();
      if (timer.Enabled()) timer.EndStateSetup();
      graph_ = std::make_unique<GraphExecutor>(package.directory, device_, name_, decoding_);
      // Check every graph against the discovery manifest before modifying any state.
      for (const auto &[logical, physical] : decoding_.methods) {
        (void)physical;
        graph_->Load(logical);
      }
    } catch (...) {
      executorch_npu::ReleaseStateNamespace(device_, name_.c_str());
      throw;
    }
  }
  ~AscendExecution() override {
    graph_.reset();
    executorch_npu::ReleaseStateNamespace(device_, name_.c_str());
  }
  void StartNextRequest(executorch_npu::SessionTimer &timer) {
    CheckState(executorch_npu::ReleaseStateNamespace(device_, name_.c_str()), "release previous state namespace");
    layouts_.clear();
    timer.Start();
    CheckState(executorch_npu::CreateStateNamespace(device_, name_.c_str()), "recreate state namespace");
    InitializeStates();
    timer.EndStateSetup();
  }
  uint64_t Epoch() override {
    uint64_t epoch = 0;
    CheckState(executorch_npu::GetStateEpoch(device_, name_.c_str(), &epoch), "read state epoch");
    return epoch;
  }

  std::optional<int64_t> Prefill(const std::vector<int64_t> &prompt) override {
    if (prompt.size() < config_.at("prefill_min_length").get<size_t>()) return std::nullopt;
    Batch batch{prompt, 0, Epoch()};
    std::vector<int64_t> positions(prompt.size());
    std::iota(positions.begin(), positions.end(), int64_t{0});
    const auto count = static_cast<SizesType>(prompt.size());
    auto inputs =
        HostInputs(Longs(prompt, {1, count}), Longs(positions, {count}),
                   Mask(batch.Mask(prompt.size(), capacity_), prompt.size(), capacity_),
                   Mask(batch.Mask(prompt.size(), capacity_, config_.at("window")), prompt.size(), capacity_));
    return Predict("prefill", std::move(inputs), 1).front();
  }

  std::vector<int64_t> Verify(const Batch &batch) override {
    const auto valid = batch.tokens.size();
    if (valid == 0 || valid > budget_) throw std::invalid_argument("invalid verifier row count");
    if (batch.epoch != Epoch()) throw std::runtime_error("stale DFlash verification");
    const size_t width = valid == 1 ? 1 : budget_;
    auto tokens = batch.tokens;
    tokens.resize(width, 0);
    std::vector<int64_t> positions(width, static_cast<int64_t>(batch.prefix_length + 1)), slots(width), parents(width);
    std::iota(slots.begin(), slots.end(), static_cast<int64_t>(batch.prefix_length));
    std::copy_n(slots.begin(), valid, positions.begin());
    // A padding query sees just the root and uses its own unused KV slot.
    std::iota(parents.begin(), parents.begin() + valid, int64_t{-1});
    const auto n = static_cast<SizesType>(width);
    auto inputs = HostInputs(Longs(tokens, {1, n}), Longs(positions, {n}), Longs(slots, {n}), Longs(parents, {n}),
                             Scalar(static_cast<int64_t>(valid)), Mask(batch.Mask(width, capacity_), width, capacity_),
                             Mask(batch.Mask(width, capacity_, config_.at("window")), width, capacity_));
    return Predict(valid == 1 ? "verify_single" : "verify", std::move(inputs), width);
  }

  std::vector<int64_t> DraftBlock(int64_t root, size_t position) override {
    std::vector<int64_t> tokens(decoding_.block_size, decoding_.mask_token_id), positions(decoding_.block_size);
    tokens[0] = root;
    std::iota(positions.begin(), positions.end(), static_cast<int64_t>(position));
    const auto width = static_cast<SizesType>(decoding_.block_size);
    return Predict("draft_block", HostInputs(Longs(tokens, {1, width}), Longs(positions, {width})),
                   decoding_.block_size - 1);
  }

  void Commit(const Batch &batch, size_t accepted) override {
    if (!accepted || accepted > batch.tokens.size()) throw std::invalid_argument("invalid accepted row count");
    std::vector<executorch_npu::StateSliceCopy> copies;
    for (const auto &state : layouts_) AppendCopies(state, batch.prefix_length, accepted, copies);
    CheckState(executorch_npu::CommitStateSlices(device_, name_.c_str(), batch.epoch, copies.data(), copies.size()),
               "commit verified DFlash rows");
  }

 private:
  std::vector<int64_t> Predict(const std::string &method, std::vector<HostTensor> inputs, size_t count) {
    auto outputs = graph_->Run(method, std::move(inputs));
    if (outputs.empty() || !outputs.front().isTensor()) throw std::runtime_error("missing token output");
    const auto &tensor = outputs.front().toTensor();
    if (tensor.scalar_type() != ScalarType::Long || static_cast<size_t>(tensor.numel()) != count)
      throw std::runtime_error("invalid token output for " + method);
    const auto *data = static_cast<const int64_t *>(tensor.const_data_ptr());
    std::vector<int64_t> tokens(data, data + count);
    const auto vocab = config_.at("vocab_size").get<int64_t>();
    if (std::any_of(tokens.begin(), tokens.end(), [vocab](int64_t token) { return token < 0 || token >= vocab; }))
      throw std::runtime_error("DFlash method predicted a token outside the vocabulary");
    return tokens;
  }

  void InitializeStates() {
    if (decoding_.commit_rules.empty()) throw std::invalid_argument("missing state commit rules");
    for (const auto &item : decoding_.commit_rules) {
      StateLayout layout{item.at("target"), item.at("source"), item.at("shape").get<std::vector<int64_t>>(),
                         item.at("axis"),   item.at("append"), item.at("source_width")};
      if (item.at("dtype") != "bfloat16" || layout.axis >= layout.shape.size() || layout.source_width != budget_ ||
          (layout.append && static_cast<size_t>(layout.shape[layout.axis]) != capacity_))
        throw std::invalid_argument("invalid state commit schema");
      CheckState(executorch_npu::EnsureDeviceState(device_, name_.c_str(), layout.target.c_str(),
                                                   {"bfloat16", layout.shape.data(), layout.shape.size()}),
                 "allocate committed state");
      auto scratch_shape = layout.shape;
      scratch_shape[layout.axis] = static_cast<int64_t>(layout.source_width);
      CheckState(executorch_npu::EnsureDeviceState(device_, name_.c_str(), layout.scratch.c_str(),
                                                   {"bfloat16", scratch_shape.data(), scratch_shape.size()}),
                 "allocate scratch state");
      layouts_.push_back(std::move(layout));
    }
  }

  void AppendCopies(const StateLayout &state, size_t prefix, size_t accepted,
                    std::vector<executorch_npu::StateSliceCopy> &copies) const {
    size_t outer = 1, inner = sizeof(uint16_t);
    for (size_t i = 0; i < state.axis; ++i) outer *= static_cast<size_t>(state.shape[i]);
    for (size_t i = state.axis + 1; i < state.shape.size(); ++i) inner *= static_cast<size_t>(state.shape[i]);
    const auto width = static_cast<size_t>(state.shape[state.axis]);
    const size_t source = state.append ? 0 : accepted - 1;
    const size_t destination = state.append ? prefix : 0;
    const size_t length = state.append ? accepted : 1;
    if (destination > width || length > width - destination || accepted > state.source_width)
      throw std::out_of_range("verified rows exceed state capacity");
    // KV rows are contiguous. Recurrent states publish the snapshot of the last accepted row.
    for (size_t row = 0; row < outer; ++row)
      copies.push_back({state.scratch.c_str(), state.target.c_str(), (row * state.source_width + source) * inner,
                        (row * width + destination) * inner, length * inner});
  }

  const Json &config_;
  const DecodingConfig &decoding_;
  int device_;
  std::string name_;
  size_t budget_ = 0, capacity_ = 0;
  std::vector<StateLayout> layouts_;
  std::unique_ptr<GraphExecutor> graph_;
};

std::vector<int64_t> ReadPrompt(const char *filename, size_t capacity) {
  std::vector<uint8_t> data;
  std::string error;
  const auto status = executorch_npu::ReadRegularFile(filename, &data, &error);
  if (status == executorch_npu::FileReadStatus::kEmptyFile) {
    throw std::invalid_argument("prompt must contain int64 tokens");
  }
  if (status != executorch_npu::FileReadStatus::kOk) throw std::runtime_error(error);
  if (data.size() % sizeof(int64_t)) throw std::invalid_argument("prompt must contain int64 tokens");
  const auto count = data.size() / sizeof(int64_t);
  if (count >= capacity) throw std::invalid_argument("prompt exceeds DFlash context capacity");
  std::vector<int64_t> tokens(count);
  std::memcpy(tokens.data(), data.data(), data.size());
  return tokens;
}

size_t ParseCount(const char *text) {
  const std::string value(text);
  if (value.empty() || !std::all_of(value.begin(), value.end(), [](char c) { return c >= '0' && c <= '9'; })) {
    throw std::invalid_argument("expected a nonnegative integer");
  }
  return std::stoull(value);
}
struct RunnerOptions {
  std::optional<size_t> draft_tokens;
  size_t max_new_tokens = 0;
  std::string benchmark_manifest;
  int warmup = 0;
  int repeats = 1;
};

int ParseBenchmarkCount(const char *text) {
  const size_t count = ParseCount(text);
  if (!count || count > std::numeric_limits<int>::max())
    throw std::invalid_argument("benchmark counts must be positive integers");
  return static_cast<int>(count);
}

RunnerOptions ParseOptions(int argc, char **argv) {
  bool dflash = false;
  bool seen_repeats = false;
  RunnerOptions options;
  options.max_new_tokens = ParseCount(argv[3]);
  for (int i = 6; i < argc; i += 2) {
    if (i + 1 == argc) throw std::invalid_argument("option requires a value");
    const std::string flag = argv[i];
    if (flag == "--provider" && !dflash && std::string(argv[i + 1]) == "dflash")
      dflash = true;
    else if (flag == "--draft-tokens" && !options.draft_tokens)
      options.draft_tokens = ParseCount(argv[i + 1]);
    else if (flag == "--benchmark-manifest" && options.benchmark_manifest.empty() && *argv[i + 1])
      options.benchmark_manifest = argv[i + 1];
    else if (flag == "--warmup" && !options.warmup)
      options.warmup = ParseBenchmarkCount(argv[i + 1]);
    else if (flag == "--repeats" && !seen_repeats) {
      options.repeats = ParseBenchmarkCount(argv[i + 1]);
      seen_repeats = true;
    } else {
      throw std::invalid_argument("invalid DFlash option: " + flag);
    }
  }
  if (!dflash) throw std::invalid_argument("select DFlash with --provider dflash");
  if (options.benchmark_manifest.empty()
          ? (options.warmup || seen_repeats)
          : (!options.warmup || options.repeats > std::numeric_limits<int>::max() - options.warmup))
    throw std::invalid_argument("resident benchmark requires a manifest and a positive warmup count");
  return options;
}

void ValidatePrompt(const std::vector<int64_t> &prompt, int64_t vocab) {
  if (std::any_of(prompt.begin(), prompt.end(), [vocab](int64_t token) { return token < 0 || token >= vocab; }))
    throw std::invalid_argument("prompt token outside vocabulary");
}

void GenerateRequest(DFlashDecoder &decoder, const std::vector<int64_t> &prompt, size_t maximum,
                     executorch_npu::SessionTimer &timer) {
  for (const auto token : decoder.Generate(prompt, maximum, timer.Enabled() ? &timer : nullptr))
    std::cout << "ASCEND_SESSION_TOKEN token_id=" << token << '\n';
  const auto &stats = decoder.Stats();
  std::cout << "ASCEND_SPECULATIVE_STATS draft_calls=" << stats.draft_calls << " verify_calls=" << stats.verify_calls
            << " candidates=" << stats.candidate_tokens << " accepted_drafts=" << stats.accepted_drafts
            << " boundary_reuse_hits=" << stats.boundary_reuse_hits << '\n';
}

void RunBenchmark(AscendExecution &execution, const DecodeOptions &decoding, const RunnerOptions &options,
                  executorch_npu::SessionTimer &timer, int64_t vocab) {
  const size_t maximum = options.max_new_tokens;
  const auto cases = executorch_npu::ReadSessionCases(options.benchmark_manifest, decoding.max_seq_len - maximum);
  bool first_request = true;
  for (const auto &item : cases) {
    const auto prompt = ReadPrompt(item.tokens.c_str(), decoding.max_seq_len);
    if (prompt.size() != static_cast<size_t>(item.length) || !item.forced.empty())
      throw std::invalid_argument("invalid benchmark prompt length or forced tokens");
    ValidatePrompt(prompt, vocab);
    for (int trial = -options.warmup; trial < options.repeats; ++trial) {
      executorch_npu::PrintBenchmarkTrial(item, trial);
      if (!first_request) execution.StartNextRequest(timer);
      first_request = false;
      DFlashDecoder decoder(execution, decoding);
      GenerateRequest(decoder, prompt, maximum, timer);
    }
  }
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 8) {
    std::cerr << "Usage: executorch_npu_dflash_runner PACKAGE_DIR TOKENS.bin MAX_NEW_TOKENS DEVICE_ID NAMESPACE "
                 "--provider dflash [--draft-tokens K] "
                 "[--benchmark-manifest TSV --warmup N --repeats N]\n";
    return 2;
  }
  try {
    const auto options = ParseOptions(argc, argv);
    const auto package = ReadPackage(argv[1]);
    const auto &config = package.decoding;
    const size_t k = options.draft_tokens.value_or(config.max_draft_tokens);
    if (!k || k > config.max_draft_tokens) throw std::invalid_argument("draft tokens outside package budget");
    const size_t maximum = options.max_new_tokens, device = ParseCount(argv[4]);
    if (device > 65535 || !*argv[5]) throw std::invalid_argument("invalid device/namespace");
    const auto capacity = config.package.at("max_seq_len").get<size_t>();
    const bool resident = !options.benchmark_manifest.empty();
    const auto vocab = config.package.at("vocab_size").get<int64_t>();
    const auto prompt = resident ? std::vector<int64_t>{} : ReadPrompt(argv[2], capacity);
    ValidatePrompt(prompt, vocab);
    if (!resident) ValidateGenerationBudget(prompt.size(), maximum, capacity);
    std::cout << "ASCEND_PACKAGE path=" << package.directory << " K_run=" << k << " W=" << config.verify_width << '\n';
    executorch_npu::SessionTimer timer;
    if (resident && (!timer.Enabled() || !maximum || maximum >= capacity))
      throw std::invalid_argument("resident benchmark requires timing and a valid output budget");
    if (!maximum) return 0;

    AscendExecution execution(package, static_cast<int>(device), argv[5], timer);
    const DecodeOptions decoding{k, config.verify_width, config.block_size, capacity,
                                 config.package.at("eos_ids").get<std::set<int64_t>>()};
    if (resident) {
      RunBenchmark(execution, decoding, options, timer, vocab);
    } else {
      DFlashDecoder decoder(execution, decoding);
      GenerateRequest(decoder, prompt, maximum, timer);
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "DFlash decoding failed: " << error.what() << '\n';
    return 1;
  }
}
