/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Multimodal session validation/demo/batch/replay runner:
// vision_encode / audio_encode -> mm_prefill -> mm_decode sharing one state
// namespace. Shapes are derived from bin sizes and cross-checked against
// method metadata; count-consistency assertions live host-side (A3).
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/platform/runtime.h>

#include "file_utils.h"

namespace {

using executorch::aten::BFloat16;
using executorch::aten::ScalarType;
using executorch::aten::SizesType;
using executorch::aten::Tensor;
using executorch::extension::from_blob;
using executorch::extension::TensorPtr;
using executorch::extension::module::Module;
using executorch::runtime::BackendOptions;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::LoadBackendOptionsMap;
using executorch::runtime::Result;

int Fail(const std::string &message, Error error = Error::Ok) {
  const auto saved_flags = std::cerr.flags();
  std::cerr << message;
  if (error != Error::Ok) {
    std::cerr << ": 0x" << std::hex << static_cast<uint32_t>(error);
  }
  std::cerr << '\n';
  std::cerr.flags(saved_flags);
  return 1;
}

bool ParseInt64(const char *text, int64_t *out) {
  if (text == nullptr || text[0] == '\0') {
    return false;
  }
  char *end = nullptr;
  errno = 0;
  const long long value = std::strtoll(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0') {
    return false;
  }
  *out = static_cast<int64_t>(value);
  return true;
}

bool ParseInt(const char *text, int *out) {
  int64_t value = 0;
  if (!ParseInt64(text, &value) || value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
    return false;
  }
  *out = static_cast<int>(value);
  return true;
}

std::vector<uint8_t> ReadFile(const std::string &path) {
  std::vector<uint8_t> data;
  std::string error;
  const auto status = executorch_npu::ReadRegularFile(path, &data, &error);
  if (status != executorch_npu::FileReadStatus::kOk) {
    std::cerr << "ReadFile: " << error << '\n';
    return {};
  }
  return data;
}

size_t ElementBytes(ScalarType type) {
  switch (type) {
    case ScalarType::Long:
      return sizeof(int64_t);
    case ScalarType::Int:
      return sizeof(int32_t);
    case ScalarType::Bool:
      return sizeof(bool);
    case ScalarType::Float:
      return sizeof(float);
    case ScalarType::BFloat16:
      return sizeof(uint16_t);
    default:
      return 0;
  }
}

struct AscendSession {
  BackendOptions<2> ascend_options;
  LoadBackendOptionsMap backend_options;

  bool Init(int device_id, const char *state_namespace) {
    if (device_id < 0 || state_namespace[0] == '\0') {
      Fail("device_id must be non-negative and state_namespace non-empty");
      return false;
    }
    if (ascend_options.set_option("device_id", device_id) != Error::Ok ||
        ascend_options.set_option("state_namespace", state_namespace) != Error::Ok) {
      Fail("failed to create Ascend backend options");
      return false;
    }
    if (backend_options.set_options("AscendBackend", ascend_options.view()) != Error::Ok) {
      Fail("failed to install Ascend backend options");
      return false;
    }
    return true;
  }

  std::unique_ptr<Module> LoadModule(const char *pte, const char *ptd, const char *label) {
    auto mod = std::make_unique<Module>(pte, ptd);
    if (mod->load(backend_options) != Error::Ok) {
      Fail(std::string("failed to load ") + label);
      return nullptr;
    }
    return mod;
  }
};

struct Gemma4Modules {
  std::unique_ptr<Module> vision_own, prefill_own, decode_own;
  Module *vision = nullptr;
  Module *prefill = nullptr;
  Module *decode = nullptr;

  bool Load(AscendSession &session, bool joint, char **argv) {
    vision_own = session.LoadModule(argv[2], argv[3], "vision PTE");
    if (!vision_own) {
      return false;
    }
    if (!joint) {
      prefill_own = session.LoadModule(argv[4], argv[5], "mm_prefill PTE");
      decode_own = session.LoadModule(argv[6], argv[7], "mm_decode PTE");
      if (!prefill_own || !decode_own) {
        return false;
      }
    }
    vision = vision_own.get();
    prefill = joint ? vision_own.get() : prefill_own.get();
    decode = joint ? vision_own.get() : decode_own.get();
    return true;
  }
};

struct StaticInputInfo {
  std::vector<SizesType> shape;
  ScalarType dtype = ScalarType::Float;
  size_t bytes = 0;
};

template <typename TensorMeta>
StaticInputInfo ExtractStaticInfo(const TensorMeta &meta) {
  StaticInputInfo info;
  size_t elements = 1;
  for (int32_t dim : meta.sizes()) {
    info.shape.push_back(static_cast<SizesType>(dim));
    elements *= static_cast<size_t>(dim);
  }
  info.dtype = meta.scalar_type();
  info.bytes = elements * ElementBytes(info.dtype);
  return info;
}

Result<Tensor> ExecuteSingleTensor(Module &module, const std::string &method, const std::vector<EValue> &args) {
  auto outputs = module.execute(method, args);
  if (!outputs.ok()) {
    return outputs.error();
  }
  if (outputs->size() != 1 || !outputs->front().isTensor()) {
    return Error::InvalidProgram;
  }
  return outputs->front().toTensor();
}

std::vector<std::string> SplitWhitespace(const std::string &line) {
  std::istringstream fields(line);
  std::vector<std::string> toks;
  for (std::string tok; fields >> tok;) {
    toks.push_back(tok);
  }
  return toks;
}

std::vector<std::string> SplitCsv(const std::string &text) {
  std::vector<std::string> out;
  std::istringstream stream(text);
  for (std::string token; std::getline(stream, token, ',');) {
    if (!token.empty()) {
      out.push_back(token);
    }
  }
  return out;
}

// Compares bf16 or fp32 output against a matching reference; returns true when
// cosine >= 0.99 and all values are finite.
bool CompareExpected(const std::string &stage, const Tensor &actual, const std::vector<uint8_t> &expected) {
  const ScalarType dtype = actual.scalar_type();
  if (dtype != ScalarType::BFloat16 && dtype != ScalarType::Float) {
    std::cerr << stage << ": unsupported expected comparison dtype\n";
    return false;
  }
  const size_t esize = ElementBytes(dtype);
  const size_t count = actual.nbytes() / esize;
  if (count == 0 || expected.size() != count * esize) {
    std::cerr << stage << ": expected bin size " << expected.size() << " != " << count * esize << '\n';
    return false;
  }
  const auto *actual_bytes = static_cast<const uint8_t *>(actual.const_data_ptr());
  double dot = 0.0, norm_a = 0.0, norm_b = 0.0, sum_sq_diff = 0.0;
  float max_difference = 0.0F;
  size_t mismatch_count = 0, actual_argmax = 0, expected_argmax = 0;
  float actual_max = -INFINITY, expected_max = -INFINITY;
  for (size_t i = 0; i < count; ++i) {
    float a = 0.0F;
    float e = 0.0F;
    if (dtype == ScalarType::Float) {
      std::memcpy(&a, actual_bytes + i * sizeof(float), sizeof(float));
      std::memcpy(&e, expected.data() + i * sizeof(float), sizeof(float));
    } else {
      uint16_t actual_bits = 0, expected_bits = 0;
      std::memcpy(&actual_bits, actual_bytes + i * sizeof(uint16_t), sizeof(uint16_t));
      std::memcpy(&expected_bits, expected.data() + i * sizeof(uint16_t), sizeof(uint16_t));
      a = static_cast<float>(BFloat16(actual_bits, BFloat16::from_bits()));
      e = static_cast<float>(BFloat16(expected_bits, BFloat16::from_bits()));
    }
    if (!std::isfinite(a)) {
      std::cerr << stage << ": non-finite output at " << i << '\n';
      return false;
    }
    const float diff = std::abs(a - e);
    if (diff > 1.0e-2F + 1.0e-2F * std::abs(e)) {
      ++mismatch_count;
    }
    max_difference = std::max(max_difference, diff);
    sum_sq_diff += static_cast<double>(diff) * diff;
    if (a > actual_max) {
      actual_max = a;
      actual_argmax = i;
    }
    if (e > expected_max) {
      expected_max = e;
      expected_argmax = i;
    }
    dot += static_cast<double>(a) * e;
    norm_a += static_cast<double>(a) * a;
    norm_b += static_cast<double>(e) * e;
  }
  const double cosine = (norm_a > 0.0 && norm_b > 0.0) ? dot / (std::sqrt(norm_a) * std::sqrt(norm_b)) : 0.0;
  const double rel_l2 = (norm_b > 0.0) ? std::sqrt(sum_sq_diff / norm_b) : 0.0;
  std::cout << "MM_SESSION " << stage << " cosine=" << cosine << " rel_l2=" << rel_l2
            << " max_abs_diff=" << max_difference << " mismatch=" << mismatch_count << "/" << count
            << " actual_argmax=" << actual_argmax << " expected_argmax=" << expected_argmax << '\n';
  return cosine >= 0.99;
}

bool CheckExpected(const std::string &stage, const Tensor &actual, const std::string &expected_path,
                   const std::string &fallback_path = "") {
  std::vector<uint8_t> expected = ReadFile(expected_path);
  if (expected.empty() && !fallback_path.empty()) {
    expected = ReadFile(fallback_path);
  }
  return CompareExpected(stage, actual, expected);
}

Result<int64_t> ArgMaxLogits(const Tensor &logits) {
  const ScalarType dtype = logits.scalar_type();
  if (dtype != ScalarType::Float && dtype != ScalarType::BFloat16) {
    std::cerr << "unsupported logits dtype for argmax\n";
    return Error::InvalidProgram;
  }
  const size_t esize = ElementBytes(dtype);
  const size_t count = logits.nbytes() / esize;
  if (count == 0) {
    std::cerr << "empty logits tensor for argmax\n";
    return Error::InvalidProgram;
  }
  int64_t best = 0;
  float best_value = -INFINITY;
  if (dtype == ScalarType::Float) {
    const auto *values = logits.const_data_ptr<float>();
    for (size_t i = 0; i < count; ++i) {
      if (values[i] > best_value) {
        best_value = values[i];
        best = static_cast<int64_t>(i);
      }
    }
    return best;
  }
  const auto *values = logits.const_data_ptr<BFloat16>();
  for (size_t i = 0; i < count; ++i) {
    const float value = static_cast<float>(values[i]);
    if (value > best_value) {
      best_value = value;
      best = static_cast<int64_t>(i);
    }
  }
  return best;
}

void GetBlockedBytes(ScalarType dtype, uint8_t blocked[4], size_t *elem) {
  *elem = dtype == ScalarType::Float ? 4 : 2;
  std::memset(blocked, 0, 4);
  if (dtype == ScalarType::Float) {
    const float value = -std::numeric_limits<float>::max();
    std::memcpy(blocked, &value, sizeof(value));
  } else {
    blocked[0] = 0x7F;
    blocked[1] = 0xFF;
  }
}

void FillCausalMask(int64_t seq_len, int64_t kv_len, ScalarType dtype, std::vector<uint8_t> *mask) {
  uint8_t blocked[4];
  size_t elem = 2;
  GetBlockedBytes(dtype, blocked, &elem);
  mask->assign(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_len) * elem, 0);
  for (int64_t row = 0; row < seq_len; ++row) {
    for (int64_t col = row + 1; col < kv_len; ++col) {
      const size_t offset = (static_cast<size_t>(row) * static_cast<size_t>(kv_len) + static_cast<size_t>(col)) * elem;
      std::memcpy(mask->data() + offset, blocked, elem);
    }
  }
}

void FillGemmaMasks(int64_t seq_len, int64_t kv_len, int64_t window, ScalarType dtype, std::vector<uint8_t> *sliding,
                    std::vector<uint8_t> *full) {
  uint8_t blocked[4];
  size_t elem = 2;
  GetBlockedBytes(dtype, blocked, &elem);
  const size_t bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(kv_len) * elem;
  sliding->assign(bytes, 0);
  full->assign(bytes, 0);
  for (int64_t row = 0; row < seq_len; ++row) {
    for (int64_t col = 0; col < kv_len; ++col) {
      const size_t offset = (static_cast<size_t>(row) * static_cast<size_t>(kv_len) + static_cast<size_t>(col)) * elem;
      if (col > row) {
        std::memcpy(sliding->data() + offset, blocked, elem);
        std::memcpy(full->data() + offset, blocked, elem);
      } else if (window > 0 && col + window <= row) {
        std::memcpy(sliding->data() + offset, blocked, elem);
      }
    }
  }
}

void FillSegMask(const uint8_t *cu_data, size_t cu_bytes, int64_t p, ScalarType dtype, std::vector<uint8_t> *mask) {
  const size_t cu_len = cu_bytes / sizeof(int32_t);
  std::vector<int32_t> cu(cu_len, 0);
  if (cu_len > 0) {
    std::memcpy(cu.data(), cu_data, cu_len * sizeof(int32_t));
  }
  uint8_t blocked[4];
  size_t elem = 2;
  GetBlockedBytes(dtype, blocked, &elem);
  mask->assign(static_cast<size_t>(p) * static_cast<size_t>(p) * elem, 0);
  std::vector<int32_t> seg(static_cast<size_t>(p), 0);
  size_t b = 1;
  for (int64_t i = 0; i < p; ++i) {
    while (b < cu_len && cu[b] <= i) {
      ++b;
    }
    seg[static_cast<size_t>(i)] = static_cast<int32_t>(b) - 1;
  }
  uint8_t *m = mask->data();
  for (int64_t i = 0; i < p; ++i) {
    for (int64_t j = 0; j < p; ++j) {
      if (seg[static_cast<size_t>(i)] != seg[static_cast<size_t>(j)]) {
        const size_t offset = (static_cast<size_t>(i) * static_cast<size_t>(p) + static_cast<size_t>(j)) * elem;
        std::memcpy(m + offset, blocked, elem);
      }
    }
  }
}

// Single greedy decode step for both Gemma4 (2 inputs) and Qwen3.5 (3 inputs).
Result<int64_t> StepDecode(Module &decode_module, const std::string &method, int64_t token, int64_t cache_pos,
                           bool has_positions, int64_t rope_delta) {
  int64_t token_data = token;
  int64_t cp_data = cache_pos;
  int64_t pos3[3] = {cache_pos + rope_delta, cache_pos + rope_delta, cache_pos + rope_delta};
  auto token_t = from_blob(&token_data, {1, 1}, ScalarType::Long);
  auto cp_t = from_blob(&cp_data, {1}, ScalarType::Long);
  TensorPtr pos_t;
  std::vector<EValue> args;
  args.emplace_back(*token_t);
  args.emplace_back(*cp_t);
  if (has_positions) {
    pos_t = from_blob(pos3, {3, 1, 1}, ScalarType::Long);
    args.emplace_back(*pos_t);
  }
  auto out = ExecuteSingleTensor(decode_module, method, args);
  if (!out.ok()) {
    return out.error();
  }
  return ArgMaxLogits(*out);
}

bool RunBatchDecode(Module &decode_module, int64_t first_token, int64_t s_total, int64_t kv_capacity, int64_t max_steps,
                    const std::vector<int64_t> &eos_ids, bool has_positions, int64_t rope_delta, int64_t case_id) {
  const auto is_eos = [&eos_ids](int64_t tok) {
    return std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end();
  };
  std::vector<int64_t> tokens;
  const char *stopped = "max";
  if (is_eos(first_token)) {
    stopped = "eos";
  } else {
    tokens.push_back(first_token);
  }
  const int64_t max_decode = std::min(max_steps - 1, std::max<int64_t>(0, kv_capacity - s_total));
  for (int64_t step = 0; step < max_decode && !tokens.empty() && stopped[0] == 'm'; ++step) {
    auto next = StepDecode(decode_module, "mm_decode", tokens.back(), s_total + step, has_positions, rope_delta);
    if (!next.ok()) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=decode step=" << step << "\n";
      return false;
    }
    if (is_eos(*next)) {
      stopped = "eos";
      break;
    }
    tokens.push_back(*next);
  }
  std::cout << "MM_BATCH_TOKENS id=" << case_id << " stopped=" << stopped << " tokens=";
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (i != 0) {
      std::cout << ",";
    }
    std::cout << tokens[i];
  }
  std::cout << '\n' << std::flush;
  return true;
}

int RunDemoDecode(Module &decode_module, int64_t first_token, int64_t s_total, int64_t kv_capacity,
                  int64_t decode_steps, bool has_positions, int64_t rope_delta) {
  std::cout << "MM_DEMO_TOKEN k=0 token_id=" << first_token << '\n';
  if (decode_module.load_method("mm_decode") != Error::Ok) {
    return Fail("failed to load mm_decode");
  }
  const int64_t bounded_steps = std::min(decode_steps, std::max<int64_t>(0, kv_capacity - s_total));
  int64_t token = first_token;
  for (int64_t step = 0; step < bounded_steps; ++step) {
    auto next = StepDecode(decode_module, "mm_decode", token, s_total + step, has_positions, rope_delta);
    if (!next.ok()) {
      return Fail("mm_decode execution failed");
    }
    token = *next;
    std::cout << "MM_DEMO_TOKEN k=" << (step + 1) << " token_id=" << token << '\n';
  }
  std::cout << "MM_DEMO_DONE steps=" << (bounded_steps + 1) << '\n';
  return 0;
}

// Qwen3.5 single-image vision_encode (1-input fixed canvas or 5-input dynamic).
Result<Tensor> RunQwenSingleVision(Module &module, const std::string &dir, const std::string &prefix) {
  auto vision_meta = module.method_meta("vision_encode");
  if (!vision_meta.ok() || (vision_meta->num_inputs() != 1 && vision_meta->num_inputs() != 5) ||
      vision_meta->num_outputs() != 1) {
    std::cerr << "vision_encode must have 1 or 5 inputs and one output\n";
    return Error::InvalidProgram;
  }
  const bool dyn = vision_meta->num_inputs() == 5;
  auto in0 = vision_meta->input_tensor_meta(0);
  if (!in0.ok()) {
    return in0.error();
  }
  const size_t esize = ElementBytes(in0->scalar_type());
  if (esize == 0) {
    std::cerr << "unsupported vision input dtype\n";
    return Error::InvalidProgram;
  }
  std::vector<uint8_t> pixels = ReadFile(dir + "/" + prefix + "input.bin");
  if (module.load_method("vision_encode") != Error::Ok) {
    std::cerr << "failed to load vision_encode\n";
    return Error::InvalidProgram;
  }
  if (!dyn) {
    const auto info = ExtractStaticInfo(*in0);
    if (pixels.size() != info.bytes) {
      std::cerr << prefix << "input.bin size differs from static metadata\n";
      return Error::InvalidArgument;
    }
    auto pv = from_blob(pixels.data(), info.shape, info.dtype);
    return ExecuteSingleTensor(module, "vision_encode", {EValue(*pv)});
  }
  const size_t patch_bytes = 1536 * esize;
  if (pixels.empty() || pixels.size() % patch_bytes != 0) {
    std::cerr << prefix << "input.bin size not a multiple of patch_dim\n";
    return Error::InvalidArgument;
  }
  const int64_t p = static_cast<int64_t>(pixels.size() / patch_bytes);
  std::vector<uint8_t> ii_d = ReadFile(dir + "/" + prefix + "interp_indices.bin");
  std::vector<uint8_t> iw_d = ReadFile(dir + "/" + prefix + "interp_weights.bin");
  std::vector<uint8_t> pid_d = ReadFile(dir + "/" + prefix + "position_ids.bin");
  std::vector<uint8_t> cu_d = ReadFile(dir + "/" + prefix + "cu_seqlens.bin");
  if (ii_d.size() != static_cast<size_t>(p) * 4 * sizeof(int64_t) ||
      iw_d.size() != static_cast<size_t>(p) * 4 * sizeof(float) ||
      pid_d.size() != static_cast<size_t>(p) * 2 * sizeof(int64_t) || cu_d.size() != 2 * sizeof(int32_t)) {
    std::cerr << prefix << "dynamic vision metadata bin size mismatch\n";
    return Error::InvalidArgument;
  }
  auto pv = from_blob(pixels.data(), {static_cast<SizesType>(p), 1536}, in0->scalar_type());
  auto ii = from_blob(ii_d.data(), {static_cast<SizesType>(p), 4}, ScalarType::Long);
  auto iw = from_blob(iw_d.data(), {static_cast<SizesType>(p), 4}, ScalarType::Float);
  auto pid = from_blob(pid_d.data(), {static_cast<SizesType>(p), 2}, ScalarType::Long);
  auto cu = from_blob(cu_d.data(), {2}, ScalarType::Int);
  return ExecuteSingleTensor(module, "vision_encode",
                             {EValue(*pv), EValue(*ii), EValue(*iw), EValue(*pid), EValue(*cu)});
}

// Scatter dynamic-N prefill contract: (full_ids [1,S], pos [K], feats [K,H],
// positions, sliding_mask, full_mask). Distinguished from 6-input concat by
// rank(input 1) == 1.
struct ScatterPrefillInputs {
  std::vector<int64_t> full_ids;
  std::vector<int64_t> pos;
};

ScatterPrefillInputs BuildScatterPrefillInputs(const uint8_t *before, int64_t s1, const uint8_t *after, int64_t s2,
                                               int64_t k_img) {
  ScatterPrefillInputs out;
  out.full_ids.assign(static_cast<size_t>(s1 + k_img + s2), static_cast<int64_t>(0));
  if (s1 > 0) {
    std::memcpy(out.full_ids.data(), before, static_cast<size_t>(s1) * sizeof(int64_t));
  }
  if (s2 > 0) {
    std::memcpy(out.full_ids.data() + s1 + k_img, after, static_cast<size_t>(s2) * sizeof(int64_t));
  }
  out.pos.resize(static_cast<size_t>(k_img));
  std::iota(out.pos.begin(), out.pos.end(), s1);
  return out;
}

template <typename Meta>
bool PrefillIsScatter(const Meta &meta) {
  if (meta.num_inputs() != 6) {
    return false;
  }
  auto in1 = meta.input_tensor_meta(1);
  return in1.ok() && in1->sizes().size() == 1;
}

// Gemma4 single-image vision_encode (2-input fixed canvas or 3-input native).
Result<Tensor> RunGemma4SingleVision(Module &vision_module, const std::string &bins, bool *out_native) {
  auto vmeta = vision_module.method_meta("vision_encode");
  if (!vmeta.ok() || (vmeta->num_inputs() != 2 && vmeta->num_inputs() != 3) || vmeta->num_outputs() != 1) {
    std::cerr << "vision_encode must have two or three inputs and one output\n";
    return Error::InvalidProgram;
  }
  const bool native = vmeta->num_inputs() == 3;
  *out_native = native;
  auto m0 = vmeta->input_tensor_meta(0);
  auto m1 = vmeta->input_tensor_meta(1);
  if (!m0.ok() || !m1.ok()) {
    return !m0.ok() ? m0.error() : m1.error();
  }
  const auto info0 = ExtractStaticInfo(*m0);
  const auto info1 = ExtractStaticInfo(*m1);
  std::vector<uint8_t> px = ReadFile(bins + "/vision_pixel_values.bin");
  std::vector<uint8_t> pp = ReadFile(bins + "/vision_position_ids.bin");
  if (px.size() != info0.bytes || pp.size() != info1.bytes) {
    std::cerr << "vision bin size differs from static metadata\n";
    return Error::InvalidArgument;
  }
  std::vector<uint8_t> slot_data;
  TensorPtr slot_t;
  if (native) {
    slot_data = ReadFile(bins + "/vision_slot_indices.bin");
    if (slot_data.empty() || slot_data.size() % sizeof(int64_t) != 0) {
      std::cerr << "vision_slot_indices.bin missing or malformed\n";
      return Error::InvalidArgument;
    }
    slot_t =
        from_blob(slot_data.data(), {static_cast<SizesType>(slot_data.size() / sizeof(int64_t))}, ScalarType::Long);
  }
  auto px_t = from_blob(px.data(), info0.shape, info0.dtype);
  auto pp_t = from_blob(pp.data(), info1.shape, info1.dtype);
  if (vision_module.load_method("vision_encode") != Error::Ok) {
    std::cerr << "failed to load vision_encode\n";
    return Error::InvalidProgram;
  }
  std::vector<EValue> args{EValue(*px_t), EValue(*pp_t)};
  if (native) {
    args.emplace_back(*slot_t);
  }
  return ExecuteSingleTensor(vision_module, "vision_encode", args);
}

// Shared Gemma4 mm_prefill execution across scatter / native-concat / legacy-concat.
Result<Tensor> ExecuteGemma4Prefill(Module &prefill_module, bool prefill_scatter, bool prefill_native,
                                    bool direct_scatter_bins, std::vector<uint8_t> &before_data,
                                    std::vector<uint8_t> &after_data, int64_t s1, int64_t s2, int64_t s_total,
                                    int64_t k_img, int64_t kv_capacity, ScalarType mask_dtype,
                                    const Tensor &image_embeds, void *positions_ptr, std::vector<uint8_t> &sliding_data,
                                    std::vector<uint8_t> &mask_data) {
  auto pos_t = from_blob(positions_ptr, {1, static_cast<SizesType>(s_total)}, ScalarType::Long);
  auto sliding_t = from_blob(sliding_data.data(),
                             {1, 1, static_cast<SizesType>(s_total), static_cast<SizesType>(kv_capacity)}, mask_dtype);
  auto mask_t = from_blob(mask_data.data(),
                          {1, 1, static_cast<SizesType>(s_total), static_cast<SizesType>(kv_capacity)}, mask_dtype);
  TensorPtr before_t, after_t, image_ids_t, scatter_ids_t, scatter_pos_t;
  std::vector<int64_t> image_ids_data;
  ScatterPrefillInputs scatter_inputs;
  std::vector<EValue> args;
  if (prefill_scatter) {
    if (!direct_scatter_bins) {
      scatter_inputs = BuildScatterPrefillInputs(before_data.data(), s1, after_data.data(), s2, k_img);
    }
    void *ids_src = direct_scatter_bins ? static_cast<void *>(before_data.data()) : scatter_inputs.full_ids.data();
    void *pos_src = direct_scatter_bins ? static_cast<void *>(after_data.data()) : scatter_inputs.pos.data();
    scatter_ids_t = from_blob(ids_src, {1, static_cast<SizesType>(s_total)}, ScalarType::Long);
    scatter_pos_t = from_blob(pos_src, {static_cast<SizesType>(k_img)}, ScalarType::Long);
    args = {EValue(*scatter_ids_t), EValue(*scatter_pos_t), EValue(image_embeds),
            EValue(*pos_t),         EValue(*sliding_t),     EValue(*mask_t)};
  } else {
    before_t = from_blob(before_data.data(), {1, static_cast<SizesType>(s1)}, ScalarType::Long);
    after_t = from_blob(after_data.data(), {1, static_cast<SizesType>(s2)}, ScalarType::Long);
    args = {EValue(*before_t), EValue(image_embeds), EValue(*after_t),
            EValue(*pos_t),    EValue(*sliding_t),   EValue(*mask_t)};
    if (prefill_native) {
      image_ids_data.assign(static_cast<size_t>(k_img), 0);  // pad_token_id = 0
      image_ids_t = from_blob(image_ids_data.data(), {1, static_cast<SizesType>(k_img)}, ScalarType::Long);
      args.emplace_back(*image_ids_t);
    }
  }
  return ExecuteSingleTensor(prefill_module, "mm_prefill", args);
}

// ===========================================================================
// Mode: demo & default Qwen3.5 3-stage validation (vision -> prefill -> decode)
// ===========================================================================
int RunQwenSingle(bool is_demo, int argc, char **argv) {
  const int expected_argc = is_demo ? 9 : 6;
  if (argc != expected_argc) {
    std::cerr << "usage: " << argv[0]
              << (is_demo ? " demo MODEL.pte WEIGHTS.ptd WORKDIR DEVICE_ID NAMESPACE DECODE_STEPS ROPE_DELTA\n"
                          : " MODEL.pte WEIGHTS.ptd BINS_DIR DEVICE_ID STATE_NAMESPACE\n");
    return 2;
  }
  executorch::runtime::runtime_init();
  const int off = is_demo ? 1 : 0;
  int device_id = -1;
  int64_t decode_steps = 0, rope_delta = 0;
  if (!ParseInt(argv[4 + off], &device_id) ||
      (is_demo && (!ParseInt64(argv[7], &decode_steps) || !ParseInt64(argv[8], &rope_delta) || decode_steps < 0))) {
    return Fail("invalid numeric arguments");
  }
  AscendSession session;
  if (!session.Init(device_id, argv[5 + off])) {
    return 1;
  }
  auto module = session.LoadModule(argv[1 + off], argv[2 + off], "mm PTE");
  if (!module) {
    return 1;
  }
  const std::string dir = argv[3 + off];
  const std::string pfx = is_demo ? "demo_" : "prefill_";
  bool all_ok = true;

  auto vision_out = RunQwenSingleVision(*module, dir, is_demo ? "demo_vision_" : "vision_");
  if (!vision_out.ok() || vision_out->dim() != 2 || vision_out->size(0) <= 0) {
    return Fail("vision_encode execution failed", vision_out.ok() ? Error::InvalidProgram : vision_out.error());
  }
  const auto image_embeds = *vision_out;
  if (!is_demo) {
    all_ok = all_ok && CheckExpected("vision_encode", image_embeds, dir + "/vision_expected.bin");
  }
  const int64_t k_img = image_embeds.size(0);

  auto prefill_meta = module->method_meta("mm_prefill");
  if (!prefill_meta.ok() || prefill_meta->num_inputs() != 5 || prefill_meta->num_outputs() != 1) {
    return Fail("mm_prefill must have five inputs and one output");
  }
  std::vector<uint8_t> before_data = ReadFile(dir + "/" + pfx + "prompt_before.bin");
  std::vector<uint8_t> after_data = ReadFile(dir + "/" + pfx + "prompt_after.bin");
  std::vector<uint8_t> positions_data = ReadFile(dir + "/" + pfx + "positions.bin");
  std::vector<uint8_t> mask_data = ReadFile(dir + "/" + pfx + "full_mask.bin");
  if (before_data.empty() || after_data.empty() || positions_data.empty() || mask_data.empty() ||
      before_data.size() % sizeof(int64_t) != 0 || after_data.size() % sizeof(int64_t) != 0 ||
      positions_data.size() % (3 * sizeof(int64_t)) != 0) {
    return Fail("missing or malformed mm_prefill bins");
  }
  const int64_t s1 = static_cast<int64_t>(before_data.size() / sizeof(int64_t));
  const int64_t s2 = static_cast<int64_t>(after_data.size() / sizeof(int64_t));
  const int64_t s_total = static_cast<int64_t>(positions_data.size() / (3 * sizeof(int64_t)));
  if (s_total <= 0 || s_total != s1 + s2 + k_img) {
    std::cerr << "count consistency failed: s_total=" << s_total << " s1=" << s1 << " s2=" << s2 << " k_img=" << k_img
              << '\n';
    return 1;
  }
  auto mask_meta = prefill_meta->input_tensor_meta(4);
  if (!mask_meta.ok() || mask_meta->sizes().size() != 4) {
    return Fail("full_mask metadata must be rank 4");
  }
  const int64_t kv_capacity = mask_meta->sizes()[3];
  const ScalarType mask_dtype = mask_meta->scalar_type();
  if (s_total > kv_capacity || static_cast<int64_t>(mask_data.size()) !=
                                   s_total * kv_capacity * static_cast<int64_t>(ElementBytes(mask_dtype))) {
    return Fail(pfx + "full_mask.bin size inconsistent with s_total x kv capacity");
  }
  auto before_t = from_blob(before_data.data(), {1, static_cast<SizesType>(s1)}, ScalarType::Long);
  auto after_t = from_blob(after_data.data(), {1, static_cast<SizesType>(s2)}, ScalarType::Long);
  auto pos_t = from_blob(positions_data.data(), {3, 1, static_cast<SizesType>(s_total)}, ScalarType::Long);
  auto mask_t = from_blob(mask_data.data(),
                          {1, 1, static_cast<SizesType>(s_total), static_cast<SizesType>(kv_capacity)}, mask_dtype);
  if (module->load_method("mm_prefill") != Error::Ok) {
    return Fail("failed to load mm_prefill");
  }
  auto prefill_out =
      ExecuteSingleTensor(*module, "mm_prefill",
                          {EValue(*before_t), EValue(image_embeds), EValue(*after_t), EValue(*pos_t), EValue(*mask_t)});
  if (!prefill_out.ok()) {
    return Fail("mm_prefill execution failed", prefill_out.error());
  }
  if (is_demo) {
    auto tok = ArgMaxLogits(*prefill_out);
    if (!tok.ok()) {
      return Fail("prefill argmax failed", tok.error());
    }
    return RunDemoDecode(*module, *tok, s_total, kv_capacity, decode_steps, true, rope_delta);
  }
  all_ok = all_ok && CheckExpected("mm_prefill", *prefill_out, dir + "/prefill_expected.bin");

  auto decode_meta = module->method_meta("mm_decode");
  if (!decode_meta.ok() || decode_meta->num_inputs() != 3 || decode_meta->num_outputs() != 1) {
    return Fail("mm_decode must have three inputs and one output");
  }
  std::vector<uint8_t> decode_ids = ReadFile(dir + "/decode_input_ids.bin");
  std::vector<uint8_t> decode_cp = ReadFile(dir + "/decode_cache_position.bin");
  std::vector<uint8_t> decode_pos = ReadFile(dir + "/decode_positions.bin");
  if (decode_ids.size() != sizeof(int64_t) || decode_cp.size() != sizeof(int64_t) ||
      decode_pos.size() != 3 * sizeof(int64_t)) {
    return Fail("decode bins have unexpected sizes");
  }
  auto ids_t = from_blob(decode_ids.data(), {1, 1}, ScalarType::Long);
  auto cp_t = from_blob(decode_cp.data(), {1}, ScalarType::Long);
  auto dpos_t = from_blob(decode_pos.data(), {3, 1, 1}, ScalarType::Long);
  if (module->load_method("mm_decode") != Error::Ok) {
    return Fail("failed to load mm_decode");
  }
  auto decode_out = ExecuteSingleTensor(*module, "mm_decode", {EValue(*ids_t), EValue(*cp_t), EValue(*dpos_t)});
  if (!decode_out.ok()) {
    return Fail("mm_decode execution failed", decode_out.error());
  }
  all_ok = all_ok && CheckExpected("mm_decode", *decode_out, dir + "/decode_expected.bin");
  std::cout << (all_ok ? "MM_SESSION_OK" : "MM_SESSION_FAILED") << '\n';
  return all_ok ? 0 : 1;
}

// ===========================================================================
// Mode: batch (Qwen3.5 single-image static/dynamic + packed multi-image/video)
// ===========================================================================
int RunBatch(int argc, char **argv) {
  if (argc != 9) {
    std::cerr << "usage: " << argv[0] << " batch MODEL.pte WEIGHTS.ptd MANIFEST DEVICE_ID NAMESPACE MAX_STEPS EOS_ID\n";
    return 2;
  }
  executorch::runtime::runtime_init();
  int device_id = -1;
  int64_t max_steps = 0, eos_id = 0;
  if (!ParseInt(argv[5], &device_id) || !ParseInt64(argv[7], &max_steps) || !ParseInt64(argv[8], &eos_id) ||
      max_steps < 1) {
    return Fail("invalid batch arguments");
  }
  std::ifstream manifest(argv[4]);
  if (!manifest) {
    return Fail("failed to open batch manifest");
  }
  AscendSession session;
  if (!session.Init(device_id, argv[6])) {
    return 1;
  }
  auto module = session.LoadModule(argv[2], argv[3], "mm PTE");
  if (!module) {
    return 1;
  }
  auto vision_meta = module->method_meta("vision_encode");
  auto prefill_meta = module->method_meta("mm_prefill");
  if (!vision_meta.ok() || !prefill_meta.ok() || prefill_meta->num_inputs() != 5) {
    return Fail("method metadata mismatch");
  }
  const int64_t vision_arity = vision_meta->num_inputs();
  const bool multi_vision = vision_arity == 6;
  if (vision_arity != 1 && vision_arity != 5 && vision_arity != 6) {
    return Fail("unsupported vision_encode arity");
  }
  auto vision_in0 = vision_meta->input_tensor_meta(0);
  auto mask_meta = prefill_meta->input_tensor_meta(4);
  if (!vision_in0.ok() || !mask_meta.ok() || mask_meta->sizes().size() != 4) {
    return Fail("input metadata mismatch");
  }
  ScalarType seg_dtype = ScalarType::BFloat16;
  if (multi_vision) {
    auto seg_meta = vision_meta->input_tensor_meta(5);
    if (!seg_meta.ok()) {
      return Fail("seg_mask metadata mismatch");
    }
    seg_dtype = seg_meta->scalar_type();
  }
  const auto vision_info = ExtractStaticInfo(*vision_in0);
  const int64_t kv_capacity = mask_meta->sizes()[3];
  for (const char *const &method : {"vision_encode", "mm_prefill", "mm_decode"}) {
    if (module->load_method(method) != Error::Ok) {
      return Fail(std::string("failed to load method ") + method);
    }
  }

  std::vector<uint8_t> vision_data, before_data, after_data, positions_data, mask_data;
  std::vector<uint8_t> ii_data, iw_data, pid_data, cu_data, seg_data;
  std::string line;
  size_t done = 0;
  while (std::getline(manifest, line)) {
    if (line.empty()) {
      continue;
    }
    const auto toks = SplitWhitespace(line);
    if (toks.size() != 7 && toks.size() != 11) {
      return Fail("invalid manifest line: " + line);
    }
    const bool dyn_vision = toks.size() == 11;
    if (dyn_vision != (vision_arity != 1)) {
      return Fail("manifest width does not match vision_encode arity");
    }
    int64_t case_id = 0, s_total = 0, rope_delta = 0;
    if (!ParseInt64(toks[0].c_str(), &case_id) || !ParseInt64((dyn_vision ? toks[9] : toks[5]).c_str(), &s_total) ||
        !ParseInt64((dyn_vision ? toks[10] : toks[6]).c_str(), &rope_delta)) {
      return Fail("invalid integer in manifest line: " + line);
    }
    if (s_total <= 0 || s_total > kv_capacity) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=s_total_bounds s_total=" << s_total
                << " kv_capacity=" << kv_capacity << "\n";
      return 1;
    }
    vision_data = ReadFile(toks[1]);
    before_data = ReadFile(dyn_vision ? toks[6] : toks[2]);
    after_data = ReadFile(dyn_vision ? toks[7] : toks[3]);
    positions_data = ReadFile(dyn_vision ? toks[8] : toks[4]);
    const bool pos_ok = positions_data.size() == static_cast<size_t>(s_total) * 3 * sizeof(int64_t);
    const bool ids_ok = multi_vision ? (before_data.size() == static_cast<size_t>(s_total) * sizeof(int64_t) &&
                                        !after_data.empty() && after_data.size() % sizeof(int64_t) == 0)
                                     : (!before_data.empty() && before_data.size() % sizeof(int64_t) == 0 &&
                                        !after_data.empty() && after_data.size() % sizeof(int64_t) == 0);
    if (!pos_ok || !ids_ok) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=bin_sizes\n";
      return 1;
    }
    const int64_t s1 = multi_vision ? s_total : static_cast<int64_t>(before_data.size() / sizeof(int64_t));
    const int64_t s2 = multi_vision ? 0 : static_cast<int64_t>(after_data.size() / sizeof(int64_t));

    auto vision_res = [&]() -> Result<Tensor> {
      if (!dyn_vision) {
        if (vision_data.size() != vision_info.bytes) {
          std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=vision_size\n";
          return Error::InvalidArgument;
        }
        auto vt = from_blob(vision_data.data(), vision_info.shape, vision_info.dtype);
        auto out = ExecuteSingleTensor(*module, "vision_encode", {EValue(*vt)});
        if (!out.ok()) {
          std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=vision\n";
        }
        return out;
      }
      ii_data = ReadFile(toks[2]);
      iw_data = ReadFile(toks[3]);
      pid_data = ReadFile(toks[4]);
      cu_data = ReadFile(toks[5]);
      if (vision_data.empty() || vision_data.size() % (1536 * 2) != 0) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=vision_size\n";
        return Error::InvalidArgument;
      }
      const int64_t p = static_cast<int64_t>(vision_data.size() / (1536 * 2));
      const bool cu_ok = multi_vision ? (cu_data.size() >= 2 * sizeof(int32_t) && cu_data.size() % sizeof(int32_t) == 0)
                                      : cu_data.size() == 8;
      if (p <= 0 || ii_data.size() != static_cast<size_t>(p) * 4 * 8 ||
          iw_data.size() != static_cast<size_t>(p) * 4 * 4 || pid_data.size() != static_cast<size_t>(p) * 2 * 8 ||
          !cu_ok) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=metadata_sizes\n";
        return Error::InvalidArgument;
      }
      // fp32 chains consume the same bf16 pixel bins, upcast in place.
      std::vector<uint8_t> pixels_f32;
      TensorPtr pv;
      if (vision_info.dtype == ScalarType::Float) {
        pixels_f32.resize(static_cast<size_t>(p) * 1536 * sizeof(float));
        for (size_t i = 0; i < static_cast<size_t>(p) * 1536; ++i) {
          uint16_t raw16 = 0;
          std::memcpy(&raw16, vision_data.data() + i * sizeof(uint16_t), sizeof(uint16_t));
          const uint32_t bits = static_cast<uint32_t>(raw16) << 16;
          std::memcpy(pixels_f32.data() + i * sizeof(float), &bits, sizeof(bits));
        }
        pv = from_blob(pixels_f32.data(), {static_cast<SizesType>(p), 1536}, ScalarType::Float);
      } else {
        pv = from_blob(vision_data.data(), {static_cast<SizesType>(p), 1536}, ScalarType::BFloat16);
      }
      auto ii = from_blob(ii_data.data(), {static_cast<SizesType>(p), 4}, ScalarType::Long);
      auto iw = from_blob(iw_data.data(), {static_cast<SizesType>(p), 4}, ScalarType::Float);
      auto pid = from_blob(pid_data.data(), {static_cast<SizesType>(p), 2}, ScalarType::Long);
      auto cu = from_blob(cu_data.data(), {static_cast<SizesType>(cu_data.size() / sizeof(int32_t))}, ScalarType::Int);
      std::vector<EValue> args{EValue(*pv), EValue(*ii), EValue(*iw), EValue(*pid), EValue(*cu)};
      TensorPtr seg_t;
      if (multi_vision) {
        FillSegMask(cu_data.data(), cu_data.size(), p, seg_dtype, &seg_data);
        seg_t = from_blob(seg_data.data(), {static_cast<SizesType>(p), static_cast<SizesType>(p)}, seg_dtype);
        args.emplace_back(*seg_t);
      }
      auto out = ExecuteSingleTensor(*module, "vision_encode", args);
      if (!out.ok()) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=vision\n";
      }
      return out;
    }();
    if (!vision_res.ok()) {
      return 1;
    }
    const auto image_embeds = *vision_res;
    const int64_t k_img = image_embeds.dim() == 2 ? image_embeds.size(0) : 0;
    if (multi_vision) {
      if (static_cast<int64_t>(after_data.size() / sizeof(int64_t)) != k_img) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=count_consistency s_total=" << s_total
                  << " sigma_k=" << k_img << "\n";
        return 1;
      }
    } else if (s_total != s1 + s2 + k_img) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=count_consistency s_total=" << s_total << " s1=" << s1
                << " s2=" << s2 << " k=" << k_img << "\n";
      return 1;
    }
    FillCausalMask(s_total, kv_capacity, mask_meta->scalar_type(), &mask_data);
    auto pos_t = from_blob(positions_data.data(), {3, 1, static_cast<SizesType>(s_total)}, ScalarType::Long);
    auto mask_t =
        from_blob(mask_data.data(), {1, 1, static_cast<SizesType>(s_total), static_cast<SizesType>(kv_capacity)},
                  mask_meta->scalar_type());
    TensorPtr t0, t1;
    std::vector<EValue> prefill_args;
    if (multi_vision) {
      t0 = from_blob(before_data.data(), {1, static_cast<SizesType>(s_total)}, ScalarType::Long);
      t1 = from_blob(after_data.data(), {static_cast<SizesType>(k_img)}, ScalarType::Long);
      prefill_args = {EValue(*t0), EValue(*t1), EValue(image_embeds), EValue(*pos_t), EValue(*mask_t)};
    } else {
      t0 = from_blob(before_data.data(), {1, static_cast<SizesType>(s1)}, ScalarType::Long);
      t1 = from_blob(after_data.data(), {1, static_cast<SizesType>(s2)}, ScalarType::Long);
      prefill_args = {EValue(*t0), EValue(image_embeds), EValue(*t1), EValue(*pos_t), EValue(*mask_t)};
    }
    auto prefill_out = ExecuteSingleTensor(*module, "mm_prefill", prefill_args);
    if (!prefill_out.ok()) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=prefill\n";
      return 1;
    }
    auto first_tok = ArgMaxLogits(*prefill_out);
    if (!first_tok.ok()) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=prefill_argmax\n";
      return 1;
    }
    if (!RunBatchDecode(*module, *first_tok, s_total, kv_capacity, max_steps, {eos_id}, true, rope_delta, case_id)) {
      return 1;
    }
    ++done;
  }
  std::cout << "MM_BATCH_DONE cases=" << done << '\n';
  return 0;
}

// ===========================================================================
// Mode: vdyn (standalone dynamic-vision benchmark & parity probe)
// ===========================================================================
int RunVDyn(int argc, char **argv) {
  if (argc < 7 || argc > 8) {
    std::cerr << "usage: " << argv[0] << " vdyn MODEL.pte WEIGHTS.ptd GRID_DIR DEVICE_ID NAMESPACE [REPEATS]\n";
    return 2;
  }
  executorch::runtime::runtime_init();
  int device_id = -1, repeats = 1;
  if (!ParseInt(argv[5], &device_id) || (argc == 8 && !ParseInt(argv[7], &repeats)) || repeats < 1) {
    return Fail("invalid vdyn arguments");
  }
  AscendSession session;
  if (!session.Init(device_id, argv[6])) {
    return 1;
  }
  auto module = session.LoadModule(argv[2], argv[3], "PTE");
  if (!module) {
    return 1;
  }
  const char *method_name = module->method_meta("vision_encode").ok() ? "vision_encode" : "forward";
  auto meta = module->method_meta(method_name);
  if (!meta.ok() || meta->num_inputs() != 5 || meta->num_outputs() != 1) {
    return Fail("vdyn method must have five inputs and one output");
  }
  auto in0 = meta->input_tensor_meta(0);
  if (!in0.ok() || ElementBytes(in0->scalar_type()) == 0) {
    return Fail("vdyn input metadata mismatch");
  }
  const size_t esize = ElementBytes(in0->scalar_type());
  const std::string dir = argv[4];
  std::vector<uint8_t> input = ReadFile(dir + "/input.bin");
  std::vector<uint8_t> indices = ReadFile(dir + "/interp_indices.bin");
  std::vector<uint8_t> weights = ReadFile(dir + "/interp_weights.bin");
  std::vector<uint8_t> positions = ReadFile(dir + "/position_ids.bin");
  std::vector<uint8_t> cu = ReadFile(dir + "/cu_seqlens.bin");
  constexpr int64_t kPatchDim = 1536;
  if (input.empty() || input.size() % (static_cast<size_t>(kPatchDim) * esize) != 0) {
    return Fail("input.bin size not a multiple of patch_dim");
  }
  const int64_t p = static_cast<int64_t>(input.size() / (static_cast<size_t>(kPatchDim) * esize));
  if (indices.size() != static_cast<size_t>(p) * 4 * 8 || weights.size() != static_cast<size_t>(p) * 4 * 4 ||
      positions.size() != static_cast<size_t>(p) * 2 * 8 || cu.size() != 8) {
    return Fail("metadata bin sizes inconsistent with P");
  }
  auto in_t =
      from_blob(input.data(), {static_cast<SizesType>(p), static_cast<SizesType>(kPatchDim)}, in0->scalar_type());
  auto ii_t = from_blob(indices.data(), {static_cast<SizesType>(p), 4}, ScalarType::Long);
  auto iw_t = from_blob(weights.data(), {static_cast<SizesType>(p), 4}, ScalarType::Float);
  auto pid_t = from_blob(positions.data(), {static_cast<SizesType>(p), 2}, ScalarType::Long);
  auto cu_t = from_blob(cu.data(), {2}, ScalarType::Int);
  if (module->load_method(method_name) != Error::Ok) {
    return Fail(std::string("failed to load ") + method_name);
  }
  std::vector<EValue> args{EValue(*in_t), EValue(*ii_t), EValue(*iw_t), EValue(*pid_t), EValue(*cu_t)};
  double total_ms = 0.0;
  std::vector<EValue> outputs;
  for (int iter = 0; iter < repeats + 1; ++iter) {
    const auto t0 = std::chrono::steady_clock::now();
    auto res = module->execute(method_name, args);
    const auto t1 = std::chrono::steady_clock::now();
    if (!res.ok() || res->size() != 1 || !res->front().isTensor()) {
      return Fail("vdyn execution failed");
    }
    if (iter > 0) {
      total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    outputs = std::move(*res);
  }
  const auto &output = outputs.front().toTensor();
  std::cout << "VDYN P=" << p << " K=" << (p / 4) << " out_shape=[";
  for (size_t i = 0; i < output.sizes().size(); ++i) {
    std::cout << (i ? "," : "") << output.sizes()[i];
  }
  std::cout << "] exec_avg_ms=" << (total_ms / repeats) << " repeats=" << repeats;
  std::vector<uint8_t> expected = ReadFile(dir + "/expected.bin");
  if (!expected.empty()) {
    const ScalarType odtype = output.scalar_type();
    const size_t oesize = ElementBytes(odtype);
    const size_t count = oesize ? output.nbytes() / oesize : 0;
    if ((odtype != ScalarType::BFloat16 && odtype != ScalarType::Float) || expected.size() != count * oesize) {
      std::cout << " EXPECTED_SIZE_MISMATCH\n";
      return 1;
    }
    const auto *actual_bytes = static_cast<const uint8_t *>(output.const_data_ptr());
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    float max_diff = 0.0F;
    for (size_t i = 0; i < count; ++i) {
      float a = 0.0F, e = 0.0F;
      if (odtype == ScalarType::Float) {
        std::memcpy(&a, actual_bytes + i * sizeof(float), sizeof(float));
        std::memcpy(&e, expected.data() + i * sizeof(float), sizeof(float));
      } else {
        uint16_t ab = 0, eb = 0;
        std::memcpy(&ab, actual_bytes + i * sizeof(uint16_t), sizeof(uint16_t));
        std::memcpy(&eb, expected.data() + i * sizeof(uint16_t), sizeof(uint16_t));
        a = static_cast<float>(BFloat16(ab, BFloat16::from_bits()));
        e = static_cast<float>(BFloat16(eb, BFloat16::from_bits()));
      }
      if (!std::isfinite(a)) {
        std::cout << " NON_FINITE at " << i << "\n";
        return 1;
      }
      max_diff = std::max(max_diff, std::abs(a - e));
      dot += static_cast<double>(a) * e;
      norm_a += static_cast<double>(a) * a;
      norm_b += static_cast<double>(e) * e;
    }
    const double cosine = (norm_a > 0.0 && norm_b > 0.0) ? dot / (std::sqrt(norm_a) * std::sqrt(norm_b)) : 0.0;
    std::cout << " cosine=" << cosine << " max_abs_diff=" << max_diff;
  }
  std::cout << '\n';
  return 0;
}

// ===========================================================================
// Mode: gemma4 (validate) & gemma4demo (single-case greedy decode)
// ===========================================================================
int RunGemma4Single(bool is_demo, int argc, char **argv) {
  const bool joint = is_demo ? (argc == 8) : (argc == 7);
  const int split_argc = is_demo ? 12 : 11;
  if (!joint && argc != split_argc) {
    const char *mode = is_demo ? "gemma4demo" : "gemma4";
    const char *tail = is_demo ? " DECODE_STEPS" : "";
    std::cerr << "usage: " << argv[0] << " " << mode
              << " VISION_PTE VISION_PTD PREFILL_PTE PREFILL_PTD DECODE_PTE DECODE_PTD BINS_DIR DEVICE_ID "
                 "STATE_NAMESPACE"
              << tail << "\n   or: " << argv[0] << " " << mode
              << " MODEL.pte MODEL.ptd BINS_DIR DEVICE_ID STATE_NAMESPACE" << tail << "   (joint single-PTE form)\n";
    return 2;
  }
  executorch::runtime::runtime_init();
  const int arg_base = joint ? 4 : 8;
  int device_id = -1;
  int64_t decode_steps = 0;
  if (!ParseInt(argv[arg_base + 1], &device_id) ||
      (is_demo && (!ParseInt64(argv[arg_base + 3], &decode_steps) || decode_steps < 0))) {
    return Fail("invalid numeric arguments");
  }
  AscendSession session;
  if (!session.Init(device_id, argv[arg_base + 2])) {
    return 1;
  }
  Gemma4Modules mods;
  if (!mods.Load(session, joint, argv)) {
    return 1;
  }
  const std::string bins = argv[arg_base];
  bool all_ok = true;

  bool vision_native = false;
  auto vision_out = RunGemma4SingleVision(*mods.vision, bins, &vision_native);
  if (!vision_out.ok() || vision_out->dim() != 2) {
    return Fail("vision_encode execution failed", vision_out.ok() ? Error::InvalidProgram : vision_out.error());
  }
  const auto image_embeds = *vision_out;
  if (!is_demo) {
    all_ok = all_ok && CheckExpected("vision_encode", image_embeds, bins + "/vision_expected.bin");
  }
  const int64_t k_img = image_embeds.size(0);

  auto prefill_meta = mods.prefill->method_meta("mm_prefill");
  if (!prefill_meta.ok() || (prefill_meta->num_inputs() != 6 && prefill_meta->num_inputs() != 7) ||
      prefill_meta->num_outputs() != 1) {
    return Fail("mm_prefill must have six or seven inputs and one output");
  }
  const bool prefill_native = prefill_meta->num_inputs() == 7;
  const bool prefill_scatter = PrefillIsScatter(*prefill_meta);
  if (!prefill_scatter && prefill_native != vision_native) {
    return Fail("vision/prefill contract mismatch");
  }
  std::vector<uint8_t> before_data = ReadFile(bins + "/prefill_prompt_before.bin");
  std::vector<uint8_t> after_data = ReadFile(bins + "/prefill_prompt_after.bin");
  std::vector<uint8_t> positions_data = ReadFile(bins + "/prefill_positions.bin");
  std::vector<uint8_t> sliding_data = ReadFile(bins + "/prefill_sliding_mask.bin");
  std::vector<uint8_t> mask_data = ReadFile(bins + "/prefill_full_mask.bin");
  if (before_data.empty() || after_data.empty() || positions_data.empty() || sliding_data.empty() ||
      mask_data.empty() || before_data.size() % sizeof(int64_t) != 0 || after_data.size() % sizeof(int64_t) != 0 ||
      positions_data.size() % sizeof(int64_t) != 0) {
    return Fail("missing or malformed mm_prefill bins");
  }
  const int64_t s1 = static_cast<int64_t>(before_data.size() / sizeof(int64_t));
  const int64_t s2 = static_cast<int64_t>(after_data.size() / sizeof(int64_t));
  const int64_t s_total = static_cast<int64_t>(positions_data.size() / sizeof(int64_t));
  if (s_total <= 0 || s_total != s1 + s2 + k_img) {
    std::cerr << "count consistency failed: s_total=" << s_total << " s1=" << s1 << " s2=" << s2 << " k_img=" << k_img
              << '\n';
    return 1;
  }
  auto mask_meta = prefill_meta->input_tensor_meta(5);
  if (!mask_meta.ok() || mask_meta->sizes().size() != 4) {
    return Fail("full_mask metadata must be rank 4");
  }
  const int64_t kv_capacity = mask_meta->sizes()[3];
  const ScalarType mask_dtype = mask_meta->scalar_type();
  const int64_t expected_mask_bytes = s_total * kv_capacity * static_cast<int64_t>(ElementBytes(mask_dtype));
  if (s_total > kv_capacity || static_cast<int64_t>(mask_data.size()) != expected_mask_bytes ||
      static_cast<int64_t>(sliding_data.size()) != expected_mask_bytes) {
    return Fail("mask bins inconsistent with s_total x kv capacity");
  }
  if (mods.prefill->load_method("mm_prefill") != Error::Ok) {
    return Fail("failed to load mm_prefill");
  }
  auto prefill_out = ExecuteGemma4Prefill(*mods.prefill, prefill_scatter, prefill_native, false, before_data,
                                          after_data, s1, s2, s_total, k_img, kv_capacity, mask_dtype, image_embeds,
                                          positions_data.data(), sliding_data, mask_data);
  if (!prefill_out.ok()) {
    return Fail("mm_prefill execution failed", prefill_out.error());
  }
  if (is_demo) {
    auto tok = ArgMaxLogits(*prefill_out);
    if (!tok.ok()) {
      return Fail("prefill argmax failed", tok.error());
    }
    return RunDemoDecode(*mods.decode, *tok, s_total, kv_capacity, decode_steps, false, 0);
  }
  all_ok = all_ok &&
           CheckExpected("mm_prefill", *prefill_out,
                         prefill_scatter ? (bins + "/prefill_scatter_expected.bin") : (bins + "/prefill_expected.bin"),
                         bins + "/prefill_expected.bin");

  auto decode_meta = mods.decode->method_meta("mm_decode");
  if (!decode_meta.ok() || decode_meta->num_inputs() != 2 || decode_meta->num_outputs() != 1) {
    return Fail("mm_decode must have two inputs and one output");
  }
  std::vector<uint8_t> decode_ids = ReadFile(bins + "/decode_input_ids.bin");
  std::vector<uint8_t> decode_cp = ReadFile(bins + "/decode_cache_position.bin");
  if (decode_ids.size() != sizeof(int64_t) || decode_cp.size() != sizeof(int64_t)) {
    return Fail("decode bins have unexpected sizes");
  }
  auto ids_t = from_blob(decode_ids.data(), {1, 1}, ScalarType::Long);
  auto cp_t = from_blob(decode_cp.data(), {1}, ScalarType::Long);
  if (mods.decode->load_method("mm_decode") != Error::Ok) {
    return Fail("failed to load mm_decode");
  }
  auto decode_out = ExecuteSingleTensor(*mods.decode, "mm_decode", {EValue(*ids_t), EValue(*cp_t)});
  if (!decode_out.ok()) {
    return Fail("mm_decode execution failed", decode_out.error());
  }
  all_ok = all_ok && CheckExpected("mm_decode", *decode_out, bins + "/decode_expected.bin");
  std::cout << (all_ok ? "MM_SESSION_OK" : "MM_SESSION_FAILED") << '\n';
  return all_ok ? 0 : 1;
}

// ===========================================================================
// Mode: gemma4batch (single-image / audio multi-window / multi-image & video)
// ===========================================================================
int RunGemma4Batch(int argc, char **argv) {
  const bool joint = (argc == 10);
  if (!joint && argc != 14) {
    std::cerr
        << "usage: " << argv[0]
        << " gemma4batch VIS_PTE VIS_PTD PRE_PTE PRE_PTD DEC_PTE DEC_PTD MANIFEST DEVICE_ID NAMESPACE MAX_STEPS "
           "EOS_IDS WINDOW\n"
        << "   or: " << argv[0]
        << " gemma4batch MODEL.pte MODEL.ptd MANIFEST DEVICE_ID NAMESPACE MAX_STEPS EOS_IDS WINDOW   (joint form)\n";
    return 2;
  }
  executorch::runtime::runtime_init();
  const int arg_base = joint ? 4 : 8;
  int device_id = -1;
  int64_t max_steps = 0, window = 0;
  if (!ParseInt(argv[arg_base + 1], &device_id) || !ParseInt64(argv[arg_base + 3], &max_steps) ||
      !ParseInt64(argv[arg_base + 5], &window) || max_steps < 1) {
    return Fail("invalid gemma4batch arguments");
  }
  std::vector<int64_t> eos_ids;
  for (const auto &tok : SplitCsv(argv[arg_base + 4])) {
    int64_t eid = 0;
    if (!ParseInt64(tok.c_str(), &eid)) {
      return Fail("invalid eos id: " + tok);
    }
    eos_ids.push_back(eid);
  }
  if (eos_ids.empty()) {
    return Fail("invalid gemma4batch arguments");
  }
  std::ifstream manifest(argv[arg_base]);
  if (!manifest) {
    return Fail("failed to open batch manifest");
  }
  AscendSession session;
  if (!session.Init(device_id, argv[arg_base + 2])) {
    return 1;
  }
  Gemma4Modules mods;
  if (!mods.Load(session, joint, argv)) {
    return 1;
  }
  auto vision_meta = mods.vision->method_meta("vision_encode");
  auto prefill_meta = mods.prefill->method_meta("mm_prefill");
  if (!vision_meta.ok() || (vision_meta->num_inputs() != 2 && vision_meta->num_inputs() != 3) || !prefill_meta.ok() ||
      (prefill_meta->num_inputs() != 6 && prefill_meta->num_inputs() != 7)) {
    return Fail("method metadata mismatch");
  }
  const bool vision_native = vision_meta->num_inputs() == 3;
  const bool prefill_native = prefill_meta->num_inputs() == 7;
  const bool prefill_scatter = PrefillIsScatter(*prefill_meta);
  if (!prefill_scatter && vision_native != prefill_native) {
    return Fail("vision/prefill contract mismatch");
  }
  auto pixels_meta = vision_meta->input_tensor_meta(0);
  auto patch_pos_meta = vision_meta->input_tensor_meta(1);
  auto mask_meta = prefill_meta->input_tensor_meta(5);
  if (!pixels_meta.ok() || !patch_pos_meta.ok() || !mask_meta.ok() || mask_meta->sizes().size() != 4) {
    return Fail("input metadata mismatch");
  }
  const auto px_info = ExtractStaticInfo(*pixels_meta);
  const auto pp_info = ExtractStaticInfo(*patch_pos_meta);
  const int64_t kv_capacity = mask_meta->sizes()[3];
  if (mods.vision->load_method("vision_encode") != Error::Ok || mods.prefill->load_method("mm_prefill") != Error::Ok ||
      mods.decode->load_method("mm_decode") != Error::Ok) {
    return Fail("failed to load methods");
  }
  auto audio_meta = mods.vision->method_meta("audio_encode");
  const bool audio_capable = audio_meta.ok() && audio_meta->num_inputs() == 3;
  if (audio_capable && mods.vision->load_method("audio_encode") != Error::Ok) {
    return Fail("failed to load audio_encode");
  }

  std::vector<uint8_t> pixels_data, patch_pos_data, before_data, after_data, sliding_data, mask_data;
  std::vector<int64_t> positions_data;
  std::string line;
  size_t done = 0;
  auto parse_positive_int = [](const std::string &s, int64_t *out) -> bool {
    int64_t val = 0;
    if (ParseInt64(s.c_str(), &val) && val >= 1) {
      *out = val;
      return true;
    }
    return false;
  };

  while (std::getline(manifest, line)) {
    if (line.empty()) {
      continue;
    }
    const auto toks = SplitWhitespace(line);
    int64_t n_windows = 0, n_images = 0;
    const bool audio_line = audio_capable && toks.size() == 6 && parse_positive_int(toks[2], &n_windows);
    const bool multi_line = !audio_line && toks.size() == 7 && vision_native && parse_positive_int(toks[2], &n_images);
    const bool native_line = !audio_line && !multi_line && toks.size() == 7;
    if (toks.size() != 6 && !native_line && !multi_line) {
      return Fail("invalid manifest line: " + line);
    }
    if (!audio_line && !multi_line && native_line != vision_native) {
      return Fail("manifest width does not match the vision contract");
    }
    if (multi_line && !prefill_scatter) {
      return Fail("multi-image manifest requires the scatter prefill contract");
    }
    int64_t case_id = 0, s_total = 0;
    if (!ParseInt64(toks[0].c_str(), &case_id) ||
        !ParseInt64(((native_line || multi_line) ? toks[6] : toks[5]).c_str(), &s_total)) {
      return Fail("invalid integer in manifest line: " + line);
    }
    if (s_total <= 0 || s_total > kv_capacity) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=s_total_bounds s_total=" << s_total
                << " kv_capacity=" << kv_capacity << "\n";
      return 1;
    }
    std::vector<uint8_t> slot_data;
    if (audio_line || multi_line) {
      before_data = ReadFile(toks[3]);
      after_data = ReadFile(toks[4]);
      if (multi_line && (before_data.size() != static_cast<size_t>(s_total) * sizeof(int64_t) || after_data.empty() ||
                         after_data.size() % sizeof(int64_t) != 0)) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=bin_sizes\n";
        return 1;
      }
    } else {
      pixels_data = ReadFile(toks[1]);
      patch_pos_data = ReadFile(toks[2]);
      if (native_line) {
        slot_data = ReadFile(toks[3]);
        if (slot_data.empty() || slot_data.size() % sizeof(int64_t) != 0) {
          std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=slot_bin\n";
          return 1;
        }
        before_data = ReadFile(toks[4]);
        after_data = ReadFile(toks[5]);
      } else {
        before_data = ReadFile(toks[3]);
        after_data = ReadFile(toks[4]);
      }
      if (pixels_data.size() != px_info.bytes || patch_pos_data.size() != pp_info.bytes) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=bin_sizes\n";
        return 1;
      }
    }
    if (before_data.empty() || before_data.size() % sizeof(int64_t) != 0 || after_data.empty() ||
        after_data.size() % sizeof(int64_t) != 0) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=bin_sizes\n";
      return 1;
    }
    const int64_t s1 = static_cast<int64_t>(before_data.size() / sizeof(int64_t));
    const int64_t s2 = static_cast<int64_t>(after_data.size() / sizeof(int64_t));

    // Host-concatenated feature buffer & TensorPtr live at loop scope so they
    // outlive mm_prefill's execute().
    std::vector<uint8_t> concat_feats_data;
    TensorPtr concat_feats_tensor;
    auto embeds_res = [&]() -> Result<Tensor> {
      if (audio_line) {
        int64_t k_total = 0, hidden = 1536;
        ScalarType audio_dtype = ScalarType::BFloat16;
        for (int64_t w = 0; w < n_windows; ++w) {
          const std::string pfx = toks[1] + "/w" + std::to_string(w) + "_";
          std::vector<uint8_t> feats = ReadFile(pfx + "features.bin");
          std::vector<uint8_t> amask = ReadFile(pfx + "mask.bin");
          std::vector<uint8_t> slots = ReadFile(pfx + "slots.bin");
          if (feats.size() != 750 * 128 * sizeof(float) || amask.size() != 750 || slots.empty() ||
              slots.size() % sizeof(int64_t) != 0) {
            std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=audio_bins w=" << w << "\n";
            return Error::InvalidArgument;
          }
          const int64_t k_w = static_cast<int64_t>(slots.size() / sizeof(int64_t));
          // GE size-1 specialization guard: duplicate lone slot ([0,0]), keep row 0.
          std::vector<uint8_t> slots_eff = slots;
          int64_t k_eff = k_w;
          if (k_w == 1) {
            slots_eff.insert(slots_eff.end(), slots.begin(), slots.end());
            k_eff = 2;
          }
          auto ft = from_blob(feats.data(), {1, 750, 128}, ScalarType::Float);
          auto mt = from_blob(amask.data(), {1, 750}, ScalarType::Bool);
          auto st = from_blob(slots_eff.data(), {static_cast<SizesType>(k_eff)}, ScalarType::Long);
          auto out = ExecuteSingleTensor(*mods.vision, "audio_encode", {EValue(*ft), EValue(*mt), EValue(*st)});
          if (!out.ok() || out->dim() != 2 || out->size(0) != k_eff) {
            std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=audio w=" << w << "\n";
            return out.ok() ? Error::InvalidProgram : out.error();
          }
          hidden = out->size(1);
          audio_dtype = out->scalar_type();
          const size_t row_bytes = out->nbytes() / static_cast<size_t>(k_eff);
          const auto *src = out->const_data_ptr<uint8_t>();
          concat_feats_data.insert(concat_feats_data.end(), src, src + row_bytes * static_cast<size_t>(k_w));
          k_total += k_w;
        }
        concat_feats_tensor = from_blob(concat_feats_data.data(),
                                        {static_cast<SizesType>(k_total), static_cast<SizesType>(hidden)}, audio_dtype);
        return *concat_feats_tensor;
      }
      if (multi_line) {
        int64_t hidden = 1536, rows = 0;
        ScalarType feats_dtype = ScalarType::BFloat16;
        for (int64_t j = 0; j < n_images; ++j) {
          const std::string pfx = toks[1] + "/img" + std::to_string(j) + "_";
          std::vector<uint8_t> px = ReadFile(pfx + "pixels.bin");
          std::vector<uint8_t> pp = ReadFile(pfx + "posids.bin");
          std::vector<uint8_t> sl = ReadFile(pfx + "slots.bin");
          if (px.size() != px_info.bytes || pp.size() != pp_info.bytes || sl.empty() ||
              sl.size() % sizeof(int64_t) != 0) {
            std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=img_bins img=" << j << "\n";
            return Error::InvalidArgument;
          }
          const int64_t k_j = static_cast<int64_t>(sl.size() / sizeof(int64_t));
          auto px_t = from_blob(px.data(), px_info.shape, px_info.dtype);
          auto pp_t = from_blob(pp.data(), pp_info.shape, pp_info.dtype);
          auto sl_t = from_blob(sl.data(), {static_cast<SizesType>(k_j)}, ScalarType::Long);
          auto out = ExecuteSingleTensor(*mods.vision, "vision_encode", {EValue(*px_t), EValue(*pp_t), EValue(*sl_t)});
          if (!out.ok() || out->dim() != 2 || out->size(0) != k_j) {
            std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=vision img=" << j << "\n";
            return out.ok() ? Error::InvalidProgram : out.error();
          }
          hidden = out->size(1);
          feats_dtype = out->scalar_type();
          const auto *src = out->const_data_ptr<uint8_t>();
          concat_feats_data.insert(concat_feats_data.end(), src, src + out->nbytes());
          rows += k_j;
        }
        concat_feats_tensor = from_blob(concat_feats_data.data(),
                                        {static_cast<SizesType>(rows), static_cast<SizesType>(hidden)}, feats_dtype);
        return *concat_feats_tensor;
      }
      auto px_t = from_blob(pixels_data.data(), px_info.shape, px_info.dtype);
      auto pp_t = from_blob(patch_pos_data.data(), pp_info.shape, pp_info.dtype);
      TensorPtr sl_t;
      std::vector<EValue> args{EValue(*px_t), EValue(*pp_t)};
      if (native_line) {
        sl_t =
            from_blob(slot_data.data(), {static_cast<SizesType>(slot_data.size() / sizeof(int64_t))}, ScalarType::Long);
        args.emplace_back(*sl_t);
      }
      auto out = ExecuteSingleTensor(*mods.vision, "vision_encode", args);
      if (!out.ok()) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=vision\n";
      }
      return out;
    }();
    if (!embeds_res.ok()) {
      return 1;
    }
    const auto image_embeds = *embeds_res;
    const int64_t k_img = image_embeds.dim() == 2 ? image_embeds.size(0) : 0;
    if (multi_line) {
      if (s1 != s_total || s2 != k_img) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=count_consistency s_total=" << s_total
                  << " full_ids=" << s1 << " pos=" << s2 << " k=" << k_img << "\n";
        return 1;
      }
    } else if (s_total != s1 + s2 + k_img) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=count_consistency s_total=" << s_total << " s1=" << s1
                << " s2=" << s2 << " k=" << k_img << "\n";
      return 1;
    }
    if (multi_line) {
      // A multi-image line carries the host-built positions in its last path field.
      const std::vector<uint8_t> stored_positions = ReadFile(toks[5]);
      if (stored_positions.size() != static_cast<size_t>(s_total) * sizeof(int64_t)) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=positions_bin\n";
        return 1;
      }
      positions_data.resize(static_cast<size_t>(s_total));
      std::memcpy(positions_data.data(), stored_positions.data(), stored_positions.size());
      if (std::any_of(positions_data.begin(), positions_data.end(),
                      [&](int64_t position) { return position < 0 || position >= kv_capacity; })) {
        std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=positions_range\n";
        return 1;
      }
    } else {
      positions_data.resize(static_cast<size_t>(s_total));
      std::iota(positions_data.begin(), positions_data.end(), static_cast<int64_t>(0));
    }
    FillGemmaMasks(s_total, kv_capacity, window, mask_meta->scalar_type(), &sliding_data, &mask_data);
    auto prefill_out = ExecuteGemma4Prefill(*mods.prefill, prefill_scatter, prefill_native, multi_line, before_data,
                                            after_data, s1, s2, s_total, k_img, kv_capacity, mask_meta->scalar_type(),
                                            image_embeds, positions_data.data(), sliding_data, mask_data);
    if (!prefill_out.ok()) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=prefill\n";
      return 1;
    }
    auto first_tok = ArgMaxLogits(*prefill_out);
    if (!first_tok.ok()) {
      std::cerr << "MM_BATCH_ERROR id=" << case_id << " reason=prefill_argmax\n";
      return 1;
    }
    if (!RunBatchDecode(*mods.decode, *first_tok, s_total, kv_capacity, max_steps, eos_ids, false, 0, case_id)) {
      return 1;
    }
    ++done;
  }
  std::cout << "MM_BATCH_DONE cases=" << done << '\n';
  return 0;
}

// ===========================================================================
// Mode: replay (generic spec-file-driven runner)
// ===========================================================================
struct ReplayInput {
  bool from_tag = false;
  std::string tag, path;
  ScalarType dtype = ScalarType::Float;
  std::vector<SizesType> shape;
};
struct ReplayStep {
  std::string module_tag, method, expect_path, tagout, saveout;
  std::vector<ReplayInput> inputs;
  bool want_argmax = false;
};
struct ReplayLoop {
  std::string module_tag, method;
  int64_t steps = 0, cp_start = 0, delta = 0;
};
struct ReplayAction {
  bool is_loop = false;
  ReplayStep step;
  ReplayLoop loop;
};
struct TaggedOutput {
  std::vector<uint8_t> data;
  std::vector<SizesType> shape;
  ScalarType dtype = ScalarType::BFloat16;
};

bool ParseDtype(const std::string &text, ScalarType *out) {
  static const std::map<std::string, ScalarType> kDtypes = {
      {"f32", ScalarType::Float},     {"i64", ScalarType::Long},  {"i32", ScalarType::Int},
      {"bf16", ScalarType::BFloat16}, {"bool", ScalarType::Bool},
  };
  auto it = kDtypes.find(text);
  if (it == kDtypes.end()) {
    return false;
  }
  *out = it->second;
  return true;
}

void SplitTaggedMethod(const std::string &text, std::string *module_tag, std::string *method) {
  const size_t dot = text.find('.');
  if (dot == std::string::npos) {
    module_tag->clear();
    *method = text;
  } else {
    *module_tag = text.substr(0, dot);
    *method = text.substr(dot + 1);
  }
}

int RunReplay(int argc, char **argv) {
  if (argc != 7) {
    std::cerr << "usage: " << argv[0] << " replay MODEL.pte WEIGHTS.ptd SPEC DEVICE_ID NAMESPACE\n";
    return 2;
  }
  executorch::runtime::runtime_init();
  int device_id = -1;
  if (!ParseInt(argv[5], &device_id)) {
    return Fail("invalid replay device_id");
  }
  std::ifstream spec_file(argv[4]);
  if (!spec_file) {
    return Fail("failed to open replay spec");
  }
  std::vector<ReplayAction> actions;
  std::vector<std::tuple<std::string, std::string, std::string>> extra_modules;
  ReplayStep *cur_step = nullptr;
  std::string line;
  while (std::getline(spec_file, line)) {
    std::istringstream fields(line);
    std::string directive;
    if (!(fields >> directive) || directive[0] == '#') {
      continue;
    }
    if (directive == "module") {
      std::string tag, pte, ptd;
      if (!(fields >> tag >> pte >> ptd)) {
        return Fail("bad module line: " + line);
      }
      extra_modules.emplace_back(tag, pte, ptd);
    } else if (directive == "step") {
      std::string tagged;
      if (!(fields >> tagged)) {
        return Fail("bad step line: " + line);
      }
      actions.emplace_back();
      actions.back().is_loop = false;
      cur_step = &actions.back().step;
      SplitTaggedMethod(tagged, &cur_step->module_tag, &cur_step->method);
    } else if (directive == "in") {
      std::string source;
      if (cur_step == nullptr || !(fields >> source)) {
        return Fail("bad in line: " + line);
      }
      ReplayInput input;
      if (source[0] == '@') {
        input.from_tag = true;
        input.tag = source.substr(1);
      } else {
        std::string dtype_text, shape_text;
        if (!(fields >> dtype_text >> shape_text) || !ParseDtype(dtype_text, &input.dtype)) {
          return Fail("bad in line: " + line);
        }
        for (const std::string &dim : SplitCsv(shape_text)) {
          int dval = 0;
          if (!ParseInt(dim.c_str(), &dval) || dval < 0) {
            return Fail("bad shape dim: " + dim);
          }
          input.shape.push_back(static_cast<SizesType>(dval));
        }
        input.path = source;
      }
      cur_step->inputs.push_back(input);
    } else if (directive == "expect" || directive == "tagout" || directive == "saveout") {
      std::string value;
      if (cur_step == nullptr || !(fields >> value)) {
        return Fail("bad " + directive + " line");
      }
      (directive == "expect" ? cur_step->expect_path : (directive == "tagout" ? cur_step->tagout : cur_step->saveout)) =
          value;
    } else if (directive == "argmax") {
      if (cur_step == nullptr) {
        return Fail("argmax before step");
      }
      cur_step->want_argmax = true;
    } else if (directive == "decode_loop") {
      std::string tagged;
      ReplayLoop loop;
      if (!(fields >> tagged >> loop.steps >> loop.cp_start >> loop.delta)) {
        return Fail("bad decode_loop line: " + line);
      }
      SplitTaggedMethod(tagged, &loop.module_tag, &loop.method);
      actions.emplace_back();
      actions.back().is_loop = true;
      actions.back().loop = loop;
      cur_step = nullptr;
    } else {
      return Fail("unknown spec directive: " + directive);
    }
  }

  AscendSession session;
  if (!session.Init(device_id, argv[6])) {
    return 1;
  }
  auto default_mod = session.LoadModule(argv[2], argv[3], "default PTE");
  if (!default_mod) {
    return 1;
  }
  std::vector<std::unique_ptr<Module>> extra_owned;
  std::map<std::string, Module *> modules{{"", default_mod.get()}};
  for (const auto &entry : extra_modules) {
    auto owned = session.LoadModule(std::get<1>(entry).c_str(), std::get<2>(entry).c_str(), std::get<0>(entry).c_str());
    if (!owned) {
      return 1;
    }
    modules[std::get<0>(entry)] = owned.get();
    extra_owned.push_back(std::move(owned));
  }

  std::map<std::string, TaggedOutput> tagged_outputs;
  std::set<std::string> loaded_methods;
  int64_t last_argmax = -1;
  bool all_ok = true;
  auto ensure_method = [&](const std::string &tag, const std::string &method, Module **out_mod) -> bool {
    auto it = modules.find(tag);
    if (it == modules.end()) {
      Fail("unknown module tag: " + tag);
      return false;
    }
    *out_mod = it->second;
    const std::string key = tag + "." + method;
    if (loaded_methods.insert(key).second && (*out_mod)->load_method(method) != Error::Ok) {
      Fail("failed to load method " + key);
      return false;
    }
    return true;
  };

  for (const ReplayAction &action : actions) {
    if (!action.is_loop) {
      const ReplayStep &step = action.step;
      Module *module = nullptr;
      if (!ensure_method(step.module_tag, step.method, &module)) {
        return 1;
      }
      const std::string method_key = step.module_tag + "." + step.method;
      std::vector<std::vector<uint8_t>> file_data(step.inputs.size());
      std::vector<TensorPtr> keepalive;
      std::vector<EValue> args;
      for (size_t i = 0; i < step.inputs.size(); ++i) {
        const ReplayInput &input = step.inputs[i];
        if (input.from_tag) {
          auto found = tagged_outputs.find(input.tag);
          if (found == tagged_outputs.end()) {
            return Fail("unknown tag reference: @" + input.tag);
          }
          keepalive.push_back(from_blob(found->second.data.data(), found->second.shape, found->second.dtype));
        } else {
          file_data[i] = ReadFile(input.path);
          size_t elements = 1;
          for (auto dim : input.shape) {
            elements *= static_cast<size_t>(dim);
          }
          if (file_data[i].size() != elements * ElementBytes(input.dtype)) {
            return Fail("input bin size mismatch: " + input.path);
          }
          keepalive.push_back(from_blob(file_data[i].data(), input.shape, input.dtype));
        }
        args.emplace_back(*keepalive.back());
      }
      auto out = ExecuteSingleTensor(*module, step.method, args);
      if (!out.ok()) {
        return Fail("step execution failed: " + method_key);
      }
      std::cout << "REPLAY_STEP " << method_key << " ok=1";
      if (!step.expect_path.empty()) {
        const bool ok = CheckExpected(method_key, *out, step.expect_path);
        std::cout << " expect=" << (ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
      }
      if (step.want_argmax) {
        auto am = ArgMaxLogits(*out);
        if (!am.ok()) {
          return Fail("argmax failed: " + method_key);
        }
        last_argmax = *am;
        std::cout << " argmax=" << last_argmax;
      }
      std::cout << '\n' << std::flush;
      if (!step.tagout.empty()) {
        TaggedOutput stored;
        const auto *bytes = static_cast<const uint8_t *>(out->const_data_ptr());
        stored.data.assign(bytes, bytes + out->nbytes());
        for (auto dim : out->sizes()) {
          stored.shape.push_back(dim);
        }
        stored.dtype = out->scalar_type();
        tagged_outputs.insert_or_assign(step.tagout, std::move(stored));
      }
      if (!step.saveout.empty()) {
        std::ofstream out_stream(step.saveout, std::ios::binary);
        out_stream.write(static_cast<const char *>(out->const_data_ptr()), static_cast<std::streamsize>(out->nbytes()));
      }
      continue;
    }

    const ReplayLoop &loop = action.loop;
    Module *module = nullptr;
    if (!ensure_method(loop.module_tag, loop.method, &module)) {
      return 1;
    }
    const std::string method_key = loop.module_tag + "." + loop.method;
    auto meta = module->method_meta(loop.method);
    if (!meta.ok() || (meta->num_inputs() != 2 && meta->num_inputs() != 3)) {
      return Fail("decode_loop method must take 2 or 3 inputs");
    }
    const bool has_positions = meta->num_inputs() == 3;
    int64_t token = last_argmax;
    if (token < 0) {
      return Fail("decode_loop needs a preceding argmax step");
    }
    std::cout << "REPLAY_LOOP " << method_key << " first_token=" << token << '\n';
    for (int64_t step = 0; step < loop.steps; ++step) {
      auto next = StepDecode(*module, loop.method, token, loop.cp_start + step, has_positions, loop.delta);
      if (!next.ok()) {
        return Fail("decode_loop execution failed at step " + std::to_string(step));
      }
      token = *next;
      std::cout << "MM_DEMO_TOKEN k=" << (step + 1) << " token_id=" << token << '\n' << std::flush;
    }
    std::cout << "REPLAY_LOOP_DONE steps=" << loop.steps << '\n';
  }
  std::cout << (all_ok ? "REPLAY_OK" : "REPLAY_FAILED") << '\n';
  return all_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1) {
    const std::string mode = argv[1];
    if (mode == "demo") {
      return RunQwenSingle(true, argc, argv);
    }
    if (mode == "replay") {
      return RunReplay(argc, argv);
    }
    if (mode == "gemma4demo") {
      return RunGemma4Single(true, argc, argv);
    }
    if (mode == "gemma4batch") {
      return RunGemma4Batch(argc, argv);
    }
    if (mode == "gemma4") {
      return RunGemma4Single(false, argc, argv);
    }
    if (mode == "batch") {
      return RunBatch(argc, argv);
    }
    if (mode == "vdyn") {
      return RunVDyn(argc, argv);
    }
  }
  return RunQwenSingle(false, argc, argv);
}
