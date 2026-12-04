/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */
#include "executorch_npu/manifest.h"

#include <cassert>
#include <limits>
#include <string>

namespace {

using executorch_npu::IoBinding;
using executorch_npu::Manifest;
using executorch_npu::StateBinding;

constexpr size_t kNoOutput = std::numeric_limits<size_t>::max();

IoBinding Binding(size_t index, const std::string &role) {
  IoBinding binding;
  binding.et_arg_index = index;
  binding.ascend_name = "arg" + std::to_string(index);
  binding.dtype = "float32";
  binding.shape = {1};
  binding.semantic_role = role;
  return binding;
}

StateBinding State(size_t input, size_t output, const std::string &visibility) {
  StateBinding state;
  state.state_id = "state" + std::to_string(input);
  state.current_input_arg = input;
  state.next_output_arg = output;
  state.dtype = "float32";
  state.shape = {1};
  state.reset_policy = "never";
  state.host_visibility = visibility;
  return state;
}

// Module-buffer state: data bindings use the leading slots and the device_only
// states occupy trailing slots that ExecuTorch does not pass.
Manifest ModuleBufferLayout() {
  Manifest manifest;
  manifest.inputs = {Binding(0, "data"), Binding(1, "data"), Binding(2, "data"), Binding(4, "state_current")};
  manifest.outputs = {Binding(3, "data"), Binding(5, "state_next")};
  manifest.state_bindings = {State(4, 5, "device_only")};
  return manifest;
}

// Explicit state contract: the states are method arguments, so every slot is passed.
Manifest ExplicitLayout() {
  Manifest manifest;
  manifest.inputs = {Binding(0, "data"), Binding(1, "state_current")};
  manifest.outputs = {Binding(2, "data"), Binding(3, "state_next")};
  manifest.state_bindings = {State(1, 3, "device_only")};
  return manifest;
}

}  // namespace

int main() {
  using executorch_npu::ExpectedArgumentCount;
  using executorch_npu::HostArgumentCount;

  const Manifest module_buffer = ModuleBufferLayout();
  assert(ExpectedArgumentCount(module_buffer) == 6);
  assert(HostArgumentCount(module_buffer) == 4);

  const Manifest explicit_layout = ExplicitLayout();
  assert(ExpectedArgumentCount(explicit_layout) == 4);
  assert(HostArgumentCount(explicit_layout) == 3);

  // Synchronized state is copied through host tensors and always occupies a slot.
  Manifest synchronized = ModuleBufferLayout();
  synchronized.state_bindings[0].host_visibility = "synchronized";
  assert(HostArgumentCount(synchronized) == 6);

  Manifest stateless;
  stateless.inputs = {Binding(0, "data")};
  stateless.outputs = {Binding(1, "data")};
  assert(ExpectedArgumentCount(stateless) == 2 && HostArgumentCount(stateless) == 2);

  Manifest no_output = ModuleBufferLayout();
  no_output.outputs.resize(1);
  no_output.state_bindings[0].next_output_arg = kNoOutput;
  assert(ExpectedArgumentCount(no_output) == 5 && HostArgumentCount(no_output) == 4);
  return 0;
}
