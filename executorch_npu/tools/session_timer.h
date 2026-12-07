/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace executorch_npu {

// Opt in to request timing with CANN_SESSION_TIMING=1. Exclude model loading,
// include state initialization, input preparation, and token selection.
class SessionTimer {
 public:
  using Clock = std::chrono::steady_clock;

  SessionTimer() {
    const char *setting = std::getenv("CANN_SESSION_TIMING");
    enabled_ = setting != nullptr && std::string_view(setting) == "1";
  }
  bool Enabled() const {
    return enabled_;
  }
  void Start() {
    start_ = Clock::now();
  }
  void EndStateSetup() {
    state_setup_ms_ = Milliseconds(Clock::now() - start_);
  }
  void FirstToken() {
    first_ = Clock::now();
  }
  void Finish() const {
    if (!enabled_) return;
    const auto end = Clock::now();
    const double prefill_ms = state_setup_ms_ + Milliseconds(first_ - start_);
    const double decode_ms = Milliseconds(end - first_);
    std::cout << std::setprecision(12) << "ASCEND_SESSION_TIMING request_ms=" << prefill_ms + decode_ms
              << " ttft_ms=" << prefill_ms << " decode_ms=" << decode_ms << '\n';
  }

 private:
  static double Milliseconds(Clock::duration value) {
    return std::chrono::duration<double, std::milli>(value).count();
  }
  bool enabled_;
  Clock::time_point start_, first_;
  double state_setup_ms_ = 0;
};

}  // namespace executorch_npu
