// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
#include "core/component/model_executor/model_executor.h"
#include "core/component/text_embedding/text_embedding.h"
#include <map>
#include <set>

namespace cann_local_lm::engine {

// Load-time only. Compare semantic slots, not raw names or tensor order.
// OMC does not expose state hidden inside an operator.
class CacheCompatibility {
    using Desc = hiai::NDTensorDesc;
    enum class Kind { Key, Value, Conv, Recurrent, QsaScale, QsaIndex, QsaTail, PleHistory };
    using Slot = std::pair<int, Kind>;
    using Slots = std::map<Slot, Desc>;
    Slots reference_;
    bool initialized_ = false;
    bool compatible_ = true;

    static bool AuxiliaryInput(const std::string& name);
    static bool StateName(std::string name);
    static bool ResolveSlotKind(bool is_linear, int kv, int kind, bool value, Kind& out);
    static bool RegisterInput(const ModelConfig& model, const Desc& input, Slots& slots, bool& guarded);
    static bool ValidateSlots(const ModelConfig& model, const Slots& slots);
    bool MatchReference(const Slots& slots);
    static Slots::const_iterator FindOutput(const Slots& slots, const Desc& output);
    static bool CheckOutputs(const Slots& slots, const std::vector<Desc>& outputs, size_t logits, bool guarded);

public:
    CacheCapability Capability(bool checkpointsAvailable, bool multimodal) const noexcept;
    bool Check(const ModelConfig& model, const std::vector<Desc>& inputs, const std::vector<Desc>& outputs,
               size_t logits);
};
} // namespace cann_local_lm::engine
