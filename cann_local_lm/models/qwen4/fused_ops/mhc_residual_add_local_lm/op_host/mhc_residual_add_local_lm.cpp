// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_mix_host.h"
#include "qwen4_host_utils.h"
#include <algorithm>
#include <cmath>

namespace {
using namespace qwen4_hc;
using namespace qwen4_hc::host;

template <bool HasEpsilon>
ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    if (!x || !ValidRows(&x->GetStorageShape(), kResidual)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    const auto rows = x->GetStorageShape().GetDim(0);
    auto* spec = context->GetTilingData<Qwen4HcTiling>();
    if (!spec) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    float epsilon = 0.0f;
    if constexpr (HasEpsilon) {
        const auto* attrs = context->GetAttrs();
        const auto* value = attrs ? attrs->GetFloat(0) : nullptr;
        if (!value || !(std::isfinite(*value) && *value > 0.0f)) {
            OP_LOGE(context, "invalid tiling parameters");
            return ge::GRAPH_FAILED;
        }
        epsilon = *value;
    }
    *spec = {static_cast<uint32_t>(rows), epsilon, 0U};
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcResidualAddLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    if (!ValidRows(x, kResidual) || !Port(context, 1, x->GetDim(0), kHidden) ||
        !Port(context, 2, x->GetDim(0), kGateStride) || !y) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *y = *x;
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {
class MhcResidualAddLocalLM : public OpDef {
public:
    explicit MhcResidualAddLocalLM(const char* name) : OpDef(name)
    {
        for (const char* input : {"residual", "layer_output", "gates"}) {
            Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Output("updated").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(AddShape).SetInferDataType(HalfOutputs<1>);
        AICore().SetTiling(Tile<false>);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MhcResidualAddLocalLM);
} // namespace ops
