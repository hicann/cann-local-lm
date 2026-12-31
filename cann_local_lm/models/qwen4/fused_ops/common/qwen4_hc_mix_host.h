// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "qwen4_hc_contract.h"

#include <algorithm>

namespace qwen4_hc::host {
inline bool ValidRows(const gert::Shape* x, uint32_t width)
{
    return x && x->GetDimNum() == 2 && x->GetDim(0) >= 1 && x->GetDim(0) <= kMaxRows && x->GetDim(1) == width;
}

inline bool Port(gert::InferShapeContext* context, unsigned index, int64_t rows, int64_t width)
{
    if (context == nullptr) {
        return false;
    }
    const auto* x = context->GetInputShape(index);
    return x && *x == gert::Shape({rows, width});
}

template <unsigned Input, uint32_t Width>
ge::graphStatus TileProjection(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* input = context->GetInputShape(Input);
    if (!input) {
        OP_LOGE(context, "input shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto& shape = input->GetStorageShape();
    if (!ValidRows(&shape, Width) && !ValidRows(&shape, kCombinedStride)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    auto* spec = context->GetTilingData<Qwen4HcProjectionTiling>();
    if (!spec) {
        OP_LOGE(context, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *spec = {};
    spec->rows = static_cast<uint32_t>(shape.GetDim(0));
    spec->stride = static_cast<uint32_t>(shape.GetDim(1));
    const uint32_t blockDim = std::min(coreNum, std::min(4U, spec->rows));
    if (context->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

template <unsigned Outputs>
ge::graphStatus HalfOutputs(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("Qwen4HcLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16) {
        OP_LOGE(context, "expected DT_FLOAT16 input 0");
        return ge::GRAPH_FAILED;
    }
    for (unsigned i = 0; i < Outputs; ++i) {
        if (context->SetOutputDataType(i, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
            OP_LOGE(context, "SetOutputDataType failed");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus MixShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcStreamMixLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    auto* gate = context->GetOutputShape(1);
    if (!ValidRows(x, kResidual) || !Port(context, 1, x->GetDim(0), kResidual) ||
        (!Port(context, 2, x->GetDim(0), kGateStride) && !Port(context, 2, x->GetDim(0), kCombinedStride)) || !y ||
        !gate) {
        OP_LOGE(context, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({x->GetDim(0), kHidden});
    *gate = gert::Shape({x->GetDim(0), kGateStride});
    return ge::GRAPH_SUCCESS;
}
} // namespace qwen4_hc::host
