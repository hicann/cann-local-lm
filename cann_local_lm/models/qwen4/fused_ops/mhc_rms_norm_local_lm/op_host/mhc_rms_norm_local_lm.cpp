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

bool ValidOptionalLastLive(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return true;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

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
    const auto* liveShape = context->GetOptionalInputShape(2);
    if ((liveShape != nullptr) && !ValidOptionalLastLive(&liveShape->GetStorageShape())) {
        OP_LOGE(context, "invalid optional last_live_row shape");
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
    *spec = {static_cast<uint32_t>(rows), epsilon, (liveShape != nullptr) ? 1U : 0U};
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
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

ge::graphStatus NormShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcRmsNormLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* gain = context->GetInputShape(1);
    const auto* lastLiveRow = context->GetOptionalInputShape(2);
    auto* y = context->GetOutputShape(0);
    if (!ValidRows(x, kResidual) || !gain || *gain != gert::Shape({kResidual}) || !ValidOptionalLastLive(lastLiveRow) ||
        !y) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *y = *x;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NormDtype(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcRmsNormLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16) {
        OP_LOGE(context, "expected DT_FLOAT16 residual and gain");
        return ge::GRAPH_FAILED;
    }
    const auto lastLiveDtype = context->GetOptionalInputDataType(2);
    if (lastLiveDtype != ge::DT_UNDEFINED && lastLiveDtype != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {
class MhcRmsNormLocalLM : public OpDef {
public:
    explicit MhcRmsNormLocalLM(const char* name) : OpDef(name)
    {
        Input("residual").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("normalized").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(NormShape).SetInferDataType(NormDtype);
        AICore().SetTiling(Tile<true>);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MhcRmsNormLocalLM);
} // namespace ops
