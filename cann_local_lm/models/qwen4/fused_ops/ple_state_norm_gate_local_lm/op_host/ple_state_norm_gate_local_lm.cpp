// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/ple_state_norm_gate_tiling.h"
#include "qwen4_host_utils.h"
#include "qwen4_ple_contract.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using namespace qwen4_ple;

constexpr float kDefaultEpsilon = 1.0e-6f;

bool ValidStreamShape(const gert::Shape* x)
{
    return (x != nullptr) && (x->GetDimNum() == 2U) && (x->GetDim(0) >= 1) &&
           (x->GetDim(0) <= static_cast<int64_t>(kMaxRows)) && (x->GetDim(1) == static_cast<int64_t>(kChannels));
}

bool ValidExtentShape(const gert::Shape* extent)
{
    return (extent != nullptr) && ((*extent == gert::Shape({1})) || (*extent == gert::Shape({2})));
}

bool ValidOptionalLastLive(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return true;
    }
    return (lastLiveRow->GetDimNum() == 0U) || (*lastLiveRow == gert::Shape({1}));
}

bool ValidInputs(const gert::Shape* key, const gert::Shape* value, const gert::Shape* residual,
                 const gert::Shape* keyGain, const gert::Shape* queryGain, const gert::Shape* extent,
                 const gert::Shape* lastLiveRow)
{
    if (!ValidStreamShape(key) || (value == nullptr) || (residual == nullptr) || (keyGain == nullptr) ||
        (queryGain == nullptr) || !ValidExtentShape(extent) || !ValidOptionalLastLive(lastLiveRow)) {
        return false;
    }
    const int64_t rows = key->GetDim(0);
    const gert::Shape gainShape({static_cast<int64_t>(kChannels)});
    return (*value == gert::Shape({rows, static_cast<int64_t>(kStreamWidth)})) && (*residual == *key) &&
           (*keyGain == gainShape) && (*queryGain == gainShape);
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PleStateNormGateLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* key = context->GetInputShape(0);
    const auto* value = context->GetInputShape(1);
    const auto* residual = context->GetInputShape(2);
    const auto* keyGain = context->GetInputShape(3);
    const auto* queryGain = context->GetInputShape(4);
    const auto* extent = context->GetInputShape(5);
    const auto* lastLiveRow = context->GetOptionalInputShape(6);
    auto* stats = context->GetOutputShape(0);
    if ((stats == nullptr) || !ValidInputs(key, value, residual, keyGain, queryGain, extent, lastLiveRow)) {
        OP_LOGE(context, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *stats = gert::Shape({key->GetDim(0), static_cast<int64_t>(2U * kStreams)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PleStateNormGateLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 5U; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetInputDataType(5) != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 extent");
        return ge::GRAPH_FAILED;
    }
    const auto lastLiveDtype = context->GetOptionalInputDataType(6);
    if ((lastLiveDtype != ge::DT_UNDEFINED) && (lastLiveDtype != ge::DT_INT32)) {
        OP_LOGE(context, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* shapes[6] = {};
    for (uint32_t i = 0U; i < 6U; ++i) {
        const auto* s = context->GetInputShape(i);
        if (s == nullptr) {
            OP_LOGE(context, "input shape is nullptr");
            return ge::GRAPH_FAILED;
        }
        shapes[i] = &s->GetStorageShape();
    }
    const auto* liveShape = context->GetOptionalInputShape(6);
    const gert::Shape* liveStorage = (liveShape != nullptr) ? &liveShape->GetStorageShape() : nullptr;
    if (!ValidInputs(shapes[0], shapes[1], shapes[2], shapes[3], shapes[4], shapes[5], liveStorage)) {
        OP_LOGE(context, "invalid tiling shapes");
        return ge::GRAPH_FAILED;
    }
    float eps = kDefaultEpsilon;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const auto* epsPtr = attrs->GetFloat(0);
        if (epsPtr != nullptr) {
            if (!std::isfinite(*epsPtr) || (*epsPtr <= 0.0f)) {
                OP_LOGE(context, "invalid epsilon attribute");
                return ge::GRAPH_FAILED;
            }
            eps = *epsPtr;
        }
    }
    auto* plan = context->GetTilingData<PleStateNormGateTiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    if ((plan == nullptr) || (ws == nullptr)) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->rows = static_cast<uint32_t>(shapes[0]->GetDim(0));
    plan->extentLen = static_cast<uint32_t>(shapes[5]->GetDim(0));
    plan->hasLastLiveRow = (liveShape != nullptr) ? 1U : 0U;
    plan->epsilon = eps;
    ws[0] = 0U;
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(0U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class PleStateNormGateLocalLM : public OpDef {
public:
    explicit PleStateNormGateLocalLM(const char* name) : OpDef(name)
    {
        for (const char* port : {"key", "value", "residual", "key_gain", "query_gain"}) {
            Input(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("stats").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(OPTIONAL).Float(kDefaultEpsilon);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(PleStateNormGateLocalLM);
} // namespace ops
