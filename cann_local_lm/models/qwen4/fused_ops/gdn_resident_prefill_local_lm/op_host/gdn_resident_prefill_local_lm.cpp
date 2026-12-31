// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/gdn_resident_prefill_tiling.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using namespace gdn_resident_prefill;

bool ValidRows(int64_t rows)
{
    return (rows >= static_cast<int64_t>(kMinRows)) && (rows <= static_cast<int64_t>(kMaxRows)) &&
           ((rows % static_cast<int64_t>(kMinRows)) == 0);
}

bool ValidStateShape(const gert::Shape* state, uint32_t& slots)
{
    if ((state == nullptr) || (state->GetDimNum() != 4U)) {
        return false;
    }
    const int64_t s = state->GetDim(0);
    if ((s != 1) && (s != 4)) {
        return false;
    }
    if ((state->GetDim(1) != static_cast<int64_t>(kVHeads)) || (state->GetDim(2) != static_cast<int64_t>(kHeadDim)) ||
        (state->GetDim(3) != static_cast<int64_t>(kHeadDim))) {
        return false;
    }
    slots = static_cast<uint32_t>(s);
    return true;
}

bool ValidLastLiveShape(const gert::Shape* lastLiveRow)
{
    return (lastLiveRow != nullptr) && ((lastLiveRow->GetDimNum() == 0U) || (*lastLiveRow == gert::Shape({1})));
}

bool ValidInputs(const gert::Shape* q, const gert::Shape* k, const gert::Shape* v, const gert::Shape* beta,
                 const gert::Shape* g, const gert::Shape* rstateIn, const gert::Shape* lastLiveRow, uint32_t& rowsOut,
                 uint32_t& slotsOut)
{
    if ((q == nullptr) || (k == nullptr) || (v == nullptr) || (beta == nullptr) || (g == nullptr) ||
        (rstateIn == nullptr) || !ValidLastLiveShape(lastLiveRow)) {
        return false;
    }
    if (q->GetDimNum() != 4U) {
        return false;
    }
    const int64_t chunks = q->GetDim(0);
    if ((chunks <= 0) || (chunks > static_cast<int64_t>(kMaxRows / kChunkRows))) {
        return false;
    }
    const int64_t rows = chunks * static_cast<int64_t>(kChunkRows);
    if (!ValidRows(rows)) {
        return false;
    }
    const gert::Shape qkShape(
        {chunks, static_cast<int64_t>(kQkHeads), static_cast<int64_t>(kChunkRows), static_cast<int64_t>(kHeadDim)});
    const gert::Shape vShape(
        {chunks, static_cast<int64_t>(kVHeads), static_cast<int64_t>(kChunkRows), static_cast<int64_t>(kHeadDim)});
    const gert::Shape ctlShape({rows, static_cast<int64_t>(kVHeads)});
    uint32_t slots = 0U;
    if ((*q != qkShape) || (*k != qkShape) || (*v != vShape) || (*beta != ctlShape) || (*g != ctlShape) ||
        !ValidStateShape(rstateIn, slots)) {
        return false;
    }
    rowsOut = static_cast<uint32_t>(rows);
    slotsOut = slots;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GdnResidentPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    uint32_t rows = 0U;
    uint32_t slots = 0U;
    if (!ValidInputs(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                     context->GetInputShape(3), context->GetInputShape(4), context->GetInputShape(5),
                     context->GetInputShape(6), rows, slots)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    auto* outShape = context->GetOutputShape(0);
    auto* stateOutShape = context->GetOutputShape(1);
    if ((outShape == nullptr) || (stateOutShape == nullptr)) {
        OP_LOGE(context, "output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    *outShape = gert::Shape(
        {static_cast<int64_t>(rows), static_cast<int64_t>(kVHeads), static_cast<int64_t>(kHeadDim)});
    *stateOutShape = gert::Shape({static_cast<int64_t>(slots), static_cast<int64_t>(kVHeads),
                                  static_cast<int64_t>(kHeadDim), static_cast<int64_t>(kHeadDim)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GdnResidentPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if ((context->GetInputDataType(0) != ge::DT_FLOAT16) || (context->GetInputDataType(1) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(2) != ge::DT_FLOAT16) || (context->GetInputDataType(3) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(4) != ge::DT_FLOAT) || (context->GetInputDataType(5) != ge::DT_FLOAT) ||
        (context->GetInputDataType(6) != ge::DT_INT32)) {
        OP_LOGE(context, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    if ((context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS)) {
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
    const gert::Shape* shapes[7] = {};
    for (uint32_t i = 0U; i < 7U; ++i) {
        const auto* s = context->GetInputShape(i);
        const auto* d = context->GetInputDesc(i);
        if ((s == nullptr) || (d == nullptr) || (d->GetStorageFormat() != ge::FORMAT_ND)) {
            OP_LOGE(context, "invalid input descriptor or format");
            return ge::GRAPH_FAILED;
        }
        shapes[i] = &s->GetStorageShape();
    }
    uint32_t rows = 0U;
    uint32_t slots = 0U;
    if (!ValidInputs(shapes[0], shapes[1], shapes[2], shapes[3], shapes[4], shapes[5], shapes[6], rows, slots)) {
        OP_LOGE(context, "invalid tiling shapes");
        return ge::GRAPH_FAILED;
    }
    float scaleValue = kDefaultScale;
    uint32_t qkRmsNormalized = 1U;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const auto* scalePtr = attrs->GetFloat(0);
        if (scalePtr != nullptr) {
            if (!std::isfinite(*scalePtr) || (*scalePtr <= 0.0f)) {
                OP_LOGE(context, "invalid scale_value attribute");
                return ge::GRAPH_FAILED;
            }
            scaleValue = *scalePtr;
        }
        const auto* normPtr = attrs->GetInt(1);
        if (normPtr != nullptr) {
            if ((*normPtr != 0) && (*normPtr != 1)) {
                OP_LOGE(context, "invalid qk_rms_normalized attribute");
                return ge::GRAPH_FAILED;
            }
            qkRmsNormalized = static_cast<uint32_t>(*normPtr);
        }
    }
    auto* plan = context->GetTilingData<GdnResidentPrefillTiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    if ((plan == nullptr) || (ws == nullptr)) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->rows = rows;
    plan->stateSlots = slots;
    plan->qkRmsNormalized = qkRmsNormalized;
    plan->scaleValue = scaleValue;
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
class GdnResidentPrefillLocalLM : public OpDef {
public:
    explicit GdnResidentPrefillLocalLM(const char* name) : OpDef(name)
    {
        Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("beta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("g").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("rstate_in").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("rstate_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Attr("scale_value").AttrType(OPTIONAL).Float(kDefaultScale);
        Attr("qk_rms_normalized").AttrType(OPTIONAL).Int(1);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(GdnResidentPrefillLocalLM);
} // namespace ops
