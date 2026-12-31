// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_host_utils.h"
#include <algorithm>
#include "register/op_def_registry.h"

namespace {
using namespace qwen4_qsa;
constexpr int64_t CHANNELS = kQueryHeads * kHeadWidth;

bool ValidRows(int64_t rows)
{
    return (rows >= 1 && rows <= 4) || (rows >= 128 && rows <= kMaxRows && rows % 128 == 0);
}

bool Valid(const gert::Shape* attention, const gert::Shape* gate)
{
    if (!attention || !gate || gate->GetDimNum() != 2) {
        return false;
    }
    const auto rows = gate->GetDim(0);
    const bool okAttn = (*attention == gert::Shape({rows, kQueryHeads, kHeadWidth})) ||
                        (*attention == gert::Shape({rows * kQueryHeads, kHeadWidth}));
    return ValidRows(rows) && *gate == gert::Shape({rows, CHANNELS}) && okAttn;
}

bool ValidOptionalLastLive(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return true;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

ge::graphStatus Shape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaSigmoidGateQuantLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* gate = context->GetInputShape(1);
    const auto* lastLiveRow = context->GetOptionalInputShape(2);
    auto* codes = context->GetOutputShape(0);
    auto* scale = context->GetOutputShape(1);
    if (!codes || !scale || !Valid(context->GetInputShape(0), gate) || !ValidOptionalLastLive(lastLiveRow)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *codes = *gate;
    *scale = gert::Shape({gate->GetDim(0)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Dtype(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaSigmoidGateQuantLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16) {
        OP_LOGE(context, "expected DT_FLOAT16 inputs");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_INT8) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* attention = context->GetInputShape(0);
    const auto* gate = context->GetInputShape(1);
    const auto* lastLive = context->GetOptionalInputShape(2);
    const auto* lastLiveDesc = context->GetOptionalInputDesc(2);
    const gert::Shape* lastLiveShape = (lastLive != nullptr) ? &lastLive->GetStorageShape() : nullptr;
    auto* plan = context->GetTilingData<Qwen4QsaGateTiling>();
    if (!attention || !gate || !plan || !Valid(&attention->GetStorageShape(), &gate->GetStorageShape()) ||
        !ValidOptionalLastLive(lastLiveShape) ||
        (lastLiveDesc != nullptr && lastLiveDesc->GetDataType() != ge::DT_INT32)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const uint32_t rows = static_cast<uint32_t>(gate->GetStorageShape().GetDim(0));
    *plan = {};
    plan->elements = rows * static_cast<uint32_t>(CHANNELS);
    plan->reserved = (lastLiveShape != nullptr) ? 1U : 0U;
    static_assert(sizeof(Qwen4QsaGateTiling) % 8U == 0U, "Qwen4QsaGateTiling must be 8-byte aligned");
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
} // namespace

namespace ops {
class QsaSigmoidGateQuantLocalLM : public OpDef {
public:
    explicit QsaSigmoidGateQuantLocalLM(const char* name) : OpDef(name)
    {
        Input("attention").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        SetInferShape(Shape).SetInferDataType(Dtype);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(QsaSigmoidGateQuantLocalLM);
} // namespace ops
