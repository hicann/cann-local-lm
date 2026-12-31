// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/ple_stateful_dilated_conv1d_tiling.h"
#include "qwen4_host_utils.h"
#include "qwen4_ple_contract.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace {
using namespace qwen4_ple;

constexpr int64_t kCheckpointSlots = 5;

bool ValidValueShape(const gert::Shape* x)
{
    return (x != nullptr) && (x->GetDimNum() == 2U) && (x->GetDim(0) >= 1) &&
           (x->GetDim(0) <= static_cast<int64_t>(kMaxRows)) && (x->GetDim(1) == static_cast<int64_t>(kStreamWidth));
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

bool ValidInputs(const gert::Shape* value, const gert::Shape* residual, const gert::Shape* stats,
                 const gert::Shape* convGain, const gert::Shape* taps, const gert::Shape* history,
                 const gert::Shape* extent, const gert::Shape* lastLiveRow)
{
    if (!ValidValueShape(value) || (residual == nullptr) || (stats == nullptr) || (convGain == nullptr) ||
        (taps == nullptr) || (history == nullptr) || !ValidExtentShape(extent) || !ValidOptionalLastLive(lastLiveRow)) {
        return false;
    }
    const int64_t rows = value->GetDim(0);
    return (*residual == gert::Shape({rows, static_cast<int64_t>(kChannels)})) &&
           (*stats == gert::Shape({rows, static_cast<int64_t>(2U * kStreams)})) &&
           (*convGain == gert::Shape({static_cast<int64_t>(kChannels)})) &&
           (*taps == gert::Shape({static_cast<int64_t>(kTaps), static_cast<int64_t>(kChannels)})) &&
           (*history == gert::Shape({static_cast<int64_t>(kHistory), static_cast<int64_t>(kChannels)}));
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PleStatefulDilatedConv1dLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* value = context->GetInputShape(0);
    const auto* residual = context->GetInputShape(1);
    const auto* stats = context->GetInputShape(2);
    const auto* convGain = context->GetInputShape(3);
    const auto* taps = context->GetInputShape(4);
    const auto* history = context->GetInputShape(5);
    const auto* extent = context->GetInputShape(6);
    const auto* lastLiveRow = context->GetOptionalInputShape(7);
    auto* out = context->GetOutputShape(0);
    auto* checkpoints = context->GetOutputShape(1);
    if ((out == nullptr) || (checkpoints == nullptr) ||
        !ValidInputs(value, residual, stats, convGain, taps, history, extent, lastLiveRow)) {
        OP_LOGE(context, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *out = *residual;
    *checkpoints = gert::Shape({kCheckpointSlots, static_cast<int64_t>(kHistory), static_cast<int64_t>(kChannels)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PleStatefulDilatedConv1dLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if ((context->GetInputDataType(0) != ge::DT_FLOAT16) || (context->GetInputDataType(1) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(2) != ge::DT_FLOAT) || (context->GetInputDataType(3) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(4) != ge::DT_FLOAT16) || (context->GetInputDataType(5) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(6) != ge::DT_INT32)) {
        OP_LOGE(context, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    const auto lastLiveDtype = context->GetOptionalInputDataType(7);
    if ((lastLiveDtype != ge::DT_UNDEFINED) && (lastLiveDtype != ge::DT_INT32)) {
        OP_LOGE(context, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    if ((context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(1, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS)) {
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
        if (s == nullptr) {
            OP_LOGE(context, "input shape is nullptr");
            return ge::GRAPH_FAILED;
        }
        shapes[i] = &s->GetStorageShape();
    }
    const auto* liveShape = context->GetOptionalInputShape(7);
    const gert::Shape* liveStorage = (liveShape != nullptr) ? &liveShape->GetStorageShape() : nullptr;
    if (!ValidInputs(shapes[0], shapes[1], shapes[2], shapes[3], shapes[4], shapes[5], shapes[6], liveStorage)) {
        OP_LOGE(context, "invalid tiling shapes");
        return ge::GRAPH_FAILED;
    }
    uint32_t fuseResidual = 1U;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const auto* fusePtr = attrs->GetInt(0);
        if (fusePtr != nullptr) {
            if ((*fusePtr != 0) && (*fusePtr != 1)) {
                OP_LOGE(context, "invalid fuse_residual attribute");
                return ge::GRAPH_FAILED;
            }
            fuseResidual = static_cast<uint32_t>(*fusePtr);
        }
    }
    auto* plan = context->GetTilingData<PleStatefulDilatedConv1dTiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    if ((plan == nullptr) || (ws == nullptr)) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->rows = static_cast<uint32_t>(shapes[0]->GetDim(0));
    plan->extentLen = static_cast<uint32_t>(shapes[6]->GetDim(0));
    plan->hasLastLiveRow = (liveShape != nullptr) ? 1U : 0U;
    plan->fuseResidual = fuseResidual;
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
class PleStatefulDilatedConv1dLocalLM : public OpDef {
public:
    explicit PleStatefulDilatedConv1dLocalLM(const char* name) : OpDef(name)
    {
        Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("residual").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("stats").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("conv_gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("taps").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("history").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("output").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("history_checkpoints").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("fuse_residual").AttrType(OPTIONAL).Int(1);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(PleStatefulDilatedConv1dLocalLM);
} // namespace ops
