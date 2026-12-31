// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/ple_decode_fused_tiling.h"
#include "qwen4_host_utils.h"
#include "qwen4_ple_contract.h"
#include "register/op_def_registry.h"

#include <cmath>
#include <cstdint>

namespace {
using namespace qwen4_ple;

constexpr int64_t kMaxDecodeRows = 4;
constexpr int64_t kCheckpointSlots = 5;

bool ValidInputs(const gert::Shape* key, const gert::Shape* value, const gert::Shape* residual,
                 const gert::Shape* keyGain, const gert::Shape* queryGain, const gert::Shape* convGain,
                 const gert::Shape* taps, const gert::Shape* history, const gert::Shape* extent)
{
    if ((key == nullptr) || (value == nullptr) || (residual == nullptr) || (keyGain == nullptr) ||
        (queryGain == nullptr) || (convGain == nullptr) || (taps == nullptr) || (history == nullptr) ||
        (extent == nullptr)) {
        return false;
    }
    if ((key->GetDimNum() != 2U) || (key->GetDim(0) < 1) || (key->GetDim(0) > kMaxDecodeRows) ||
        (key->GetDim(1) != static_cast<int64_t>(kChannels))) {
        return false;
    }
    const int64_t rows = key->GetDim(0);
    return (*value == gert::Shape({rows, static_cast<int64_t>(kStreamWidth)})) &&
           (*residual == gert::Shape({rows, static_cast<int64_t>(kChannels)})) &&
           (*keyGain == gert::Shape({static_cast<int64_t>(kChannels)})) &&
           (*queryGain == gert::Shape({static_cast<int64_t>(kChannels)})) &&
           (*convGain == gert::Shape({static_cast<int64_t>(kChannels)})) &&
           (*taps == gert::Shape({static_cast<int64_t>(kTaps), static_cast<int64_t>(kChannels)})) &&
           (*history == gert::Shape({static_cast<int64_t>(kHistory), static_cast<int64_t>(kChannels)})) &&
           ((*extent == gert::Shape({1})) || (*extent == gert::Shape({2})));
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PleDecodeFusedLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto* outShape = context->GetOutputShape(0);
    auto* ckptShape = context->GetOutputShape(1);
    if ((outShape == nullptr) || (ckptShape == nullptr) ||
        !ValidInputs(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                     context->GetInputShape(3), context->GetInputShape(4), context->GetInputShape(5),
                     context->GetInputShape(6), context->GetInputShape(7), context->GetInputShape(8))) {
        OP_LOGE(context, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = context->GetInputShape(0)->GetDim(0);
    *outShape = gert::Shape({rows, static_cast<int64_t>(kChannels)});
    *ckptShape = gert::Shape({kCheckpointSlots, static_cast<int64_t>(kHistory), static_cast<int64_t>(kChannels)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("PleDecodeFusedLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 8U; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "invalid float16 input data type");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetInputDataType(8) != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 for extent");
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
    const gert::Shape* shapes[9] = {};
    for (uint32_t i = 0U; i < 9U; ++i) {
        const auto* s = context->GetInputShape(i);
        if (s == nullptr) {
            OP_LOGE(context, "input shape is nullptr");
            return ge::GRAPH_FAILED;
        }
        shapes[i] = &s->GetStorageShape();
    }
    if (!ValidInputs(shapes[0], shapes[1], shapes[2], shapes[3], shapes[4], shapes[5], shapes[6], shapes[7],
                     shapes[8])) {
        OP_LOGE(context, "invalid tiling shapes");
        return ge::GRAPH_FAILED;
    }
    float epsilon = 1.0e-6f;
    uint32_t fuseResidual = 0U;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const auto* epsPtr = attrs->GetFloat(0);
        if (epsPtr != nullptr) {
            if (!std::isfinite(*epsPtr) || (*epsPtr <= 0.0f)) {
                OP_LOGE(context, "invalid epsilon attribute");
                return ge::GRAPH_FAILED;
            }
            epsilon = *epsPtr;
        }
        const auto* fusePtr = attrs->GetInt(1);
        if (fusePtr != nullptr) {
            if ((*fusePtr != 0) && (*fusePtr != 1)) {
                OP_LOGE(context, "invalid fuse_residual attribute");
                return ge::GRAPH_FAILED;
            }
            fuseResidual = static_cast<uint32_t>(*fusePtr);
        }
    }
    auto* plan = context->GetTilingData<PleDecodeFusedTiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    if ((plan == nullptr) || (ws == nullptr)) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->rows = static_cast<uint32_t>(shapes[0]->GetDim(0));
    plan->extentLen = static_cast<uint32_t>(shapes[8]->GetDim(0));
    plan->fuseResidual = fuseResidual;
    plan->epsilon = epsilon;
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
class PleDecodeFusedLocalLM : public OpDef {
public:
    explicit PleDecodeFusedLocalLM(const char* name) : OpDef(name)
    {
        Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("residual").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("key_gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("query_gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("conv_gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("taps").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("history").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("output").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("history_checkpoints").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(OPTIONAL).Float(1.0e-6f);
        Attr("fuse_residual").AttrType(OPTIONAL).Int(0);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(PleDecodeFusedLocalLM);
} // namespace ops
