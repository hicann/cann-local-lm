// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/dynamic_quant_local_lm_tiling.h"

#include <algorithm>

namespace {
bool IsSupportedRow(const gert::Shape& shape)
{
    using namespace NsDynamicQuantLocalLM;
    return shape.GetDimNum() == 2 && (shape.GetDim(0) == 1 || shape.GetDim(0) == 4 || shape.GetDim(0) == 2048) &&
           (shape.GetDim(1) == HIDDEN_WIDTH || shape.GetDim(1) == ATTENTION_WIDTH);
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("DynamicQuantLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    auto* scale = context->GetOutputShape(1);
    if (x == nullptr || y == nullptr || scale == nullptr || !IsSupportedRow(*x)) {
        OP_LOGE(context, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *y = *x;
    *scale = gert::Shape({x->GetDim(0)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("DynamicQuantLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16) {
        OP_LOGE(context, "expected DT_FLOAT16 input");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_INT8) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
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
    const auto* x = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    if (x == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16 ||
        desc->GetStorageFormat() != ge::FORMAT_ND || !IsSupportedRow(x->GetStorageShape())) {
        OP_LOGE(context, "invalid input shape, dtype, or format");
        return ge::GRAPH_FAILED;
    }
    auto* plan = context->GetTilingData<DynamicQuantLocalLMTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (plan == nullptr || workspace == nullptr) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->rows = static_cast<uint32_t>(x->GetStorageShape().GetDim(0));
    plan->width = static_cast<uint32_t>(x->GetStorageShape().GetDim(1));
    const uint32_t wantBlocks = (plan->rows == 1U) ? 1U : 4U;
    if (context->SetBlockDim(std::min(coreNum, wantBlocks)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class DynamicQuantLocalLM : public OpDef {
public:
    explicit DynamicQuantLocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(DynamicQuantLocalLM);
} // namespace ops
