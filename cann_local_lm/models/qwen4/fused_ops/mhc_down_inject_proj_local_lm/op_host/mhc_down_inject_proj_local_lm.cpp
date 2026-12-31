// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "qwen4_hc_contract.h"

namespace {
using namespace qwen4_hc;

bool Legal(const gert::Shape* activation, const gert::Shape* weight, const gert::Shape* injection)
{
    return activation && activation->GetDimNum() == 2 && activation->GetDim(0) >= 1 && activation->GetDim(0) <= 8 &&
           activation->GetDim(1) == kResidual && weight && *weight == gert::Shape({kResidual, kRank}) && injection &&
           *injection == gert::Shape({kResidual, kGateStride});
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcDownInjectProjLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* activation = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (!output || !Legal(activation, context->GetInputShape(1), context->GetInputShape(2))) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *output = gert::Shape({activation->GetDim(0), kCombinedStride});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDtype(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcDownInjectProjLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 3; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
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
    static_cast<void>(coreNum);
    const auto* activation = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* injection = context->GetInputShape(2);
    auto* plan = context->GetTilingData<Qwen4HcProjectionTiling>();
    if (!plan || !activation || !weight || !injection ||
        !Legal(&activation->GetStorageShape(), &weight->GetStorageShape(), &injection->GetStorageShape())) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *plan = {static_cast<uint32_t>(activation->GetStorageShape().GetDim(0)), kCombinedStride};
    // Kernel assigns 2 fixed logical partitions (block 0: first rank tile, block 1: second tile + injection),
    // which serialize across 1 AIV on Kirin X90 offline platform (coreNum == 1).
    if (context->SetBlockDim(2U) != ge::GRAPH_SUCCESS) {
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
class MhcDownInjectProjLocalLM : public OpDef {
public:
    explicit MhcDownInjectProjLocalLM(const char* name) : OpDef(name)
    {
        Input("x1").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x2").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("inject").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferDtype);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(MhcDownInjectProjLocalLM);
} // namespace ops
