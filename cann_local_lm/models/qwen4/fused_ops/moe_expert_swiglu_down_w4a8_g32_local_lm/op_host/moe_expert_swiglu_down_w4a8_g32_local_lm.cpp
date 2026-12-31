// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include <algorithm>
#include "qwen4_gate_list_tiling.h"

namespace {
bool DownShape(const gert::Shape* weights, const gert::Shape* factors, int64_t experts)
{
    return weights && factors && *weights == gert::Shape({experts, 2048, 256}) &&
           *factors == gert::Shape({experts, 16, 2048});
}

bool GetPlan(const gert::Shape* x, const gert::Shape* packed, const gert::Shape* weightScale,
             const gert::Shape* tokenScale, const gert::Shape* count, Qwen4GateListTiling& plan)
{
    if (!x || !packed || !weightScale || !tokenScale || !count || x->GetDimNum() != 2 || packed->GetDimNum() != 3) {
        return false;
    }
    const int64_t rows = x->GetDim(0);
    const int64_t k = x->GetDim(1);
    const int64_t experts = packed->GetDim(0);
    const int64_t n = packed->GetDim(1);
    if ((rows != 8 && rows != 16 && rows != 24 && rows != 32 && rows != 48 && rows != 64) || (k != 2048 || n != 1024) ||
        (experts != 4 && experts != 64 && experts != 256) || *packed != gert::Shape({experts, n, k / 2}) ||
        *weightScale != gert::Shape({experts, k / 32, n}) || *tokenScale != gert::Shape({rows}) ||
        *count != gert::Shape({experts})) {
        return false;
    }
    plan = {static_cast<uint32_t>(rows), static_cast<uint32_t>(k), static_cast<uint32_t>(n),
            static_cast<uint32_t>(experts)};
    return true;
}
} // namespace

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* inputs[5];
    for (size_t i = 0; i < 5; ++i) {
        inputs[i] = context->GetInputShape(i);
        if (!inputs[i]) {
            OP_LOGE(context, "invalid tiling parameters");
            return ge::GRAPH_FAILED;
        }
    }
    auto* plan = context->GetTilingData<Qwen4GateListTiling>();
    if (!plan) {
        OP_LOGE(context, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    if (!GetPlan(&inputs[0]->GetStorageShape(), &inputs[1]->GetStorageShape(), &inputs[2]->GetStorageShape(),
                 &inputs[3]->GetStorageShape(), &inputs[4]->GetStorageShape(), *plan)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const auto* weights = context->GetInputShape(5);
    const auto* factors = context->GetInputShape(6);
    if (!weights || !factors || !DownShape(&weights->GetStorageShape(), &factors->GetStorageShape(), plan->experts)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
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
} // namespace optiling

namespace ge {
static graphStatus Infer(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeExpertSwigluDownW4a8G32LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    Qwen4GateListTiling plan{};
    auto* y = context->GetOutputShape(0);
    if (!y || !GetPlan(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                       context->GetInputShape(3), context->GetInputShape(4), plan)) {
        OP_LOGE(context, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    if (!DownShape(context->GetInputShape(5), context->GetInputShape(6), plan.experts)) {
        OP_LOGE(context, "invalid input shape");
        return GRAPH_FAILED;
    }
    *y = gert::Shape({plan.rows, 2048});
    return GRAPH_SUCCESS;
}

static graphStatus InferType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeExpertSwigluDownW4a8G32LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != DT_INT8 || context->GetInputDataType(1) != DT_INT8 ||
        context->GetInputDataType(2) != DT_FLOAT || context->GetInputDataType(3) != DT_FLOAT ||
        context->GetInputDataType(4) != DT_INT64 || context->GetInputDataType(5) != DT_INT8 ||
        context->GetInputDataType(6) != DT_FLOAT) {
        OP_LOGE(context, "invalid input data type");
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, DT_FLOAT16) != GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class MoeExpertSwigluDownW4a8G32LocalLM : public OpDef {
public:
    explicit MoeExpertSwigluDownW4a8G32LocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("packed").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("weight_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("token_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("group_count").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        Input("down_packed").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("down_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(ge::Infer).SetInferDataType(ge::InferType);
        AICore().SetTiling(optiling::Tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MoeExpertSwigluDownW4a8G32LocalLM);
} // namespace ops
