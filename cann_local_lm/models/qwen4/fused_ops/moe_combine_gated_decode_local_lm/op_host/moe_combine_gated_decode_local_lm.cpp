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
#include "../op_kernel/qwen4_moe_finalize_narrow_gated_tiling.h"

namespace {
constexpr int64_t kWidth = 2048;
constexpr int64_t kTopK = 8;

bool ReadRows(const gert::Shape* const * ports, int64_t& rows)
{
    for (size_t i = 0; i < 6; ++i) {
        if (!ports[i])
            return false;
    }
    if (ports[2]->GetDimNum() != 2)
        return false;
    rows = ports[2]->GetDim(0);
    return rows >= 1 && rows <= 4 && *ports[0] == gert::Shape({rows * kTopK, kWidth}) &&
           *ports[1] == gert::Shape({rows * kTopK}) && *ports[2] == gert::Shape({rows, kTopK}) &&
           *ports[3] == gert::Shape({rows, kWidth}) && *ports[4] == gert::Shape({rows, 1}) &&
           *ports[5] == gert::Shape({1, rows, kWidth});
}
} // namespace

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* ports[6];
    for (size_t i = 0; i < 6; ++i) {
        const auto* input = context->GetInputShape(i);
        ports[i] = input ? &input->GetStorageShape() : nullptr;
    }
    auto* tiling = context->GetTilingData<Qwen4MoeFinalizeNarrowGatedTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    int64_t rows;
    if (!tiling || !workspace || !ReadRows(ports, rows)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *tiling = {};
    tiling->rows = static_cast<uint32_t>(rows);
    workspace[0] = 0;
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(0) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus Infer(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeCombineGatedDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* ports[6];
    for (size_t i = 0; i < 6; ++i)
        ports[i] = context->GetInputShape(i);
    auto* output = context->GetOutputShape(0);
    int64_t rows;
    if (!output || !ReadRows(ports, rows)) {
        OP_LOGE(context, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *output = gert::Shape({rows, kWidth});
    return GRAPH_SUCCESS;
}

static graphStatus InferType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeCombineGatedDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != DT_FLOAT16 || context->GetInputDataType(1) != DT_INT32 ||
        context->GetInputDataType(2) != DT_FLOAT16 || context->GetInputDataType(3) != DT_FLOAT16 ||
        context->GetInputDataType(4) != DT_FLOAT16 || context->GetInputDataType(5) != DT_FLOAT16) {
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
class MoeCombineGatedDecodeLocalLM : public OpDef {
public:
    explicit MoeCombineGatedDecodeLocalLM(const char* name) : OpDef(name)
    {
        Input("expanded_x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("expanded_row_idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shared_expert").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shared_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("residual").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(ge::Infer).SetInferDataType(ge::InferType);
        AICore().SetTiling(optiling::Tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MoeCombineGatedDecodeLocalLM);
} // namespace ops
