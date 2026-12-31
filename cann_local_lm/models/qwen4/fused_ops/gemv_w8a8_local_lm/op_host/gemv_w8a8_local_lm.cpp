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
#include "w8a8_dense_tiling.h"

namespace {
bool Valid(const gert::Shape* x, const gert::Shape* packed, const gert::Shape* bias, const gert::Shape* tokenScale,
           const gert::Shape* weightScale)
{
    if (!x || !packed || !bias || !tokenScale || !weightScale || x->GetDimNum() != 2 || bias->GetDimNum() != 1) {
        return false;
    }
    const int64_t k = x->GetDim(1);
    const int64_t m = x->GetDim(0);
    const int64_t n = bias->GetDim(0);
    return k >= 256 && k <= w8a8::kMaxK && k % 256 == 0 && (n == 256 || n >= 512) && n <= 248320 && n % 16 == 0 &&
           m >= 1 && m <= 4 && *x == gert::Shape({m, k}) && *packed == gert::Shape({n, k}) &&
           *tokenScale == gert::Shape({m}) && *weightScale == gert::Shape({n});
}
} // namespace

namespace optiling {
static ge::graphStatus TileGemv(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* pack = context->GetInputShape(1);
    const auto* bias = context->GetInputShape(2);
    const auto* s1 = context->GetInputShape(3);
    const auto* s2 = context->GetInputShape(4);
    auto* plan = context->GetTilingData<W8a8DenseTiling>();
    if (!x || !pack || !bias || !s1 || !s2 || !plan ||
        !Valid(&x->GetStorageShape(), &pack->GetStorageShape(), &bias->GetStorageShape(), &s1->GetStorageShape(),
               &s2->GetStorageShape())) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const auto n = static_cast<uint32_t>(bias->GetStorageShape().GetDim(0));
    const auto k = static_cast<uint32_t>(x->GetStorageShape().GetDim(1));
    *plan = {static_cast<uint32_t>(x->GetStorageShape().GetDim(0)), n, k, 1U};
    const uint32_t tiles = (plan->n + w8a8::kTileN - 1U) / w8a8::kTileN;
    const uint32_t blocks = n % 256U == 0U ? 1U : std::min({coreNum, w8a8::kMaxCores, tiles});
    if (context->SetBlockDim(blocks) != ge::GRAPH_SUCCESS) {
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
static graphStatus InferShapeGemv(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GemvW8a8LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto* y = context->GetOutputShape(0);
    if (!y || !Valid(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                     context->GetInputShape(3), context->GetInputShape(4))) {
        OP_LOGE(context, "invalid input shape");
        return GRAPH_FAILED;
    }
    *y = gert::Shape({context->GetInputShape(0)->GetDim(0), context->GetInputShape(2)->GetDim(0)});
    return GRAPH_SUCCESS;
}

static graphStatus InferTypeGemv(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GemvW8a8LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != DT_INT8 || context->GetInputDataType(1) != DT_INT8 ||
        context->GetInputDataType(2) != DT_FLOAT16 || context->GetInputDataType(3) != DT_FLOAT ||
        context->GetInputDataType(4) != DT_UINT64) {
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
class GemvW8a8LocalLM : public OpDef {
public:
    explicit GemvW8a8LocalLM(const char* name) : OpDef(name)
    {
        // packed_x2 is the exact compiled FRACTAL_Z byte stream in an opaque INT8 tensor.
        Input("x1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("packed_x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x1_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("x2_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(ge::InferShapeGemv).SetInferDataType(ge::InferTypeGemv);
        AICore().SetTiling(optiling::TileGemv);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(GemvW8a8LocalLM);
} // namespace ops
