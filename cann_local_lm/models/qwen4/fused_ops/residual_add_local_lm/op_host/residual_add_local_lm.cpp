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
#include <cstdint>

struct NativeAddTiling {
    uint32_t count;
    uint32_t reserved[3];
};

namespace {
bool ResidualShape(const gert::Shape& shape)
{
    if (shape.GetDimNum() != 2 || shape.GetDim(1) != 8192) {
        return false;
    }
    const auto rows = shape.GetDim(0);
    return rows == 1 || rows == 4 || rows == 128 || rows == 256 || rows == 512 || rows == 1024 || rows == 2048 ||
           rows == 4096 || rows == 8192;
}

ge::graphStatus Shape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("ResidualAddLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!c->GetInputShape(0) || !c->GetInputShape(1) || !c->GetOutputShape(0)) {
        OP_LOGE(c, "input or output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto& x = *c->GetInputShape(0);
    if (x != *c->GetInputShape(1) || (x != gert::Shape({1}) && !ResidualShape(x))) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *c->GetOutputShape(0) = x;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Type(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("ResidualAddLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto in0 = c->GetInputDataType(0);
    if ((in0 != ge::DT_FLOAT16 && in0 != ge::DT_INT32) || in0 != c->GetInputDataType(1)) {
        OP_LOGE(c, "invalid or mismatched input data type");
        return ge::GRAPH_FAILED;
    }
    if (c->SetOutputDataType(0, in0) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    if (!c->GetOutputShape(0) || !c->GetOutputDesc(0)) {
        OP_LOGE(c, "output shape or descriptor is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto& y = c->GetOutputShape(0)->GetStorageShape();
    const bool word = y == gert::Shape({1});
    const auto type = word ? ge::DT_INT32 : ge::DT_FLOAT16;
    const auto* d = c->GetOutputDesc(0);
    if ((!word && !ResidualShape(y)) || d->GetStorageFormat() != ge::FORMAT_ND || d->GetDataType() != type) {
        OP_LOGE(c, "invalid output shape, dtype, or format");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        const auto* in = c->GetInputDesc(i);
        if (!in || in->GetStorageFormat() != ge::FORMAT_ND || in->GetDataType() != type || !c->GetInputShape(i) ||
            c->GetInputShape(i)->GetStorageShape() != y) {
            OP_LOGE(c, "invalid input shape, dtype, or format");
            return ge::GRAPH_FAILED;
        }
    }
    auto* t = c->GetTilingData<NativeAddTiling>();
    auto* ws = c->GetWorkspaceSizes(1);
    if (!t || !ws) {
        OP_LOGE(c, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *t = {};
    t->count = word ? 1U : static_cast<uint32_t>(y.GetDim(0)) * 8192U;
    ws[0] = 0U;
    const uint32_t wantBlocks = (t->count > 8192U) ? 4U : 1U;
    if (c->SetBlockDim(std::min(coreNum, wantBlocks)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    if (c->SetTilingKey(0U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class ResidualAddLocalLM : public OpDef {
public:
    explicit ResidualAddLocalLM(const char* name) : OpDef(name)
    {
        Input("x1").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_INT32}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("x2").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_INT32}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_INT32}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        SetInferShape(Shape).SetInferDataType(Type);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(ResidualAddLocalLM);
} // namespace ops
