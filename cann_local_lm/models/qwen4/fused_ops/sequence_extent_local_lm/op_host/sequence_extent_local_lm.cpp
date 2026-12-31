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

struct EpairExtentTiling {
    uint32_t version;
    uint32_t reserved;
};
static_assert(sizeof(EpairExtentTiling) == 8U, "EpairExtentTiling must be 8-byte aligned");

namespace {
ge::graphStatus InferExtent(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("SequenceExtentLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!c->GetInputShape(0) || !c->GetInputShape(1) || !c->GetOutputShape(0) || !c->GetOutputShape(1) ||
        *c->GetInputShape(0) != gert::Shape({1}) || *c->GetInputShape(1) != gert::Shape({1})) {
        OP_LOGE(c, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *c->GetOutputShape(0) = gert::Shape({1});
    *c->GetOutputShape(1) = gert::Shape({2});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferExtentType(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("SequenceExtentLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (c->GetInputDataType(0) != ge::DT_INT32 || c->GetInputDataType(1) != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 inputs");
        return ge::GRAPH_FAILED;
    }
    if (c->SetOutputDataType(0, ge::DT_INT32) != ge::GRAPH_SUCCESS ||
        c->SetOutputDataType(1, ge::DT_INT32) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileExtent(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        const auto* in = c->GetInputDesc(i);
        const auto* out = c->GetOutputDesc(i);
        if (!in || !out || in->GetDataType() != ge::DT_INT32 || out->GetDataType() != ge::DT_INT32 ||
            in->GetStorageFormat() != ge::FORMAT_ND || out->GetStorageFormat() != ge::FORMAT_ND ||
            !c->GetInputShape(i) || c->GetInputShape(i)->GetStorageShape() != gert::Shape({1}) ||
            !c->GetOutputShape(i) || c->GetOutputShape(i)->GetStorageShape() != gert::Shape({i + 1})) {
            OP_LOGE(c, "invalid input or output shape, dtype, or format");
            return ge::GRAPH_FAILED;
        }
    }
    auto* tile = c->GetTilingData<EpairExtentTiling>();
    auto* ws = c->GetWorkspaceSizes(1);
    if (!tile || !ws) {
        OP_LOGE(c, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *tile = {};
    tile->version = 1U;
    tile->reserved = 0U;
    ws[0] = 0U;
    if (c->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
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
class SequenceExtentLocalLM : public OpDef {
public:
    explicit SequenceExtentLocalLM(const char* name) : OpDef(name)
    {
        Input("start").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("live").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        SetInferShape(InferExtent).SetInferDataType(InferExtentType);
        AICore().SetTiling(TileExtent).AddConfig("kirinx90");
    }
};
OP_ADD(SequenceExtentLocalLM);
} // namespace ops
