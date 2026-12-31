// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/moe_router_dispatch_shared_decode_tiling.h"
#include <algorithm>

namespace {
using namespace qwen4_moe_router_shared_decode;

struct FusedRouterSharedShapes {
    const gert::Shape* x;
    const gert::Shape* routerW;
    const gert::Shape* sharedGateW;
    const gert::Shape* gateW;
    const gert::Shape* upW;
    const gert::Shape* downW;
};

bool ValidInputs(const FusedRouterSharedShapes& s)
{
    if (!s.x || !s.routerW || !s.sharedGateW || !s.gateW || !s.upW || !s.downW || s.x->GetDimNum() != 2) {
        return false;
    }
    const auto rows = s.x->GetDim(0);
    return rows >= 1 && rows <= kMaxRows && s.x->GetDim(1) == kHidden &&
           *s.routerW == gert::Shape({kHidden, kExperts}) && *s.sharedGateW == gert::Shape({kHidden, kSharedCols}) &&
           *s.gateW == gert::Shape({kHidden, kInter}) && *s.upW == gert::Shape({kHidden, kInter}) &&
           *s.downW == gert::Shape({kInter, kHidden});
}

int64_t GetApplySigmoidAttr(const gert::RuntimeAttrs* attrs)
{
    const auto* val = attrs ? attrs->GetInt(0) : nullptr;
    return val ? *val : 1;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeRouterDispatchSharedDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const FusedRouterSharedShapes shapes{context->GetInputShape(0), context->GetInputShape(1),
                                         context->GetInputShape(2), context->GetInputShape(3),
                                         context->GetInputShape(4), context->GetInputShape(5)};
    auto* prob = context->GetOutputShape(0);
    auto* sharedGate = context->GetOutputShape(1);
    auto* expanded = context->GetOutputShape(2);
    auto* rowIdx = context->GetOutputShape(3);
    auto* counts = context->GetOutputShape(4);
    auto* expandedScale = context->GetOutputShape(5);
    auto* shared = context->GetOutputShape(6);
    const int64_t applySig = GetApplySigmoidAttr(context->GetAttrs());
    if (!prob || !sharedGate || !expanded || !rowIdx || !counts || !expandedScale || !shared ||
        (applySig != 0 && applySig != 1) || !ValidInputs(shapes)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    const auto rows = shapes.x->GetDim(0);
    const auto routes = rows * kTopK;
    *prob = gert::Shape({rows, kTopK});
    *sharedGate = gert::Shape({rows, applySig ? 1 : kSharedCols});
    *expanded = gert::Shape({routes, kHidden});
    *rowIdx = gert::Shape({routes});
    *counts = gert::Shape({kExperts});
    *expandedScale = gert::Shape({routes});
    *shared = gert::Shape({rows, kHidden});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeRouterDispatchSharedDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    constexpr ge::DataType kOutTypes[7] = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8,   ge::DT_INT32,
                                           ge::DT_INT64,   ge::DT_FLOAT,   ge::DT_FLOAT16};
    for (uint32_t i = 0U; i < 7U; ++i) {
        if (context->SetOutputDataType(i, kOutTypes[i]) != ge::GRAPH_SUCCESS) {
            OP_LOGE(context, "SetOutputDataType failed");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* routerW = context->GetInputShape(1);
    const auto* sharedGateW = context->GetInputShape(2);
    const auto* gateW = context->GetInputShape(3);
    const auto* upW = context->GetInputShape(4);
    const auto* downW = context->GetInputShape(5);
    auto* spec = context->GetTilingData<MoeRouterDispatchSharedDecodeTiling>();
    const int64_t applySig = GetApplySigmoidAttr(context->GetAttrs());
    if (!x || !routerW || !sharedGateW || !gateW || !upW || !downW || !spec || (applySig != 0 && applySig != 1)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const FusedRouterSharedShapes shapes{&x->GetStorageShape(),           &routerW->GetStorageShape(),
                                         &sharedGateW->GetStorageShape(), &gateW->GetStorageShape(),
                                         &upW->GetStorageShape(),         &downW->GetStorageShape()};
    if (!ValidInputs(shapes)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *spec = {static_cast<uint32_t>(x->GetStorageShape().GetDim(0)), static_cast<uint32_t>(applySig)};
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
} // namespace

namespace ops {
class MoeRouterDispatchSharedDecodeLocalLM : public OpDef {
public:
    explicit MoeRouterDispatchSharedDecodeLocalLM(const char* name);
};

MoeRouterDispatchSharedDecodeLocalLM::MoeRouterDispatchSharedDecodeLocalLM(const char* name) : OpDef(name)
{
    for (const char* input : {"x", "router_weight", "shared_gate_weight", "gate_weight", "up_weight", "down_weight"}) {
        Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    }
    Output("probability").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("shared_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("expanded").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Output("row_idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("counts").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
    Output("expanded_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("shared").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Attr("apply_shared_sigmoid").AttrType(OPTIONAL).Int(1);
    SetInferShape(InferShape).SetInferDataType(InferDataType);
    AICore().SetTiling(TilingFunc).AddConfig("kirinx90");
}
OP_ADD(MoeRouterDispatchSharedDecodeLocalLM);
} // namespace ops
