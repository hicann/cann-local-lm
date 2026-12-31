// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/moe_router_shared_swiglu_tiling.h"

#include <cstdint>

namespace {
constexpr int64_t kMinRows = 128;
constexpr int64_t kMaxRows = 8192;
constexpr int64_t kRowAlign = 128;
constexpr int64_t kK = 2048;
constexpr int64_t kExperts = 256;
constexpr int64_t kMid = 512;
constexpr int64_t kGateCols = 16;
constexpr int64_t kSelected = 8;

bool ReadMode(const gert::RuntimeAttrs* attrs, uint32_t& mode)
{
    if (attrs == nullptr) {
        mode = 1U;
        return true;
    }
    const auto* val = attrs->GetInt(0);
    if (val == nullptr) {
        mode = 1U;
        return true;
    }
    if ((*val != 0) && (*val != 1)) {
        return false;
    }
    mode = static_cast<uint32_t>(*val);
    return true;
}

bool ValidLastLiveRow(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return false;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

bool ValidDecodeNzSharedWeight(const gert::Shape* w)
{
    if (w == nullptr) {
        return false;
    }
    return (*w == gert::Shape({kK, kMid})) || (*w == gert::Shape({32, 32, 64, 16})) || (*w == gert::Shape({kK * kMid}));
}

bool ValidDecodeNzSharedDownWeight(const gert::Shape* w)
{
    if (w == nullptr) {
        return false;
    }
    return (*w == gert::Shape({kMid, kK})) || (*w == gert::Shape({32, 128, 16, 16})) ||
           (*w == gert::Shape({kMid * kK}));
}

bool ValidInputs(const gert::Shape* x, const gert::Shape* routerW, const gert::Shape* sharedGateW,
                 const gert::Shape* sharedUpW, const gert::Shape* sharedGateLogitW, const gert::Shape* sharedDownW,
                 const gert::Shape* lastLiveRow, int64_t& rows)
{
    if ((x == nullptr) || (routerW == nullptr) || (sharedGateW == nullptr) || (sharedUpW == nullptr) ||
        (sharedGateLogitW == nullptr) || (sharedDownW == nullptr) || !ValidLastLiveRow(lastLiveRow)) {
        return false;
    }
    if ((x->GetDimNum() != 2) || (x->GetDim(1) != kK)) {
        return false;
    }
    const int64_t m = x->GetDim(0);
    if ((m < kMinRows) || (m > kMaxRows) || ((m % kRowAlign) != 0)) {
        return false;
    }
    if ((*routerW != gert::Shape({kK, kExperts})) || !ValidDecodeNzSharedWeight(sharedGateW) ||
        !ValidDecodeNzSharedWeight(sharedUpW) || (*sharedGateLogitW != gert::Shape({kK, kGateCols})) ||
        !ValidDecodeNzSharedDownWeight(sharedDownW)) {
        return false;
    }
    rows = m;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeRouterSharedSwigluLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    int64_t rows = 0;
    auto* selectedIds = context->GetOutputShape(0);
    auto* selectedProb = context->GetOutputShape(1);
    auto* sharedDown = context->GetOutputShape(2);
    auto* sharedGate = context->GetOutputShape(3);
    if (!ValidInputs(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                     context->GetInputShape(3), context->GetInputShape(4), context->GetInputShape(5),
                     context->GetInputShape(6), rows) ||
        (selectedIds == nullptr) || (selectedProb == nullptr) || (sharedDown == nullptr) || (sharedGate == nullptr)) {
        OP_LOGE(context, "invalid input shapes");
        return ge::GRAPH_FAILED;
    }
    *selectedIds = gert::Shape({rows, kSelected});
    *selectedProb = gert::Shape({rows, kSelected});
    *sharedDown = gert::Shape({rows, kK});
    *sharedGate = gert::Shape({rows, 1});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MoeRouterSharedSwigluLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetInputDataType(6) != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 last_live_row");
        return ge::GRAPH_FAILED;
    }
    if ((context->SetOutputDataType(0, ge::DT_INT32) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(1, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(2, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(3, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS)) {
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
    uint32_t mode = 1U;
    if (!ReadMode(context->GetAttrs(), mode)) {
        OP_LOGE(context, "invalid mode attribute");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* routerW = context->GetInputShape(1);
    const auto* sharedGateW = context->GetInputShape(2);
    const auto* sharedUpW = context->GetInputShape(3);
    const auto* sharedGateLogitW = context->GetInputShape(4);
    const auto* sharedDownW = context->GetInputShape(5);
    const auto* lastLiveRow = context->GetInputShape(6);
    auto* tile = context->GetTilingData<MoeRouterSharedSwigluTiling>();
    int64_t rows = 0;
    if ((x == nullptr) || (routerW == nullptr) || (sharedGateW == nullptr) || (sharedUpW == nullptr) ||
        (sharedGateLogitW == nullptr) || (sharedDownW == nullptr) || (lastLiveRow == nullptr) || (tile == nullptr) ||
        !ValidInputs(&x->GetStorageShape(), &routerW->GetStorageShape(), &sharedGateW->GetStorageShape(),
                     &sharedUpW->GetStorageShape(), &sharedGateLogitW->GetStorageShape(),
                     &sharedDownW->GetStorageShape(), &lastLiveRow->GetStorageShape(), rows)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *tile = {};
    tile->m = static_cast<uint32_t>(rows);
    tile->mode = mode;
    tile->reserved0 = 0U;
    tile->reserved1 = 0U;
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(0U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0ULL;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class MoeRouterSharedSwigluLocalLM : public OpDef {
public:
    explicit MoeRouterSharedSwigluLocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("router_w").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shared_gate_w").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shared_up_w").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shared_gate_logit_w").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shared_down_w").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("selected_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("selected_prob").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("shared_down").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("shared_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("mode").AttrType(OPTIONAL).Int(1);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(MoeRouterSharedSwigluLocalLM);
} // namespace ops
