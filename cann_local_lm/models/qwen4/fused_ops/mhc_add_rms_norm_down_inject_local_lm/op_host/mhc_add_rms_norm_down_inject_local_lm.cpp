// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/mhc_add_rms_norm_down_inject_tiling.h"

#include <cmath>
#include <cstdint>

namespace {
constexpr int64_t kMinRows = 32;
constexpr int64_t kMaxRows = 8192;
constexpr int64_t kRowAlign = 32;
constexpr int64_t kHidden = 2048;
constexpr int64_t kWidth = 8192;
constexpr int64_t kActDim = 256;
constexpr int64_t kGateStride = 16;
constexpr int64_t kDownKTiles = 32;
constexpr int64_t kDownTileElems = 69632;

bool ReadHasResidual(const gert::RuntimeAttrs* attrs, bool& hasResidual)
{
    if (attrs == nullptr) {
        hasResidual = true;
        return true;
    }
    const auto* val = attrs->GetInt(1);
    if (val == nullptr) {
        hasResidual = true;
        return true;
    }
    if ((*val != 0) && (*val != 1)) {
        return false;
    }
    hasResidual = (*val != 0);
    return true;
}

bool ValidLastLiveRow(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return false;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

bool ValidInputs(const gert::Shape* residual, const gert::Shape* gain, const gert::Shape* wDown,
                 const gert::Shape* lastLiveRow, const gert::Shape* delta, const gert::Shape* prevGates,
                 bool hasResidual, int64_t& rows)
{
    if ((residual == nullptr) || (gain == nullptr) || (wDown == nullptr) || !ValidLastLiveRow(lastLiveRow)) {
        return false;
    }
    if ((residual->GetDimNum() != 2) || (residual->GetDim(1) != kWidth)) {
        return false;
    }
    const int64_t m = residual->GetDim(0);
    if ((m < kMinRows) || (m > kMaxRows) || ((m % kRowAlign) != 0)) {
        return false;
    }
    if ((*gain != gert::Shape({kWidth})) || (*wDown != gert::Shape({kDownKTiles, kDownTileElems}))) {
        return false;
    }
    if (hasResidual) {
        if ((delta == nullptr) || (prevGates == nullptr) || (*delta != gert::Shape({m, kHidden})) ||
            (*prevGates != gert::Shape({m, kGateStride}))) {
            return false;
        }
    } else {
        if ((delta != nullptr) && (*delta != gert::Shape({m, kHidden}))) {
            return false;
        }
        if ((prevGates != nullptr) && (*prevGates != gert::Shape({m, kGateStride}))) {
            return false;
        }
    }
    rows = m;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcAddRmsNormDownInjectLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    bool hasResidual = true;
    int64_t rows = 0;
    auto* updated = context->GetOutputShape(0);
    auto* normalized = context->GetOutputShape(1);
    auto* hcAct = context->GetOutputShape(2);
    auto* postGates = context->GetOutputShape(3);
    if (!ReadHasResidual(context->GetAttrs(), hasResidual) ||
        !ValidInputs(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                     context->GetInputShape(3), context->GetOptionalInputShape(4), context->GetOptionalInputShape(5),
                     hasResidual, rows) ||
        (updated == nullptr) || (normalized == nullptr) || (hcAct == nullptr) || (postGates == nullptr)) {
        OP_LOGE(context, "invalid input shapes or attributes");
        return ge::GRAPH_FAILED;
    }
    *updated = hasResidual ? gert::Shape({rows, kWidth}) : gert::Shape({1, 1});
    *normalized = gert::Shape({rows, kWidth});
    *hcAct = gert::Shape({rows, kActDim});
    *postGates = gert::Shape({rows, kGateStride});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcAddRmsNormDownInjectLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    bool hasResidual = true;
    if (!ReadHasResidual(context->GetAttrs(), hasResidual)) {
        OP_LOGE(context, "invalid has_residual attribute");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 required input");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetInputDataType(3) != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 last_live_row");
        return ge::GRAPH_FAILED;
    }
    const auto deltaType = context->GetOptionalInputDataType(4);
    const auto prevGatesType = context->GetOptionalInputDataType(5);
    if (hasResidual) {
        if ((deltaType != ge::DT_FLOAT16) || (prevGatesType != ge::DT_FLOAT16)) {
            OP_LOGE(context, "expected DT_FLOAT16 delta and prev_gates when has_residual != 0");
            return ge::GRAPH_FAILED;
        }
    } else {
        if (((deltaType != ge::DT_UNDEFINED) && (deltaType != ge::DT_FLOAT16)) ||
            ((prevGatesType != ge::DT_UNDEFINED) && (prevGatesType != ge::DT_FLOAT16))) {
            OP_LOGE(context, "expected DT_FLOAT16 optional delta and prev_gates");
            return ge::GRAPH_FAILED;
        }
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
        if (context->SetOutputDataType(i, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
            OP_LOGE(context, "SetOutputDataType failed");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* eps = (attrs != nullptr) ? attrs->GetFloat(0) : nullptr;
    bool hasResidual = true;
    if ((eps == nullptr) || !(std::isfinite(*eps) && (*eps > 0.0f)) || !ReadHasResidual(attrs, hasResidual)) {
        OP_LOGE(context, "invalid epsilon or has_residual attribute");
        return ge::GRAPH_FAILED;
    }
    const auto* residual = context->GetInputShape(0);
    const auto* gain = context->GetInputShape(1);
    const auto* wDown = context->GetInputShape(2);
    const auto* lastLiveRow = context->GetInputShape(3);
    const auto* delta = context->GetOptionalInputShape(4);
    const auto* prevGates = context->GetOptionalInputShape(5);
    auto* tile = context->GetTilingData<MhcAddRmsNormDownInjectTiling>();
    int64_t rows = 0;
    if ((residual == nullptr) || (gain == nullptr) || (wDown == nullptr) || (lastLiveRow == nullptr) ||
        (tile == nullptr) ||
        !ValidInputs(&residual->GetStorageShape(), &gain->GetStorageShape(), &wDown->GetStorageShape(),
                     &lastLiveRow->GetStorageShape(), (delta != nullptr) ? &delta->GetStorageShape() : nullptr,
                     (prevGates != nullptr) ? &prevGates->GetStorageShape() : nullptr, hasResidual, rows)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *tile = {};
    tile->rows = static_cast<uint32_t>(rows);
    tile->epsilon = *eps;
    tile->hasResidual = hasResidual ? 1U : 0U;
    tile->reserved = 0U;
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
class MhcAddRmsNormDownInjectLocalLM : public OpDef {
public:
    explicit MhcAddRmsNormDownInjectLocalLM(const char* name) : OpDef(name)
    {
        Input("residual").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("w_down").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("delta").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("prev_gates").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("updated").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("normalized").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("hc_act").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("post_gates").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        Attr("has_residual").AttrType(OPTIONAL).Int(1);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(MhcAddRmsNormDownInjectLocalLM);
} // namespace ops
