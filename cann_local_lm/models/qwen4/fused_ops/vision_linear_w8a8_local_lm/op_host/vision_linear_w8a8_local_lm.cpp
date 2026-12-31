// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/vision_linear_w8a8_tiling.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"

#include <cstdint>
#include <limits>

namespace {

constexpr int64_t kMaxRows = 65536;
constexpr int64_t kMinDim = 128;
constexpr int64_t kMaxDim = 8192;
constexpr int64_t kDimAlign = 128;

bool ReadLinearAttrs(const gert::RuntimeAttrs* attrs, int64_t& actMode, int64_t& rowDiv, int64_t& groupK)
{
    actMode = 0;
    rowDiv = 1;
    groupK = 128;
    if (attrs == nullptr) {
        return true;
    }
    const auto* pAct = attrs->GetInt(0);
    const auto* pRowDiv = attrs->GetInt(1);
    const auto* pGroupK = attrs->GetInt(2);
    if (pAct != nullptr) {
        actMode = *pAct;
    }
    if (pRowDiv != nullptr) {
        rowDiv = *pRowDiv;
    }
    if (pGroupK != nullptr) {
        groupK = *pGroupK;
    }
    const bool validGroup = (groupK == 0) || ((groupK >= kDimAlign) && ((groupK % kDimAlign) == 0));
    return (actMode >= 0) && (actMode <= 3) && ((rowDiv == 1) || (rowDiv == 4)) && validGroup;
}

bool ComputeTotalElems(const gert::Shape& s, int64_t& elems)
{
    if (s.GetDimNum() == 0U) {
        return false;
    }
    int64_t prod = 1;
    for (size_t i = 0U; i < s.GetDimNum(); ++i) {
        const int64_t d = s.GetDim(i);
        if (d <= 0) {
            return false;
        }
        if (prod > std::numeric_limits<int64_t>::max() / d) {
            return false;
        }
        prod *= d;
    }
    elems = prod;
    return true;
}

bool ResolveAndValidate(const gert::Shape& x, const gert::Shape& w, const gert::Shape& wScale, const gert::Shape& bias,
                        const gert::Shape* addSrc, const gert::Shape* ctrl, int64_t actMode, int64_t rowDiv,
                        int64_t groupK, int64_t& mMax, int64_t& kDim, int64_t& nDim)
{
    if ((x.GetDimNum() != 2U) || (wScale.GetDimNum() != 1U) || (bias.GetDimNum() != 1U)) {
        return false;
    }
    if ((ctrl != nullptr) && ((ctrl->GetDimNum() != 1U) || (ctrl->GetDim(0) < 1))) {
        return false;
    }

    nDim = bias.GetDim(0);
    if ((wScale.GetDim(0) != nDim) || (nDim < kMinDim) || (nDim > kMaxDim) || ((nDim % kDimAlign) != 0)) {
        return false;
    }

    int64_t wElems = 0;
    if (!ComputeTotalElems(w, wElems) || ((wElems % nDim) != 0)) {
        return false;
    }
    kDim = wElems / nDim;
    if ((kDim < kMinDim) || (kDim > kMaxDim) || ((kDim % kDimAlign) != 0)) {
        return false;
    }
    if (!((groupK == 0) || (groupK == kDimAlign) || (groupK >= kDim))) {
        return false;
    }

    const int64_t x0 = x.GetDim(0);
    const int64_t x1 = x.GetDim(1);
    if ((x0 <= 0) || (x1 <= 0)) {
        return false;
    }
    if (x1 == kDim) {
        mMax = x0;
    } else if ((rowDiv == 4) && ((x0 % 4) == 0) && (x1 == (kDim / 4))) {
        mMax = x0 / 4;
    } else {
        return false;
    }

    if ((mMax <= 0) || (mMax > kMaxRows)) {
        return false;
    }
    if (actMode == 3) {
        if ((addSrc == nullptr) || (addSrc->GetDimNum() != 2U) || (addSrc->GetDim(0) != mMax) ||
            (addSrc->GetDim(1) != nDim)) {
            return false;
        }
    }
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VisionLinearW8a8LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* wScale = context->GetInputShape(2);
    const auto* bias = context->GetInputShape(3);
    const auto* addSrc = context->GetOptionalInputShape(4);
    const auto* ctrl = context->GetOptionalInputShape(5);
    auto* y = context->GetOutputShape(0);
    int64_t actMode = 0;
    int64_t rowDiv = 1;
    int64_t groupK = 128;
    int64_t mMax = 0;
    int64_t kDim = 0;
    int64_t nDim = 0;
    if ((x == nullptr) || (w == nullptr) || (wScale == nullptr) || (bias == nullptr) || (y == nullptr) ||
        !ReadLinearAttrs(context->GetAttrs(), actMode, rowDiv, groupK) ||
        !ResolveAndValidate(*x, *w, *wScale, *bias, addSrc, ctrl, actMode, rowDiv, groupK, mMax, kDim, nDim)) {
        OP_LOGE(context, "Invalid VisionLinearW8a8LocalLM input shapes or attributes");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({mMax, nDim});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VisionLinearW8a8LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if ((context->GetInputDataType(0) != ge::DT_FLOAT16) || (context->GetInputDataType(1) != ge::DT_INT8) ||
        (context->GetInputDataType(2) != ge::DT_UINT64) || (context->GetInputDataType(3) != ge::DT_FLOAT)) {
        OP_LOGE(context, "Expected DT_FLOAT16 x, DT_INT8 w_nz, DT_UINT64 w_scale, DT_FLOAT bias");
        return ge::GRAPH_FAILED;
    }
    const auto addType = context->GetOptionalInputDataType(4);
    if ((addType != ge::DT_UNDEFINED) && (addType != ge::DT_FLOAT16)) {
        OP_LOGE(context, "Expected DT_FLOAT16 for optional add_src");
        return ge::GRAPH_FAILED;
    }
    const auto ctrlType = context->GetOptionalInputDataType(5);
    if ((ctrlType != ge::DT_UNDEFINED) && (ctrlType != ge::DT_INT32)) {
        OP_LOGE(context, "Expected DT_INT32 for optional ctrl");
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, ge::DT_FLOAT16);
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* wScale = context->GetInputShape(2);
    const auto* bias = context->GetInputShape(3);
    const auto* addSrc = context->GetOptionalInputShape(4);
    const auto* ctrl = context->GetOptionalInputShape(5);
    int64_t actMode = 0;
    int64_t rowDiv = 1;
    int64_t groupK = 128;
    int64_t mMax = 0;
    int64_t kDim = 0;
    int64_t nDim = 0;
    if ((x == nullptr) || (w == nullptr) || (wScale == nullptr) || (bias == nullptr) ||
        !ReadLinearAttrs(context->GetAttrs(), actMode, rowDiv, groupK) ||
        !ResolveAndValidate(x->GetStorageShape(), w->GetStorageShape(), wScale->GetStorageShape(),
                            bias->GetStorageShape(), (addSrc != nullptr) ? &addSrc->GetStorageShape() : nullptr,
                            (ctrl != nullptr) ? &ctrl->GetStorageShape() : nullptr, actMode, rowDiv, groupK, mMax, kDim,
                            nDim)) {
        OP_LOGE(context, "Invalid VisionLinearW8a8LocalLM tiling shapes");
        return ge::GRAPH_FAILED;
    }
    auto* plan = context->GetTilingData<VisionLinearW8a8Tiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    if ((plan == nullptr) || (ws == nullptr)) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->mMax = static_cast<uint32_t>(mMax);
    plan->kDim = static_cast<uint32_t>(kDim);
    plan->nDim = static_cast<uint32_t>(nDim);
    plan->actMode = static_cast<uint32_t>(actMode);
    plan->rowDiv = static_cast<uint32_t>(rowDiv);
    plan->hasCtrl = (ctrl != nullptr) ? 1U : 0U;
    plan->groupK = static_cast<uint32_t>(groupK);
    plan->reserved = 0U;
    ws[0] = 0U;
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    const uint64_t tKey = ((groupK == 0) || (groupK >= kDim)) ? 1ULL : 0ULL;
    if (context->SetTilingKey(tKey) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {
class VisionLinearW8a8LocalLM : public OpDef {
public:
    explicit VisionLinearW8a8LocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("w_nz").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("w_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("add_src").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("ctrl").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("act_mode").AttrType(OPTIONAL).Int(0);
        Attr("row_div").AttrType(OPTIONAL).Int(1);
        Attr("group_k").AttrType(OPTIONAL).Int(128);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(VisionLinearW8a8LocalLM);
} // namespace ops
