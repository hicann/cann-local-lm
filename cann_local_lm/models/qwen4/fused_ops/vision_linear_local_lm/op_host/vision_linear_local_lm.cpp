// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/vision_linear_tiling.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"

#include <cstdint>
#include <limits>

namespace {

constexpr int64_t kMaxRows = 65536;
constexpr int64_t kMinDim = 128;
constexpr int64_t kMaxDim = 8192;
constexpr int64_t kDimAlign = 128;
constexpr int64_t kMaxResidentK = 1536;
constexpr int64_t kMaxSplitKChunks = 18;

bool ReadLinearAttrs(const gert::RuntimeAttrs* attrs, int64_t& actMode, int64_t& rowDiv)
{
    actMode = 0;
    rowDiv = 1;
    if (attrs == nullptr) {
        return true;
    }
    const auto* pAct = attrs->GetInt(0);
    const auto* pRowDiv = attrs->GetInt(1);
    if (pAct != nullptr) {
        actMode = *pAct;
    }
    if (pRowDiv != nullptr) {
        rowDiv = *pRowDiv;
    }
    return (actMode >= 0) && (actMode <= 3) && ((rowDiv == 1) || (rowDiv == 4));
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

bool ResolveAndValidate(const gert::Shape& x, const gert::Shape& w, const gert::Shape& bias, const gert::Shape* addSrc,
                        const gert::Shape* ctrl, int64_t actMode, int64_t rowDiv, int64_t& mMax, int64_t& kDim,
                        int64_t& nDim)
{
    if ((x.GetDimNum() != 2U) || (bias.GetDimNum() != 1U)) {
        return false;
    }
    if ((ctrl != nullptr) && ((ctrl->GetDimNum() != 1U) || (ctrl->GetDim(0) < 1))) {
        return false;
    }

    nDim = bias.GetDim(0);
    if ((nDim < kMinDim) || (nDim > kMaxDim) || ((nDim % kDimAlign) != 0)) {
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
    const int64_t maxDim = (kDim > nDim) ? kDim : nDim;
    if (mMax > (std::numeric_limits<int64_t>::max() / maxDim / static_cast<int64_t>(sizeof(uint16_t)))) {
        return false;
    }
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VisionLinearLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* bias = context->GetInputShape(2);
    const auto* addSrc = context->GetOptionalInputShape(3);
    const auto* ctrl = context->GetOptionalInputShape(4);
    auto* y = context->GetOutputShape(0);
    int64_t actMode = 0;
    int64_t rowDiv = 1;
    int64_t mMax = 0;
    int64_t kDim = 0;
    int64_t nDim = 0;
    if ((x == nullptr) || (w == nullptr) || (bias == nullptr) || (y == nullptr) ||
        !ReadLinearAttrs(context->GetAttrs(), actMode, rowDiv) ||
        !ResolveAndValidate(*x, *w, *bias, addSrc, ctrl, actMode, rowDiv, mMax, kDim, nDim)) {
        OP_LOGE(context, "Invalid VisionLinearLocalLM input shapes or attributes");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({mMax, nDim});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VisionLinearLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if ((context->GetInputDataType(0) != ge::DT_FLOAT16) || (context->GetInputDataType(1) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(2) != ge::DT_FLOAT)) {
        OP_LOGE(context, "Expected DT_FLOAT16 x/w_nz and DT_FLOAT bias");
        return ge::GRAPH_FAILED;
    }
    const auto addType = context->GetOptionalInputDataType(3);
    if ((addType != ge::DT_UNDEFINED) && (addType != ge::DT_FLOAT16)) {
        OP_LOGE(context, "Expected DT_FLOAT16 for optional add_src");
        return ge::GRAPH_FAILED;
    }
    const auto ctrlType = context->GetOptionalInputDataType(4);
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
    const auto* bias = context->GetInputShape(2);
    const auto* addSrc = context->GetOptionalInputShape(3);
    const auto* ctrl = context->GetOptionalInputShape(4);
    const auto* xDesc = context->GetInputDesc(0);
    const auto* wDesc = context->GetInputDesc(1);
    const auto* biasDesc = context->GetInputDesc(2);
    const auto* addDesc = context->GetOptionalInputDesc(3);
    const auto* ctrlDesc = context->GetOptionalInputDesc(4);
    const auto* yDesc = context->GetOutputDesc(0);
    auto* plan = context->GetTilingData<VisionLinearTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    const gert::Shape* addShape = (addSrc != nullptr) ? &addSrc->GetStorageShape() : nullptr;
    const gert::Shape* ctrlShape = (ctrl != nullptr) ? &ctrl->GetStorageShape() : nullptr;

    int64_t actMode = 0;
    int64_t rowDiv = 1;
    int64_t mMax = 0;
    int64_t kDim = 0;
    int64_t nDim = 0;
    if ((x == nullptr) || (w == nullptr) || (bias == nullptr) || (xDesc == nullptr) || (wDesc == nullptr) ||
        (biasDesc == nullptr) || (yDesc == nullptr) || (plan == nullptr) || (workspace == nullptr) ||
        (xDesc->GetDataType() != ge::DT_FLOAT16) || (wDesc->GetDataType() != ge::DT_FLOAT16) ||
        (biasDesc->GetDataType() != ge::DT_FLOAT) || (yDesc->GetDataType() != ge::DT_FLOAT16) ||
        ((addSrc != nullptr) && ((addDesc == nullptr) || (addDesc->GetDataType() != ge::DT_FLOAT16))) ||
        ((ctrl != nullptr) && ((ctrlDesc == nullptr) || (ctrlDesc->GetDataType() != ge::DT_INT32))) ||
        !ReadLinearAttrs(context->GetAttrs(), actMode, rowDiv) ||
        !ResolveAndValidate(x->GetStorageShape(), w->GetStorageShape(), bias->GetStorageShape(), addShape, ctrlShape,
                            actMode, rowDiv, mMax, kDim, nDim)) {
        OP_LOGE(context, "Invalid VisionLinearLocalLM tiling inputs");
        return ge::GRAPH_FAILED;
    }

    const uint32_t bResident = (kDim <= kMaxResidentK) ? 1U : 0U;
    const int64_t kChunks = kDim / kDimAlign;
    const int64_t numKBlocks = (bResident != 0U) ? 1 : ((kChunks + kMaxSplitKChunks - 1) / kMaxSplitKChunks);
    const int64_t mPad64 = ((mMax + 63) / 64) * 64;

    plan->mMax = static_cast<uint32_t>(mMax);
    plan->kDim = static_cast<uint32_t>(kDim);
    plan->nDim = static_cast<uint32_t>(nDim);
    plan->actMode = static_cast<uint32_t>(actMode);
    plan->rowDiv = static_cast<uint32_t>(rowDiv);
    plan->bResident = bResident;
    plan->hasCtrl = (ctrl != nullptr) ? 1U : 0U;
    plan->reserved = 0U;

    workspace[0] = (numKBlocks > 1) ? (static_cast<size_t>(mPad64) * 128ULL * sizeof(float) + 1024ULL) : 0ULL;

    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(0ULL) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {

class VisionLinearLocalLM : public OpDef {
public:
    explicit VisionLinearLocalLM(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("w_nz").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("add_src").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("ctrl").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("act_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("row_div").AttrType(OPTIONAL).Int(1);
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(VisionLinearLocalLM);

} // namespace ops
