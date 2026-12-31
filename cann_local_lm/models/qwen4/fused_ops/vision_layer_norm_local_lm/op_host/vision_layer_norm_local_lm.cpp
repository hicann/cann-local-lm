// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/vision_layer_norm_tiling.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr int64_t kMaxRows = 65536;
constexpr int64_t kMinDim = 64;
constexpr int64_t kMaxDim = 2048;
constexpr int64_t kDimAlign = 64;
constexpr float kDefaultEps = 1.0e-6f;

bool ValidOptionalCtrl(const gert::Shape* ctrl)
{
    if (ctrl == nullptr) {
        return true;
    }
    return (ctrl->GetDimNum() == 1U) && (ctrl->GetDim(0) >= 1);
}

bool ValidShapes(const gert::Shape& x, const gert::Shape& gamma, const gert::Shape& beta, const gert::Shape* ctrl)
{
    if ((x.GetDimNum() != 2U) || (gamma.GetDimNum() != 1U) || (beta.GetDimNum() != 1U) || !ValidOptionalCtrl(ctrl)) {
        return false;
    }
    const int64_t m = x.GetDim(0);
    const int64_t d = x.GetDim(1);
    if ((m <= 0) || (m > kMaxRows) || (d < kMinDim) || (d > kMaxDim) || ((d % kDimAlign) != 0)) {
        return false;
    }
    if ((gamma.GetDim(0) != d) || (beta.GetDim(0) != d)) {
        return false;
    }
    return m <= (std::numeric_limits<int64_t>::max() / d / static_cast<int64_t>(sizeof(uint16_t)));
}

bool ReadEpsilon(const gert::RuntimeAttrs* attrs, float& epsilon)
{
    epsilon = kDefaultEps;
    if (attrs == nullptr) {
        return true;
    }
    const auto* val = attrs->GetFloat(0);
    if (val != nullptr) {
        epsilon = *val;
    }
    return std::isfinite(epsilon) && (epsilon > 0.0f);
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VisionLayerNormLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* x = context->GetInputShape(0);
    const auto* gamma = context->GetInputShape(1);
    const auto* beta = context->GetInputShape(2);
    const auto* ctrl = context->GetOptionalInputShape(3);
    auto* y = context->GetOutputShape(0);
    if ((x == nullptr) || (gamma == nullptr) || (beta == nullptr) || (y == nullptr) ||
        !ValidShapes(*x, *gamma, *beta, ctrl)) {
        OP_LOGE(context, "Expected x [M,D] FP16, gamma/beta [D] FP32 with D in [64,2048] multiple of 64");
        return ge::GRAPH_FAILED;
    }
    *y = *x;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VisionLayerNormLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if ((context->GetInputDataType(0) != ge::DT_FLOAT16) || (context->GetInputDataType(1) != ge::DT_FLOAT) ||
        (context->GetInputDataType(2) != ge::DT_FLOAT)) {
        OP_LOGE(context, "Expected DT_FLOAT16 x and DT_FLOAT gamma/beta");
        return ge::GRAPH_FAILED;
    }
    const auto ctrlType = context->GetOptionalInputDataType(3);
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
    const auto* gamma = context->GetInputShape(1);
    const auto* beta = context->GetInputShape(2);
    const auto* ctrl = context->GetOptionalInputShape(3);
    const auto* xDesc = context->GetInputDesc(0);
    const auto* gammaDesc = context->GetInputDesc(1);
    const auto* betaDesc = context->GetInputDesc(2);
    const auto* ctrlDesc = context->GetOptionalInputDesc(3);
    const auto* yDesc = context->GetOutputDesc(0);
    auto* plan = context->GetTilingData<VisionLayerNormTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    const gert::Shape* ctrlShape = (ctrl != nullptr) ? &ctrl->GetStorageShape() : nullptr;
    float epsilon = kDefaultEps;
    if ((x == nullptr) || (gamma == nullptr) || (beta == nullptr) || (xDesc == nullptr) || (gammaDesc == nullptr) ||
        (betaDesc == nullptr) || (yDesc == nullptr) || (plan == nullptr) || (workspace == nullptr) ||
        (xDesc->GetDataType() != ge::DT_FLOAT16) || (gammaDesc->GetDataType() != ge::DT_FLOAT) ||
        (betaDesc->GetDataType() != ge::DT_FLOAT) || (yDesc->GetDataType() != ge::DT_FLOAT16) ||
        ((ctrl != nullptr) && ((ctrlDesc == nullptr) || (ctrlDesc->GetDataType() != ge::DT_INT32))) ||
        !ValidShapes(x->GetStorageShape(), gamma->GetStorageShape(), beta->GetStorageShape(), ctrlShape) ||
        !ReadEpsilon(context->GetAttrs(), epsilon)) {
        OP_LOGE(context, "Invalid VisionLayerNormLocalLM tiling inputs");
        return ge::GRAPH_FAILED;
    }

    const auto& xs = x->GetStorageShape();
    plan->mMax = static_cast<uint32_t>(xs.GetDim(0));
    plan->dDim = static_cast<uint32_t>(xs.GetDim(1));
    plan->epsilon = epsilon;
    plan->hasCtrl = (ctrl != nullptr) ? 1U : 0U;

    workspace[0] = 0ULL;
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

class VisionLayerNormLocalLM : public OpDef {
public:
    explicit VisionLayerNormLocalLM(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("gamma").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("beta").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("ctrl").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("epsilon").AttrType(OPTIONAL).Float(kDefaultEps);
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(VisionLayerNormLocalLM);

} // namespace ops
