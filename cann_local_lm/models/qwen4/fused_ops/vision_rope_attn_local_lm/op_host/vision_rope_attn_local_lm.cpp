// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../op_kernel/vision_rope_attn_tiling.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr int64_t kVitHeads = 16;
constexpr int64_t kVitHeadDim = 72;
constexpr int64_t kVitHeadDimPad = 80;
constexpr int64_t kVitHidden = kVitHeads * kVitHeadDim; // 1152
constexpr int64_t kVitQkvDim = 3 * kVitHidden;          // 3456
constexpr int64_t kMaxPatches = 16384;
constexpr float kDefaultScale = 0.11785113019775793f; // 1 / sqrt(72)

bool ValidCosSinShape(const gert::Shape& s, int64_t nMax)
{
    if (s.GetDimNum() == 2U) {
        return (s.GetDim(0) == nMax) && (s.GetDim(1) == kVitHeadDim);
    }
    if (s.GetDimNum() == 3U) {
        return (s.GetDim(0) == nMax) && (s.GetDim(1) == 1) && (s.GetDim(2) == kVitHeadDim);
    }
    return false;
}

bool ValidOptionalCtrl(const gert::Shape* ctrl)
{
    if (ctrl == nullptr) {
        return true;
    }
    return (ctrl->GetDimNum() == 1U) && (ctrl->GetDim(0) >= 1);
}

bool ValidShapes(const gert::Shape& qkv, const gert::Shape& cos, const gert::Shape& sin, const gert::Shape* ctrl,
                 int64_t& nMax)
{
    if ((qkv.GetDimNum() != 2U) || !ValidOptionalCtrl(ctrl)) {
        return false;
    }
    nMax = qkv.GetDim(0);
    if ((nMax < 4) || (nMax > kMaxPatches) || ((nMax % 4) != 0) || (qkv.GetDim(1) != kVitQkvDim)) {
        return false;
    }
    if (!ValidCosSinShape(cos, nMax) || !ValidCosSinShape(sin, nMax)) {
        return false;
    }
    return true;
}

bool ReadScale(const gert::RuntimeAttrs* attrs, float& scale)
{
    scale = kDefaultScale;
    if (attrs == nullptr) {
        return true;
    }
    const auto* val = attrs->GetFloat(0);
    if (val != nullptr) {
        scale = *val;
    }
    return std::isfinite(scale) && (scale > 0.0f);
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VisionRopeAttnLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* qkv = context->GetInputShape(0);
    const auto* cos = context->GetInputShape(1);
    const auto* sin = context->GetInputShape(2);
    const auto* ctrl = context->GetOptionalInputShape(3);
    auto* out = context->GetOutputShape(0);
    int64_t nMax = 0;
    if ((qkv == nullptr) || (cos == nullptr) || (sin == nullptr) || (out == nullptr) ||
        !ValidShapes(*qkv, *cos, *sin, ctrl, nMax)) {
        OP_LOGE(context, "Expected qkv [N,3456] and rope_cos/sin [N,72] (or [N,1,72]) with N divisible by 4");
        return ge::GRAPH_FAILED;
    }
    *out = gert::Shape({nMax, kVitHidden});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("VisionRopeAttnLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if ((context->GetInputDataType(0) != ge::DT_FLOAT16) || (context->GetInputDataType(1) != ge::DT_FLOAT16) ||
        (context->GetInputDataType(2) != ge::DT_FLOAT16)) {
        OP_LOGE(context, "Expected DT_FLOAT16 qkv, rope_cos, rope_sin");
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
    const auto* qkv = context->GetInputShape(0);
    const auto* cos = context->GetInputShape(1);
    const auto* sin = context->GetInputShape(2);
    const auto* ctrl = context->GetOptionalInputShape(3);
    const auto* qkvDesc = context->GetInputDesc(0);
    const auto* cosDesc = context->GetInputDesc(1);
    const auto* sinDesc = context->GetInputDesc(2);
    const auto* ctrlDesc = context->GetOptionalInputDesc(3);
    const auto* outDesc = context->GetOutputDesc(0);
    auto* plan = context->GetTilingData<VisionRopeAttnTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    const gert::Shape* ctrlShape = (ctrl != nullptr) ? &ctrl->GetStorageShape() : nullptr;

    int64_t nMax = 0;
    float scale = kDefaultScale;
    if ((qkv == nullptr) || (cos == nullptr) || (sin == nullptr) || (qkvDesc == nullptr) || (cosDesc == nullptr) ||
        (sinDesc == nullptr) || (outDesc == nullptr) || (plan == nullptr) || (workspace == nullptr) ||
        (qkvDesc->GetDataType() != ge::DT_FLOAT16) || (cosDesc->GetDataType() != ge::DT_FLOAT16) ||
        (sinDesc->GetDataType() != ge::DT_FLOAT16) || (outDesc->GetDataType() != ge::DT_FLOAT16) ||
        ((ctrl != nullptr) && ((ctrlDesc == nullptr) || (ctrlDesc->GetDataType() != ge::DT_INT32))) ||
        !ValidShapes(qkv->GetStorageShape(), cos->GetStorageShape(), sin->GetStorageShape(), ctrlShape, nMax) ||
        !ReadScale(context->GetAttrs(), scale)) {
        OP_LOGE(context, "Invalid VisionRopeAttnLocalLM tiling inputs");
        return ge::GRAPH_FAILED;
    }

    const uint64_t nPad128 = static_cast<uint64_t>(((nMax + 127) / 128) * 128);
    if (nPad128 > std::numeric_limits<uint32_t>::max()) {
        OP_LOGE(context, "nPad128 overflow");
        return ge::GRAPH_FAILED;
    }
    const uint64_t wsElems = 3ULL * static_cast<uint64_t>(kVitHeads) * nPad128 * static_cast<uint64_t>(kVitHeadDimPad);
    if (wsElems > ((std::numeric_limits<size_t>::max() - 1024ULL) / sizeof(uint16_t))) {
        OP_LOGE(context, "Workspace size overflow");
        return ge::GRAPH_FAILED;
    }

    plan->nMax = static_cast<uint32_t>(nMax);
    plan->nPad128 = static_cast<uint32_t>(nPad128);
    plan->scale = scale;
    plan->hasCtrl = (ctrl != nullptr) ? 1U : 0U;

    workspace[0] = static_cast<size_t>(wsElems) * sizeof(uint16_t) + 1024ULL;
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

class VisionRopeAttnLocalLM : public OpDef {
public:
    explicit VisionRopeAttnLocalLM(const char* name) : OpDef(name)
    {
        this->Input("qkv").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("rope_cos").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("rope_sin").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("ctrl").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("scale").AttrType(OPTIONAL).Float(kDefaultScale);
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(VisionRopeAttnLocalLM);

} // namespace ops
