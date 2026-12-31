// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_mix_host.h"
#include "qwen4_host_utils.h"
#include <algorithm>
#include <cmath>

namespace {
using namespace qwen4_hc;
using namespace qwen4_hc::host;

struct BlockShapes {
    const gert::Shape* residual;
    const gert::Shape* layer;
    const gert::Shape* gatesIn;
    const gert::Shape* gain;
    const gert::Shape* downInject;
    const gert::Shape* up;
};

bool ValidDownInjectShape(const gert::Shape* s) { return (s != nullptr) && (*s == gert::Shape({32, 69632})); }

bool ValidUpShape(const gert::Shape* s) { return (s != nullptr) && (*s == gert::Shape({512, 256, 16})); }

bool ValidBlockNarrow(const BlockShapes& s)
{
    if (!s.residual || !s.layer || !s.gatesIn || !s.gain || !s.downInject || !s.up || s.residual->GetDimNum() != 2 ||
        s.layer->GetDimNum() != 2 || s.gatesIn->GetDimNum() != 2 || s.gain->GetDimNum() != 1) {
        return false;
    }
    const auto rows = s.residual->GetDim(0);
    return rows >= 1 && rows <= 4 && s.residual->GetDim(1) == kResidual && *s.layer == gert::Shape({rows, kHidden}) &&
           *s.gatesIn == gert::Shape({rows, kGateStride}) && *s.gain == gert::Shape({kResidual}) &&
           ValidDownInjectShape(s.downInject) && ValidUpShape(s.up);
}

ge::graphStatus BlockNarrowShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcBlockQuantDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const BlockShapes shapes{context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                             context->GetInputShape(3), context->GetInputShape(4), context->GetInputShape(5)};
    auto* updated = context->GetOutputShape(0);
    auto* mixed = context->GetOutputShape(1);
    auto* gates = context->GetOutputShape(2);
    auto* codes = context->GetOutputShape(3);
    auto* scale = context->GetOutputShape(4);
    if (!updated || !mixed || !gates || !codes || !scale || !ValidBlockNarrow(shapes)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    const auto rows = shapes.residual->GetDim(0);
    *updated = gert::Shape({rows, kResidual});
    *mixed = gert::Shape({rows, kHidden});
    *gates = gert::Shape({rows, kGateStride});
    *codes = gert::Shape({rows, kHidden});
    *scale = gert::Shape({rows});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BlockNarrowDtype(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcBlockQuantDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 6; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    if (HalfOutputs<3>(context) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(3, ge::DT_INT8) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(4, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BlockNarrowTile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* r = context->GetInputShape(0);
    const auto* l = context->GetInputShape(1);
    const auto* g = context->GetInputShape(2);
    const auto* gain = context->GetInputShape(3);
    const auto* di = context->GetInputShape(4);
    const auto* up = context->GetInputShape(5);
    const auto* attrs = context->GetAttrs();
    const auto* epsilon = attrs ? attrs->GetFloat(0) : nullptr;
    auto* spec = context->GetTilingData<Qwen4HcTiling>();
    if (!r || !l || !g || !gain || !di || !up || !epsilon || !(std::isfinite(*epsilon) && *epsilon > 0.0f) || !spec) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const BlockShapes shapes{&r->GetStorageShape(),    &l->GetStorageShape(),  &g->GetStorageShape(),
                             &gain->GetStorageShape(), &di->GetStorageShape(), &up->GetStorageShape()};
    if (!ValidBlockNarrow(shapes)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const auto* fp32Mix = attrs->GetInt(1);
    const auto* hasResidual = attrs->GetInt(2);
    const auto* emitA8 = attrs->GetInt(3);
    if ((fp32Mix && (*fp32Mix != 0 && *fp32Mix != 1)) || (hasResidual && (*hasResidual != 0 && *hasResidual != 1)) ||
        (emitA8 && (*emitA8 != 0 && *emitA8 != 1))) {
        OP_LOGE(context, "invalid boolean attribute value");
        return ge::GRAPH_FAILED;
    }
    uint32_t flags = 0U;
    if (hasResidual && *hasResidual == 0) {
        flags |= 1U;
    }
    if (emitA8 && *emitA8 == 0) {
        flags |= 2U;
    }
    *spec = {static_cast<uint32_t>(r->GetStorageShape().GetDim(0)), *epsilon, fp32Mix && *fp32Mix ? 1U : 0U, flags};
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
class MhcBlockQuantDecodeLocalLM : public OpDef {
public:
    explicit MhcBlockQuantDecodeLocalLM(const char* name);
};

MhcBlockQuantDecodeLocalLM::MhcBlockQuantDecodeLocalLM(const char* name) : OpDef(name)
{
    for (const char* input : {"residual", "layer_output", "gates_in", "gain", "down_inject_weight", "up_weight"}) {
        Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    }
    Output("updated").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("mixed").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("gates").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Output("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Attr("epsilon").AttrType(REQUIRED).Float();
    Attr("fp32_mix").AttrType(OPTIONAL).Int(0);
    Attr("has_residual").AttrType(OPTIONAL).Int(1);
    Attr("emit_a8").AttrType(OPTIONAL).Int(1);
    SetInferShape(BlockNarrowShape).SetInferDataType(BlockNarrowDtype);
    AICore().SetTiling(BlockNarrowTile).AddConfig("kirinx90");
}
OP_ADD(MhcBlockQuantDecodeLocalLM);
} // namespace ops
