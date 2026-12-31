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
#include "qwen4_gdn_post_tiling.h"

#include <cmath>

namespace {
using namespace qwen4_gdn;

bool ValidRows(int64_t rows)
{
    return (rows >= 1 && rows <= 4) || (rows >= 128 && rows <= kMaxRows && rows % 128 == 0);
}

bool ValidOptionalLastLive(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return true;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

bool ValidInputs(const gert::Shape* recurrent, const gert::Shape* z, const gert::Shape* gain,
                 const gert::Shape* lastLiveRow, int64_t& rows)
{
    if (!recurrent || !z || !gain || !ValidOptionalLastLive(lastLiveRow) || recurrent->GetDimNum() != 3) {
        return false;
    }
    rows = recurrent->GetDim(0);
    return ValidRows(rows) && *recurrent == gert::Shape({rows, kHeads, kHeadWidth}) &&
           *z == gert::Shape({rows, kChannels}) && *gain == gert::Shape({kHeadWidth});
}

ge::graphStatus Shape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GdnRmsNormSiluMulQuantLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* recurrent = context->GetInputShape(0);
    const auto* z = context->GetInputShape(1);
    const auto* gain = context->GetInputShape(2);
    const auto* lastLiveRow = context->GetOptionalInputShape(3);
    auto* a8 = context->GetOutputShape(0);
    auto* scale = context->GetOutputShape(1);
    int64_t rows = 0;
    if (!a8 || !scale || !ValidInputs(recurrent, z, gain, lastLiveRow, rows)) {
        OP_LOGE(context, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *a8 = *z;
    *scale = gert::Shape({rows});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Dtype(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GdnRmsNormSiluMulQuantLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 3; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    const auto lastLiveDtype = context->GetOptionalInputDataType(3);
    if (lastLiveDtype != ge::DT_UNDEFINED && lastLiveDtype != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_INT8) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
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
    const auto* recurrent = context->GetInputShape(0);
    const auto* z = context->GetInputShape(1);
    const auto* gain = context->GetInputShape(2);
    const auto* liveShape = context->GetOptionalInputShape(3);
    const gert::Shape* liveStorage = liveShape ? &liveShape->GetStorageShape() : nullptr;
    const auto* attrs = context->GetAttrs();
    const auto* epsilon = attrs ? attrs->GetFloat(0) : nullptr;
    auto* plan = context->GetTilingData<Qwen4GdnPostTiling>();
    int64_t rows = 0;
    if (!recurrent || !z || !gain || !epsilon || !(std::isfinite(*epsilon) && *epsilon > 0.0f) || !plan ||
        !ValidInputs(&recurrent->GetStorageShape(), &z->GetStorageShape(), &gain->GetStorageShape(), liveStorage,
                     rows)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *plan = {static_cast<uint32_t>(rows), *epsilon, 0U, (liveShape != nullptr) ? 1U : 0U};
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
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
class GdnRmsNormSiluMulQuantLocalLM : public OpDef {
public:
    // NOLINTNEXTLINE(cpp/function-metrics)
    explicit GdnRmsNormSiluMulQuantLocalLM(const char* name) : OpDef(name)
    {
        for (const char* port : {"recurrent", "z", "gain"}) {
            Input(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(Shape).SetInferDataType(Dtype);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(GdnRmsNormSiluMulQuantLocalLM);
} // namespace ops
