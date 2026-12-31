// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_contract.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"
#include "../op_kernel/mtp_residual_add_tiling.h"

#include <algorithm>
#include <cstdint>

namespace {
using namespace qwen4_hc;

bool Embedding(const gert::Shape* tensor)
{
    return tensor && tensor->GetDimNum() == 2 && tensor->GetDim(0) >= 1 && tensor->GetDim(0) <= kMaxRows &&
           tensor->GetDim(1) == kHidden;
}

bool ValidOptionalLastLive(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return true;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

ge::graphStatus AddShape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("MtpResidualAddLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* residual = c->GetInputShape(0);
    const auto* embedding = c->GetInputShape(1);
    const auto* lastLiveRow = c->GetOptionalInputShape(2);
    auto* out = c->GetOutputShape(0);
    if (!Embedding(embedding) || !residual || !out || !ValidOptionalLastLive(lastLiveRow) ||
        *residual != gert::Shape({embedding->GetDim(0) * kStreams, kHidden})) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *out = gert::Shape({embedding->GetDim(0), kResidual});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Dtype(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("MtpResidualAddLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (c->GetInputDataType(0) != ge::DT_FLOAT16 || c->GetInputDataType(1) != ge::DT_FLOAT16) {
        OP_LOGE(c, "expected DT_FLOAT16 inputs");
        return ge::GRAPH_FAILED;
    }
    const auto lastLiveDtype = c->GetOptionalInputDataType(2);
    if (lastLiveDtype != ge::DT_UNDEFINED && lastLiveDtype != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    if (c->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* hidden = c->GetInputShape(0);
    const auto* embedding = c->GetInputShape(1);
    const auto* liveShape = c->GetOptionalInputShape(2);
    auto* plan = c->GetTilingData<MtpResidualAddTiling>();
    if (!hidden || !embedding || !plan || !Embedding(&embedding->GetStorageShape()) ||
        hidden->GetStorageShape() != gert::Shape({embedding->GetStorageShape().GetDim(0) * kStreams, kHidden}) ||
        ((liveShape != nullptr) && !ValidOptionalLastLive(&liveShape->GetStorageShape()))) {
        OP_LOGE(c, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const auto* hiddenDesc = c->GetInputDesc(0);
    const auto* embDesc = c->GetInputDesc(1);
    if (hiddenDesc == nullptr || embDesc == nullptr || hiddenDesc->GetDataType() != ge::DT_FLOAT16 ||
        embDesc->GetDataType() != ge::DT_FLOAT16) {
        OP_LOGE(c, "expected DT_FLOAT16 inputs in tiling");
        return ge::GRAPH_FAILED;
    }
    if (liveShape != nullptr) {
        const auto* liveDesc = c->GetOptionalInputDesc(2);
        if (liveDesc == nullptr || liveDesc->GetDataType() != ge::DT_INT32) {
            OP_LOGE(c, "expected DT_INT32 for optional last_live_row in tiling");
            return ge::GRAPH_FAILED;
        }
    }
    *plan = {
        static_cast<uint32_t>(embedding->GetStorageShape().GetDim(0)),
        (liveShape != nullptr) ? 1U : 0U,
    };
    const uint32_t wantBlocks = std::min(8U, plan->rows);
    if (c->SetBlockDim(std::min(coreNum, wantBlocks)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = c->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(c, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class MtpResidualAddLocalLM : public OpDef {
public:
    explicit MtpResidualAddLocalLM(const char* name) : OpDef(name)
    {
        Input("hidden").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("token").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("residual").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(AddShape).SetInferDataType(Dtype);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(MtpResidualAddLocalLM);
} // namespace ops
