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
#include "../op_kernel/mtp_dual_rms_norm_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using namespace qwen4_hc;

bool ExtractEmbeddingRows(const gert::Shape* tensor, int64_t& rowsOut)
{
    if (!tensor) {
        return false;
    }
    if (tensor->GetDimNum() == 2) {
        const int64_t r = tensor->GetDim(0);
        if (r >= 1 && r <= static_cast<int64_t>(kMaxRows) && tensor->GetDim(1) == static_cast<int64_t>(kHidden)) {
            rowsOut = r;
            return true;
        }
        return false;
    }
    if (tensor->GetDimNum() == 3) {
        const int64_t b = tensor->GetDim(0);
        const int64_t r = tensor->GetDim(1);
        if (b == 1 && r >= 1 && r <= static_cast<int64_t>(kMaxRows) &&
            tensor->GetDim(2) == static_cast<int64_t>(kHidden)) {
            rowsOut = r;
            return true;
        }
    }
    return false;
}

bool ValidOptionalScalarI32(const gert::Shape* shape)
{
    if (shape == nullptr) {
        return true;
    }
    return (shape->GetDimNum() == 0) || (*shape == gert::Shape({1}));
}

bool ValidOptionalPrevResidual(const gert::Shape* shape)
{
    if (shape == nullptr) {
        return true;
    }
    return (*shape == gert::Shape({1, kResidual})) || (*shape == gert::Shape({kResidual}));
}

bool ResolvePanelBounds(const gert::RuntimeAttrs* attrs, int64_t totalRows, int64_t& rowOffset, int64_t& panelRows)
{
    rowOffset = 0;
    panelRows = totalRows;
    if (attrs != nullptr) {
        const auto* off = attrs->GetInt(1);
        if (off != nullptr) {
            rowOffset = *off;
        }
        const auto* pr = attrs->GetInt(2);
        if (pr != nullptr && *pr > 0) {
            panelRows = *pr;
        }
    }
    if (rowOffset < 0 || panelRows <= 0 || rowOffset >= totalRows || rowOffset + panelRows > totalRows) {
        return false;
    }
    return true;
}

ge::graphStatus PrepareShape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("MtpDualRmsNormLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* residual = c->GetInputShape(0);
    const auto* embedding = c->GetInputShape(1);
    const auto* hiddenGain = c->GetInputShape(2);
    const auto* embeddingGain = c->GetInputShape(3);
    const auto* lastLiveRow = c->GetOptionalInputShape(4);
    const auto* prevResidual = c->GetOptionalInputShape(5);
    const auto* shiftMode = c->GetOptionalInputShape(6);
    auto* hidden = c->GetOutputShape(0);
    auto* token = c->GetOutputShape(1);
    auto* streamLastLive = c->GetOutputShape(2);
    int64_t totalRows = 0;
    if (!ExtractEmbeddingRows(embedding, totalRows) || !residual || !hiddenGain || !embeddingGain || !hidden ||
        !token || !streamLastLive || !ValidOptionalScalarI32(lastLiveRow) || !ValidOptionalPrevResidual(prevResidual) ||
        !ValidOptionalScalarI32(shiftMode) || *residual != gert::Shape({totalRows, kResidual}) ||
        *hiddenGain != gert::Shape({kResidual}) || *embeddingGain != gert::Shape({kHidden})) {
        OP_LOGE(c, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    int64_t rowOffset = 0;
    int64_t panelRows = 0;
    if (!ResolvePanelBounds(c->GetAttrs(), totalRows, rowOffset, panelRows)) {
        OP_LOGE(c, "invalid row_offset / panel_rows attributes");
        return ge::GRAPH_FAILED;
    }
    *hidden = gert::Shape({panelRows * static_cast<int64_t>(kStreams), kHidden});
    *token = gert::Shape({panelRows, kHidden});
    *streamLastLive = gert::Shape({1});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Dtype(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("MtpDualRmsNormLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        if (c->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(c, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    const auto lastLiveDtype = c->GetOptionalInputDataType(4);
    if (lastLiveDtype != ge::DT_UNDEFINED && lastLiveDtype != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    const auto prevResDtype = c->GetOptionalInputDataType(5);
    if (prevResDtype != ge::DT_UNDEFINED && prevResDtype != ge::DT_FLOAT16) {
        OP_LOGE(c, "expected DT_FLOAT16 for optional previous_residual");
        return ge::GRAPH_FAILED;
    }
    const auto shiftModeDtype = c->GetOptionalInputDataType(6);
    if (shiftModeDtype != ge::DT_UNDEFINED && shiftModeDtype != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 for optional shift_mode");
        return ge::GRAPH_FAILED;
    }
    if (c->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS ||
        c->SetOutputDataType(1, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS ||
        c->SetOutputDataType(2, ge::DT_INT32) != ge::GRAPH_SUCCESS) {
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
    const auto* residual = c->GetInputShape(0);
    const auto* embedding = c->GetInputShape(1);
    const auto* hiddenGain = c->GetInputShape(2);
    const auto* embeddingGain = c->GetInputShape(3);
    const auto* liveShape = c->GetOptionalInputShape(4);
    const auto* prevResShape = c->GetOptionalInputShape(5);
    const auto* shiftModeShape = c->GetOptionalInputShape(6);
    auto* plan = c->GetTilingData<MtpDualRmsNormTiling>();
    int64_t totalRows = 0;
    if (!residual || !embedding || !hiddenGain || !embeddingGain || !plan ||
        !ExtractEmbeddingRows(&embedding->GetStorageShape(), totalRows) ||
        residual->GetStorageShape() != gert::Shape({totalRows, kResidual}) ||
        hiddenGain->GetStorageShape() != gert::Shape({kResidual}) ||
        embeddingGain->GetStorageShape() != gert::Shape({kHidden}) ||
        ((liveShape != nullptr) && !ValidOptionalScalarI32(&liveShape->GetStorageShape())) ||
        ((prevResShape != nullptr) && !ValidOptionalPrevResidual(&prevResShape->GetStorageShape())) ||
        ((shiftModeShape != nullptr) && !ValidOptionalScalarI32(&shiftModeShape->GetStorageShape()))) {
        OP_LOGE(c, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
        const auto* desc = c->GetInputDesc(i);
        if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16) {
            OP_LOGE(c, "expected DT_FLOAT16 required input in tiling");
            return ge::GRAPH_FAILED;
        }
    }
    if (liveShape != nullptr) {
        const auto* desc = c->GetOptionalInputDesc(4);
        if (desc == nullptr || desc->GetDataType() != ge::DT_INT32) {
            OP_LOGE(c, "expected DT_INT32 for last_live_row in tiling");
            return ge::GRAPH_FAILED;
        }
    }
    if (prevResShape != nullptr) {
        const auto* desc = c->GetOptionalInputDesc(5);
        if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16) {
            OP_LOGE(c, "expected DT_FLOAT16 for previous_residual in tiling");
            return ge::GRAPH_FAILED;
        }
    }
    if (shiftModeShape != nullptr) {
        const auto* desc = c->GetOptionalInputDesc(6);
        if (desc == nullptr || desc->GetDataType() != ge::DT_INT32) {
            OP_LOGE(c, "expected DT_INT32 for shift_mode in tiling");
            return ge::GRAPH_FAILED;
        }
    }
    const auto* attrs = c->GetAttrs();
    const auto* epsilon = attrs ? attrs->GetFloat(0) : nullptr;
    if (!epsilon || !(std::isfinite(*epsilon) && *epsilon > 0.0f)) {
        OP_LOGE(c, "invalid epsilon attribute");
        return ge::GRAPH_FAILED;
    }
    int64_t rowOffset = 0;
    int64_t panelRows = 0;
    if (!ResolvePanelBounds(attrs, totalRows, rowOffset, panelRows)) {
        OP_LOGE(c, "invalid row_offset / panel_rows in tiling");
        return ge::GRAPH_FAILED;
    }
    plan->totalRows = static_cast<uint32_t>(totalRows);
    plan->epsilon = *epsilon;
    plan->hasLastLiveRow = (liveShape != nullptr) ? 1U : 0U;
    plan->rowOffset = static_cast<uint32_t>(rowOffset);
    plan->panelRows = static_cast<uint32_t>(panelRows);
    plan->hasPreviousResidual = (prevResShape != nullptr) ? 1U : 0U;
    plan->hasShiftMode = (shiftModeShape != nullptr) ? 1U : 0U;
    plan->reserved = 0U;
    const uint32_t wantBlocks = std::min(8U, static_cast<uint32_t>(panelRows));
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
class MtpDualRmsNormLocalLM : public OpDef {
public:
    explicit MtpDualRmsNormLocalLM(const char* name) : OpDef(name)
    {
        for (const char* port : {"residual", "embedding", "hidden_gain", "embedding_gain"}) {
            Input(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("previous_residual").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("shift_mode").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("hidden").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("token").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("stream_last_live").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        Attr("row_offset").AttrType(OPTIONAL).Int(0);
        Attr("panel_rows").AttrType(OPTIONAL).Int(0);
        SetInferShape(PrepareShape).SetInferDataType(Dtype);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(MtpDualRmsNormLocalLM);
} // namespace ops
