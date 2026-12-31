// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/mhc_up_mix_nz_quant_tiling.h"

#include <cstdint>

namespace {
constexpr int64_t kMinRows = 64;
constexpr int64_t kMaxRows = 8192;
constexpr int64_t kRowAlign = 64;
constexpr int64_t kHidden = 2048;
constexpr int64_t kWidth = 8192;
constexpr int64_t kActDim = 256;
constexpr int64_t kNzBlocks = kWidth / 16;

bool ReadEmitA8(const gert::RuntimeAttrs* attrs, bool& emitA8)
{
    if (attrs == nullptr) {
        emitA8 = true;
        return true;
    }
    const auto* val = attrs->GetInt(0);
    if (val == nullptr) {
        emitA8 = true;
        return true;
    }
    if ((*val != 0) && (*val != 1)) {
        return false;
    }
    emitA8 = (*val != 0);
    return true;
}

bool ValidLastLiveRow(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return false;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

bool ValidInputs(const gert::Shape* norm, const gert::Shape* act, const gert::Shape* wUp,
                 const gert::Shape* lastLiveRow, int64_t& rows)
{
    if ((norm == nullptr) || (act == nullptr) || (wUp == nullptr) || !ValidLastLiveRow(lastLiveRow)) {
        return false;
    }
    if ((norm->GetDimNum() != 2) || (norm->GetDim(1) != kWidth)) {
        return false;
    }
    const int64_t m = norm->GetDim(0);
    if ((m < kMinRows) || (m > kMaxRows) || ((m % kRowAlign) != 0)) {
        return false;
    }
    if ((*act != gert::Shape({m, kActDim})) || (*wUp != gert::Shape({kNzBlocks, kActDim, 16}))) {
        return false;
    }
    rows = m;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcUpMixNzQuantLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    int64_t rows = 0;
    auto* mixed = context->GetOutputShape(0);
    auto* codes = context->GetOutputShape(1);
    auto* scale = context->GetOutputShape(2);
    if (!ValidInputs(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                     context->GetInputShape(3), rows) ||
        (mixed == nullptr) || (codes == nullptr) || (scale == nullptr)) {
        OP_LOGE(context, "invalid input shapes");
        return ge::GRAPH_FAILED;
    }
    *mixed = gert::Shape({rows, kHidden});
    *codes = gert::Shape({rows, kHidden});
    *scale = gert::Shape({rows});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MhcUpMixNzQuantLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetInputDataType(3) != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 last_live_row");
        return ge::GRAPH_FAILED;
    }
    if ((context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(1, ge::DT_INT8) != ge::GRAPH_SUCCESS) ||
        (context->SetOutputDataType(2, ge::DT_FLOAT) != ge::GRAPH_SUCCESS)) {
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
    bool emitA8 = true;
    if (!ReadEmitA8(context->GetAttrs(), emitA8)) {
        OP_LOGE(context, "invalid emit_a8 attribute");
        return ge::GRAPH_FAILED;
    }
    const auto* norm = context->GetInputShape(0);
    const auto* act = context->GetInputShape(1);
    const auto* wUp = context->GetInputShape(2);
    const auto* lastLiveRow = context->GetInputShape(3);
    auto* tile = context->GetTilingData<MhcUpMixNzQuantTiling>();
    int64_t rows = 0;
    if ((norm == nullptr) || (act == nullptr) || (wUp == nullptr) || (lastLiveRow == nullptr) || (tile == nullptr) ||
        !ValidInputs(&norm->GetStorageShape(), &act->GetStorageShape(), &wUp->GetStorageShape(),
                     &lastLiveRow->GetStorageShape(), rows)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *tile = {};
    tile->rows = static_cast<uint32_t>(rows);
    tile->emitA8 = emitA8 ? 1U : 0U;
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
class MhcUpMixNzQuantLocalLM : public OpDef {
public:
    explicit MhcUpMixNzQuantLocalLM(const char* name) : OpDef(name)
    {
        Input("normalized").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("hc_act").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("w_up").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("mixed").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Attr("emit_a8").AttrType(OPTIONAL).Int(1);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(MhcUpMixNzQuantLocalLM);
} // namespace ops
