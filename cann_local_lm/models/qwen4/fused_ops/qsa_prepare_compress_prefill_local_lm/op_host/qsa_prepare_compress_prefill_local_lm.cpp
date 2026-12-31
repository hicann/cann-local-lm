// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_host_utils.h"
#include <algorithm>
#include "register/op_def_registry.h"

#include <cmath>
#include <cstdint>

namespace {
using namespace qwen4_qsa;

constexpr uint32_t kInputs = 13;
constexpr uint32_t kHalfInputs = 11;
constexpr uint32_t kOutputs = 8;

bool Legal(const gert::Shape* const * x)
{
    for (uint32_t i = 0; i < kInputs; ++i) {
        if (!x[i]) {
            return false;
        }
    }
    if (x[0]->GetDimNum() != 2 || x[3]->GetDimNum() != 2) {
        return false;
    }
    const auto rows = x[0]->GetDim(0);
    const auto stride = x[3]->GetDim(1);
    constexpr int64_t kIndexUsed = static_cast<int64_t>(INDEX_HEADS + 1U) * INDEX_WIDTH;
    return rows >= 32 && rows <= MAX_ROWS && rows % 32 == 0 && x[0]->GetDim(1) == 2 * QUERY_HEADS * HEAD_WIDTH &&
           *x[1] == gert::Shape({rows, KV_HEADS * HEAD_WIDTH}) && *x[1] == *x[2] && x[3]->GetDim(0) == rows &&
           stride >= kIndexUsed && stride % INDEX_WIDTH == 0 && stride <= static_cast<int64_t>(UINT32_MAX) / rows &&
           (stride - INDEX_WIDTH) / 16 <= static_cast<int64_t>(UINT16_MAX) &&
           *x[4] == gert::Shape({rows, 2 * ROTARY_WIDTH}) && *x[5] == gert::Shape({HEAD_WIDTH}) && *x[5] == *x[6] &&
           *x[7] == gert::Shape({INDEX_WIDTH}) && *x[8] == gert::Shape({kGroupTokens, kIndexWidth}) &&
           *x[9] == gert::Shape({rows / kGroupTokens, 2 * kRotaryWidth}) && *x[10] == *x[7] &&
           *x[11] == gert::Shape({2}) && (x[12]->GetDimNum() == 0 || *x[12] == gert::Shape({1}));
}

ge::graphStatus Tile(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* shapes[kInputs] = {};
    for (uint32_t i = 0; i < kInputs; ++i) {
        const auto* data = c->GetInputShape(i);
        if (!data) {
            OP_LOGE(c, "input shape is nullptr");
            return ge::GRAPH_FAILED;
        }
        shapes[i] = &data->GetStorageShape();
    }
    auto* plan = c->GetTilingData<Qwen4QsaPrepareTiling>();
    const auto* attrs = c->GetAttrs();
    const auto* epsilon = attrs ? attrs->GetFloat(0) : nullptr;
    if (!plan || !epsilon || !(std::isfinite(*epsilon) && *epsilon > 0.0f) || !Legal(shapes)) {
        OP_LOGE(c, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->rows = static_cast<uint32_t>(shapes[0]->GetDim(0));
    plan->indexStride = static_cast<uint32_t>(shapes[3]->GetDim(1));
    plan->epsilon = *epsilon;
    plan->reserved = 1U;
    static_assert(sizeof(Qwen4QsaPrepareTiling) % 8U == 0U, "Qwen4QsaPrepareTiling must be 8-byte aligned");
    if (c->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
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

ge::graphStatus Shape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaPrepareCompressPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* shapes[kInputs] = {};
    for (uint32_t i = 0; i < kInputs; ++i) {
        shapes[i] = c->GetInputShape(i);
    }
    if (!Legal(shapes)) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    const auto rows = shapes[0]->GetDim(0);
    const gert::Shape outputs[] = {
        gert::Shape({rows, QUERY_HEADS, HEAD_WIDTH}),   gert::Shape({KV_HEADS, rows, HEAD_WIDTH}),
        gert::Shape({KV_HEADS, rows, HEAD_WIDTH}),      gert::Shape({rows, QUERY_HEADS * HEAD_WIDTH}),
        gert::Shape({rows * INDEX_HEADS, INDEX_WIDTH}), gert::Shape({rows / kGroupTokens, INDEX_WIDTH}),
        gert::Shape({5, kGroupTokens, INDEX_WIDTH}),    gert::Shape({8})};
    for (uint32_t i = 0; i < kOutputs; ++i) {
        auto* output = c->GetOutputShape(i);
        if (!output) {
            OP_LOGE(c, "output shape is nullptr");
            return ge::GRAPH_FAILED;
        }
        *output = outputs[i];
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Dtype(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaPrepareCompressPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < kInputs; ++i) {
        if (c->GetInputDataType(i) != (i < kHalfInputs ? ge::DT_FLOAT16 : ge::DT_INT32)) {
            OP_LOGE(c, "unexpected input type");
            return ge::GRAPH_FAILED;
        }
    }
    for (uint32_t i = 0; i < kOutputs; ++i) {
        if (c->SetOutputDataType(i, i + 1U == kOutputs ? ge::DT_INT32 : ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
            OP_LOGE(c, "SetOutputDataType failed");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class QsaPrepareCompressPrefillLocalLM : public OpDef {
public:
    // NOLINTNEXTLINE(cpp/function-metrics)
    explicit QsaPrepareCompressPrefillLocalLM(const char* name) : OpDef(name)
    {
        for (const char* port : {"q_and_gate", "k_projection", "v_projection", "index_projection", "rotary",
                                 "query_gain", "key_gain", "index_query_gain", "tail", "group_rotary", "gain"}) {
            Input(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        for (const char* port : {"query", "key", "value", "gate", "index_query", "groups", "tail_checkpoints"}) {
            Output(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Output("append_info").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(Shape).SetInferDataType(Dtype);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(QsaPrepareCompressPrefillLocalLM);
} // namespace ops
