// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_decode_contract.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/qwen4_qsa_index_topk_decode_fused_tiling.h"
#include "register/op_def_registry.h"

#include <cmath>
#include <cstdint>

namespace {
using namespace qwen4_qsa;

template <typename InputFn>
bool ValidateGeometry(InputFn input, const gert::RuntimeAttrs* attrs, QsaIndexTopkDecodeFusedTiling& plan)
{
    const auto* iq = input(0);
    const auto* raw = input(1);
    const auto* tail = input(2);
    const auto* grot = input(3);
    const auto* gain = input(4);
    const auto* hist = input(5);
    const auto* ext = input(6);
    const auto* eps = (attrs != nullptr) ? attrs->GetFloat(0) : nullptr;
    if (!iq || !raw || !tail || !grot || !gain || !hist || !ext || !eps || !std::isfinite(*eps) || *eps <= 0.0f) {
        return false;
    }
    if (raw->GetDimNum() != 2 || hist->GetDimNum() != 2) {
        return false;
    }
    const int64_t rows = raw->GetDim(0);
    const int64_t groups = hist->GetDim(0);
    if (rows < 1 || rows > 4 || raw->GetDim(1) != kIndexWidth) {
        return false;
    }
    if (groups < static_cast<int64_t>(kGroupBudget) || groups > static_cast<int64_t>(kMaxContext / kGroupTokens) ||
        (groups % static_cast<int64_t>(kGroupBudget)) != 0 || hist->GetDim(1) != kIndexWidth) {
        return false;
    }
    if (*iq != gert::Shape({rows * static_cast<int64_t>(kIndexHeads), kIndexWidth}) ||
        *tail != gert::Shape({kGroupTokens, kIndexWidth}) || *grot != gert::Shape({1, 2 * kRotaryWidth}) ||
        *gain != gert::Shape({kIndexWidth}) || *ext != gert::Shape({2})) {
        return false;
    }
    plan = {};
    plan.rows = static_cast<uint32_t>(rows);
    plan.groups = static_cast<uint32_t>(groups);
    plan.epsilon = *eps;
    plan.reserved = 0U;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaIndexTopkDecodeFusedLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto* outIdx = context->GetOutputShape(0);
    auto* outCkpt = context->GetOutputShape(1);
    auto* outRange = context->GetOutputShape(2);
    QsaIndexTopkDecodeFusedTiling plan{};
    if (!outIdx || !outCkpt || !outRange ||
        !ValidateGeometry([&](uint32_t i) { return context->GetInputShape(i); }, context->GetAttrs(), plan)) {
        OP_LOGE(context, "invalid input shape or attrs");
        return ge::GRAPH_FAILED;
    }
    *outIdx = gert::Shape({static_cast<int64_t>(plan.rows), static_cast<int64_t>(kSlots)});
    *outCkpt = gert::Shape({5, static_cast<int64_t>(kGroupTokens), static_cast<int64_t>(kIndexWidth)});
    *outRange = gert::Shape({3});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaIndexTopkDecodeFusedLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(context, "expected DT_FLOAT16 tensor input");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetInputDataType(6) != ge::DT_INT32) {
        OP_LOGE(context, "expected DT_INT32 extent input");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_INT32) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(2, ge::DT_INT32) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    (void)coreNum;
    auto* plan = context->GetTilingData<QsaIndexTopkDecodeFusedTiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    if (!plan || !ws) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!ValidateGeometry(
            [&](uint32_t i) -> const gert::Shape* {
                const auto* s = context->GetInputShape(i);
                return s ? &s->GetStorageShape() : nullptr;
            },
            context->GetAttrs(), *plan)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class QsaIndexTopkDecodeFusedLocalLM : public OpDef {
public:
    explicit QsaIndexTopkDecodeFusedLocalLM(const char* name) : OpDef(name)
    {
        Input("index_query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("tail").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("group_rotary").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("history").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("indices").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("tail_checkpoints").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("kv_range").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(TilingFunc).AddConfig("kirinx90");
    }
};
OP_ADD(QsaIndexTopkDecodeFusedLocalLM);
} // namespace ops
