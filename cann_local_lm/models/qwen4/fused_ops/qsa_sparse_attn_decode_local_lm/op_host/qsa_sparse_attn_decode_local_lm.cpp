// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_decode_contract.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/qwen4_qsa_sparse_attn_decode_tiling.h"
#include "register/op_def_registry.h"

#include <cstdint>

namespace {
using namespace qwen4_qsa;

constexpr int64_t kMaxDecodeRows = 4;
constexpr int64_t kTotalOutDim = static_cast<int64_t>(kQueryHeads) * static_cast<int64_t>(kHeadWidth); // 4096

bool ParseEmitA8(const gert::RuntimeAttrs* attrs, bool& emitA8)
{
    emitA8 = false;
    if (attrs == nullptr) {
        return true;
    }
    const auto* ptr = attrs->GetInt(0);
    if (ptr == nullptr) {
        return true;
    }
    if (*ptr != 0 && *ptr != 1) {
        return false;
    }
    emitA8 = (*ptr != 0);
    return true;
}

template <typename InputFn>
bool ValidateGeometry(InputFn input, const gert::RuntimeAttrs* attrs, QsaSparseAttnDecodeTiling& plan)
{
    const auto* q = input(0);
    const auto* codes = input(1);
    const auto* scales = input(2);
    const auto* val = input(3);
    const auto* gate = input(4);
    const auto* indices = input(5);
    const auto* kvSync = input(6);
    if (!q || !codes || !scales || !val || !gate || !indices || !kvSync) {
        return false;
    }
    bool emitA8 = false;
    if (!ParseEmitA8(attrs, emitA8)) {
        return false;
    }
    if (q->GetDimNum() != 3 || codes->GetDimNum() != 3 || scales->GetDimNum() != 2 || val->GetDimNum() != 4 ||
        gate->GetDimNum() != 2 || indices->GetDimNum() != 2) {
        return false;
    }
    const int64_t rows = q->GetDim(0);
    const int64_t cap = codes->GetDim(1);
    if (rows < 1 || rows > kMaxDecodeRows || q->GetDim(1) != static_cast<int64_t>(kQueryHeads) ||
        q->GetDim(2) != static_cast<int64_t>(kHeadWidth)) {
        return false;
    }
    if (cap < static_cast<int64_t>(kKeyTile) || cap > static_cast<int64_t>(kMaxContext) ||
        (cap % static_cast<int64_t>(kKeyTile)) != 0) {
        return false;
    }
    if (*codes != gert::Shape({static_cast<int64_t>(kKvHeads), cap, static_cast<int64_t>(kHeadWidth)}) ||
        *scales != gert::Shape({static_cast<int64_t>(2U * kKvHeads), cap}) ||
        *val != gert::Shape({1, static_cast<int64_t>(kKvHeads), cap, static_cast<int64_t>(kHeadWidth)}) ||
        *gate != gert::Shape({rows, kTotalOutDim}) || *indices != gert::Shape({rows, static_cast<int64_t>(kSlots)}) ||
        *kvSync != gert::Shape({8})) {
        return false;
    }
    plan = {};
    plan.rows = static_cast<uint32_t>(rows);
    plan.capacity = static_cast<uint32_t>(cap);
    plan.emitA8 = emitA8 ? 1U : 0U;
    plan.reserved = 0U;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaSparseAttnDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto* outY = context->GetOutputShape(0);
    auto* outScale = context->GetOutputShape(1);
    QsaSparseAttnDecodeTiling plan{};
    if (!outY || !outScale ||
        !ValidateGeometry([&](uint32_t i) { return context->GetInputShape(i); }, context->GetAttrs(), plan)) {
        OP_LOGE(context, "invalid input shape or attrs");
        return ge::GRAPH_FAILED;
    }
    *outY = gert::Shape({static_cast<int64_t>(plan.rows), kTotalOutDim});
    *outScale = gert::Shape({static_cast<int64_t>(plan.rows)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaSparseAttnDecodeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    bool emitA8 = false;
    if (!ParseEmitA8(context->GetAttrs(), emitA8)) {
        OP_LOGE(context, "invalid emit_a8 attr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_INT8 ||
        context->GetInputDataType(2) != ge::DT_FLOAT || context->GetInputDataType(3) != ge::DT_INT8 ||
        context->GetInputDataType(4) != ge::DT_FLOAT16 || context->GetInputDataType(5) != ge::DT_INT32 ||
        context->GetInputDataType(6) != ge::DT_INT32) {
        OP_LOGE(context, "invalid input data types");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType yType = emitA8 ? ge::DT_INT8 : ge::DT_FLOAT16;
    if (context->SetOutputDataType(0, yType) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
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
    auto* plan = context->GetTilingData<QsaSparseAttnDecodeTiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    const auto* yDesc = context->GetOutputDesc(0);
    if (!plan || !ws || !yDesc) {
        OP_LOGE(context, "null tiling/workspace/output desc");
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
    const ge::DataType expectedY = (plan->emitA8 != 0U) ? ge::DT_INT8 : ge::DT_FLOAT16;
    if (yDesc->GetDataType() != expectedY) {
        OP_LOGE(context, "output dtype mismatch");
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
class QsaSparseAttnDecodeLocalLM : public OpDef {
public:
    explicit QsaSparseAttnDecodeLocalLM(const char* name) : OpDef(name)
    {
        Input("query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("codes").ParamType(REQUIRED).DataType({ge::DT_INT8, ge::DT_INT8}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("value").ParamType(REQUIRED).DataType({ge::DT_INT8, ge::DT_INT8}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("gate")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("kv_sync")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_INT8}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Output("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Attr("emit_a8").AttrType(OPTIONAL).Int(0);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(TilingFunc).AddConfig("kirinx90");
    }
};
OP_ADD(QsaSparseAttnDecodeLocalLM);
} // namespace ops
