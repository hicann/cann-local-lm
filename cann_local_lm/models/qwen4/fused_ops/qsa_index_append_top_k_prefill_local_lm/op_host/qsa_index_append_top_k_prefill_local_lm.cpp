// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/qsa_index_top_k_prefill_tiling.h"
#include <algorithm>
#include "register/op_def_registry.h"

namespace {
using namespace qwen4_qsa;

template <typename Input>
bool Geometry(Input input, const gert::Shape* lastLive, const gert::RuntimeAttrs* attrs,
              QsaIndexTopKPrefillTilingData& plan)
{
    const auto* rows = attrs ? attrs->GetInt(0) : nullptr;
    const auto* update = input(0);
    const auto* history = input(1);
    const auto* extent = input(2);
    if (!rows || *rows < 1 || *rows > kMaxRows || !update || !history || !extent || history->GetDimNum() != 2)
        return false;
    const auto* query = input(4);
    if (!lastLive || *lastLive != gert::Shape({1}) || !query || *rows % 32 != 0 ||
        *query != gert::Shape({*rows * kIndexHeads, kIndexWidth})) {
        return false;
    }
    const auto groups = history->GetDim(0);
    if (groups < kGroupBudget || groups > kMaxContext / kGroupTokens || groups % kGroupBudget != 0 ||
        *history != gert::Shape({groups, kIndexWidth}) ||
        *update != gert::Shape({(*rows + kGroupTokens - 1) / kGroupTokens, kIndexWidth}) || *extent != gert::Shape({2}))
        return false;
    plan = {static_cast<uint32_t>(*rows), static_cast<uint32_t>(groups), 1U, 1U};
    return true;
}

ge::graphStatus Shape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaIndexAppendTopKPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    QsaIndexTopKPrefillTilingData plan{};
    auto* out0 = c->GetOutputShape(0);
    auto* out1 = c->GetOutputShape(1);
    auto* out2 = c->GetOutputShape(2);
    if (!out0 || !out1 || !out2 ||
        !Geometry([&](uint32_t i) { return c->GetInputShape(i); }, c->GetInputShape(3), c->GetAttrs(), plan)) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *out0 = gert::Shape({plan.rows, kGroupBudget});
    *out1 = gert::Shape({3});
    *out2 = gert::Shape({1});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Dtype(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaIndexAppendTopKPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (c->GetInputDataType(0) != ge::DT_FLOAT16 || c->GetInputDataType(1) != ge::DT_FLOAT16 ||
        c->GetInputDataType(2) != ge::DT_INT32) {
        OP_LOGE(c, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    if (c->GetInputDataType(3) != ge::DT_INT32 || c->GetInputDataType(4) != ge::DT_FLOAT16) {
        OP_LOGE(c, "invalid live row or query type");
        return ge::GRAPH_FAILED;
    }
    constexpr ge::DataType types[]{ge::DT_UINT16, ge::DT_INT32, ge::DT_INT64};
    for (uint32_t i = 0; i < 3; ++i)
        if (c->SetOutputDataType(i, types[i]) != ge::GRAPH_SUCCESS) {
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
    auto* plan = c->GetTilingData<QsaIndexTopKPrefillTilingData>();
    if (!plan) {
        OP_LOGE(c, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    const auto* lastLive = c->GetInputShape(3);
    const gert::Shape* lastLiveShape = lastLive ? &lastLive->GetStorageShape() : nullptr;
    if (!Geometry(
            [&](uint32_t i) -> const gert::Shape* {
                const auto* shape = c->GetInputShape(i);
                return shape ? &shape->GetStorageShape() : nullptr;
            },
            lastLiveShape, c->GetAttrs(), *plan)) {
        OP_LOGE(c, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    if (c->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = c->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(c, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = static_cast<size_t>(plan->rows) * sizeof(int32_t) + 1024U;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class QsaIndexAppendTopKPrefillLocalLM : public OpDef {
public:
    explicit QsaIndexAppendTopKPrefillLocalLM(const char* name) : OpDef(name)
    {
        Input("update").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("history").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("index_query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("mask_bits").ParamType(REQUIRED).DataType({ge::DT_UINT16}).Format({ge::FORMAT_ND});
        Output("kv_range").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("length").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        Attr("rows").AttrType(REQUIRED).Int();
        SetInferShape(Shape).SetInferDataType(Dtype);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(QsaIndexAppendTopKPrefillLocalLM);
} // namespace ops
