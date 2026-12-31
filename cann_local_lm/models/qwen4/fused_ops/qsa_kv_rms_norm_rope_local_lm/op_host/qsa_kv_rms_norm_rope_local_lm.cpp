// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using namespace qwen4_qsa;

bool ValidOptionalLastLive(const gert::Shape* lastLiveRow)
{
    if (lastLiveRow == nullptr) {
        return true;
    }
    return (lastLiveRow->GetDimNum() == 0) || (*lastLiveRow == gert::Shape({1}));
}

template <typename Input>
bool Geometry(Input input, const gert::Shape* lastLiveRow, const gert::RuntimeAttrs* attrs, Qwen4QsaPrepareTiling& plan)
{
    for (uint32_t i = 0; i < 5; ++i)
        if (!input(i))
            return false;
    if (!ValidOptionalLastLive(lastLiveRow))
        return false;
    const auto* keys = input(0);
    const auto* index = input(2);
    if (keys->GetDimNum() != 2 || index->GetDimNum() != 2)
        return false;
    const auto rows = keys->GetDim(0);
    const auto stride = index->GetDim(1);
    const auto* epsilon = attrs ? attrs->GetFloat(0) : nullptr;
    constexpr int64_t kIndexUsed = static_cast<int64_t>(kIndexHeads + 1U) * kIndexWidth;
    if (rows < 1 || rows > kMaxRows || !epsilon || !(std::isfinite(*epsilon) && *epsilon > 0.0f) ||
        *keys != gert::Shape({rows, kKvHeads * kHeadWidth}) || *input(1) != *keys || index->GetDim(0) != rows ||
        stride < kIndexUsed || stride % kIndexWidth || stride > static_cast<int64_t>(UINT32_MAX) / rows ||
        (stride - kIndexUsed) / 16 > static_cast<int64_t>(UINT16_MAX) ||
        *input(3) != gert::Shape({rows, 2 * kRotaryWidth}) || *input(4) != gert::Shape({kHeadWidth}))
        return false;
    plan = {static_cast<uint32_t>(rows), static_cast<uint32_t>(stride), *epsilon, (lastLiveRow != nullptr) ? 1U : 0U};
    return true;
}

ge::graphStatus Shape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaKvRmsNormRopeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    Qwen4QsaPrepareTiling plan{};
    if (!Geometry([&](uint32_t port) { return c->GetInputShape(port); }, c->GetOptionalInputShape(5), c->GetAttrs(),
                  plan)) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    auto* out0 = c->GetOutputShape(0);
    auto* out1 = c->GetOutputShape(1);
    auto* out2 = c->GetOutputShape(2);
    if (!out0 || !out1 || !out2) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *out0 = gert::Shape({kKvHeads, plan.rows, kHeadWidth});
    *out1 = *out0;
    *out2 = gert::Shape({plan.rows, kIndexWidth});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Dtype(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaKvRmsNormRopeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 5; ++i) {
        if (c->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(c, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    const auto lastLiveDtype = c->GetOptionalInputDataType(5);
    if (lastLiveDtype != ge::DT_UNDEFINED && lastLiveDtype != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 3; ++i)
        if (c->SetOutputDataType(i, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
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
    auto* plan = c->GetTilingData<Qwen4QsaPrepareTiling>();
    if (!plan) {
        OP_LOGE(c, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    const auto* liveShape = c->GetOptionalInputShape(5);
    if (!Geometry(
            [&](uint32_t port) -> const gert::Shape* {
                const auto* shape = c->GetInputShape(port);
                return shape ? &shape->GetStorageShape() : nullptr;
            },
            liveShape ? &liveShape->GetStorageShape() : nullptr, c->GetAttrs(), *plan)) {
        OP_LOGE(c, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const uint32_t wantBlocks = std::min(8U, plan->rows * kKvHeads);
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
class QsaKvRmsNormRopeLocalLM : public OpDef {
public:
    explicit QsaKvRmsNormRopeLocalLM(const char* name) : OpDef(name)
    {
        for (const char* port : {"k_projection", "v_projection", "index_projection", "rotary", "key_gain"})
            Input(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        for (const char* port : {"key", "value", "index_key_raw"})
            Output(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(Shape).SetInferDataType(Dtype);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(QsaKvRmsNormRopeLocalLM);
} // namespace ops
