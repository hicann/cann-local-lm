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
#include <cmath>
#include "../op_kernel/w4a8_qsa_q_gate_norm_rope_tiling.h"

namespace {
constexpr int64_t kK = 2048;
constexpr int64_t kQueryHeads = 16;
constexpr int64_t kHeadWidth = 256;
constexpr int64_t kQueryWidth = kQueryHeads * kHeadWidth; // 4096
constexpr int64_t kN = 2 * kQueryWidth;                   // 8192
constexpr int64_t kGroup = 128;
constexpr int64_t kRotaryWidth = 64;

template <class GetShape>
bool Parse(GetShape shape, float eps, W4a8QsaQGateNormRopeTiling& out)
{
    if (!(std::isfinite(eps) && eps > 0.0f)) {
        return false;
    }
    const auto* x = shape(0);
    const auto* weight = shape(1);
    const auto* bias = shape(2);
    const auto* x1Scale = shape(3);
    const auto* x2Scale = shape(4);
    const auto* rotary = shape(5);
    const auto* qGain = shape(6);
    const auto* lastLive = shape(7);
    if (!x || !weight || !bias || !x1Scale || !x2Scale || !rotary || !qGain || !lastLive) {
        return false;
    }
    if (x->GetDimNum() != 2) {
        return false;
    }
    const int64_t m = x->GetDim(0);
    if (m < 64 || m > 8192 || (m % 64) != 0 || x->GetDim(1) != kK) {
        return false;
    }
    if (*weight != gert::Shape({kN, kK / 2}) || *bias != gert::Shape({kN}) || *x1Scale != gert::Shape({m}) ||
        *x2Scale != gert::Shape({kK / kGroup, kN}) || *rotary != gert::Shape({m, 2 * kRotaryWidth}) ||
        *qGain != gert::Shape({kHeadWidth}) || *lastLive != gert::Shape({1})) {
        return false;
    }
    out = {static_cast<uint32_t>(m), eps, 0U, 0U};
    return true;
}
} // namespace

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* ctx)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(ctx, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    auto* plan = ctx->GetTilingData<W4a8QsaQGateNormRopeTiling>();
    const auto* attrs = ctx->GetAttrs();
    const auto* eps = attrs ? attrs->GetFloat(0) : nullptr;
    if (!plan || !eps) {
        OP_LOGE(ctx, "invalid tiling or epsilon attr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    const auto get = [ctx](int i) -> const gert::Shape* {
        const auto* s = ctx->GetInputShape(i);
        return s ? &s->GetStorageShape() : nullptr;
    };
    if (!Parse(get, *eps, *plan)) {
        OP_LOGE(ctx, "invalid input shapes");
        return ge::GRAPH_FAILED;
    }
    if (ctx->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(ctx, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = ctx->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(ctx, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("W4a8QsaQGateNormRopeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    W4a8QsaQGateNormRopeTiling plan{};
    const auto get = [ctx](int i) { return ctx->GetInputShape(i); };
    auto* qOut = ctx->GetOutputShape(0);
    auto* gOut = ctx->GetOutputShape(1);
    if (!qOut || !gOut || !Parse(get, 1e-6f, plan)) {
        OP_LOGE(ctx, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *qOut = gert::Shape({plan.m, kQueryHeads, kHeadWidth});
    *gOut = gert::Shape({plan.m, kQueryWidth});
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("W4a8QsaQGateNormRopeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (ctx->GetInputDataType(0) != DT_INT8 || ctx->GetInputDataType(1) != DT_INT8 ||
        ctx->GetInputDataType(2) != DT_FLOAT16 || ctx->GetInputDataType(3) != DT_FLOAT ||
        ctx->GetInputDataType(4) != DT_UINT64 || ctx->GetInputDataType(5) != DT_FLOAT16 ||
        ctx->GetInputDataType(6) != DT_FLOAT16 || ctx->GetInputDataType(7) != DT_INT32) {
        OP_LOGE(ctx, "invalid input data type");
        return GRAPH_FAILED;
    }
    if (ctx->SetOutputDataType(0, DT_FLOAT16) != GRAPH_SUCCESS ||
        ctx->SetOutputDataType(1, DT_FLOAT16) != GRAPH_SUCCESS) {
        OP_LOGE(ctx, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class W4a8QsaQGateNormRopeLocalLM : public OpDef {
public:
    explicit W4a8QsaQGateNormRopeLocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("packed_x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x1_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("x2_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Input("rotary").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("query_gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        AICore().SetTiling(optiling::Tile).AddConfig("kirinx90");
    }
};
OP_ADD(W4a8QsaQGateNormRopeLocalLM);
} // namespace ops
