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
#include "../op_kernel/qsa_out_fused_w4a8_tiling.h"

namespace {
constexpr int64_t kQsaHeads = 16;
constexpr int64_t kQsaHeadDim = 256;
constexpr int64_t kK = kQsaHeads * kQsaHeadDim; // 4096
constexpr int64_t kN = 2048;
constexpr int64_t kGroup = 128;

template <class GetShape>
bool Parse(GetShape shape, QsaOutFusedW4a8Tiling& out)
{
    const auto* attn = shape(0);
    const auto* gate = shape(1);
    const auto* weight = shape(2);
    const auto* bias = shape(3);
    const auto* weightScale = shape(4);
    const auto* lastLiveRow = shape(5);
    if (!attn || !gate || !weight || !bias || !weightScale || !lastLiveRow) {
        return false;
    }
    if (gate->GetDimNum() != 2 || bias->GetDimNum() != 1) {
        return false;
    }
    const int64_t m = gate->GetDim(0);
    if (m < 64 || m > 8192 || (m % 64) != 0 || gate->GetDim(1) != kK) {
        return false;
    }
    const bool okAttn = (*attn == gert::Shape({m, kQsaHeads, kQsaHeadDim})) ||
                        (*attn == gert::Shape({m * kQsaHeads, kQsaHeadDim})) || (*attn == gert::Shape({m, kK}));
    if (!okAttn) {
        return false;
    }
    if (*weight != gert::Shape({kN, kK / 2}) || *bias != gert::Shape({kN}) ||
        *weightScale != gert::Shape({kK / kGroup, kN}) || *lastLiveRow != gert::Shape({1})) {
        return false;
    }
    out = {static_cast<uint32_t>(m), static_cast<uint32_t>(kN), static_cast<uint32_t>(kK), 0U};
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
    auto* plan = ctx->GetTilingData<QsaOutFusedW4a8Tiling>();
    if (!plan) {
        OP_LOGE(ctx, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    const auto get = [ctx](int i) -> const gert::Shape* {
        const auto* s = ctx->GetInputShape(i);
        return s ? &s->GetStorageShape() : nullptr;
    };
    if (!Parse(get, *plan)) {
        OP_LOGE(ctx, "invalid tiling parameters");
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
        OP_LOGE("QsaOutFusedW4a8LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    QsaOutFusedW4a8Tiling plan{};
    const auto get = [ctx](int i) { return ctx->GetInputShape(i); };
    auto* y = ctx->GetOutputShape(0);
    if (!y || !Parse(get, plan)) {
        OP_LOGE(ctx, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *y = gert::Shape({plan.m, plan.n});
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("QsaOutFusedW4a8LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (ctx->GetInputDataType(0) != DT_FLOAT16 || ctx->GetInputDataType(1) != DT_FLOAT16 ||
        ctx->GetInputDataType(2) != DT_INT8 || ctx->GetInputDataType(3) != DT_FLOAT16 ||
        ctx->GetInputDataType(4) != DT_UINT64 || ctx->GetInputDataType(5) != DT_INT32) {
        OP_LOGE(ctx, "invalid input data type");
        return GRAPH_FAILED;
    }
    if (ctx->SetOutputDataType(0, DT_FLOAT16) != GRAPH_SUCCESS) {
        OP_LOGE(ctx, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class QsaOutFusedW4a8LocalLM : public OpDef {
public:
    explicit QsaOutFusedW4a8LocalLM(const char* name) : OpDef(name)
    {
        Input("attention").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("packed_x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x2_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        AICore().SetTiling(optiling::Tile).AddConfig("kirinx90");
    }
};
OP_ADD(QsaOutFusedW4a8LocalLM);
} // namespace ops
