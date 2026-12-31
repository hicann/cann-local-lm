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
#include "w8a8_dense_tiling.h"

namespace {
constexpr int64_t kMinRows = 128;
constexpr int64_t kMaxRows = 8192;

template <class GetShape>
bool Parse(GetShape shape, W8a8DenseTiling& out)
{
    const auto* attention = shape(0);
    const auto* gate = shape(1);
    const auto* weight = shape(2);
    const auto* bias = shape(3);
    const auto* scale = shape(4);
    const auto* live = shape(5);
    if (!attention || !gate || !weight || !bias || !scale || !live || attention->GetDimNum() != 3) {
        return false;
    }
    const int64_t m = attention->GetDim(0);
    if (m < kMinRows || m > kMaxRows || (m % kMinRows) != 0 || *attention != gert::Shape({m, 16, 256}) ||
        *gate != gert::Shape({m, 4096}) || *weight != gert::Shape({2048, 4096}) || *bias != gert::Shape({2048}) ||
        *scale != gert::Shape({2048}) || *live != gert::Shape({1})) {
        return false;
    }
    out = {static_cast<uint32_t>(m), 2048U, 4096U, 0U};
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
    auto* plan = ctx->GetTilingData<W8a8DenseTiling>();
    const auto get = [ctx](int i) -> const gert::Shape* {
        const auto* s = ctx->GetInputShape(i);
        return (s != nullptr) ? &s->GetStorageShape() : nullptr;
    };
    if (plan == nullptr) {
        OP_LOGE(ctx, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    if (!Parse(get, *plan)) {
        OP_LOGE(ctx, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const uint32_t blocks = std::min(coreNum, w8a8::kMaxCores);
    if (ctx->SetBlockDim(blocks) != ge::GRAPH_SUCCESS) {
        OP_LOGE(ctx, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = ctx->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(ctx, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("QsaGateW8a8LiveLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    W8a8DenseTiling plan{};
    const auto get = [ctx](int i) { return ctx->GetInputShape(i); };
    auto* y = ctx->GetOutputShape(0);
    if ((y == nullptr) || !Parse(get, plan)) {
        OP_LOGE(ctx, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *y = gert::Shape({plan.m, plan.n});
    return GRAPH_SUCCESS;
}

static graphStatus DType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("QsaGateW8a8LiveLocalLM", "context is nullptr");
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
class QsaGateW8a8LiveLocalLM : public OpDef {
public:
    explicit QsaGateW8a8LiveLocalLM(const char* name);
};

QsaGateW8a8LiveLocalLM::QsaGateW8a8LiveLocalLM(const char* name) : OpDef(name)
{
    Input("attention").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("packed_x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("x2_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
    Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(ge::InferShape).SetInferDataType(ge::DType);
    AICore().SetTiling(optiling::Tile).AddConfig("kirinx90");
}

OP_ADD(QsaGateW8a8LiveLocalLM);
} // namespace ops
