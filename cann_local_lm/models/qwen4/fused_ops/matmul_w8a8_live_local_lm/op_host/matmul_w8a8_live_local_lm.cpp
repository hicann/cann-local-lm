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
bool CheckDims(int64_t m, int64_t n, int64_t k)
{
    const bool okK = (k == 2048) || (k == 4096);
    const bool okN = (n == 512) || (n == 2048) || (n == 4096) || (n == 8192);
    const bool okM = (m >= 64) && (m <= 8192) && ((m % 64) == 0);
    return okK && okN && okM;
}

template <class GetShape>
bool Parse(GetShape shape, uint32_t cache, W8a8DenseTiling& out)
{
    const auto* x = shape(0);
    const auto* weight = shape(1);
    const auto* bias = shape(2);
    const auto* tokenScale = shape(3);
    const auto* weightScale = shape(4);
    const auto* lastLiveRow = shape(5);
    if ((lastLiveRow == nullptr) || (*lastLiveRow != gert::Shape({1}))) {
        return false;
    }
    if ((x == nullptr) || (weight == nullptr) || (bias == nullptr) || (tokenScale == nullptr) ||
        (weightScale == nullptr)) {
        return false;
    }
    if ((x->GetDimNum() != 2) || (bias->GetDimNum() != 1)) {
        return false;
    }
    const int64_t m = x->GetDim(0);
    const int64_t k = x->GetDim(1);
    const int64_t n = bias->GetDim(0);
    if (!CheckDims(m, n, k)) {
        return false;
    }
    if ((*weight != gert::Shape({n, k})) || (*tokenScale != gert::Shape({m})) || (*weightScale != gert::Shape({n}))) {
        return false;
    }
    out = {static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k), cache};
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
    const auto* attrs = ctx->GetAttrs();
    const auto* cache = (attrs != nullptr) ? attrs->GetInt(0) : nullptr;
    const auto get = [ctx](int i) -> const gert::Shape* {
        const auto* s = ctx->GetInputShape(i);
        return (s != nullptr) ? &s->GetStorageShape() : nullptr;
    };
    if ((cache != nullptr) && (*cache != 0) && (*cache != 1)) {
        OP_LOGE(ctx, "invalid cache_input attribute");
        return ge::GRAPH_FAILED;
    }
    const uint32_t cacheFlag = (cache != nullptr) ? static_cast<uint32_t>(*cache) : 0U;
    if (plan == nullptr) {
        OP_LOGE(ctx, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    if (!Parse(get, cacheFlag, *plan)) {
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
        OP_LOGE("MatmulW8a8LiveLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    W8a8DenseTiling plan{};
    const auto get = [ctx](int i) { return ctx->GetInputShape(i); };
    auto* y = ctx->GetOutputShape(0);
    if ((y == nullptr) || !Parse(get, 0U, plan)) {
        OP_LOGE(ctx, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *y = gert::Shape({plan.m, plan.n});
    return GRAPH_SUCCESS;
}

static graphStatus DType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("MatmulW8a8LiveLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (ctx->GetInputDataType(0) != DT_INT8 || ctx->GetInputDataType(1) != DT_INT8 ||
        ctx->GetInputDataType(2) != DT_FLOAT16 || ctx->GetInputDataType(3) != DT_FLOAT ||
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
class MatmulW8a8LiveLocalLM : public OpDef {
public:
    explicit MatmulW8a8LiveLocalLM(const char* name);
};

MatmulW8a8LiveLocalLM::MatmulW8a8LiveLocalLM(const char* name) : OpDef(name)
{
    Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("packed_x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("x1_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("x2_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
    Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Attr("cache_input").AttrType(OPTIONAL).Int(0);
    SetInferShape(ge::InferShape).SetInferDataType(ge::DType);
    AICore().SetTiling(optiling::Tile).AddConfig("kirinx90");
}

OP_ADD(MatmulW8a8LiveLocalLM);
} // namespace ops
