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
#include "../op_kernel/fp16_qsa_idx_prep_append_tiling.h"

namespace {
constexpr int64_t kK = 2048;
constexpr int64_t kNPadded = 768;
constexpr int64_t kIndexHeads = 4;
constexpr int64_t kIndexWidth = 128;
constexpr int64_t kGroupTokens = 4;
constexpr int64_t kRotaryWidth = 64;
constexpr int64_t kMaxGroups = 65536;

template <class GetShape>
bool Parse(GetShape shape, float eps, Fp16QsaIdxPrepAppendTiling& out)
{
    if (!(std::isfinite(eps) && eps > 0.0f)) {
        return false;
    }
    const auto* x = shape(0);
    const auto* w = shape(1);
    const auto* rotary = shape(2);
    const auto* iqGain = shape(3);
    const auto* tail = shape(4);
    const auto* grpRotary = shape(5);
    const auto* ikGain = shape(6);
    const auto* history = shape(7);
    const auto* extent = shape(8);
    const auto* lastLive = shape(9);
    if (!x || !w || !rotary || !iqGain || !tail || !grpRotary || !ikGain || !history || !extent || !lastLive) {
        return false;
    }
    if (x->GetDimNum() != 2 || history->GetDimNum() != 2) {
        return false;
    }
    const int64_t m = x->GetDim(0);
    const int64_t groups = history->GetDim(0);
    if (m < 64 || m > 8192 || (m % 64) != 0 || x->GetDim(1) != kK) {
        return false;
    }
    if (groups < 1 || groups > kMaxGroups || history->GetDim(1) != kIndexWidth) {
        return false;
    }
    if (*w != gert::Shape({kK, kNPadded}) || *rotary != gert::Shape({m, 2 * kRotaryWidth}) ||
        *iqGain != gert::Shape({kIndexWidth}) || *tail != gert::Shape({kGroupTokens, kIndexWidth}) ||
        *grpRotary != gert::Shape({m / kGroupTokens, 2 * kRotaryWidth}) || *ikGain != gert::Shape({kIndexWidth}) ||
        *extent != gert::Shape({2}) || *lastLive != gert::Shape({1})) {
        return false;
    }
    out = {static_cast<uint32_t>(m), static_cast<uint32_t>(groups), eps, 0U};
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
    auto* plan = ctx->GetTilingData<Fp16QsaIdxPrepAppendTiling>();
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
        OP_LOGE("Fp16QsaIdxPrepAppendLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    Fp16QsaIdxPrepAppendTiling plan{};
    const auto get = [ctx](int i) { return ctx->GetInputShape(i); };
    auto* iqOut = ctx->GetOutputShape(0);
    auto* tailOut = ctx->GetOutputShape(1);
    auto* validOut = ctx->GetOutputShape(2);
    auto* rangeOut = ctx->GetOutputShape(3);
    auto* lenOut = ctx->GetOutputShape(4);
    if (!iqOut || !tailOut || !validOut || !rangeOut || !lenOut || !Parse(get, 1e-6f, plan)) {
        OP_LOGE(ctx, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *iqOut = gert::Shape({plan.m * kIndexHeads, kIndexWidth});
    *tailOut = gert::Shape({5, kGroupTokens, kIndexWidth});
    *validOut = gert::Shape({plan.m});
    *rangeOut = gert::Shape({3});
    *lenOut = gert::Shape({1});
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("Fp16QsaIdxPrepAppendLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (ctx->GetInputDataType(0) != DT_FLOAT16 || ctx->GetInputDataType(1) != DT_FLOAT16 ||
        ctx->GetInputDataType(2) != DT_FLOAT16 || ctx->GetInputDataType(3) != DT_FLOAT16 ||
        ctx->GetInputDataType(4) != DT_FLOAT16 || ctx->GetInputDataType(5) != DT_FLOAT16 ||
        ctx->GetInputDataType(6) != DT_FLOAT16 || ctx->GetInputDataType(7) != DT_FLOAT16 ||
        ctx->GetInputDataType(8) != DT_INT32 || ctx->GetInputDataType(9) != DT_INT32) {
        OP_LOGE(ctx, "invalid input data type");
        return GRAPH_FAILED;
    }
    if (ctx->SetOutputDataType(0, DT_FLOAT16) != GRAPH_SUCCESS ||
        ctx->SetOutputDataType(1, DT_FLOAT16) != GRAPH_SUCCESS ||
        ctx->SetOutputDataType(2, DT_INT32) != GRAPH_SUCCESS || ctx->SetOutputDataType(3, DT_INT32) != GRAPH_SUCCESS ||
        ctx->SetOutputDataType(4, DT_INT64) != GRAPH_SUCCESS) {
        OP_LOGE(ctx, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Fp16QsaIdxPrepAppendLocalLM : public OpDef {
public:
    explicit Fp16QsaIdxPrepAppendLocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("rotary").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("index_query_gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("tail").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("group_rotary").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("index_key_gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("history").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("index_query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("tail_checkpoints").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("valid_tokens").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("kv_range").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("length").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);
        SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        AICore().SetTiling(optiling::Tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(Fp16QsaIdxPrepAppendLocalLM);
} // namespace ops
