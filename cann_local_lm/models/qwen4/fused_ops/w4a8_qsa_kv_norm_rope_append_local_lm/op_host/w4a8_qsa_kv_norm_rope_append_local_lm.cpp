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
#include "../op_kernel/w4a8_qsa_kv_norm_rope_append_tiling.h"

namespace {
constexpr int64_t kK = 2048;
constexpr int64_t kKvHeads = 2;
constexpr int64_t kHeadWidth = 256;
constexpr int64_t kN = kKvHeads * kHeadWidth; // 512
constexpr int64_t kGroup = 128;
constexpr int64_t kRotaryWidth = 64;
constexpr int64_t kMinCapacity = 2048;
constexpr int64_t kMaxCapacity = 262144;
constexpr int64_t kCapacityAlign = 2048;

template <class GetShape>
bool Parse(GetShape shape, float eps, W4a8QsaKvNormRopeAppendTiling& out)
{
    if (!(std::isfinite(eps) && eps > 0.0f)) {
        return false;
    }
    const auto* x = shape(0);
    const auto* wk = shape(1);
    const auto* bk = shape(2);
    const auto* x1Scale = shape(3);
    const auto* x2ScaleK = shape(4);
    const auto* wv = shape(5);
    const auto* bv = shape(6);
    const auto* x2ScaleV = shape(7);
    const auto* rotary = shape(8);
    const auto* kGain = shape(9);
    const auto* draftVal = shape(10);
    const auto* draftKeyCodes = shape(11);
    const auto* draftKeyScales = shape(12);
    const auto* extent = shape(13);
    const auto* lastLive = shape(14);
    if (!x || !wk || !bk || !x1Scale || !x2ScaleK || !wv || !bv || !x2ScaleV || !rotary || !kGain || !draftVal ||
        !draftKeyCodes || !draftKeyScales || !extent || !lastLive) {
        return false;
    }
    if (x->GetDimNum() != 2) {
        return false;
    }
    const int64_t m = x->GetDim(0);
    if (m < 64 || m > 8192 || (m % 64) != 0 || x->GetDim(1) != kK) {
        return false;
    }
    if (draftKeyCodes->GetDimNum() != 3) {
        return false;
    }
    const int64_t capacity = draftKeyCodes->GetDim(1);
    if (capacity < kMinCapacity || capacity > kMaxCapacity || (capacity % kCapacityAlign) != 0) {
        return false;
    }
    if (*wk != gert::Shape({kN, kK / 2}) || *bk != gert::Shape({kN}) || *x1Scale != gert::Shape({m}) ||
        *x2ScaleK != gert::Shape({kK / kGroup, kN}) || *wv != gert::Shape({kN, kK / 2}) || *bv != gert::Shape({kN}) ||
        *x2ScaleV != gert::Shape({kK / kGroup, kN}) || *rotary != gert::Shape({m, 2 * kRotaryWidth}) ||
        *kGain != gert::Shape({kHeadWidth}) || *draftVal != gert::Shape({1, kKvHeads, capacity, kHeadWidth}) ||
        *draftKeyCodes != gert::Shape({kKvHeads, capacity, kHeadWidth}) ||
        *draftKeyScales != gert::Shape({2 * kKvHeads, capacity}) || *extent != gert::Shape({2}) ||
        *lastLive != gert::Shape({1})) {
        return false;
    }
    out = {static_cast<uint32_t>(m), eps, static_cast<uint32_t>(capacity), 0U};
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
    auto* plan = ctx->GetTilingData<W4a8QsaKvNormRopeAppendTiling>();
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
        OP_LOGE("W4a8QsaKvNormRopeAppendLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    W4a8QsaKvNormRopeAppendTiling plan{};
    const auto get = [ctx](int i) { return ctx->GetInputShape(i); };
    auto* fk = ctx->GetOutputShape(0);
    auto* fv = ctx->GetOutputShape(1);
    auto* sync = ctx->GetOutputShape(2);
    if (!fk || !fv || !sync || !Parse(get, 1e-6f, plan)) {
        OP_LOGE(ctx, "invalid input or output shape");
        return GRAPH_FAILED;
    }
    *fk = gert::Shape({kKvHeads, plan.m, kHeadWidth});
    *fv = gert::Shape({kKvHeads, plan.m, kHeadWidth});
    *sync = gert::Shape({8});
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("W4a8QsaKvNormRopeAppendLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (ctx->GetInputDataType(0) != DT_INT8 || ctx->GetInputDataType(1) != DT_INT8 ||
        ctx->GetInputDataType(2) != DT_FLOAT16 || ctx->GetInputDataType(3) != DT_FLOAT ||
        ctx->GetInputDataType(4) != DT_UINT64 || ctx->GetInputDataType(5) != DT_INT8 ||
        ctx->GetInputDataType(6) != DT_FLOAT16 || ctx->GetInputDataType(7) != DT_UINT64 ||
        ctx->GetInputDataType(8) != DT_FLOAT16 || ctx->GetInputDataType(9) != DT_FLOAT16 ||
        ctx->GetInputDataType(10) != DT_INT8 || ctx->GetInputDataType(11) != DT_INT8 ||
        ctx->GetInputDataType(12) != DT_FLOAT || ctx->GetInputDataType(13) != DT_INT32 ||
        ctx->GetInputDataType(14) != DT_INT32) {
        OP_LOGE(ctx, "invalid input data type");
        return GRAPH_FAILED;
    }
    if (ctx->SetOutputDataType(0, DT_FLOAT16) != GRAPH_SUCCESS ||
        ctx->SetOutputDataType(1, DT_FLOAT16) != GRAPH_SUCCESS ||
        ctx->SetOutputDataType(2, DT_INT32) != GRAPH_SUCCESS) {
        OP_LOGE(ctx, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class W4a8QsaKvNormRopeAppendLocalLM : public OpDef {
public:
    explicit W4a8QsaKvNormRopeAppendLocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("weight_k").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("bias_k").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x1_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("x2_scale_k").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Input("weight_v").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("bias_v").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x2_scale_v").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Input("rotary").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("key_gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("draft_value").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("draft_key_codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("draft_key_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("fresh_key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("fresh_value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("kv_sync").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);
        SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        AICore().SetTiling(optiling::Tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(W4a8QsaKvNormRopeAppendLocalLM);
} // namespace ops
