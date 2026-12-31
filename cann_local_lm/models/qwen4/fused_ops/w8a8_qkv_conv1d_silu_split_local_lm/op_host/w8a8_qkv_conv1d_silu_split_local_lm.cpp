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
#include "../op_kernel/w8a8_qkv_conv1d_silu_split_local_lm_tiling.h"

namespace {
constexpr uint32_t kFlagFuseZ = 1U;
constexpr uint32_t kFlagSlotsShift = 1U;
constexpr uint32_t kFlagSlotsMask = 0x7U;

template <class GetShape, class GetOptShape>
bool Parse(GetShape shape, GetOptShape optShape, uint32_t cache, uint32_t normQk, float qRmsEps,
           W8a8QkvConvSiluSplitTiling& out)
{
    const auto* x = shape(0);
    const auto* weight = shape(1);
    const auto* bias = shape(2);
    const auto* tokenScale = shape(3);
    const auto* weightScale = shape(4);
    const auto* history = shape(5);
    const auto* filter = shape(6);
    const auto* last = shape(7);
    if (!last || (last->GetDimNum() != 0 && *last != gert::Shape({1}))) {
        return false;
    }
    if (!history || !filter || *filter != gert::Shape({8192, 1, 4})) {
        return false;
    }
    uint32_t stateSlots = 0U;
    if (*history == gert::Shape({1, 8192, 4})) {
        stateSlots = 1U;
    } else if (*history == gert::Shape({4, 8192, 4})) {
        stateSlots = 4U;
    } else {
        return false;
    }
    if (!x || !weight || !bias || !tokenScale || !weightScale || x->GetDimNum() != 2 || bias->GetDimNum() != 1) {
        return false;
    }
    const int64_t m = x->GetDim(0);
    const int64_t k = x->GetDim(1);
    const int64_t n = bias->GetDim(0);
    if (k != 2048 || n != 8192 || m < 64 || m > 8192 || (m % 64) != 0 || !(*weight == gert::Shape({n, k})) ||
        !(*tokenScale == gert::Shape({m})) || !(*weightScale == gert::Shape({n}))) {
        return false;
    }

    const auto* zWeight = optShape(8);
    const auto* zBias = optShape(9);
    const auto* zWeightScale = optShape(10);
    const bool anyZ = (zWeight != nullptr) || (zBias != nullptr) || (zWeightScale != nullptr);
    uint32_t fuseZ = 0U;
    if (anyZ) {
        if (!zWeight || !zBias || !zWeightScale || !(*zWeight == gert::Shape({4096, k})) ||
            !(*zBias == gert::Shape({4096})) || !(*zWeightScale == gert::Shape({4096}))) {
            return false;
        }
        fuseZ = kFlagFuseZ;
    }

    const uint32_t flags = fuseZ | ((stateSlots & kFlagSlotsMask) << kFlagSlotsShift);
    out = {
        static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k), 0U, cache, normQk, qRmsEps, flags,
    };
    return true;
}
} // namespace

namespace optiling {
static bool ParseTileAttrs(gert::TilingContext* ctx, uint32_t& cacheFlag, uint32_t& normQkFlag, float& epsVal,
                           int64_t& pipelineVal)
{
    const auto* attrs = ctx->GetAttrs();
    const auto* cache = attrs ? attrs->GetInt(0) : nullptr;
    const auto* normQk = attrs ? attrs->GetInt(1) : nullptr;
    const auto* qRmsEps = attrs ? attrs->GetFloat(2) : nullptr;
    const auto* pipeline = attrs ? attrs->GetInt(3) : nullptr;
    if ((cache != nullptr) && (*cache != 0) && (*cache != 1)) {
        OP_LOGE(ctx, "invalid cache_input attribute");
        return false;
    }
    if ((normQk != nullptr) && (*normQk != 0) && (*normQk != 1)) {
        OP_LOGE(ctx, "invalid norm_qk attribute");
        return false;
    }
    epsVal = (qRmsEps != nullptr) ? *qRmsEps : 1e-6f;
    if (!(std::isfinite(epsVal) && epsVal > 0.0f)) {
        OP_LOGE(ctx, "invalid q_rms_eps attribute");
        return false;
    }
    cacheFlag = (cache != nullptr) ? static_cast<uint32_t>(*cache) : 0U;
    normQkFlag = (normQk != nullptr) ? static_cast<uint32_t>(*normQk) : 0U;
    pipelineVal = (pipeline != nullptr) ? *pipeline : 0;
    return true;
}

static bool ApplyPipelineAttr(gert::TilingContext* ctx, int64_t pipelineVal, uint32_t coreNum,
                              W8a8QkvConvSiluSplitTiling& plan)
{
    if (pipelineVal == 0) {
        return true;
    }
    if (pipelineVal != 1 || plan.m < 256U || plan.m > 8192U || (plan.m % 256U) != 0U || plan.norm_qk != 1U ||
        plan.cache_input != 1U || plan.flags != kQkvFourSlotsAndZ || coreNum != 1U) {
        OP_LOGE(ctx, "QKV pipeline requires 256-aligned rows in [256, 8192], cached input, normalized QK, Z, 4 "
                     "slots and one block");
        return false;
    }
    plan.flags |= kQkvPipeline;
    return true;
}

static ge::graphStatus Tile(gert::TilingContext* ctx)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(ctx, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    uint32_t cacheFlag = 0U;
    uint32_t normQkFlag = 0U;
    float epsVal = 1e-6f;
    int64_t pipelineVal = 0;
    if (!ParseTileAttrs(ctx, cacheFlag, normQkFlag, epsVal, pipelineVal)) {
        return ge::GRAPH_FAILED;
    }
    auto* plan = ctx->GetTilingData<W8a8QkvConvSiluSplitTiling>();
    if (!plan) {
        OP_LOGE(ctx, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto get = [ctx](int i) -> const gert::Shape* {
        const auto* s = ctx->GetInputShape(i);
        return s ? &s->GetStorageShape() : nullptr;
    };
    const auto getOpt = [ctx](int i) -> const gert::Shape* {
        const auto* s = ctx->GetOptionalInputShape(i);
        return s ? &s->GetStorageShape() : nullptr;
    };
    *plan = {};
    if (!Parse(get, getOpt, cacheFlag, normQkFlag, epsVal, *plan)) {
        OP_LOGE(ctx, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    if (!ApplyPipelineAttr(ctx, pipelineVal, coreNum, *plan)) {
        return ge::GRAPH_FAILED;
    }
    plan->coreNum = std::min(8U, coreNum);
    if (ctx->SetBlockDim(plan->coreNum) != ge::GRAPH_SUCCESS) {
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
        OP_LOGE("W8a8QkvConv1dSiluSplitLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    W8a8QkvConvSiluSplitTiling plan{};
    const auto get = [ctx](int i) { return ctx->GetInputShape(i); };
    const auto getOpt = [ctx](int i) { return ctx->GetOptionalInputShape(i); };
    auto* y = ctx->GetOutputShape(0);
    auto* nextState = ctx->GetOutputShape(1);
    auto* kOut = ctx->GetOutputShape(2);
    auto* vOut = ctx->GetOutputShape(3);
    auto* zOut = ctx->GetOutputShape(4);
    if (!y || !nextState || !kOut || !vOut || !zOut || !Parse(get, getOpt, 0U, 0U, 1e-6f, plan)) {
        OP_LOGE(ctx, "invalid input shape");
        return GRAPH_FAILED;
    }
    const int64_t slots = static_cast<int64_t>((plan.flags >> kFlagSlotsShift) & kFlagSlotsMask);
    const bool fuseZ = (plan.flags & kFlagFuseZ) != 0U;
    const int64_t chunks = static_cast<int64_t>(plan.m / 64U);
    *y = gert::Shape({chunks, 16, 64, 128});
    *nextState = gert::Shape({slots, 8192, 4});
    *kOut = gert::Shape({chunks, 16, 64, 128});
    *vOut = gert::Shape({chunks, 32, 64, 128});
    *zOut = fuseZ ? gert::Shape({plan.m, 4096}) : gert::Shape({1, 1});
    return GRAPH_SUCCESS;
}

static graphStatus DType(gert::InferDataTypeContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("W8a8QkvConv1dSiluSplitLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (ctx->GetInputDataType(0) != DT_INT8 || ctx->GetInputDataType(1) != DT_INT8 ||
        ctx->GetInputDataType(2) != DT_FLOAT16 || ctx->GetInputDataType(3) != DT_FLOAT ||
        ctx->GetInputDataType(4) != DT_UINT64 || ctx->GetInputDataType(5) != DT_FLOAT16 ||
        ctx->GetInputDataType(6) != DT_FLOAT16 || ctx->GetInputDataType(7) != DT_INT32) {
        OP_LOGE(ctx, "invalid input data type");
        return GRAPH_FAILED;
    }
    const auto zWType = ctx->GetOptionalInputDataType(8);
    const auto zBType = ctx->GetOptionalInputDataType(9);
    const auto zSType = ctx->GetOptionalInputDataType(10);
    if ((zWType != DT_UNDEFINED && zWType != DT_INT8) || (zBType != DT_UNDEFINED && zBType != DT_FLOAT16) ||
        (zSType != DT_UNDEFINED && zSType != DT_UINT64)) {
        OP_LOGE(ctx, "invalid optional z input data type");
        return GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 5; ++i) {
        if (ctx->SetOutputDataType(i, DT_FLOAT16) != GRAPH_SUCCESS) {
            OP_LOGE(ctx, "SetOutputDataType failed");
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class W8a8QkvConv1dSiluSplitLocalLM : public OpDef {
public:
    explicit W8a8QkvConv1dSiluSplitLocalLM(const char* name) : OpDef(name)
    {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("packed_x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x1_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("x2_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Input("state").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("filter").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("z_packed_x2").ParamType(OPTIONAL).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("z_bias").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("z_x2_scale").ParamType(OPTIONAL).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Output("q").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("next_state").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("k").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("v").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("cache_input").AttrType(OPTIONAL).Int(0);
        Attr("norm_qk").AttrType(OPTIONAL).Int(0);
        Attr("q_rms_eps").AttrType(OPTIONAL).Float(1e-6f);
        Attr("pipeline_4096").AttrType(OPTIONAL).Int(0);
        SetInferShape(ge::InferShape).SetInferDataType(ge::DType);
        AICore().SetTiling(optiling::Tile).AddConfig("kirinx90");
    }
};
OP_ADD(W8a8QkvConv1dSiluSplitLocalLM);
} // namespace ops
