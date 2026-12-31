// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "qwen4_moe_q3k_tiling.h"
#include <algorithm>

namespace {
bool ParsePlan(gert::TilingContext* ctx, Qwen4MoeQ3kTiling& plan, uint64_t& tkey)
{
    const auto* x = ctx->GetInputShape(0);
    const auto* inSc = ctx->GetInputShape(1);
    const auto* routes = ctx->GetInputShape(2);
    const auto* gLo = ctx->GetInputShape(3);
    const auto* gHi = ctx->GetInputShape(4);
    const auto* gSc = ctx->GetInputShape(5);
    const auto* gSup = ctx->GetInputShape(6);
    const auto* dLo = ctx->GetInputShape(7);
    const auto* dHi = ctx->GetInputShape(8);
    const auto* dSc = ctx->GetInputShape(9);
    const auto* dSup = ctx->GetInputShape(10);
    if (!x || !inSc || !routes || !gLo || !gHi || !gSc || !gSup || !dLo || !dHi || !dSc || !dSup) {
        return false;
    }
    const auto& xs = x->GetStorageShape();
    const auto& gls = gLo->GetStorageShape();
    const auto& ghs = gHi->GetStorageShape();
    const auto& gss = gSup->GetStorageShape();
    const auto& dhs = dHi->GetStorageShape();
    const auto& dss = dSup->GetStorageShape();
    if (xs.GetDimNum() != 2 || xs.GetDim(1) != 2048) {
        return false;
    }
    const int64_t rows = xs.GetDim(0);
    const int64_t experts = gls.GetDim(0);
    if (rows <= 0 || rows > 64 || (experts != 4 && experts != 64 && experts != 256)) {
        return false;
    }
    // Determine gate_mode: 0=W2_G16, 1=W3_G16, 2=W8_G32
    uint32_t gMode = 0U;
    if (gls.GetDimNum() == 5) {
        gMode = 2U; // W8_G32: [E, 64, 64, 16, 32]
    } else if (ghs.GetDimNum() == 4) {
        gMode = 1U; // W3_G16: hi1 [E, 32, 64, 128]
    } else {
        gMode = 0U; // W2_G16: hi1 [1]
    }
    // Determine down_mode: 0=W2_G16, 1=W3_G16
    const uint32_t dMode = (dhs.GetDimNum() == 4) ? 1U : 0U;

    const uint32_t gSupShift = (gMode == 0U && gss.GetDim(1) == 32) ? 0U : 2U;
    const uint32_t dSupShift = (dMode == 0U && dss.GetDim(1) == 8) ? 0U : 2U;

    if (gMode == 0U && dMode == 0U)
        tkey = kTilingKeyW2W2;
    else if (gMode == 0U && dMode == 1U)
        tkey = kTilingKeyW2W3;
    else if (gMode == 1U && dMode == 1U)
        tkey = kTilingKeyW3W3;
    else if (gMode == 1U && dMode == 0U)
        tkey = kTilingKeyW3W2;
    else if (gMode == 2U && dMode == 0U)
        tkey = kTilingKeyW8W2;
    else
        return false;

    plan = {static_cast<uint32_t>(rows), static_cast<uint32_t>(experts), gMode, dMode, gSupShift, dSupShift};
    return true;
}
} // namespace

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    auto* plan = context->GetTilingData<Qwen4MoeQ3kTiling>();
    if (!plan) {
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    uint64_t tkey = 0ULL;
    if (!ParsePlan(context, *plan, tkey)) {
        OP_LOGE(context, "invalid MoeExpertSwigluDownQ3kLocalLM shapes");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(tkey) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (!ws) {
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus Infer(gert::InferShapeContext* context)
{
    if (!context)
        return GRAPH_FAILED;
    const auto* x = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    if (!x || !y || x->GetDimNum() != 2 || x->GetDim(1) != 2048) {
        return GRAPH_FAILED;
    }
    *y = gert::Shape({x->GetDim(0), 2048});
    return GRAPH_SUCCESS;
}

static graphStatus InferType(gert::InferDataTypeContext* context)
{
    if (!context)
        return GRAPH_FAILED;
    return context->SetOutputDataType(0, DT_FLOAT16);
}
} // namespace ge

namespace ops {
class MoeExpertSwigluDownQ3kLocalLM : public OpDef {
public:
    explicit MoeExpertSwigluDownQ3kLocalLM(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("input_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("routes").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("gate_w_lo").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("gate_w_hi").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("gate_scales").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("gate_super").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("down_w_lo").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("down_w_hi").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("down_scales").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("down_super").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::Infer).SetInferDataType(ge::InferType);
        this->AICore().SetTiling(optiling::Tile);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MoeExpertSwigluDownQ3kLocalLM);
} // namespace ops
