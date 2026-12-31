// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "qwen4_moe_routed_q3k_tiling.h"

#include <algorithm>
#include <cstdint>

namespace {
constexpr uint32_t kHidden = 2048U;
constexpr uint32_t kInner = 512U;
constexpr uint32_t kMaxTokens = 8192U;
constexpr uint32_t kMaxExperts = 256U;
constexpr uint32_t kMaxTopK = 8U;
constexpr uint32_t kWaveMax = 64U;

inline uint32_t AlignUp32(uint32_t x) { return (x + 31U) & ~31U; }

bool ParsePlan(gert::TilingContext* ctx, Qwen4MoeRoutedQ3kTiling& plan, uint64_t& tkey, uint64_t& wsBytes)
{
    // Inputs:
    // 0: activation [M, 2048] fp16
    // 1: gate_w_lo, 2: gate_w_hi, 3: gate_scales, 4: gate_super
    // 5: down_w_lo, 6: down_w_hi, 7: down_scales, 8: down_super
    // 9: expert_ids [M, topK] int32
    // 10: probabilities [M, topK] fp16
    // 11: last_live_row [1] int32 (optional)
    // 12: shared_down [M, 2048] fp16 (optional)
    // 13: shared_gate [M, 1] fp16 (optional)
    const auto* act = ctx->GetInputShape(0);
    const auto* gLo = ctx->GetInputShape(1);
    const auto* gHi = ctx->GetInputShape(2);
    const auto* gSc = ctx->GetInputShape(3);
    const auto* gSup = ctx->GetInputShape(4);
    const auto* dLo = ctx->GetInputShape(5);
    const auto* dHi = ctx->GetInputShape(6);
    const auto* dSc = ctx->GetInputShape(7);
    const auto* dSup = ctx->GetInputShape(8);
    const auto* eIds = ctx->GetInputShape(9);
    const auto* probs = ctx->GetInputShape(10);
    if (!act || !gLo || !gHi || !gSc || !gSup || !dLo || !dHi || !dSc || !dSup || !eIds || !probs) {
        return false;
    }
    const auto& as = act->GetStorageShape();
    const auto& gls = gLo->GetStorageShape();
    const auto& ghs = gHi->GetStorageShape();
    const auto& gss = gSup->GetStorageShape();
    const auto& dhs = dHi->GetStorageShape();
    const auto& dss = dSup->GetStorageShape();
    const auto& eis = eIds->GetStorageShape();
    if (as.GetDimNum() != 2 || as.GetDim(1) != kHidden)
        return false;
    const uint32_t m = static_cast<uint32_t>(as.GetDim(0));
    const uint32_t e = static_cast<uint32_t>(gls.GetDim(0));
    const uint32_t topK = static_cast<uint32_t>(eis.GetDim(1));
    if (m == 0U || m > kMaxTokens || e == 0U || e > kMaxExperts || topK == 0U || topK > kMaxTopK) {
        return false;
    }

    uint32_t gMode = 0U;
    if (gls.GetDimNum() == 5)
        gMode = 2U;
    else if (ghs.GetDimNum() == 4)
        gMode = 1U;
    const uint32_t dMode = (dhs.GetDimNum() == 4) ? 1U : 0U;

    const uint32_t gSupShift = (gMode == 0U && gss.GetDim(1) == 32) ? 0U : 2U;
    const uint32_t dSupShift = (dMode == 0U && dss.GetDim(1) == 8) ? 0U : 2U;

    if (gMode == 0U && dMode == 0U)
        tkey = TILING_KEY_ROUTED_Q3K_W2W2;
    else if (gMode == 0U && dMode == 1U)
        tkey = TILING_KEY_ROUTED_Q3K_W2W3;
    else if (gMode == 1U && dMode == 1U)
        tkey = TILING_KEY_ROUTED_Q3K_W3W3;
    else if (gMode == 1U && dMode == 0U)
        tkey = TILING_KEY_ROUTED_Q3K_W3W2;
    else if (gMode == 2U && dMode == 0U)
        tkey = TILING_KEY_ROUTED_Q3K_W8W2;
    else
        return false;

    const uint32_t hasLive = (ctx->GetOptionalInputShape(11) != nullptr) ? 1U : 0U;
    const uint32_t hasShared = (ctx->GetOptionalInputShape(12) != nullptr &&
                                ctx->GetOptionalInputShape(13) != nullptr) ?
                                   1U :
                                   0U;

    const uint64_t accBytes = static_cast<uint64_t>(m) * kHidden * sizeof(float);
    const uint64_t guBytes = static_cast<uint64_t>(kWaveMax) * (2U * kInner) * sizeof(uint16_t);
    plan = {m,
            e,
            topK,
            hasLive,
            hasShared,
            gMode,
            dMode,
            gSupShift,
            dSupShift,
            0U,
            0U,
            0U,
            static_cast<uint32_t>(accBytes)};
    wsBytes = accBytes + guBytes + 128ULL;
    return true;
}
} // namespace

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum))
        return ge::GRAPH_FAILED;
    auto* plan = context->GetTilingData<Qwen4MoeRoutedQ3kTiling>();
    if (!plan)
        return ge::GRAPH_FAILED;
    *plan = {};
    uint64_t tkey = 0ULL;
    uint64_t wsBytes = 0ULL;
    if (!ParsePlan(context, *plan, tkey, wsBytes)) {
        OP_LOGE(context, "invalid MoeRoutedSwigluDownQ3kLocalLM shapes");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(tkey) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
    auto* ws = context->GetWorkspaceSizes(1);
    if (!ws)
        return ge::GRAPH_FAILED;
    ws[0] = wsBytes;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus Infer(gert::InferShapeContext* context)
{
    if (!context)
        return GRAPH_FAILED;
    const auto* act = context->GetInputShape(0);
    auto* out = context->GetOutputShape(0);
    if (!act || !out || act->GetDimNum() != 2 || act->GetDim(1) != kHidden)
        return GRAPH_FAILED;
    *out = *act;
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
class MoeRoutedSwigluDownQ3kLocalLM : public OpDef {
public:
    explicit MoeRoutedSwigluDownQ3kLocalLM(const char* name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("gate_w_lo").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("gate_w_hi").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("gate_scales").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("gate_super").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("down_w_lo").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("down_w_hi").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("down_scales").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("down_super").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("expert_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("probabilities").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("shared_down").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("shared_gate").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("result").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::Infer).SetInferDataType(ge::InferType);
        this->AICore().SetTiling(optiling::Tile);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(MoeRoutedSwigluDownQ3kLocalLM);
} // namespace ops
