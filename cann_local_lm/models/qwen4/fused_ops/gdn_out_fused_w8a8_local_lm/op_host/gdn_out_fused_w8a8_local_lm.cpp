// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/gdn_out_fused_w8a8_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int64_t kHeads = 32;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kK = kHeads * kHeadDim; // 4096
constexpr int64_t kN = 2048;
constexpr int64_t kMinRows = 128;
constexpr int64_t kMaxRows = 8192;

bool ValidInputs(const gert::Shape* recurrent, const gert::Shape* z, const gert::Shape* gain,
                 const gert::Shape* packedX2, const gert::Shape* bias, const gert::Shape* x2Scale,
                 const gert::Shape* lastLive, int64_t& mOut)
{
    if (!recurrent || !z || !gain || !packedX2 || !bias || !x2Scale || !lastLive) {
        return false;
    }
    if (recurrent->GetDimNum() != 3 || recurrent->GetDim(1) != kHeads || recurrent->GetDim(2) != kHeadDim) {
        return false;
    }
    const int64_t m = recurrent->GetDim(0);
    if (m < kMinRows || m > kMaxRows || (m % kMinRows) != 0) {
        return false;
    }
    if (*z != gert::Shape({m, kK}) || *gain != gert::Shape({kHeadDim}) || *packedX2 != gert::Shape({kN, kK}) ||
        *bias != gert::Shape({kN}) || *x2Scale != gert::Shape({kN}) ||
        (lastLive->GetDimNum() != 0 && *lastLive != gert::Shape({1}))) {
        return false;
    }
    mOut = m;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GdnOutFusedW8a8LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    int64_t m = 0;
    auto* y = context->GetOutputShape(0);
    if (!y || !ValidInputs(context->GetInputShape(0), context->GetInputShape(1), context->GetInputShape(2),
                           context->GetInputShape(3), context->GetInputShape(4), context->GetInputShape(5),
                           context->GetInputShape(6), m)) {
        OP_LOGE(context, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({m, kN});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("GdnOutFusedW8a8LocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 || context->GetInputDataType(1) != ge::DT_FLOAT16 ||
        context->GetInputDataType(2) != ge::DT_FLOAT16 || context->GetInputDataType(3) != ge::DT_INT8 ||
        context->GetInputDataType(4) != ge::DT_FLOAT16 || context->GetInputDataType(5) != ge::DT_UINT64 ||
        context->GetInputDataType(6) != ge::DT_INT32) {
        OP_LOGE(context, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* eps = (attrs != nullptr) ? attrs->GetFloat(0) : nullptr;
    const float epsVal = (eps != nullptr) ? *eps : 1e-6f;
    if (!(std::isfinite(epsVal) && epsVal > 0.0f)) {
        OP_LOGE(context, "invalid epsilon attribute");
        return ge::GRAPH_FAILED;
    }
    const auto* rec = context->GetInputShape(0);
    const auto* z = context->GetInputShape(1);
    const auto* gain = context->GetInputShape(2);
    const auto* packedX2 = context->GetInputShape(3);
    const auto* bias = context->GetInputShape(4);
    const auto* x2Scale = context->GetInputShape(5);
    const auto* lastLive = context->GetInputShape(6);
    auto* plan = context->GetTilingData<GdnOutFusedW8a8Tiling>();
    int64_t m = 0;
    if (!rec || !z || !gain || !packedX2 || !bias || !x2Scale || !lastLive || !plan ||
        !ValidInputs(&rec->GetStorageShape(), &z->GetStorageShape(), &gain->GetStorageShape(),
                     &packedX2->GetStorageShape(), &bias->GetStorageShape(), &x2Scale->GetStorageShape(),
                     &lastLive->GetStorageShape(), m)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    plan->m = static_cast<uint32_t>(m);
    plan->n = static_cast<uint32_t>(kN);
    plan->k = static_cast<uint32_t>(kK);
    plan->epsilon = epsVal;
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0ULL;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class GdnOutFusedW8a8LocalLM : public OpDef {
public:
    explicit GdnOutFusedW8a8LocalLM(const char* name) : OpDef(name)
    {
        Input("recurrent").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("packed_x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("x2_scale").ParamType(REQUIRED).DataType({ge::DT_UINT64}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(OPTIONAL).Float(1e-6f);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(GdnOutFusedW8a8LocalLM);
} // namespace ops
