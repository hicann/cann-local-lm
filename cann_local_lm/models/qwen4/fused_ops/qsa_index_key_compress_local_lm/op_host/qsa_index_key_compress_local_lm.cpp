// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cmath>

namespace {
using namespace qwen4_qsa;

bool Legal(const gert::Shape* raw, const gert::Shape* tail, const gert::Shape* rotary, const gert::Shape* gain,
           const gert::Shape* extent, const gert::Shape* lastLive)
{
    if (!raw || !tail || !rotary || !gain || !extent || raw->GetDimNum() != 2)
        return false;
    if (lastLive && !(lastLive->GetDimNum() == 0 || *lastLive == gert::Shape({1})))
        return false;
    const auto rows = raw->GetDim(0);
    if (rows <= 0 || rows > kMaxRows)
        return false;
    const auto groups = (rows + kGroupTokens - 1) / kGroupTokens;
    return raw->GetDim(1) == kIndexWidth && *tail == gert::Shape({kGroupTokens, kIndexWidth}) &&
           *rotary == gert::Shape({groups, 2 * kRotaryWidth}) && *gain == gert::Shape({kIndexWidth}) &&
           *extent == gert::Shape({2});
}

ge::graphStatus Tile(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* shapes[5] = {};
    for (uint32_t i = 0; i < 5; ++i) {
        shapes[i] = c->GetInputShape(i);
        if (!shapes[i]) {
            OP_LOGE(c, "invalid tiling parameters");
            return ge::GRAPH_FAILED;
        }
    }
    const auto* lastLive = c->GetOptionalInputShape(5);
    const gert::Shape* lastLiveShape = lastLive ? &lastLive->GetStorageShape() : nullptr;
    if (!Legal(&shapes[0]->GetStorageShape(), &shapes[1]->GetStorageShape(), &shapes[2]->GetStorageShape(),
               &shapes[3]->GetStorageShape(), &shapes[4]->GetStorageShape(), lastLiveShape)) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    auto* data = c->GetTilingData<Qwen4QsaCompressTiling>();
    const auto* attrs = c->GetAttrs();
    const auto* epsilon = attrs ? attrs->GetFloat(0) : nullptr;
    if (!data || !epsilon || !(std::isfinite(*epsilon) && *epsilon > 0.0f)) {
        OP_LOGE(c, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *data = {};
    data->rows = static_cast<uint32_t>(shapes[0]->GetStorageShape().GetDim(0));
    data->groups = static_cast<uint32_t>(shapes[2]->GetStorageShape().GetDim(0));
    data->epsilon = *epsilon;
    data->reserved = (lastLiveShape != nullptr) ? 1U : 0U;
    static_assert(sizeof(Qwen4QsaCompressTiling) % 8U == 0U, "Qwen4QsaCompressTiling must be 8-byte aligned");
    if (c->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = c->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(c, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Shapes(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaIndexKeyCompressLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!Legal(c->GetInputShape(0), c->GetInputShape(1), c->GetInputShape(2), c->GetInputShape(3), c->GetInputShape(4),
               c->GetOptionalInputShape(5))) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    auto* out0 = c->GetOutputShape(0);
    auto* out1 = c->GetOutputShape(1);
    auto* out2 = c->GetOutputShape(2);
    if (!out0 || !out1 || !out2) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    *out0 = gert::Shape({c->GetInputShape(2)->GetDim(0), kIndexWidth});
    *out1 = gert::Shape({5, kGroupTokens, kIndexWidth});
    *out2 = gert::Shape({8});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Dtypes(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaIndexKeyCompressLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        if (c->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(c, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    if (c->GetInputDataType(4) != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 extent");
        return ge::GRAPH_FAILED;
    }
    const auto lastLiveDtype = c->GetOptionalInputDataType(5);
    if (lastLiveDtype != ge::DT_UNDEFINED && lastLiveDtype != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    if (c->SetOutputDataType(0, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS ||
        c->SetOutputDataType(1, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS ||
        c->SetOutputDataType(2, ge::DT_INT32) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class QsaIndexKeyCompressLocalLM : public OpDef {
public:
    explicit QsaIndexKeyCompressLocalLM(const char* name) : OpDef(name)
    {
        for (const char* input : {"raw", "tail", "group_rotary", "gain"}) {
            Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("groups").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("tail_checkpoints").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("append_info").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(Shapes).SetInferDataType(Dtypes);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(QsaIndexKeyCompressLocalLM);
} // namespace ops
