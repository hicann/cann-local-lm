// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/qsa_index_top_k_prefill_tiling.h"
#include <algorithm>
#include "register/op_def_registry.h"

namespace qwen4_qsa_prefill_host {
using namespace qwen4_qsa;

static bool ParseCompactIds(const gert::RuntimeAttrs* attrs, bool& compactIds)
{
    compactIds = false;
    if (attrs == nullptr) {
        return true;
    }
    const auto* val = attrs->GetInt(0);
    if (val == nullptr) {
        return true;
    }
    if (*val != 0 && *val != 1) {
        return false;
    }
    compactIds = (*val != 0);
    return true;
}

static bool IsLegal(const gert::Shape* q, const gert::Shape* k, const gert::Shape* counts, const gert::Shape* lastLive)
{
    if (!q || !k || !counts || q->GetDimNum() != 2 || k->GetDimNum() != 2 || counts->GetDimNum() != 1) {
        return false;
    }
    if (lastLive && !(lastLive->GetDimNum() == 0 || *lastLive == gert::Shape({1}))) {
        return false;
    }
    const auto rows = counts->GetDim(0);
    const auto groups = k->GetDim(0);
    return rows > 0 && rows <= MAX_ROWS && rows % 32 == 0 && q->GetDim(0) == rows * INDEX_HEADS &&
           q->GetDim(1) == 128 && k->GetDim(1) == 128 && groups >= GROUP_BUDGET &&
           groups <= MAX_CONTEXT / GROUP_TOKENS && groups % GROUP_BUDGET == 0;
}

static ge::graphStatus TileIndexTopK(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* q = c->GetInputShape(0);
    const auto* k = c->GetInputShape(1);
    const auto* counts = c->GetInputShape(2);
    const auto* lastLive = c->GetOptionalInputShape(3);
    const gert::Shape* lastLiveShape = lastLive ? &lastLive->GetStorageShape() : nullptr;
    bool compactIds = false;
    if (!q || !k || !counts || !ParseCompactIds(c->GetAttrs(), compactIds) ||
        !IsLegal(&q->GetStorageShape(), &k->GetStorageShape(), &counts->GetStorageShape(), lastLiveShape)) {
        OP_LOGE(c, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    const auto* outDesc = c->GetOutputDesc(0);
    if (outDesc != nullptr) {
        if (outDesc->GetDataType() == ge::DT_UINT16) {
            compactIds = true;
        } else if (outDesc->GetDataType() == ge::DT_INT32 && compactIds) {
            OP_LOGE(c, "compact_ids=1 requires DT_UINT16 output");
            return ge::GRAPH_FAILED;
        }
    }
    auto* data = c->GetTilingData<QsaIndexTopKPrefillTilingData>();
    if (!data) {
        OP_LOGE(c, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    *data = {};
    data->rows = static_cast<uint32_t>(counts->GetStorageShape().GetDim(0));
    data->groups = static_cast<uint32_t>(k->GetStorageShape().GetDim(0));
    data->hasLastLive = (lastLiveShape != nullptr) ? 1U : 0U;
    data->compactIds = compactIds ? 1U : 0U;
    auto* ws = c->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(c, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    if (c->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferIndexTopK(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaIndexTopKPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* k = c->GetInputShape(1);
    const auto* counts = c->GetInputShape(2);
    auto* out = c->GetOutputShape(0);
    bool compactIds = false;
    if (!out || !ParseCompactIds(c->GetAttrs(), compactIds) ||
        !IsLegal(c->GetInputShape(0), k, counts, c->GetOptionalInputShape(3))) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    if (compactIds) {
        *out = gert::Shape({counts->GetDim(0), static_cast<int64_t>(GROUP_BUDGET)});
    } else {
        *out = gert::Shape({counts->GetDim(0), k->GetDim(0) / GROUPS_PER_WORD});
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("QsaIndexTopKPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (c->GetInputDataType(0) != ge::DT_FLOAT16 || c->GetInputDataType(1) != ge::DT_FLOAT16 ||
        c->GetInputDataType(2) != ge::DT_INT32) {
        OP_LOGE(c, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    const auto lastLiveDtype = c->GetOptionalInputDataType(3);
    if (lastLiveDtype != ge::DT_UNDEFINED && lastLiveDtype != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    bool compactIds = false;
    if (!ParseCompactIds(c->GetAttrs(), compactIds)) {
        OP_LOGE(c, "invalid compact_ids attr");
        return ge::GRAPH_FAILED;
    }
    const auto outDtype = compactIds ? ge::DT_UINT16 : ge::DT_INT32;
    if (c->SetOutputDataType(0, outDtype) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace qwen4_qsa_prefill_host

namespace ops {
using namespace qwen4_qsa_prefill_host;

class QsaIndexTopKPrefillLocalLM : public OpDef {
public:
    explicit QsaIndexTopKPrefillLocalLM(const char* name) : OpDef(name)
    {
        Input("index_query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("groups")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("valid_tokens")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("last_live_row")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Output("mask_bits")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_UINT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Attr("compact_ids").AttrType(OPTIONAL).Int(0);
        SetInferShape(InferIndexTopK).SetInferDataType(InferDtype);
        AICore().SetTiling(TileIndexTopK).AddConfig("kirinx90");
    }
};
OP_ADD(QsaIndexTopKPrefillLocalLM);
} // namespace ops
