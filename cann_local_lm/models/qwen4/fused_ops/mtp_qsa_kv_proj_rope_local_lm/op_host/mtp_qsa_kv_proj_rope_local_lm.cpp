// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_contract.h"
#include "qwen4_host_utils.h"
#include "qwen4_qsa_prefill_contract.h"
#include "register/op_def_registry.h"
#include "../op_kernel/mtp_qsa_kv_proj_rope_tiling.h"

#include <cmath>
#include <cstdint>

namespace {
using namespace qwen4_hc;
using namespace qwen4_qsa;

constexpr int64_t kKvProjN = static_cast<int64_t>(kKvHeads * kHeadWidth);              // 512
constexpr int64_t kMinIndexN = static_cast<int64_t>((kIndexHeads + 1U) * kIndexWidth); // 640
constexpr int64_t kMaxIndexN = 1024;

bool ValidOptionalScalarI32(const gert::Shape* shape)
{
    if (shape == nullptr) {
        return true;
    }
    return (shape->GetDimNum() == 0) || (*shape == gert::Shape({1}));
}

bool ValidateShapes(const gert::Shape* mixed, const gert::Shape* wKey, const gert::Shape* wVal, const gert::Shape* wIdx,
                    const gert::Shape* rotary, const gert::Shape* kGain, const gert::Shape* lastLive, int64_t& rowsOut,
                    int64_t& idxNOut)
{
    if (!mixed || !wKey || !wVal || !wIdx || !rotary || !kGain || !ValidOptionalScalarI32(lastLive)) {
        return false;
    }
    if (mixed->GetDimNum() != 2 || wIdx->GetDimNum() != 2) {
        return false;
    }
    const int64_t rows = mixed->GetDim(0);
    const int64_t idxN = wIdx->GetDim(0);
    if (rows < 1 || rows > static_cast<int64_t>(qwen4_hc::kMaxRows) ||
        mixed->GetDim(1) != static_cast<int64_t>(kHidden)) {
        return false;
    }
    if (*wKey != gert::Shape({kKvProjN, static_cast<int64_t>(kHidden)}) ||
        *wVal != gert::Shape({kKvProjN, static_cast<int64_t>(kHidden)}) || idxN < kMinIndexN || idxN > kMaxIndexN ||
        (idxN % 16) != 0 || wIdx->GetDim(1) != static_cast<int64_t>(kHidden) ||
        *rotary != gert::Shape({rows, static_cast<int64_t>(2U * kRotaryWidth)}) ||
        *kGain != gert::Shape({static_cast<int64_t>(kHeadWidth)})) {
        return false;
    }
    rowsOut = rows;
    idxNOut = idxN;
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("MtpQsaKvProjRopeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    int64_t rows = 0;
    int64_t idxN = 0;
    auto* keyOut = c->GetOutputShape(0);
    auto* valOut = c->GetOutputShape(1);
    auto* rawOut = c->GetOutputShape(2);
    if (!keyOut || !valOut || !rawOut ||
        !ValidateShapes(c->GetInputShape(0), c->GetInputShape(1), c->GetInputShape(2), c->GetInputShape(3),
                        c->GetInputShape(4), c->GetInputShape(5), c->GetOptionalInputShape(6), rows, idxN)) {
        OP_LOGE(c, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    *keyOut = gert::Shape({static_cast<int64_t>(kKvHeads), rows, static_cast<int64_t>(kHeadWidth)});
    *valOut = gert::Shape({static_cast<int64_t>(kKvHeads), rows, static_cast<int64_t>(kHeadWidth)});
    *rawOut = gert::Shape({rows, static_cast<int64_t>(kIndexWidth)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("MtpQsaKvProjRopeLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
        if (c->GetInputDataType(i) != ge::DT_FLOAT16) {
            OP_LOGE(c, "expected DT_FLOAT16 input");
            return ge::GRAPH_FAILED;
        }
    }
    const auto liveDt = c->GetOptionalInputDataType(6);
    if (liveDt != ge::DT_UNDEFINED && liveDt != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 for optional last_live_row");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
        if (c->SetOutputDataType(i, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
            OP_LOGE(c, "SetOutputDataType failed");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const auto* mixed = c->GetInputShape(0);
    const auto* wKey = c->GetInputShape(1);
    const auto* wVal = c->GetInputShape(2);
    const auto* wIdx = c->GetInputShape(3);
    const auto* rotary = c->GetInputShape(4);
    const auto* kGain = c->GetInputShape(5);
    const auto* live = c->GetOptionalInputShape(6);
    auto* plan = c->GetTilingData<MtpQsaKvProjRopeTiling>();
    int64_t rows = 0;
    int64_t idxN = 0;
    if (!mixed || !wKey || !wVal || !wIdx || !rotary || !kGain || !plan ||
        !ValidateShapes(&mixed->GetStorageShape(), &wKey->GetStorageShape(), &wVal->GetStorageShape(),
                        &wIdx->GetStorageShape(), &rotary->GetStorageShape(), &kGain->GetStorageShape(),
                        live ? &live->GetStorageShape() : nullptr, rows, idxN)) {
        OP_LOGE(c, "invalid tiling shapes");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
        const auto* desc = c->GetInputDesc(i);
        if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16) {
            OP_LOGE(c, "expected DT_FLOAT16 required input in tiling");
            return ge::GRAPH_FAILED;
        }
    }
    if (live != nullptr) {
        const auto* desc = c->GetOptionalInputDesc(6);
        if (desc == nullptr || desc->GetDataType() != ge::DT_INT32) {
            OP_LOGE(c, "expected DT_INT32 for last_live_row in tiling");
            return ge::GRAPH_FAILED;
        }
    }
    const auto* attrs = c->GetAttrs();
    const auto* epsilon = attrs ? attrs->GetFloat(0) : nullptr;
    if (!epsilon || !(std::isfinite(*epsilon) && *epsilon > 0.0f)) {
        OP_LOGE(c, "invalid epsilon attribute");
        return ge::GRAPH_FAILED;
    }
    plan->rows = static_cast<uint32_t>(rows);
    plan->indexN = static_cast<uint32_t>(idxN);
    plan->epsilon = *epsilon;
    plan->hasLastLiveRow = (live != nullptr) ? 1U : 0U;
    if (c->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = c->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(c, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class MtpQsaKvProjRopeLocalLM : public OpDef {
public:
    explicit MtpQsaKvProjRopeLocalLM(const char* name) : OpDef(name)
    {
        for (const char* port : {"mixed", "k_weight", "v_weight", "index_weight", "rotary", "key_gain"}) {
            Input(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Input("last_live_row").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("index_key_raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(MtpQsaKvProjRopeLocalLM);
} // namespace ops
