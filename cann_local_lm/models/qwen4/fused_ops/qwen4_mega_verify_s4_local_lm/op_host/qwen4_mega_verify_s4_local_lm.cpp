// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_mega_verify_s4_tiling.h"
#include "../op_kernel/qwen4_mega_contract.h"
#include "qwen4_host_utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    auto* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(1);
    yShape->SetDim(0, static_cast<int64_t>(qwen4_mega::kYOutTotalBytes));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context->SetOutputDataType(0, ge::DT_UINT8) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if ((ws == nullptr) || (context->GetRawTilingData() == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    const auto* xShape = context->GetInputShape(53);
    uint32_t maxTokens = qwen4_mega::kMaxLiveTokens;
    if (xShape != nullptr && xShape->GetStorageShape().GetDimNum() >= 1U) {
        const int64_t d0 = xShape->GetStorageShape().GetDim(0);
        if (d0 >= 1 && d0 <= static_cast<int64_t>(qwen4_mega::kMaxLiveTokens)) {
            maxTokens = static_cast<uint32_t>(d0);
        }
    }
    const auto* k0Shape = context->GetInputShape(10);
    uint32_t compiledKvCap = 262144U;
    if (k0Shape != nullptr && k0Shape->GetStorageShape().GetDimNum() >= 2U) {
        const int64_t d0 = k0Shape->GetStorageShape().GetDim(0);
        const int64_t d1 = k0Shape->GetStorageShape().GetDim(1);
        const int64_t capDim = (d0 > d1) ? d0 : d1;
        if (capDim >= 2048 && capDim <= 262144 && (capDim % 2048) == 0) {
            compiledKvCap = static_cast<uint32_t>(capDim);
        }
    }
    optiling::Qwen4MegaVerifyS4Tiling plan;
    plan.set_maxTokens(maxTokens);
    plan.set_modeFlags(compiledKvCap);
    plan.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(plan.GetDataSize());
    ws[0] = 0U;
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(0U) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class Qwen4MegaVerifyS4LocalLM : public OpDef {
public:
    explicit Qwen4MegaVerifyS4LocalLM(const char* name) : OpDef(name)
    {
        // All 54 inputs + 1 output MUST have identical combo list length (4 combos):
        //   0: w0..w9/state = NCHW, rope = UINT8
        //   1: w0..w9/state = ND,   rope = UINT8
        //   2: w0..w9/state = NCHW, rope = FLOAT16
        //   3: w0..w9/state = ND,   rope = FLOAT16
        const std::vector<ge::DataType> u8Types = {ge::DT_UINT8, ge::DT_UINT8, ge::DT_UINT8, ge::DT_UINT8};
        const std::vector<ge::Format> wFmts = {ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_NCHW, ge::FORMAT_ND};
        const std::vector<ge::DataType> i8Types = {ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8};
        const std::vector<ge::DataType> f32Types = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::vector<ge::DataType> f16Types = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
        const std::vector<ge::DataType> i32Types = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::DataType> ropeTypes = {ge::DT_UINT8, ge::DT_UINT8, ge::DT_FLOAT16, ge::DT_FLOAT16};
        const std::vector<ge::Format> ndFmts = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        // In 0..9: Weight segments (4D NCHW [1,1,pages,4096] -> zero TransData, or ND)
        Input("w0").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w1").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w2").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w3").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w4").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w5").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w6").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w7").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w8").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("w9").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);

        // In 10..19: 10x independent QSA K8 caches [2, 262144, 256] int8
        Input("k_0").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_1").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_2").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_3").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_4").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_5").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_6").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_7").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_8").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("k_9").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);

        // In 20..29: 10x independent QSA V8 caches [1, 2, 262144, 256] int8 (patched by patch_epair_k8v8_inplace)
        Input("v_0").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_1").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_2").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_3").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_4").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_5").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_6").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_7").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_8").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);
        Input("v_9").ParamType(REQUIRED).DataType(i8Types).Format(ndFmts);

        // In 30..39: 10x independent QSA K8/V8 scales [4, 262144] float32 (2 K + 2 V planes)
        Input("qsa_scale_0").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_1").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_2").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_3").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_4").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_5").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_6").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_7").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_8").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);
        Input("qsa_scale_9").ParamType(REQUIRED).DataType(f32Types).Format(ndFmts);

        // In 40..49: 10x independent QSA sparse index caches [65536, 128] float16
        Input("qsa_index_0").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_1").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_2").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_3").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_4").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_5").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_6").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_7").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_8").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);
        Input("qsa_index_9").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);

        // In 50..53: RoPE table, in-place state (NCHW/ND), cmd, x_in
        Input("rope_table").ParamType(REQUIRED).DataType(ropeTypes).Format(ndFmts);
        Input("state").ParamType(REQUIRED).DataType(u8Types).Format(wFmts);
        Input("cmd").ParamType(REQUIRED).DataType(i32Types).Format(ndFmts);
        Input("x_in").ParamType(REQUIRED).DataType(f16Types).Format(ndFmts);

        // Out 0: compact y_out [81920] uint8
        Output("y_out").ParamType(REQUIRED).DataType(u8Types).Format(ndFmts);
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(Qwen4MegaVerifyS4LocalLM);
} // namespace ops
