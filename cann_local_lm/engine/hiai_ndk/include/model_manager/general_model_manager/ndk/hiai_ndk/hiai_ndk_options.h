/**
 * Copyright (c) 2024-2024 Huawei Technologies Co., Ltd. All rights reserved.
 */

#ifndef HIAI_FOUNDATION_HIAI_NDK_HIAI_NDK_OPTIONS_H
#define HIAI_FOUNDATION_HIAI_NDK_HIAI_NDK_OPTIONS_H

#include "neural_network_runtime/neural_network_core.h"

#include "types.h"
#include "hiai_foundation/hiai_options.h"
#include "hiai_foundation/inner_api/hiai_options_inner.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_align.h"

namespace hiai {

Status HIAI_NDK_HiAIOptions_SetBandMode(OH_NNCompilation* nnCompilation, HiAI_BandMode bandMode);

Status HIAI_NDK_HiAIOptions_SetModelCacheStrategy(OH_NNCompilation* nnCompilation,
                                                  HiAI_ModelCacheStrategy modelCacheStrategy);

Status HIAI_NDK_HiAIOptions_SetAsyncModeEnable(OH_NNCompilation* nnCompilation, bool isEnable);
Status HIAI_NDK_HiAIOptions_TrySetAsyncModeEnable(OH_NNCompilation* nnCompilation, bool isEnable);

Status HIAI_NDK_HiAIOptions_SetShareWeightsModelId(OH_NNCompilation* nnCompilation, uint32_t srcModelId);

Status HIAI_NDK_HiAIOptions_SetDeviceMemoryReusePlan(OH_NNCompilation* nnCompilation,
                                                     HiAI_DeviceMemoryReusePlan deviceMemoryReusePlan);

Status HIAI_NDK_HiAIOptions_SetOmOptions(OH_NNCompilation* nnCompilation, HiAI_OmType type, const char* outputDir);
Status HIAI_NDK_HiAIOptions_SetOmAttr(OH_NNCompilation* nnCompilation, const char* key, const char* value);

Status HIAI_NDK_HiAIOptions_SetModelDeviceOrder(OH_NNCompilation* nnCompilation, HiAI_ExecuteDevice* executeDevices,
                                                size_t deviceCount);
HiAI_ExecuteDevice* HIAI_NDK_HiAIOptions_GetModelDeviceOrder(const OH_NNCompilation* nnCompilation);
size_t HIAI_NDK_HiAIOptions_GetModelDeviceCount(const OH_NNCompilation* nnCompilation);
Status HIAI_NDK_HiAIOptions_SetFallbackMode(OH_NNCompilation* nnCompilation, HiAI_FallbackMode fallbackMode);
HiAI_FallbackMode HIAI_NDK_HiAIOptions_GetFallbackMode(const OH_NNCompilation* nnCompilation);

// Sets NPU-only model device order + fallback disabled and verifies readback when runtime symbols are available.
// If symbols are absent on older ROMs or minimal test stubs, logs a warning and returns SUCCESS unless strict=true.
Status HIAI_NDK_HiAIOptions_ConfigureNpuOnlyPolicy(OH_NNCompilation* nnCompilation, bool strict);

} // namespace hiai

#endif
