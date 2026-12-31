# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

option(CANN_LM_ARM_DECODE_OPTIMIZATIONS
    "Enable the ARMv8.2-A FP16 and dot product decode kernels on compatible devices" OFF)

if(CANN_LM_ARM_DECODE_OPTIMIZATIONS)
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _cann_lm_processor)
    if(NOT _cann_lm_processor MATCHES "^(aarch64|arm64)$")
        message(FATAL_ERROR "CANN_LM_ARM_DECODE_OPTIMIZATIONS requires an ARM64 target")
    endif()
    set_source_files_properties(
        "${CMAKE_CURRENT_LIST_DIR}/../core/component/dspark_speculator/dspark_speculator.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../core/component/dspark_speculator/dspark_model_context.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../core/component/mtp3_speculator/mtp3_speculator.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../core/component/model_executor/model_executor.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../core/component/input_assembler/input_assembler.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../core/component/text_embedding/text_embedding.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../core/component/sampler/sampler.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../pipeline/ple_embedding_table.cpp"
        PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16+dotprod;-O3"
    )
endif()
