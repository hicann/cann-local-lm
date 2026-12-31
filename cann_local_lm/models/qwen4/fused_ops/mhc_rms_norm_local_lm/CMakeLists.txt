# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16.0)
project(opp)
find_package(ASC REQUIRED)
set(package_name ${vendor_name})

# The SDK source-package copy target has a timestamp without source-file
# dependencies. Refresh only that generated stamp when this project changes.
file(GLOB qwen_kernel_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${qwen_kernel_sources})
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../common")
    file(GLOB qwen_common_sources CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/../common/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/../common/*.inc")
    if(qwen_common_sources)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${qwen_common_sources})
    endif()
endif()
file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/autogen/copy_kernel_src.timestamp")
# The SDK's JSON rule has no INI dependency either. Remove only this generated
# metadata when reconfiguring so host OpDef dtype/format edits are included.
foreach(qwen_compute_unit IN LISTS ASCEND_COMPUTE_UNIT)
    file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/op_kernel/ascendc_kernels/tbe/op_info_cfg/ai_core/${qwen_compute_unit}/aic-${qwen_compute_unit}-ops-info.json")
endforeach()

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/framework)
    add_subdirectory(framework)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
