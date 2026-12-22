# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
file(GLOB TORCH_DELEGATE_COMMON_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/common/*.cc"
)
file(GLOB TORCH_DELEGATE_BACKEND_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/backend/*.cc"
)
file(GLOB TORCH_DELEGATE_FALLBACK_CODEGEN_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/fallback_codegen/*.cc"
)
file(GLOB TORCH_DELEGATE_PARTITIONER_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/partitioner/*.cc"
)
file(GLOB TORCH_DELEGATE_CODEGEN_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/*.cc"
)
file(GLOB TORCH_DELEGATE_RUNTIME_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/*.cc"
)

set(TORCH_DELEGATE_LIBRARY_SOURCES
    ${TORCH_DELEGATE_COMMON_SOURCES}
    ${TORCH_DELEGATE_BACKEND_SOURCES}
    ${TORCH_DELEGATE_FALLBACK_CODEGEN_SOURCES}
    ${TORCH_DELEGATE_PARTITIONER_SOURCES}
    ${TORCH_DELEGATE_CODEGEN_SOURCES}
    ${TORCH_DELEGATE_RUNTIME_SOURCES}
)

set(TORCH_DELEGATE_GE_RUNNER_V2_BACKEND_LINK_TARGET
    "${TORCH_DELEGATE_GE_RUNNER_V2_LINK_TARGET}"
)

if(TORCH_DELEGATE_GE_RUNNER_V2_BACKEND_LINK_TARGET STREQUAL "ge_runner_v2_stub")
    set(TORCH_DELEGATE_GE_RUNNER_V2_BACKEND_LINK_TARGET
        "$<BUILD_INTERFACE:ge_runner_v2_stub>"
    )
endif()

add_library(torch_delegate_backend SHARED ${TORCH_DELEGATE_LIBRARY_SOURCES})

target_include_directories(torch_delegate_backend SYSTEM PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc/external>
    $<INSTALL_INTERFACE:inc>
)

target_include_directories(torch_delegate_backend SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TORCH_INCLUDE_DIRS}
)

target_link_libraries(torch_delegate_backend PUBLIC
    graph
    graph_base
    metadef
)

# libge_compiler 不参与链接：离线编译入口（aclgrphBuild*）由 csrc/codegen/ge_compiler_api.cc 在首次使用时
# dlopen("libge_compiler.so") 按需加载。这样 libtorch_delegate_backend.so 不再携带 DT_NEEDED: libge_compiler.so，
# 仅部署执行 deployable.epair（只装 CANN runtime、未装 compiler/toolkit）的环境也能加载 backend；
# 也不存在"配置期按目录布局找不到库就整体禁用离线编译"的问题。
target_link_libraries(torch_delegate_backend PRIVATE
    acl_rt
    libtorch_cpu::libtorch_cpu
    nlohmann_json::nlohmann_json
    ascendcl_headers
    ${TORCH_DELEGATE_GE_RUNNER_V2_BACKEND_LINK_TARGET}
)

# CXX11 ABI 单源：backend 自身与 runner.so 编译命令共用同一取值，经编译定义注入 CompileOptions。
set(TORCH_DELEGATE_CXX11_ABI 1 CACHE STRING "Value of _GLIBCXX_USE_CXX11_ABI used by backend and generated runner.so")
target_compile_definitions(torch_delegate_backend PRIVATE
    _GLIBCXX_USE_CXX11_ABI=${TORCH_DELEGATE_CXX11_ABI}
    TORCH_DELEGATE_CXX11_ABI=${TORCH_DELEGATE_CXX11_ABI}
)
target_compile_definitions(torch_delegate_backend PRIVATE TORCH_DELEGATE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# deployable manifest 的 compile.td_build_version 来源（build.conf 版本经 TORCH_DELEGATE_PACKAGE_VERSION 注入）。
target_compile_definitions(torch_delegate_backend PRIVATE
    TORCH_DELEGATE_TD_BUILD_VERSION="${TORCH_DELEGATE_PACKAGE_VERSION}"
)
target_compile_options(torch_delegate_backend PRIVATE ${DELEGATE_COMMON_FLAGS})
target_link_options(torch_delegate_backend PRIVATE ${DELEGATE_COMMON_FLAGS})

if(NOT BUILD_TESTS)
    # Install rules for packaging
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/inc/external/torch_delegate"
        DESTINATION "inc"
        FILES_MATCHING PATTERN "*.h"
    )

    install(TARGETS torch_delegate_backend
        EXPORT TorchDelegateTargets
        LIBRARY DESTINATION "lib"
    )

    install(EXPORT TorchDelegateTargets
        FILE TorchDelegateTargets.cmake
        NAMESPACE TorchDelegate::
        DESTINATION "lib/cmake/TorchDelegate"
    )
endif()
