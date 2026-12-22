# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or in compliance with the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# deployable_e2e 示例：annotated.epair -> deployable.epair -> td::aot::LoadEpair 的真机端到端入口。
# compile_deployable（EpairCompiler）/ run_deployable（td::aot）链接真实的 torch_delegate_backend 与 ACL runtime，
# 不注入测试 stub 及其 RPATH（stub 只在 BUILD_TESTS=ON 的测试树内生效），因此可按 run.sh 在真机运行：
#   cmake -S <repo>/torch_delegate -B <build> -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=ON ...
set(_TD_EXAMPLE_OUTPUT_DIR "${CMAKE_BINARY_DIR}/examples/deployable_e2e")
foreach(_td_example_tool compile_deployable run_deployable)
    add_executable(${_td_example_tool}
        "${PROJECT_SOURCE_DIR}/examples/deployable_e2e/${_td_example_tool}.cc"
    )
    set_target_properties(${_td_example_tool} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${_TD_EXAMPLE_OUTPUT_DIR}"
    )
    target_include_directories(${_td_example_tool} SYSTEM PRIVATE
        "${PROJECT_SOURCE_DIR}/csrc/inc/external"
    )
    # libtorch_cpu 仅提供 -rpath-link 提示（backend 的传递依赖 libopenblas 需要 torch.libs 下的 libgfortran），
    # 示例本身不包含任何 libtorch 头文件。
    target_link_libraries(${_td_example_tool} PRIVATE torch_delegate_backend acl_rt libtorch_cpu::libtorch_cpu)
    target_compile_options(${_td_example_tool} PRIVATE ${DELEGATE_COMMON_FLAGS})
    target_link_options(${_td_example_tool} PRIVATE
        ${DELEGATE_COMMON_FLAGS}
        # backend 作为共享库允许少量由部署宿主（如 torch_npu 运行时）在加载期提供的符号保持未定义
        #（如 GetRegisteredIrDefV2）；链接可执行文件时须容忍，否则在没有导出该符号的 CANN 目录布局下链接失败。
        -Wl,--allow-shlib-undefined
    )
endforeach()
unset(_td_example_tool)
