# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.18)
project(explicit_model_instances LANGUAGES CXX)

find_package(TorchDelegate REQUIRED)
find_package(Threads REQUIRED)
option(ENABLE_ASAN "Build the example with AddressSanitizer" ON)

set(DELEGATE_COMMON_FLAGS -Wall -Wextra -Werror)
if(ENABLE_ASAN)
    list(APPEND DELEGATE_COMMON_FLAGS -fsanitize=address -fno-omit-frame-pointer -fno-pie -no-pie)
endif()

add_executable(explicit_model_instances main.cpp)
target_compile_features(explicit_model_instances PRIVATE cxx_std_17)
target_compile_options(explicit_model_instances PRIVATE ${DELEGATE_COMMON_FLAGS})
target_link_options(explicit_model_instances PRIVATE ${DELEGATE_COMMON_FLAGS}
    "LINKER:-rpath-link,$ENV{ASCEND_HOME_PATH}/lib64:$ENV{TORCH_PKG_DIR}/lib:$ENV{TORCH_PKG_DIR}.libs")
target_link_directories(explicit_model_instances PRIVATE "$ENV{ASCEND_HOME_PATH}/lib64")
target_link_libraries(explicit_model_instances PRIVATE TorchDelegate::torch_delegate_backend acl_rt Threads::Threads)
