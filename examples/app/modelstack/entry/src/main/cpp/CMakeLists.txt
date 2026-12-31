cmake_minimum_required(VERSION 3.5.0)
if(DEFINED ENV{DOCK_RESOURCE})
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    add_compile_options("-resource-dir=$ENV{DOCK_RESOURCE}")
    add_link_options(-nostdlib)
    link_libraries(c++_shared c m)
endif()
project(modeldock LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(NATIVERENDER_ROOT_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
set(ENGINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cann_local_lm/engine")
set(THIRD_PARTY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
set(ENGINE_LIBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../libs/arm64-v8a")

# hvigor 通过 HMOS_SDK_NATIVE 传入 SDK native 根。
if(NOT OHOS_SDK_NATIVE)
    if(DEFINED HMOS_SDK_NATIVE AND NOT "${HMOS_SDK_NATIVE}" STREQUAL "")
        set(OHOS_SDK_NATIVE "${HMOS_SDK_NATIVE}")
    endif()
endif()
message(STATUS "infiniLLM推理器: OHOS_SDK_NATIVE=${OHOS_SDK_NATIVE}")

# ── 引擎：从仓库源码交叉编译的产物（见 scripts/build-engine.sh）──
if(NOT EXISTS "${ENGINE_LIBS_DIR}/libcann_lm_engine.so")
    message(FATAL_ERROR
        "libcann_lm_engine.so 缺失：先执行 scripts/build-engine.sh 生成引擎产物 "
        "(${ENGINE_LIBS_DIR})")
endif()

add_library(cann_lm_engine SHARED IMPORTED)
set_target_properties(cann_lm_engine PROPERTIES
    IMPORTED_LOCATION "${ENGINE_LIBS_DIR}/libcann_lm_engine.so"
    INTERFACE_INCLUDE_DIRECTORIES "${ENGINE_ROOT}"
)

# ── NAPI 桥接层 ──
add_library(cannlmcore SHARED
    napi_init.cpp
    engine_bridge.cpp
    nn_probe.cpp
    omc_scan.cpp
)

target_include_directories(cannlmcore PRIVATE
    "${ENGINE_ROOT}"
    "${ENGINE_ROOT}/api/c"
    "${THIRD_PARTY_ROOT}/json/include"
    "${NATIVERENDER_ROOT_PATH}"
)

target_compile_options(cannlmcore PRIVATE -Wall -Wextra)

# NPU 运行时按参考 codelab 的方式「构建期链接」，而不是运行时 dlopen：
# dlopen 走 ndk namespace 时 libneural_network_runtime.so 的依赖头加载失败，
# 导致 OH_NNCompilation_Build 直接失败（日志：failed to map header）。
find_library(NNRT_CORE_LIB neural_network_core PATHS
    "${OHOS_SDK_NATIVE}/../../openharmony/native/sysroot/usr/lib/aarch64-linux-ohos"
    "${OHOS_SDK_NATIVE}/sysroot/usr/lib/aarch64-linux-ohos"
    "${HMOS_SDK_NATIVE}/../../openharmony/native/sysroot/usr/lib/aarch64-linux-ohos"
    "${HMOS_SDK_NATIVE}/sysroot/usr/lib/aarch64-linux-ohos" NO_DEFAULT_PATH)
find_library(NNRT_RUNTIME_LIB neural_network_runtime PATHS
    "${OHOS_SDK_NATIVE}/../../openharmony/native/sysroot/usr/lib/aarch64-linux-ohos"
    "${OHOS_SDK_NATIVE}/sysroot/usr/lib/aarch64-linux-ohos"
    "${HMOS_SDK_NATIVE}/../../openharmony/native/sysroot/usr/lib/aarch64-linux-ohos"
    "${HMOS_SDK_NATIVE}/sysroot/usr/lib/aarch64-linux-ohos" NO_DEFAULT_PATH)
find_library(HIAI_FOUNDATION_LIB hiai_foundation PATHS
    "${OHOS_SDK_NATIVE}/../../hms/native/sysroot/usr/lib/aarch64-linux-ohos"
    "${HMOS_SDK_NATIVE}/../../hms/native/sysroot/usr/lib/aarch64-linux-ohos" NO_DEFAULT_PATH)

target_link_libraries(cannlmcore PUBLIC
    cann_lm_engine
    libace_napi.z.so
    libhilog_ndk.z.so
)
if(NNRT_CORE_LIB)
    target_link_libraries(cannlmcore PUBLIC "${NNRT_CORE_LIB}")
endif()
# runtime 由 core 内部按需加载，显式链接会导致构建期走 extension config 分支
# if(NNRT_RUNTIME_LIB)
#     target_link_libraries(cannlmcore PUBLIC "${NNRT_RUNTIME_LIB}")
# endif()
if(HIAI_FOUNDATION_LIB)
    target_link_libraries(cannlmcore PUBLIC "${HIAI_FOUNDATION_LIB}")
endif()

# 运行时在同目录（libs/arm64-v8a/）查找引擎 .so
target_link_options(cannlmcore PRIVATE "-Wl,-rpath,\$ORIGIN" "-Wl,-soname,libcannlmcore.so")

# Isolate the platform OpenCV dependency from text-only model loading.
set(CV_ROOT "${THIRD_PARTY_ROOT}/opencv")
add_library(dockvision SHARED vision_opencv.cpp)
target_include_directories(dockvision SYSTEM PRIVATE "${CV_ROOT}/include")
set_target_properties(dockvision PROPERTIES SKIP_BUILD_RPATH TRUE)
foreach(module imgcodecs imgproc core)
    set(stub "${CV_ROOT}/libopencv_${module}.z.so.link")
    if(NOT EXISTS "${stub}" OR NOT EXISTS "${CV_ROOT}/include/opencv2/${module}.hpp")
        message(FATAL_ERROR "Run python scripts/stage-opencv.py --device <hdc-target|local> first")
    endif()
    target_link_libraries(dockvision PRIVATE "${stub}")
endforeach()
add_dependencies(cannlmcore dockvision)
if(DEFINED ENV{DOCK_RESOURCE})
    # The external resource headers may come from a different Clang version.
    target_compile_options(dockvision PRIVATE -U__ARM_NEON -U__ARM_NEON__)
endif()
