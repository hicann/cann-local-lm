# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#=============================================================================
# package_set_env_mobile.sh — 共享 fragment: Kirin 系 SOC 的 mobile 编译链 env 逻辑
#
# 由 package_run.sh / package_run_all.sh 在打 .run 时 cat 进生成的 set_env.sh
# (安装后仍为单文件自包含)。两处共用的 SOC/mobile 逻辑只维护这一份, 避免漂移。
#
# 注意: 本文件不直接执行, 也不含 shebang 前置的独立脚本逻辑; 内容以追加方式
#       并入 set_env.sh, 依赖调用方已设置: INSTALL_DIR / SOC_VERSION 等。
#       统一变量名 _PKG_MOBILE (调用方 footer 使用, 用后 unset)。
#=============================================================================

# SOC 为 Kirin 系 (KirinX90/KirinXE90/...) 时自动进入 mobile 分支
# (外置权重 + 权重共享算子 + GE python 插件 op_cpu/op_pass), 无需额外参数。
# 切换目标: export SOC_VERSION=Ascend910_9362 (或任意非 Kirin 值) 即关闭 mobile 分支。
# 以下仅 Kirin 系 (mobile 分支) 生效:
#   GE_EXTERNAL_WEIGHT         2 = 权值外置: 产物为 <out>.omc + weight/*.bin, 运行时加载;
#                              0 = 权值内嵌进 omc (体积大)。mobile 路径默认 2。
#   GE_MOBILE_WEIGHT_SHARE_OPS mobile 路径的共享权重算子白名单 (GE [Mobile] 路径读取):
#                              列出的算子若输入来自同一 FileConstant, 只存一份权重。
#                              默认 MatMulV3,QuantBatchMatmulV4,RmsNorm。
#   ASCEND_CUSTOM_OPP_PATH     GE python 自定义算子插件目录。这里指向包内 op_cpu/,
#                              注册 Bitcast / TransData 的 HostCpu kernel (int4 布局常量折叠)。
#   ASCEND_GE_PY_PASS_PATH     GE python pass 插件目录。这里指向包内 op_pass/,
#                              注册 QbmX2TransDataPass (QBMV4 的 x2 int4 ND→FRACTAL_Z)。
case "$SOC_VERSION" in
    Kirin*|kirin*)
        export GE_EXTERNAL_WEIGHT="${GE_EXTERNAL_WEIGHT:-2}"
        export GE_MOBILE_WEIGHT_SHARE_OPS="${GE_MOBILE_WEIGHT_SHARE_OPS:-MatMulV3,QuantBatchMatmulV4,RmsNorm}"
        # 幂等: 重复 source 不重复追加
        [[ ":${ASCEND_CUSTOM_OPP_PATH:-}:" == *":${INSTALL_DIR}/op_cpu:"* ]] \
            || export ASCEND_CUSTOM_OPP_PATH="${INSTALL_DIR}/op_cpu${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
        [[ ":${ASCEND_GE_PY_PASS_PATH:-}:" == *":${INSTALL_DIR}/op_pass:"* ]] \
            || export ASCEND_GE_PY_PASS_PATH="${INSTALL_DIR}/op_pass${ASCEND_GE_PY_PASS_PATH:+:${ASCEND_GE_PY_PASS_PATH}}"
        [[ ":${LD_LIBRARY_PATH:-}:" == *":${INSTALL_DIR}/op_cpu:"* ]] \
            || export LD_LIBRARY_PATH="${INSTALL_DIR}/op_cpu:${LD_LIBRARY_PATH:-}"
        _PKG_MOBILE=1
        ;;
    *)
        _PKG_MOBILE=0
        ;;
esac
