#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set -x
echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
if sudo update-alternatives --set gcc /usr/bin/gcc-16 2>/dev/null; then
    echo "Switched to gcc-16"
elif sudo update-alternatives --set gcc /usr/bin/gcc-15 2>/dev/null; then
    echo "Switched to gcc-15"
elif sudo update-alternatives --set gcc /usr/bin/gcc-14 2>/dev/null; then
    echo "gcc-16/15 not available, fell back to gcc-14"
fi

if gcc --version | head -n1 | grep -q "15\."; then
    if [ -d /home/jenkins/opensource/gcc15 ] \
       && [ -f /home/jenkins/opensource/lib_cache/gtest/include/gtest/gtest.h ] \
       && [ -f /home/jenkins/opensource/lib_cache/gtest/lib/libgtest.a ] \
       && ! [ -f /home/jenkins/opensource/gcc15/lib_cache/gtest/lib/libgtest.a ]; then
        echo "[gtest-backfill] 补全 gcc15/lib_cache/gtest (来自预置 lib_cache/gtest)"
        mkdir -p /home/jenkins/opensource/gcc15/lib_cache/gtest
        cp -r /home/jenkins/opensource/lib_cache/gtest/. /home/jenkins/opensource/gcc15/lib_cache/gtest/
    fi
    rm -rf /home/jenkins/opensource/lib_cache
    if [ -d /home/jenkins/opensource/gcc15 ]; then
        rm -rf /home/jenkins/opensource/gcc15/lib_cache/abseil-cpp
        rm -rf /home/jenkins/opensource/gcc15/lib_cache/device/abseil-cpp
        ln -s /home/jenkins/opensource/gcc15/lib_cache/ /home/jenkins/opensource/lib_cache
    elif [ -d /home/jenkins/opensource/gcc15x86 ]; then
        if [ -f /home/jenkins/opensource/lib_cache/gtest/include/gtest/gtest.h ] \
           && [ -f /home/jenkins/opensource/lib_cache/gtest/lib/libgtest.a ] \
           && ! [ -f /home/jenkins/opensource/gcc15x86/lib_cache/gtest/lib/libgtest.a ]; then
            echo "[gtest-backfill] 补全 gcc15x86/lib_cache/gtest (来自预置 lib_cache/gtest)"
            mkdir -p /home/jenkins/opensource/gcc15x86/lib_cache/gtest
            cp -r /home/jenkins/opensource/lib_cache/gtest/. /home/jenkins/opensource/gcc15x86/lib_cache/gtest/
        fi
        rm -rf /home/jenkins/opensource/gcc15x86/lib_cache/abseil-cpp
        rm -rf /home/jenkins/opensource/gcc15x86/lib_cache/device/abseil-cpp
        ln -s /home/jenkins/opensource/gcc15x86/lib_cache/ /home/jenkins/opensource/lib_cache
    fi
elif gcc --version | head -n1 | grep -q "14\."; then
    gcc --version
else
    gcc --version
    rm -rf /home/jenkins/opensource/lib_cache
    ln -s /home/jenkins/opensource/ubuntu20/lib_cache /home/jenkins/opensource/lib_cache
fi
gcc --version
source /home/jenkins/Ascend/cann/bin/setenv.bash
set +e

# 统一镜像 A 预烘 venv (/opt/venv_td: torch 2.9.0+cpu + torch_delegate/requirements.txt): 主仓 Python UT (tests/python/dopt_lm 等)
# 在模块顶层 import torch, 旧 lv6 镜像靠系统 python 预装 torch; 新镜像中 torch 仅在该 venv. 存在则加入 PATH
# (ctest/pytest 经 python3 使用), 否则沿用系统 python (与旧行为一致).
if [ -d /opt/venv_td/bin ]; then
    export PATH=/opt/venv_td/bin:${PATH}
    python3 -m pytest --version >/dev/null 2>&1 || timeout 300 python3 -m pip install -q pytest -i https://repo.huaweicloud.com/repository/pypi/simple
    echo "[INFO] using baked td venv for UT_Test: $(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null)"
fi

bash build.sh -u --cann_3rd_lib_path="/home/jenkins/opensource"
ret=$?
if [ $ret -ne 200 ] && [ $ret -ne 0 ]; then
    echo "build ut fail"
    exit 1
fi


exit 0
