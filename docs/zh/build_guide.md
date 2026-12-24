# cann-local-lm构建指南

简体中文 | [English](../en/build_guide.md)

> **适用范围**：本文档面向 **cann_local_lm（Kirin / HarmonyOS omc 链路）**。如需构建 **ExecuTorch-NPU（Ascend ExecuTorch Backend）**，请前往 [ExecuTorch-NPU 源码构建](../../executorch_npu/docs/build.md)（使用独立的 `executorch_npu/build.sh` 与环境基线）。

> 本文档聚焦 **cann-local-lm构建**：构建前置（Part 1）→ 快速构建（Part 2）→ 速查/FAQ（Part 3）。安装与使用见 [快速入门](QUICKSTART.md)。

# Part 1: 构建准备

## 系统级基础工具（所有构建必需）

| 工具 | 版本要求 | 本机实测 | 获取方式 | 用途 |
|------|---------|---------|---------|------|
| **gcc / g++** | >= 8.0且 < 14.0 | 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1) | `apt install build-essential` | C++ 编译（`-Wall -Wextra -Werror` 零警告） |
| **cmake** | >= 3.18 | 3.20.5 | `apt install cmake` | C++ 统一构建（顶层CMakeLists） |
| **make** | GNU Make | 4.3 | `apt install build-essential`（自带） | cmake构建执行 |
| **Python** | >= 3.10 | 3.12.9 | `apt install python3 python3-venv python3-pip` | whl打包（pip） |
| **patchelf** | 任意（缺失则跳过rpath） | 0.18.0 | `apt install patchelf` | 打 `.run` 包时设 .so rpath（缺失不阻塞，靠 `set_env.sh` 的LD_LIBRARY_PATH） |
| **makeself** | >= 2.5.0 | `/usr/bin/makeself`（已装） | 由三方库构建产出，或 `apt install makeself` | 打 `.run` 自解压包 |
| **git-lfs** | 任意 | 3.4.1 | `apt install git-lfs` | `pull_models.sh` 拉取HF模型权重 |
| **pip** | 任意 | 随python3-pip | `apt install python3-pip` | converter whl打包（`--no-deps` 纯源码） |
| **java (JRE)** | 任意 | openjdk 21.0.10 ✓ | `apt install default-jre` | 仅 `--pkg` Kirin 后端交叉编译阶段的 OHOS 签名需要；日常 `cpp`/`wheel` 不需要 |

一键安装（Ubuntu/Debian）：

```bash
apt install -y cmake build-essential python3 python3-venv python3-pip patchelf git-lfs default-jre
```

> **C++ 三方库（nlohmann_json / GTest / makeself）**：非预装依赖，由 `bash scripts/build.sh third_party` 自动下载+编译到 `output/third_party`，属构建动作非环境依赖。

## CANN包

CANN包是**外部预置**，本仓不构建，按目标 SOC 选 toolkit + ops 包：

- **Kirin 模型**：用 mobile-station toolkit（mobile 编译链专用）+ KirinX90 ops
- **Ascend 模型**：用标准 toolkit + 按 SOC 选 ops

**版本基线**：

```bash
CANN_VERSION=9.3.0
SOC_VERSION=KirinX90      # KirinX90; 910 用 Ascend910_9362; 950DT 用 Ascend950DT_9575; 350 用 Ascend350_354f
```

### 编译 Kirin 模型

| 组件 | 版本 | 获取 |
|------|------|------|
| CANN toolkit mobile station | >= 9.3.0 | [下载](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run) |
| CANN ops（KirinX90） | >= 9.3.0 | [下载](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-kirinx90-ops_9.3.0_linux-x86_64.run) |

> CANN toolkit mobile station 当前仅支持x86版本，arm版本构建中

### 编译 Ascend 模型

| 组件 | 版本 | 获取 |
|------|------|------|
| CANN toolkit | >= 9.3.0 | [master 下载](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master) 或官网发布版 |
| CANN ops | 按 SOC | Ascend910 → `Ascend910-ops`；950DT → `950-ops`；Ascend350 → `Ascend-cann-350-ops` |

> KirinX90 走 mobile-station toolkit，**不**用标准 toolkit 的 `Ascend910-ops` / `ops-nn` 等。
>
> Ascend350 注意：toolkit 自带 `config/ascend350` 仅 ops-info 无 kernel，必须叠加 350-ops 包（`check_env.sh` 有前置校验）。

### 安装步骤

两种 toolkit 安装步骤一致，仅包名差异（mobile-station 包名带 `-mobile-station` 后缀）：

```bash
# 以 CANN 9.3.0 / x86_64 / KirinX90 / 安装到 ~/Ascend 为例
install_path=$HOME/Ascend
cann_version=9.3.0
arch=x86_64
soc_name=kirinx90          # Ascend 模型按 SOC 改：ascend910 / ascend350 / ...
toolkit_suffix=mobile-station  # Ascend 模型留空（标准 toolkit 包名无后缀）

# 1. toolkit（mobile-station 包名带后缀；标准 toolkit 无后缀）
chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}${toolkit_suffix:+-$toolkit_suffix}.run
./Ascend-cann-toolkit_${cann_version}_linux-${arch}${toolkit_suffix:+-$toolkit_suffix}.run --install --install-path=${install_path}

# 2. ops 算子包
chmod +x Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run
./Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run --install --install-path=${install_path}

# 3. 建符号链接（GE 通过此路径找 platform_config）
ln -s ${install_path}/cann-${cann_version} ${install_path}/cann
```

安装后验证：

```bash
source $HOME/Ascend/cann/set_env.sh
echo $ASCEND_HOME_PATH   # 期望： .../cann-9.3.0（单层，指向 toolkit 安装根）
```

> 后续所有 `source $HOME/Ascend/cann/set_env.sh` 均指向此路径。如安装到其他路径，替换 `$HOME/Ascend` 为实际路径。
>
> CANN同时是运行依赖：运行 `cann_lm_compile` 编omc + NPU出字都需CANN lib64。多套CANN并存的切换管理（unset防污染等）属运维细节。

## OHOS交叉编译套件

> 仅 `build.sh --pkg` 的 Kirin 后端交叉编译阶段需要——用于编译部署到 Kirin/HarmonyOS 设备的 `libcann_lm_engine.so` + smoke/bbit 二进制（鸿蒙用 musl libc，与本机 glibc 不兼容，须用 OHOS SDK 的 clang + sysroot 交叉编译）。日常 `scripts/build.sh cpp/wheel` 不需要。

### 下载

command-line-tools需人工浏览器下载（API返回403需登录）：

1. 访问 [华为开发者 - Command Line Tools](https://developer.huawei.com/consumer/cn/download/command-line-tools-for-hmos)
2. 登录华为开发者账号
3. 下载 **Command Line Tools for Linux**（如 `commandline-tools-linux-arm64-26.0.0.851.zip`）

### 内容

zip解压后包含：

| 目录 | 内容 |
|------|------|
| `command-line-tools/sdk/default/openharmony/native/llvm/bin/clang` | OHOS专用编译器（clang 15.0.4，ARM-native，自带builtins/crt） |
| `command-line-tools/sdk/default/openharmony/native/sysroot/` | OHOS musl sysroot（鸿蒙libc头文件/库） |
| `command-line-tools/sdk/default/openharmony/toolchains/lib/binary-sign-tool.jar` | 二进制签名工具（鸿蒙要求 .so签名） |
| `command-line-tools/sdk/default/openharmony/native/build/cmake/ohos.toolchain.cmake` | OHOS官方CMake工具链 |

### 安装与配置

```bash
# 1. 解压 zip
unzip -oq commandline-tools-linux-arm64-*.zip -d /your/ohos-sdk-path

# 2. 设环境变量（指向 native 子目录）
export OHOS_SDK_NATIVE=/your/ohos-sdk-path/command-line-tools/sdk/default/openharmony/native

# 3. 拷签名工具到仓内 tools/（build.sh 硬检查 tools/binary-sign-tool.jar）
mkdir -p tools/
cp /your/ohos-sdk-path/command-line-tools/sdk/default/openharmony/toolchains/lib/binary-sign-tool.jar tools/

# 4. 安装 java（签名步骤需要）
apt install -y default-jre
```

### 验证

```bash
$OHOS_SDK_NATIVE/llvm/bin/clang --version   # 期望： 文件存在
ls $OHOS_SDK_NATIVE/sysroot                 # 期望： 目录存在
ls tools/binary-sign-tool.jar                # 期望： 文件存在
```

## 运行时环境说明

cann-local-lm 的运行时分为两套互相隔离的环境：

| 环境 | 用途 | torch | torch_npu | 位置 |
|------|------|-------|-----------|------|
| **P1 converter venv** | 导出 epair + 量化 Step B 消费 | 2.9.0+cpu | 装（vendored torchair 来源，stub 覆盖不使用） | `.venv`（用户自建） |
| **P2 系统python** | NPU 出字 + 量化 Step A（dopt GPTQ） | 2.9.0 | 2.9.0.post9 | 系统python |

> **P1/P2 隔离根因**：converter 通过 td stub 机制（`FakeModuleBuilder` 在 `sys.modules` 伪造 `torchair.core._torchair`）实现与 torch_npu 解耦——P1 装 torch_npu 仅为获取 vendored torchair，本体被 stub 覆盖不使用；P2 装 真torch_npu 跑 NPU。两者隔离不能共用。

### P1 converter venv

CPU-only venv，converter 设备无关（不需 NPU）。安装方式见 [快速入门](QUICKSTART.md) 「前置」节（一条 `pip install` 装 torch + torch_npu + cann_local_lm wheel 含 vendored td + 运行时依赖）。

> torchair 来源二选一：推荐 torch_npu vendored（`install.sh` 一键装 torch + torch_npu）；亦可用独立 torchair 包替代（`build.sh check/deps` 二者皆接受）。

### P2 系统python + torch_npu/NPU

量化  + NPU 出字共用 P2 系统 python 、 torch_npu + NPU，独立于 P1 venv。

> **安装顺序**：先装 CANN toolkit 再装 TorchNPU（.so 依赖 CANN lib64）。Kirin 处理器仅依赖 PyTorch，不需 TorchNPU（走 hiai ACL）。
>
> **torch_npu 三重版本绑定**（torch_npu ↔ torch 1:1 + torch_npu ↔ CANN + torch ↔ Python）：错配报 undefined symbol / ABI 不兼容。权威配套表见 [COMPATIBILITY.md](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)。本机 P2 用 TorchNPU 26.1.1（torch_npu 2.9.0.post9 + torch 2.9.0 + CANN 9.3.0）。

| 组件 | 版本 | 来源 |
|------|------|------|
| python | 3.12.9 | `/opt/buildtools/python-3.12.9/bin/python3` |
| torch | 2.9.0 | 系统预装 |
| torch_npu | 2.9.0.post9 | TorchNPU 26.1.1（配 CANN 9.3.0） |
| torchaudio | 2.9.0 | `pip install torchaudio==2.9.0 --force-reinstall --no-deps --user`（匹配 torch 2.9.0） |

> `DOPT_PYTHON` 由 `_env_common.sh` 的 `_resolve_dopt_python` 自动探测（找能 `import torch_npu` 的 python），换机器无需改。
>
> 完整包列表见 [`scripts/requirements-p2.txt`](../../scripts/requirements-p2.txt) + [`scripts/requirements-p2-npu.txt`](../../scripts/requirements-p2-npu.txt)。

### Kirin 设备侧（设备自带，host 不装）

Kirin/HarmonyOS 设备跑 `cllm generate`（经 `libcann_lm_engine.so` + hiai ACL），host 不需装任何依赖——设备自带 musl libc + `libneural_network_core.so`（Hiai/NNRT）。engine .so 由 host 交叉编译产（OHOS 套件）部署到设备。

---

# Part 2: 快速构建

```bash
source $HOME/Ascend/cann/set_env.sh
export OHOS_SDK_NATIVE=<解压目录>/command-line-tools/sdk/default/openharmony/native

bash build.sh --pkg
```

> `--pkg` 构建内容：third_party（三方库）→ cpp（cann_lm_compile C++ 编译）→ wheel（cann_local_lm 含 vendored td + engine whl）→ engine OHOS 交叉编译 + 签名（产 signed whl，需 OHOS SDK + java）→ package（`.run` 打包）。首次运行自动下载三方库，后续幂等跳过。

产物落 `build_out/`：

- `cann_local_lm_converter-*.run`—— 含 `cann_lm_compile` + `libtorch_delegate_backend.so` + `libcustom_pass_plugin.so` + `op_cpu/` + `op_pass/` + `wheels/cann_local_lm-*.whl`（含 vendored torch_delegate）+ set_env.sh
- `cann_local_lm_engine-*.whl`（engine python ctypes 绑定 whl，纯 python 不含 .so）
- `cann_local_lm_engine-*+signed*.whl`（engine 签名 wheel，含已签名 `libcann_lm_engine.so` 在 `cann_local_lm/lib/`，鸿蒙部署用；**需 OHOS SDK**，缺 SDK 时跳过）

> [快速入门](QUICKSTART.md) — 安装与端到端用例
---

# Part 3: 速查

## 版本配置（scripts/cann_lm_compile/build.conf）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `CANN_VERSION` | `9.3.0` | CANN 版本（>= 9.3.0） |
| `TORCH_VERSION` | `2.9.0` | P1 venv torch 版本 |
| `SOC_VERSION` | `KirinX90` | omc 编译目标 SOC（910 → `Ascend910_9362`；950DT → `Ascend950DT_9575`；350 → `Ascend350_354f`） |
| `CONVERTER_PYTHON` | `${TORCH_DELEGATE_HOME}/.venv/bin/python` | P1 venv python（PURE_PY 模式导出时覆盖为自建 venv 的 python） |
| `DOPT_PYTHON` | _（自动探测）_ | P2 系统 python（用于 NPU 量化） |

> 环境中已设置的变量不会被覆盖。切换版本/路径时编辑 `scripts/cann_lm_compile/build.conf` 或 export 覆盖。

## scripts/build.sh subcommand flags

> 根 `build.sh` 自包含全部子命令（唯一入口，CI 直接用）；`scripts/build.sh` 为 thin 透传（等价 `bash build.sh`）。下列为子命令（日常开发用）。

| 子命令 | flags | 说明 |
|--------|-------|------|
| `cpp` | `--debug`/`--release`(默认) / `--asan` / `--no-tests` / `--no-compile-tool` / `--target <name>` | 编 `libtorch_delegate_backend.so` + `cann_lm_compile` |
| `tests` | `--no-asan` / `--skip-run` | ASAN 构建 + ctest |
| `third_party` | `--third_party_path=PATH` / `--jobs=N` | 编 nlohmann_json + GTest + makeself |
| `deps` | （无） | 安装 cann_local_lm wheels 到 P1 venv |
| `wheel` | （无） | cann_local_lm + cann_lm_engine whl |
| `package` | （透传） | 打 `cann_lm_compile-*.run` |
| `all` | （透传） | deps → third_party → cpp → wheel |

## 常见问题

### Q1: ASCEND_HOME_PATH未设置

```bash
source $HOME/Ascend/cann/set_env.sh
```

### Q2: OHOS交叉编译大量 `clang++: warning: argument unused`

OHOS工具链cmake传递的冗余flag，**无害**，不影响编译结果。

> 使用相关问题（omc 退出码 / DOPT_PYTHON / torchaudio / Kirin 调试 / 权重共享 / 量化算子）见 [快速入门](QUICKSTART.md) 「常见问题」节。

## 相关文件

- `build.sh` — 根构建入口（`--pkg` 全量构建 + `-u` UT）
- `scripts/build.sh` — 日常开发构建入口（子命令分发）
- `scripts/cann_lm_compile/build.conf` — 版本号 + 路径默认值
- `scripts/cann_lm_compile/set_env.sh` — 统一 converter + 编译 env
- `scripts/cann_lm_compile/build_cpp.sh` — C++ 构建
- `scripts/cann_lm_converter/build_converter_wheel.sh` — converter wheel 打包（vendor td）
- `scripts/cann_lm_converter/install.sh` — 一键 P1 venv 安装（封装 pip install）
- `scripts/cann_lm_compile/package_run_all.sh` — 打 `.run` 包
- [快速入门](QUICKSTART.md) — 端到端用例

## 附录：任务依赖总览

构建阶段产出分发物（工具），运行阶段用分发物做事。两阶段所需前置不同。

### 构建阶段（产出 `.whl` / `.run` / `.so`）

| 任务 | 命令 | 需要的前置 |
|------|------|-----------|
| 编 `cann_lm_compile` + backend `.so` | `scripts/build.sh cpp` | 系统级工具 + CANN |
| 打 `cann_local_lm-*.whl` / `cann_local_lm_engine-*.whl` | `scripts/build.sh wheel` | 系统级工具 |
| 打 `cann_local_lm_converter-*.run`（compile + converter whl + op_cpu/op_pass + set_env; engine wheel 单独落 build_out/） | `bash build.sh --pkg` | 系统级工具 + CANN（+ OHOS SDK 若产 engine .so） |
| engine `.so` 鸿蒙交叉编译 | `--pkg` 内置 | OHOS SDK + 签名工具 |
| UT 构建 | `bash build.sh -u` | 系统级工具 + CANN + GTest + ASAN（可选） |

### 运行阶段（用分发物做事）

| 任务 | 命令 | 需要的前置 | 产出 |
|------|------|-----------|------|
| 导出 epair | `cllm-converter` | P1 venv（零 CANN） | epair artifact |
| KirinX90 omc 编译 | `cann_lm_compile` | CANN + buildtools python | `.omc` |
| 量化 Step A（dopt GPTQ） | `dopt_lm` | P2 + NPU 或 GPU | dopt 产物 |
| 量化 Step B（converter 消费） | `cllm-converter --quant-path` | P1 venv（同导出 epair） | 量化 epair |
| NPU 出字（数值验证） | `cllm generate` | CANN + P2 + NPU + omc | 推理结果 |
| Kirin 设备出字 | 设备上 `cllm generate` | Kirin 设备（设备自带 musl + NNRT） | 推理结果 |

> 无 NPU/Kirin 设备可只做构建 + 跑导出 epair / omc 编译（CPU，不需 NPU）。
