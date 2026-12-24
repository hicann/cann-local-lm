# cann-local-lm Build Guide

English | [简体中文](../zh/build_guide.md)

> **Scope**: This document covers **cann_local_lm (Kirin / HarmonyOS omc path)**. To build **ExecuTorch-NPU (Ascend ExecuTorch Backend)**, see [ExecuTorch-NPU Source Build](../../executorch_npu/docs/build_en.md) (which uses an independent `executorch_npu/build.sh` and environment baseline).

> This document focuses on **cann-local-lm build**: build prerequisites (Part 1) → quick build (Part 2) → quick reference/FAQ (Part 3). For installation and usage, see [Quick Start](QUICKSTART.md).
>
> Unless otherwise specified, all commands below are run from the **repo root** (replace with your actual path). The CANN install path uses `$HOME/Ascend` as an example (adjust as needed; all subsequent `source` command paths must be replaced accordingly).

---

# Part 1: Build Prerequisites

## System-level Base Tools (required for all builds)

| Tool | Version Requirement | Verified On | How to Install | Purpose |
|------|---------------------|-------------|----------------|---------|
| **gcc / g++** | >= 8.0 and < 14.0 | 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1) | `apt install build-essential` | C++ compile (`-Wall -Wextra -Werror` zero warnings) |
| **cmake** | >= 3.18 | 3.20.5 | `apt install cmake` | C++ unified build (top-level CMakeLists) |
| **make** | GNU Make | 4.3 | `apt install build-essential` (bundled) | cmake build execution |
| **Python** | >= 3.10 | 3.12.9 | `apt install python3 python3-venv python3-pip` | whl packaging (pip) |
| **patchelf** | any (rpath skipped if missing) | 0.18.0 | `apt install patchelf` | set .so rpath when packaging `.run` (non-blocking if missing, falls back to `set_env.sh` LD_LIBRARY_PATH) |
| **makeself** | >= 2.5.0 | `/usr/bin/makeself` (installed) | produced by third-party build, or `apt install makeself` | self-extracting `.run` packaging |
| **git-lfs** | any | 3.4.1 | `apt install git-lfs` | `pull_models.sh` pulls HF model weights |
| **pip** | any | via python3-pip | `apt install python3-pip` | converter whl packaging (`--no-deps`, pure source) |
| **java (JRE)** | any | openjdk 21.0.10 ✓ | `apt install default-jre` | only needed by the OHOS signing step of `--pkg` Kirin backend cross-compilation; not needed for everyday `cpp`/`wheel` |

One-click install (Ubuntu/Debian):

```bash
apt install -y cmake build-essential python3 python3-venv python3-pip patchelf git-lfs default-jre
```

> **C++ third-party libs (nlohmann_json / GTest / makeself)**: not preinstalled deps; `bash scripts/build.sh third_party` auto-downloads and builds them into `output/third_party` — this is a build action, not an environment dependency.

## CANN Packages

CANN is **externally preinstalled**; this repo does not build it. Pick the toolkit + ops package by target SOC:

- **Kirin models**: use the mobile-station toolkit (mobile compile chain only) + KirinX90 ops
- **Ascend models**: use the standard toolkit + pick ops by SOC

**Version baseline**:

```bash
CANN_VERSION=9.3.0
SOC_VERSION=KirinX90      # KirinX90; 910 → Ascend910_9362; 950DT → Ascend950DT_9575; 350 → Ascend350_354f
```

### Compiling Kirin models

| Component | Version | Source |
|-----------|---------|--------|
| CANN toolkit mobile station | >= 9.3.0 | [Download](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run) |
| CANN ops (KirinX90) | >= 9.3.0 | [Download](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-kirinx90-ops_9.3.0_linux-x86_64.run) |

### Compiling Ascend models

| Component | Version | Source |
|-----------|---------|--------|
| CANN toolkit | >= 9.3.0 | [master download](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master) or official releases |
| CANN ops | by SOC | Ascend910 → `Ascend910-ops`; 950DT → `950-ops`; Ascend350 → `Ascend-cann-350-ops` |

> KirinX90 uses the mobile-station toolkit and does **not** use the standard toolkit's `Ascend910-ops` / `ops-nn` packages.
>
> Ascend350 note: the toolkit's bundled `config/ascend350` ships only ops-info without kernels — you must layer the 350-ops package on top; `check_env.sh` enforces this prerequisite.

### Install Steps

Both toolkits install the same way; only the package name differs (the mobile-station package name carries a `-mobile-station` suffix):

> **Architecture note**: `arch` (CANN toolkit) refers to the **build host** architecture — x86_64 workstations cross-compiling for Kirin use `x86_64`, arm64 hosts use `arm64`. The OHOS SDK (next section) arch refers to the **target device** architecture, which is always aarch64 for Kirin. The two are independent and need not match.

```bash
# Example: CANN 9.3.0 / x86_64 / KirinX90 / install to ~/Ascend
install_path=$HOME/Ascend
cann_version=9.3.0
arch=x86_64
soc_name=kirinx90          # for Ascend models change by SOC: ascend910 / ascend350 / ...
toolkit_suffix=mobile-station  # leave empty for Ascend models (standard toolkit package name has no suffix)

# 1. toolkit (mobile-station package name carries the suffix; standard toolkit has none)
chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}${toolkit_suffix:+-$toolkit_suffix}.run
./Ascend-cann-toolkit_${cann_version}_linux-${arch}${toolkit_suffix:+-$toolkit_suffix}.run --install --install-path=${install_path}

# 2. ops operator package
chmod +x Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run
./Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run --install --install-path=${install_path}

# 3. Create symlink (GE finds platform_config via this path)
ln -s ${install_path}/cann-${cann_version} ${install_path}/cann
```

Verify after install:

```bash
source $HOME/Ascend/cann/set_env.sh
echo $ASCEND_HOME_PATH   # Expected: .../cann-9.3.0 (single level, the toolkit install root)
```

> All subsequent `source $HOME/Ascend/cann/set_env.sh` commands point to this path. If installed elsewhere, replace `$HOME/Ascend` with the actual path.
>
> CANN is also a runtime dependency: running `cann_lm_compile` to compile omc and NPU text generation both need CANN lib64. Managing multiple coexisting CANN installs (unset to avoid pollution, etc.) is an ops detail.

## OHOS Cross-Compilation Suite (only needed by `build.sh --pkg` Kirin backend cross-compilation)

> Only required by the Kirin backend cross-compilation stage of `build.sh --pkg` — used to compile `libcann_lm_engine.so` + smoke/bbit binaries that deploy to Kirin/HarmonyOS devices (HarmonyOS uses musl libc, incompatible with the host's glibc, so you must cross-compile with the OHOS SDK's clang + sysroot). Not needed for everyday `scripts/build.sh cpp/wheel`.

### Download

command-line-tools must be downloaded manually via browser (the API returns 403 and requires login):

1. Visit [Huawei Developer - Command Line Tools](https://developer.huawei.com/consumer/cn/download/command-line-tools-for-hmos)
2. Log in with a Huawei developer account
3. Download **Command Line Tools for Linux(ARM)** (e.g. `commandline-tools-linux-arm64-26.0.0.851.zip`)

### Contents

After unzipping, the archive contains:

| Directory | Contents |
|-----------|----------|
| `command-line-tools/sdk/default/openharmony/native/llvm/bin/clang` | OHOS-specific compiler (clang 15.0.4, ARM-native, ships with builtins/crt) |
| `command-line-tools/sdk/default/openharmony/native/sysroot/` | OHOS musl sysroot (HarmonyOS libc headers/libs) |
| `command-line-tools/sdk/default/openharmony/toolchains/lib/binary-sign-tool.jar` | Binary signing tool (HarmonyOS requires .so signing) |
| `command-line-tools/sdk/default/openharmony/native/build/cmake/ohos.toolchain.cmake` | Official OHOS CMake toolchain |

### Install and Configure

```bash
# 1. Unzip
unzip -oq commandline-tools-linux-arm64-*.zip -d /your/ohos-sdk-path

# 2. Set env var (point to the native subdirectory)
export OHOS_SDK_NATIVE=/your/ohos-sdk-path/command-line-tools/sdk/default/openharmony/native

# 3. Copy signing tool into repo tools/ (build.sh hard-checks tools/binary-sign-tool.jar)
mkdir -p tools/
cp /your/ohos-sdk-path/command-line-tools/sdk/default/openharmony/toolchains/lib/binary-sign-tool.jar tools/

# 4. Install java (the signing step requires it)
apt install -y default-jre
```

### Verify

```bash
$OHOS_SDK_NATIVE/llvm/bin/clang --version   # Expected: file exists
ls $OHOS_SDK_NATIVE/sysroot                 # Expected: directory exists
ls tools/binary-sign-tool.jar                # Expected: file exists
```

## Runtime Environment Notes

cann-local-lm's runtime splits into two mutually isolated environments:

| Env | Purpose | torch | torch_npu | Location |
|-----|---------|-------|-----------|----------|
| **P1 converter venv** | export epair + quantization Step B consumption | 2.9.0+cpu | installed (vendored torchair source, stub-overridden and unused) | `.venv` (user-created) |
| **P2 system python** | NPU text generation + quantization Step A (dopt GPTQ) | 2.9.0 | 2.9.0.post9 | system python |

> **P1/P2 isolation root cause**: the converter decouples from torch_npu via the td stub mechanism (`FakeModuleBuilder` fakes `torchair.core._torchair` in `sys.modules`) — P1 installs torch_npu only to obtain the vendored torchair (the body is stub-overridden and unused); P2 installs the real torch_npu to run on NPU. The two are isolated and cannot be shared.

### P1 converter venv

A CPU-only venv; the converter is device-agnostic (no NPU needed). Install instructions are in [Quick Start](QUICKSTART.md), "Prerequisites" section (a single `pip install` brings in torch + torch_npu + the cann_local_lm wheel with vendored td + runtime deps).

> torchair comes from one of two sources: torch_npu's vendored copy (recommended; `install.sh` installs torch + torch_npu in one go) or a standalone torchair package (`build.sh check/deps` accepts either).

### P2 system python + torch_npu/NPU

Quantization + NPU text generation share the P2 system python + torch_npu + NPU, independent of the P1 venv.

> **Install order**: install the CANN toolkit before TorchNPU (TorchNPU .so depends on CANN lib64). Kirin processors only need PyTorch; TorchNPU is not required (they go through hiai ACL).
>
> **torch_npu triple version binding** (torch_npu ↔ torch 1:1 + torch_npu ↔ CANN + torch ↔ Python): a mismatch reports undefined symbol / ABI incompatibility. The authoritative pairing table is [COMPATIBILITY.md](https://gitcode.com/Ascend/pytorch/blob/master/COMPATIBILITY.md). This machine's P2 uses TorchNPU 26.1.1 (torch_npu 2.9.0.post9 + torch 2.9.0 + CANN 9.3.0).

| Component | Version | Source |
|-----------|---------|--------|
| python | 3.12.9 | `/opt/buildtools/python-3.12.9/bin/python3` |
| torch | 2.9.0 | preinstalled on system |
| torch_npu | 2.9.0.post9 | TorchNPU 26.1.1 (paired with CANN 9.3.0) |
| torchaudio | 2.9.0 | `pip install torchaudio==2.9.0 --force-reinstall --no-deps --user` (match torch 2.9.0) |

> `DOPT_PYTHON` is auto-detected by `_resolve_dopt_python` in `_env_common.sh` (finds a python that can `import torch_npu`); no need to change anything when switching machines.
>
> For the full package list, see [`scripts/requirements-p2.txt`](../../scripts/requirements-p2.txt) + [`scripts/requirements-p2-npu.txt`](../../scripts/requirements-p2-npu.txt).

### Kirin device side (device-bundled, host does not install)

Kirin/HarmonyOS devices run `cllm generate` (via `libcann_lm_engine.so` + hiai ACL); the host needs nothing installed — the device ships with musl libc + `libneural_network_core.so` (Hiai/NNRT). The engine .so is cross-compiled on the host (OHOS suite) and deployed to the device.

---

# Part 2: Quick Build

```bash
source $HOME/Ascend/cann/set_env.sh
export OHOS_SDK_NATIVE=<extract-dir>/command-line-tools/sdk/default/openharmony/native

bash build.sh --pkg
```

> `--pkg` builds: third_party (third-party libs) → cpp (cann_lm_compile C++ compile) → wheel (cann_local_lm with vendored td + engine whl) → engine OHOS cross-compile + signing (produces the signed whl, needs OHOS SDK + java) → package (`.run` packaging). First run auto-downloads third-party libs; subsequent runs idempotently skip them.

Artifacts land in `build_out/`:

- `cann_local_lm_converter-*.run` (aarch64 build host, **required**) — contains `cann_lm_compile` + `libtorch_delegate_backend.so` + `libcustom_pass_plugin.so` + `op_cpu/` + `op_pass/` + `wheels/cann_local_lm-*.whl` (with vendored torch_delegate) + set_env.sh
- `cann_local_lm_engine-*.whl` (engine python ctypes binding whl, pure python without .so)
- `cann_local_lm_engine-*+signed*.whl` (signed engine wheel, contains the signed `libcann_lm_engine.so` under `cann_local_lm/lib/`, for HarmonyOS deployment; **requires OHOS SDK** — skipped when the SDK is absent)

> The converter whl (with vendored td) is packed into the `.run`'s `wheels/` directory and removed from `build_out/` after packaging.
> For installation and usage, see [Quick Start](QUICKSTART.md).

---

# Part 3: Quick Reference

## Version Configuration (`scripts/cann_lm_compile/build.conf`)

| Variable | Default | Description |
|----------|---------|-------------|
| `CANN_VERSION` | `9.3.0` | CANN version (>= 9.3.0) |
| `TORCH_VERSION` | `2.9.0` | P1 venv torch version |
| `SOC_VERSION` | `KirinX90` | omc build target SOC (910 → `Ascend910_9362`; 950DT → `Ascend950DT_9575`; 350 → `Ascend350_354f`) |
| `CONVERTER_PYTHON` | `${TORCH_DELEGATE_HOME}/.venv/bin/python` | P1 venv python (PURE_PY mode export overrides it with the self-built venv's python) |
| `DOPT_PYTHON` | _(auto-detected)_ | P2 system python (used for NPU quantization) |

> Any variable already set in the environment is not overridden. To switch versions/paths, edit `scripts/cann_lm_compile/build.conf` or export overrides.

## scripts/build.sh subcommand flags

> The root `build.sh` contains all subcommands (single entry, used directly by CI); `scripts/build.sh` is a thin passthrough (equivalent to `bash build.sh`). The following are the subcommands (for daily development).

| subcommand | flags | Description |
|-------------|-------|-------------|
| `cpp` | `--debug`/`--release`(default) / `--asan` / `--no-tests` / `--no-compile-tool` / `--target <name>` | Build `libtorch_delegate_backend.so` + `cann_lm_compile` |
| `tests` | `--no-asan` / `--skip-run` | ASAN build + ctest |
| `third_party` | `--third_party_path=PATH` / `--jobs=N` | Build nlohmann_json + GTest + makeself |
| `deps` | (none) | Install cann_local_lm wheels into the P1 venv |
| `wheel` | (none) | cann_local_lm + cann_lm_engine whl |
| `package` | (passthrough) | Package `cann_lm_compile-*.run` |
| `all` | (passthrough) | deps → third_party → cpp → wheel |

## FAQ

### Q1: ASCEND_HOME_PATH not set

```bash
source $HOME/Ascend/cann/set_env.sh
```

### Q2: OHOS cross-compilation shows many `clang++: warning: argument unused`

Redundant flags passed by the OHOS toolchain cmake; **harmless** and does not affect build results.

> For usage-related questions (omc exit codes / DOPT_PYTHON / torchaudio / Kirin debugging / weight sharing / quantization ops), see the "FAQ" section of [Quick Start](QUICKSTART.md).

## Related Files

- `build.sh` — root build entry (`--pkg` full build + `-u` UT)
- `scripts/build.sh` — daily development build entry (subcommand dispatch)
- `scripts/cann_lm_compile/build.conf` — version numbers + path defaults
- `scripts/cann_lm_compile/set_env.sh` — unified converter + compile env
- `scripts/cann_lm_compile/build_cpp.sh` — C++ build
- `scripts/cann_lm_converter/build_converter_wheel.sh` — converter wheel packaging (vendor td)
- `scripts/cann_lm_converter/install.sh` — one-shot P1 venv install (wraps pip install)
- `scripts/cann_lm_compile/package_run_all.sh` — package the `.run`
- [Quick Start](QUICKSTART.md) — end-to-end examples

## Appendix: Task Dependency Overview

The build phase produces distributable artifacts (tools); the run phase uses those artifacts to do work. The two phases have different prerequisites.

### Build phase (produces `.whl` / `.run` / `.so`)

| Task | Command | Prerequisites |
|------|---------|---------------|
| Build `cann_lm_compile` + backend `.so` | `scripts/build.sh cpp` | system-level tools + CANN |
| Package `cann_local_lm-*.whl` / `cann_local_lm_engine-*.whl` | `scripts/build.sh wheel` | system-level tools |
| Package `cann_local_lm_converter-*.run` (compile + converter whl + op_cpu/op_pass + set_env; engine wheel lands separately in build_out/) | `bash build.sh --pkg` | system-level tools + CANN (+ OHOS SDK if producing the engine .so) |
| Engine `.so` HarmonyOS cross-compile | built into `--pkg` | OHOS SDK + signing tool |
| UT build | `bash build.sh -u` | system-level tools + CANN + GTest + ASAN (optional) |

### Run phase (use the artifacts to do work)

| Task | Command | Prerequisites | Output |
|------|---------|---------------|--------|
| Export epair | `cllm-converter` | P1 venv (no CANN) | epair artifact |
| KirinX90 omc compile | `cann_lm_compile` | CANN + buildtools python | `.omc` |
| Quantization Step A (dopt GPTQ) | `dopt_lm` | P2 + NPU or GPU | dopt output |
| Quantization Step B (converter consumes) | `cllm-converter --quant-path` | P1 venv (same as epair export) | quantized epair |
| NPU text generation (numerical validation) | `cllm generate` | CANN + P2 + NPU + omc | inference result |
| Kirin device text generation | `cllm generate` on device | Kirin device (device ships musl + NNRT) | inference result |

> Without an NPU/Kirin device you can still build + run epair export / omc compile (CPU, no NPU needed).
