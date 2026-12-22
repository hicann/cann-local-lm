# TorchDelegate Environment Variables Reference

## Environment Variables Overview

| Variable name | Read at | Default | Summary |
|--------|---------|--------|------|
| `TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN` | `csrc/backend/ge_graph_builder.cc` (`GeGraphBuilder` constructor) | `1` (enabled) | Whether to trigger Fallback Codegen during graph construction |
| `TORCH_PKG_DIR` | `csrc/fallback_codegen/fallback_codegen.cc` (`FallbackCodegen::GenerateFromModelJson()`); `cmake/third_party/modules/Findlibtorch_cpu.cmake` | — | Python torch package directory |
| `TORCH_NPU_DIR` | `csrc/fallback_codegen/fallback_codegen.cc` (`FallbackCodegen::GenerateFromModelJson()`) | — | torch_npu library directory |
| `TORCH_DELEGATE_OUTPUT_DIR` | `csrc/fallback_codegen/fallback_codegen.cc` (`FallbackCodegen::GenerateFromModelJson()`) | `./output_dir` | Directory for fallback build artifacts |
| `TORCH_DELEGATE_KEEP_ARTIFACTS` | `csrc/fallback_codegen/fallback_codegen.cc` (`FallbackCodegen::GenerateFromTargets()`) | `0` (not kept) | Whether to keep `.cpp` / `CMakeLists.txt` / `.so` after compilation |
| `TORCH_DELEGATE_CODEGEN_CXX_STD` | `csrc/fallback_codegen/fallback_codegen.cc` (`FallbackCodegen::ResolveCxxStandard()`) | Auto-detected | C++ standard used by online compilation (g++) |
| `TORCH_DELEGATE_DEBUG` | `torch_delegate/core/utils.py` (`_get_logger()`) | `0` (WARN) | Python-side log level switch |
| `TD_RUNNER_CXX` | `csrc/codegen/runner_compiler.cc` (`ResolveCompiler()`) | `g++` (falls back to `c++`) | Compiler command used to build the deployment-side `runner.so`; may contain several words (e.g. `"ccache g++"`) |
| `TORCH_DELEGATE_INC_DIR` | `csrc/backend/epair_compiler.cc` (`ToCompileOptions()`) | build-time `csrc/inc/external` | Directory of public headers such as `td_runner_api.h`, used when compiling `runner.so` |
| `TORCH_DELEGATE_TORCH_INCLUDE_DIR` | `csrc/backend/epair_compiler.cc` (`ToCompileOptions()`) | empty | libtorch include directory required to compile a `runner.so` with CPU segments (exported by `aot.py` beforehand) |
| `TORCH_DELEGATE_TORCH_LIB_DIR` | `csrc/backend/epair_compiler.cc` (`ToCompileOptions()`) | empty | libtorch library directory required to link a `runner.so` with CPU segments (exported by `aot.py` beforehand) |
| `CANN_VERSION` | `csrc/common/cann_version.cc` (`CannVersion()`) | auto-detected | Explicit CANN version overriding auto-detection (written to `cann_build_version` of the deployable manifest) |
| `TMPDIR` | `csrc/runtime/temp_dir.cc` (`TempDir::Create()`) | `/tmp` | Parent directory of the AOT compile work dir and the deployment-side extraction dir (point it to an executable location when `/tmp` is `noexec` or too small in containers) |

---

## `TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN`

**Purpose**: controls whether the Fallback Codegen feature for ATen operators is enabled.

**Values**:
- `1`: enabled (default; also enabled when not set)
- `0` or any other value: disabled

**Notes**:
- When disabled, if the epair contains unconverted nodes (`ascend_ir.source` is empty), GE graph construction fails with an error
- If all nodes are converted successfully, Fallback Codegen is not triggered even when enabled, and `TORCH_PKG_DIR` / `TORCH_NPU_DIR` are not validated

---

## `TORCH_PKG_DIR`

**Purpose**: points to the Python torch package directory. It is used by g++ to locate headers and libraries during compilation, and by CMake to locate `TorchConfig.cmake`.

**Value**: absolute path to the Python torch package (contains the `include/`, `lib/`, and `share/cmake/Torch` subdirectories).

**Example**:
```bash
export TORCH_PKG_DIR=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
# Example value: /path/to/site-packages/torch
```

**Notes**:
- Only required when Fallback Codegen is triggered; not validated when every node's `ascend_ir.source` is `converter`

---

## `TORCH_NPU_DIR`

**Purpose**: points to the **libtorch_npu** installation directory. It is used by g++ to locate `libtorch_npu.so` and headers during compilation.

**Value**: a libtorch_npu directory built from source (contains the `lib/libtorch_npu.so` and `include/` subdirectories).

**Example**:
```bash
export TORCH_NPU_DIR=/path/to/libtorch_npu
```

**Notes**:
- The generated fallback code depends on `libtorch_npu.so`
- Only required when Fallback Codegen is triggered; not validated when every node's `ascend_ir.source` is `converter`
- **The `torch_npu` pip wheel is not supported**; in `--system_python` mode the pip-installed `torch_npu` in that environment cannot be used either
- `build.sh --with_libtorch_npu` builds libtorch_npu from source into `third_party/lib/libtorch_npu`, using `LIBTORCH_NPU_BRANCH` from `build.conf` (currently `v2.9.0`); when the build script is not used, build libtorch_npu yourself and point this variable at it
- Getting `libtorch_npu`: download the **v2.9.0 branch** source from the [Ascend/pytorch](https://gitcode.com/Ascend/pytorch) repository, then build it following the [libtorch_npu build guide](https://gitcode.com/Ascend/pytorch/blob/master/docs/en/installation_guide/references/building_libtorch_npu.md)

---

## `TORCH_DELEGATE_OUTPUT_DIR`

**Purpose**: specifies the directory where Fallback Codegen build artifacts are kept.

**Value**: any writable directory path.

**Notes**:
- Only actually used when `TORCH_DELEGATE_KEEP_ARTIFACTS=1`
- Artifacts are kept in a subdirectory under `${TORCH_DELEGATE_OUTPUT_DIR}/`

---

## `TORCH_DELEGATE_KEEP_ARTIFACTS`

**Purpose**: controls whether the generated `.cpp`, `CMakeLists.txt`, and `.so` files are kept after online compilation completes.

**Values**:

- `1`: keep them under `${TORCH_DELEGATE_OUTPUT_DIR}/` (`./output_dir/` when `TORCH_DELEGATE_OUTPUT_DIR` is not set)
- `0` or not set: do not keep (default); the temporary directory is cleaned up after compilation

**Notes**:

- When kept, the artifacts include `custom_op.cpp` (header contains the full g++ command in comments), `CMakeLists.txt`, and `libcust_opapi.so`
- Mainly useful for debugging build issues or for cross-environment deployment

---

## `TORCH_DELEGATE_CODEGEN_CXX_STD`

**Purpose**: explicitly specifies the C++ standard used by Fallback Codegen online compilation (g++).

**Values**:
- `c++17` or `c++20`
- Not set or empty: auto-detected (default)

**Notes**:
- During auto-detection, the same `g++` used for online compilation runs a preprocess-only trial build of `<torch/torch.h>` from the installed torch, and the first standard that passes the `#error` guards in the torch headers is selected (C++17 first, then C++20). Newer torch releases require C++20 in their headers (`#error C++20 or later compatible compiler is required to use PyTorch.`); in that case online compilation automatically switches to `-std=c++20`
- Once set explicitly, detection is skipped; the value is used even if it conflicts with what the torch headers require, and g++ reports the error
- Any other value is rejected with `invalid TORCH_DELEGATE_CODEGEN_CXX_STD='...' (expected c++17 or c++20)`
- When `TORCH_DELEGATE_KEEP_ARTIFACTS=1`, `CMAKE_CXX_STANDARD` in the generated `CMakeLists.txt` matches the standard actually used, and `CMAKE_CXX_STANDARD_REQUIRED` is set so that CMake fails at configure time when the compiler does not support that standard
- Using C++20 requires `g++` 10 or later

---

## `TD_RUNNER_CXX`

The deployment-side `runner.so` is produced at run time by the C++ side invoking a compiler. This variable selects the compiler command; it is split on whitespace, so multi-word commands such as `"ccache g++"` work. When unset, `g++` is preferred and `c++` is the fallback. The compiler child process clears sanitizer variables such as `LD_PRELOAD` / `ASAN_OPTIONS`, so preloaded libraries in test environments do not interfere.

## `TORCH_DELEGATE_INC_DIR`

`runner.so` must include the public header `torch_delegate/td_runner_api.h`. The default is the source directory injected when the backend was built; when deploying from an installed wheel layout (no source tree), point it at the wheel's `torch_delegate/inc` directory.

## `TORCH_DELEGATE_TORCH_INCLUDE_DIR` / `TORCH_DELEGATE_TORCH_LIB_DIR`

A deployable with CPU segments depends on libtorch (`-ltorch -ltorch_cpu -lc10`): these two variables provide the include and library directories. The Python entries `aot_compile` / `epair_save(output_format="aot")` export them automatically from the current torch installation; set them yourself when using the C++ interface directly.

## `CANN_VERSION`

Written to `cann_build_version` of the deployable manifest and used by the deployment side to warn about version mismatches. By default it is auto-detected; set it explicitly to override detection.

## `TMPDIR`

Both the AOT compile work directory (`td_compile_XXXXXX`) and the deployment-side temporary directory that holds the extracted `runner.so` / OM files (`td_aot_XXXXXX`) are created under this directory with mode `0700` and removed when done. Container images often mount `/tmp` as `noexec` with little space; point `TMPDIR` at an executable user directory in that case.

## `TORCH_DELEGATE_DEBUG`

**Purpose**: controls the log level of the Python-side torch_delegate library.

**Values**:
- `1`: `logging.DEBUG` level
- Not set or any other value: `logging.WARN` level (default)
