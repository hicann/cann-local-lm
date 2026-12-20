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

## `TORCH_DELEGATE_DEBUG`

**Purpose**: controls the log level of the Python-side torch_delegate library.

**Values**:
- `1`: `logging.DEBUG` level
- Not set or any other value: `logging.WARN` level (default)
