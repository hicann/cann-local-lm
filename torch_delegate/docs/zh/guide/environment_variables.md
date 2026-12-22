# TorchDelegate环境变量参考

## 环境变量总览

| 变量名 | 读取位置 | 默认值 | 简述 |
|--------|---------|--------|------|
| `TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN` | `csrc/backend/ge_graph_builder.cc`（`GeGraphBuilder` 构造函数） | `1`（启用） | 是否在构图时触发Fallback Codegen |
| `TORCH_PKG_DIR` | `csrc/fallback_codegen/fallback_codegen.cc`（`FallbackCodegen::GenerateFromModelJson()`）；`cmake/third_party/modules/Findlibtorch_cpu.cmake` | — | Python torch包目录 |
| `TORCH_NPU_DIR` | `csrc/fallback_codegen/fallback_codegen.cc`（`FallbackCodegen::GenerateFromModelJson()`） | — | torch_npu库目录 |
| `TORCH_DELEGATE_OUTPUT_DIR` | `csrc/fallback_codegen/fallback_codegen.cc`（`FallbackCodegen::GenerateFromModelJson()`） | `./output_dir` | fallback编译产物保留目录 |
| `TORCH_DELEGATE_KEEP_ARTIFACTS` | `csrc/fallback_codegen/fallback_codegen.cc`（`FallbackCodegen::GenerateFromTargets()`） | `0`（不保留） | 编译后是否保留 `.cpp` / `CMakeLists.txt` / `.so` |
| `TORCH_DELEGATE_CODEGEN_CXX_STD` | `csrc/fallback_codegen/fallback_codegen.cc`（`FallbackCodegen::ResolveCxxStandard()`） | 自动探测 | 在线编译（g++）使用的 C++ 标准 |
| `TORCH_DELEGATE_DEBUG` | `torch_delegate/core/utils.py`（`_get_logger()`） | `0`（WARN） | Python侧日志级别切换 |
| `TD_RUNNER_CXX` | `csrc/codegen/runner_compiler.cc`（`ResolveCompiler()`） | `g++`（不可用时 `c++`） | 编译部署侧 `runner.so` 的编译器命令，允许含多个词（如 `"ccache g++"`） |
| `TORCH_DELEGATE_INC_DIR` | `csrc/backend/epair_compiler.cc`（`ToCompileOptions()`） | 构建期注入的 `csrc/inc/external` | `td_runner_api.h` 等对外头文件目录，供 `runner.so` 编译使用 |
| `TORCH_DELEGATE_TORCH_INCLUDE_DIR` | `csrc/backend/epair_compiler.cc`（`ToCompileOptions()`） | 空 | 含 CPU 段的 `runner.so` 编译所需的 libtorch 头文件目录（`aot.py` 在调用前导出） |
| `TORCH_DELEGATE_TORCH_LIB_DIR` | `csrc/backend/epair_compiler.cc`（`ToCompileOptions()`） | 空 | 含 CPU 段的 `runner.so` 链接所需的 libtorch 库目录（`aot.py` 在调用前导出） |
| `CANN_VERSION` | `csrc/common/cann_version.cc`（`CannVersion()`） | 自动探测 | 显式指定 CANN 版本，覆盖自动探测结果（写入 deployable manifest 的 `cann_build_version`） |
| `TMPDIR` | `csrc/runtime/temp_dir.cc`（`TempDir::Create()`） | `/tmp` | AOT 编译工作目录与部署侧解压临时目录的父目录（`/tmp` 为 `noexec` 或空间不足的容器环境需改指到可执行目录） |

---

## `TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN`

**作用**：控制是否启用ATen算子的Fallback Codegen功能。

**取值**：
- `1`：启用（默认，未设置时也启用）
- `0` 或其他任意值：禁用

**说明**：
- 禁用后，若epair中存在未转换的节点（`ascend_ir.source` 为空），GE图构建会失败报错
- 若所有节点均已成功转换，即使启用也不会触发Fallback Codegen，不校验 `TORCH_PKG_DIR` / `TORCH_NPU_DIR`

---

## `TORCH_PKG_DIR`

**作用**：指向Python torch包目录，用于g++编译时查找头文件和库文件，以及CMake构建时定位 `TorchConfig.cmake`。

**取值**：Python torch包的绝对路径（包含 `include/`、`lib/`、`share/cmake/Torch` 子目录）。

**示例**：
```bash
export TORCH_PKG_DIR=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
# 示例值：/path/to/site-packages/torch
```

**说明**：
- 仅在Fallback Codegen触发时必需；所有节点的 `ascend_ir.source` 为 `converter` 时不校验

---

## `TORCH_NPU_DIR`

**作用**：指向**libtorch_npu**安装目录，用于g++编译时查找 `libtorch_npu.so` 和头文件。

**取值**：源码编译产出的libtorch_npu目录（包含 `lib/libtorch_npu.so` 和 `include/` 子目录）。

**示例**：
```bash
export TORCH_NPU_DIR=/path/to/libtorch_npu
```

**说明**：
- 生成的fallback代码依赖 `libtorch_npu.so`
- 仅在Fallback Codegen触发时必需；所有节点的 `ascend_ir.source` 为 `converter` 时不校验
- **不支持pip wheel版的 `torch_npu`**；`--system_python` 模式下环境里pip安装的 `torch_npu` 同样不可用
- `build.sh --with_libtorch_npu` 按 `build.conf` 的 `LIBTORCH_NPU_BRANCH`（当前 `v2.9.0`）从源码编译到 `third_party/lib/libtorch_npu`；不使用build脚本时需自行编译libtorch_npu并把本变量指向它
- 获取 `libtorch_npu`：从 [Ascend/pytorch](https://gitcode.com/Ascend/pytorch) 仓库下载 **v2.9.0分支**源码后，按 [libtorch_npu编译指南](https://gitcode.com/Ascend/pytorch/blob/master/docs/zh/installation_guide/references/building_libtorch_npu.md) 编译产出

---

## `TORCH_DELEGATE_OUTPUT_DIR`

**作用**：指定Fallback Codegen编译产物的保留目录。

**取值**：任意可写目录路径。

**说明**：
- 仅在 `TORCH_DELEGATE_KEEP_ARTIFACTS=1` 时实际使用
- 产物保留到 `${TORCH_DELEGATE_OUTPUT_DIR}/` 下的子目录中

---

## `TORCH_DELEGATE_KEEP_ARTIFACTS`

**作用**：控制在线编译完成后是否保留生成的 `.cpp`、`CMakeLists.txt`、`.so` 文件。

**取值**：

- `1`：保留到 `${TORCH_DELEGATE_OUTPUT_DIR}/` 下（未设置 `TORCH_DELEGATE_OUTPUT_DIR` 时为 `./output_dir/`）
- `0` 或未设置：不保留（默认），编译后清理临时目录

**说明**：

- 保留时产物包含 `custom_op.cpp`（头部含完整g++命令注释）、`CMakeLists.txt`、`libcust_opapi.so`
- 主要用于调试编译问题或跨环境部署

---

## `TORCH_DELEGATE_CODEGEN_CXX_STD`

**作用**：显式指定Fallback Codegen在线编译（g++）使用的C++标准。

**取值**：
- `c++17` 或 `c++20`
- 未设置或为空：自动探测（默认）

**说明**：
- 自动探测时，用与在线编译相同的 `g++` 对已安装torch的 `<torch/torch.h>` 做仅预处理试编译，取第一个能通过torch头文件 `#error` 守卫的标准（先 C++17，其次 C++20）。新版torch的头文件要求C++20（`#error C++20 or later compatible compiler is required to use PyTorch.`），此时在线编译自动改用 `-std=c++20`
- 显式指定后不再探测；即使与torch头文件的要求冲突也按指定值编译，由g++报错
- 其他取值直接报错：`invalid TORCH_DELEGATE_CODEGEN_CXX_STD='...' (expected c++17 or c++20)`
- `TORCH_DELEGATE_KEEP_ARTIFACTS=1` 时生成的 `CMakeLists.txt` 中的 `CMAKE_CXX_STANDARD` 与实际使用的标准一致，同时设置 `CMAKE_CXX_STANDARD_REQUIRED`，编译器不支持该标准时在 configure 阶段报错
- 使用 C++20 需要 `g++` 10 及以上版本

---

## `TD_RUNNER_CXX`

部署侧 `runner.so` 由 C++ 在运行期调用编译器生成。本变量指定编译器命令，按空白拆分为多个参数，因此支持 `"ccache g++"` 这类多词命令；未设置时优先使用 `g++`，不可用时回退 `c++`。编译器子进程会清理 `LD_PRELOAD` / `ASAN_OPTIONS` 等 sanitizer 变量，测试环境下不受预载库影响。

## `TORCH_DELEGATE_INC_DIR`

`runner.so` 需要包含对外头 `torch_delegate/td_runner_api.h`。默认使用构建 backend 时注入的源码目录；以已安装 wheel 布局部署（源码目录不存在）时应指向 wheel 内的 `torch_delegate/inc` 目录。

## `TORCH_DELEGATE_TORCH_INCLUDE_DIR` / `TORCH_DELEGATE_TORCH_LIB_DIR`

含 CPU 段的 deployable 依赖 libtorch（`-ltorch -ltorch_cpu -lc10`）：这两个变量分别给出头文件与库目录。Python 入口 `aot_compile` / `epair_save(output_format="aot")` 会根据当前 torch 安装位置自动导出，直接使用 C++ 接口时需自行设置。

## `CANN_VERSION`

写入 deployable manifest 的 `cann_build_version`，用于部署侧的版本不一致告警。默认自动探测；探测不到或需要覆盖时显式设置。

## `TMPDIR`

AOT 编译的中间产物目录（`td_compile_XXXXXX`）与部署侧解压 `runner.so` / OM 的临时目录（`td_aot_XXXXXX`）都创建在该目录下，以 `0700` 权限创建、用完即删。容器镜像的 `/tmp` 常为 `noexec` 或空间受限，此时应将 `TMPDIR` 指向可执行的用户目录。

## `TORCH_DELEGATE_DEBUG`

**作用**：控制Python侧torch_delegate库的日志级别。

**取值**：
- `1`：`logging.DEBUG` 级别
- 未设置或其他值：`logging.WARN` 级别（默认）
