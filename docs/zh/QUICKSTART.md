# 快速入门

简体中文 | [English](../en/QUICKSTART.md)

> **适用范围**：本文档面向 **cann_local_lm（Kirin / HarmonyOS omc 链路）**。如需在 Ascend NPU 上使用 **ExecuTorch 生态（PTE/PTD）**，请前往 [ExecuTorch-NPU 快速开始](../../executorch_npu/docs/quickstart.md)（其构建与依赖独立于本文档）。

> 端到端用例：HF模型 → epair → omc → 部署。环境依赖见 [构建指南](build_guide.md)，安装与使用见本文档。
>
> 开发者（改源码/调试/跑测试）见 [开发者指南](dev_guide/README.md)。

> **前置**：CANN + `.run` 包已就绪。`cann_local_lm_converter-*.run` 由 `bash ${REPO}/build.sh --pkg` 产出（见 [构建指南](build_guide.md) Part 2）。鸿蒙部署还需 `build_out/cann_local_lm_engine-*+signed*.whl`（签名 engine wheel）。${REPO} 表示代码仓的路径

---

## 端到端用例：HF → epair → omc → 部署

### 准备：`.run` 包

```bash
# 解压 .run 包（以 /opt/cann-local-lm 为例；产 cann_lm_compile + wheels/cann_local_lm-*.whl(含 vendored td) + op_cpu/op_pass + set_env.sh）
bash ${REPO}/build_out/cann_local_lm_converter-0.1.0-aarch64.run --extract=/opt/cann-local-lm
```

> 安装机需已装 CANN toolkit + ops（见 [构建指南](build_guide.md) Part 1 「CANN」节）。
>
> 解压时会打印 `[cann-local-lm] 未知参数: ...` 两行告警（`.run` 解压脚本向 `set_env.sh` 透传参数的已知小瑕疵），无害，可忽略。

---

### 前置：converter 运行环境（导出 epair 用，零 CANN）

```bash
# 1. 建 P1 venv（P1/P2 环境区别见 build_guide.md「运行时环境说明」）
python3 -m venv .venv && . .venv/bin/activate

# 2. 一条 pip install 装 torch + torch_npu + cann_local_lm(含 vendored td) + 运行时依赖
pip install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ \
    torch==2.9.0+cpu torch-npu==2.9.0.post9 \
    /opt/cann-local-lm/wheels/cann_local_lm-*.whl
```

> 一条 `pip install` 装：torch 2.9.0+cpu（PyTorch CPU index，精确指定 +cpu 防装 CUDA 版本）+ torch-npu 2.9.0.post9（华为云源，含 vendored torchair）+ `cann_local_lm-*.whl`（含 vendored torch_delegate Python 源码，PURE_PY 不含 C++ backend）+ 运行时依赖（transformers/safetensors/pyyaml/packaging/datasets/cloudpickle/protobuf==3.20.3，默认 PyPI，由 cann_local_lm wheel 的 dependencies 声明自动拉入）。`--extra-index-url` 是追加源（默认 PyPI 仍可用）；torch/torch-npu 精确指定版本避免 pip resolver 选错。

---

### 步骤 1：HF → epair（导出）

**模型下载**：从 [HuggingFace](https://huggingface.co)或 [魔搭社区](https://modelscope.cn)下载模型到本地，`--hf-path` 指向下载目录。

```bash
# HuggingFace
pip install "huggingface_hub>=0.34"
hf download ORG/MODEL_NAME --local-dir /path/to/model

# 魔搭社区（国内更快）
pip install modelscope
modelscope download --model <org>/<model-name> --local_dir /path/to/model
```

**浮点模型导出**：

```bash
# 设 env（venv activate 状态下；导出零 CANN，无需 source CANN）
source /opt/cann-local-lm/set_env.sh

cllm-converter \
    --hf-path <你的模型路径> \
    --output-dir ./output/e2e \
    --mode prefill-decode --target-soc KirinX90
```

> 导出正常结束时进程会自动退出（日志末行 `Done. Output: <dir>`）。若在部分环境下进程未退出，产物此时已全部落盘，可直接 kill。

**量化模型导出（可选，需 NPU/GPU）**：

> 量化需额外 P2 环境（系统 python + torch_npu，与 P1 venv 隔离）。先 `source /opt/cann-local-lm/set_env.sh --npu`（自动探测 `DOPT_PYTHON` + 设 `DEVICE=npu`），探测失败时手动 `export DOPT_PYTHON=/path/to/python3` 设置torch_npu环境。无 NPU 时可跳过 GPTQ，用 `--quant-path` 消费已有 dopt 产物做离线量化。

```bash
# NPU 量化 env（先 CANN 再 --npu，后者探测 DOPT_PYTHON 依赖 ASCEND_HOME_PATH）
source $HOME/Ascend/cann/set_env.sh
source /opt/cann-local-lm/set_env.sh --npu

# 方式一：converter 自动调 dopt（一步到位，需 NPU）
cllm-converter \
    --hf-path <你的模型路径> \
    --output-dir ./output/quant \
    --target-soc KirinX90 \
    --quant-method gptq

# 方式二：手动跑 dopt + converter 消费（两步，dopt 需 NPU，converter 不需）
PKG_QUANT=$($DOPT_PYTHON -c "import cann_local_lm.quant as q; print(q.__path__[0])")
mkdir -p ./output/dopt_quant
cp -r "$PKG_QUANT/calibrate_sets" ./output/dopt_quant/
cp "$PKG_QUANT/config.yaml" ./output/dopt_quant/
# config.yaml: 校准数据集（train_files）、采样数（ptq_samples）、序列长度（cutoff_len）
# dopt_config.json: 逐层量化策略（layer_strategy），每层可设 quant_strategy（Quant_INT8-4_ECO / Quant_Embed_MinMax / float 跳过）

cd ./output/dopt_quant
$DOPT_PYTHON -m dopt_lm.opt_main \
    --model-path <你的模型路径> \
    --dopt-config ./dopt_config.json \
    --optimize-config ./config.yaml \
    --output-dir .
# 编辑 dopt_config.json 量化策略后重跑（执行 GPTQ 量化）
$DOPT_PYTHON -m dopt_lm.opt_main \
    --model-path <你的模型路径> \
    --dopt-config ./dopt_config.json \
    --optimize-config ./config.yaml \
    --output-dir .
cd ../..    # 回到仓根

# converter 消费 dopt 产物（离线量化，不需 NPU/CANN，回到 P1 venv shell）
source /opt/cann-local-lm/set_env.sh
cllm-converter \
    --hf-path <你的模型路径> \
    --output-dir ./output/quant \
    --target-soc KirinX90 \
    --quant-path ./output/dopt_quant
```

> **离线量化（无 NPU）**：`--quant-path` 既支持自己生成的 dopt 产物，也支持直接下载的量化权重（如魔搭 `xyzhou/gemma4-E4b-it_quant_pth`，含 `trained_quant_weight.pth` + `dopt_config.json`）。直接指向下载目录即可，无需 P2/NPU。
> 量化方案（W4A8）见 [量化设计](cann_lm_converter/quant/quant_design.md)。

---

### 步骤 2：epair → omc（编译）

**环境准备**：`cann_lm_compile` 是 C++ 二进制，调 CANN GE/TBE 编译算子，用 buildtools python（TBE 依赖 `decorator`/`attrs` 装在 buildtools python，venv activate 会干扰，详见 FAQ Q1）。**先 `deactivate` 退出 P1 venv**，只需 CANN + cann-local-lm 的 set_env.sh。

> `set_env.sh` 会按 `SOC_VERSION` 自动设置下列变量：**Kirin 系（默认：`KirinX90` / `KirinXE90` / …）自动进入 mobile 编译链**，其余 SOC（如 `Ascend910_9362` / `Ascend950DT_9575` / `Ascend350_354f`）不设 mobile 相关项。一般无需手工设置，仅在需要覆盖默认值时手动 `export`。完整变量表见下方「[编译环境变量（GE / mobile）](#编译环境变量ge--mobile)」节。

```bash
# 退出 P1 venv（如果在步骤 1 的 shell 里继续跑）
deactivate 2>/dev/null || true

source $HOME/Ascend/cann/set_env.sh
source /opt/cann-local-lm/set_env.sh

BIN=/opt/cann-local-lm/cann_lm_compile
OUT=./output/e2e       # 普通导出；量化导出用 ./output/quant
for st in prefill decode; do
  mkdir -p "$OUT/$st"
  "$BIN" "$OUT/${st}_ep_json_with_ascend_ir.json" "$OUT/weight_info.json" "$OUT/$st/$st"
done
```

---

### 产物总览

步骤 1（导出）+ 步骤 2（编译）后的完整产物（`$OUT/` = `./output/e2e` 或 `./output/quant`）：

| 文件 | 来源 | 说明 |
|------|------|------|
| `prefill_ep_json_with_ascend_ir.json` | 导出 | prefill段EP JSON（编译输入） |
| `decode_ep_json_with_ascend_ir.json` | 导出 | decode段EP JSON（编译输入） |
| `weight_info.json` | 导出 | 权重索引（编译输入） |
| `weights_0.bin` | 导出 | 权重数据（编译加载） |
| `host_weights_info.json` | 导出 | host侧权重索引（embedding等不在图中的权重，编译加载） |
| `host_weights_0.bin` | 导出 | host侧权重数据（embedding等，编译加载） |
| `model.json` | 导出 | **推理用 meta 配置**（含 `model_config` / `embedding_config` / `tokenizer_config` 三段），部署时填 `model_meta_config` |
| `model_config.json` | 导出 | HF 侧模型配置快照（供查阅，**不是** engine 的 `model_meta_config`） |
| `tokenizer.json` / `tokenizer_config.json` | 导出 | tokenizer（推理用） |
| `prefill/prefill.omc` | 编译 | prefill段omc（部署到设备跑） |
| `decode/decode.omc` | 编译 | decode段omc |
| `prefill\|decode/weight/` | 编译 | 权值分离时外置权值目录（含 `delegate_graph_weight_combined` / `meta.json` / `SubGraph_*.weight` / `weight_0.weight`） |

---

### 步骤 3：部署到鸿蒙设备

**环境准备**：engine 签名 wheel（`${REPO}/build_out/cann_local_lm_engine-*+signed*.whl`，由 `bash ${REPO}/build.sh --pkg` 产出，含已签名 `libcann_lm_engine.so`）+ 步骤 1/2 的模型产物（omc + 权值 + tokenizer + model.json）。

#### 1. 推送 engine + 模型产物到设备

```bash
# engine 签名 wheel
hdc file send ${REPO}/build_out/cann_local_lm_engine-0.1.0+signed-py3-none-any.whl /data/local/tmp/cann_lm_engine/

# 模型产物（omc + 权值 + tokenizer + model.json）
hdc file send ./output/e2e /data/local/tmp/cann_lm_engine/
```

#### 2. 设备上安装 engine + 编写配置

```bash
hdc shell
cd /data/local/tmp/cann_lm_engine

# 装 engine wheel（签名版，含已签名 libcann_lm_engine.so 在 cann_local_lm/lib/）
python3 -m pip install ./cann_local_lm_engine-0.1.0+signed-py3-none-any.whl

# 编写 testcase.json（模型路径 + tokenizer + 采样参数）
cat > testcase.json <<'EOF'
{
    "tokenizer_type": "BPE",
    "tokenizer_path": "/data/local/tmp/cann_lm_engine/e2e/tokenizer.json",
    "model_path_prefill": "/data/local/tmp/cann_lm_engine/e2e/prefill/prefill.omc",
    "model_path_decode": "/data/local/tmp/cann_lm_engine/e2e/decode/decode.omc",
    "model_meta_config": "/data/local/tmp/cann_lm_engine/e2e/model.json",
    "model_weight_dir_prefill": "/data/local/tmp/cann_lm_engine/e2e/prefill/weight",
    "model_weight_dir_decode": "/data/local/tmp/cann_lm_engine/e2e/decode/weight",
    "sentences": [{
        "prompt": "你好",
        "seed": 99, "topK": 1, "topP": 1.0,
        "temperature": 1.0, "maxGenTokens": 128
    }]
}
EOF
```

#### 3. 运行推理

```bash
# 单次生成
cllm generate --config testcase.json --prompt "你好"

# 交互式多轮对话
cllm chat --config testcase.json

# 排查路径（不加载 .so，仅检查文件存在性）
cllm generate --config testcase.json --show-paths
```

> `.so` 发现顺序：`--lib PATH` > `$CANN_LM_LIB` > wheel 内 `cann_local_lm/lib/`。加载失败时将 `.so` 所在目录加入 `LD_LIBRARY_PATH`（`libc++_shared.so` 需同目录）。
>
> C++ 黑盒测试（bbit/smoke）可通过 `bash build.sh --smoke` 单独构建，推送后 `./bbit --config testcase.json` 运行。详见 [engine Python README](../../cann_local_lm/engine/python/README.md)。

---

## 编译环境变量（GE / mobile）

| 变量 | 默认 | 作用 | 何时需要改 |
|------|------|------|-----------|
| `SOC_VERSION` | `KirinX90`（build.conf / 开发态与打包 `set_env.sh` 已统一默认） | 目标 SoC，传给 GE 的 `ge.socVersion`。**Kirin 系 → mobile 编译链**（`.omc` + `MobileModelHelper` 路径）；其余 → 通用 `.om` 路径 | 换目标芯片时。这是唯一的模式开关，设成非 Kirin 值即关闭 mobile 分支 |
| `GE_FUSION_SWITCH_FILE` | 包内 `fusion_autoub_off.cfg` | GE 图融合开关配置。默认关闭 auto-UB 融合 | 需要开融合调优时指向自定义 cfg；调试融合问题时临时 `unset` 用 GE 默认 |
| `TORCH_DEVICE_BACKEND_AUTOLOAD` | `0` | 阻止 torch 自动加载 npu backend | 不要改。P1 装 torch_npu，置 0 阻止自动加载（td stub 覆盖不使用） |
| `GE_EXTERNAL_WEIGHT` | 包内：mobile 下 `2`，非 mobile 不设；开发态 `set_env.sh`：恒为 `2` | `2` = 权值外置（`<out>.omc` + 同目录 `weight/`，运行时加载）；`0` = 权值内嵌进 omc | **Kirin 平台模型权重 > 2 GB 时必须为 `2`**（内嵌仅适用 ≤ 2 GB）。非 Kirin 平台需要单文件分发、不介意体积时可设 `0`：`export GE_EXTERNAL_WEIGHT=0`（source set_env.sh 前后设均可，默认值只在未设时生效） |
| `GE_MOBILE_WEIGHT_SHARE_OPS` | `MatMulV3,QuantBatchMatmulV4,RmsNorm` | mobile 共享权重算子白名单（GE `[Mobile]` 路径读取）。列出的算子若输入来自同一 `FileConstant`，只存一份权重 | 出现权重重复导致产物过大时，把对应算子名加进来；排查共享权重问题时置空回退 GE 内置默认，仅Kirin支持 |
| `ASCEND_CUSTOM_OPP_PATH` | mobile 下 `<安装目录>/op_cpu` | GE python 自定义算子插件目录，注册 `Bitcast` / `TransData` 的 HostCpu kernel（int4 布局常量折叠） | 不要改。缺失会导致 int4 量化图编译失败（`TransData` 无 kernel） |
| `ASCEND_GE_PY_PASS_PATH` | mobile 下 `<安装目录>/op_pass` | GE python pass 插件目录，注册 `QbmX2TransDataPass`（`QuantBatchMatmulV4` 的 x2 int4 `ND→FRACTAL_Z`） | 不要改。缺失会报 `FRACTAL_Z infershape requires x2 4D shape` |

典型用法：

```bash
# 量化 mobile 编译（Kirin）：只需设 SOC，其余自动
source $HOME/Ascend/cann/set_env.sh
export SOC_VERSION=KirinX90
source /opt/cann-local-lm/set_env.sh
/opt/cann-local-lm/cann_lm_compile <ep_json> <weight_info> <out>   # → <out>.omc + weight/

# 通用 Ascend910 编译：设非 Kirin SOC 即关闭 mobile 分支
export SOC_VERSION=Ascend910_9362
source /opt/cann-local-lm/set_env.sh
/opt/cann-local-lm/cann_lm_compile <ep_json> <weight_info> <out>   # → <out>.om
```

---

## 常见问题

### Q1: `cann_lm_compile` 报 `ModuleNotFoundError: No module named 'decorator'`

P1 venv activate 状态下跑 `cann_lm_compile` 会触发。根因：

- `cann_lm_compile` 是 C++ 二进制，调 CANN 的 GE/TBE 编译算子
- GE bridge 通过 `PATH` 找 python3 可执行文件——venv activate 后 PATH 第一项是 venv bin，找到 venv python
- venv 的 `pyvenv.cfg` 设 `include-system-site-packages=false`，sys.path 不含 buildtools python 的 site-packages
- TBE 依赖 `decorator`/`attrs` 装在 buildtools python（`/opt/buildtools/python-3.12.9`，CANN 安装时配套），不在 venv → 找不到

**修法**：另开一个干净 shell（不 activate P1 venv）跑 `cann_lm_compile`，让 GE bridge 用 buildtools python。

> converter 导出 epair 用 P1 venv，cann_lm_compile 编 omc 用 buildtools python——两个阶段用不同 shell。

### Q2: 编译产物后缀（.omc vs .om）

- **Kirin 平台**（`SOC_VERSION=KirinX90` 等）：编译产物后缀 `.omc`（mobile 编译链）
- **Ascend 平台**（`SOC_VERSION=Ascend910_9362` 等）：编译产物后缀 `.om`（通用 GE 路径）

由 `SOC_VERSION` 决定，`set_env.sh` 自动设置。

### Q3: omc编译退出码

`cann_lm_compile` 使用 `std::quick_exit(0)` 跳过 GE 库静态析构，正常退出码 0。

### Q4: 换机器后DOPT_PYTHON要改吗

不用。`_env_common.sh` 的 `_resolve_dopt_python` 自动探测能 `import torch_npu` 的python。

### Q5: `$DOPT_PYTHON` 报 `No module named 'torch_npu'` / `_ctypes` undefined symbol

`LD_LIBRARY_PATH` 不含python `<prefix>/lib` → 加载系统旧libpython。`_env_common.sh` 已自动处理；手动跑时：

```bash
export LD_LIBRARY_PATH=$(dirname $(dirname $DOPT_PYTHON))/lib:${LD_LIBRARY_PATH:-}
```

### Q6: torchaudio版本不匹配 `undefined symbol: torch_library_impl`

torchaudio须与torch同版本。修复：

```bash
pip install torchaudio==2.9.0 --force-reinstall --no-deps --user   # 匹配 torch 2.9.0
```

> 详见 [构建指南](build_guide.md) Part 1「P2 系统python + torch_npu」节。

### Q7: kirin平台模型调试工具

[model_run_tool](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/CANN-Kit-tools-7.0.1.0.run) 详细使用说明请./model_run_tool -h 。

### Q8: prefill、decode权重共享说明

`GE_EXTERNAL_WEIGHT` 、`GE_MOBILE_WEIGHT_SHARE_OPS` 两个参数必须配合使用。其中 `GE_EXTERNAL_WEIGHT` ，kirin平台只支持 `GE_EXTERNAL_WEIGHT`=0、2；`GE_MOBILE_WEIGHT_SHARE_OPS` 参数仅kirin支持。且该功能仅PC 7.0 B115SPX及以后版本支持。

 **prefill、decode权重共享时编译产物参考**：

 1） prefill.omc、SubGraph_hash_1.weight、weight_0.weight

 2）decode.omc、SubGraph_hash_2.weight、weight_0.weight

**engine 部署时需要的编译产物**：
 prefill.omc、SubGraph_hash_1.weight、decode.omc、SubGraph_hash_2.weight、weight_0.weight
 其中三个weight文件必须放在同一路径下面；weight_0.weight为共享权重，部署一份即可。

### Q9: 量化场景必须设置自定义融合算子

`ASCEND_CUSTOM_OPP_PATH`、`ASCEND_GE_PY_PASS_PATH` 当前配套版本的量化算子仅支持`FRACTAL_Z`格式，权重转换和重排需在CPU侧去实现。

> 构建相关问题（CANN / OHOS 警告）见 [构建指南](build_guide.md) Part 3 「常见问题」节。
