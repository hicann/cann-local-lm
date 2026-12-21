# export_epair_and_compile — epair 导出 + OM 编译 e2e 验证

最小端到端示例：把一个小网络导出为 epair（`torch.export` → `lite_export_context` + torchair GE IR），再用 `cann_lm_compile` 编译 OM，验证整条「PyTorch → epair → OM」链路通。

> 前置：`.run` 包已安装（`/opt/cann-local-lm/`），`cann_local_lm` whl 已装进 P1 venv。
>
> LLM 级（gemma4/qwen3.5）导出+OM 编译+出字见 [`../export_llm_model/`](../export_llm_model)。

## 目录结构

```
export_epair_and_compile/
├── simple_network.py                 # SimpleNetwork 模型 (rmsnorm+matmul+mul+add 残差)
├── export_and_save_epair.py         # 导出 SimpleNetwork → epair_model/ (lite_export_context 模式)
├── run.sh                            # 一键脚本: 环境检查 + 导出 epair + cann_lm_compile 编译 OM
├── epair_model/                      # 导出产物 (ep_json + weight_info + simple.om)
└── export_addrmsnorm_model/         # [用例2] AddRmsNorm 单算子 demo
```

## 用法

目标 SoC 由 `SOC_VERSION` 决定，**须在 `bash run.sh` 之前 export**：

| 目标 | 命令 | 产物 |
|---|---|---|
| Kirin（默认 `KirinX90`，mobile 编译链） | `bash run.sh simple` | `*.omc` + 同目录 `weight/` |
| Ascend A3 | `SOC_VERSION=Ascend910_9362 bash run.sh simple` | `*.om` |

> 源码仓环境（`scripts/cann_lm_compile/set_env*.sh`）与 `.run` 包环境（`/opt/cann-local-lm/set_env.sh`）在新 shell 中分别使用。

## 用例

### 用例1 — SimpleNetwork（`bash run.sh simple`，默认）

```bash
# 前置: source CANN; run.sh 自动选环境——已装 .run 包 (/opt/cann-local-lm) 用包内 set_env.sh + cann_lm_compile,
# 未安装 .run 包时使用源码仓 scripts/cann_lm_compile/set_env.sh + build/cann_lm_compile (bash build.sh cpp 产出)
source $HOME/Ascend/cann/set_env.sh
export CONVERTER_PYTHON=/path/to/venv/bin/python    # P1 venv; 源码仓默认 deps/torch-delegate/.venv/bin/python

bash run.sh simple
# run.sh 自动: [1]环境检查 → [2]导出 epair → [3]cann_lm_compile 编译 OM
```

### 用例2 — AddRmsNorm 单算子（`bash run.sh addrmsnorm`）

```bash
bash run.sh addrmsnorm   # export+compile 两步 + cann_lm_compile 编译 OM
```

## 环境

- **`.run` 包**：`source /opt/cann-local-lm/set_env.sh`（设 LD_LIBRARY_PATH + GE 配置）
- **CANN**：`source $HOME/Ascend/cann/set_env.sh`（提供 CANN lib64/driver/opp）
- **P1 venv**：`export CONVERTER_PYTHON=/path/to/venv/bin/python`（装了 torch + torchair + torch_delegate + cann_local_lm）
- **SOC**：默认 `Ascend910_9362`（`export SOC_VERSION=...` 覆盖）

converter 导出走 **`lite_export_context`**（`LiteConfig(target_soc=...)`，Python 级 fake torch_npu），不需要 NPU 设备。

## OM 编译

OM 编译统一走 **`cann_lm_compile`**（`/opt/cann-local-lm/cann_lm_compile`）：
```
cann_lm_compile <ep_json> <weight_info> <output_name>  →  <output_name>.om
```
- Load epair → `EpairModelLoader` 构建 GE Graph → `aclgrphBuildModel` → `aclgrphSaveModel` → `.om`
- 读 `SOC_VERSION` / `GE_FUSION_SWITCH_FILE` / `GE_EXTERNAL_WEIGHT` 等 env
- **CPU 侧流程，不需 NPU 设备**；需算子在 CANN 中对目标 SOC 存在
