# export_llm_model — LLM 端到端（HF→epair→OM→NPU 出字）

两模型（gemma4 / qwen3.5）端到端流水线：HuggingFace 模型 → epair（torch.export + GE 转换）→ OM（aclgrphBuildModel）→ NPU 出字（acl.mdl.execute）。顶层入口 `run_e2e_pipeline.sh` 串通三阶段。

> 本目录为**开发者工具**，使用源码仓环境。用户面向的端到端用例见 [快速入门](../../../docs/zh/QUICKSTART.md)。
>
> 子目录：`cann_lm_cli_export/`（① CLI 导出）、`om_npu_verify/`（②③ OM 编译 + NPU 出字）。CPU 侧调试见 `../llm_models_run_on_cpu/`，单元测试见 `tests/python/llm_models/`。

## 三阶段

| 阶段 | 做什么 | 产物 |
|---|---|---|
| ① 导出 epair | `cann_lm_converter.py --mode prefill-decode`（torch.export + torchair GE 转换） | `prefill/decode_ep_json_with_ascend_ir.json` + `weight_info.json` + `weights_*.bin` |
| ② OM 编译 | `cann_lm_compile` 加载 epair → GE Graph → `aclgrphBuildModel` | `prefill/prefill.om` + `decode/decode.om` |
| ③ NPU 出字 | `run_<model>_gen.py` 用 acl 接口跑 OM（prefill+decode 逐 token） | 生成的文本 |

## 在昇腾 A3 上验证量化模型

以 Gemma 4 E2B 为例，已有 dopt 量化权重时，从本目录运行以下命令。将 `SOC_VERSION` 设为目标设备的 SoC 型号。

```bash
SOC_VERSION=Ascend910_9362 GE_EXTERNAL_WEIGHT=2 bash run_e2e_pipeline.sh \
  --model-type gemma4 --hf-path /path/to/gemma-4-E2B-it \
  --quant-path /path/to/dopt-output --output-dir /path/to/output
```

`--quant-path` 指向 CANN 轻量化量化工具（dopt）的输出目录，生成方式见[量化手册](../../../docs/zh/cann_lm_converter/quant/quant_manual.md)「使用三步」：生成 `dopt_config` → 设置层策略 → 运行 GPTQ/AWQ，产物落在该工具的 `--output-dir`。仓内可直接运行的 ST 用例见 [dopt_quantization_st](../dopt_quantization_st/README.md)。

转换器读取权重位宽。A3 的 4 位权重使用 W4A16，8 位对称逐输出通道权重使用 W8A8。要从原模型运行 GPTQ，可把 `--quant-path` 换成 `--weight-bits 4` 或 `--weight-bits 8`。

示例导出一张宽度为 64 的 prefill 图和一张宽度为 1 的 decode 图。复制 OM 到另一台 A3 时，请连同各自的 `weight/` 目录一起复制。验证脚本还需要导出目录中的 `host_weights_info.json` 和它引用的嵌入权重文件。

`GE_EXTERNAL_WEIGHT` 决定权重在 OM 中的存放方式：`0` 或不设置 = 权重内嵌进 `.om`；`2` = 权重外置到 `prefill/weight/`、`decode/weight/`，运行时随 OM 一起加载；`1` = 每个权重一个文件。`run_e2e_pipeline.sh` 不替它设默认值，② 开始时会打印本次采用的方式；单独调用 `cann_lm_compile` 且不 source `set_env.sh` 时同样按内嵌处理（`scripts/cann_lm_compile/set_env.sh` 默认设为 `2`）。

`--output-dir` 须为空目录：① 导出前脚本会检查，目录中已有文件时报错退出，重跑请换目录或先清空。`--skip-export` 复用已有 epair 时，② 会先删除其中的 `prefill/`、`decode/` 再重新编译。

## 前置检查（不跑全流程）

```bash
bash run_e2e_pipeline.sh --check-env --model-type gemma4 --hf-path "/path/to/gemma-4-E2B-it"
```

> 环境变量（一般无需设置，脚本自动探测）：
>
> - `CONVERTER_PYTHON`：① 导出用的 P1 venv python，默认 `deps/torch-delegate/.venv/bin/python`（按 [构建指南](../../../docs/zh/build_guide.md) Part 1 在 `deps/` 下构建 torch-delegate 产生；若直接在 `torch_delegate/` 目录构建，用 `export CONVERTER_PYTHON=$PWD/torch_delegate/.venv/bin/python` 指过去即可）。
> - `DOPT_PYTHON`：③ 出字 / 量化 Step A 用的、装了 torch_npu 的系统 python。未设置时自动探测；探测失败时 ③ 跳过并提示重跑命令。

## 跑端到端

```bash
# gemma4
bash run_e2e_pipeline.sh --model-type gemma4 --hf-path "/path/to/gemma-4-E2B-it" --prompt "Hello, my name is"

# qwen3.5
bash run_e2e_pipeline.sh --model-type qwen3_5 --hf-path "/path/to/Qwen3.5-0.8B" --prompt "Hello, my name is"

# 跳过 ③（无 NPU，仅 ①②）
bash run_e2e_pipeline.sh --model-type gemma4 --hf-path "/path/to/gemma-4-E2B-it" --skip-npu

# 复用已有 epair，只跑 ②③
bash run_e2e_pipeline.sh --model-type gemma4 --hf-path "/path/to/gemma-4-E2B-it" --skip-export --output-dir ./output/e2e_gemma4
```

> converter 后台运行可能在 GE finalize 处挂起（已知），脚本用后台+轮询+kill 绕过。

## 成功标准

- ①：`output/e2e_<model>/{prefill,decode}_ep_json_with_ascend_ir.json` + `weight_info.json` 存在
- ②：`output/e2e_<model>/{prefill,decode}/*.om` 存在（编译末尾可能 `Aborted`，GE 库已知问题，OM 已保存不影响）
- ③：runner 输出连贯文本（prefill 首字 logits 合理 + decode 逐 token 生成到 EOS）

## 目录结构

```
export_llm_model/
├── run_e2e_pipeline.sh        # 顶层 e2e 编排 (①→②③); --check-env 验前置
├── cann_lm_cli_export/        # ① CLI 导出测试
├── om_npu_verify/             # ②③ OM 编译 + NPU 出字
└── output/                    # e2e 产物 (epair + OM, gitignore)
```
