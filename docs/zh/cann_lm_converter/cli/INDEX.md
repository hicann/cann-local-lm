# CLI 模块索引

简体中文 | [English](../../../en/cann_lm_converter/cli/INDEX.md)

> `cann_lm_converter.py` — 对外唯一入口，模型类型从 `config.json` 自动探测。

## 模块文档

| 文档 | 内容 |
|------|------|
| [cli_design.md](./cli_design.md) | `convert()` 程序化入口 / 命令行参数 / 完整调用链 / prefill-decode CLI / 环境变量 / 使用示例 |

## 代码文件

| 文件 | 职责 |
|------|------|
| `cann_local_lm/converter/cann_lm_converter.py` | CLI 入口（`parse_args` + `convert`）+ 程序化 `convert()` 函数 |

## 关键函数

| 函数　　　　　　　　　　　　　　　　　　　 | 作用　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |
| --------------------------------------------| ------------------------------------------------------------------------|
| `convert(hf_path, output_dir, dtype, ...)` | 程序化入口：HF 模型 → epair（编排 load_model → save_epair → 验证产物） |
| `parse_args()`　　　　　　　　　　　　　　 | 命令行参数解析　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |

## 命令行参数速查

| 参数　　　　　　　　 | 默认　　　　　　 | 说明　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |
| ----------------------| ------------------| --------------------------------------------------------------------------------|
| `--hf-path`　　　　　| (必填)　　　　　 | HF 模型本地目录　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　|
| `--output-dir`　　　 | (必填)　　　　　 | epair 输出目录　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |
| `--target-soc`　　　 | `KirinX90`　　　| 目标 SoC（决定 dtype 派生 + swap 打包格式；Ascend→bfloat16, Kirin→float16）　 |
| `--max-file-size`　　| 50GB　　　　　　 | 单 bin 最大字节数（默认 50GB）　　　　　　　　　　　　　　　　　　　　　　　 |
| `--mode`　　　　　　 | `prefill-decode` | `single` / `prefill-decode`　　　　　　　　　　　　　　　　　　　　　　　　　　|
| `--num-layers`　　　 | —　　　　　　　　| 仅导出前 N 层（切片/调试，None=全部）　　　　　　　　　　　　　　　　　　　　 |
| `--quant-path`　　　 | —　　　　　　　　| CANN 轻量化工具 GPTQ 产物路径（量化接入，详见 [INDEX.md](../quant/INDEX.md)）　　　　　　 |
| `--quant-method`　　 | —　　　　　　　　| 量化算法，可选 `gptq` 或 `awq`。场景 2 自动启动轻量化工具子进程。与 `--quant-path` 互斥。|
| `--use-embeddings` / `--no-use-embeddings` | 开启 | embed_tokens 查表外置到 host（runner 读导出目录中的 `host_weights_*`）；`--no-use-embeddings` 则查表入图 |
| `--weight-bits` | `4` | 量化位宽 `4` / `8`，仅配合 `--quant-method` 使用。A3/A5/350 上 4 bit 导出为 W4A16，8 bit 导出为 W8A8 |

> 完整参数说明见 [cli_design.md](./cli_design.md) "命令行参数"。

## 调用链

```
parse_args → convert → loader.load_model (export_index) → [可选 quant swap (quant_index)]
           → saver.save_epair / save_epair_prefill_decode (export_index)
```

## 命令参考

### 入口

| 方式 | 命令 |
|------|------|
| console_scripts(pip install 后直调) | `cllm-converter --hf-path ... --output-dir ...` |
| 脚本直调 | `python cann_local_lm/converter/cann_lm_converter.py --hf-path ... --output-dir ...` |
| 模块入口 | `python -m cann_local_lm.converter.cann_lm_converter --hf-path ... --output-dir ...` |

> console_scripts 注册:`scripts/cann_lm_converter/pyproject.toml` `[project.scripts]` `cllm-converter = "cann_local_lm.converter.cann_lm_converter:main"`

### 用法示例

```bash
# 默认: prefill-decode + 纯 embeddings (dtype 从 --target-soc 派生)
cllm-converter --hf-path /path/to/qwen3.5-0.8B --output-dir /path/to/out

# 量化场景1: 消费轻量化工具 GPTQ 产物 (--quant-path)
cllm-converter --hf-path /path/to/model --output-dir /path/to/out --quant-path /path/to/dopt_output

# 量化场景2: 一键式 auto_quant (--quant-method gptq, NPU/GPU/CPU subprocess)
cllm-converter --hf-path /path/to/model --output-dir /path/to/out --quant-method gptq

# 截层调试 (--num-layers N)
cllm-converter --hf-path /path/to/model --output-dir /path/to/out --num-layers 4
```

> 完整使用示例见 [cli_design.md](./cli_design.md) "使用示例";参数说明见上方「命令行参数速查」或 [cli_design.md](./cli_design.md) "命令行参数"。

## 关联模块

- **导出**：[INDEX.md](../export/INDEX.md) — `load_model` / `save_epair` / `ExportWrapper` / 产物布局
- **量化**：[INDEX.md](../quant/INDEX.md) — `--quant-path` / `--quant-method` 接入
