# examples/ — cann_local_lm 端到端用例集

cann_local_lm 从 **HuggingFace 模型 → CLI 导出 epair → C++ OM 编译 → NPU 运行/出字 → 验证 PASS** 的完整用例集。本文是总览 + 端到端步骤导航，各子目录有自己的 README 细节。

## 总览：端到端流水线

```
HF 模型 (safetensors)
    │  ① CLI 导出 (cann_lm_converter.py, converter venv + torchair stubs)
    ▼
epair (ep_json_with_ascend_ir.json + weights_*.bin + host_weights_*.bin)
    │  ② 产物校验 (verify.py) + IR 算子清单
    ▼
C++ OM 编译 (build/cann_lm_compile + csrc/inc/external/reg_register.h, 真 CANN, CPU 侧)
    │  ③ aclgrphBuildModel → .om
    ▼
OM 运行/出字 (系统 Python + torch_npu + acl + NPU)
    │  ④ acl.mdl.execute (prefill + decode) → 文本 / vs eager 数值
    ▼
验证 PASS (出字合理 + OM≈eager)
```

> 三套环境：① 导出=converter venv（CPU+stubs）；② OM 编译=真 CANN（CPU 侧，**不需 NPU**，需算子对 Soc 存在）；③ OM 运行/出字=系统 Python + torch_npu + NPU。

## 用例分组

| 组　　　　　　　　　 | 目录　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　| 覆盖阶段　　　　 | 说明　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　|
| ----------------------| -----------------------------------------------------------------------| ------------------| -------------------------------------------------------------------------------------------------------------------------|
| **基础 e2e**　　　　 | [`export_epair_and_compile/`](export_epair_and_compile/)　　　　　　　　　　| ①②③ 导出+C++加载 | 最小回归（SimpleNetwork 单 op）；自带 `run.sh`（含环境检查）+ README　　　　　　　　　　　　　　　　　　　　　　　　　　|
| **LLM 主流程**　　　 | [`export_llm_model/`](export_llm_model/)　　　　　　　　　　　　　　　| 全链路　　　　　 | 两模型端到端（①→②③）；`run_e2e_pipeline.sh`（含 `--check-env` 验前置 + 真实执行记录）；产物 gitignore（`output/`）　　　　　 |
| ├ CLI 导出测试　　　 | `export_llm_model/cann_lm_cli_export/`　　　　　　　　　　　　　　　| ①②　　　　　　　 | `run.sh`(source ①基底) + `verify.py` + `run_pd6_cases.sh`；HF 路径必填 env（`*_HF_PATH`）　　　　　　　　　　　　　 |
| ├ OM 编译+出字　　　 | `export_llm_model/om_npu_verify/`　　　　　　　　　　　　　　　　　　 | ②③　　　　　　　 | `run_*_gen.py`/`run_*_om.py` + README；由 `run_e2e_pipeline.sh` 编排（source `../common/check_env.sh`）；OM/HF 路径经 env 传入　　　　　　　　　　　　　|
| └ e2e 编排　　　　　 | `export_llm_model/run_e2e_pipeline.sh`　　　　　　　　　　　　　　　| ①②③　　　　　　 | 串 cli_export→OM 编译→NPU 出字；每步子 shell source 对应基底脚本（隔离 LD）；产物落 `output/`　　　　　　　　　 |
| **CPU 调试验证**　　 | [`llm_models_run_on_cpu/`](llm_models_run_on_cpu/)　　　　　　　　　　　　　| ①③(ep回环)　　　 | 脱离 epair 编译链；`check_env.sh`(source ①基底) + `debug_*/verify_*.py`（ep 回环、vs HF、chunk）+ skills；HF 路径必填 env　　　 |
| └ OM 编译器+算子注册 | `cann_local_lm/converter/export/csrc/{tools/compile_main.cc, inc/external/reg_register.h}` | ③　　　　　　　　| `compile_main.cc`=EpairModelLoader→OM（产 `build/cann_lm_compile`）；`reg_register.h`=IR 校准 81 ops（master，om_npu_verify/export_epair_and_compile 经 backend PUBLIC include 引用） |
| **CANN 轻量化工具量化 ST**　　 | [`dopt_quantization_st/`](dopt_quantization_st/)　　　　　　　　　　| GPTQ+产物校验　　 | gemma4/Qwen3.5 真实模型路径运行时注入，校准集内置；仓库不含真实权重和机器路径；支持无权重静态自检　　　　　　　　　　　　|

## 端到端流程（从 CLI 到验证 PASS）

以 gemma4 为例（qwen3.5 同理，换 `--hf-path`）。**以下命令均在仓根目录执行**（相对路径以仓根为基准）。

> 环境变量 `PROJECT_ROOT` / `TORCH_DELEGATE_HOME` / `TORCHAIR_ROOT` 由 `source examples/test_converter/common/check_env.sh` 自动派生（`deps/torch-delegate/.venv` 即 P1 venv，构建方式见 [构建指南](../../docs/zh/build_guide.md) Part 1）。

### ① CLI 导出 epair（converter venv）
```bash
source /home/developer/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH=$TORCHAIR_ROOT/build/stubs:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PROJECT_ROOT:${PYTHONPATH:-}
export TORCH_DELEGATE_HOME=$TORCH_DELEGATE_HOME
export TORCH_DEVICE_BACKEND_AUTOLOAD=0; export TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN=0
VENV=$TORCH_DELEGATE_HOME/.venv

$VENV/bin/python3 cann_local_lm/converter/cann_lm_converter.py \
  --hf-path /mnt/workspace/data/models/gemma-4-E2B-it \
  --output-dir examples/test_converter/export_llm_model/om_npu_verify/epair_gemma4_pd \
  --target-soc Ascend910_9362 --mode prefill-decode   # dtype 由 --target-soc 派生; seq_len 固定 64
```

- **PASS**：日志末行 `[OK] Output: <output-dir>`，产物目录含 `prefill_ep_json_with_ascend_ir.json` + `decode_ep_json_with_ascend_ir.json` + `weight_info.json` + `weights_*.bin` + `host_weights_*.bin`。
- 批量两模型 + 产物校验见 `export_llm_model/cann_lm_cli_export/run.sh` + `verify.py`（`run.sh gemma4` 只导出单个模型，只需设该模型的 `*_HF_PATH`；`verify.py` 可用 `--out-dir` 校验任意导出目录）。

converter 参数（完整说明见 [cli_design.md](../../docs/zh/cann_lm_converter/cli/cli_design.md)「命令行参数」）：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--hf-path` | 必填 | HF 模型本地目录 |
| `--output-dir` | 必填 | epair 输出目录 |
| `--target-soc` | `KirinX90` | 目标 SoC，dtype 由它派生（Ascend→bfloat16，Kirin→float16）。A3 用 `Ascend910_9362`，A5 用 `Ascend950DT_9575`，边缘用 `Ascend350_354f` |
| `--mode` | `prefill-decode` | `prefill-decode`：prefill（seq_len=64）+ decode（seq_len=1）两张图共享权重；`single`：单图（seq_len=64），用于 OM vs eager 数值对比 |
| `--use-embeddings` / `--no-use-embeddings` | 开启 | embed_tokens 查表外置到 host（runner 读导出目录中的 `host_weights_*`）；关闭则查表入图 |
| `--num-layers` | 全部层 | 只导出前 N 层（截层调试） |
| `--max-file-size` | 50 GB | 单个 `weights_*.bin` 的字节数上限 |
| `--quant-path` | 无 | 轻量化量化工具的产物目录，converter 直接加载其中的量化权重；与 `--quant-method` 互斥 |
| `--quant-method` | 无 | `gptq` / `awq`：converter 自动拉起量化子进程，从原模型开始量化；与 `--quant-path` 互斥 |
| `--weight-bits` | `4` | 量化位宽 `4` / `8`，仅配合 `--quant-method` 使用。A3/A5/350 上 4 bit 导出为 W4A16，8 bit 导出为 W8A8 |

### ② 产物校验 + IR 算子清单

```bash
E=examples/test_converter/export_llm_model/om_npu_verify/epair_gemma4_pd   # ① 的导出目录
# 结构校验（也可直接把导出目录当参数传给 verify.py）
$VENV/bin/python3 examples/test_converter/export_llm_model/cann_lm_cli_export/verify.py --out-dir $E
# IR 算子清单：按类型统计 prefill 图中的 GE 算子及数量
python3 -c "import json,sys,collections; d=json.load(open(sys.argv[1])); c=collections.Counter(op['type'] for n in d['graph_module']['graph']['nodes'] for op in (n.get('ascend_ir') or {}).get('ops', [])); print(len(c), 'op types'); [print(f'{v:5d}  {k}') for k, v in c.most_common()]" \
  $E/prefill_ep_json_with_ascend_ir.json
```

- **PASS**：verify.py 全部 `[OK]`；IR 算子清单含预期融合算子（如 `FusedInferAttentionScore`、`RotaryMul`）。
- IR 算子清单列出导出图里实际生成的 GE 算子，用来确认融合算子按预期出现；编译后的 OM 算子表另见 [om_npu_verify/README.md](export_llm_model/om_npu_verify/README.md)「查看 OM 算子/I/O」。

### ③ C++ OM 编译（真 CANN，CPU 侧，不需 NPU）
```bash
source /home/developer/Ascend/cann/set_env.sh
export SOC_VERSION=Ascend910_9362            # 开发态 set_env.sh 默认 KirinX90，A3 需先设
source scripts/cann_lm_compile/set_env.sh    # 自动设 GE_FUSION_SWITCH_FILE / GE_EXTERNAL_WEIGHT=2 等
bash build.sh cpp                            # 产 build/cann_lm_compile（一次性，不需 torch / NPU）
E=examples/test_converter/export_llm_model/om_npu_verify/epair_gemma4_pd   # ① 的导出目录
mkdir -p $E/prefill $E/decode
./build/cann_lm_compile $E/prefill_ep_json_with_ascend_ir.json $E/weight_info.json $E/prefill/prefill
./build/cann_lm_compile $E/decode_ep_json_with_ascend_ir.json  $E/weight_info.json $E/decode/decode
```

- **PASS**：4 阶段（Load→GetGEGraph→Compile→Save）全 `[PASS]`；产物 `$E/prefill/prefill.om` + `$E/prefill/weight/`（外置权重），decode 同理。
- 输出目录须与仓在同一文件系统（外置权重模式下 GE 先在当前目录写临时权重再 move 到输出目录，跨文件系统会 `aclgrphSaveModel failed`）。
- 环境检查：`source examples/test_converter/common/check_env.sh`（含 `cann_lm_compile` 是否已构建）。

### ④ OM 运行/出字 + 数值验证（系统 Python + torch_npu + NPU）
```bash
source /home/developer/Ascend/cann/set_env.sh
source scripts/cann_lm_compile/set_env_cann.sh --npu   # 自动探测 DOPT_PYTHON、DEVICE=npu、CONVERTER_PYTHON
export PYTHONPATH=$PROJECT_ROOT:${ASCEND_HOME_PATH}/python/site-packages:${PYTHONPATH:-}   # runner 需 import cann_local_lm / acl
G=<gemma4 模型目录>
E=$PROJECT_ROOT/examples/test_converter/export_llm_model/om_npu_verify/epair_gemma4_pd   # ① 的导出目录
cd examples/test_converter/export_llm_model/om_npu_verify

# 出字（prefill OM + decode OM + 导出目录中的 host 侧 embedding 权重）
PREFILL_OM=$E/prefill/prefill.om DECODE_OM=$E/decode/decode.om \
HF="$G" PREFILL_SEQ=64 HOST_WEIGHTS_INFO=$E/host_weights_info.json \
$DOPT_PYTHON run_gemma4_gen.py "Hello, my name is"

# 数值验证（单图 OM vs eager）：另导一份 --mode single（seq_len 固定 64）并编译
TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$CONVERTER_PYTHON" -m cann_local_lm.converter.cann_lm_converter \
  --hf-path "$G" --output-dir epair_gemma4_single --mode single --target-soc Ascend910_9362
SOC_VERSION=Ascend910_9362 $PROJECT_ROOT/build/cann_lm_compile \
  epair_gemma4_single/ep_json_with_ascend_ir.json epair_gemma4_single/weight_info.json epair_gemma4_single/gemma4_single
GEMMA4_OM=epair_gemma4_single/gemma4_single.om HF="$G" SEQ=64 $DOPT_PYTHON run_gemma4_om.py
```

- **PASS**：出字合理（如 `"Hello! It's nice to meet you. What is your name?"`，到 EOS 正常停止）+ `run_gemma4_om.py` `maxdiff<1.0 → MATCH`。
- 环境检查：`source examples/test_converter/common/check_env.sh`（含 `DOPT_PYTHON` / torch_npu 探测）。

## 环境速查

| 环境 | 用于 | 关键 |
|---|---|---|
| converter venv（CPU+stubs） | ①导出 | `torchair/build/stubs` 在 LD_LIBRARY_PATH 前；`TORCH_DEVICE_BACKEND_AUTOLOAD=0` |
| 真 CANN（CPU 侧） | ③OM 编译 | 不带 stubs；`SOC_VERSION=Ascend910_9362` 需在 `source scripts/cann_lm_compile/set_env.sh` 前设（其余 GE 变量由其自动设置）；不需 NPU |
| 系统 Python+torch_npu+NPU | ④OM 运行/出字 | `$DOPT_PYTHON`；PYTHONPATH 含 CANN `python/site-packages`；需 NPU |

- 环境检查脚本：`common/check_env.sh`（三套全覆盖，由 `run_e2e_pipeline.sh` 等用例 source）、`export_epair_and_compile/run.sh`（基础 e2e，内置 phase 1）。

## 产物与 .gitignore

`examples/test_converter/**/epair_*/` 被 `.gitignore` 忽略（挡 `ep_json`/`model_config`/`tokenizer`/`host_weights_*` 等导出产物目录），`build/`/`*.om`/`*.pt2`/`generate/`/`*.bin`/`weight_info.json` 等也有具体规则。**源码（`*.py`/`*.cpp`/`*.h`/`*.sh`/`*.md`/`CMakeLists.txt`）不被忽略**，可正常 `git add` 跟踪（无需 `-f`）。二进制产物可重建，不入库。

## 详细文档

- 各子目录 README（`export_epair_and_compile/`、`export_llm_model/cann_lm_cli_export/`、`export_llm_model/om_npu_verify/`、`llm_models_run_on_cpu/`）。
- converter 设计：[`docs/zh/cann_lm_converter/`](../../docs/zh/cann_lm_converter/)（cli_design / export_design / quant_design）。
