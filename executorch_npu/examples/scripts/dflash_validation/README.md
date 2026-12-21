# DFlash 常驻请求验证

CPU 主机负责导出模型和分词，NPU 主机负责运行与目标 SoC 匹配的 runner。以下示例使用 Gemma4。CPU 端的产物目录为 `RUN`，NPU 端为 `NPU_RUN`，两者分别填写各自用户可写的绝对路径。

## 在 CPU 主机上导出模型并准备输入

从仓库根目录执行。将模型、导出虚拟环境、CANN 路径和目标 SoC 替换为实际配置。已有同一次导出的 PTE 和 PTD 时，可直接使用已有产物。[导出环境说明](../../../docs/export.md)

```bash
scripts=executorch_npu/examples/scripts/dflash_validation
export RUN=/data/cpu/dflash-run
export MODEL_ROOT=/data/cpu/checkpoints
export EXPORT_VENV=/data/cpu/export-venv
export CANN_ENV_SCRIPT=/path/on/cpu/to/cann/set_env.sh
export ACL_SOC_NAME=Ascend910B3

for mode in off dflash; do
    bash "$scripts/export_cpu.sh" gemma "$mode" capture
    bash "$scripts/export_cpu.sh" gemma "$mode" compile
done
"$EXPORT_VENV/bin/python" "$scripts/benchmark.py" prepare \
    --model "$MODEL_ROOT/gemma-4-E2B-it" --capacity 256 --output "$RUN/inputs/gemma4"
```

普通包和 DFlash 包各自生成在 `$RUN/packages/gemma-off/` 和 `$RUN/packages/gemma-dflash/`。每个包包含配套的 `model.pte` 与 `ascend.weights.package.ge_aot.ptd`。对于 Qwen3.5，将模型简称改为 `qwen`，分词使用 `$MODEL_ROOT/Qwen3.5-0.8B`，输入写到 `$RUN/inputs/qwen3_5`。

## 从 CPU 主机传输到 NPU 主机

在同一个 CPU 终端设置 SSH 目的地址。两台主机都需要 rsync，端口、密钥和跳板机可在 SSH 配置中设置。

```bash
export NPU_HOST=npuuser@npu-host
export NPU_RUN=/home/npuuser/dflash-run

bash "$scripts/device.sh" package gemma-off
bash "$scripts/device.sh" package gemma-dflash
bash "$scripts/device.sh" inputs
```

`package` 将两个模型文件发往设备的 `$NPU_RUN/packages/<模型>-<模式>/`，并在设备端核对 SHA-256。CPU 上已有其他位置的导出包时，可直接指定目录，例如 `bash "$scripts/device.sh" package gemma-dflash /data/exports/gemma-dflash/pte`。`inputs` 将已经分词的输入传到设备的 `$NPU_RUN/inputs/`。这两步只用到 SSH、rsync 和系统工具。

## 在 NPU 主机上运行

设备已有编译好的 runner 时，在 CPU 终端指定它在 **NPU 主机上的目录**。按需设置设备端 CANN 初始化脚本和 Python 虚拟环境。下面两条 `device.sh` 命令通过 SSH 在 NPU 上执行，常驻验证需要设备端 Python 3。

```bash
export NPU_RUNNER_DIR=/home/npuuser/bin
export NPU_CANN_ENV_SCRIPT=/path/on/npu/to/cann/set_env.sh  # 按需设置
export DEVICE_ID=0
bash "$scripts/device.sh" draft-smoke gemma
bash "$scripts/device.sh" bench gemma
```

`draft-smoke` 直接运行设备上的 `executorch_npu_dflash_runner`。`bench` 额外传输一个独立的 `benchmark.py`，使用普通和 DFlash 两个 runner 比对结果。这两个步骤读取的模型权重已包含在 PTD 中，提示词已在 CPU 上分词。

也可以自行传输这两个模型文件和输入，然后登录 NPU 主机。在已加载 CANN 和 runner 动态库的终端，用上例的目录和设备 0 直接执行一次 DFlash 推理。

```bash
NPU_RUN=/home/npuuser/dflash-run
/home/npuuser/bin/executorch_npu_dflash_runner "$NPU_RUN/packages/gemma-dflash" \
    "$NPU_RUN/inputs/gemma4/zh_short.tokens" 8 0 gemma-draft-smoke --provider dflash --draft-tokens 4
```

如需在设备上构建 runner，可从 CPU 端依次执行 `bash "$scripts/device.sh" source` 和 `bash "$scripts/device.sh" build`。源码默认传到 `$NPU_RUN/device-src/executorch_npu`，runner 默认构建到其 `build/release`。已有设备端源码时，可直接设置 `NPU_SRC` 为该机的 `executorch_npu` 目录并执行 `build`。`NPU_RUNNER_DIR` 可覆盖设备构建和运行目录，`NPU_VENV` 可指定设备上的 ExecuTorch 虚拟环境。[设备构建依赖](../../../docs/runtime.md)

文本会话另需设备端的模型配置、分词器和 Transformers（请按 [requirements-examples.txt](../../../requirements-examples.txt) 安装并对齐 `huggingface-hub<2.0`，避免混入 `huggingface-hub` 2.x 与 `transformers==5.17.0` 冲突导致导入报错）。在 CPU 端设置 `NPU_SRC` 或先执行 `source`，再设置 `NPU_MODEL_ROOT` 为设备端包含 `gemma-4-E2B-it` 或 `Qwen3.5-0.8B` 的目录，执行 `bash "$scripts/device.sh" smoke gemma`。直接在设备上使用 `text_smoke.sh` 时，设置该机的 `RUN` 和 `MODEL_ROOT`。脚本加载仓库的 `env.sh`，依次从 `RUNNER_DIR`、`CANN_ET_BUILD_DIR` 和模块的 `build/release` 查找 runner。`DEVICE_ID` 选择逻辑设备，省略时使用设备 1。

## 查看结果

每个模式各启动一个进程并加载一次模型。每条提示预热一次、测量三次，每次重建请求状态，最多生成 64 个 token，DFlash 使用 K=4。两个模式逐请求核对 token 和停止条件。加速比用普通模式的请求时延中位数除以 DFlash 的中位数。请求时延计入新状态初始化、prefill 和解码，另报告纯解码加速比。

`bench` 将 `$NPU_RUN/device-results/<模型>-resident/` 回传到 CPU 的 `$RUN/device-results/<模型>-resident/`。其中有 `summary.json`、`prompts.csv`、原始日志以及记录设备端命令的 `commands.sh`。在 CPU 上可以重新汇总已回传的结果。

```bash
python3 "$scripts/benchmark.py" report --output "$RUN/device-results/gemma-resident"
```
