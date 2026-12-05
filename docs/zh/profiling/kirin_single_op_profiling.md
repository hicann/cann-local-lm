# Kirin 单算子性能采集指南（CAModel 仿真 + model_run_tool 真机）

本文面向在 Kirin/鸿蒙 PC 上做**自定义单算子**性能分析的开发者，给出两条可落地路径：

| 路径 | 数据 | 是否真机 | 能回答什么 |
|---|---|---|---|
| **CAModel（msopprof simulator）** | `trace.json` + `*_instr_exe.csv` + `*_code_exe.csv` | 否（周期级模型） | 指令/流水级：SCALAR/VECTOR/CUBE/MTE1-3/FIXP 谁忙、空泡在哪 |
| **model_run_tool（真机）** | `*_op.csv` + `*_model.csv`（+`*_pmu.csv` 视平台） | 是 | 算子级耗时、模型 load/inference/unload、PMU（若平台支持） |

> 结论先行：CAModel 给“指令流”，model_run_tool 给“真机算子耗时”；PMU 是否可得取决于设备 profiling 服务，不是工具本身。

---

## 一、CAModel：指令级 trace

### 1.1 环境

| 环境 | 包 | 关键路径 |
|---|---|---|
| x86 Linux | `Ascend-cann-toolkit_*_linux-x86_64-mobile-station.run` | `$C/x86_64-linux/bin/msopprof`、`$C/x86_64-linux/simulator/<SOC>/lib` |
| ARM Linux | 已安装的 aarch64 CANN（9.3.0 实测） | `$C/aarch64-linux/bin/msopprof`、`$C/aarch64-linux/simulator/<SOC>/lib` |

依赖：`ccec`（bisheng clang）、`cmake`、`make`、`python3`、`simulator/<SOC>/lib`、`tikicpulib`。

### 1.2 步骤

以 `cann-recipes-harmony-infer/ops/ascendc/AddKernelInvocation` 为例：

```bash
C=/path/to/cann                       # 按实际安装路径替换
export ASCEND_INSTALL_PATH=$C ASCEND_HOME_PATH=$C
export PATH=$C/aarch64-linux/bin:$C/tools/bisheng_compiler/bin:$PATH
export CPLUS_INCLUDE_PATH=$C/aarch64-linux/include
export LD_LIBRARY_PATH=$C/aarch64-linux/lib64:$C/lib64:$C/tools/simulator/KirinX90/lib:$LD_LIBRARY_PATH

# 适配：样例脚本硬编码 x86_64 路径（ARM 环境）
sed -i 's#x86_64-linux#aarch64-linux#g' run_sim.sh

# 构建 + 仿真 + 精度校验
bash run_sim.sh -v KirinX90

# 导出指令流水图与 CSV
msopprof simulator --export=./sim_log --output=./prof_result --soc-version=KirinX90
```

> 镜像无 numpy 时，`scripts/gen_data.py` 会失败；可用纯 Python `struct` 生成 fp16 输入。

### 1.3 产物

```
prof_result/OPPROF_{ts}_*/simulator/
├── core0.veccore0/
│   ├── trace.json
│   ├── core0.veccore0_instr_exe_{ts}.csv
│   └── core0.veccore0_code_exe_{ts}.csv
├── core0.cubecore0/{...}
├── trace.json                 # 全核汇总
└── visualize_data.bin         # MindStudio Insight
```

| CSV | 字段 |
|---|---|
| `*_instr_exe.csv` | `instr, addr, pipe, call_count, cycles, running_time(us), detail` |
| `*_code_exe.csv` | `code, call_count, cycles, running_time(us)` |

### 1.4 实测（KirinX90，Add 8x2048 fp16）

```
total tick: 10700, block_dim: 1
core0.cubecore0 5.33 us
core0.veccore0  3.30 us
```

trace 聚合：

| 核 | pipe | 事件数 | 忙碌合计 | 单段最大 |
|---|---|---|---|---|
| core0.cubecore0 | SCALAR | 28 | 86.79 us | 5.31 us |
| core0.veccore0 | RVECLD | 26 | 40.08 us | 3.06 us |
| core0.veccore0 | RVECST | 4 | 7.78 us | 2.17 us |
| core0.veccore0 | PUSHQ | 2 | 2.06 us | 2.01 us |

→ 模型口径下关键路径在 AIC 的 SCALAR 段；向量侧以加载（RVECLD）为主。

### 1.5 限制

- **不是真机**：`add_sim` 链接 `libruntime_camodel.so`，日志前缀 `[DIGITAL_NPU]`/`[TmSim]`；
- **RVEC 解码失败**：`Illegal instruction or ISA encoding error`（`0x402e0000/0x071e0000/0x402ef000`）会导致 `*_instr_exe.csv` 只有 PUSHQ/SCALAR 汇总行；
- `*_code_exe.csv` 为空：缺 `sim_log/pc_start_addr.txt`；
- `VectorCore` 编译失败：`ccec: error: Unsupported CCE architecture: dav-l300-eff`，使用 `AiCore`；
- 仅支持静态 Shape（官方限制）。

---

## 二、model_run_tool：真机 op/model CSV

### 2.1 工具位置

工具不在基础 toolkit，而在 **CANN-Kit-tools**：

```
CANN-Kit-tools-7.0.1.1.run
└── harmony_tools.tar.gz
    └── tools_sysdbg/
        ├── model_run_tool   # arm64 musl, 800.636.120.010
        ├── data_proc_tool   # arm64 musl
        └── libhiai.so
```

### 2.2 命令

```bash
export LD_LIBRARY_PATH=<tools_sysdbg>:$LD_LIBRARY_PATH
mkdir -p out                              # 必须已存在
./model_run_tool --model=resnet18.om --output_dir=. --enable_item=1 --times=10 --dev_perf=3
./data_proc_tool --result_path=.
```

- `--enable_item`：0 关（默认）/ 1 开 Profiling；
- `--dev_perf`：1 LOW / 2 NORMAL / 3 HIGH / 4 EXTREME / 103 HIGH_COMPUTE_UNIT；
- `--times`：推理次数（默认 2）；
- 不传 `--input` 时随机生成输入。

### 2.3 产物

| 文件 | 表头 | 生成条件 |
|---|---|---|
| `*_op.csv` | `op name, start time, total time(us), device type` | 有 op 数据 |
| `*_model.csv` | `item event, enter time, total time(us)` | 有 model 数据 |
| `*_pmu.csv` | `model name, pmu type, model id, streamid, taskid, blockid, pmu_item[...]` | **有 PMU 数据** |

### 2.4 实测（resnet18，1 次推理）

| 类型 | 耗时 | 占比 |
|---|---|---|
| Convolution | 1469 us | 91.1% |
| TransData | 72 us | 4.5% |
| PoolingD | 40 us | 2.5% |
| FullyConnection | 26 us | 1.6% |
| Softmax | 5 us | 0.3% |

- 27 个算子，算子耗时合计 1612 us；模型推理 2415 us（op 覆盖 66.7%）；
- Top5：`res5a_branch2b 181us`、`res5b_branch2b 178us`、`res5b_branch2a 110us`、`conv1 93us`、`res4a_branch2b 84us`；
- `device type` 全部 `npu_aicore`。

> `Run model failed status:1` 不一定是权限问题；先用 `resnet18.om` 这类已知可跑的模型验证（实测中 `prefill.omc` 因模型自身问题失败）。

---

## 三、为什么没有 `_pmu.csv`

抓 HiLog：

```bash
/system/bin/hilog -r
./model_run_tool --model=resnet18.om --output_dir=. --enable_item=1 --times=1
./data_proc_tool --result_path=.
/system/bin/hilog -x > hilog_capture.txt
```

关键日志：

```text
C02160/hiaiserver/RUNTIME: HandleEvent:290 handle pid=16190, configs:2, mstType:0.
C02160/hiaiserver/RUNTIME: Handle:240 profiling on, event.type=0, ts.en=1, aicore.en=2
A0FFFF/data_proc_tool/AI_INFRA: profiling_csv_writer.cpp
    WritePmuProfiling(250)::"Pmu prof size is zero, not write pmu profiling."
```

- `configs:2`：只提交了 op + model 两个采集项，没有 PMU；
- `ts.en=1, aicore.en=2`：只开时间戳 + AICore 基础事件；
- PMU 载荷为 0，`data_proc_tool` 跳过 `_pmu.csv`；
- `--dev_perf=1/2/3/4/103` 结果一致。

**结论**：设备侧 profiling 服务未采 PMU；`model_run_tool` 没有 PMU 开关。需要 `hiaiserver`/客户端侧打开 PMU 采集项（`aicore.en` 换档或增加 PMU 配置）。

---

## 四、bound 判定

- **CAModel**：按 `trace.json` lane 聚合（忙碌合计 + 单段最大），关键路径取单段最大最长的 pipe；
- **真机**：`*_op.csv` 按算子/类型聚合，`*_model.csv` 计算 op 覆盖率；
- **没有 PMU 时**，不要把 op 级耗时归因成 cube/vector/MTE bound，只能说到算子级/设备类型级。

---

## 五、踩坑清单

1. 样例脚本硬编码 `x86_64-linux`，ARM 环境要改 `aarch64-linux` 并补 `PATH`/`CPLUS_INCLUDE_PATH`；
2. 无 numpy 时 `gen_data.py` 失败，用纯 Python 生成 fp16；
3. `dav-l300-eff` 不支持 → 用 `AiCore`；
4. `--output_dir` 必须存在；
5. `prefill.omc` 的 `status:1` 别先怀疑权限；
6. `_pmu.csv` 缺失看 HiLog，不是工具坏了；
7. CAModel 数字不能当上板加速比；
8. 先 `hilog -r` 再跑，避免旧日志混入。

---

## 六、工具从哪来、怎么下载

| 工具 | 所在包 | 下载 / 获取 | 包内路径 |
|---|---|---|---|
| `model_run_tool`、`data_proc_tool`、`libhiai.so` | **CANN-Kit-tools-7.0.1.1.run**（扩展包） | 官方下载页 [quick_install.md](https://gitcode.com/cann/cann-recipes-harmony-infer/blob/master/docs/quick_install.md)；OBS 链接见下 | `harmony_tools.tar.gz` → `tools_sysdbg/` |
| `msopprof`、CAModel 仿真库 | **Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run**（基础包） | 同上 | 安装后 `$CANN/tools/msopprof/bin/msopprof`（或 `$CANN/bin/msopprof`）；仿真库 `$CANN/tools/simulator/<SOC>/lib`（x86）或 `$CANN/aarch64-linux/simulator/<SOC>/lib` |
| `hdc`（鸿蒙 PC 可用版） | npm 包 **hdcc** | `npm i -g hdcc`（https://www.npmjs.com/package/hdcc） | 命令名 `hdc`，`hdc -v` 应为 3.2.0f |
| 样例模型 `resnet18.om` | HiAI Model Zoo（可选） | 可用任意 `.om` / `.omc` 替换 | — |
| Kernel 直调样例工程 | `cann-recipes-harmony-infer` / `cannbot` | https://gitcode.com/cann/cann-recipes-harmony-infer/tree/master/ops/ascendc/AddKernelInvocation 、 https://gitcode.com/cann/cannbot/tree/master/plugins-official/ops-direct-invoke | `AddKernelInvocation/` |

### 6.1 解包 CANN-Kit-tools（拿 model_run_tool）

```bash
curl -LO "https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc005/CANN-Kit-tools-7.0.1.1.run"
chmod +x CANN-Kit-tools-7.0.1.1.run

# 只解包不安装；无执行权限时用 sh 调用
./CANN-Kit-tools-7.0.1.1.run --noexec --extract=/tmp/cannkit
# 或：sh CANN-Kit-tools-7.0.1.1.run --noexec --extract=/tmp/cannkit

tar xzf /tmp/cannkit/harmony_tools.tar.gz -C /tmp/cannkit
ls -l /tmp/cannkit/tools_sysdbg/
# model_run_tool  data_proc_tool  libhiai.so
```

### 6.2 安装 toolkit（拿 msopprof + CAModel）

```bash
curl -LO "https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc005/Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run"
chmod +x Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run
./Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run --install --force --install-path=$HOME/Ascend
source $HOME/Ascend/cann-*/set_env.sh
which msopprof || find $HOME/Ascend -name msopprof -type f | head
```

> `model_run_tool` 只在扩展包 `CANN-Kit-tools` 里，基础 toolkit 没有；实测版本：CANN-Kit-tools-7.0.1.1（53.8 MB）、toolkit 9.2.0（715.5 MB）/ 9.3.0。

### 6.3 hdc

```bash
npm i -g hdcc     # 命令名 hdc
hdc -v            # Ver: 3.2.0f
hdc list targets -v
```

官方 SDK hdc 是 glibc + 未签名，鸿蒙 PC 上 `permission denied`；`hdcc` 是 aarch64 补丁版。

## 参考

- `cann-recipes-harmony-infer/ops/ascendc/AddKernelInvocation`（Kernel 直调样例）
- `Ascend/msopprof` 用户指南（simulator 产物字段）
