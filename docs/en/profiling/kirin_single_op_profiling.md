# Kirin Single-Operator Profiling Guide (CAModel Simulation + model_run_tool on Device)

This guide targets **custom single-operator** performance analysis on Kirin / HarmonyOS PC. Two complementary paths:

| Path | Data | Real device? | Answers |
|---|---|---|---|
| **CAModel (`msopprof simulator`)** | `trace.json` + `*_instr_exe.csv` + `*_code_exe.csv` | No (cycle-accurate model) | Which pipe is busy (SCALAR/VECTOR/CUBE/MTE1-3/FIXP), where the gaps are |
| **model_run_tool (device)** | `*_op.csv` + `*_model.csv` (+ `*_pmu.csv` if supported) | Yes | Per-op time, model load/inference/unload, PMU (platform dependent) |

> CAModel gives the **instruction timeline**; model_run_tool gives **real per-op timings**. PMU availability depends on the device profiling service, not on the tool.

---

## 1. CAModel: instruction-level trace

### 1.1 Environment

| Env | Package | Key paths |
|---|---|---|
| x86 Linux | `Ascend-cann-toolkit_*_linux-x86_64-mobile-station.run` | `$C/x86_64-linux/bin/msopprof`, `$C/x86_64-linux/simulator/<SOC>/lib` |
| ARM Linux | aarch64 CANN (9.3.0 tested) | `$C/aarch64-linux/bin/msopprof`, `$C/aarch64-linux/simulator/<SOC>/lib` |

Requires `ccec` (bisheng clang), `cmake`, `make`, `python3`, simulator libs, `tikicpulib`.

### 1.2 Steps

```bash
C=/path/to/cann
export ASCEND_INSTALL_PATH=$C ASCEND_HOME_PATH=$C
export PATH=$C/aarch64-linux/bin:$C/tools/bisheng_compiler/bin:$PATH
export CPLUS_INCLUDE_PATH=$C/aarch64-linux/include
export LD_LIBRARY_PATH=$C/aarch64-linux/lib64:$C/lib64:$C/tools/simulator/KirinX90/lib:$LD_LIBRARY_PATH

# sample project
git clone --depth 1 https://gitcode.com/cann/cann-recipes-harmony-infer.git
cd cann-recipes-harmony-infer/ops/ascendc/AddKernelInvocation
sed -i 's#x86_64-linux#aarch64-linux#g' run_sim.sh
bash run_sim.sh -v KirinX90
msopprof simulator --export=./sim_log --output=./prof_result --soc-version=KirinX90
```

> If the image lacks numpy, `scripts/gen_data.py` fails; generate fp16 inputs with plain Python `struct`.

### 1.3 Outputs

```
prof_result/OPPROF_{ts}_*/simulator/
├── core0.veccore0/{trace.json, *_instr_exe.csv, *_code_exe.csv}
├── core0.cubecore0/{...}
├── trace.json              # all-core summary
└── visualize_data.bin      # MindStudio Insight
```

| CSV | Fields |
|---|---|
| `*_instr_exe.csv` | `instr, addr, pipe, call_count, cycles, running_time(us), detail` |
| `*_code_exe.csv` | `code, call_count, cycles, running_time(us)` |

### 1.4 Measured (KirinX90, Add 8x2048 fp16)

```
total tick: 10700, block_dim: 1
core0.cubecore0 5.33 us
core0.veccore0  3.30 us
```

| Core | pipe | Events | Total busy | Max single |
|---|---|---|---|---|
| core0.cubecore0 | SCALAR | 28 | 86.79 us | 5.31 us |
| core0.veccore0 | RVECLD | 26 | 40.08 us | 3.06 us |
| core0.veccore0 | RVECST | 4 | 7.78 us | 2.17 us |
| core0.veccore0 | PUSHQ | 2 | 2.06 us | 2.01 us |

→ The critical path is the AIC SCALAR segment; the vector side is load-dominated (RVECLD).

### 1.5 Limitations

- **Not real hardware**: `add_sim` links `libruntime_camodel.so`; logs are prefixed `[DIGITAL_NPU]`/`[TmSim]`.
- **RVEC decode failures**: `Illegal instruction or ISA encoding error` (`0x402e0000/0x071e0000/0x402ef000`) leaves `*_instr_exe.csv` with only PUSHQ/SCALAR summary rows.
- `*_code_exe.csv` empty: missing `sim_log/pc_start_addr.txt`.
- `VectorCore` build fails: `ccec: error: Unsupported CCE architecture: dav-l300-eff`; use `AiCore`.
- Static shapes only.

---

## 2. model_run_tool: on-device op/model CSV

### 2.1 Tool location

Shipped in **CANN-Kit-tools** (not the base toolkit):

```
CANN-Kit-tools-7.0.1.1.run
└── harmony_tools.tar.gz
    └── tools_sysdbg/{model_run_tool, data_proc_tool, libhiai.so}
```

### 2.2 Commands

```bash
export LD_LIBRARY_PATH=<tools_sysdbg>:$LD_LIBRARY_PATH
mkdir -p out                       # must exist
./model_run_tool --model=resnet18.om --output_dir=. --enable_item=1 --times=10 --dev_perf=3
./data_proc_tool --result_path=.
```

`--enable_item` 0=off (default) / 1=on; `--dev_perf` 1/2/3/4/103; `--times` inference count.

### 2.3 Outputs

| File | Header |
|---|---|
| `*_op.csv` | `op name, start time, total time(us), device type` |
| `*_model.csv` | `item event, enter time, total time(us)` |
| `*_pmu.csv` | `model name, pmu type, model id, streamid, taskid, blockid, pmu_item[...]` |

### 2.4 Measured (resnet18, 1 inference)

| Type | Time | Share |
|---|---|---|
| Convolution | 1469 us | 91.1% |
| TransData | 72 us | 4.5% |
| PoolingD | 40 us | 2.5% |
| FullyConnection | 26 us | 1.6% |
| Softmax | 5 us | 0.3% |

- 27 ops, sum 1612 us; inference 2415 us (op coverage 66.7%).
- Top5: `res5a_branch2b 181us`, `res5b_branch2b 178us`, `res5b_branch2a 110us`, `conv1 93us`, `res4a_branch2b 84us`.

> `Run model failed status:1` is not necessarily a permission issue; verify with a known-good model such as `resnet18.om`.

---

## 3. Why `_pmu.csv` is missing

```bash
/system/bin/hilog -r
./model_run_tool --model=resnet18.om --output_dir=. --enable_item=1 --times=1
./data_proc_tool --result_path=.
/system/bin/hilog -x > hilog_capture.txt
```

Key lines:

```text
hiaiserver/RUNTIME: HandleEvent:290 handle pid=16190, configs:2, mstType:0.
hiaiserver/RUNTIME: Handle:240 profiling on, event.type=0, ts.en=1, aicore.en=2
data_proc_tool/AI_INFRA: WritePmuProfiling(250)::"Pmu prof size is zero, not write pmu profiling."
```

- `configs:2`: only op + model items, no PMU item;
- `ts.en=1, aicore.en=2`: timestamps + basic AICore events only;
- PMU payload is zero, so `data_proc_tool` skips `_pmu.csv`;
- Same result for `--dev_perf=1/2/3/4/103`.

**Conclusion**: the device profiling service did not collect PMU; `model_run_tool` exposes no PMU switch. Enabling PMU requires `hiaiserver`/client-side PMU config (or a platform that supports it).

---

## 4. Determining the bound unit

- CAModel: aggregate `trace.json` lanes (total busy + max single segment); the critical path is the lane with the largest single segment.
- Device: aggregate `*_op.csv` by op/type; compute op coverage from `*_model.csv`.
- Without PMU, do **not** attribute op-level time to cube/vector/MTE.

---

## 5. Pitfalls

1. Sample scripts hard-code `x86_64-linux`; switch to `aarch64-linux` on ARM and set `PATH`/`CPLUS_INCLUDE_PATH`.
2. No numpy → generate fp16 inputs with plain Python.
3. `dav-l300-eff` unsupported → use `AiCore`.
4. `--output_dir` must exist.
5. `prefill.omc` `status:1` is not necessarily permission-related.
6. Missing `_pmu.csv` → check HiLog first.
7. CAModel numbers are not on-device speedup.
8. Run `hilog -r` before profiling to avoid stale logs.
---

## 6. Where the tools come from

| Tool | Package | Download / obtain | Path in package |
|---|---|---|---|
| `model_run_tool`, `data_proc_tool`, `libhiai.so` | **CANN-Kit-tools-7.0.1.1.run** (extension) | [quick_install.md](https://gitcode.com/cann/cann-recipes-harmony-infer/blob/master/docs/quick_install.md); OBS link below | `harmony_tools.tar.gz` -> `tools_sysdbg/` |
| `msopprof`, CAModel simulator libs | **Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run** (base) | same | `$CANN/tools/msopprof/bin/msopprof` (or `$CANN/bin/msopprof`); simulator libs under `$CANN/tools/simulator/<SOC>/lib` (x86) or `$CANN/aarch64-linux/simulator/<SOC>/lib` |
| `hdc` (works on HarmonyOS PC) | npm package **hdcc** | `npm i -g hdcc` (https://www.npmjs.com/package/hdcc) | command `hdc`, version 3.2.0f |
| Sample `resnet18.om` | HiAI Model Zoo (optional) | any `.om` / `.omc` works | - |
| Kernel direct-invoke sample | `cann-recipes-harmony-infer` / `cannbot` | https://gitcode.com/cann/cann-recipes-harmony-infer/tree/master/ops/ascendc/AddKernelInvocation , https://gitcode.com/cann/cannbot/tree/master/plugins-official/ops-direct-invoke | `AddKernelInvocation/` |

### 6.1 Unpack CANN-Kit-tools (model_run_tool)

```bash
curl -LO "https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc005/CANN-Kit-tools-7.0.1.1.run"
chmod +x CANN-Kit-tools-7.0.1.1.run
./CANN-Kit-tools-7.0.1.1.run --noexec --extract=/tmp/cannkit
# or: sh CANN-Kit-tools-7.0.1.1.run --noexec --extract=/tmp/cannkit
tar xzf /tmp/cannkit/harmony_tools.tar.gz -C /tmp/cannkit
ls -l /tmp/cannkit/tools_sysdbg/
```

### 6.2 Install toolkit (msopprof + CAModel)

```bash
curl -LO "https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc005/Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run"
chmod +x Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run
./Ascend-cann-toolkit_9.2.0_linux-x86_64-mobile-station.run --install --force --install-path=$HOME/Ascend
source $HOME/Ascend/cann-*/set_env.sh
```

> `model_run_tool` only ships in `CANN-Kit-tools`; the base toolkit does not contain it.

### 6.3 hdc

```bash
npm i -g hdcc
hdc -v            # Ver: 3.2.0f
hdc list targets -v
```

The official SDK hdc is glibc-linked and unsigned, so it fails on HarmonyOS PC; `hdcc` is the patched aarch64 build.

