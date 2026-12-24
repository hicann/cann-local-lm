# Quick Start

English | [简体中文](../zh/QUICKSTART.md)

> **Scope**: This document covers **cann_local_lm (Kirin / HarmonyOS omc path)**. To use the **ExecuTorch ecosystem (PTE/PTD)** on Ascend NPUs, see [ExecuTorch-NPU Quick Start](../../executorch_npu/docs/quickstart_en.md) (its build and dependencies are independent of this guide).

> End-to-end example: HF model → epair → omc → deployment. For environment dependencies see [Build Guide](build_guide.md); installation and usage are described in this document.
>
> Developers (modifying source code / debugging / running tests) see [Developer Guide](dev_guide/README.md).

> **Prerequisites**: CANN + the `.run` package are ready. `cann_local_lm_converter-*.run` is produced by `bash ${REPO}/build.sh --pkg` (see [Build Guide](build_guide.md) Part 2). HarmonyOS deployment also requires the signed engine wheel `build_out/cann_local_lm_engine-*+signed*.whl`. `${REPO}` denotes the path to the repository.

---

## End-to-end Example: HF → epair → omc → Deployment

### Prepare: the `.run` package

```bash
# Extract the .run package (using /opt/cann-local-lm as an example; produces cann_lm_compile + wheels/cann_local_lm-*.whl (with vendored td) + op_cpu/op_pass + set_env.sh)
bash ${REPO}/build_out/cann_local_lm_converter-0.1.0-aarch64.run --extract=/opt/cann-local-lm
```

> The installation host must already have the CANN toolkit + ops installed (see [Build Guide](build_guide.md) Part 1, the "CANN" section).
>
> Extraction prints two `[cann-local-lm] 未知参数: ...` warnings (a known quirk where the `.run` extraction script forwards its args to `set_env.sh`); they are harmless and can be ignored.

---

### Prerequisites: converter runtime environment (for exporting epair, zero CANN)

```bash
# 1. Create the P1 venv (the P1/P2 environment distinction is described in build_guide.md, "Runtime Environment Notes")
python3 -m venv .venv && . .venv/bin/activate

# 2. One pip install for torch + torch_npu + cann_local_lm (with vendored td) + runtime dependencies
pip install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ \
    torch==2.9.0+cpu torch-npu==2.9.0.post9 \
    /opt/cann-local-lm/wheels/cann_local_lm-*.whl
```

> A single `pip install` pulls in: torch 2.9.0+cpu (PyTorch CPU index; the explicit `+cpu` prevents pip from picking up a CUDA build) + torch-npu 2.9.0.post9 (Huawei Cloud index, with vendored torchair) + `cann_local_lm-*.whl` (contains the vendored torch_delegate Python sources; PURE_PY has no C++ backend) + runtime dependencies (transformers/safetensors/pyyaml/packaging/datasets/cloudpickle/protobuf==3.20.3, default PyPI, pulled in automatically via the wheel's declared dependencies). `--extra-index-url` appends an index (the default PyPI is still available); pinning torch/torch-npu to exact versions prevents the pip resolver from picking the wrong one.

---

### Step 1: HF → epair (export)

**Model download**: Download the model from [HuggingFace](https://huggingface.co) or [ModelScope](https://modelscope.cn) to a local directory, and point `--hf-path` at that directory.

```bash
# HuggingFace
pip install "huggingface_hub>=0.34"
hf download ORG/MODEL_NAME --local-dir /path/to/model

# ModelScope (faster in China)
pip install modelscope
modelscope download --model <org>/<model-name> --local_dir /path/to/model
```

**Float model export**:

```bash
# Set env (while the venv is activated; export is zero-CANN, so no need to source CANN)
source /opt/cann-local-lm/set_env.sh

cllm-converter \
    --hf-path <your-model-path> \
    --output-dir ./output/e2e \
    --mode prefill-decode --target-soc KirinX90
```

> A normal export exits on its own (the last log line is `Done. Output: <dir>`). If the process fails to exit in some environments, all artifacts have already been written to disk by then and you can kill it directly.

**Quantized export (optional, requires NPU/GPU)**:

> Quantization requires an additional P2 environment (system python + torch_npu, isolated from the P1 venv). First run `source /opt/cann-local-lm/set_env.sh --npu` (auto-detects `DOPT_PYTHON` and sets `DEVICE=npu`); if detection fails, manually `export DOPT_PYTHON=/path/to/python3` to point at a python that has torch_npu. Without an NPU you can skip GPTQ and use `--quant-path` to consume existing dopt artifacts for offline quantization.

```bash
# NPU quantization env (CANN first, then --npu which relies on ASCEND_HOME_PATH for DOPT_PYTHON detection)
source $HOME/Ascend/cann/set_env.sh
source /opt/cann-local-lm/set_env.sh --npu

# Method 1: converter invokes dopt automatically (one-step, requires NPU)
cllm-converter \
    --hf-path <your-model-path> \
    --output-dir ./output/quant \
    --target-soc KirinX90 \
    --quant-method gptq

# Method 2: manually run dopt + have the converter consume the output (two-step; dopt requires NPU, the converter does not)
PKG_QUANT=$($DOPT_PYTHON -c "import cann_local_lm.quant as q; print(q.__path__[0])")
mkdir -p ./output/dopt_quant
cp -r "$PKG_QUANT/calibrate_sets" ./output/dopt_quant/
cp "$PKG_QUANT/config.yaml" ./output/dopt_quant/
# config.yaml: calibration dataset (train_files), sample count (ptq_samples), sequence length (cutoff_len)
# dopt_config.json: per-layer quantization strategy (layer_strategy); each layer can set quant_strategy (Quant_INT8-4_ECO / Quant_Embed_MinMax / float to skip)

cd ./output/dopt_quant
$DOPT_PYTHON -m dopt_lm.opt_main \
    --model-path <your-model-path> \
    --dopt-config ./dopt_config.json \
    --optimize-config ./config.yaml \
    --output-dir .
# Edit dopt_config.json quantization strategy and re-run (executes GPTQ quantization)
$DOPT_PYTHON -m dopt_lm.opt_main \
    --model-path <your-model-path> \
    --dopt-config ./dopt_config.json \
    --optimize-config ./config.yaml \
    --output-dir .
cd ../..    # Back to repo root

# Converter consumes dopt artifacts (offline quantization, no NPU/CANN required; back in the P1 venv shell)
source /opt/cann-local-lm/set_env.sh
cllm-converter \
    --hf-path <your-model-path> \
    --output-dir ./output/quant \
    --target-soc KirinX90 \
    --quant-path ./output/dopt_quant
```

> **Offline quantization (no NPU)**: `--quant-path` accepts both self-generated dopt artifacts and directly downloaded quantized weights (e.g. ModelScope `xyzhou/gemma4-E4b-it_quant_pth`, containing `trained_quant_weight.pth` + `dopt_config.json`). Just point it at the downloaded directory — no P2/NPU needed.
> The quantization scheme (W4A8) is described in [Quantization Design](cann_lm_converter/quant/quant_design.md).

---

### Step 2: epair → omc (compilation)

**Environment preparation**: `cann_lm_compile` is a C++ binary that drives the CANN GE/TBE compiler and must use the buildtools python (TBE depends on `decorator`/`attrs` installed under the buildtools python, and activating the venv interferes with this — see FAQ Q1). **First `deactivate` to exit the P1 venv**; you only need CANN + cann-local-lm's `set_env.sh`.

> `set_env.sh` sets the following variables automatically based on `SOC_VERSION`: **Kirin family (default: `KirinX90` / `KirinXE90` / …) automatically enters the mobile compile path**; other SOCs (e.g. `Ascend910_9362` / `Ascend950DT_9575` / `Ascend350_354f`) do not set any mobile-related options. You generally do not need to set these manually; only `export` them when you need to override the default. For the full variable table, see the "[Compile Environment Variables (GE / mobile)](#compile-environment-variables-ge--mobile)" section below.

```bash
# Exit the P1 venv (if you are continuing in the shell from Step 1)
deactivate 2>/dev/null || true

source $HOME/Ascend/cann/set_env.sh
source /opt/cann-local-lm/set_env.sh

BIN=/opt/cann-local-lm/cann_lm_compile
OUT=./output/e2e       # Standard export; for quantized export use ./output/quant
for st in prefill decode; do
  mkdir -p "$OUT/$st"
  "$BIN" "$OUT/${st}_ep_json_with_ascend_ir.json" "$OUT/weight_info.json" "$OUT/$st/$st"
done
```

---

### Artifact Overview

Complete artifacts after Step 1 (export) + Step 2 (compilation) (`$OUT/` = `./output/e2e` or `./output/quant`):

| File | Source | Description |
|------|--------|-------------|
| `prefill_ep_json_with_ascend_ir.json` | export | prefill segment EP JSON (compilation input) |
| `decode_ep_json_with_ascend_ir.json` | export | decode segment EP JSON (compilation input) |
| `weight_info.json` | export | Weight index (compilation input) |
| `weights_0.bin` | export | Weight data (loaded during compilation) |
| `host_weights_info.json` | export | Host-side weight index (weights not in the graph, such as embeddings; loaded during compilation) |
| `host_weights_0.bin` | export | Host-side weight data (such as embeddings; loaded during compilation) |
| `model.json` | export | **Meta config for inference** (contains the `model_config` / `embedding_config` / `tokenizer_config` sections); use it as `model_meta_config` when deploying |
| `model_config.json` | export | Snapshot of the HF-side model config (for reference; **not** the engine's `model_meta_config`) |
| `tokenizer.json` / `tokenizer_config.json` | export | tokenizer (for inference) |
| `prefill/prefill.omc` | compilation | prefill segment omc (deployed to device for execution) |
| `decode/decode.omc` | compilation | decode segment omc |
| `prefill\|decode/weight/` | compilation | External weight directory when weight separation is enabled (contains `delegate_graph_weight_combined` / `meta.json` / `SubGraph_*.weight` / `weight_0.weight`) |

---

### Step 3: Deploy to HarmonyOS Device

**Environment preparation**: signed engine wheel (`${REPO}/build_out/cann_local_lm_engine-*+signed*.whl`, produced by `bash ${REPO}/build.sh --pkg`, contains the signed `libcann_lm_engine.so`) + the model artifacts from Step 1/2 (omc + weights + tokenizer + model.json).

#### 1. Push engine + model artifacts to the device

```bash
# Signed engine wheel
hdc file send ${REPO}/build_out/cann_local_lm_engine-0.1.0+signed-py3-none-any.whl /data/local/tmp/cann_lm_engine/

# Model artifacts (omc + weights + tokenizer + model.json)
hdc file send ./output/e2e /data/local/tmp/cann_lm_engine/
```

#### 2. Install engine on the device + write the config

```bash
hdc shell
cd /data/local/tmp/cann_lm_engine

# Install the engine wheel (signed build; signed libcann_lm_engine.so lives in cann_local_lm/lib/)
python3 -m pip install ./cann_local_lm_engine-0.1.0+signed-py3-none-any.whl

# Write testcase.json (model paths + tokenizer + sampling params)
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
        "prompt": "Hello",
        "seed": 99, "topK": 1, "topP": 1.0,
        "temperature": 1.0, "maxGenTokens": 128
    }]
}
EOF
```

#### 3. Run inference

```bash
# Single-shot generation
cllm generate --config testcase.json --prompt "Hello"

# Interactive multi-turn chat
cllm chat --config testcase.json

# Diagnose paths (no .so load, just checks file existence)
cllm generate --config testcase.json --show-paths
```

> `.so` discovery order: `--lib PATH` > `$CANN_LM_LIB` > wheel's `cann_local_lm/lib/`. If loading fails, add the `.so` directory to `LD_LIBRARY_PATH` (`libc++_shared.so` must be in the same directory).
>
> C++ black-box tests (bbit/smoke) can be built separately via `bash build.sh --smoke`, pushed to the device, and run with `./bbit --config testcase.json`. See [engine Python README](../../cann_local_lm/engine/python/README.md).

---

## Compile Environment Variables (GE / mobile)

| Variable | Default | Purpose | When to change |
|----------|---------|---------|----------------|
| `SOC_VERSION` | `KirinX90` (build.conf / dev-mode and packaged `set_env.sh` now share this default) | Target SoC, passed to GE as `ge.socVersion`. **Kirin family → mobile compile path** (`.omc` + `MobileModelHelper` path); others → the generic `.om` path | When switching the target chip. This is the only mode switch — setting it to a non-Kirin value disables the mobile branch |
| `GE_FUSION_SWITCH_FILE` | In-package `fusion_autoub_off.cfg` | GE graph fusion switch config. Default turns off auto-UB fusion | Point to a custom cfg when tuning fusion; temporarily `unset` to fall back to GE defaults when debugging fusion issues |
| `TORCH_DEVICE_BACKEND_AUTOLOAD` | `0` | Prevents torch from autoloading the npu backend | Do not change. P1 installs torch_npu; setting this to 0 blocks autoloading (the td stub overrides and does not use it) |
| `GE_EXTERNAL_WEIGHT` | In-package: `2` under mobile, unset otherwise; dev-mode `set_env.sh`: always `2` | `2` = external weights (`<out>.omc` + sibling `weight/` directory, loaded at runtime); `0` = weights embedded in the omc | **Must be `2` on Kirin when model weights exceed 2 GB** (embedded mode only works for ≤ 2 GB). On non-Kirin platforms that need single-file distribution and don't mind the size, you may set `0`: `export GE_EXTERNAL_WEIGHT=0` (can be set before or after sourcing set_env.sh; the default only takes effect when unset) |
| `GE_MOBILE_WEIGHT_SHARE_OPS` | `MatMulV3,QuantBatchMatmulV4,RmsNorm` | Mobile shared-weight operator allowlist (read from the GE `[Mobile]` path). Listed operators whose inputs come from the same `FileConstant` store only one copy of the weight | When duplicate weights bloat the artifact, add the operator name here; when investigating shared-weight issues, clear it to fall back to GE's built-in default. Kirin only |
| `ASCEND_CUSTOM_OPP_PATH` | Under mobile: `<install-dir>/op_cpu` | GE python custom operator plugin directory; registers the `Bitcast` / `TransData` HostCpu kernels (int4 layout constant folding) | Do not change. Missing it causes int4 quantization graph compilation to fail (`TransData` has no kernel) |
| `ASCEND_GE_PY_PASS_PATH` | Under mobile: `<install-dir>/op_pass` | GE python pass plugin directory; registers `QbmX2TransDataPass` (`QuantBatchMatmulV4`'s x2 int4 `ND→FRACTAL_Z`) | Do not change. Missing it raises `FRACTAL_Z infershape requires x2 4D shape` |

Typical usage:

```bash
# Quantized mobile compile (Kirin): just set SOC, the rest is automatic
source $HOME/Ascend/cann/set_env.sh
export SOC_VERSION=KirinX90
source /opt/cann-local-lm/set_env.sh
/opt/cann-local-lm/cann_lm_compile <ep_json> <weight_info> <out>   # → <out>.omc + weight/

# Generic Ascend910 compile: set a non-Kirin SOC to disable the mobile branch
export SOC_VERSION=Ascend910_9362
source /opt/cann-local-lm/set_env.sh
/opt/cann-local-lm/cann_lm_compile <ep_json> <weight_info> <out>   # → <out>.om
```

---

## FAQ

### Q1: `cann_lm_compile` reports `ModuleNotFoundError: No module named 'decorator'`

This happens when `cann_lm_compile` is run while the P1 venv is activated. Root cause:

- `cann_lm_compile` is a C++ binary that drives the CANN GE/TBE compiler.
- The GE bridge locates the python3 executable via `PATH` — after activating the venv, the first entry on PATH is the venv bin, so it finds the venv python.
- The venv's `pyvenv.cfg` sets `include-system-site-packages=false`, so sys.path does not include the buildtools python's site-packages.
- TBE depends on `decorator`/`attrs` installed under the buildtools python (`/opt/buildtools/python-3.12.9`, shipped alongside CANN at install time), which is not in the venv → not found.

**Fix**: Open a fresh, clean shell (do not activate the P1 venv) to run `cann_lm_compile`, so the GE bridge picks up the buildtools python.

> Exporting epair with the converter uses the P1 venv; compiling omc with `cann_lm_compile` uses the buildtools python — the two stages use different shells.

### Q2: Compilation artifact suffix (.omc vs .om)

- **Kirin platform** (`SOC_VERSION=KirinX90`, etc.): the compilation artifact has the `.omc` suffix (mobile compile path)
- **Ascend platform** (`SOC_VERSION=Ascend910_9362`, etc.): the compilation artifact has the `.om` suffix (generic GE path)

Determined by `SOC_VERSION`; `set_env.sh` sets it automatically.

### Q3: omc compilation exit code

`cann_lm_compile` uses `std::quick_exit(0)` to skip static destruction of GE libraries; the normal exit code is 0.

### Q4: Does `DOPT_PYTHON` need to change when switching machines?

No. `_env_common.sh`'s `_resolve_dopt_python` auto-detects a python that can `import torch_npu`.

### Q5: `$DOPT_PYTHON` reports `No module named 'torch_npu'` / `_ctypes` undefined symbol

`LD_LIBRARY_PATH` is missing the python's `<prefix>/lib`, so an old system libpython gets loaded. `_env_common.sh` handles this automatically; when running manually:

```bash
export LD_LIBRARY_PATH=$(dirname $(dirname $DOPT_PYTHON))/lib:${LD_LIBRARY_PATH:-}
```

### Q6: torchaudio version mismatch `undefined symbol: torch_library_impl`

torchaudio must match the torch version. Fix:

```bash
pip install torchaudio==2.9.0 --force-reinstall --no-deps --user   # match torch 2.9.0
```

> See [Build Guide](build_guide.md) Part 1, the "P2 system python + torch_npu" section.

### Q7: Kirin platform model debugging tool

[model_run_tool](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/CANN-Kit-tools-7.0.1.0.run) — for detailed usage run `./model_run_tool -h`.

### Q8: prefill / decode weight sharing

`GE_EXTERNAL_WEIGHT` and `GE_MOBILE_WEIGHT_SHARE_OPS` must be used together. For `GE_EXTERNAL_WEIGHT`, the Kirin platform only supports `0` and `2`; `GE_MOBILE_WEIGHT_SHARE_OPS` is Kirin-only. This feature is supported only on PC 7.0 B115SPX and later.

**Reference compilation artifacts when prefill and decode share weights**:

1) prefill.omc, SubGraph_hash_1.weight, weight_0.weight

2) decode.omc, SubGraph_hash_2.weight, weight_0.weight

**Compilation artifacts required for engine deployment**:
prefill.omc, SubGraph_hash_1.weight, decode.omc, SubGraph_hash_2.weight, weight_0.weight
The three weight files must be placed in the same directory; weight_0.weight is the shared weight and only needs to be deployed once.

### Q9: Custom fusion operators are required for quantization

`ASCEND_CUSTOM_OPP_PATH` and `ASCEND_GE_PY_PASS_PATH`: the quantization operators in the current matching version only support the `FRACTAL_Z` format; weight conversion and reordering must be implemented on the CPU side.

> For build-related issues (CANN / OHOS warnings), see [Build Guide](build_guide.md) Part 3, the "FAQ" section.
