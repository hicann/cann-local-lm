# cann-local-lm

English | [简体中文](README.md)

## 🔥 Latest News

- [2026/12] **ExecuTorch-NPU (Ascend ExecuTorch ecosystem entry) full capabilities**: Provides an Ascend AOT Backend based on ExecuTorch 1.5.0 (PyTorch → PTE/PTD → AscendCL/NPU), covering general models, text LLMs (full English MMLU validation for Qwen3.5 / Gemma4), **DFlash speculative decoding** (Gemma4 / Qwen3.5), and **end-to-end multimodal inference** (single-image, audio, multi-image & video, manifest-driven unified single PTE + `mm_session` C++ runner + on-device OCRBench/MMMU/CoVoST/MVBench acceptance). See [ExecuTorch-NPU](executorch_npu/README_en.md).
- [2026/10] Converter current capabilities: HuggingFace model → epair export (torch.export + FX→GE conversion + weight separation), supporting W4A8 quantization (GPTQ offline + runtime activated dynamic quantization). Engine current capabilities: three-layer inference engine architecture, supporting KV Cache management, asynchronous streaming inference, multi-turn continuation, request cancellation, adapted to Kirin platform, providing C++ API and Python API entry points.

## 🚀 Overview

`cann-local-lm` is a CANN-based repository for edge and lightweight LLM deployment, providing model conversion toolchains, end-to-end inference engines, and PyTorch ecosystem backends for edge devices and Ascend NPUs. It comprises the following core components and ecosystem entry points:

| Component / Entry | Role | Target Hardware / Runtime | Artifacts | Entry Docs |
|---|---|---|---|---|
| **[cann_local_lm/](docs/en/QUICKSTART.md)** | Edge LLM conversion toolchain (incl. W4A8 GPTQ quantization) and end-to-end inference engine | Kirin / HarmonyOS | `.epair` → `.omc` + external weights | [Quick Start](docs/en/QUICKSTART.md) |
| **[executorch_npu/](executorch_npu/README_en.md)** | **Ascend ExecuTorch ecosystem entry** (ExecuTorch Ascend AOT Backend), covering general models, text LLMs, DFlash speculative decoding, and multimodal inference (single-image/audio/multi-image/video) | Ascend NPU (910 / 310 series) + ExecuTorch 1.5.0 C++ Runtime | `model.pte` + `*.ptd` | [ExecuTorch-NPU Overview](executorch_npu/README_en.md) |
| **[torch_delegate/](torch_delegate/README_en.md)** | Shared delegation foundation: `torch.export`-based `.epair` serialization, FX→GE graph construction, and C++ backend (with CPU fallback) | CANN GE / Ascend NPU & Kirin | `.epair` + `libtorch_delegate_backend.so` | [TorchDelegate Overview](torch_delegate/README_en.md) |

## ⬇️ Source Code Download

After the environment is prepared, download the branch source code matching the CANN version. The general command is as follows, replace `${tag_version}` with the branch tag name:

```bash
# General command: git clone -b ${tag_version} https://gitcode.com/cann/cann-local-lm.git
git clone -b 2026_09_22 https://gitcode.com/cann/cann-local-lm.git
```

> Note: If the matching branch source code already exists in the environment, you can skip this step.

## 📦 Supported Models and Chips

| Ecosystem Path / Component | Supported Models | Architecture Features / Capabilities | Supported Chips |
|---|---|---|---|
| **cann_local_lm** (Edge Engine) | gemma4 | KV sharing + sliding window + PLE (Per-Layer Embedding), W4A8 GPTQ quantization, end-to-end streaming inference | KirinX90 |
| **ExecuTorch-NPU** (ExecuTorch Ecosystem) | **Qwen3.5** (0.8B / 4B) | Text LLM (fused GDN + FIA v2 + Stateful KV Cache), **DFlash speculative decoding**, **multimodal** (fully dynamic single-image, packed multi-image & 16-frame video) | Verified: `Ascend910_9362`, `Ascend910B3`, `Ascend910B4`, `Ascend310P3`, `Ascend310B1` (export accepts SoC families `Ascend910_93*` / `Ascend910B*` / `Ascend310P*` / `Ascend310B*`; see [Supported Versions](executorch_npu/docs/supported_versions_en.md)) |
| **ExecuTorch-NPU** (ExecuTorch Ecosystem) | **Gemma4** (E2B-it) | Text LLM (Sliding/Full Attention + PLE + Stateful KV Cache), **DFlash speculative decoding**, **multimodal** (native dynamic-K single-image, fixed-window multi-segment audio, multi-image & 8-frame video) | Same as above |
| **ExecuTorch-NPU** (ExecuTorch Ecosystem) | TinyMLP / MobileNetV2 | End-to-end quickstart validation and general PyTorch AOT export | Same as above |

## 🧩 ExecuTorch Ascend Ecosystem (ExecuTorch-NPU)

[`executorch_npu/`](executorch_npu/README_en.md) is the Ascend AOT Backend integrating Ascend NPUs into the PyTorch **[ExecuTorch](https://github.com/pytorch/executorch)** ecosystem. During export, `AscendPartitioner` / `AscendBackend` compiles a PyTorch `ExportedProgram` through EPAIR/GE into standard `.pte` and external-weight `.ptd` artifacts; at runtime, the ExecuTorch 1.5.0 C++ Runtime executes them on Ascend NPUs through the statically registered C++ `AscendBackend` and AscendCL:

```text
PyTorch ExportedProgram (CPU +cpu wheel, supports NPU-free Lite export)
    │  AscendPartitioner + AscendBackend.preprocess (EP → EPAIR → GE → OM)
    ▼
model.pte + ascend.weights.package.ge_aot.ptd  (multi-method weight sharing / SHA-256 verification)
    │  ExecuTorch 1.5.0 C++ Runtime
    ▼
AscendBackend (static registration) → AscendCL → Ascend NPU
```

- **Decoupled build / export / runtime**: Export and offline compilation do not require a local NPU device (Lite export); supports `PyTorch 2.9–2.13 (+cpu)` and `ExecuTorch 1.5.0`, with artifacts deliverable across machines.
- **Text LLMs and stateful inference**: Supports multi-method (`prefill` / `decode`) weight sharing and an explicit stateful KV Cache contract; Qwen3.5 and Gemma4 have passed full English MMLU validation on NPU.
- **DFlash speculative decoding**: Supports `--provider dflash` export and execution (`prefill` / `draft_block` / `verify` / `verify_single` in a unified single PTE, Artifact ABI 2); see [DFlash Speculative Decoding](executorch_npu/docs/dflash_en.md).
- **End-to-end multimodal capabilities**: Covers single-image (image→text), audio (audio→text), and multi-image/video (packed vision + scatter dynamic-N) with manifest-driven unified single-PTE compilation (`--split`/`--only` for memory-constrained hosts), the C++ `mm_session` runner, and the OCRBench / MMMU / CoVoST / MVBench evaluation suite ([Multimodal Design Volumes](executorch_npu/docs/design/multimodal/README_en.md) · [Multimodal Evaluation Support](executorch_npu/examples/common/mm_eval/README_en.md)).
- **C++ Backend SDK**: Source builds produce `executorch_npu-*.whl`, bundling both the Python AOT Backend and C++ headers/static libraries/CMake targets ([C++ Backend SDK](executorch_npu/docs/cpp_backend_sdk_en.md)).

> For detailed architecture, version matrices, and end-to-end guides, see **[ExecuTorch-NPU Overview](executorch_npu/README_en.md)** and **[ExecuTorch-NPU Documentation Index](executorch_npu/docs/README_en.md)**.

## 📂 Directory Structure

```
cann-local-lm/
├── cann_local_lm/                  # Core source code
│   ├── converter/            # Export toolchain (HF model → epair → omc compilation)
│   ├── engine/               # Inference engine (omc loading + inference execution)
│   ├── models/               # Model definitions (gemma4 + fused_ops operators)
│   └── quant/                # dopt GPTQ quantization toolchain (auto_quant + dopt_wrapper + dopt_lm + calibration sets)
├── torch_delegate/           # torch-delegate: epair serialization/loading + C++ backend + .venv build
│   ├── csrc/                 # C++ backend (epair archive loading → GE Graph → OM)
│   ├── torch_delegate/       # Python package (api.py + converter/ + epair/ + core/)
│   ├── cmake/                # torch-delegate dedicated CMake modules
│   ├── docs/                 # torch-delegate design docs + build guide
│   ├── tests/                # torch-delegate unit tests (C++ GTest + Python pytest)
│   ├── build.sh              # One-stop build (deps → cpp → wheel → .run)
│   └── examples/             # Examples (export loading/accuracy comparison/async execution)
├── executorch_npu/           # ExecuTorch-NPU: Ascend ExecuTorch AOT Backend (PyTorch → PTE/PTD → NPU execution)
│   ├── python/executorch_npu/ # Python package (AscendPartitioner + compiler + passes + artifacts)
│   ├── runtime/              # C++ backend (AscendBackend static registration + Manifest/SHA-256 + Stateful API)
│   ├── tools/                # C++ runners (regular/stateful/DFlash speculative/multimodal mm_session + GDN operator registration)
│   ├── examples/             # Model examples & eval (TinyMLP / mobilenet_v2 / qwen3_5 / gemma4 text·DFlash·multimodal + MMLU/mm_eval)
│   ├── docs/                 # Bilingual docs (quickstart/build/export/runtime/DFlash/multimodal design volumes/troubleshooting/supported versions)
│   ├── tests/                # Unit tests (C++ GTest + Python pytest)
│   ├── third_party/          # nlohmann/json (vendored, MIT)
│   └── build.sh              # One-stop build (C++ backend → ctest → wheel)
├── docs/                     # Design docs (converter + engine + build + version evolution)
├── examples/                 # End-to-end use cases (omc compilation + NPU inference verification)
├── scripts/                  # Build scripts (build.sh + build.conf + set_env*.sh + cann_lm_compile/)
├── tests/                    # Unit tests (cpp/ + python/)
├── ci/                       # CI/CD
└── cmake/                    # CMake common modules (modules/ + third_party/ + TorchDelegatePackage)
```

### Directory Introduction

| Directory                     | Responsibility                        | Key Files                                                                                                                                                              |
| ------------------------------| --------------------------------------| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **cann_local_lm/converter/**        | HF model → epair → omc export toolchain | `cann_lm_converter.py`(CLI entry) / `loader.py`(loading) / `saver.py`(saving) / `swap.py`(quant swap orchestration) / `export/`(ge_converter + C++ csrc) |
| **cann_local_lm/quant/**            | dopt GPTQ quantization toolchain        | `auto_quant.py`(one-shot quant) / `dopt_wrapper.py`(GPTQ body) / `dopt_lm/`(vendored GPTQ framework) / `calibrate_sets/`(calibration data) |
| **cann_local_lm/engine/**           | omc inference engine                   | `api/`(Python interface) / `core/`(core logic) / `backend/`(C++ backend) / `pipeline/`(inference pipeline)                                                              |
| **cann_local_lm/models/**           | Model definitions + custom operators   | `gemma4/`(Gemma4ForCausalLM + export_wrapper) / `fused_ops/`(cann_local_lm:: + npu:: operator schema+fake-meta)                                                              |
| **[torch_delegate/](torch_delegate/README_en.md)** | epair serialization/loading + C++ backend | `csrc/backend/`(EpairModelLoader → GE Graph → OM) / `torch_delegate/`(api.py + converter + epair + core) / `build.sh`(one-click build) / `examples/`(examples) |
| **[executorch_npu/](executorch_npu/README_en.md)** | Ascend ExecuTorch AOT Backend | `python/executorch_npu/`(AscendPartitioner + AscendBackend.preprocess: EP→EPAIR→GE→OM→PTE/PTD) / `runtime/`(C++ backend: PTE/PTD loading + Manifest validation + Stateful API + ACL execution) / `tools/`(Runner / DFlash / mm_session) / `examples/`(TinyMLP/mobilenet_v2/qwen3_5/gemma4 text·DFlash·multimodal + MMLU/mm_eval) / `docs/`(bilingual docs) / `build.sh`(one-click build) |
| **docs/en/cann_lm_converter/** | converter design docs                  | `cli/cli_design.md` / `export/export_design.md` / `quant/quant_design.md` / `README.md`(overview) / `../version_evolution.md`(version evolution)                        |
| **examples/test_converter/**  | End-to-end test cases                  | `export_llm_model/`(C++ omc compilation + om_npu_verify inference verification) / `cann_lm_cli_export/run_pd6_cases.sh`(6 cases)                                      |
| **scripts/**                  | Build scripts                          | `build.sh`(forwards to root `build.sh`) / `cann_lm_compile/build.conf`(versions+git source+self-locating derived paths) / `cann_lm_compile/set_env.sh`(converter+compile unified env, real CANN no stubs) / `cann_lm_compile/set_env_cann.sh`(③ NPU) / `cann_lm_compile/_env_common.sh`(common) / `cann_lm_compile/build_cpp.sh`(C++ .so+cann_lm_compile) / `build_test.sh`(ASAN tests) / `cann_lm_compile/build_third_party.sh`(self-build json/gtest/makeself) / `cann_lm_{converter,engine}/build_wheel.sh`(whl packaging) |
| **tests/**                    | Unit tests                             | `cpp/`(C++ GTest; run: `bash build.sh -u` → ASAN+ctest) / `python/`(pytest)                                                                                |
| **ci/**                       | CI/CD                                  | Pipeline definitions, build scripts, image configurations                                                                                                             |
| **cmake/**                    | CMake shared                           | `modules/`(DelegateCommonFlags + Find*.cmake + TorchDelegateCannCommon) / `third_party/`(ExternalProject download json/gtest/makeself)                                |

## ⚡️ Quick Start

Choose the entry point matching your target platform:

- **Kirin / HarmonyOS edge LLM deployment (`cann_local_lm`)**: See [Quick Start](docs/en/QUICKSTART.md), covering installation, epair export, quantization export, omc compilation, and deployment to HarmonyOS devices.
- **Ascend NPU ExecuTorch ecosystem (`executorch_npu`)**: See [ExecuTorch-NPU Quick Start](executorch_npu/docs/quickstart_en.md) (source build → PTE/PTD export → C++ runner verification on NPU); for LLM and multimodal examples, see [Qwen3.5 Examples](executorch_npu/examples/qwen3_5/README_en.md) and [Gemma4 Examples](executorch_npu/examples/gemma4/README_en.md).
- **Standalone `torch_delegate` (`.epair` export & C++ loading)**: See [TorchDelegate Overview](torch_delegate/README_en.md).

## 📚 Documentation

### cann_local_lm Documentation (Edge Converter & Inference Engine)

| Document | Content |
|----------|---------|
| [Quick Start](docs/en/QUICKSTART.md) | Installation / epair export / quantization export / omc compilation / deployment to HarmonyOS |
| [Build Guide](docs/en/build_guide.md) | Build prerequisites / one-click build+install+usage / quick reference / FAQ |
| [Environment Dependencies](docs/en/env_dependencies.md) | Build/runtime dependency classification / P1 venv / P2 torch_npu / multi-env quick reference table |
| [Version Evolution](docs/en/version_evolution.md) | Release cadence / compatibility table (HarmonyOS / CANN / chip / PyTorch / TorchNPU) |
| [CLI Design](docs/en/cann_lm_converter/cli/cli_design.md) | CLI entry / convert() / command-line arguments / call chain |
| [Export Design](docs/en/cann_lm_converter/export/export_design.md) | loader / saver / ExportWrapper / C++ loading |
| [Quantization Design](docs/en/cann_lm_converter/quant/quant_design.md) | W4A8 scheme / lightweight tool GPTQ / swap / operator specs |
| [Converter Overview](docs/en/cann_lm_converter/README.md) | Cross-module call chain / model differences / accuracy summary |

### ExecuTorch-NPU Documentation (Ascend ExecuTorch Ecosystem)

| Document | Content |
|----------|---------|
| [ExecuTorch-NPU Overview](executorch_npu/README_en.md) / [Doc Index](executorch_npu/docs/README_en.md) | Architecture workflow, artifact boundaries, and full documentation navigation |
| [Quick Start](executorch_npu/docs/quickstart_en.md) | TinyMLP PTE/PTD export, runner compilation, and end-to-end NPU validation |
| [Source Build](executorch_npu/docs/build_en.md) / [Model Export](executorch_npu/docs/export_en.md) / [C++ Runtime](executorch_npu/docs/runtime_en.md) | Build/export/runtime dependency boundaries, Lite export, and AscendBackend loading |
| [Supported Versions](executorch_npu/docs/supported_versions_en.md) / [C++ Backend SDK](executorch_npu/docs/cpp_backend_sdk_en.md) | ExecuTorch 1.5.0, CPU Torch, CANN, verified SoC matrix, and SDK integration |
| [DFlash Speculative Decoding](executorch_npu/docs/dflash_en.md) | Gemma4 / Qwen3.5 DFlash export, ABI 2 packages, and session commands |
| [Multimodal Design Volumes](executorch_npu/docs/design/multimodal/README_en.md) / [Multimodal Evaluation](executorch_npu/examples/common/mm_eval/README_en.md) | Single-image / audio / multi-image & video design, surgery specs, and 4-benchmark eval suite |
| [Qwen3.5 Examples](executorch_npu/examples/qwen3_5/README_en.md) / [Gemma4 Examples](executorch_npu/examples/gemma4/README_en.md) | Text (incl. MMLU), DFlash speculative decoding, and multimodal end-to-end commands |

### TorchDelegate Documentation

| Document | Content |
|----------|---------|
| [TorchDelegate Overview](torch_delegate/README_en.md) / [Doc Index](torch_delegate/docs/README_en.md) | Build & installation, epair packaging, Fallback Codegen, and Python/C++ API reference |

## 🌐 Ecosystem Integration

The following projects have upstream/downstream dependencies or collaborative relationships with cann-local-lm:

- **[ExecuTorch](https://github.com/pytorch/executorch)**: PyTorch edge/lightweight inference framework; [`executorch_npu/`](executorch_npu/README_en.md) in this repository provides the Ascend AOT Backend to compile PyTorch models into standard PTE/PTD artifacts for execution on Ascend NPUs

- **[GE (Graph Engine)](https://gitcode.com/cann/ge)**: CANN Graph Engine; cann-local-lm's FX→GE conversion and omc compilation are both based on GE capabilities
- **[ops-math](https://gitcode.com/cann/ops-math)**: CANN numerical computation operator library, providing basic math operator support for model export
- **[ops-nn](https://gitcode.com/cann/ops-nn)**: CANN neural network operator library, providing NN layer operator support for model export
- **[ops-transformer](https://gitcode.com/cann/ops-transformer)**: CANN LLM operator library, providing Transformer structure operator support for model export
- **[TorchAir](https://gitcode.com/Ascend/torchair)**: Integrates GE into PyTorch graph mode; cann-local-lm converter completes FX→GE conversion via torchair
- **[CANN Toolkit](https://hiascend.com/software/cann)**: CANN software package (atc / acl), providing omc compilation and NPU runtime

## 📝 Related Information

- [Contributing Guide](CONTRIBUTING_en.md)
- [Security Statement](SECURITY_en.md)
- [License](LICENSE)
- [Build Guide](docs/en/build_guide.md)
- [Affiliated SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/local-ai)

## 💬 Feedback and Communication

- **Issue Feedback**: Submit issues via GitCode [Issues](https://gitcode.com/cann/cann-local-lm/issues)
- **Community Interaction**: Participate in discussions via GitCode [Discussions](https://gitcode.com/cann/cann-local-lm/discussions)

---

PS: The features and documentation of this project are continuously being updated and improved. Stay tuned for the latest version.
