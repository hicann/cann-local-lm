# ExecuTorch-NPU Documentation Index

English | [简体中文](README.md)

## The Six Questions Answered First

| Question | Single primary document |
|---|---|
| What are the build dependencies? | [Build from Source: Build Dependencies](build_en.md#build-dependencies) |
| How do I build the wheel and Backend libraries? | [Build from Source: Run the Build](build_en.md#running-the-build) |
| What are the export dependencies? | [Model Export: Dependency Boundaries](export_en.md#dependency-boundaries) |
| How do I export PTE/PTD? | [Model Export: Phase B Generates PTE/PTD](export_en.md#phase-b-generate-pteptd-from-the-pt2) |
| What are the C++ compilation and on-device runtime dependencies? | [C++ Runtime: Dependency Boundaries](runtime_en.md#dependency-boundaries) |
| How do I load PTE/PTD? | [C++ Runtime: Load the Model](runtime_en.md#loading-pteptd) |

A given command or dependency is fully described only in its primary document; other documents reference it via links to avoid content drift across multiple places.

## Getting Started Tutorial

| Document | Contents |
|---|---|
| [Quickstart](quickstart_en.md) | Custom TinyMLP export, Runner compilation, and NPU validation |

## How-To Guides

| Document | Contents |
|---|---|
| [Build from Source](build_en.md) | Build dependencies, `build.sh`, wheel artifacts, and installation verification |
| [Model Export](export_en.md) | CPU Torch, TorchAir, torch-delegate, dynamic shapes, PTE/PTD generation |
| [C++ Runtime](runtime_en.md) | C++ compilation dependencies, on-device runtime dependencies, Module loading and execution |
| [DFlash speculative decoding](dflash_en.md) | Capture, compile and run Gemma4 and Qwen3.5 with DFlash |
| [Troubleshooting](troubleshooting_en.md) | Issues categorized by build, export, C++ compilation, and NPU runtime |

## Reference Documentation

| Document | Contents |
|---|---|
| [Supported Versions](supported_versions_en.md) | ExecuTorch, CPU Torch, Torchvision, CANN, and device matrix |
| [C++ Backend SDK](cpp_backend_sdk_en.md) | SDK layout inside the wheel, CMake targets, state APIs, and linking boundaries |
| [Artifact Protocol](protocol_en.md) | Protocol rules for PTE/PTD, Manifest, named data, and state |

The field-level Manifest reference schema is located at
[`examples/manifest_schema/manifest-v1.schema.json`](../examples/manifest_schema/manifest-v1.schema.json).

## Design Notes

| Document | Contents |
|---|---|
| [Overall Design](design/executorch_npu_design_en.md) | Compilation, artifacts, runtime, state, and compatibility design |
| [Architecture Stack Diagram](design/executorch_npu_stack_en.md) | End-to-end component layering and code mapping |
| [Qwen3.5 static-state](design/qwen3_5_export_design_en.md) | Qwen Prefill/Decode state contract |
| [Gemma4 static-state](design/gemma4_e2b_it_export_design_en.md) | Gemma4 state adapter design |
| [Multimodal design · overview](design/multimodal/README_en.md) | Framework conventions C1-C6, key changes K1-K3 (value→structure dispatches / PTE unification & delivered topology / acceptance datasets & criteria) |
| [Multimodal design · single image](design/multimodal/single_image_en.md) | image→text: dual-canvas routes, surgery specs SUR-SI, G0-G6 acceptance |
| [Multimodal design · audio](design/multimodal/audio_en.md) | audio→text: audio_encode fixed-window protocol, surgery specs SUR-AU (incl. official-reference gate), multi-window & capacity |
| [Multimodal design · multi-image & video](design/multimodal/multi_image_video_en.md) | N-segment packed vision, scatter dynamic-N fusion, video reduced to multi-image, SUR-MV |
| Multimodal evaluation support (`examples/common/mm_eval/README_en.md`) | Dataset preparation, eager references, scorers and one-shot drivers for the four benchmarks (OCRBench/MMMU/CoVoST/MVBench); dataset sources and pinned dependency versions |

`docs/passes/` holds development and debugging materials and is not part of the main user path for installation, export, or runtime.
