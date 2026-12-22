# API Reference

English | [简体中文](../../zh/api/README.md)

This directory provides the public API reference for TorchDelegate.

| Document | Description |
|----------|-------------|
| [Python API](python_api.md) | `export_to_epair`, `epair_save`, `epair_load`, and data classes |
| [EpairModelLoader (Python API)](model_loader.md) | Python class: load `.epair`, build GE graph, and manage lifecycle |
| [EpairModelLoader](epair_model_loader.md) | C++ model loading, compilation, and execution interfaces |
| [Deployable epair design](../features/deployable_epair_20261024.md) | AOT compilation and deployment: `epair_save(output_format="aot"/"om")`, `aot_compile`, `load_epair` / `EpairRunner`; public C++ headers `epair_compiler.h` (`EpairCompiler` / `TdCompileOptions`), `epair_runner.h` (`td::aot::LoadEpair` etc.), `model_artifact_builder.h` (`ModelArtifactBuilder` / `TdArtifactOptions`), `td_runner_api.h` (export contract of `runner.so`) |

For environment variables, see [Environment Variables Reference](../guide/environment_variables.md).
