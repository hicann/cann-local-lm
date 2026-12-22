# API参考

简体中文 | [English](../../en/api/README.md)

本目录提供TorchDelegate的公开API参考。

| 文档 | 说明 |
|------|------|
| [Python API](python_api.md) | `export_to_epair`、`epair_save`、`epair_load`及数据类 |
| [EpairModelLoader（Python API）](model_loader.md) | Python类：加载`.epair`、构建GE图及生命周期管理 |
| [EpairModelLoader](epair_model_loader.md) | C++模型加载、编译和执行接口 |
| [可部署 epair 设计](../features/deployable_epair_20261024.md) | AOT 编译与部署执行：`epair_save(output_format="aot"/"om")`、`aot_compile`、`load_epair` / `EpairRunner`；C++ 对外头 `epair_compiler.h`（`EpairCompiler` / `TdCompileOptions`）、`epair_runner.h`（`td::aot::LoadEpair` 等）、`model_artifact_builder.h`（`ModelArtifactBuilder` / `TdArtifactOptions`）、`td_runner_api.h`（`runner.so` 导出契约） |

环境变量说明参见[《环境变量参考》](../guide/environment_variables.md)。
