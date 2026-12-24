# cann-local-lm 开发者指南

> 本目录面向 **cann-local-lm 源码开发者**（改代码、调试、跑测试）。
>
> 用户使用文档（构建/安装/端到端用例）见 [QUICKSTART.md](../QUICKSTART.md) + [build_guide.md](../build_guide.md)。
>
> 本目录规划中，待补充：
>
> - converter 源码调试模式（PYTHONPATH / editable install）
> - td 打包与调试（单一配置：`build_converter_wheel.sh` 用仓里 pyproject.toml 直接 vendor td 源码；改 td 源码后重跑即生效，无独立 dev 打包路径）
> - 改 cann_local_lm 源码立即生效（namespace 包 PYTHONPATH 覆盖 wheel）
> - UT 跑法（`tests/python/llm_models/` / `tests/python/converter/` / C++ ASAN）
> - 调试工具（`debug_tools` skill 等）
