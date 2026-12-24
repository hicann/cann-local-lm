# cann-local-lm Developer Guide

> This directory targets **cann-local-lm source developers** (modifying code, debugging, running tests).
>
> For user-facing documentation (build/install/end-to-end use cases), see [QUICKSTART.md](../QUICKSTART.md) and [build_guide.md](../build_guide.md).
>
> This directory is under planning; topics to be added:
>
> - converter source debugging mode (PYTHONPATH / editable install)
> - td packaging & debugging (single config: `build_converter_wheel.sh` vendors td source via the repo pyproject.toml; rebuild to pick up td changes — no separate dev packaging path)
> - making cann_local_lm source changes take effect immediately (namespace-package PYTHONPATH override over wheel)
> - Running UT (`tests/python/llm_models/` / `tests/python/converter/` / C++ ASAN)
> - Debugging tools (`debug_tools` skill, etc.)
