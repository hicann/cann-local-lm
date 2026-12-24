# 在昇腾 A3 上运行 Gemma4

使用转换器导出的 BF16 或 W4A16 模型包，保留 `model.json`、`tokenizer.json`、`host_weights_info.json` 和索引中的 embedding 权重。将固定 64 token 的 prefill 图和单 token 的 decode 图分别放在 `prefill/prefill.om` 和 `decode/decode.om`，保留各自的 `weight/` 目录。如果图放在模型包外，用 `--om-dir` 指定包含这两个子目录的路径。

在仓库根目录运行以下命令。`CANN_3RD_LIB_PATH` 指向包含 `json/include/nlohmann/json.hpp` 的依赖目录。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build-a3 -DCMAKE_BUILD_TYPE=Release \
  -DCANN_LM_ENGINE_BACKEND=CANN_ACL -DCANN_3RD_LIB_PATH="$CANN_3RD_LIB_PATH"
cmake --build build-a3 --target cann_lm_engine_shared -j
export CANN_LM_LIB="$PWD/build-a3/libcann_lm_engine.so"
export PYTHONPATH="$PWD/cann_local_lm/engine/python${PYTHONPATH:+:$PYTHONPATH}"
python examples/test_engine/ascend_a3/run_gemma4.py \
  --model-dir /path/to/gemma4-export --prompt 'What makes a rainbow?'
```
