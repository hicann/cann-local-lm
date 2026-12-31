# Qwen4 X90 权重输入复现

从[固定版 X90 MegaKernel 模型目录](https://gitcode.com/openharmony-models/Qwen4-35B-A3B/tree/cfdedabca4f9a947a6a46266c606e33318ac4f5d/Qwen4-35B-A3B-X90-MegaKernel-20261229-1920)开始。主机只需该目录的 8 个原始 OMC、segment_map.json 和 MANIFEST.sha256，设备需完整原包。清单 SHA256 为 `ff1010e6b6a96cca5c3c3d7fff6d127541e383639d0318df66b59476ea46dcc9`。如用 Git LFS，请确认读到的是实际文件。

- `cann_local_lm/models/qwen4/weight_inputs.py` 改写原图权重引用并检查计算核。两档 Prefill 和普通 Verify 在第 20 层前拆为两段，保留三个 .tail 文件。单次最多 197 个输入，低于本机 NNRT 的 200 个上限。
- `cann_local_lm/engine` 负责权重分窗读取、共享张量视图、分段执行、Mega Verify 和视觉绑定。新图通过 Data 输入加载权重，不显式分配 DMA heap。NNRT 底层仍可使用 dmabuf。
- 复用原始权重和已编译算子。与基线 8f28eb9 相比，fused_ops 无源码差异。此流程不从 BF16 重新量化或编译原始计算核。

## 主机构建

在仓库根目录执行。验证环境为 Apple Silicon、OpenHarmony native SDK 26.0.0.105、Clang 15.0.4、CMake 4.3.3、Python 3.14.6，需 Bash、Git、nproc 和 shasum。以下目录使用绝对路径，输出目录须尚未创建。

```bash
export OHOS_SDK_NATIVE=/Applications/DevEco-Studio.app/Contents/sdk/default/openharmony/native
export MODEL_DIR=/path/to/Qwen4-35B-A3B-X90-MegaKernel-20261229-1920
export CANN_3RD_LIB_PATH=/path/to/deps
# 已有完整的 v3.12.0 include 目录时跳过 clone
git clone --depth 1 --branch v3.12.0 https://github.com/nlohmann/json.git "$CANN_3RD_LIB_PATH/json"
python3 -m venv /tmp/q4-env
export PYTHON_BIN=/tmp/q4-env/bin/python
"$PYTHON_BIN" -m pip install numpy==2.5.0 protobuf==7.35.1 pytest==9.1.1
bash scripts/qwen4_weight_inputs/build.sh "$MODEL_DIR" /tmp/q4-build
```

脚本校验原图、转换后的 [11 个图文件](graphs.sha256)，运行 tests/qwen4（17 项），调用仓库 runtime 构建入口并编译两个测试程序。文本基准源码来自本仓库 2158775cd96d9a792f6d007dfb3ae886822f1947 的 examples/test_engine/smoke/bench_capi.cpp。产物在 /tmp/q4-build/bundle，校验值见 CHECKSUMS。

默认将编译时源目录映射为点号以固定 __FILE__，上述环境下 libcann_lm_engine.so 的 SHA256 为 `b7c9e5b74feca8f73176fb84e2f3a0f39006d79c3c9bd0641f341b773bdf2d60`。如需逐字节对照已测库，在编译前设置 REFERENCE_ENGINE 指向 SHA256 为 `4d054aaa4a91f465e3d747fed76ed5ec088e7c319874815e8d86b3af98c2eccf` 的已测库。脚本只读取其编译路径用于宏映射，重新编译后强制校验该哈希。正常构建无需参考库。

## X90 运行

将 bundle 传至设备上的新目录，例如 /data/local/tmp/q4-bundle。保留原包，脚本仅在新目录创建指向原始权重等文件的链接。先确保设备空闲、内存充足，在设备 shell 执行以下命令。遇到设备锁或内存保护拒绝时停止，勿绕过检查。

```sh
cd /data/local/tmp/q4-bundle
chmod +x bench_capi vision_check
original=/data/local/tmp/Qwen4-X90-PR43/Qwen4-35B-A3B
printf '%s\n' '请用简短中文介绍一下北京故宫。' >short.txt
sh run.sh "$original" short.txt check
sh run.sh "$original" short.txt compat
```

check 全量校验原包。compat 使用普通 Verify 和单步草稿，短题 32 个输出的 GENERATED_TOKEN_IDS 整行（含换行）SHA256 为 `45e61bf149e9b0438793b1c6e82043f0183de13122d760f22f029e0233d59933`。

主路径使用 Mega Verify S4、MTP3、PLD 关闭。可用自己的文本运行。复核 8192 输入、256 输出需另备原测试文件 full8192.txt（SHA256 为 `3c781d2ad7bdcf2a20182ab1f6737fd65507c1202843c10ff39df43abfe1ef1c`）。该文件独立于模型包。脚本对该输入自动校验全部输出 ID，成功打印 MATCH_8192_256。

```sh
sh run.sh "$original" /data/local/tmp/Qwen4-X90-PR43/runtime/full8192.txt run
```

视觉校验使用 10 组确定性 FP16 输入。设备空闲时在同一目录运行，输出文件须不存在。

```sh
export LD_LIBRARY_PATH="$PWD:/system/lib64/ndk:/system/lib64/platformsdk:/system/lib64"
./vision_check "$PWD/model/vision.omc" "$original/vision-weight" vision.bin &&
echo '54bac826224c71fa0ae3f06366969be20686712445fe44eb4eaec7ed75be4b92  vision.bin' | sha256sum -c -
```

脚本不修改频率。性能对照需使用同机、相同输入和频率，原引擎配原图，新引擎配新图，交错运行。1270 MHz 下主路径两轮均值分别为 46.681 和 46.685 tok/s。普通 Verify 短题测得 20.79 和 20.25 tok/s，仍有约 2.6% 回退。以上数据仅覆盖这两组配置。
