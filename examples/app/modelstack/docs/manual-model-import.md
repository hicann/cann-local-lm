# 手动导入模型说明

infiniLLM推理器优先通过应用内「模型社区」下载模型。当模型不在社区中或无法通过社区获取时，可以将已转换的 cann-local-lm 模型产物通过 `hdc` 放入应用沙箱；应用启动时会自动发现并登记为「本地模型」。

> 应用不提供应用内导入按钮。手动导入的模型在应用中显示为「本地模型」，版本为 `local`，不参与社区版本管理与更新。

## 1. 前提与限制

| 项 | 要求 |
|---|---|
| 模型格式 | 必须是 cann-local-lm 可执行的转换产物（如包含 `api_config.json`、`*.omc`、`tokenizer.json` 等）；不能直接使用 HuggingFace / ModelScope 的原始 `.safetensors` 或 `.pth` 权重 |
| 系统 | HarmonyOS 6.1.0（API 23）及以上，arm64 |
| 设备类型 | `2in1` / `tablet` |
| 写入权限 | 需要能够通过 `hdc shell` 向应用沙箱写入文件；通常需要 root 或调试授权。若设备的 `hdc shell` 无法写入应用沙箱，本方法不可用 |
| 应用模型目录（应用内视角） | `/data/storage/el2/base/haps/entry/files/models` |
| 应用模型目录（hdc shell 视角） | `/data/app/el2/<用户ID>/base/com.hm_cannlocal.modelservicemgr/haps/entry/files/models` |

> 应用目录的两套路径分别是应用进程内视角与 `hdc shell` 视角；不同设备/用户下的 `/data/app/el2/<用户ID>/...` 可能不同，写入前请先确认真实路径：
>
> ```sh
> hdc shell 'find /data/app/el2 -maxdepth 6 -type d -path "*com.hm_cannlocal.modelservicemgr*models" 2>/dev/null'
> ```
>
> 模型目录由应用首次启动时创建；如果找不到该目录，请先安装并启动一次infiniLLM推理器。

## 2. 准备模型文件

以下以 `MiniCPM-V-4.7-1B` 的已转换产物为例。请替换为你实际使用的模型产物。

```sh
# 仓库中的 zip 由 Git LFS 存储，需要 git-lfs 才能拉取真实文件
git lfs install
git clone https://atomgit.com/openharmony-models/MiniCPM-V-4.7-1B.git
cd MiniCPM-V-4.7-1B

# 如果文件只有约 135 字节，说明拿到的是 LFS 指针文件
ls -lh MiniCPM-V4.7-1B-K0200-20261214.zip

unzip MiniCPM-V4.7-1B-K0200-20261214.zip
```

解压后的目录应包含类似以下文件：

```text
MiniCPM-V4.7-1B-K0200-20261214/
├── api_config.json                 # 产物入口描述
├── prefill.omc / decode.omc        # prefill / decode 图
├── minicpm_v4_7.json               # 模型元信息
├── minicpm_v4_7.embedding_weights  # embedding 权重
├── tokenizer.json
├── language-weight/
└── vision.omc / vision-weight/     # 视觉权重（本应用当前不加载）
```

要点：

- 复制的是**解压后的目录**，不是 zip 文件。
- 不要修改目录内部的文件名和子目录结构；`api_config.json` 通过相对路径引用其他文件，改名会导致加载失败。
- 最外层目录名就是应用中显示的模型名，可以在复制前重命名。
- 应确保文件完整（解压完整、无损坏），否则可能无法加载。

## 3. 写入应用沙箱

以下示例以 `hdc shell` 具备 root 权限为前提；若权限不同，请根据实际环境调整。

### 3.1 推送模型目录到设备

```sh
hdc list targets
hdc file send "MiniCPM-V4.7-1B-K0200-20261214" /data/local/tmp/
```

多台设备时可使用 `-t <连接地址>` 指定目标设备，地址来自 `hdc list targets`。3 GB 左右的目录传输需要一定时间，传完后可用 `hdc shell ls -la /data/local/tmp/MiniCPM-V4.7-1B-K0200-20261214` 确认文件完整。

### 3.2 复制到应用模型目录并修正权限

先确认模型目录存在（应用安装并首次启动后创建）：

```sh
MODELS=/data/app/el2/<用户ID>/base/com.hm_cannlocal.modelservicemgr/haps/entry/files/models
hdc shell "ls -ld $MODELS"
```

复制并修正属主与权限：

```sh
hdc shell "cp -r /data/local/tmp/MiniCPM-V4.7-1B-K0200-20261214 $MODELS/"

hdc shell 'B=/data/app/el2/<用户ID>/base/com.hm_cannlocal.modelservicemgr/haps/entry/files/models
UD=$(stat -c "%u:%g" "$B")
DIR="$B/MiniCPM-V4.7-1B-K0200-20261214"
chown -R "$UD" "$DIR"
chmod -R u+rwX,go+rX "$DIR"
ls -ld "$DIR"'
```

> 请将 `<用户ID>` 替换为设备上的实际用户 ID（通常为 `100`），并确保目标目录是模型目录的直接子目录。

注意：

- `hdc` 写入应用的沙箱后，文件属主可能是 `root`；如果不修正为应用自身的 uid:gid，应用将无法读取文件。
- 目标目录必须是应用模型目录的**直接子目录**（`.../models/<模型目录名>`），不要在中间再嵌套一层，也不要把文件散放在 `models/` 根目录。
- 目录名不要以 `.` 开头，也不要命名为 `downloads`（应用会跳过）。
- 目录中需要包含有效的 prefill/decode `.omc`、meta JSON 与 tokenizer 等产物；只有原始权重（没有 `.omc`）的目录不会被识别。

### 3.2.1 Qwen4-35B-A3B 256K（`.tar.zst` 离线包）导入目录结构

Qwen4 256K 离线交付包一般为 `.tar.zst`（infiniLLM推理器在线下载仅支持 `.zip`，`.tar.zst` 需先在电脑或设备上解压再推入模型目录）：

```sh
tar --zstd -xf qwen4-35b-a3b-256k-autoround-mtp3-full-*.tar.zst
```

导入 `<模型目录名>/` 时应保持如下扁平原生结构（勿改动文件名或目录层级）：

```text
<模型目录名>/
├── prefill.omc
├── prefill_s128.omc            # 可选短上下文分桶图（20261219 起统一共享 weight_0）
├── prefill_s512_mrope.omc      # 可选 3D M-RoPE 图
├── decode.omc                  # 可选自回归回退图（20261219 纯 MTP3 包可省略）
├── verify_s4.omc               # MTP3 校验图（缺少 decode.omc 时自动作为 decode/verify 入口）
├── mtp_draft.omc               # MTP3 草稿图
├── draft_prefill.omc           # MTP3 草稿预填充图
├── mtp_shortlist_ids.bin       # 词表 shortlist 映射
├── embeddings.lut12.bin        # 12-bit LUT 词表
├── model.json                  # 模型元信息（infiniLLM推理器自动补充 tokenizer.json 绝对路径写为 engine_meta.json）
├── tokenizer.json
├── rotary.bin                  # MTP3 必需旋转位置表（若缺少将安全回退至自回归 decode.omc）
├── ple_meta.json               # PLE 元信息（infiniLLM推理器自动注入 CANN_LLM_PLE_DIR）
├── ple.bin                     # 或 ple_fp8.bin（与 ple_meta.json 配套）
├── vision/                     # 可选视觉分支（不干扰主 LLM weight/ 识别）
│   ├── vision.omc
│   └── weight/weight_0.weight
└── weight/
    ├── weight_0.weight         # 统一共享基座权重（自动开启 sharedWeight）
    └── SubGraph_*.weight
```

> - 推入设备后同样须执行 3.2 的 `chown -R` 与 `chmod -R`，否则应用无法读取权重与 `ple.bin`。
> - 若升级 `20261219` 统一 `weight_0` 增量包（如通过 `patch_w0` / `apply_w0_delta` 就地合入 `weight/weight_0.weight` 并替换新版 `.omc`），应用重启后会按目录重新识别；若曾登记旧版索引，删除并重启或保留 `verify_s4.omc` 即可自动刷新到纯 MTP3 路径。
> - Qwen4-35B-A3B 256K 单模型占用内存超过 20 GB；在 32 GB 设备上加载前请先停止其他已加载模型，避免内存不足。

### 3.3 重启应用

应用只在启动时扫描模型目录；新增模型后必须完整重启应用：

```sh
hdc shell "aa force-stop com.hm_cannlocal.modelservicemgr"
hdc shell "aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr"
```

确认发现成功：

```sh
hdc shell "hilog -x | grep '发现本地模型' | tail -3"
```

也可以直接查看应用「模型」页：新模型会出现在「我的模型」中，来源显示为「本地模型」，版本为 `local`。

## 4. 加载模型

1. 打开infiniLLM推理器，进入「模型」页。
2. 在「我的模型」中选择刚导入的模型。
3. 点击「加载运行」，等待加载完成。
4. 加载完成后即可在「对话」页试用，或在「接入应用」页使用 OpenAI 兼容 API（默认 `http://127.0.0.1:11436/v1`）。

> 支持同时加载多个模型；加载/停止/更新按模型执行，同一时刻只进行一次装载/卸载。对话、API 示例与 WorkBuddy 默认使用默认模型，可在「我的模型」中把任一已加载模型设为默认；生成中如需停止或更新该模型，请先停止生成（其它已加载模型不受影响）。

## 5. 移除手动导入的模型

在「模型」页选中该模型，点击「卸载」并在确认弹层中确认。如果模型正在运行，会先停止后再删除。卸载会删除应用沙箱内的模型文件与索引记录，且不可恢复。

不建议仅手动删除目录或修改 `index.json`，否则应用中可能残留无效条目。

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| 重启后列表中没有新模型 | 确认目录位于 `.../files/models/` 下，目录中包含完整的 `*.omc` 等产物；确认已完整重启应用（`aa force-stop` 后再 `aa start`）；查看 `hilog` 中的「发现本地模型」 |
| 应用读不到模型或加载报错 | 检查 `models/<目录名>` 下所有文件和子目录的属主是否为应用 uid:gid（`ls -l`），必要时重新执行 3.2 的 `chown -R` |
| `cp: Permission denied` | 当前 `hdc shell` 不具备写入应用沙箱的权限；本方法需要 root 或调试授权 |
| 找不到应用模型目录 | 先确认infiniLLM推理器已安装并启动过一次；再用 `hdc shell 'find /data/app/el2 -maxdepth 6 -type d -path "*com.hm_cannlocal.modelservicemgr*models" 2>/dev/null'` 确认实际路径 |
| git clone 后 zip 只有约 135 字节 | 拿到的是 LFS 指针文件；安装或修复 git-lfs 后执行 `git lfs pull`，或从仓库页面直接下载 zip |
| 加载失败或提示产物不完整 | 确认文件完整、未改名或移动目录内文件；查看应用内的错误提示 |
| 想更新手动导入的模型 | 先在应用中卸载旧条目，再按本流程导入新版本；或改用社区版本（支持在线更新） |
| 想保留旧模型并再导入一份 | 使用不同的目录名即可，应用会按目录名分别登记；注意磁盘空间 |
| 手动导入与社区版本的区别 | 手动导入显示为「本地模型」、版本 `local`，不包含许可证、来源或更新信息，也不会被社区更新 |
