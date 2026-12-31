# infiniLLM推理器 · 安装包

infiniLLM推理器 是面向 HarmonyOS PC 的本地大模型运行与接入应用。本安装包包含已签名 HAP、安装脚本和使用文档。

| 项 | 值 |
|---|---|
| 应用名 | **infiniLLM推理器** |
| bundleName | `com.hm_cannlocal.modelservicemgr` |
| 版本 | @@VERSION@@ |
| 安装包 | `entry-default-signed.hap`（@@HAP_SIZE_BYTES@@ 字节，校验值见 `SHA256SUMS.txt`） |
| 构建时间 | @@BUILD_TIME@@ |
| 设备要求 | HarmonyOS 6.1.0（API 23）及以上；arm64；设备类型 `2in1` / `tablet` |
| 签名 | @@SIGN_TYPE@@ 签名（profile 有效期至 @@SIGN_VALID_UNTIL@@） |

## 包内容

| 文件 | 说明 |
|---|---|
| `entry-default-signed.hap` | 已签名、可安装的应用包 |
| `install.sh` | 一键安装脚本（鸿蒙 PC / macOS / Linux 主机） |
| `install.bat` | 一键安装脚本（Windows 主机） |
| `README.md` | 本说明 |
| `手动导入模型说明.md` | 手动导入已转换模型产物的步骤与限制 |
| `文档/隐私说明.md` | 隐私说明完整文本 |
| `文档/使用条款.md` | 使用条款完整文本 |
| `文档/第三方组件与许可.md` | 第三方组件与许可清单（许可原文见 `licenses/`） |
| `licenses/` | CANN 2.0、nlohmann/json MIT、libc++ 等许可原文与第三方 NOTICE |
| `SHA256SUMS.txt` | HAP 的 SHA-256 校验值 |

## 快速开始（3 步）

1. **目标设备**：在设置中开启「开发者模式」和「USB 调试」，使用 USB 连接电脑，并在设备弹窗中点击「允许」。
2. **电脑**：准备 `hdc`（安装 DevEco Studio 或 HarmonyOS Command Line Tools 后自带；脚本会自动在 PATH 和常见 SDK 路径中查找）。连接设备后，`hdc list targets` 应能看到设备；无线调试可先执行 `hdc tconn <设备IP>:<端口>`。
3. **一键安装**（在本目录执行）：

   ```sh
   # 鸿蒙 PC / macOS / Linux
   sh install.sh
   ```

   Windows 双击 `install.bat`，或在命令提示符中运行 `install.bat`。

看到 `完成：infiniLLM推理器 已安装并启动。`（Windows 脚本为 `Done.`）即表示安装成功。首次安装时，设备上可能弹出「允许安装应用」「调试授权」等确认框，请在设备屏幕上允许。

### 手工安装（与脚本等价）

```sh
hdc list targets
hdc install -r entry-default-signed.hap
hdc shell aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr
```

## 签名与设备白名单

当前 HAP 为 **@@SIGN_TYPE@@ 签名**，profile 有效期至 **@@SIGN_VALID_UNTIL@@**。部分签名 profile 会绑定设备 UDID：

```text
@@SIGN_DEVICE_IDS@@
```

- 目标设备在 profile 允许范围内时，可直接按上述步骤安装。
- 目标设备不在允许范围内时，`hdc install` 会因签名/profile 校验失败而拒绝安装。请获取适用于该设备的安装包，或使用发布证书重新签名后再安装。

## 在其他电脑上使用本安装包

1. 将整个文件夹（或压缩包）复制到另一台电脑。
2. 在那台电脑上安装 `hdc`（DevEco Studio 或 Command Line Tools 自带），确认 `hdc list targets` 能看到目标设备；脚本也支持用 `HDC=/path/to/hdc` 显式指定。
3. 运行 `sh install.sh`（鸿蒙 PC / macOS / Linux）或 `install.bat`（Windows）。
4. 若目标设备不在签名 profile 的允许范围内，请先获取适配该设备的安装包，再重新执行安装脚本。

### 可选参数与环境变量

| 用法 | 说明 |
|---|---|
| `sh install.sh <hap路径>` | 安装指定 HAP（如重新签名后的包） |
| `HDC=/path/to/hdc sh install.sh` | 显式指定 hdc |
| `TARGET=<序列号或IP:端口> sh install.sh` | 连接多台设备时指定目标设备 |
| `NO_START=1 sh install.sh` | 只安装，不自动启动应用 |

Windows 对应环境变量：`set HDC=...`、`set TARGET=...`、`set NO_START=1`。

## 使用方法

- 安装后应用名为 **infiniLLM推理器**，可通过应用启动命令或系统应用列表打开。
- 应用内提供本地模型管理（我的模型 / 模型社区）、对话与 WorkBuddy 一键接入，并对本机应用提供 OpenAI 兼容 HTTP API，默认监听 `http://127.0.0.1:11436`（Base URL 为 `http://127.0.0.1:11436/v1`；API Key 在「接入应用」页查看、复制或重置）。
- API 仅监听本机回环地址，除 `/health` 外需要 `Authorization: Bearer <API_KEY>`；支持同时加载多个模型，`/v1/models` 返回全部已加载模型，请求可按 `model` 指定；不提供加载/卸载等管理接口。
- 卸载：`hdc uninstall com.hm_cannlocal.modelservicemgr`（会删除应用数据与已下载模型，请先备份）。
- 查看应用日志：`hdc shell hilog -D 0x0C1A`。
- 更多项目说明见源码仓库 `examples/app/modelstack/README.md`。

## 模型准备：优先使用「模型社区」

- 推荐在应用内「模型 → 模型社区」选择并下载模型，下载完成后自动安装。当前版本模型社区展示 **MiniCPM5-1B**、**MiniCPM5-2B** 与 **MiniCPM-V-4.7-1B**，后续新上架且符合展示策略的模型会自动出现。
- 模型格式必须是 cann-local-lm 可执行的转换产物（如包含 `api_config.json`、`*.omc`、`tokenizer.json` 等），不能直接使用 HuggingFace / ModelScope 的原始权重。
- 模型能否运行取决于设备 ROM、运行时与模型产物；下载/安装成功不代表一定能在当前设备上加载。
- 应用内不提供导入按钮。如需导入手动准备的模型，可参考 [手动导入模型说明.md](../docs/manual-model-import.md)；该方式需要设备具备 `hdc` 写入应用沙箱的权限。

## 已知限制

- 模型兼容性取决于设备 ROM、运行时与模型产物。
- 应用内不提供模型导入按钮；手动导入需要 `hdc` 写入应用沙箱的权限。
- 当前版本模型社区展示 MiniCPM5-1B、MiniCPM5-2B 与 MiniCPM-V-4.7-1B。
- API 仅监听本机回环地址，不提供管理接口，也不是完整的 OpenAI API。
- 支持多个模型同时下载，但同一模型同一时间只允许一个下载/安装任务；暂停/继续与断点续传只在本次应用运行期间有效，重启后未完成任务不会恢复。
- 支持同时加载多个模型，但同一时刻只执行一个装载/卸载操作；同时加载的数量受设备内存与 NPU 资源限制，某个模型加载失败不会影响其它已加载模型。
- 设备类型声明包含 `tablet`，当前主要针对 2in1（鸿蒙 PC）优化。
- WorkBuddy 为第三方应用，其名称与图标归相应权利人所有；本应用与其无隶属、合作或背书关系。

## 常见问题

| 现象 | 处理 |
|---|---|
| `未检测到已连接的设备` | 确认已开启开发者模式 / USB 调试；换线或换 USB 口；在设备上点击「允许」；可尝试 `hdc kill` 后重新执行 `hdc list targets` |
| 安装失败，日志含 `sign` / `profile` / `install sign info` 等字样 | 设备不在当前签名 profile 的允许范围内，或 profile 已过期；请获取适用于该设备的安装包 |
| 安装成功但自动启动失败 | 解锁设备后重试：`hdc shell aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr` |
| 找不到 `hdc` | 安装 DevEco Studio / HarmonyOS Command Line Tools，或用 `HDC=/path/to/hdc` 指定 |
| 连接了多台设备 | 用 `TARGET=<序列号>` 指定；可用 `hdc list targets` 查看 |
| 覆盖安装/数据 | `install -r` 为保留数据的覆盖安装；若因版本回退失败，可先卸载旧版（会丢失数据）再安装 |
| 打开后「我的模型」为空 | 在「模型社区」下载模型，或参考 [手动导入模型说明.md](../docs/manual-model-import.md) 导入兼容的模型产物 |
| 下载或导入的模型加载失败 | 模型与当前设备运行时可能不兼容；应用会给出可读提示，可卸载后更换模型 |

## 校验

```sh
cd "infiniLLM推理器-安装包"
sha256sum -c SHA256SUMS.txt
```

HAP SHA-256：`@@HAP_SHA256@@`

本安装包由源码仓库 `examples/app/modelstack/packaging/package.sh` 生成；重新打包说明见 `packaging/README.md`。
