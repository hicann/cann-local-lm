# 开发者自验证指南

本指南面向从源码调测「infiniLLM推理器」的开发者：在自己的鸿蒙设备上生成调试签名、构建 debug HAP，并通过 hdc 安装运行。适用于本地调试，不适用于应用市场发布或对外分发。

> 仓库不包含任何签名证书、私钥或口令；`build-profile.json5` 的 `signingConfigs` 保持为空。不要把 `*.p12 / *.p7b / *.cer / build-profile.local.json5` 或口令提交到版本库。

## 1. 前提条件

| 项 | 要求 |
|---|---|
| 设备 | 鸿蒙 PC / 2in1（当前 `entry/src/main/module.json5` 的 `deviceTypes` 为 `2in1`），HarmonyOS 6.1.0（API 23）及以上，arm64 |
| 设备设置 | 开启「开发者模式」和「USB 调试」；首次连接主机时在设备弹窗中允许调试 |
| 主机 | DevEco Studio 或 DevEco CLI（`devecocli`）、HarmonyOS SDK（含 native/arm64 工具链）、`hdc`；运行 Host 测试需要 Node.js |
| 账号 | 华为开发者账号。调试签名由账号通过 DevEco 自动签名生成，每个开发者的设备需要进入自己的调试 profile |
| 首次构建 | 首次从干净源码构建需要同步引擎源码并交叉编译 `libcann_lm_engine.so`，SDK/CANN 等 native 构建环境见 [README.md](README.md#系统要求) |

### 图标资源

构建时，Hvigor 会将仓库根目录下 `docs/assets/modelstack/` 中的 PNG 复制到应用资源目录。请保留该目录。更换品牌源图 `logo-orbit-source.png` 后，在应用目录运行 `node scripts/gen-icon.mjs` 更新图标。

### 准备系统 OpenCV

首次构建前，在本目录执行以下命令。将 `TARGET_ID` 换成已分配设备的 hdc 标识；若直接在目标设备上构建（无 hdc 连接），使用 `--device local` 读取本机 `/system/lib64/chipset-sdk/`。先设置 `DEVECO_SDK_HOME`，或用 `--native` 指定 SDK 的 `openharmony/native` 目录。

```sh
python scripts/stage-opencv.py --device TARGET_ID
```

脚本下载并校验 OpenCV 4.5.5 源码包，只提取 core、imgproc 和 imgcodecs 头文件及许可证。离线可传入 `--archive opencv-4.5.5.zip`。脚本从设备读取这三个库的导出表，用 SDK 工具生成只用于链接的导入库。生成目录为 `entry/src/main/cpp/third_party/opencv`，不提交。清理 third_party 后需重新执行。

infiniLLM推理器按需加载 `libdockvision.so`，由它引用 `/system/lib64/platformsdk/` 下的系统库。HAP 不包含 OpenCV 二进制或导入库。该路径和 C++ ABI 依赖设备固件，已验证 MOR、QXS。系统升级后要复测，缺少依赖时图文请求返回错误，文本功能不依赖这些库。不使用 OH 图像解码回退。

### 图文回归

在 Debug 应用的 files 目录准备对话页 a.jpg 与模型列表页 b.jpg。使用有细节、行宽非 256 字节对齐的截图，例如 3120×2080。确认当前平台的 V4.7 已注册。在设备 shell 分别运行下列请求，每次等待 DockTest 的 done 日志，再结束应用进程并启动下一轮。

```sh
aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr --ps dockTest image --ps model V4.7 --ps images a.jpg,b.jpg --ps maxTokens 128 --ps imagePrompt 'Describe the visible app page in each screenshot in order. Be brief. /no_think'
aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr --ps dockTest image --ps model V4.7 --ps images b.jpg,a.jpg --ps maxTokens 128 --ps imagePrompt 'Describe the visible app page in each screenshot in order. Be brief. /no_think'
```

核对两次回答是否按输入顺序分别提到聊天区和模型列表。单图沿用 `--ps image a.jpg`。另用红蓝 PNG 测试通道和顺序，用损坏文件确认错误返回及卸载。只有 DockTest 图像用例固定贪心解码，用户会话仍使用模型设置。

### 先了解三条平台限制

1. **`hdc install` 不会绕过签名校验**。它只是安装通道，仍会校验签名、profile 和设备白名单。实测 unsigned HAP 会报 `9568320 error: no signature file`，release/developer_id 签名包在本机可能报 `9568393 error: verify code signature failed`。
2. **debug profile 绑定包名、开发者账号和设备 UDID**。换设备、换包名（以 `AppScope/app.json5` 为准，当前为 `com.hm_cannlocal.modelservicemgr`）或 profile 过期后，需要重新自动签名/生成 profile。
3. **本地调试请使用 debug 构建和 debug 签名**。`sh scripts/build.sh` 默认是 release 模式，本地安装要显式加 `--debug`。

## 2. 一次性：生成本机调试签名

任选一种方式。签名材料只留在本机；如果之后要用命令行构建，建议把签名配置放到已被 `.gitignore` 忽略的 `build-profile.local.json5`。

### 方式 A：DevEco CLI 自动签名（推荐命令行调测）

以 `devecocli` 命令可用为前提（部分 DevEco Studio 版本自带；也可用方式 B）：

```sh
cd examples/app/modelstack

# 1. 登录华为开发者账号（浏览器完成授权）
devecocli auth status
devecocli auth login

# 2. 确认设备已连接（建议此时只连接要调试的设备）
hdc list targets
devecocli device list

# 3. 为当前 bundleName 生成调试签名材料，并写入工程配置
devecocli signature generate
```

`devecocli signature generate` 会在 `~/.ohos/config/` 生成调试签名材料，并把 `signingConfigs`、产品上的 `signingConfig` 写入工程的 `build-profile.json5`；连接的设备 UDID 会加入调试 profile。

常用可选参数（以 `devecocli signature generate --help` 为准）：

- `--force`：覆盖已有的本地签名材料重新生成。
- `--team-id <team-id>`：账号属于多个团队时指定团队（先执行 `devecocli auth team list`）。
- `--udid <UDID>`：追加未连接的设备；UDID 可在设备上用 `hdc shell bm get --udid` 查询。

生成后，把签名配置移到本地文件，并把跟踪的 `build-profile.json5` 恢复干净：

```sh
cp build-profile.json5 build-profile.local.json5
git restore --source=HEAD -- build-profile.json5
# 旧版本 Git 可用：git checkout -- build-profile.json5
```

`build-profile.local.json5` 已在 `.gitignore` 中，`scripts/build.sh` 检测到它时会临时启用并在构建结束后恢复 `build-profile.json5`。

如果你已经有自己的调试签名文件（`p12`、`p7b`、`cer`）和口令，也可以跳过 CLI，直接：

```sh
cp build-profile.local.example.json5 build-profile.local.json5
# 按模板填写绝对路径、keyAlias、口令等；模板见文件注释/字段名
```

### 方式 B：DevEco Studio 自动签名（推荐 IDE 调试）

1. DevEco Studio 打开 `examples/app/modelstack`。
2. 连接设备，确认 `hdc list targets` 能看到设备。
3. 打开 `File > Project Structure > Project > Signing Configs`（不同版本菜单名称可能略有差异），勾选自动生成签名 / Automatically generate signature，按提示登录华为开发者账号；如果提示添加设备，将当前设备加入 profile。
4. 配置完成后，可在 DevEco Studio 中直接 Run/Debug，IDE 会处理构建、签名和安装。
5. 如果还要使用命令行构建，DevEco Studio 通常会把自己的签名配置写进 `build-profile.json5`（以本机版本为准）。请按方式 A 的最后一步把它复制到 `build-profile.local.json5`，并恢复跟踪的 `build-profile.json5`，避免误提交。

> 无论哪种方式生成的 profile 都只允许其中的设备 UDID 安装。换设备或换包名后，重新执行自动签名即可生成新的 profile。

## 3. 构建 debug HAP

```sh
cd examples/app/modelstack

# 首次从干净源码构建：同步引擎源码 + 编译引擎 + 构建 debug HAP
sh scripts/build.sh --debug

# 引擎产物已存在时，仅修改了 ArkTS/资源，可复用引擎产物
sh scripts/build.sh --arkts-only --debug
```

说明：

- `scripts/build.sh` 默认是 **release** 模式；本地调测请带 `--debug`。
- 首次构建会从仓库根同步 `cann_local_lm/engine`，应用 `patches/cann-local-lm/` 本地补丁，并交叉编译 `libcann_lm_engine.so`；需要 README 中列出的 OHOS/CANN native 工具链。`--arkts-only` 依赖已有的 `entry/src/main/libs/arm64-v8a/` 产物，干净 clone 不能直接使用。
- 配置了 `build-profile.local.json5` 时，脚本会临时切换为本地配置，并在构建成功、失败或中断后恢复原 `build-profile.json5`。
- 可安装产物是 `entry/build/default/outputs/default/entry-default-signed.hap`。同目录的 `entry-default-unsigned.hap` 只用于离线检查，不能通过 hdc 安装。
- 如果没有任何签名配置，构建仍可成功，但只得到 unsigned HAP，无法安装；请先完成第 2 节。
- release 构建用于对外分发时，必须在构建配置的 release 构建模式中保留 `buildOption.packOptions.installerMode: true`（见 [build-profile.json5](build-profile.json5)）；使用 `build-profile.local.json5` 覆盖配置时也要保留。缺少它时，`.app` 只是普通 APP 包（内嵌 HAP 未签名），无法通过应用市场安装器安装。详细发布说明见 [README.md](README.md) 的「构建」和「安装与启动」。

## 4. 安装、启动与验证

### 安装方式一：使用脚本

```sh
# 默认安装本次构建的 signed HAP 并启动应用
sh scripts/install.sh

# 指定其它已签名 HAP
sh scripts/install.sh /path/to/signed.hap

# 连接了多台设备时指定目标；只安装不启动时加 NO_START=1
TARGET=<序列号|IP:端口> sh scripts/install.sh
NO_START=1 sh scripts/install.sh
```

脚本会拒绝文件名含 `unsigned` 的包，并复用 `packaging/install.sh` 的 hdc 查找、设备选择与安装逻辑。可用 `HDC=/path/to/hdc` 指定 hdc。

### 安装方式二：直接使用 hdc

```sh
hdc list targets
hdc -t <目标设备> install -r entry/build/default/outputs/default/entry-default-signed.hap
hdc -t <目标设备> shell aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr
```

- 多台设备必须用 `-t` 指定目标；同一设备通过 USB 和网络同时连接时可能显示多个地址。
- 如果设备上已经装有同包名、不同签名的旧包（例如官方 release 签名包），用调试签名覆盖安装会失败。需要先 `hdc uninstall com.hm_cannlocal.modelservicemgr`（会删除应用数据与已下载模型），或换一台设备调试。
- 部分 `hdc install` 失败场景退出码仍为 0，请以输出中是否出现 `install bundle successfully` / `success` 为准；`scripts/install.sh` 已做相应判断。

### 验证应用是否运行

- 应用启动后界面显示「infiniLLM推理器」；首次安装没有模型属于正常状态，可在「模型 → 模型社区」下载模型（当前 ROM 已验证 MiniCPM-V-4.7-1B 可加载；MiniCPM5 1B/2B 可能因设备共享权值兼容性无法加载，详见 README 的已知限制与日志）。
- 查看应用日志：

  ```sh
  hdc shell hilog -x -D 0x0C1A
  ```

- 需要从主机访问本机 HTTP 服务时，可将端口转发到主机后访问：

  ```sh
  hdc fport tcp:11436 tcp:11436
  curl -s http://127.0.0.1:11436/health
  ```

  （应用当前版本实际监听端口以界面/设置存储为准；默认 11436。）
- 运行 Host 逻辑测试：

  ```sh
  sh scripts/test-host.sh
  ```

## 5. 常见问题

| 现象 | 原因与处理 |
|---|---|
| 安装报 `9568320 error: no signature file` | 安装的是 unsigned HAP，或构建时没有生效的签名配置。确认已完成第 2 节，并执行 `sh scripts/build.sh --debug` 后使用 `entry-default-signed.hap`。 |
| 安装报 `9568393 error: verify code signature failed` | 包与设备/环境不匹配：检查 profile 是否过期、bundleName 是否一致（当前 `com.hm_cannlocal.modelservicemgr`）、设备 UDID 是否在 profile 中。不要用 release/developer_id profile 代替本地 debug profile。重新执行自动签名生成 profile。 |
| 双击 `.app` 无法安装或安装器不识别 | `.app` 是 release 的 `installerMode` PC 本地安装包，不是 HAP：需鸿蒙 PC、系统 **7.0.0.130SP7 及以上**、应用市场 **7.10.1.300 及以上**，并开启允许非应用市场的应用；`hdc`/`aa` 不支持安装 `.app`。旧系统上的 `developer_id` 包会报 `9568393`；同包名不同签名（如当前 debug 版）也会阻止覆盖安装。详见 [README.md](README.md) 的「安装与启动」。 |
| 安装提示设备不在签名 profile 允许范围 / sign info 校验失败 | 当前设备没有加入 debug profile。连接设备后重新执行 `devecocli signature generate`，或在 DevEco Studio 重新自动签名。 |
| 构建时报缺 `libcann_lm_engine.so` | 使用了 `--arkts-only` 但本机还没有引擎产物。首次请执行完整的 `sh scripts/build.sh --debug`（需要 native 工具链）。 |
| `hdc list targets` 为空 | 确认设备已开启开发者模式和 USB 调试，USB 线可用，首次连接已在设备上允许调试；可尝试重新插拔或 `hdc kill -r` 后重试。 |
| 连接了多台设备 | `hdc -t <目标>`；使用 `scripts/install.sh` 时设置 `TARGET=<目标>`。 |
| 覆盖安装失败 | 同包名已有不同签名的应用（如 release 包）；先卸载旧版本（会丢失应用数据/已下载模型），或换设备。 |
| 应用安装成功但加载模型失败 | 与签名无关。先看应用内提示与 `hilog`；部分模型（如 MiniCPM5 1B/2B）需要设备 ROM 支持特殊共享权值，当前设备可能无法运行。 |
| 调试签名过期 | debug profile 有有效期；重新执行 `devecocli signature generate` 或在 DevEco Studio 重新自动签名。 |

## 6. 仓库安全要求

- 签名材料、口令只能留在本机；`build-profile.local.json5` 已被忽略，不要使用 `git add -f` 把它加入版本库。
- 仓库跟踪的 `build-profile.json5` 应保持 `signingConfigs: []`。如果自动签名往里写入了 `signingConfigs`/`signingConfig`，请移入 `build-profile.local.json5` 后恢复该文件。
- 提交前检查：

  ```sh
  git status --short
  git diff -- build-profile.json5
  git ls-files | grep -E '\.(p12|p7b|cer|pem|p8|jks|keystore)$'   # 应为空
  ```

- 如果误把私钥/profile/口令提交过：立即删除并从签名材料轮换（重新生成调试 profile；release 私钥泄露需按发布流程处理），并用仓库历史清理工具（如 `git filter-repo`）清除历史；仅删除当前文件是不够的。
- 不要把个人华为开发者账号、release 证书或发布 profile 提供给他人使用。

## 7. 参考

- [README.md](README.md)：构建环境、系统要求、运行与已知限制。
- [build-profile.local.example.json5](build-profile.local.example.json5)：本地调试签名配置模板（占位符，不含真实凭据）。
- [scripts/build.sh](scripts/build.sh)：`--debug` / `--arkts-only` / `--release` 构建入口。
- [scripts/install.sh](scripts/install.sh)：通过 hdc 安装当前构建的 signed HAP 并启动。
- [docs/manual-model-import.md](docs/manual-model-import.md)：手动导入模型说明。
- [packaging/README.md](packaging/README.md)：分发包打包与发布说明。
