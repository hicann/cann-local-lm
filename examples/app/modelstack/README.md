# infiniLLM推理器

infiniLLM推理器 是面向 HarmonyOS PC 的本地大模型运行与接入应用。应用提供模型下载、安装、更新、卸载与加载能力，内置对话界面，并通过本机 HTTP 服务提供 OpenAI 兼容 API，便于 WorkBuddy 等其他应用调用本机模型。

## 功能特性

- **模型管理**：在「模型社区」浏览并下载模型，在「我的模型」查看已安装模型与版本，支持同时加载多个模型并分别停止、设为默认、卸载；多个模型可同时下载，各自支持进度、速度、剩余时间、暂停、继续与取消。
- **本地推理**：基于 cann-local-lm 引擎在本机运行模型，支持多模型同时加载与并发推理、模型自动发现、自动恢复加载与多版本更新。
- **对话**：流式输出，支持轻量 Markdown 与代码块语法高亮、代码复制、停止、清空、重试，并显示首字耗时、生成 tokens、总耗时与 TPS；可在已加载模型间切换对话模型，思考模型的内部推理不会展示给用户。
- **OpenAI 兼容 API**：在本机回环地址提供 `/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health` 等接口，使用 Bearer Key 鉴权；`/v1/models` 返回全部已加载模型，请求可指定其中一个模型，未指定时使用默认模型。
- **应用接入**：展示 Base URL 与 API Key，支持一键把已加载模型写入 WorkBuddy 的自定义模型配置并校验写入结果。
- **隐私与安全**：推理与对话全部在本机完成；应用没有自建服务、遥测或账号体系；API 仅监听 `127.0.0.1`。
- **界面适配**：支持 960×640 至最大化的窗口尺寸，窄窗口下自动切换为单列布局。

## 系统要求

| 项 | 要求 |
|---|---|
| 系统 | HarmonyOS 6.1.0（API 23）及以上 |
| 架构 | arm64-v8a |
| 设备类型 | 2in1（鸿蒙 PC）/ tablet |
| 构建环境 | DevEco Studio 或 DevEco CLI、HarmonyOS SDK（含 native/arm64 工具链）；运行 Host 测试需要 Node.js |
| 推理引擎 | cann-local-lm（应用内含预编译 `libcann_lm_engine.so`） |
| 默认监听 | `http://127.0.0.1:11436`（Base URL 为 `http://127.0.0.1:11436/v1`） |

> 应用主要针对 2in1 设备优化，默认窗口 1280×800，最小 960×640。
>
> 上表是 HAP/运行应用的最低要求；应用市场外分发的 PC 本地安装包 `.app` 另有系统、应用市场版本要求，见[安装与启动](#安装与启动)。

## 构建与运行

### 构建

首次构建或清理 `third_party` 后，请先[准备系统 OpenCV](DEVELOPER.md#准备系统-opencv)。下方的 `TARGET_ID` 为已连接的目标设备标识。

```sh
cd examples/app/modelstack
python scripts/stage-opencv.py --device TARGET_ID
sh scripts/build.sh
```

完整构建会从仓库根 `cann-local-lm` 同步引擎源码到构建期目录，应用 `patches/cann-local-lm/` 下的本地补丁，交叉编译 `libcann_lm_engine.so`，最后按 **release** 模式构建 HAP 与 APP。release 构建模式已启用 `packOptions.installerMode`，因此会生成 PC 本地安装包 `build/outputs/default/modelstack-default-signed.app`（内嵌已签名 HAP）；debug 构建不启用 installerMode。需要本地具备引擎源码以及 OHOS/CANN 相关 native 工具链；SDK 路径可通过各脚本头部说明中的环境变量覆盖。

- 默认是 release 构建（用于发布分发）；本地调试可用 `sh scripts/build.sh --debug`，并配置调试签名
- 仅修改 ArkTS 或资源时，可使用 `sh scripts/build.sh --arkts-only` 复用已有引擎产物
- `--release` 为兼容参数，等同默认 release 构建
- **Release 发布要求**：release 构建必须在 [build-profile.json5](build-profile.json5) 的 release 构建模式中保留 `buildOption.packOptions.installerMode: true`；缺少它时 `.app` 是普通 APP 包（内嵌 HAP 未签名），无法通过应用市场安装器分发或安装。使用 `build-profile.local.json5` 覆盖配置时，也要在该文件的 release 构建模式中保留这一项。
- 本地调试的完整步骤（调试签名、debug 构建、hdc 安装与故障排查）见 [DEVELOPER.md](DEVELOPER.md)
- 构建生成的 `entry/src/main/cpp/third_party/`、`entry/src/main/libs/`、`build/`、`dist/` 等目录均为构建产物，已在 `.gitignore` 中忽略，不进入版本库

### 签名

仓库不包含签名材料，`build-profile.json5` 中的 `signingConfigs` 为空。开发调试时可在 DevEco Studio 中配置自动签名，或将本地签名配置写入 `build-profile.local.json5`（该文件已被 `.gitignore` 忽略）。`scripts/build.sh` 在检测到 `build-profile.local.json5` 时会临时启用它，并在构建结束后恢复 `build-profile.json5`。

没有签名配置时，`--debug` 仍可构建 unsigned HAP，但无法直接安装到设备；release 的 installerMode 安装包需要签名后才会生成。

完整的本地调试签名步骤（DevEco Studio / DevEco CLI 自动签名、`build-profile.local.json5`、hdc 安装与常见报错）见 [DEVELOPER.md](DEVELOPER.md)；本地签名配置占位模板见 [build-profile.local.example.json5](build-profile.local.example.json5)。

### 安装与启动

#### 安装版本要求

| 安装对象 | 要求 |
|---|---|
| 双击 `.app`（应用市场外分发的 PC 本地安装包） | 鸿蒙 PC；系统 **7.0.0.130SP7 及以上**；应用市场 **7.10.1.300 及以上**；开启「设置 → 隐私和安全 → 高级 → 允许非应用市场的应用」 |
| HAP（`hdc install` / DevEco 调试） | 系统 HarmonyOS 6.1.0（API 23）及以上；使用与本机设备、账号匹配的 debug 签名 profile |

- `.app` 必须来自启用了 `installerMode` 的 release 构建，安装方式是**双击 `.app`**，由应用市场安装器完成；`hdc`/`aa` 不支持安装 `.app`。
- `developer_id` 签名包在低于上述版本的系统上会报 `9568393 verify code signature failed`。
- 如果设备已装同包名但不同签名的应用（如 debug 版），需先备份并卸载旧应用；否则覆盖安装会被签名校验阻止。
- `.app` 安装前可核对版本：

```sh
hdc shell param get const.product.software.version
hdc shell bm dump -n com.huawei.hmsapp.appgallery | grep -E '"versionName"|"versionCode"' | tail -2
```

```sh
# 已配置本地调试签名并构建出 debug HAP 后
hdc install -r entry/build/default/outputs/default/entry-default-signed.hap
hdc shell aa start -a EntryAbility -b com.hm_cannlocal.modelservicemgr

# 或使用脚本（默认安装本次构建的 signed HAP 并启动；多设备用 TARGET=...）
sh scripts/install.sh
```

也可以使用 DevEco Studio 打开工程，配置签名后直接运行。

> 上文的 `hdc install` 只适用于 HAP；release `.app` 的版本门槛与安装方式见上表。

### Host 测试

```sh
sh scripts/test-host.sh
```

测试覆盖模型策略与社区排序、Hero 模型选择、WorkBuddy 配置合并与更新检测、错误归一与格式化、思考标签解析、Markdown 与代码高亮、界面颜色对比度等。测试不依赖设备。

### 打包分发

```sh
sh packaging/package.sh
```

打包脚本基于已签名的 HAP 生成分发包，使用说明见 [packaging/README.md](packaging/README.md)。

## 模型准备

- 优先在应用内「模型 → 模型社区」选择并下载模型，下载完成后自动安装。
- 当前版本模型社区展示 **MiniCPM5-1B**、**MiniCPM5-2B** 与 **MiniCPM-V-4.7-1B**；K0100 设备还会展示 **Qwen4-35B-A3B**（社区目前仅提供 K0100 包）。后续新上架且符合展示策略与机型匹配的模型会自动出现。
- 模型格式必须是 cann-local-lm 可执行的转换产物（例如包含 `api_config.json`、`*.omc`、`tokenizer.json` 等文件）；不能直接使用 HuggingFace / ModelScope 的原始 `.safetensors` 或 `.pth` 权重。
- 模型能否加载取决于设备 ROM、运行时与模型产物，下载/安装成功不代表一定能在当前设备上运行；加载失败时应用会显示可读的错误提示。
- 应用内不提供模型导入按钮。如需导入手动准备的模型，请参考 [手动导入模型说明](docs/manual-model-import.md)。

## 使用说明

### 模型管理

- **下载**：支持同时下载多个模型，每个模型有独立进度并支持暂停、继续与取消；同一模型同一时间只允许一个下载/安装任务。
- **暂停/继续**：分片并发下载（单片 512 MiB、最多 6 连接），每片独立 Range 续传与超时重试，断点落盘；失败或重启后只补未完成分片。
- **加载/停止**：点击模型行或 Hero 区域的「加载运行」即可加载模型，可同时加载多个模型；已加载模型行显示「运行中」，可在「我的模型」中逐个停止或设为默认模型。Hero 显示默认模型与同时运行数量，多模型时提供「全部停止」；加载/停止操作按模型独立执行，同一时刻只进行一次装载/卸载，其它模型的推理不受影响。停止后，Hero 优先推荐上次成功加载的模型，其次是本地模型，最后按新安装顺序选择。
- **默认模型**：未指定 `model` 的 API 请求、对话默认模型、WorkBuddy 兼容条目 `local-model-hub` 都指向默认模型；默认模型被停止或卸载后自动回落到其它已加载模型。
- **更新**：更新会先下载、校验并解压到暂存目录，期间旧版本仍可使用；提交新版本时只停止正在运行的目标模型（其它已加载模型继续服务），安装后自动重新加载并恢复其默认模型身份，失败时回滚到旧版本。
- **卸载**：卸载前有二次确认；正在运行的目标模型会先停止；其它已加载模型不受影响。卸载会删除应用沙箱中的模型文件，不可恢复。
- **进度**：总大小以社区文件信息为准，显示速度、已下载/总大小与预计剩余时间。

### 对话

- Enter 发送，Shift+Enter 换行；生成过程中可以停止、清空、复制或重试。
- 已加载多个模型时，对话页模型条显示当前对话模型（默认模型带「默认」标识），点「切换模型」可在已加载模型间切换；每条回复记录生成它的模型名。
- 显示本次回复的 TPS、首字耗时、生成 tokens 与总耗时。TPS 是首字后的生成速度：`tokens ÷ (总耗时 − 首字耗时)`；数据不足时显示「—」。
- 思考模型的 `<think>…</think>` 推理过程不会进入对话气泡或 API 回答；流式期间会显示「正在思考…」。若生成在思考段内被截断，对话页会回退为去除标记后的文本，API 则返回空 content 并保留 `finish_reason`。
- 对话页对思考模型设置了最低输出 token 配额，避免思考段耗尽配额；API 未显式传入 `max_tokens` 时使用同一规则，显式传入时以客户端值为准。

### 接入应用

- Base URL 为 `http://127.0.0.1:11436/v1`；实际地址以「接入应用」页显示为准。
- API Key 在界面中默认以掩码显示，点击显示后自动隐藏；重置入口位于「接入应用」页，重置后旧 Key 立即失效。
- API 仅监听 `127.0.0.1`，不接受局域网或外网连接；请勿将本机端口转发到其他网络。
- 支持同时加载多个模型；`/v1/models` 返回全部已加载模型（默认模型在前），请求的 `model` 可指定任一已加载模型。
- 未指定 `model` 时使用默认模型；兼容别名 `local-model-hub` 也指向默认模型。WorkBuddy 会把自定义模型条目 id 作为 `model` 发送，因此每个已加载模型写入一个 WorkBuddy 条目：默认模型沿用 `local-model-hub`，其它模型使用 `local-model-hub-<模型 id>`；API 同样接受这些条目 id 作为模型别名。
- 不同模型的推理可以同时进行；同一模型的请求按到达顺序串行处理。

### 一键接入 WorkBuddy

点击「验证并接入」后：

1. 应用读取本机 WorkBuddy 的自定义模型配置（`~/.workbuddy/models.json`），并将原文件备份到应用沙箱；
2. 为每个已加载模型写入「infiniLLM推理器 · <模型名>」条目（默认模型使用兼容条目 id `local-model-hub`，其它模型使用 `local-model-hub-<模型 id>`；不再加载的旧条目会被清理），保留其他顶层字段和其他模型条目；
3. 优先直接写入；若系统限制直接访问，会弹出系统文件授权，请选择允许；
4. 写入完成后自动回读校验并核对全部条目，显示「已接入」或明确的失败原因；
5. 在 WorkBuddy 的模型选择器中选择「infiniLLM推理器」前缀的模型即可对话；不同已加载模型分别出现在选择器中。

说明：

- 应用重启后，系统文件授权可能需要重新确认，界面会显示「已接入 · 待验证」；需要时再次点击「验证并接入」。
- 当 WorkBuddy 配置、已加载模型集合、默认模型、地址或 Key 发生变化时，应用会提示「需更新」并可重新接入。
- 写入 WorkBuddy 配置由用户主动触发；应用不会修改 WorkBuddy 程序文件。
- WorkBuddy 为第三方应用，其名称与图标归相应权利人所有；infiniLLM推理器与 WorkBuddy 无隶属、合作或背书关系。

## OpenAI 兼容 API

服务只在本机回环地址监听。除 `/health` 外，接口都需要：

```http
Authorization: Bearer <API_KEY>
```

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 服务状态、默认模型与全部已加载模型（`model` 为默认模型名，`models` 为已加载模型名列表，默认模型在前） |
| GET | `/v1/models` | 全部已加载模型（默认模型在前；无模型时为空） |
| POST | `/v1/chat/completions` | 对话，支持 `stream` 与非流式；`model` 指定任一已加载模型，缺省使用默认模型 |
| POST | `/v1/completions` | 原始文本补全（不套对话模板） |
| POST | `/api/generate` | 类 Ollama 简化接口（原始文本补全） |

快速检查：

```sh
curl -s http://127.0.0.1:11436/health
curl -s http://127.0.0.1:11436/v1/models \
  -H "Authorization: Bearer <API_KEY>"
```

对话示例（非流式）：

```sh
curl -s http://127.0.0.1:11436/v1/chat/completions \
  -H "Authorization: Bearer <API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minicpm-v4-7-1b",
    "messages": [{"role": "user", "content": "用一句话介绍你自己"}]
  }'
```

流式（SSE，末尾 `data: [DONE]`）：

```sh
curl -N http://127.0.0.1:11436/v1/chat/completions \
  -H "Authorization: Bearer <API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minicpm-v4-7-1b",
    "stream": true,
    "stream_options": {"include_usage": true},
    "messages": [{"role": "user", "content": "数到五"}]
  }'
```

接口约定：

- `model` 可以使用任一已加载模型的 id、名称或 enName；也可以使用 WorkBuddy 条目 id（默认模型为兼容别名 `local-model-hub`，其它模型为 `local-model-hub-<模型 id>`）；省略或传空时使用默认模型；其它未加载模型名返回 404（错误消息会列出当前已加载模型）。
- 不同模型的推理可以同时进行；同一模型的请求按到达顺序串行执行。
- `/v1/chat/completions` 和 `/v1/completions` 的非流式成功响应包含 `usage`，例如 `{"prompt_tokens":24,"completion_tokens":2,"total_tokens":26,"prompt_tokens_details":{"cached_tokens":0}}`。输入计数包括模板和已复用的上下文，输出按引擎实际生成的 token ID 计数，不计未采纳的投机草稿。
- 流式请求按需设置 `stream_options.include_usage=true`。普通块带 `usage:null`，结束原因块之后、`[DONE]` 之前的统计块带 `choices:[]` 和本次 `usage`。默认不发送统计块。中断时可能收不到统计块。
- 旧版引擎或代理缺少完整计数时，仅返回可确认的字段。代理没有提供计数时省略统计信息，不使用分片数推算。
- 错误鉴权返回 401。
- 非流式与流式响应都只返回可见回答，思考段会被剥离；若模型在思考段内被截断，API 返回空 content 并保留 `finish_reason`（通常为 `length`）。
- `finish_reason` 使用 OpenAI 风格取值（如 `stop`、`length`）。
- 未传 `max_tokens` 时，若所用模型默认值较小，则使用应用的最低输出配额；显式传入时以客户端值为准。
- `/v1/completions` 与 `/api/generate` 不套对话模板，返回内容可能包含模型的原始思考文本，适合原始补全场景；日常接入推荐使用 `/v1/chat/completions`。

## 隐私与安全

- 推理全部在本机完成；应用没有自建服务、账号体系、遥测或广告。
- 应用不收集、不上传对话内容、提示词、模型文件或 API Key；Base URL、API Key 与设置保存在本机应用沙箱。
- 联网仅用于访问 OpenHarmony Matrix 社区模型目录与模型下载地址；写入 WorkBuddy 配置由用户主动触发并请求系统授权。
- API 默认仅监听 `127.0.0.1`；API Key 在界面中默认掩码显示。请勿将本机服务暴露到局域网或公网。
- 详细说明见 [PRIVACY.md](PRIVACY.md)；使用条款见 [TERMS.md](TERMS.md)；第三方组件与许可见 [licenses/README.md](licenses/README.md)。

## 已知限制

- 模型可运行性取决于设备 ROM、运行时与模型产物；社区模型的下载、安装或更新成功不代表一定能在当前设备上加载。
- 当前版本模型社区展示 MiniCPM5-1B、MiniCPM5-2B 与 MiniCPM-V-4.7-1B；K0100 设备还会展示 Qwen4-35B-A3B。
- 应用内不提供模型导入按钮；手动导入需要通过 `hdc` 向应用沙箱写入文件，且需要设备具备相应权限。
- API 仅监听本机回环地址，不提供管理接口（不能通过 API 加载或卸载模型），也不是完整的 OpenAI API。
- 支持多个模型同时下载，但同一模型同一时间只允许一个下载/安装任务；下载断点落盘，重启后可续传未完成分片。
- 支持同时加载多个模型，但同一时刻只执行一个装载/卸载操作；同时加载的数量受设备内存与 NPU 资源限制，某个模型加载失败不会影响其它已加载模型。
- 本地服务默认使用 11436 端口；实际地址以「接入应用」页显示为准。
- Markdown 支持标题、列表、引用、粗体、行内代码、围栏代码块与分隔线；表格、斜体、链接和图片不渲染为富文本。
- 设备类型声明包含 `tablet`，当前主要针对 2in1（鸿蒙 PC）优化。
- WorkBuddy 的自定义模型配置格式由其自身实现决定，WorkBuddy 版本变化后可能需要适配。
- 界面无障碍语义仍在完善中，尚未完成完整的键盘与读屏走查。

## 目录结构

```text
examples/app/modelstack/
├── AppScope/                 # bundleName / 版本 / 应用图标 / 名称
├── entry/src/main/
│   ├── cpp/                  # NAPI 桥接、OMC 扫描（引擎源码在构建期同步）
│   ├── ets/
│   │   ├── entryability/     # 窗口行为、后台与关闭拦截
│   │   ├── model/            # 类型、常量、模型策略、思考解析、Markdown 解析等
│   │   ├── service/          # 引擎、HTTP 服务、模型库、下载、社区、WorkBuddy 等
│   │   └── view/             # 模型 / 对话 / 接入 / 设置页面与组件
│   └── resources/            # 图标、颜色、字符串等资源
├── docs/                     # 使用文档
├── licenses/                 # 第三方许可文本
├── packaging/                # 分发包打包脚本与模板
├── patches/                  # 引擎本地补丁
├── scripts/                  # 构建、引擎同步、Host 测试、对比度审计等脚本
├── DEVELOPER.md              # 开发者自验证指南
├── build-profile.json5       # 默认构建配置（不含签名材料）
├── build-profile.local.example.json5  # 本地调试签名配置模板（占位符）
└── README.md
```

## 文档

- [docs/manual-model-import.md](docs/manual-model-import.md)：手动导入模型说明
- [DEVELOPER.md](DEVELOPER.md)：开发者自验证指南（本地调试签名、debug 构建、hdc 安装与常见问题）
- [PRIVACY.md](PRIVACY.md)：隐私说明
- [TERMS.md](TERMS.md)：使用条款
- [licenses/README.md](licenses/README.md)：第三方组件与许可
- [packaging/README.md](packaging/README.md)：分发包打包说明

## 许可与致谢

- 应用内含预编译的 **cann-local-lm** 引擎，遵循 CANN Open Software License Agreement Version 2.0；其 NOTICE 与其他组件许可见 [licenses/](licenses/)。
- OpenHarmony Matrix 社区提供模型目录与模型包；各模型遵循其自身许可。
