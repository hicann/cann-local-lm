# 分发包打包说明

本目录保存「infiniLLM推理器」分发包的打包脚本与静态源文件。生成物（安装包目录与 zip）默认输出到项目根下的 `dist/`，属于构建产物，不要提交到版本库（`/dist/` 已在 `.gitignore` 中）。

> 本目录的 `packaging/package.sh` 打包的是 HAP 分发包，不生成或修改 `.app`。对外分发 PC 本地安装包 `.app` 时，release 构建模式必须启用 `packOptions.installerMode`（仓库 [build-profile.json5](../build-profile.json5) 已启用）；安装端需要鸿蒙 PC 系统 **7.0.0.130SP7 及以上**、应用市场 **7.10.1.300 及以上**，并允许非应用市场的应用（`hdc` 不支持 `.app`）。详见 [README.md](../README.md) 的「构建」与「安装与启动」。

## 一键打包

前提：已有可用的本机签名配置（`build-profile.local.json5` 已放置签名材料）并成功构建出 signed HAP。

在工程根（`examples/app/modelstack`）执行：

```sh
sh scripts/build.sh                 # 完整构建（引擎 + HAP；仅改 ArkTS 时用 --arkts-only）
sh packaging/package.sh             # 输出到 dist/infiniLLM推理器-安装包/ 与同名 .zip

# 直接更新桌面上的安装包（覆盖同名目录与 zip）
sh packaging/package.sh "$HOME/Desktop"
```

可选环境变量 / 参数：

| 项 | 说明 |
|---|---|
| `HAP=/path/to/entry-default-signed.hap sh packaging/package.sh [输出父目录]` | 指定其它已签名 HAP（默认取 `entry/build/default/outputs/default/entry-default-signed.hap`） |
| `HAP_SIGN_TOOL=/path/to/hap-sign-tool sh packaging/package.sh ...` | 指定 SDK 的 `hap-sign-tool`（默认自动在常见 SDK 路径查找） |
| 第一个参数 | 输出父目录；默认 `<工程根>/dist`。脚本会创建/覆盖 `<父目录>/infiniLLM推理器-安装包/` 和同名 `.zip` |

脚本按顺序完成：

1. 检查 HAP 存在（拒绝文件名含 `unsigned` 的包）；
2. 用 `hap-sign-tool verify-app` 校验 HAP 签名，再用 `verify-profile` 解析 profile
   （签名类型、device-ids、有效期）；工具存在但校验失败会中止打包；找不到工具时打印警告并继续；
3. 从 `AppScope/app.json5` 读取 `versionName` / `versionCode`，从 HAP 取大小、SHA-256 和构建时间；
4. 用 `README.template.md` 渲染 `README.md`（替换 `@@...@@` 占位符）；
5. 复制 HAP、`install.sh`、`install.bat`（自动转成 CRLF）、`docs/manual-model-import.md`，并复制 `PRIVACY.md`、`TERMS.md`、`licenses/`（`licenses/README.md` 作为 `文档/第三方组件与许可.md`），生成 `SHA256SUMS.txt`；
6. 生成同名 zip 并打印产物路径。

## 目录内容

| 文件 | 作用 |
|---|---|
| `package.sh` | 打包脚本 |
| `README.template.md` | 分发包 `README.md` 模板，占位符：`@@VERSION@@`、`@@HAP_SIZE_BYTES@@`、`@@HAP_SHA256@@`、`@@BUILD_TIME@@`、`@@SIGN_TYPE@@`、`@@SIGN_VALID_UNTIL@@`、`@@SIGN_DEVICE_IDS@@` |
| `install.sh` | 分发包中的一键安装脚本（源文件） |
| `install.bat` | Windows 一键安装脚本（源文件；打包时转 CRLF） |
| `../docs/manual-model-import.md` | 分发包中 `手动导入模型说明.md` 的源文件 |
| `../PRIVACY.md`、`../TERMS.md` | 分发包 `文档/隐私说明.md`、`文档/使用条款.md` 的源文件 |
| `../licenses/` | 分发包 `licenses/` 的源文件；其中 `README.md` 另作为 `文档/第三方组件与许可.md` |

## 更新代码后的打包流程

```sh
cd examples/app/modelstack
sh scripts/build.sh                             # 更新 HAP（仅改 ArkTS 可用 --arkts-only）
sh packaging/package.sh "$HOME/Desktop"         # 更新桌面安装包（目录 + zip）
sh packaging/package.sh                         # 或生成 dist/ 下的安装包
```

需要修改分发包文案时改 `README.template.md`；需要修改安装脚本时改本目录的 `install.sh` / `install.bat`；
手动导入说明的源文件在 `docs/manual-model-import.md`。

## 依赖

- `sh`、`sed`、`grep`、`awk`、`zip`、`sha256sum`（macOS 无 `sha256sum` 时用 `shasum`/`openssl` 回退）；
- 可选：SDK 内的 `hap-sign-tool`（签名校验与 profile 解析；找不到时 `README.md` 的签名信息会留给人工填写）。
- 打包不需要设备连接，也不需要 `hdc`。

## 注意

- 打包只使用已有的 signed HAP，不会自动重新构建；改了源码请先构建再打包（见上）。
- 发布前请使用正式发布证书配置签名，并确认应用市场合规要求。
- 目标输出目录会**覆盖**同名 `infiniLLM推理器-安装包/` 目录与 zip；升级/回滚前请按需备份。
