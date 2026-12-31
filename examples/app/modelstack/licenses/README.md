# 第三方组件与许可

infiniLLM推理器应用本体不包含模型权重。应用通过 OpenHarmony Matrix 社区下载模型安装包，
各模型遵循其自身许可协议，请在使用前阅读对应模型页的许可说明。

本目录收录随应用/HAP 分发或构建时使用的第三方组件许可文本。

| 组件 | 许可 | 本目录文件 | 说明 |
|------|------|------------|------|
| cann-local-lm 引擎（预编译 `libcann_lm_engine.so`） | CANN Open Software License Agreement Version 2.0 | `cann-local-lm/LICENSE`、`cann-local-lm/CANN-2.0.txt` | 引擎及其依赖的完整致谢见 `cann-local-lm/NOTICE`；该 NOTICE 中列出的 HuggingFace Transformers、torchair、torch_npu 等开源组件许可文本见 `cann-local-lm/LICENSES/` 对应文件（Apache-2.0、BSD-3-Clause、MIT） |
| nlohmann/json | MIT | `nlohmann-json/LICENSE.MIT` | 用于本地引擎桥接的 JSON 读写 |
| libc++（`libc++_shared.so`） | Apache-2.0 with LLVM Exception | `libcxx/LICENSE-APACHE-2.0.txt` | 来自 OpenHarmony/LLVM 工具链的运行库 |
| CMake 辅助模块 | BSD-3-Clause | `cann-local-lm/BSD-3-Clause.txt` | 构建期使用，来自上游 `cmake/third_party/modules` |
| OpenHarmony Matrix 社区模型包 | 各模型自身许可 | — | 不在本仓库内分发；应用安装时仅做下载、解压和本地运行，不修改模型文件 |
| WorkBuddy 应用图标（`../../../../docs/assets/modelstack/ic_workbuddy.png`） | 第三方商标/标识资产，非开源许可 | 本文件下方说明 | 仅用于「接入应用」页标识可接入的 WorkBuddy，不用于应用自身品牌或宣传；其权利归腾讯公司及其关联公司所有，不属于本项目开源许可范围 |

**WorkBuddy 图标说明**：`ic_workbuddy.png` 为 WorkBuddy 应用图标，512×512，SHA-256
`70d723bbd5ae58557c40d652f3bc8e7cec83d855e581bd2706513af76ceec7b1`。该图标仅用于在「接入应用」页标识可接入的第三方应用 WorkBuddy，不用于infiniLLM推理器自身品牌或宣传；其名称与图标归腾讯公司及其关联公司所有，不属于本项目开源许可范围。如权利方要求或后续分发场景不适用，应移除该图标并改用文字或中性连接标识。infiniLLM推理器与腾讯/WorkBuddy 无隶属、合作或背书关系。

`cann-local-lm/NOTICE` 是引擎仓库附带的第三方致谢原文；`cann-local-lm/LICENSES/` 中的
`Apache-2.0.txt`、`BSD-3-Clause.txt`、`MIT.txt` 为其中引用许可的完整文本。应用内的
「设置 → 开源许可与模型来源」展示的是概要，具体权利义务以本目录中的完整文本为准。

OpenHarmony、HarmonyOS 及 WorkBuddy 等第三方名称与商标归其各自权利人所有。infiniLLM推理器与这些
项目没有隶属或背书关系；「接入 WorkBuddy」仅表示按用户主动操作写入本机 WorkBuddy 的自定义
模型配置，不修改 WorkBuddy 程序文件。图标边界见上方 WorkBuddy 图标说明。
