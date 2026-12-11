# 多模态设计文档

image→text / audio→text / 多图与视频能力的方案设计，共三册（共享同一套
架构原则与验收框架，逐册增量定义）：

| 册 | 文档 | 范围 |
|---|---|---|
| 一 | [single_image.md](single_image.md) | 单图：双画布路线、单图手术规范、融合与模型特有契约、产物清单、G0-G6 验收 |
| 二 | [audio.md](audio.md) | 音频：audio_encode 第四 method、定长窗 host 协议、五类等价改写（含④接口语义错配）、复用单图 prefill/decode |
| 三 | [multi_image_video.md](multi_image_video.md) | 多图与视频：N 段 packed 视觉、块对角掩码、scatter 动态 N 融合、视频归约为多图、N=1 退化兼容门禁 |

每册统一按三块组织：**需要完成的整体功能 / 具体实现方案 / 验收方法**，
且 §2 采用同一骨架：**2.1 总体架构 → 2.2 host 协议（本模态扩展）→
2.3 手术规范与等价改写 → 2.4 编码与融合契约 → 2.5 动态 shape 与容量
→ 2.6 产物组织与 runner**。框架级公共约定集中在本 README，多模态相对
文本链的关键变更见「关键变更」（K1-K3）；各册只写本模态增量。文本
链路既有设计见上级目录 `../qwen3_5_export_design.md`、
`../gemma4_e2b_it_export_design.md`。

## 框架公共约定（三册共用，C1-C6）

### C1 三段式分解与会话循环

推理分解为多个可独立编译的 method（物理上按链归一合装进单个 PTE，
交付拓扑见 K2），三册共用同一骨架：

| method 角色 | 职责 | 状态角色 |
|---|---|---|
| encode 族（vision_encode / audio_encode） | 模态输入 → 特征 [K, hidden] | 无状态 |
| `mm_prefill` | 文本段+特征段一次读完 → 首 token + KV | 状态 reset owner |
| `mm_decode` | 逐 token 生成 | 状态消费方 |

四层分工：

```text
┌ host 协议层 ─ A1 特征提取 / A2 序列布局与元数据 / A3 一致性校验
├ 导出层 ────── 模型适配 wrapper + 手术改造 → EP/PT2（fake-tensor 追踪，可在 CPU）
├ 编译层 ────── GE 离线编译 → PTE + 权重 PTD（内容寻址去重）
└ 运行时层 ──── C++ runner：状态 namespace 绑定、会话循环、评测批处理
```

会话循环模板（runner 编排；各册 §2.6 有本模态的具体数据流）：

```text
A1 产物 → encode（vision/audio）→ 特征 [K,hidden]
A2 布局 → mm_prefill → 首 token（host 取 logits argmax）
        → mm_decode 循环至 EOS（每步喂上一步 token）
```

### C2 A1/A2/A3 host 协议角色

- **A1 特征提取**：模态输入 → 编码器输入张量（像素/mel）+ 结构元数据
  （网格/窗口），全部 host 侧确定性计算；
- **A2 序列布局与元数据**：文本段切分、占位槽编织、位置/掩码构造——
  一切"值决定结构"的计算都在此层完成，以定长/动态维张量交付图内；
- **A3 一致性校验**：执行前校验数量/容量约束（占位数==特征行数、
  ΣS+K ≤ max_seq_len 等），不符确定性拒绝。

### C3 runner 四模式

| 模式 | 用途 |
|---|---|
| validate | 逐段比对产物输出 vs eager 参照 bins（G3/G4 门禁执行器） |
| demo | 单样本端到端会话（G5 人工评审用） |
| batch | 清单（manifest）驱动批量评测，逐样本输出 token 流（G6 用） |
| replay | spec 文件驱动的任意 method 序列重放（回归调试用）；模型专属子命令（gemma4/gemma4demo/gemma4batch/vdyn 等）见各模型 README |

### C4 AOT 手术纪律

三分派（烘常量/动态维/张量化-host 化）见 K1；此外：**等价门禁必须含
独立参照**——手术 vs 本仓原始实现的自洽对比无法发现接口语义错配类
错误（音频册 §2.3 第 5 行教训），涉及官方实现有分派语义的手术，门禁
须同时对照官方（stock transformers）实现。

### C5 噪声带

编译产物与 eager 参照存在 bf16 归约序级别的末位数值差（实测双路径
logit 绝对差 0.1~0.9），greedy 解码在 top1/top2 差小于噪声带时发生
平局翻转，且自回归逐 token 放大——**token 级一致率随生成长度下降
（实测 78%~99.5%），是噪声属性而非功能错误**；任务级总分差双向对称
抵消后处于千分位~百分位量级（见 K3 判据）。一致率随报告披露、不设
门槛；判定以任务级总分差 + 数值门禁为准（门禁脚本判定 cosine/bitwise
与非法值检查，argmax 一致为记录项——历次实测均一致）。

### C6 验收模板

- 门禁结构：各册 §3.1 门禁表，**编号按册自洽**（各册门禁集合不同，
  同编号跨册不同义），语义映射如下：

| 语义 | 单图册 | 音频册 | 多图册 |
|---|---|---|---|
| 手术等价 | G0 | G0a（本仓参照）/ G0b（官方参照） | G0（N 段） |
| 零影响 | G1 | G1 | G1 |
| 融合等价 | G2 | G2 | G0'（eager）/ G2（编译产物） |
| 状态交接 | G3 | —（prefill/decode 与单图同一 method，由单图册 G3 与本册 G1 覆盖） | —（同左） |
| 产物数值 | G4 | G3 | G4 |
| 端到端 | G5 | G4 | G5 |
| 评测对齐 | G6 | G5 | G6 |
| 视频位置等价 | — | — | G3 |

- 基准验收五步：备数据（parquet → bins+manifest+meta，确定性脚本）→
  出产物（导出+编译+门禁）→ 跑 eager 参照 → 跑产物（同 bins 同清单）→
  计分对比（同一计分脚本 --compare）；
- **协议要素必须随验收报告记录**：生成长度上限（max_steps）、停止
  条件（EOS 集合）、prompt 模板、图像/音频/视频预处理参数、计分器
  口径、**确定性子集选取规则**——"同题同协议"的成立前提。

## 关键变更（多模态相对文本链）

### K1 值→结构问题与改写原则

**问题**：AOT 编译要求导出图的形状与控制流在编译期定死，而 HF eager
模型里大量存在"张量内容（内存里的值）决定形状/控制流"的写法——布尔
掩码索引（输出行数=true 元素个数）、nonzero、.item() 进 Python 分支、
循环次数由数据值决定等。这类写法要么无法导出，要么导出的图只对追踪时
的那一个输入合法。

**概念上的处理**（三分派；各模态的具体手术见各册 §2.3 手术规范）：

| 分派 | 适用 | 处理 |
|---|---|---|
| 烘成常量 | 运行时永不变的值（config 常量、架构参数） | 导出时直接固化进图 |
| 动态维 | 运行时变、但身份是"形状"的大小（patch 数 P、特征数 K/K_a、序列长 S） | 声明为有界动态维，实际大小由张量描述符携带，图只编一次 |
| 张量化 / host 化 | 值要参与计算或决定结构 | 值要参与计算 → 转成张量输入（网格元数据、image_ids）；值要决定结构 → 结构计算搬到 host（eager 合法），把结果以合法形态喂图（定长数组、索引张量、预构造掩码） |

### K2 PTE 内容变化

**设计要求：PTE 归一**——每条链的全部 method 合装进单个 model.pte，
权重进单份内容寻址去重的 model.ptd（文本链同样是单个 model.pte）。

| 链 | PTE 内容 | 相对文本链的变化 |
|---|---|---|
| 单图 | vision_encode / mm_prefill / mm_decode 三 method | **新增 vision_encode method**（视觉塔前端：像素→特征 [K,hidden]，独立权重的整个新网络）；mm_prefill 是文本 prefill 的输入推广（纯 ids → ids 段+特征段拼接）；mm_decode 零改动 |
| 音频 | 单图三 method + audio_encode（四 method；Qwen3.5 无音频塔则维持三 method） | prefill/decode 与单图**同一 method 定义**（四 method 归一 PTE 的 mm_prefill 为 scatter 契约：`full_ids` 音频槽填 pad + `pos` + 音频特征，亦兼容单图 concat 形态） |
| 多图/视频 | vision_encode packed 版 / mm_prefill scatter 融合版 / mm_decode | packed 视觉 method 输入签名含像素 + 预计算元数据 + 定长 `cu_seqlens` + 块对角掩码（共 6 输入，**`grid_thw` 仅在 host 侧预计算，不作为运行期图输入**）；prefill 融合为 scatter（full_ids+pos+feats，**输入个数与 N 无关——动态 N，单份产物覆盖全部 N≤N_max**） |

**交付拓扑（实测验收所用）**——"每链单 PTE"按链成立，跨链并存四份
产物（含 Gemma4 `MAX_SEQ_LEN=4096` 多图/视频档）；prefill 的**正式契约为 scatter 动态 N**（单图 concat 三槽形态是
其 N=1 特例，两者 bitwise 等价，见第三册 G0'）：

| 产物 | 模型 | 内含 method | 服务链 |
|---|---|---|---|
| gemma 归一 PTE (2048) | Gemma4-E2B | vision_encode + audio_encode + mm_prefill(scatter) + mm_decode | 单图 + 音频 |
| gemma 归一 PTE (4096) | Gemma4-E2B | vision_encode + mm_prefill(scatter, `--scatter-n-max 8`) + mm_decode | 多图 + 视频 |
| qwen 单图 PTE | Qwen3.5-0.8B | vision_encode(动态视觉) + mm_prefill(concat，已交付基线) + mm_decode | 单图 |
| qwen 多图 PTE | Qwen3.5-0.8B | vision_encode(packed) + mm_prefill(scatter) + mm_decode | 多图 + 视频 |

跨 PTE 协作：内存受限主机使用 `--split`/`--only` 拆分为多份 PTE 时，`mm_prefill` 与 `mm_decode` 分属不同 PTE 文件（`vision_encode`/`audio_encode` 本身无状态），KV 状态经 **(device_id, state_namespace) 设备级注册表**在 PTE 之间自动衔接（同一 namespace 即同一会话状态域；拆分形态与归一形态共用该机制）。

### K3 验收数据集汇总（对齐官方模型卡）

每模态一个主验收基准，均取自官方模型卡评测套件且为方案（适配完成后）
实际可跑的基准：

| 模态 | 主验收基准 | 官方归属（参照值） | 规模与容量要求 |
|---|---|---|---|
| 单图 | OCRBench（严协议子串匹配总分） | Qwen 官方（0.8B: 74.5 非思考 / 79.1 思考） | 全量 1000 题 |
| 多图 | MMMU 多图题子集 | Qwen 官方（0.8B: 49.0 非思考 / 47.4 思考）；Gemma4 卡仅公布 MMMU Pro 44.2%（不同基准，不作参照） | Qwen ≥100 题（158 题子集）；Gemma4 validation 全部多图 43 题（官方内联布局）；交付容量 N_max=8（cu_seqlens 定长 9 项），覆盖 schema 需求（image_1…image_7，≥7） |
| 音频 | CoVoST（语音翻译，BLEU） | Gemma4 官方（E2B: 33.47） | ≥200 条真实语音（超 7.5s 窗的片段走多窗切分拼接） |
| 视频 | MVBench（短视频选择题） | Qwen 官方（0.8B: 55.8） | Qwen 固定子集 ≥100 条；Gemma4 19 任务 × 10 题 = 180 条、8 帧/题；交付容量 N_max=8（16 帧均匀抽帧=8 段正好用满）；官方 fps 动态抽帧超 8 段部分暂不支持（超限样本剔除披露）；N_max≥16 为演进方向（需重编译），N_max×每段 patch ≤ P_max（448² 帧 → ≤20）为资源分析上界、非交付门禁 |

官方参照值列名说明：Qwen 卡双值为 非思考/思考 两列——我方 greedy
非思考解码对应**非思考列**；**官方值仅作 sanity 参照、不是门槛**
（官方评测 harness 的生成预算、shot 数、答案提取实现不完全公开）。
**子集抽样规则完全确定性脚本化（前缀/分层确定性选取，无随机采样）**（MMMU 158 题子集、MVBench 子集
可复现的前提，属"同题同协议"的组成部分）。

统一口径：PTE vs eager **同题同协议**（协议要素记录要求见 C6）。
**验收判据（从 C5 噪声模型推导）**：设 n 题、答案级一致率 a，不一致
题数 d=n(1−a)；C5 的对称平局翻转模型下每题独立等概率向任一侧翻转，
总分差 Δ 的随机波动 σ=√d=√(n(1−a))。判据：

- **计数类基准：|Δ| ≤ 2σ**（σ=√(n(1−a))，随样本量与一致率自适应）；
- **BLEU 类（CoVoST）：宏平均差 ≤ 0.5 分且各语向差 ≤ 少数分**
  （连续分数不适用题数 σ 模型）；
- 各类目差 ≤ 少数题（分）；token 级一致率随报告披露、不设门槛（C5）。

实测核证（全部 ≤2σ / 门内）：

| 基准 | n | 一致率 a | σ=√(n(1−a)) | 观测 Δ | Δ/σ |
|---|---|---|---|---|---|
| OCRBench Gemma | 1000 | 82.8% | 13.1 | +6 | 0.46 |
| OCRBench Qwen | 1000 | 88.4% | 10.8 | +6 | 0.56 |
| MMMU 多图子集@32 步（图像前置布局） | 158 | 98.7% | 1.4 | −2 | 1.40 |
| MMMU 全量@512 步（图像前置布局） | 900 | 89.4% | 9.8 | −9 | 0.92 |
| MMMU 全量@2048 步（内联布局，官方对齐协议） | 900 | 85.7% | 11.3 | +3 | 0.26 |
| MVBench fga | 200 | 99.5% | 1.0 | +1 | 1.00 |
| MVBench 全量 | 3780 | 98.0% | 8.7 | +2 | 0.23 |
| MMMU 多图 Gemma（内联布局，64 步） | 43 | 100.0% | 0 | 0 | 0 |
| MVBench Gemma 19 任务 × 10（8 帧） | 180 | 93.3% | 3.5 | −2 | 0.58 |
| CoVoST en→de / X→en | 293 / 3619 | 84.3% / 80.0% | —（BLEU 类） | −0.14 / −0.08 | 门内 |

（历史说明：早期文档曾写"总分差 ≤1‰ 量级"，字面绝对阈值下仅 MVBench
全量在门内，已废弃并以上述 2σ 判据取代。）

**各基准生成协议（max_steps / 停止条件）**：OCRBench 32 步（验收）、
128 步（官方对齐复跑，Qwen PTE 746 vs 官方 745）；CoVoST 48 步；
MMMU 32 步（多图子集验收）、64/512 步（全量两轮）、2048 步（官方对齐，内联布局）；
MVBench 32 步（单任务）、64 步（全量）；EOS 按各模型官方集合。
**已披露的类目级现象**：OCRBench Formula Recognition (HMER) 类目两
模型 eager/PTE 均为 0/100——模型输出为冗长文本而非裸公式，严协议
子串匹配双侧同样失败，不影响 Δ 判据；生成长度不足会压低绝对分
（截断率随 max_steps 下降：Qwen OCRBench 32 步 33.8% → 128 步 10.5%），
绝对分对比官方时须对齐生成长度。

扩展参照（不作门禁，按需跑）：MMMU Pro / OmniDocBench 1.5 /
MATH-Vision / MedXpertQA-MM（Qwen 与 Gemma4 卡均公布）、RealWorldQA / MMBench /
AI2D（Qwen 视觉）、FLEURS（Gemma4 音频，E2B 官方值 WER 0.09，越低越好）、
VideoMMMU / MLVU（Qwen 视频）；LVBench（长视频）受帧预算与解码时长
约束暂不纳入；Gemma4 视频基准官方未列，以 MVBench 固定子集验收。各册 §3.1
门禁表引用本汇总。
