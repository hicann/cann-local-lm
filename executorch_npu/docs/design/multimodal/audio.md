# 多模态设计·第二册：音频（audio→text）

> 系列第二册。框架公共约定见 [README](README.md)「框架公共约定」
> C1-C6；架构原则、状态契约与验收框架沿用[单图册](single_image.md)，
> 本文只定义音频增量。适用模型：Gemma4（含音频塔与音频嵌入通路；
> Qwen3.5 当前检查点无音频通路，架构预留）。

## 1. 需要完成的整体功能

### 1.1 功能范围

- **音频问答**：输入一段音频（语音/环境声）与文本 prompt，端侧完成
  音频编码、音频-文本融合预填充与自回归解码，输出文本 token 流；
- **定长窗口交付**：音频经 host 特征提取为固定帧窗（Gemma4：7.5s 窗、
  750 帧 × 128 mel 频带特征），窗口内任意时长（短音频留白，host 计算有效
  token 数）；长音频按多窗切分、同一 method 逐窗调用后特征拼接
  （§2.5 多窗协议）；
- **复用单图基建**：音频特征与图像特征进入**同一个** mm_prefill 契约
  （[K_a, hidden] 特征段 + PLE 附加输入），文本侧产物与 runner 零新增；
- **产物化交付 / 文本零影响**：与单图册同约束。

### 1.2 非目标（本期）

流式音频（增量喂入）；音频+图像混合输入（架构兼容，验收另立）；
说话人/情绪等副语言任务专项优化；音频生成。

### 1.3 质量目标

音频编码手术与编译链路相对 HF eager 参照任务级无损（门禁见 §3）；
语音内容理解类基准上 PTE 与 eager 任务分数差处于噪声带内。

## 2. 具体实现方案

### 2.1 总体架构

三段式骨架（README「框架公共约定」）之上新增第四个 method，其余全部复用：

```text
audio_encode ：mel 特征 → 音频特征 [K_a, hidden]     （无状态，合装同一 PTE）
mm_prefill   ：前文 + 音频特征 + 后文 → 首 token + KV （与单图同一 method，零改动）
mm_decode    ：逐 token 生成                          （与单图同一 method，零改动）
```

音频端到端处理流程（含长音频多窗）：

```mermaid
flowchart LR
    U["音频（任意时长）+文本"] --> W["host<br/>切 7.5s 窗+提 mel"]
    W --> AE
    AE --> CAT["host<br/>特征拼接 + A2/A3 布局校验"]
    CAT --> PF
    PF --> DC
    DC -->|"EOS"| OUT["文本输出"]
    DC -->|"未 EOS"| DC
    PF -. "KV 状态" .-> DC
    class W,CAT host
    subgraph P1["model.pte · 编码"]
        AE["audio_encode ×窗数<br/>音频→特征"]
    end
    subgraph P2["model.pte · 融合与解码"]
        PF["mm_prefill<br/>→ 首 token"]
        DC["mm_decode<br/>逐 token 生成"]
    end
    classDef host fill:#fef9c3,stroke:#ca8a04
    style P1 fill:#dbeafe,stroke:#3b82f6
    style P2 fill:#dbeafe,stroke:#3b82f6
```

*（黄色 = host 步骤；两个蓝框为同一个 model.pte 内的 method——单图三 method + audio_encode）*

### 2.2 host 协议（A1/A2/A3 音频扩展）

A1/A2/A3 角色分工见 README「框架公共约定」；音频增量：

- **A1 特征提取**：波形 → mel 谱（模型自带 feature extractor，固定
  750 帧窗），host 侧完成；输出 `input_features [1,750,128] fp32` +
  有效帧 mask；
- **A2 布局**：host 由**补静音前的真实时长帧数 T_real** 镜像 conv
  下采样率算出有效软 token 数 **K_a = ceil(T_real / 4)**（向上取整，
  与塔内下采样实现一致），生成前缀槽位索引 `slot_indices = arange(K_a)`
  （波形补齐协议下帧 mask 全有效，不承担 K_a 推导，见 §2.5）；
  文本 prompt 中音频占位 token 数必须等于 K_a（校验后切分前后文）；
  分块注意力掩码由 host 按官方 masking 工具构造（定长窗下为常量，可烘
  为图内常量 buffer）；
- **A3 校验**：音频占位数 == K_a == 槽位索引长度，超限确定性拒绝。

### 2.3 手术规范与等价改写（audio_encode）

AOT 合法性原则与三分派见 README K1。音频塔（conv 下采样 → 相对位置编码 → 分块
注意力层 × N → 输出投影 → 音频嵌入投影）做五类改写，全部为等价变换。
根因分四类：①AOT 非法（值→结构）；②算子不支持（编译不过）；③算子
降级错误（编译通过、运行值功能性错误——非精度偏差，须靠等价门禁而非
容差发现）；④接口语义错配（同一代码在不同 dispatch 配置下语义漂移）：

| 编号 | 原实现形态 | 根因 → 解决思路 | 改写（代码位置） | 等价性（交付判定线） |
|---|---|---|---|---|
| SUR-AU-1 | 融合处布尔索引去留白（输出行数=有效数） | **①值→结构（AOT 非法）**：输出行数由数据值决定 → 结构化：索引搬 host，K_a 转动态维 | host 槽位索引 + 图内 gather（K_a 挂索引输入长度，动态维）（audio.py `AudioEncodeWrapper.forward`） | bitwise |
| SUR-AU-2 | unfold 滑窗取块上下文 | **②算子不支持（编译不过）**：unfold 分解为 as_strided，后端无转换器 → 用受支持算子等价表达数据搬运 | pad + 静态 index_select + reshape（定长窗下索引为常量）（audio.py `_extract_block_context_ge`） | bitwise |
| SUR-AU-3 | 分块注意力 5D 批量矩阵乘 | **③算子降级错误**：编译通过但后端降级错误（实测整塔 cosine 0.21，功能性错非精度差）→ 数学不变，换成降级正确的布局 | (B,H,C) 折叠进批维的 3D bmm（元素级/softmax/移位算子保持原形状）（audio.py `_folded_audio_attn_forward`） | **bf16 cosine ≥ 0.9999（交付判定线=整塔门禁 [gate-audio] 脚本阈值，当前交付链为 bf16）**；fp32 bitwise 为 fp32 数值条件下的等价期望（fp32 全链编译未交付，见 §3.2 注） |
| SUR-AU-4 | depthwise 因果 conv1d（groups==channels） | **③算子降级错误**：后端对 groups==channels 降级错误（实测 cosine 0.033）→ 卷积定义展开为乘加，只用降级正确算子 | K 个移位切片乘加（fp32 累加后 cast，全核心算子）（audio.py `_causal_conv1d_shifted`） | bitwise 级（fp32 累加序一致） |
| SUR-AU-5 | 分块注意力掩码：masking_utils 按 `_attn_implementation` 分派构建，注意力消费端为 sdpa bool 语义（`masked_fill(logical_not)`） | **④接口语义错配**：导出配置（eager）下构建出 additive 掩码，bool 语义消费将其**反转**；且 eager/sdpa 两路径的允许位集合本身不同（实测 1221 vs 834 / 2016）→ 图案以官方 sdpa 路径为准，表示统一为 additive（GE 友好） | host 强制 sdpa 接口构建图案 → 转 additive（0=允许，finfo.min=屏蔽）；图内消费改 `attn + mask`（屏蔽位 fp32 softmax 下溢为零权，与官方 masked_fill 逐位等价）（modeling.py `Gemma4AudioAttention.forward`/`Gemma4AudioModel.forward`；audio.py `build_audio_mask`/`_folded_audio_attn_forward`） | 特征 vs **官方 stock 塔** cosine ≥ 0.9998（门禁实测 0.99997902）；端到端翻译语义正确 |

### 2.4 编码与融合契约（音频特有）

- **定长窗编码契约**：输入侧全静态（750 帧窗 + 128 mel），窗口内任意
  时长——短音频留白，host 计算有效 token 数 K_a；音频特征经下采样与
  投影后为普通 `[K_a, hidden]` 段；
- **融合 = 复用单图/多图 scatter 契约**：音频特征对 prefill 而言与图像特征无差别
  （交付态四 method 归一 PTE 走 `Gemma4ScatterPrefillWrapper`：`full_ids` 音频槽填 pad + `pos` + 音频特征，亦兼容单图 concat 的 `image_ids` 形态），
  这是"融合契约模态无关"设计的直接收益——文本侧产物与 runner 零新增。

### 2.5 动态 shape 与容量

- mel 输入侧形状静态（官方 processor 定长窗契约）：
  `input_features [1,750,128]`、帧 mask `[1,750]`——音频长度变化由
  host 定长窗协议吸收：**波形级补静音到整窗**、mask 全有效（常量分块
  掩码按整窗有效构建，§2.3 第 5 行），有效 token 数 K_a=ceil(T_real/4)
  由 host 计算并经前缀 slot_indices 选取真实语音区；定长窗是分块
  掩码/unfold 索引常量化的前提（§2.3）。**精度代价披露**：补静音使塔
  内注意力覆盖尾部静音帧（常量掩码按整窗有效构建），与官方原生长音频
  路径（无补白）存在感知分布偏移，是 CoVoST 绝对 BLEU 低于官方参照的
  因素之一（另有语向口径与重采样实现差异）；PTE-vs-eager 对比不受
  影响（双侧同 bins 同协议）；
- **长音频多窗协议**：超过 7.5s 的音频由 host 切分为多个窗（末窗同样
  补静音到整窗），**同一 audio_encode method 逐窗调用**（输入形状恒定，
  单份产物即可），各窗特征在**进图前**由 host 按窗序拼接为单个
  [ΣK_a, hidden] 张量进 prefill（占位数=ΣK_a）——对 prefill 而言这仍是
  **单段特征输入，走与单图完全相同的契约**；窗数只体现在 host 循环与
  ΣK_a 的数值上，prefill 输入个数与窗数无关（与多图逐图调用后 host
  拼接同构，编译侧零新增）；
- **两个容量上界（勿混用同一符号）**：
  - **K_win = 188**（= ceil(750/4)，由窗口帧数与下采样率推出）：
    audio_encode 的唯一动态维——单窗 K_a 挂 slot_indices 输入长度，
    声明区间 [1, K_win]，输出 [K_a, hidden] 随之动态。**K_a=1 尾窗处置**：
    末窗有效帧 ≤4 时 K_w=1，GE 对 size-1 维做特化（与多图册 ΣK≥2 钳制
    同源），runner 把单槽位以 `[0,0]` 重复喂入 audio_encode、只保留首行
    输出（同值 gather 幂等，数值不变；CoVoST X→en 3619 条含此案例实跑
    验证）；
  - **K_total = 280**（= 2520/9，与单图图像槽共享的 prefill 侧容量）：
    ΣK_a 的区间上界，决定总时长上限（≈ K_total/K_win × 7.5s ≈ 11.2s，
    超出样本剔除并披露）；
- prefill 侧容量预算与单图册同式：S1+K_a+S2 ≤ max_seq_len（K_a 上限
  计入区间和约束）。

### 2.6 产物组织与 runner

**产物清单（PTE 归一，见 README K2）**——音频链与单图链合装进
**同一个 model.pte**（Gemma4 四 method；Qwen3.5 无音频塔则维持三
method），权重进单份内容寻址去重的 model.ptd：

| 内含 method（同一 PTE） | 输入 | 输出 |
|---|---|---|
| audio_encode（**唯一新增 method**，无状态，role=inference） | input_features [1,750,128] fp32 + 帧 mask [1,750] bool + slot_indices [K_a]（动态 K_a∈[1,K_win]，K_win=188，见 §2.5） | 音频特征 [K_a, hidden] |
| mm_prefill（与单图/多图**同一 scatter method**，零新增——`full_ids` 音频槽填 pad、`pos` 指向音频槽位、特征直入 scatter 融合） | `full_ids [1,S]` + `pos [ΣK_a]` + `feats [ΣK_a,hidden]` + `positions [1,S]` + 双掩码（亦兼容单图 concat 形态） | 首 token logits [vocab]；KV 写入注册表 |
| mm_decode（与单图**同一 method**，零改动） | 同单图册 §2.6 | logits |
| —（model.ptd：音频塔权重并入内容寻址 PTD，与文本侧权重去重共享） | — | — |

本节讲**几个 method 怎么配合成一次会话**（KV 状态经设备级注册表在
method 间对接）：

```text
A1 产物（音频特征 [1,750,128] + 帧 mask + slot_indices [K_a]）
→ audio_encode → 音频特征 [K_a, hidden]
A2 布局（full_ids 音频槽填 pad + pos 槽位索引 + 位置/双掩码；或 concat 形态 image_ids）
→ mm_prefill → 首 token（host 取 logits argmax）
→ mm_decode 循环至 EOS（每步喂上一步 token）
```

runner 增量：replay 模式（spec 驱动多模块
重放）覆盖验收与调试；batch 模式 manifest 扩展音频 bins 字段
（features / frame mask / slot indices）。

## 3. 验收方法

### 3.1 数值门禁

| 门禁 | 内容 | 通过线 |
|---|---|---|
| G0a 手术等价（本仓参照） | 手术 wrapper（五类改写齐上）vs 本仓原始音频塔 forward + 原融合路径（真实权重、目标设备、`mm_pt2.py` 门禁 `seed(7)` 合成定长窗高斯输入）；门禁脚本 `[gate-audio]` | bitwise 一致（折叠注意力允许 fp32 bitwise / bf16 cosine ≥ 0.9999） |
| G0b 手术等价（官方参照） | 手术 wrapper vs **官方 transformers 音频塔**（stock `Gemma4AudioModel`+`Gemma4MultimodalEmbedder`，独立参照——G0a 是自洽对比，无法发现④类接口语义错配，见 §2.3 第 5 行）；门禁脚本 `[gate-audio-stock]` | cosine ≥ 0.9998（`mm_pt2.py` 门禁 `seed(7)` 合成高斯噪声输入实测 **0.99997902**；各探针实测值与输入条件见下方注） |
| G1 文本与单图零影响 | 文本/单图既有产物哈希与评测回归 | 逐字节一致；分数不回退 |
| G2 融合等价 | 音频特征进 prefill 的 scatter / concat 路径 vs 原 masked_scatter 路径 | bitwise 一致 |
| G3 产物数值 | audio_encode PTE vs eager bins；prefill/decode 重放 | 每段 cosine ≥ 0.99、无非法值（脚本判定）；argmax 一致为记录项（C5 噪声带口径，历次实测均一致） |
| G4 端到端 | 真实语音样本 demo 生成（带参照文本的真实语音，非合成音） | 语义正确（转写/翻译对照参照文本人工评审）；PTE 与 eager greedy token 流一致或差异在噪声带 |
| G5 评测对齐 | **主验收基准：CoVoST**（Gemma4 官方音频基准，语音翻译，BLEU），PTE vs eager 同题同协议（生成协议 max_steps=48，EOS 按官方集合） | README K3 BLEU 类判据：宏平均差 ≤ 0.5 分且各语向差 ≤ 少数分（实测：en→de -0.14；21 语向宏平均 -0.08，仅 1 语向 \|Δ\|≥1.0） |

G0b 实测值注：三个数值对应不同输入与配置，均过阈——`mm_pt2.py` 门禁合成输入（`seed(7)` 高斯噪声）
0.99997902；真实 3s 220Hz 正弦探针（SUR-AU-5 修复后、仓内 RMSNorm）
0.99983，同探针修复前 0.928（根因定位依据）；真实 CoVoST clip 探针
（RMSNorm monkeypatch 为 stock fp32）0.99999821。

评测数据集说明（官方参照值、规模约定、FLEURS 扩展参照）见 README
「关键变更」K3；语音片段超出 7.5s 窗的部分按 §2.5 多窗协议切分
拼接。

注：合成音频（正弦/扫频）仅用于链路联调与门禁 G0-G3；语义类验收
（G4/G5）必须使用真实语音数据。

### 3.2 性能与资源

> fp32 适用范围注：§2.3 等价性列中的"fp32 bitwise"是 fp32 数值条件下的
> 等价期望；当前交付链为 bf16。fp32 全链编译未交付——Qwen 文本侧融合
> GDN kernel 仅支持 bf16，Gemma 文本 method fp32 编译超 70.3G cgroup
> 上限（仅 audio_encode 小方法完成过 fp32 拆分编译验证）。交付判定线
> 一律以 bf16 行为准。

- audio_encode 延迟基线（定长窗，P99）；端到端首 token 延迟 =
  特征提取(host) + audio_encode + prefill；
- 音频塔权重体量小（~305M 参数，bf16 档案 ~0.6G），归一合编内存增量
  可忽略；但**归一合编（四 method）须独占编译机**——触发 59.8GB 实测
  峰值的正是含 audio_encode 的 Gemma4 四 method 产物，对 70.3GB cgroup
  仅 ~10GB 余量，与其他编译/大批量 eager 任务并发即越限（峰值、余量
  与 2026-11-30 并发越限实证见单图册 §3.2）；
- 音频特征进 prefill 不新增文本侧显存/状态开销。

### 3.3 工程验收

- lint/format 全绿；文档双语齐套；
- 全链命令可复现：特征提取 → 导出 → 门禁 → 编译 → replay → batch；
- 评测配套——脚本随仓库交付于 `examples/common/mm_eval/`，
  数据集来源/脚本清单/一键驱动见其 README：音频数据集准备脚本（波形 → bins + manifest + meta；波形级
  静音补齐、ΣK_a≤280 容量剔除）、eager 参照脚本、BLEU 计分（自实现
  13a 分词 + `--sacrebleu` 官方分词双口径，分语向 + 宏平均；X→en 宏平均
  验收值须用 `--sacrebleu`，对应 pin 版本 2.6.0）。ASR（FLEURS/WER）为
  扩展参照，本期未交付计分器。
