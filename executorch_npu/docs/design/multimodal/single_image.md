# 多模态设计·第一册：单图（image→text）

> 多模态系列设计共三册：单图（本文）、[音频](audio.md)、
> [多图与视频](multi_image_video.md)。框架公共约定（三段式分解与
> 会话循环 / A1-A2-A3 host 协议 / runner 模式 / AOT 手术纪律 / 噪声带 /
> 验收模板）见 [README](README.md)「框架公共约定」C1-C6，三册共享；
> 后两册在本文基础上做增量定义。文本链路既有设计见
> `../qwen3_5_export_design.md` 与 `../gemma4_e2b_it_export_design.md`。

## 1. 需要完成的整体功能

### 1.1 功能范围

- **单图问答**：输入一张图片与文本 prompt，端侧完成视觉编码、图文融合
  预填充与自回归解码，输出文本 token 流（支持 EOS 与步数上限停止）；
- **覆盖模型**：Qwen3.5（动态块数路线）与 Gemma4（保比例原生画布、
  动态 K 路线），架构模型无关，新模型以适配层接入；
- **产物化交付**：能力全部落在编译产物（PTE/PTD）与 C++ runner 中，
  部署端无 Python、无训练框架依赖；
- **文本链路零影响（硬约束）**：既有纯文本导出入口、产物字节、运行协议
  完全不变，多模态为独立新增产物。

### 1.2 非目标（本期）

多图、视频、音频（见系列第二、三册）；权重量化；多模态连续批处理
调度；训练与微调。

### 1.3 质量目标

编译链路相对 HF eager 参照**任务级无损**：数值门禁逐级量化（§3），
公开基准上 PTE 与 eager 的任务分数差处于贪心翻转噪声带内（噪声带即
bf16 归约序变化产生的末位舍入级差异，cosine ≥ 0.9999 量级）。

## 2. 具体实现方案

### 2.1 总体架构

三段式分解、四层分工与会话循环模板见 README「框架公共约定」；单图链的 method
实例化：

| method | 职责 | 状态角色 |
|---|---|---|
| `vision_encode` | 像素张量 → 图像特征 [K, hidden] | 无状态 |
| `mm_prefill` | 前文+图像特征+后文一次读完 → 首 token + KV | 状态 reset owner |
| `mm_decode` | 逐 token 生成 | 状态消费方 |

**与文本链（prefill/decode 两段）相比多了什么**：多出的是一整个视觉
前端网络（vision tower——独立权重、独立几十层计算，把像素变成 LLM
嵌入空间的特征 [K,hidden]），即 vision_encode；mm_prefill 是文本
prefill 的输入推广（纯 ids → ids 段+特征段拼接）；mm_decode 零改动。
vision_encode 独立成 method 的理由：①调用频次不同（按图调用——
多图/视频调 N 次而 prefill 一次、多轮会话图只编码一次特征复用）；
②动态维体系不同（P/K vs S，分开各自声明区间与容量预算）；③两段
之间是 host 校验（A3）的自然边界；④扩展性——新模态=新增 encode
method（音频册 audio_encode 即第四个），prefill/decode 不动；⑤编译
资源——合编内存经仓内优化控制在编译机预算内。注意 method
独立是逻辑必然；物理上全部 method **归一合装进单个 PTE**
（§2.6，设计要求）。

单图端到端处理流程：

```mermaid
flowchart LR
    U["图片+文本"] --> A1["host A1<br/>图像预处理"]
    A1 --> VE
    VE --> A2["host A2/A3<br/>布局+校验"]
    A2 --> PF
    PF --> DC
    DC -->|"EOS"| OUT["文本输出"]
    DC -->|"未 EOS"| DC
    PF -. "KV 状态" .-> DC
    class A1,A2 host
    subgraph P1["model.pte · 编码"]
        VE["vision_encode<br/>图像→特征"]
    end
    subgraph P2["model.pte · 融合与解码"]
        PF["mm_prefill<br/>→ 首 token"]
        DC["mm_decode<br/>逐 token 生成"]
    end
    classDef host fill:#fef9c3,stroke:#ca8a04
    style P1 fill:#dbeafe,stroke:#3b82f6
    style P2 fill:#dbeafe,stroke:#3b82f6
```

*（黄色 = host 步骤；两个蓝框为同一个 model.pte 内的 method，按调用阶段分示）*

### 2.2 host 协议（A1/A2/A3 单图扩展）

A1/A2/A3 角色分工见 README「框架公共约定」；单图增量按模型分列：

| 阶段 | Qwen3.5（动态切块路线） | Gemma4（定长画布路线） |
|---|---|---|
| A1 图像预处理 | 训练同款 smart_resize、动态切块 → packed 像素 [P,C] + grid_thw [1,3] | 保比例缩放 + 尾部留白 → 定长画布 [1,2520,768] + 画布位置 + slot_indices [K]（K=有效块数/归并比） |
| A2 位置 | M-RoPE 三维 [3,1,S]（get_rope_index 同款算法） | 一维顺序 [S] |
| A2 掩码 | 单因果掩码 | 双掩码（滑窗 + 全量） |
| A2 附加元数据 | — | image_ids [K]（pad 编号；concat 形态由 host 传入，图内据此拼接 `full_ids` 后计算 `per_layer_inputs`） |

两模型通用：A2 按占位块切分前/后文文本段并做容量检查；A3 校验
图像 token 数 == 特征行数 == 占位块长、ΣS+K ≤ max_seq_len，超限/
不符确定性拒绝。

### 2.3 手术规范与等价改写

AOT 合法性原则（shape/值两合法通道、值→结构唯一非法形态、三分派）
见 README K1。单图手术点全部属**①值→结构（AOT 非法）**类（单图链
未遇到算子不支持/降级错误类，那两类见音频册与多图册 §2.3）：

| 编号 | 原实现形态 | 根因 → 解决思路 | 改写（代码位置） | 等价性 |
|---|---|---|---|---|
| SUR-SI-1 | 视觉注意力逐图切分/循环 | **①值→结构**：循环次数与切片边界由 cu_seqlens 值决定；单图协议下恒为一段 → 退化为整段等价计算，免去图内切分 | 实例级类替换为整段注意力（qwen3_5/export/vision.py 动态视觉 wrapper） | bitwise |
| SUR-SI-2 | masked_scatter 融合 + 数量断言 | **①值→结构**：断言是图内控制流、scatter 依掩码值定位 → 融合改拼接、校验外移 host | LLaVA 式三输入 concat（E4），一致性校验外移 A3（两模型 export/mm.py prefill wrapper） | bitwise（以原融合路径为参照） |
| SUR-SI-3 | 网格结构决定插值索引/权重、块坐标（Qwen） | **①值→结构**：网格尺寸 (h,w) 决定插值张量形状 → 结构信息张量化，网格进值 | host 按 smart_resize 预计算注入，网格结构编码进元数据张量的值（路线 A；host 侧 `qwen3_5/export/vision.py` `precompute_grid_metadata`；消费端 qwen3_5/export/vision.py `DynamicVisionEncoderWrapper`，SUR-SI-1 同址） | bitwise |
| SUR-SI-4 | Gemma 去留白（布尔索引） | **①值→结构**：输出行数 = 有效块数（由画布内容决定）→ 结构化：行数改由输入长度承载 | host 槽位索引 + 图内 gather，K 挂索引输入长度转动态维（路线 B；gemma4/export/vision.py） | bitwise |
| SUR-SI-5 | Gemma "从嵌入反推图像编号" | **①值→结构 + 内存放大**：nonzero 输出行数由值决定，且全词表比较产生 [1,S,vocab,hidden] 中间量 → host 直接构造编号 | image_ids 作为第 N 输入，图内仅 cat+查表（gemma4/export/mm.py） | bitwise |

### 2.4 编码与融合契约（模型特有）

**两模型通用**

- **融合（E4）**：LLaVA 式三输入 concat——
  `mm_prefill(prompt_before, image_embeds, prompt_after, positions, mask…)`，
  embedding 查表与拼接在图内；原 masked_scatter 融合与数量断言不进图，
  一致性校验外移 runner host 侧（A3）。等价性以原融合路径为参照做
  bitwise 门禁。多图册将融合推广为 **scatter 动态 N 契约**
  （full_ids+pos+feats，输入个数与 N 无关）——单图即其 N=1 退化，
  两者 bitwise 等价（多图册 §2.4）。**交付映射**：scatter 是多模态
  正式融合契约（README K2）；Qwen 单图 PTE 交付 concat 形态（先行的
  已交付基线），Gemma 归一 PTE（单图+音频）交付 scatter 形态——
  两形态经 G2/G0' 门禁 bitwise 等价，评测可互换。
- **状态 reset**：mm_prefill 以常量置零累计长度（reset owner），避免
  引入长度为多符号表达式的输入。

**Qwen3.5：动态画布（路线 A）**

- **视觉编码**：块总数 P 为有界动态维（按归并倍率构造 P=4K，整除性
  由构造保证）；网格结构 (h,w) 编码进元数据张量的值（插值索引/权重、
  块坐标、序列边界），host 按训练同款 smart_resize 预计算注入；输出
  K=P/4 为动态维。一份产物覆盖任意分辨率/宽高比，无几何失真。
- **位置编码**：M-RoPE 三维位置 `[3,1,S]`（模型自带 get_rope_index
  同款算法），host 计算、图输入交付；decode 位置 = past_len + delta。
- **掩码**：单因果掩码——文本塔仅一种掩码语义（标准下三角全量因果；
  其 3:1 linear_attention 混合层的因果性内建于递归计算，无需显式
  掩码），host 构造，kv 维固定为 max_seq_len。

**Gemma4：原生定长画布 + 动态 K（路线 B）**

- **视觉编码**："定长"仅指 processor 的上游契约：任何图片经**保比例
  缩放**后以尾部留白补齐为固定 2520 块的输入张量（形状恒定，**零拉伸、
  无几何失真**）。有效内容是动态的：host 由留白数算出有效特征数 K
  （= 有效块数 // 归并比，随图变化）与槽位索引，图内以 gather 完成
  去留白，K 挂索引输入长度声明为动态维。协议保证有效槽位为连续前缀
  且每槽固定块数（host 逐图校验）。一份产物覆盖全部宽高比。与路线 A
  的差异只在动态性出现的层次：A 的输入块数 P 动态（processor 按原始
  尺寸切块），B 的输入形状恒定而输出特征数 K 动态（processor 定长
  画布）——两者同为保比例的原生分辨率路线。
- **位置编码**：一维顺序位置，decode 由 cache_position 图内派生
  （decode wrapper 直接复用文本导出 wrapper）。
- **掩码**：双掩码——文本塔按 4:1 交替 sliding_attention（滑动窗口
  因果掩码，窗宽 512：下三角 ∩ 最近 512 位置）与 full_attention
  （全量因果掩码），每层按层型各取自己的（局部层中距当前超窗的图像
  token 滑出窗口属模型原生语义，忠实复刻）。两类均由 host 构造，
  kv 维固定为 max_seq_len。
- **PLE 契约**：文本主干调用 `get_per_layer_inputs(full_ids)` 显式提供 `per_layer_inputs`（规避 111GiB 嵌入反查）；
  图像槽位的查表 id 序列（`image_ids`）由 host 构造为第 N 输入，图内
  仅做拼接与查表（规避官方代码"从嵌入反推编号"路径——全词表比较的
  内存放大与值→结构双重不可行）。

### 2.5 动态 shape 与容量预算

S1（前文）、S2（后文）、K（图像特征数）、S_total 为独立有界动态维；
S_total=S1+K+S2 的等式由图内广播运算记录为延迟运行时断言，runner 按
构造供给一致维度。区间预算满足和约束：各维上限之和 ≤ max_seq_len
（旋钮：文本段上限 / 图像 token 上限，按产品形态再平衡）。

### 2.6 产物组织与 runner

**产物清单（每模型·单图链）**——**PTE 归一（设计要求）**：单个
model.pte（三 method 合装）+ 单份 model.ptd：

| 内含 method（同一 PTE） | 输入 | 输出 |
|---|---|---|
| vision_encode | Qwen 动态版（5 输入）：pixel_values [P,C] + interp_indices [P,4] + interp_weights [P,4] + position_ids [P,2] + cu_seqlens [2]（`grid_thw` 仅在 host 侧用于预计算元数据，不入运行期图）；Gemma 原生版（3 输入）：定长画布 [1,2520,768] + 位置 [1,2520,2] + slot_indices [K]（动态 K） | 图像特征 [K,hidden]（Qwen K=P/4；Gemma hidden=1536） |
| mm_prefill | 前文 ids [1,S1]、图像特征 [K,hidden]、后文 ids [1,S2]、positions（Qwen M-RoPE [3,1,S] / Gemma 一维 [1,S]）、掩码（Qwen 单 / Gemma 双）；Gemma concat 形态另有 image_ids [1,K]（`per_layer_inputs` 在图内由 `full_ids` 计算） | 首 token logits [vocab]；KV 状态写入设备注册表（reset owner） |
| mm_decode | token_id [1,1]、cache_position [1]、positions（仅 Qwen [3,1,1]；Gemma 无；两模型 decode 均无外部掩码输入） | logits [vocab]（1-D）；KV 状态读写（消费方） |
| —（model.ptd） | 内容寻址的模型权重（外部常量数据，非计算图），运行时按名注入 GE | — |

本节讲**几个 method 怎么配合成一次会话**（会话循环模板见 README
「框架公共约定」）：

```text
A1 产物 → vision_encode → 特征[K,hidden]
A2 布局 → mm_prefill → 首 token（host 取 logits argmax）
        → mm_decode 循环至 EOS（每步喂上一步 token）
```

单图 runner 增量：batch 模式的 positions/mask 由 runner 按 A2 规则
合成（评测确定性）；validate 按三段会话逐段比对 eager 参照 bins。

## 3. 验收方法

### 3.1 数值门禁（全部通过方可交付）

| 门禁 | 内容 | 通过线 |
|---|---|---|
| G0 手术等价 | 手术 wrapper vs 原始 forward（真实权重、目标设备、随机与真实图、含留白/满画布双输入） | bitwise 一致 |
| G1 文本零影响 | 文本 PT2 改动前后哈希；文本评测回归 | sha256 逐字节一致；分数不回退 |
| G2 融合等价 | concat 路径 vs 原 masked_scatter 路径（含 PLE 等附加契约） | bitwise 一致 |
| G3 状态交接 | prefill→decode 交接后 decode 输出 vs eager 参照 | cosine ≥ 0.99 且无非法值（脚本判定）；argmax 一致为记录项（历次实测均一致，脚本自动判定为待办） |
| G4 产物数值 | 三段产物重放 vs eager 参照 bins（随机与真实图双套） | 每段 cosine ≥ 0.99、无非法值（脚本判定）；argmax 一致为记录项（历次实测均一致） |
| G5 端到端 | demo 真实图生成 | 语义正确（人工评审）；与 eager 参照 greedy token 流一致或差异在 C5 对称平局翻转噪声带内 |
| G6 评测对齐 | **主验收基准：OCRBench**（Qwen3.5 官方视觉基准，严协议子串匹配总分，全量 1000 题），PTE vs eager 同 bins 同协议（生成协议：验收 max_steps=32；官方对齐复跑 128 步，Qwen PTE 746 vs 官方 745） | README K3 计数类判据 \|Δ\| ≤ 2σ，σ=√(n(1−一致率))（实测 ±6 题 = 0.46σ/0.56σ）；各类目差 ≤ 少数题；token 级一致率披露不设门槛（C5）；HMER 类目双零现象见 README K3 披露 |

评测数据集选取（四模态主验收基准与官方参照值、扩展参照清单、规模与
口径约定）统一见 README「关键变更」K3。

### 3.2 性能与资源

- 三段延迟分别建立每模型基线（P99）；动态画布形态相对其静态等价基线
  不得劣化；
- 三 method 归一合编在 70.3GB cgroup 编译机内完成：内存优化后 bf16 合编
  峰值实测 59.8GB、rc=0（优化前超 70GB 被 memcg-OOM 击杀；`mm_pte --split`/`--only` 保留为内存受限 host 通道，59.8GB vs 70GB 前后实测对照记录于本册与 PR 验收说明）；**归一合编须独占编译机**
  ——59.8GB 峰值对 70.3GB cgroup 仅 ~10GB 余量，与任何其他编译/大批量
  eager 任务并发即越限击杀（2026-11-30 并发越限实证）；
- 权重去重生效（合装形态共享权重单份）；KV 显存与文本链路同预算，
  多模态不引入额外常驻显存。

### 3.3 工程验收

- lint/format 全绿；文档双语齐套（设计/README/CHANGELOG）；
- 全链命令可复现：导出 → 门禁 → 编译 → validate → demo → batch，
  每步独立入口、显式参数；
- 门禁与评测脚本化，具备 CI 集成条件（设备可用时）；
- 评测配套——脚本随仓库交付于 `examples/common/mm_eval/`，
  数据集来源/脚本清单/一键驱动见其 README：数据集准备（parquet → 逐 case bins + manifest + meta）、
  OCRBench 严协议子串匹配计分（`ocrbench.py score`，`--compare` 输出
  总分差/分类目差/逐条一致率）、eager 参照评测脚本（与 PTE 同 bins
  同协议，输出可直接 diff）。
