# 多模态设计·第三册：多图与视频（multi-image / video→text）

> 系列第三册。框架公共约定见 [README](README.md)「框架公共约定」
> C1-C6；架构原则、状态契约与验收框架沿用[单图册](single_image.md)；
> 音频段接入见[音频册](audio.md)。本册定义 N 图交错与视频帧序列的
> 增量设计。核心结论先行：**视频在位置编码与视觉计算两个层面都严格
> 归约为多图**（帧即图），因此两能力共用一套机制，仅 host 协议不同。

## 1. 需要完成的整体功能

### 1.1 功能范围

- **多图问答（N ≤ N_max）**：N 张图与文本交错排布
  （文-图-文-图-文），端侧完成 N 段视觉编码、scatter 融合预填充与
  自回归解码；N=1 时与单图链路 bitwise 等价（向后兼容为硬门禁）。
  **N_max 为容量上界，当前交付容量 N_max=8**（cu_seqlens 定长 9 项，
  --n-max 默认值）：多图需求 ≥7（MMMU 数据 schema 为 image_1…image_7，
  单题最多 7 图）已覆盖；动态 N 融合，单份产物覆盖全部 N≤N_max（§2.4）；
- **视频问答（Qwen3.5 路线）**：视频经 host 抽帧为 N 个帧段（时间戳
  token 交错排布），视觉与位置编码按多图机制处理；N=抽帧数/
  temporal_patch_size（=2）。交付容量 N_max=8 对应 16 帧均匀抽帧
  （MVBench 原始协议）；官方 fps 动态抽帧（短片 5~60s → N≈5~30 段）
  超过 8 段的部分当前不支持，超限样本剔除并披露（与官方绝对分差距的
  来源之一）；扩展至 N_max≥16 为演进方向（需重编译），资源约束分析
  **N_max×每段 patch ≤ P_max**（448×448 帧 → 784/段 → N≤20，可降
  每帧分辨率换段数）为容量分析上界、非交付门禁；
- **视频问答（Gemma4 路线）**：帧即图——host 均匀抽帧后每帧走原生动态 K
  视觉塔（`2520 块 / 9 = 280` 软 token 上界/帧，随纵横比留白变化），视频归约为多图链路（§2.4）。
  16 帧在最大上界下 ΣK 达 `16 × 280 = 4480` 超出 4096 预算，
  **交付 8 帧/题**（上界 ΣK ≤ `8 × 280 = 2240`，余量留给文本；产物 `max_seq_len=4096`、`--scatter-n-max 8`）；
  官方 32 帧采样超出预算，不支持；
- **覆盖模型**：Qwen3.5（多图+视频）、Gemma4（多图+视频）；
- 产物化交付 / 文本与单图零影响：与单图册同约束。

### 1.2 非目标（本期）

长视频（超出帧预算的分级摘要/检索）；视频生成；Gemma4 高于 8 帧的
采样密度（官方 32 帧协议）；N > N_max 的分批多图会话；音频+图+视频三模态混合验收（架构预留——scatter 动态 N
融合契约天然支持任意模态特征段混合）。

### 1.3 质量目标

N 段视觉手术与 scatter 融合相对 eager 参照任务级无损；多图/视频
基准上 PTE 与 eager 任务分数差处于噪声带内；N=1
退化与单图路径 bitwise 等价。

## 2. 具体实现方案

### 2.1 总体架构

三段式骨架（README「框架公共约定」）不变，两个 method 的契约做 N 段推广：

```text
vision_encode ：N 段 packed patch 序列 → 图像特征 [ΣK_i, hidden]（一次调用）
                或逐图调用（同一产物，段数=1 退化）
mm_prefill    ：scatter 融合（full_ids + pos + 特征 → 首 token + KV），
                动态 N——输入个数与 N 无关，单份产物覆盖全部 N≤N_max
mm_decode     ：不变
```

多图/视频端到端处理流程：

```mermaid
flowchart LR
    U["N 图/视频+文本"] --> V{"视频？"}
    V -->|"是"| FR["host<br/>抽帧→N 帧段"]
    V -->|"否"| A1
    FR --> A1["host A1<br/>逐图预处理"]
    A1 --> VE
    VE --> A2["host A2/A3<br/>full_ids/pos 布局+校验"]
    class V,FR,A1,A2 host
    A2 --> PF
    PF --> DC
    DC -->|"EOS"| OUT["文本输出"]
    DC -->|"未 EOS"| DC
    PF -. "KV 状态" .-> DC
    subgraph P1["model.pte · 编码"]
        VE["vision_encode<br/>→各图特征"]
    end
    subgraph P2["model.pte · 融合与解码（scatter 动态 N）"]
        PF["mm_prefill<br/>→ 首 token"]
        DC["mm_decode<br/>逐 token 生成"]
    end
    classDef host fill:#fef9c3,stroke:#ca8a04
    style P1 fill:#dbeafe,stroke:#3b82f6
    style P2 fill:#dbeafe,stroke:#3b82f6
```

*（黄色 = host 步骤；两个蓝框为同一个 model.pte 内的 method，一份产物覆盖全部 N）*

### 2.2 host 协议（A1/A2/A3 多图/视频扩展）

A1/A2/A3 角色分工见 README「框架公共约定」；本册增量按模型分列：

| 阶段 | Qwen3.5（多图 + 视频） | Gemma4（多图 + 视频） |
|---|---|---|
| A1 特征提取 | 多图：N 组 packed 像素 + N 行网格表 [N_max,3] + cu_seqlens [N_max+1]（定长，尾部重复末边界）；视频：host 抽帧（帧数/像素预算协议，评测输入可离线生成帧 bins），逐帧作为一段进表 | N 张保比例定长画布 [1,2520,768] + 各自 slot_indices [K_i]（K_i 由各自留白数得出）；视频：host 抽帧后每帧一组同格式单图 bins（帧即图） |
| A2 位置 | M-RoPE 由 get_rope_index 计算——该官方函数的参数定义天生收 [N,3] 多行网格表（内部循环：遇第 i 个图像占位块就消费第 i 行网格算 2D 位置），多图**零新增代码**；其内部为 Python 循环+.item() 读值（值→结构），必须留在 host eager，算完的 [3,1,S] 作为图输入交付，图内零位置计算。视频：官方语义即"时间戳分隔的帧序列"——video_grid_thw 逐帧拆为 t=1 段后与多图 grid 等价（位置输出与逐帧图像网格**逐位一致**，作为门禁固化），host 增量 = 抽帧 + 时间戳 token 布局 | 一维顺序位置不变（占位块总长 ΣK_i） |
| A2 掩码 | 视觉侧：块对角掩码 [P,P] 由 host 从段边界构造（§2.3）；文本侧：单因果 | 文本侧双掩码（滑窗 + 全量）契约不变 |

两模型通用：

- **A2 文本布局**：host 把文本段与图像槽编织成整条 `full_ids
  [S_total]`（图像槽填 pad 编号）+ 图像位置索引 `pos [ΣK_i]`
  （scatter 融合输入，见 §2.4）；
- **A3 执行前校验**：ΣS_text + ΣK_i ≤ max_seq_len；ΣK_i ≥ 2（单特征
  行以重复行补齐，同值 scatter 幂等）；N_max×每段 patch ≤ P_max；
  不符确定性拒绝。

### 2.3 手术规范与等价改写

AOT 合法性原则与三分派见 README K1；根因同音频册 §2.3 的四分类：
**①值→结构（AOT 非法）②算子不支持（编译不过）③算子降级错误
（编译通过、运行值功能性错误）④接口语义错配**。本册手术点：

| 编号 | 原实现形态 | 根因 → 解决思路 | 改写（代码位置） | 等价性（交付判定线） |
|---|---|---|---|---|
| SUR-MV-1 | 按段边界切分逐图循环（Qwen 视觉注意力） | **①值→结构（双重）**：循环次数=段数 N 由 cu_seqlens 值决定、切片边界为数据值 → 不切分，用掩码禁止跨图互看 | **块对角掩码 + 单次整段注意力**：host 由段边界构造加性块对角掩码 [P,P]（同图位置对填 0、跨图填 -inf 级，softmax 后跨图权重精确归零），图内做一次带掩码全注意力——与逐段计算数学恒等（视觉塔注意力按模型设计即逐图分段，跨图交互发生在 prefill 的全量自注意力，这正是逐图调用与 packed 单次调用等价、可二选一的依据）（qwen3_5/export/vision.py 分段注意力类替换） | N=1 掩码全零，与单图产物 **bitwise** 一致（向后兼容门禁，交付判定）；N>1 **bf16 cosine ≥ 0.999（交付判定线，实测 0.99907，余量 7e-5 披露）**；fp32 bitwise 为 fp32 数值条件下的等价期望（fp32 链未交付，见 §3.2 注） |
| SUR-MV-2 | 掩码/常量的图内构造（填充类子图） | **③算子降级错误**：动态形状的填充/构造类子图编译干净但运行值功能性错误（实测图内构造块对角掩码在 trace 形状处 cosine 0.956）→ 掩码/常量一律 host eager 构造后作为输入 | 块对角掩码 [P,P] host 构造（mm_multi_pt2.py `build_seg_mask`，torch.bucketize host eager 合法）；定长窗下恒定掩码可烘为图内常量 buffer | bitwise（构造发生在 host eager，图内只取值） |
| SUR-MV-3（**备用方案，未落地、未门禁**；编号为文档侧命名，无代码实体） | 图内计算"每个 patch 属于第几张图"（段编号；仅当窗口划分、段内位置偏移等需要图内算段归属时才用） | **②算子不支持（编译不过）**：eager 用 bucketize 按 cu_seqlens 二分查找段归属，bucketize 非核心 ATen、GE 无转换器 → 改为免查找的计数：段编号 = 数有几个边界 ≤ 当前位置 | seg_id[j] = Σ_i (j ≥ cu_seqlens[i])：广播比较 [P,1] ≥ [1,N_max+1] 后沿边界维求和，只用 ge+sum 两个核心算子；需对齐 bucketize 的 right=True 语义（right=False 在边界值上差一）。**交付实现不需要图内段编号（掩码 host 构造即够），本行仅为预案** | 设计等价（整数计数）；未实现、未门禁 |
| —（复用） | Gemma4 多图 | 视觉塔按画布独立计算（批维天然不交互），无新增手术 | 复用单图手术产物（SUR-SI-1..5）：逐图调用或静态批档位（§2.4） | 沿用单图册门禁 |

**掩码的代价与形态选择**：掩码为图输入，两维挂动态维 P（上界
P_max），host 每请求按实际 P 构造——内存 O(P²) 随 N 近似平方增长
（交付容量 N_max=8、448² 帧：P=6272 → ~79MB bf16/次；若扩展至 16 段
则 P=12544 → ~300MB/次，另加 host 每请求 O(P²) 构造耗时），且稠密
整段注意力的计算放大 ≈ N 倍（等长段，被掩位置照算不误）——大 N 时
应改用逐图调用形态（§2.4 选型建议，零掩码零放大）。

### 2.4 编码与融合契约

**融合（两模型通用）：scatter 动态 N**

prefill 融合为"整条序列 + 位置索引覆写"：

```text
输入（个数恒定，与 N 无关）：
  full_ids [1,S_total]   host 编织的整条 id 序列（图像槽=pad 编号）
  pos      [ΣK_i]        图像特征行的目标位置（值通道，N 藏在这里）
  feats    [ΣK_i,hidden] N 段特征顺序拼接
  positions / 掩码（Qwen 单因果 / Gemma 双掩码）
图内：
  embeds = embed(full_ids)
  fused  = embeds.scatter(1, pos 扩展, feats)   ← 图像槽被特征精确覆写
  PLE（Gemma）：get_per_layer_inputs(full_ids)——与嵌入同一份 id，
  图像槽 pad 编号与单图 image_ids 契约语义一致，天然逐位置对齐
```

- **动态 N**：S_total/ΣK_i 是动态维、N 只存在于 pos/full_ids 的数值
  → **单份 prefill 产物覆盖全部 N≤N_max**。拼接总长随运行时变 ≠
  值→结构：图的输入个数与结构编译期定死，段长（尺寸）是动态维——
  导出时声明区间的符号 shape，运行时实际大小由张量描述符携带；
  K_i/位置索引由 host 算好、以输入张量身份进图，全程是"维"和"值"，
  不是被图内读取决定结构的值（值→结构禁的是张量内容决定形状/控制
  流，如 nonzero 行数）。各链声明区间以代码为准：单图 Gemma K∈[1,280]
  （定长画布 2520/9=280 上界）、单图 Qwen K∈[16,4898]（动态画布编译
  区间）、多图 packed ΣK∈[16,4096] 且 prefill 侧 ΣK∈[2,4096]（下界 2
  为 size-1 特化钳制）；OCRBench 实测分布 [230,280]（Gemma）仅为运行
  值样本、非声明区间。单图即此机制，多图零新增；
- **算子**：scatter（3 输入，首选）；where+index_select（4 输入，
  后备）；
- **K≥2 协议约束**：K 动态维有效下界为 2，单特征行场景 host 以重复
  行补齐（同值 scatter 幂等）；
- 图像特征来源两种运行形态：单次 packed 调用直接输出全段特征
  [ΣK_i, hidden] 送入 scatter prefill（无需拆分），或逐图调用再由 host 按序拼接——runner 协议
  二选一，产物契约相同；**选型建议**：多图小 N（≤7）可用 packed 单次
  调用；视频大 N（≥8 段）建议逐图调用——块对角掩码方案的稠密整段
  注意力计算 ≈ N×逐段（等长段），掩码 [P,P] 内存随 P² 增（交付容量
  8 段 P=6272 → ~79MB bf16/次；扩展分析场景 16 段 P=12544 → ~300MB/次，
  另加 host 每请求 O(P²) 构造），逐图调用复用
  单图视觉产物 N 次，零掩码零稠密放大；特征行顺序与 pos 索引由同一
  份 host 布局计划生成，天然一致；
- trace 样例：S/ΣK 取区间内部通用值、远离预期运行时值。

**Qwen3.5 多图/视频：packed 视觉编码**（其视觉塔原生即吃 cu_seqlens
分段格式；一句话：几张图、每张多大是运行时才知道的，而图的输入个数与
形状必须编译期定死——所以"形状全定死，变化藏进值里"）：

- **patch 打成一条序列**：N 张图的 patch 按序首尾相接成单条 pixel
  序列（总长 P=P₁+…+P_N，唯一动态维，上界 P_max）——不管几张图都走
  同一个输入口，图多图少只体现为 P 的长短；
- **边界给一个定长数组**：host 传段边界 `cu_seqlens=[0, P₁, P₁+P₂,
  …, P]`（packed sequence 标准格式）告诉图内哪段 patch 属哪张图；
  数组**定长化**至 N_max+1 个数（编译期常量，如 N_max=7 → 恒 8 个），
  图不够时尾部重复最后一个边界凑数——形状静态，"实际几张图"藏在
  数值里；
- **网格元数据 host 预计算**：每图切块后的三元组 `(t,h,w)`（t=时间，图像为 1；h/w=高宽方向 patch 数）在 **host 侧**用于预计算 `interp_indices [P,4]`、`interp_weights [P,4]`、`position_ids [P,2]` 与定长 `cu_seqlens [N_max+1]`（交付态 `N_max=8`，即 `cu_seqlens` 恒 9 项，不足重复末边界）——**`grid_thw` 本身不作为运行期图输入**（wrapper 仅保留占位常量 buffer）。例：3 张图（448×448、224×448、896×448，patch16）在 host 计算后得到 `cu_seqlens=[0,784,1176,2744,2744,...]`，图输入个数恒为 6，与 N 无关。

**Gemma4 多图：逐图定长画布**

processor 原生按图输出保比例定长画布 [1,2520,768]（零拉伸），每图 K_i
由各自留白数得出（单图册路线 B 的槽位索引按图施加），特征按序拼接进
scatter 融合。**图数 N 从不以运行时值身份进图**（值→结构约束只作用
于导出图内部；host 控制流不受约束），两种合法形态二选一：

- **逐图调用**（交付形态，零新增）：复用归一 PTE 内的单图
  vision_encode（批维恒 1）调 N 次，特征由 host 按图序拼接为
  [ΣK_i, hidden]，N 只存在于 host runner 循环；
- **静态批档位**：按 batch=N_max（编译期常量）编译，实际图数不足
  补空白画布凑满批维（与 cu_seqlens 定长化同一招：形状静态、实际
  图数由值承载），空白画布 K_i=0、其特征由 host 按槽位索引丢弃。

### 2.5 动态 shape 与容量预算

- P（packed 总长）为视觉侧唯一动态维，上界 P_max；S_total 与 ΣK_i 为
  prefill 侧独立有界动态维（Qwen `mm_multi_pt2.py` 声明下界 2 防 size-1 特化，Gemma4 `mm_pt2.py` 声明 `min=1`；Gemma4 的 K_max_total = min(k_max × n_max, max_seq_len - 2)，由导出
  入口 `mm_pt2.py --scatter-n-max` 声明，默认 8 → 2240）；
- 容量预算：ΣS_text + ΣK_i ≤ max_seq_len（旋钮：每图文本段上限、
  每图 token 上限，按 N_max 容量分配）；
- 容量硬约束：**N_max × 每段 patch ≤ P_max**（448×448 帧 → 784/段
  → N≤20；可降每帧分辨率换段数）。

### 2.6 产物组织与 runner

**产物清单（PTE 归一，见 README K2）**——多图/视频**单个 model.pte**
（三 method 合装，一份覆盖全部 N≤N_max）+ 单份 model.ptd：

| 内含 method（同一 PTE） | 输入 | 输出 |
|---|---|---|
| vision_encode（多图 packed 版，**仅 Qwen 且仅 packed 形态需新编**——输入签名与单图 method 不兼容；一份覆盖全部 N≤N_max。Gemma4 及两模型逐图调用形态复用单图 PTE 的 vision_encode method，零新增） | packed 版（6 输入）：pixel_values [P,C] + interp_indices [P,4] + interp_weights [P,4] + position_ids [P,2] + cu_seqlens [N_max+1] + 块对角掩码 [P,P]（host 构造，两维挂 P；`grid` 不入图） | 全段特征 [ΣK_i, hidden]（直接送入 scatter prefill，无需拆分）；逐图调用形态则每次得单段特征 [K_i, hidden] |
| mm_prefill（**scatter 融合，单份覆盖全部 N≤N_max**） | full_ids [1,S_total] + pos [ΣK_i] + feats [ΣK_i,hidden]（均动态维）+ positions + 掩码（Qwen 单因果 / Gemma 双掩码，PLE 用同一 full_ids） | 首 token logits；KV 写入注册表 |
| mm_decode（与单图同一 method，零改动） | token_id [1,1] + cache_position [1] + positions（仅 Qwen [3,1,1]；两模型 decode 均无外部掩码） | logits [vocab]（1-D） |
| —（model.ptd，与单图链内容寻址共享去重） | — | — |

Gemma4 多图视觉侧：逐图调用复用归一 PTE 内的 vision_encode method
（交付形态，零新增），特征按图序 host 拼接为 [ΣK_i, hidden] 后进
scatter 形态的 mm_prefill；多图/视频所用归一 PTE 以
`MAX_SEQ_LEN=4096` 导出（单图/音频仍用 2048 产物，互不影响）。
视频与多图共用同一清单（帧段即图段），host 侧新增离线抽帧产物
（帧 bins，与图像 bins 同格式）。

本节讲**几个 method 怎么配合成一次会话**（以多图为例；视频把"图"
换成"帧段"、A2 增加时间戳文本布局）：

```text
A1 产物（N 组像素 bins + N 行 grid）
→ vision_encode：packed 单次调用（一次算完 N 图，输出全段特征 [ΣK_i, hidden]
  直接送入 scatter prefill，无需拆分）或逐图调用（复用单图 PTE 的 method
  循环 N 次，每次得 [K_i, hidden]；跨步引用输出须深拷贝）
A2 布局（cu_seqlens / 块对角掩码 / 位置 / full_ids+pos 编织 /
  feats 顺序拼接）
→ mm_prefill（单份 PTE）→ 首 token（host 取 logits argmax）
→ mm_decode 循环至 EOS（每步喂上一步 token）
```

runner 增量：

- **manifest 字段推广**：评测题目清单从"每题一组 bins（裸张量
  文件）"推广为"每题 **N 组图像 bins + 段长清单**"——段长（各
  S_j/K_j）供 runner 装配 cu_seqlens、full_ids/pos 编织与块对角掩码；
  Gemma4 逐图形态的交付格式为 7 字段行
  `id imgdir N full_ids pos positions s_total`（imgdir 下每图 `img{j}_pixels /
  img{j}_posids / img{j}_slots.bin`；full_ids [1,s_total] 与 pos [ΣK_i]
  由 prepare 离线生成），runner 逐图调 vision_encode、校验 s_total
  与 ΣK_i 一致后直读 full_ids/pos 进 scatter prefill；
- **runner 多图/视频模式**：Qwen packed 多图验证与批处理走 `replay` 与 `batch`（6 输入视觉自动识别 + host 重建 `seg_mask`）；Gemma4 逐图多段批处理走 `gemma4batch`（7 字段多段 manifest 自动识别）；
- **跨步引用的输出必须深拷贝**：多步会话中
  （如视频第 i 帧特征要等 N 帧全部编码完才进 prefill）凡跨步引用的
  输出必须先深拷贝到自有缓冲，否则拿到悬垂/陈旧数据；
- **视频 batch 协议**：视频评测输入 = 帧 bins，由 host 抽帧脚本
  **离线生成**（与图像 bins 同格式）——评测确定可复现，且 runner
  无需引入视频解码依赖；在线抽帧接口（runner 运行时实时解码）后置。

## 3. 验收方法

### 3.1 数值门禁

| 门禁 | 内容 | 通过线 |
|---|---|---|
| G0 N 段手术等价 | 块对角掩码注意力 vs 原逐段路径（真实权重，随机+真实图；交付门禁实测 N=2，N=4 为设计覆盖、未单独设门禁） | bf16 cosine ≥ 0.999（脚本判定线；实测 0.99907，bitwise=False 为 bf16 归约序差异、打印记录）；fp32 bitwise 为 fp32 链期望（未交付，§3.2 注） |
| G0' 融合等价 | scatter 融合 vs concat 参照路径（N=1，真实权重、目标设备 eager）；vs 直接参照（N≥2 布局） | bitwise 一致 |
| G1 既有零影响 | 文本与单图产物哈希、评测回归 | 逐字节一致；分数不回退 |
| G2 融合等价（编译产物） | 单份 scatter PTE × 多运行时形状（N=1/2、大小布局）vs eager 参照 | 每形状 cosine ≥ 0.99（脚本判定）；argmax 一致为记录项（历次实测均一致，自动判定为待办） |
| G3 视频位置等价 | video_grid_thw 位置输出 vs 逐帧图像网格位置输出 | bitwise 一致（torch.equal） |
| G4 产物数值 | N 段全链重放（vision→prefill→decode）vs eager bins | 每段 cosine ≥ 0.99（脚本判定）；argmax 一致为记录项（历次实测均一致）；decode token 流与 eager 一致或差异在噪声带 |
| G5 端到端 | N=2 真实图问答 demo；视频样本 demo（Qwen） | 语义正确（人工评审：跨图指代/帧序理解） |
| G6 评测对齐 | **多图主验收基准：MMMU 多图题子集**（Qwen 官方基准套件收录、天然含多图题，≥100 题；Gemma4 卡仅公布 MMMU Pro，不同基准不作参照）；**视频主验收基准：MVBench**（Qwen3.5 官方视频基准，短视频选择题，固定子集 ≥100 条）。PTE vs eager 同题同协议（生成协议：MMMU 子集 max_steps=32 / 全量 64 / 官方对齐 512~2048；MVBench 单任务 32 / 全量 64） | README K3 计数类判据 \|Δ\| ≤ 2σ，σ=√(n(1−一致率))（实测：MMMU 子集 −2 题 =1.40σ；MVBench 全量 +2 题 =0.23σ；Gemma4 MMMU 多图 43 题 Δ=0、一致率 100%；Gemma4 MVBench 180 条 −2 题 =0.58σ）；各类目差 ≤ 少数题 |

主验收基准与官方参照值见 README「关键变更」K3。**N 容量对照结论**：
当前交付容量 **N_max=8**（cu_seqlens 定长 9 项）——MMMU schema
image_1…image_7（单题最多 7 图）已覆盖；MVBench 16 帧均匀抽帧 = 8
帧段正好用满；官方 fps 动态抽帧（temporal_patch_size=2，短片 5~60s →
N≈5~30 段）超过 8 段的部分当前不支持，超限样本剔除并披露（MVBench
与官方 55.8 差 -7.6 分的来源之一，另含缺 pose 任务）。扩展分析：
N_max≥16 为 fps 采样演进建议值（需重编译）；N≤20 为 P_max 资源约束
（448×448 帧 → 784/段）的分析上界、非交付门禁（可降每帧分辨率换
段数）。Gemma4 视频验收套件见 §3.4。

### 3.2 性能与资源

- N 段 packed 视觉编码延迟 ≤ N × 单图编码延迟（打包收益可量化）；
  prefill 延迟随 S_total 线性度符合文本基线；
- 块对角掩码内存 [P,P] 在 P 上限下的峰值纳入编译/运行内存预算
  （超出预算时按段分组打包，作为设计旋钮记录）；
- 归一合编在 70.3GB cgroup 编译机内完成：内存优化后 bf16 合编峰值实测
  59.8GB、rc=0（优化前超 70GB 被 memcg-OOM 击杀；`mm_pte --split`/`--only` 保留为内存受限 host 通道，
  59.8GB vs 70GB 前后实测对照记录于本册与 PR 验收说明）；**归一合编须独占编译机**——59.8GB 峰值对
  70.3GB cgroup 仅 ~10GB 余量，与任何其他编译/大批量 eager 任务并发即
  越限击杀（2026-11-30 并发越限实证）；fp32 文本 method 编译超限不可
  交付（见下方注）。

> fp32 适用范围注：§2.3/§3.1 中"fp32 bitwise"是 fp32 数值条件下的等价
> 期望；当前交付链为 bf16（fp32 全链编译受 Qwen GDN kernel bf16-only 与
> Gemma 文本 method 超 cgroup 限制，未交付），交付判定线以 bf16 行为准。

### 3.3 工程验收

- lint/format 全绿；文档双语齐套；
- 全链命令可复现：N 图/视频 host 布局 → 导出 → 门禁 → 编译 →
  validate → demo → batch；
- 评测配套——脚本随仓库交付于 `examples/common/mm_eval/`，
  数据集来源/脚本清单/一键驱动见其 README：多图/视频数据集准备脚本（含 16 帧抽帧协议、内联/前置两种
  MMMU 图像布局）、eager 参照脚本、选择题计分（字母提取 +
  `--random-fallback` 官方随机回退口径，分科目/分任务单列）。
  严/宽双轨计分未交付（当前为官方口径单轨）。

### 3.4 Gemma4 视频（帧即图）验收

- 协议：MVBench 19 任务 × 每任务 10 题 = 180 条固定子集（全量 3780
  条 × 8 帧 pixels 约 250GB，磁盘不可行）；8 帧均匀抽帧；64 步 greedy；
  fine_grained_pose 任务 NTU 视频不随仓库分发，自动跳过并披露；
- 产物：与多图共用 4096 归一 PTE（§2.6），无视频专属 method；
- 实测（PTE vs eager 同题同协议）：eager 77/180 vs PTE 75/180，
  Δ−2 题 = 0.58σ（一致率 93.3%，σ=3.46），PASS。
