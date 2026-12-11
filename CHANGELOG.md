# CHANGELOG

简体中文 | [English](CHANGELOG_en.md)

> 本文档记录各版本的重要变更，版本按时间倒序排列。

## 2026.11

- executorch_npu 新增**多模态全链能力**（单图 / 音频 / 多图 / 视频；双产物旁路，纯文本导出路径与产物不受影响）：
  - **Qwen3.5**（`examples/qwen3_5/export/{vision,mm,mm_pt2,mm_multi_pt2,mm_pte}.py` + `inference/mm_demo.py`）：视觉塔等价手术（`modeling.py` 零改动），支持固定画布、全动态原生分辨率（`--dynamic-vision`）与多图/视频 packed 视觉编码（定长 `cu_seqlens` + host 构造块对角掩码）+ scatter 动态 N 融合 prefill + host M-RoPE 位置注入；
  - **Gemma4**（`examples/gemma4/export/{vision,audio,mm,mm_pt2,mm_pte}.py`）：原生动态 K 视觉方案（零拉伸，`slot_indices` + 图内 gather，`2520/9=280` 软 token 上界）、音频编码第四 method（`--with-audio`，定长 750 帧窗 + 静音补齐 + SUR-AU-1..5 等价改写）、scatter 动态 N 融合 prefill（`--with-scatter-prefill` / `--scatter-n-max`，支撑多图与视频 8 帧归约）、复用文本 `ExportWrapper` 作为 `mm_decode`；
  - **manifest 驱动编译与 C++ runner**（`examples/common/export.py` + `tools/mm_session.cpp`）：导出统一写 `mm_pt2_summary.json`，`mm_pte` 照单编译为归一单 PTE（支持 `--split`/`--only` 进程隔离拆分编译）；`executorch_npu_mm_session` 支持单图校验/演示/批处理、音频多窗（含 `K_w=1` GE size-1 防护）、多图/视频批处理与通用 `replay` 规格驱动模式。配套数据集评测套件与四册双语设计文档分别位于独立 PR（`examples/common/mm_eval/` 与 `docs/design/multimodal/`）。
- embedding 权重与 scale 合并为 `embedding_weights` 单文件（四段布局：主表 → per_layer 表 → 主 scale → per_layer scale；无文件头、无段间 padding），引擎读端改为单文件加载；表/scale 同文件原子替换，消除"只更新其一"的静默错配，部署产物少一个文件
- `embedding_dequant_scale` 配置键废弃：残留非空值仅产生 WARN，不影响解析；存量双文件产物需按新四段布局重导出后方可加载
- identity（per_layer 段）启用时全文件总长须精确等于四段和（加载期校验，防行宽 W 与文件/图失配）

## 2026.10

- converter 当前能力：HuggingFace 模型 → epair 导出（torch.export + FX→GE 转换 + 权重分离），支持 W4A8 量化
- 引擎当前能力：三层推理引擎架构，支持 Continuous Batching、KV Cache 管理、异步流式推理、多轮续接、请求取消
- omc 输出按实际 dtype 读取修复（FP16/BF16 golden 对比误判）
- CLI 参数精简：dtype 由 `--target-soc` 派生、`--use-embeddings` 固定 True
- 量化算子 dump + 仿真推理 + hook 一致性验证
- converter 文档清理（删 8 篇废弃文档、合并 converter_design 进 README）
