# cann-local-lm HTTP Server

cann-local-lm 的常驻 HTTP 推理服务。基于 FastAPI 提供与 OpenAI API 兼容的接口，把 cann-local-lm 引擎的推理能力通过 HTTP 对外开放，OpenAI SDK、桌面聊天客户端和评测脚本无需改动即可接入。

## 特性

- **OpenAI 兼容接口**：`/v1/models`、`/v1/chat/completions`、`/v1/completions`，另有 `/health` 健康检查
- **流式与非流式**：`stream: false` 返回完整 JSON；`stream: true` 以 SSE 逐 token 推送，空闲期间发送保活心跳，客户端断连时自动取消生成
- **严格参数校验**：校验参数类型与取值范围，不支持的参数返回 400 并指明字段名；拒绝非法 JSON 以及 `NaN`、`Infinity` 等非标准数值
- **统一错误格式**：400 / 404 / 409 / 429 / 500 / 503 / 504 均按 OpenAI 错误体返回
- **优雅关闭**：收到退出信号后拒收新请求，等待在飞请求完成后再释放资源
- **后端可插拔**：通过 `InferenceService` 与 `EngineBackend` 协议解耦；提供对接 `cann_local_lm.Engine` 的 `CannLmBackend` 与 `cllm serve` 入口，也保留 `StubInferenceService` 用于无引擎独立验证
- **上下文上限与超限截断**：从模型配置读取 `max_io_tokens` 通过 `/v1/models` 透出 `max_model_len`，超限时默认按轮截断（保留 `system` 消息与最近 `context_keep_turns` 轮），或可配置返回 `400 context_length_exceeded`

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 服务状态，返回 `loading`、`ready` 或 `unloaded` 以及模型名 |
| `GET` | `/v1/models` | 模型列表 |
| `GET` | `/v1/models/{model_id}` | 模型详情，模型不存在返回 404 |
| `POST` | `/v1/chat/completions` | 多轮对话补全，支持流式与非流式 |
| `POST` | `/v1/completions` | 文本续写，支持流式与非流式 |

对话补全支持 `model`、`messages`、`stream`、`max_tokens`、`temperature`、`top_p`、`seed`、`stop` 参数；可选扩展字段 `session_id` 用于标识对话窗口。

## 目录结构

```text
cann_local_lm/serving/
├── README.md
└── python/cann_local_lm_serving/
    ├── __init__.py          # 公共 API 导出
    ├── config.py            # ServerConfig：配置项、优先级合并、校验与命令行参数
    ├── service.py           # 后端接入契约：InferenceService 协议、跨边界数据类、错误类型、桩实现
    ├── openai_schemas.py    # OpenAI 请求/响应模型（Pydantic）与不支持参数校验
    ├── server.py            # FastAPI 路由、统一错误映射、SSE 流式/心跳/断连取消、uvicorn 优雅退出
    ├── backend.py           # 引擎接入契约 EngineBackend（6 个方法）与请求句柄协议
    ├── chat_template.py     # 对话模板渲染与按轮截断：指定文件 → tokenizer_config.json → 纯文本兜底
    ├── pool.py              # 单执行位等待队列（队满 429、超时 503）与对话记忆（Context）池
    ├── runtime.py           # OrchestratedInferenceService：排队、Context 选路、上下文截断、超时取消、闲置卸载
    ├── cann_backend.py      # CannLmBackend：对接 cann_local_lm.Engine 的引擎适配器
    └── serve_cli.py         # `cllm serve` / `cllm-serve` 命令行入口
```

## 安装

```bash
# 打包独立 wheel（产出 build_out/cann_local_lm_serving-*.whl）
bash scripts/cann_lm_serving/build_wheel.sh

# 有网安装（离线设备加 --no-deps，再另装 fastapi/uvicorn/jinja2）
python -m pip install build_out/cann_local_lm_engine-*.whl build_out/cann_local_lm_serving-*.whl
```

未安装 wheel 时可将 `cann_local_lm/serving/python` 加入 `PYTHONPATH` 并安装 `fastapi uvicorn jinja2`。

## 前置准备

`cllm serve` 需运行在带 NPU 的设备上，前置环境与 `cllm generate` / `cllm chat` 一致：

1. 已安装 `cann-local-lm-engine` 且可找到 `libcann_lm_engine.so`（详见 [engine Python README](../engine/python/README.md)）。
2. 模型已导出并编译为 `.om` / `.omc` 与外置权重目录（详见 [QUICKSTART](../../docs/zh/QUICKSTART.md)），在 `testcase.json` 中以**绝对路径**写明 6 个文件/目录位置（可选附带 `server` 段覆盖端口、队列与记忆池参数）；对话模板 `tokenizer_config.json` 默认在 `tokenizer_path` 同级目录自动查找，或用 `--chat-template-file` 指定。

## 快速开始

### 对接真实引擎启动

```bash
cllm serve --config testcase.json --show-paths   # 干跑检查路径（不加载 .so）
cllm serve --config testcase.json                # 启动服务（默认 127.0.0.1:8000；也可用 cllm-serve）
```

鸿蒙设备调试时在 PC 侧执行 `hdc fport tcp:8000 tcp:8000`，即可从 PC 直接访问 `http://127.0.0.1:8000/v1`。

### 无引擎桩服务验证

以内置的桩服务启动，用于验证服务框架：

```bash
python -c "from cann_local_lm_serving import run_server, ServerConfig, StubInferenceService; run_server(StubInferenceService('demo'), ServerConfig(model_name='demo'))"
```

服务默认监听 `127.0.0.1:8000`，可通过 `Ctrl+C` 停止。

非流式请求：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"demo","messages":[{"role":"user","content":"你好"}]}'
```

流式请求：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"demo","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

使用 OpenAI Python SDK：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
stream = client.chat.completions.create(
    model="demo",
    messages=[{"role": "user", "content": "你好"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## 配置项

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `host` | `127.0.0.1` | 监听地址 |
| `port` | `8000` | 监听端口 |
| `model_name` | `local-model` | 对外暴露的模型名（`cllm serve` 默认取配置文件所在目录名） |
| `chat_template_file` | `None` | 可选对话模板路径（`.json` 或 `.jinja`）；未指定时自动找模型目录 `tokenizer_config.json` |
| `max_contexts` | `4` | Context 池容量上限（设备侧最多同时缓存的会话数，满时 LRU 淘汰） |
| `session_ttl` | `300` | 空闲 Context 自动回收时间（秒） |
| `keep_alive` | `600` | 闲置自动卸载模型时间（秒）；`0` 表示不卸载 |
| `max_queue_size` | `16` | 等待队列上限，队满返回 429 |
| `queue_timeout` | `60` | 排队等待超时时间（秒），超时返回 503 |
| `request_timeout` | `600` | 单次推理执行超时时间（秒），超时取消并返回 504 |
| `shutdown_timeout` | `10` | 优雅关闭时等待在飞请求的时间（秒） |
| `sse_ping_interval` | `20` | 流式请求空闲时发送心跳的间隔（秒） |
| `context_overflow_policy` | `truncate` | 超出 `max_model_len` 时的策略：`truncate`（截断）或 `error`（返回 400） |
| `context_keep_turns` | `6` | 截断策略下保留的最近对话轮数（`system` 消息始终保留） |

`ServerConfig.from_sources(file_section, cli_overrides)` 按"命令行参数 > 配置文件 `server` 段 > 默认值"的优先级合并配置；上表所有字段均支持以 `--<kebab-case>` 形式在 `cllm serve` / `cllm-serve` 命令行传入（如 `--max-contexts 2`）。

## 接入推理后端

推荐方式是实现 `EngineBackend` 的 6 个引擎动作，再交给 `OrchestratedInferenceService`——它已经实现了请求排队（队满 429、排队超时 503）、对话记忆选路与回收、超时取消、闲置卸载与按需重载：

```python
from cann_local_lm_serving import ServerConfig, run_server
from cann_local_lm_serving.runtime import OrchestratedInferenceService

class MyEngine:                       # 对接真实引擎时实现这 6 个方法
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def create_context(self) -> int: ...
    def set_context(self, ctx_id: int) -> None: ...
    def destroy_context(self, ctx_id: int) -> None: ...
    def generate_async(self, prompt, sampling, on_token): ...   # 返回带 cancel() / wait() 的请求句柄

run_server(OrchestratedInferenceService(MyEngine(), ServerConfig(model_name="gemma4")), ...)
```

也可以直接实现 `InferenceService` 协议来自行处理排队等细节，框架层同样不感知：

```python
from cann_local_lm_serving import ServerConfig, create_app, run_server
from cann_local_lm_serving.service import InferenceService

class MyService(InferenceService):
    async def startup(self) -> None: ...
    def begin_shutdown(self) -> None: ...
    async def shutdown(self, timeout: float) -> None: ...
    async def health(self): ...
    async def list_models(self): ...
    async def get_model(self, model_id): ...
    async def chat_complete(self, req): ...
    async def chat_stream(self, req): ...
    async def text_complete(self, req): ...
    async def text_stream(self, req): ...

run_server(MyService(), ServerConfig())   # 或 create_app(MyService(), ServerConfig()) 获取 FastAPI 应用
```

流式方法 `chat_stream` / `text_stream` 在返回迭代器之前完成参数与准入检查，使 400 / 404 / 429 / 503 以 HTTP 状态码返回；迭代器被关闭时，实现方应取消对应的生成任务。

## 测试

```bash
# 仅使用标准库即可运行的单元测试
pytest tests/python/serving

# 安装 fastapi、uvicorn、httpx、jinja2 后，额外运行端点契约与编排（排队/Context/取消/闲置卸载）测试
python -m pip install fastapi uvicorn httpx jinja2
pytest tests/python/serving
```

代码风格检查：

```bash
ruff check cann_local_lm/serving/python/cann_local_lm_serving tests/python/serving
```
