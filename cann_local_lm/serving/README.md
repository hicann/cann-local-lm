# cann-local-lm HTTP Server

cann-local-lm 的常驻 HTTP 推理服务。基于 FastAPI 提供与 OpenAI API 兼容的接口，把 cann-local-lm 引擎的推理能力通过 HTTP 对外开放，OpenAI SDK、桌面聊天客户端和评测脚本无需改动即可接入。

## 特性

- **OpenAI 兼容接口**：`/v1/models`、`/v1/chat/completions`、`/v1/completions`，另有 `/health` 健康检查
- **流式与非流式**：`stream: false` 返回完整 JSON；`stream: true` 以 SSE 逐 token 推送，空闲期间发送保活心跳，客户端断连时自动取消生成
- **严格参数校验**：校验参数类型与取值范围，不支持的参数返回 400 并指明字段名；拒绝非法 JSON 以及 `NaN`、`Infinity` 等非标准数值
- **统一错误格式**：400 / 404 / 409 / 429 / 500 / 503 / 504 均按 OpenAI 错误体返回
- **优雅关闭**：收到退出信号后拒收新请求，等待在飞请求完成后再释放资源
- **后端可插拔**：通过 `InferenceService` 协议接入推理后端；包内附带 `StubInferenceService`，无需引擎即可独立运行和测试
- **零引擎依赖**：包内代码不导入 `cann_local_lm`，可在没有 NPU 的环境中开发和测试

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
    ├── chat_template.py     # 对话模板渲染：指定文件 → tokenizer_config.json → 纯文本兜底
    ├── pool.py              # 单执行位等待队列（队满 429、超时 503）与对话记忆（Context）池
    └── runtime.py           # OrchestratedInferenceService：排队、Context 选路、超时取消、闲置卸载
```

## 安装

运行依赖 `fastapi` 与 `uvicorn`（请求校验使用的 `pydantic` 随 FastAPI 一并安装）。包尚未安装时，将 `cann_local_lm/serving/python` 加入 `PYTHONPATH` 即可使用：

```bash
python -m pip install fastapi uvicorn
export PYTHONPATH=/path/to/cann-local-lm/cann_local_lm/serving/python:$PYTHONPATH
```

## 快速开始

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
| `sse_ping_interval` | `20` | 流式请求空闲时发送心跳的间隔（秒） |
| `shutdown_timeout` | `10` | 优雅关闭时等待在飞请求的时间（秒） |

`ServerConfig.from_sources(file_section, cli_overrides)` 按"命令行参数 > 配置文件 `server` 段 > 默认值"的优先级合并配置，`add_server_args()` 可将配置项注册为命令行参数。`ServerConfig` 中还定义了队列、会话与内存回收相关的配置项（如 `max_queue_size`、`session_ttl`、`keep_alive`），供编排层使用，框架层只做校验。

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
