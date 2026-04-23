# Anthropic Messages → OpenAI Chat Completions 适配器 v2

一个面向 **Claude Code** 的 Python 适配层。

它对外暴露 **Anthropic Messages API** 风格接口，对内转发到 **OpenAI 兼容 `/v1/chat/completions`**，目标是尽量无缝接到 Claude Code。

## v2 增强点

相比上一版，v2 重点补了几类更适合长期部署的增强：

- **更实时的流式工具调用**
  - 不再等流结束后一次性吐出 `tool_use`
  - 现在会边收到上游 `tool_calls` 增量，边输出 Anthropic 风格：
    - `content_block_start`
    - `content_block_delta`
    - `content_block_stop`
- **更稳的重试机制**
  - 支持按状态码重试
  - 指数退避
  - jitter 抖动
- **更强的健康检查**
  - `/health/live`
  - `/health/ready`
  - `/health` 会做上游可达性检查
- **链路观测增强**
  - `/metrics` 暴露 Prometheus 风格文本指标
  - 支持透传 tracing headers 给上游
- **token 统计策略可配置**
  - `estimate`
  - `anthropic_text`
  - `openai_chat`
- **更严格的基础请求校验**
  - 对 `model/messages/tools/max_tokens` 做了基本合法性检查

## 已实现接口

- `POST /v1/messages`
- `POST /anthropic/v1/messages`
- `POST /v1/messages/count_tokens`
- `POST /anthropic/v1/messages/count_tokens`
- `GET /v1/models`
- `GET /anthropic/v1/models`
- `GET/HEAD /`
- `GET/HEAD /anthropic`
- `GET/HEAD /health`
- `GET/HEAD /anthropic/health`
- `GET/HEAD /health/live`
- `GET/HEAD /health/ready`
- `GET /metrics`
- 对以下 `HEAD` 探测也做了兼容：
  - `/v1/messages`
  - `/v1/messages/count_tokens`
  - `/v1/models`

## 支持能力

- Anthropic `messages` → OpenAI `chat.completions` 协议转换
- OpenAI `chat.completions` → Anthropic `messages` 响应转换
- 流式与非流式
- 工具调用 / function calling
- 模型映射
- 每个模型可单独配置 API Key / Base URL / Header / extra body
- 上游 OpenAI 兼容接口代理配置（http/https/socks5）
- 提示词精简开关
  - 强制覆盖 `max_tokens`
  - 截取最近 N 轮会话
  - 工具白名单过滤
- 本地 token 统计适配（`count_tokens`）
- 异步 HTTP 连接池、超时、基础请求校验、重试、结构化日志

## 协议转换规则

### Anthropic → OpenAI

- `system` → `role=system`
- `messages[].role=user/assistant` → OpenAI `messages`
- `tool_use` → assistant `tool_calls`
- `tool_result` → role=`tool`
- `tools[].input_schema` → OpenAI `tools[].function.parameters`
- `tool_choice`
  - `auto` → `auto`
  - `none` → `none`
  - `any` → `required`
  - `tool` → 指定 function

### OpenAI → Anthropic

- `choices[0].message.content` → `content: [{type: "text"}]`
- `choices[0].message.tool_calls` → `content: [{type: "tool_use"}]`
- `finish_reason`
  - `stop` → `end_turn`
  - `length` → `max_tokens`
  - `tool_calls` → `tool_use`
- `usage.prompt_tokens/completion_tokens` → `input_tokens/output_tokens`

## 提示词精简

配置在 `prompt_trim`：

```yaml
prompt_trim:
  enabled: true
  max_tokens_override: 4096
  history_pairs_keep: 8
  allowed_tools:
    - Read
    - Write
    - Edit
```

### 规则说明

#### `max_tokens_override`
开启后，强制覆盖请求里的 `max_tokens`。

#### `history_pairs_keep`
开启后，仅保留最近 N 个“用户文本消息锚点”开始的会话片段。

这个策略比简单按消息条数截断更稳一些，因为 Claude Code 的一轮里经常会夹杂 `tool_use` / `tool_result`。

#### `allowed_tools`
只保留白名单里的工具：

- 会过滤请求体中的 `tools`
- 会过滤历史消息中对应的 `tool_use`
- 会过滤对应的 `tool_result`

## 配置说明

见 `config.example.yaml`。

### 关键配置

```yaml
openai:
  base_url: "https://your-openai-compatible-api.example.com/v1"
  api_key: "sk-your-upstream-key"
  proxy: null
  retries: 3
  retry_backoff_seconds: 0.8
  retry_backoff_max_seconds: 8.0
  retry_jitter_seconds: 0.3
  retry_status_codes: [408, 409, 425, 429, 500, 502, 503, 504]

health:
  upstream_readiness_check: true
  readiness_timeout_seconds: 5

token_count:
  strategy: estimate
  return_estimated_header: true
```

### 单模型覆盖能力

每个模型都可以单独覆盖：

- `upstream_model`
- `api_key`
- `base_url`
- `extra_headers`
- `extra_body`

## 运行方式

### 本地运行

```bash
cd anthropic_openai_adapter
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config.example.yaml config.yaml
export ADAPTER_CONFIG=./config.yaml
python app.py
```

默认监听：

```text
http://0.0.0.0:8080
```

### Docker 运行

```bash
docker build -t anthropic-openai-adapter .
docker run --rm -p 8080:8080 \
  -e ADAPTER_CONFIG=/app/config.yaml \
  -v $(pwd)/config.yaml:/app/config.yaml \
  anthropic-openai-adapter
```

## Claude Code 对接

把 Claude Code 指到这个适配器：

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=dummy-key
claude
```

如果你在 `server.api_keys` 配置了适配器入口校验，把这里的 `ANTHROPIC_API_KEY` 换成对应值。

## 额外端点说明

### `/health/live`
只表示当前适配器进程活着。

### `/health/ready`
表示适配器能否访问上游 OpenAI 兼容服务。

### `/metrics`
输出 Prometheus 风格文本指标，方便接入监控。

### `count_tokens`
这里仍然是**兼容用途的本地估算**，不是 Anthropic 官方精确计费口径。

默认会返回：

```text
x-token-count-estimated: true
```

## 注意事项

### 1. 这不是 Anthropic 全特性代理

当前重点是兼容 Claude Code 常用链路与 Anthropic Messages API 的核心能力。

像这些 Anthropic 专有高级特性，目前仍是“最佳努力兼容”而不是完整复刻：

- prompt caching
- extended thinking
- 某些更复杂的 document / multimodal block

### 2. 不同 OpenAI 兼容服务会有细节差异

有些网关支持：

- `max_tokens`
- `max_completion_tokens`
- `parallel_tool_calls`
- 特定 vendor headers

你可以通过：

- `openai.default_headers`
- `model_map.*.extra_headers`
- `model_map.*.extra_body`

来做补齐。

### 3. 流式工具调用已经比 v1 更实时

但不同上游对 SSE 中 `tool_calls` 增量的输出细节不完全一致。若某个兼容网关实现比较奇怪，仍可能需要按该网关再做细调。

## 项目结构

```text
anthropic_openai_adapter/
├── app.py
├── config.example.yaml
├── config.yaml
├── requirements.txt
├── Dockerfile
└── README.md
```

## 建议的下一步

如果你准备正式跑生产流量，建议继续补：

- 自动化测试
- Docker Compose / systemd 部署样例
- 访问日志脱敏
- 更细的上游兼容模式开关
