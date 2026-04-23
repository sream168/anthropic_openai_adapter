from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import threading
import time
import uuid
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse, PlainTextResponse

try:
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover
    tiktoken = None


APP_NAME = "anthropic-openai-adapter"
APP_VERSION = "2.0.0"
DEFAULT_CONFIG_PATH = os.getenv("ADAPTER_CONFIG", "./config.yaml")
LOGGER = logging.getLogger(APP_NAME)


# ---------------------------
# Utility helpers
# ---------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def gen_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def safe_json_loads(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return {"_raw": text}


def coalesce(*values: Any, default: Any = None) -> Any:
    for value in values:
        if value is not None:
            return value
    return default


def as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        block_type = value.get("type")
        if block_type == "text":
            return str(value.get("text", ""))
        if block_type == "tool_result":
            return flatten_text(value.get("content"))
        if block_type == "tool_use":
            return json_dumps({
                "id": value.get("id"),
                "name": value.get("name"),
                "input": value.get("input", {}),
            })
        if block_type == "image":
            return "[image]"
        if block_type == "document":
            return "[document]"
        if "text" in value:
            return flatten_text(value.get("text"))
        return json_dumps(value)
    if isinstance(value, list):
        return "\n".join(part for part in (flatten_text(v) for v in value) if part)
    return str(value)


# ---------------------------
# Configuration
# ---------------------------

@dataclass
class ModelTarget:
    upstream_model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    extra_body: Dict[str, Any] = field(default_factory=dict)
    extra_headers: Dict[str, str] = field(default_factory=dict)


@dataclass
class TrimConfig:
    enabled: bool = False
    max_tokens_override: Optional[int] = None
    history_pairs_keep: Optional[int] = None
    allowed_tools: List[str] = field(default_factory=list)


@dataclass
class OpenAIConfig:
    base_url: str
    chat_completions_path: str = "/v1/chat/completions"
    models_path: str = "/v1/models"
    api_key: Optional[str] = None
    proxy: Optional[str] = None
    timeout_seconds: float = 180.0
    connect_timeout_seconds: float = 30.0
    read_timeout_seconds: float = 180.0
    write_timeout_seconds: float = 180.0
    max_connections: int = 200
    max_keepalive_connections: int = 50
    retries: int = 2
    retry_backoff_seconds: float = 0.8
    retry_backoff_max_seconds: float = 8.0
    retry_jitter_seconds: float = 0.3
    retry_status_codes: List[int] = field(default_factory=lambda: [408, 409, 425, 429, 500, 502, 503, 504])
    verify_ssl: bool = True
    trust_env: bool = True
    default_headers: Dict[str, str] = field(default_factory=dict)
    forward_request_headers: List[str] = field(default_factory=lambda: ["x-trace-id", "traceparent", "tracestate"])


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"
    api_keys: List[str] = field(default_factory=list)
    allow_origins: List[str] = field(default_factory=lambda: ["*"])
    enable_metrics: bool = True


@dataclass
class HealthConfig:
    upstream_readiness_check: bool = True
    readiness_timeout_seconds: float = 5.0


@dataclass
class TokenCountConfig:
    strategy: str = "estimate"
    return_estimated_header: bool = True


@dataclass
class AppConfig:
    server: ServerConfig
    openai: OpenAIConfig
    trim: TrimConfig
    health: HealthConfig
    token_count: TokenCountConfig
    model_map: Dict[str, ModelTarget]


# ---------------------------
# Metrics
# ---------------------------

class Metrics:
    def __init__(self) -> None:
        self._counter = Counter()
        self._lock = threading.Lock()

    def inc(self, name: str, amount: int = 1, **labels: str) -> None:
        key = self._key(name, labels)
        with self._lock:
            self._counter[key] += amount

    def observe_ms(self, name: str, value_ms: int, **labels: str) -> None:
        bucket_labels = dict(labels)
        bucket_labels["bucket"] = self._ms_bucket(value_ms)
        self.inc(name, **bucket_labels)

    def render_prometheus(self) -> str:
        lines = [
            "# HELP adapter_counter Generic adapter counters.",
            "# TYPE adapter_counter counter",
        ]
        with self._lock:
            items = list(self._counter.items())
        for (name, labels_tuple), value in sorted(items, key=lambda item: (item[0][0], item[0][1])):
            labels_str = self._labels_to_str(dict(labels_tuple))
            lines.append(f'{name}{labels_str} {value}')
        return "\n".join(lines) + "\n"

    def _key(self, name: str, labels: Dict[str, str]) -> Tuple[str, Tuple[Tuple[str, str], ...]]:
        label_pairs = tuple(sorted((str(k), str(v)) for k, v in labels.items()))
        return name, label_pairs

    def _labels_to_str(self, labels: Dict[str, str]) -> str:
        if not labels:
            return ""
        serialized = ",".join(f'{k}="{str(v).replace("\\", "\\\\").replace("\"", "\\\"")}"' for k, v in sorted(labels.items()))
        return "{" + serialized + "}"

    def _ms_bucket(self, value_ms: int) -> str:
        if value_ms < 100:
            return "lt_100"
        if value_ms < 500:
            return "lt_500"
        if value_ms < 1000:
            return "lt_1000"
        if value_ms < 5000:
            return "lt_5000"
        return "gte_5000"


METRICS = Metrics()


# ---------------------------
# Token estimation
# ---------------------------

class TokenEstimator:
    def __init__(self) -> None:
        self._encodings: Dict[str, Any] = {}

    def _get_encoding(self, model: str):
        if tiktoken is None:
            return None
        if model in self._encodings:
            return self._encodings[model]
        encoding = None
        try:
            encoding = tiktoken.encoding_for_model(model)
        except Exception:
            pass
        if encoding is None:
            for fallback in ("o200k_base", "cl100k_base"):
                try:
                    encoding = tiktoken.get_encoding(fallback)
                    break
                except Exception:
                    continue
        self._encodings[model] = encoding
        return encoding

    def count_text(self, text: str, model: str) -> int:
        if not text:
            return 0
        encoding = self._get_encoding(model)
        if encoding is None:
            return max(1, math.ceil(len(text) / 4))
        return len(encoding.encode(text))

    def count_openai_chat_payload(self, payload: Dict[str, Any], model: str) -> int:
        total = 0
        for message in payload.get("messages", []):
            total += 4
            total += self.count_text(str(message.get("role", "")), model)
            total += self.count_text(self._serialize_content(message.get("content")), model)
            if message.get("name"):
                total += self.count_text(str(message["name"]), model)
            for tool_call in message.get("tool_calls", []) or []:
                total += self.count_text(json_dumps(tool_call), model)
            if message.get("tool_call_id"):
                total += self.count_text(str(message["tool_call_id"]), model)
        for tool in payload.get("tools", []) or []:
            total += self.count_text(json_dumps(tool), model)
        if payload.get("response_format"):
            total += self.count_text(json_dumps(payload["response_format"]), model)
        if payload.get("stop"):
            total += self.count_text(json_dumps(payload["stop"]), model)
        return total + 2

    def _serialize_content(self, content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
                    else:
                        parts.append(json_dumps(item))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        if isinstance(content, dict):
            return json_dumps(content)
        return str(content)


TOKEN_ESTIMATOR = TokenEstimator()


# ---------------------------
# Adapter state
# ---------------------------

class AdapterState:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client: Optional[httpx.AsyncClient] = None

    async def startup(self) -> None:
        timeout = httpx.Timeout(
            timeout=self.config.openai.timeout_seconds,
            connect=self.config.openai.connect_timeout_seconds,
            read=self.config.openai.read_timeout_seconds,
            write=self.config.openai.write_timeout_seconds,
        )
        limits = httpx.Limits(
            max_connections=self.config.openai.max_connections,
            max_keepalive_connections=self.config.openai.max_keepalive_connections,
        )
        self.client = httpx.AsyncClient(
            timeout=timeout,
            limits=limits,
            proxy=self.config.openai.proxy,
            verify=self.config.openai.verify_ssl,
            trust_env=self.config.openai.trust_env,
            follow_redirects=True,
            headers={"User-Agent": f"{APP_NAME}/{APP_VERSION}"},
        )
        LOGGER.info("HTTP client initialized")

    async def shutdown(self) -> None:
        if self.client is not None:
            await self.client.aclose()
            LOGGER.info("HTTP client closed")


# ---------------------------
# Configuration loader
# ---------------------------

def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str) -> AppConfig:
    raw = load_yaml(path)
    server = raw.get("server", {})
    openai_raw = raw.get("openai", {})
    trim_raw = raw.get("prompt_trim", raw.get("trim", {}))
    model_map_raw = raw.get("model_map", {})
    health_raw = raw.get("health", {})
    token_count_raw = raw.get("token_count", {})

    server_cfg = ServerConfig(
        host=server.get("host", "0.0.0.0"),
        port=int(server.get("port", 8080)),
        log_level=str(server.get("log_level", "INFO")).upper(),
        api_keys=list(server.get("api_keys", []) or []),
        allow_origins=list(server.get("allow_origins", ["*"]) or ["*"]),
        enable_metrics=bool(server.get("enable_metrics", True)),
    )

    openai_cfg = OpenAIConfig(
        base_url=str(openai_raw.get("base_url", "")).rstrip("/"),
        chat_completions_path=str(openai_raw.get("chat_completions_path", "/v1/chat/completions")),
        models_path=str(openai_raw.get("models_path", "/v1/models")),
        api_key=openai_raw.get("api_key"),
        proxy=openai_raw.get("proxy"),
        timeout_seconds=float(openai_raw.get("timeout_seconds", 180.0)),
        connect_timeout_seconds=float(openai_raw.get("connect_timeout_seconds", 30.0)),
        read_timeout_seconds=float(openai_raw.get("read_timeout_seconds", 180.0)),
        write_timeout_seconds=float(openai_raw.get("write_timeout_seconds", 180.0)),
        max_connections=int(openai_raw.get("max_connections", 200)),
        max_keepalive_connections=int(openai_raw.get("max_keepalive_connections", 50)),
        retries=int(openai_raw.get("retries", 2)),
        retry_backoff_seconds=float(openai_raw.get("retry_backoff_seconds", 0.8)),
        retry_backoff_max_seconds=float(openai_raw.get("retry_backoff_max_seconds", 8.0)),
        retry_jitter_seconds=float(openai_raw.get("retry_jitter_seconds", 0.3)),
        retry_status_codes=[int(v) for v in list(openai_raw.get("retry_status_codes", [408, 409, 425, 429, 500, 502, 503, 504]))],
        verify_ssl=bool(openai_raw.get("verify_ssl", True)),
        trust_env=bool(openai_raw.get("trust_env", True)),
        default_headers=dict(openai_raw.get("default_headers", {}) or {}),
        forward_request_headers=list(openai_raw.get("forward_request_headers", ["x-trace-id", "traceparent", "tracestate"]) or []),
    )

    trim_cfg = TrimConfig(
        enabled=bool(trim_raw.get("enabled", False)),
        max_tokens_override=trim_raw.get("max_tokens_override"),
        history_pairs_keep=trim_raw.get("history_pairs_keep"),
        allowed_tools=list(trim_raw.get("allowed_tools", []) or []),
    )

    health_cfg = HealthConfig(
        upstream_readiness_check=bool(health_raw.get("upstream_readiness_check", True)),
        readiness_timeout_seconds=float(health_raw.get("readiness_timeout_seconds", 5.0)),
    )

    token_count_cfg = TokenCountConfig(
        strategy=str(token_count_raw.get("strategy", "estimate")),
        return_estimated_header=bool(token_count_raw.get("return_estimated_header", True)),
    )

    model_map: Dict[str, ModelTarget] = {}
    for alias, target in model_map_raw.items():
        target = target or {}
        upstream_model = target.get("upstream_model") or alias
        model_map[alias] = ModelTarget(
            upstream_model=upstream_model,
            api_key=target.get("api_key"),
            base_url=str(target.get("base_url", "")).rstrip("/") or None,
            extra_body=dict(target.get("extra_body", {}) or {}),
            extra_headers=dict(target.get("extra_headers", {}) or {}),
        )

    if not openai_cfg.base_url:
        raise ValueError("openai.base_url is required")

    return AppConfig(
        server=server_cfg,
        openai=openai_cfg,
        trim=trim_cfg,
        health=health_cfg,
        token_count=token_count_cfg,
        model_map=model_map,
    )


CONFIG = load_config(DEFAULT_CONFIG_PATH)
logging.basicConfig(
    level=getattr(logging, CONFIG.server.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
STATE = AdapterState(CONFIG)
app = FastAPI(title=APP_NAME, version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CONFIG.server.allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup() -> None:
    await STATE.startup()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    await STATE.shutdown()


@app.middleware("http")
async def add_request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or gen_id("req")
    request.state.request_id = request_id
    started = time.perf_counter()
    response_status = 500
    try:
        response = await call_next(request)
        response_status = response.status_code
    except Exception:
        METRICS.inc("adapter_requests_total", method=request.method, path=request.url.path, status="500")
        LOGGER.exception("Unhandled error request_id=%s path=%s", request_id, request.url.path)
        raise
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    response.headers["x-request-id"] = request_id
    response.headers["x-adapter-version"] = APP_VERSION
    METRICS.inc("adapter_requests_total", method=request.method, path=request.url.path, status=str(response_status))
    METRICS.observe_ms("adapter_request_latency_ms_bucket", elapsed_ms, method=request.method, path=request.url.path)
    LOGGER.info(
        "%s %s -> %s (%sms) request_id=%s",
        request.method,
        request.url.path,
        response_status,
        elapsed_ms,
        request_id,
    )
    return response


# ---------------------------
# Auth and health
# ---------------------------

async def verify_incoming_auth(request: Request) -> Optional[JSONResponse]:
    accepted = CONFIG.server.api_keys
    if not accepted:
        return None
    bearer = request.headers.get("authorization", "")
    x_api_key = request.headers.get("x-api-key", "")
    token = ""
    if bearer.lower().startswith("bearer "):
        token = bearer[7:].strip()
    elif x_api_key:
        token = x_api_key.strip()
    if token and token in accepted:
        return None
    return anthropic_error_response(
        "Invalid adapter API key.",
        error_type="authentication_error",
        status_code=401,
    )


async def upstream_ready_check() -> Tuple[bool, str]:
    if not CONFIG.health.upstream_readiness_check:
        return True, "skipped"
    assert STATE.client is not None
    url = build_upstream_url(ModelTarget(upstream_model="health-check"), CONFIG.openai.models_path)
    try:
        timeout = httpx.Timeout(CONFIG.health.readiness_timeout_seconds)
        response = await STATE.client.get(url, headers=build_upstream_headers(ModelTarget(upstream_model="health-check"), "health-check"), timeout=timeout)
        if response.status_code < 500:
            return True, f"upstream status={response.status_code}"
        return False, f"upstream status={response.status_code}"
    except Exception as exc:
        return False, f"upstream unreachable: {exc}"


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/anthropic", methods=["GET", "HEAD"], include_in_schema=False)
async def root(_: Request) -> Response:
    return JSONResponse({
        "name": APP_NAME,
        "version": APP_VERSION,
        "status": "ok",
        "time": utc_now_iso(),
    })


@app.api_route("/health", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/anthropic/health", methods=["GET", "HEAD"], include_in_schema=False)
async def health(_: Request) -> Response:
    ok, detail = await upstream_ready_check()
    status_code = 200 if ok else 503
    return JSONResponse({"status": "ok" if ok else "degraded", "time": utc_now_iso(), "detail": detail}, status_code=status_code)


@app.api_route("/health/live", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/anthropic/health/live", methods=["GET", "HEAD"], include_in_schema=False)
async def health_live(_: Request) -> Response:
    return JSONResponse({"status": "ok", "time": utc_now_iso()})


@app.api_route("/health/ready", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/anthropic/health/ready", methods=["GET", "HEAD"], include_in_schema=False)
async def health_ready(_: Request) -> Response:
    ok, detail = await upstream_ready_check()
    status_code = 200 if ok else 503
    return JSONResponse({"status": "ready" if ok else "not_ready", "time": utc_now_iso(), "detail": detail}, status_code=status_code)


@app.get("/metrics", include_in_schema=False)
async def metrics(_: Request) -> Response:
    if not CONFIG.server.enable_metrics:
        return PlainTextResponse("metrics disabled\n", status_code=404)
    return PlainTextResponse(METRICS.render_prometheus(), media_type="text/plain; version=0.0.4")


@app.api_route("/v1/messages", methods=["HEAD"], include_in_schema=False)
@app.api_route("/anthropic/v1/messages", methods=["HEAD"], include_in_schema=False)
@app.api_route("/v1/messages/count_tokens", methods=["HEAD"], include_in_schema=False)
@app.api_route("/anthropic/v1/messages/count_tokens", methods=["HEAD"], include_in_schema=False)
@app.api_route("/v1/models", methods=["HEAD"], include_in_schema=False)
@app.api_route("/anthropic/v1/models", methods=["HEAD"], include_in_schema=False)
async def head_compat(_: Request) -> Response:
    return Response(status_code=200)


# ---------------------------
# Basic validation
# ---------------------------

def validate_anthropic_messages_body(body: Dict[str, Any]) -> None:
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    if not body.get("model"):
        raise ValueError("model is required")
    if "messages" in body and not isinstance(body.get("messages"), list):
        raise ValueError("messages must be a list")
    if body.get("tools") is not None and not isinstance(body.get("tools"), list):
        raise ValueError("tools must be a list")
    if body.get("max_tokens") is not None:
        try:
            if int(body["max_tokens"]) <= 0:
                raise ValueError("max_tokens must be > 0")
        except Exception as exc:
            raise ValueError("max_tokens must be an integer") from exc


# ---------------------------
# Routes
# ---------------------------

@app.get("/v1/models", include_in_schema=False)
@app.get("/anthropic/v1/models", include_in_schema=False)
async def list_models(request: Request) -> Response:
    auth_error = await verify_incoming_auth(request)
    if auth_error:
        return auth_error

    aliases = sorted(CONFIG.model_map.keys())
    if not aliases:
        aliases = ["claude-compatible"]

    data = [
        {
            "type": "model",
            "id": alias,
            "display_name": alias,
            "created_at": utc_now_iso(),
        }
        for alias in aliases
    ]
    return JSONResponse(
        {
            "data": data,
            "has_more": False,
            "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None,
        }
    )


@app.post("/v1/messages", include_in_schema=False)
@app.post("/anthropic/v1/messages", include_in_schema=False)
async def create_message(request: Request) -> Response:
    auth_error = await verify_incoming_auth(request)
    if auth_error:
        return auth_error
    try:
        body = await request.json()
    except Exception:
        return anthropic_error_response(
            "Request body must be valid JSON.",
            error_type="invalid_request_error",
            status_code=400,
        )

    try:
        validate_anthropic_messages_body(body)
        prepared_body, removed_tool_ids = prepare_anthropic_body(body, CONFIG)
        target = resolve_model_target(prepared_body.get("model"), CONFIG)
        openai_payload, input_tokens_est = anthropic_to_openai_payload(prepared_body, target, removed_tool_ids)
    except Exception as exc:
        LOGGER.exception("Failed to convert request")
        return anthropic_error_response(str(exc), error_type="invalid_request_error", status_code=400)

    if prepared_body.get("stream"):
        METRICS.inc("adapter_stream_requests_total", mode="messages")
        stream = translate_stream(
            incoming_request=request,
            prepared_body=prepared_body,
            openai_payload=openai_payload,
            target=target,
            input_tokens_est=input_tokens_est,
            request_id=request.state.request_id,
        )
        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    upstream = await send_openai_json(request, openai_payload, target, request.state.request_id)
    if isinstance(upstream, JSONResponse):
        return upstream
    anthropic_response = openai_response_to_anthropic(
        upstream_json=upstream,
        requested_model=prepared_body.get("model") or target.upstream_model,
        input_tokens_est=input_tokens_est,
    )
    response = JSONResponse(anthropic_response)
    if CONFIG.token_count.return_estimated_header:
        response.headers["x-token-count-estimated"] = "true"
    return response


@app.post("/v1/messages/count_tokens", include_in_schema=False)
@app.post("/anthropic/v1/messages/count_tokens", include_in_schema=False)
async def count_tokens(request: Request) -> Response:
    auth_error = await verify_incoming_auth(request)
    if auth_error:
        return auth_error
    try:
        body = await request.json()
    except Exception:
        return anthropic_error_response(
            "Request body must be valid JSON.",
            error_type="invalid_request_error",
            status_code=400,
        )
    try:
        validate_anthropic_messages_body(body)
        prepared_body, removed_tool_ids = prepare_anthropic_body(body, CONFIG)
        target = resolve_model_target(prepared_body.get("model"), CONFIG)
        openai_payload, input_tokens_est = anthropic_to_openai_payload(prepared_body, target, removed_tool_ids)
        token_count = estimate_token_count(prepared_body, openai_payload, target, input_tokens_est)
    except Exception as exc:
        return anthropic_error_response(str(exc), error_type="invalid_request_error", status_code=400)
    response = JSONResponse({"input_tokens": token_count})
    if CONFIG.token_count.return_estimated_header:
        response.headers["x-token-count-estimated"] = "true"
    return response


# ---------------------------
# Upstream requests
# ---------------------------

def should_retry_status(status_code: int) -> bool:
    return status_code in set(CONFIG.openai.retry_status_codes)


async def send_openai_json(
    incoming_request: Request,
    payload: Dict[str, Any],
    target: ModelTarget,
    request_id: str,
) -> Dict[str, Any] | JSONResponse:
    assert STATE.client is not None
    url = build_upstream_url(target, CONFIG.openai.chat_completions_path)
    headers = build_upstream_headers(target, request_id, incoming_request)
    retries = max(CONFIG.openai.retries, 0)
    last_error: Optional[Exception] = None
    last_response: Optional[httpx.Response] = None

    for attempt in range(retries + 1):
        try:
            response = await STATE.client.post(url, json=payload, headers=headers)
            if response.status_code >= 400:
                last_response = response
                if attempt < retries and should_retry_status(response.status_code):
                    METRICS.inc("adapter_upstream_retries_total", reason=f"status_{response.status_code}")
                    await asyncio.sleep(compute_backoff_seconds(attempt))
                    continue
                return await map_upstream_error(response)
            return response.json()
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            METRICS.inc("adapter_upstream_retries_total", reason=exc.__class__.__name__)
            await asyncio.sleep(compute_backoff_seconds(attempt))

    error_message = f"Upstream request failed: {last_error or (last_response.text if last_response is not None else 'unknown error')}"
    return anthropic_error_response(error_message, error_type="api_error", status_code=502)


async def map_upstream_error(response: httpx.Response) -> JSONResponse:
    message = response.text
    try:
        payload = response.json()
        if isinstance(payload, dict):
            if isinstance(payload.get("error"), dict):
                message = payload["error"].get("message") or json_dumps(payload["error"])
            elif payload.get("message"):
                message = str(payload["message"])
    except Exception:
        pass
    error_type = map_status_to_anthropic_error(response.status_code)
    return anthropic_error_response(message, error_type=error_type, status_code=response.status_code)


async def translate_stream(
    incoming_request: Request,
    prepared_body: Dict[str, Any],
    openai_payload: Dict[str, Any],
    target: ModelTarget,
    input_tokens_est: int,
    request_id: str,
) -> AsyncGenerator[bytes, None]:
    assert STATE.client is not None
    url = build_upstream_url(target, CONFIG.openai.chat_completions_path)
    headers = build_upstream_headers(target, request_id, incoming_request)
    headers["Accept"] = "text/event-stream"
    model_name = prepared_body.get("model") or target.upstream_model
    message_id = gen_id("msg")

    initial_message = {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens_est,
            "output_tokens": 0,
        },
    }
    yield sse_event("message_start", {"type": "message_start", "message": initial_message})

    text_block_open = False
    text_block_index: Optional[int] = None
    next_index = 0
    stop_reason = "end_turn"
    completion_text_parts: List[str] = []
    tool_stream_states: Dict[int, Dict[str, Any]] = {}

    try:
        async with STATE.client.stream("POST", url, json=openai_payload, headers=headers) as response:
            if response.status_code >= 400:
                error = await map_upstream_error(response)
                error_payload = json.loads(error.body.decode("utf-8"))
                yield sse_event("error", error_payload)
                return

            async for payload in iterate_sse_json(response):
                if payload is None:
                    continue
                choices = payload.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                finish_reason = choice.get("finish_reason")
                if finish_reason:
                    stop_reason = map_finish_reason(finish_reason)

                delta_content = delta.get("content")
                if isinstance(delta_content, str) and delta_content:
                    if not text_block_open:
                        text_block_index = next_index
                        next_index += 1
                        text_block_open = True
                        yield sse_event(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": text_block_index,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                    completion_text_parts.append(delta_content)
                    yield sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": text_block_index,
                            "delta": {"type": "text_delta", "text": delta_content},
                        },
                    )

                for tool_delta in as_list(delta.get("tool_calls")):
                    raw_index = tool_delta.get("index", 0)
                    try:
                        stream_tool_index = int(raw_index)
                    except Exception:
                        stream_tool_index = 0
                    state = tool_stream_states.setdefault(
                        stream_tool_index,
                        {
                            "block_index": None,
                            "id": tool_delta.get("id") or gen_id("toolu"),
                            "name": tool_delta.get("function", {}).get("name") or "unknown_tool",
                            "arguments": "",
                            "started": False,
                        },
                    )
                    if tool_delta.get("id"):
                        state["id"] = tool_delta["id"]
                    function_delta = tool_delta.get("function") or {}
                    if function_delta.get("name"):
                        state["name"] = function_delta["name"]
                    if not state["started"]:
                        state["block_index"] = next_index
                        next_index += 1
                        state["started"] = True
                        yield sse_event(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": state["block_index"],
                                "content_block": {
                                    "type": "tool_use",
                                    "id": state["id"],
                                    "name": state["name"],
                                    "input": {},
                                },
                            },
                        )
                    if function_delta.get("arguments"):
                        state["arguments"] += function_delta["arguments"]
                        yield sse_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": state["block_index"],
                                "delta": {"type": "input_json_delta", "partial_json": function_delta["arguments"]},
                            },
                        )

            if text_block_open and text_block_index is not None:
                yield sse_event("content_block_stop", {"type": "content_block_stop", "index": text_block_index})

            finalized_tool_calls: List[Dict[str, Any]] = []
            for _, state in sorted(tool_stream_states.items(), key=lambda item: item[0]):
                finalized_tool_calls.append(
                    {"id": state["id"], "name": state["name"], "arguments": state["arguments"]}
                )
                if state.get("started"):
                    yield sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": state["block_index"]},
                    )

            output_tokens = estimate_output_tokens(
                target.upstream_model,
                text="".join(completion_text_parts),
                tool_calls=finalized_tool_calls,
            )
            yield sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": output_tokens},
                },
            )
            yield sse_event("message_stop", {"type": "message_stop"})
    except Exception as exc:
        LOGGER.exception("Streaming failed")
        METRICS.inc("adapter_stream_failures_total", reason=exc.__class__.__name__)
        yield sse_event(
            "error",
            {
                "type": "error",
                "error": {"type": "api_error", "message": f"Streaming failed: {exc}"},
            },
        )


async def iterate_sse_json(response: httpx.Response) -> AsyncGenerator[Optional[Dict[str, Any]], None]:
    event_name: Optional[str] = None
    data_lines: List[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if data_lines:
                data = "\n".join(data_lines)
                data_lines = []
                if data.strip() == "[DONE]":
                    return
                try:
                    yield json.loads(data)
                except json.JSONDecodeError:
                    LOGGER.debug("Ignoring non-JSON SSE payload event=%s data=%s", event_name, data)
            event_name = None
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        data = "\n".join(data_lines)
        if data.strip() != "[DONE]":
            try:
                yield json.loads(data)
            except json.JSONDecodeError:
                LOGGER.debug("Ignoring tail non-JSON SSE payload event=%s data=%s", event_name, data)


# ---------------------------
# Request building and conversion
# ---------------------------

def sse_event(event: str, payload: Dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json_dumps(payload)}\n\n".encode("utf-8")


def build_upstream_url(target: ModelTarget, path: str) -> str:
    base_url = target.base_url or CONFIG.openai.base_url
    if not base_url.endswith("/"):
        base_url = base_url + "/"
    return urljoin(base_url, path.lstrip("/"))


def build_upstream_headers(target: ModelTarget, request_id: str, incoming_request: Optional[Request] = None) -> Dict[str, str]:
    api_key = target.api_key or CONFIG.openai.api_key
    headers = dict(CONFIG.openai.default_headers)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    headers.setdefault("Content-Type", "application/json")
    headers.setdefault("Accept", "application/json")
    headers.setdefault("x-request-id", request_id)
    if incoming_request is not None:
        for name in CONFIG.openai.forward_request_headers:
            value = incoming_request.headers.get(name)
            if value:
                headers[name] = value
    headers.update(target.extra_headers)
    return headers


def resolve_model_target(model_name: Optional[str], config: AppConfig) -> ModelTarget:
    if not model_name:
        raise ValueError("model is required")
    if model_name in config.model_map:
        return config.model_map[model_name]
    return ModelTarget(upstream_model=model_name)


def prepare_anthropic_body(body: Dict[str, Any], config: AppConfig) -> Tuple[Dict[str, Any], set[str]]:
    prepared = deepcopy(body)
    removed_tool_ids: set[str] = set()

    if config.trim.enabled:
        if config.trim.max_tokens_override is not None:
            prepared["max_tokens"] = config.trim.max_tokens_override
        if config.trim.allowed_tools:
            prepared, removed_tool_ids = filter_tools(prepared, set(config.trim.allowed_tools))
        if config.trim.history_pairs_keep is not None:
            prepared = trim_history(prepared, config.trim.history_pairs_keep)
    return prepared, removed_tool_ids


def filter_tools(body: Dict[str, Any], allowed: set[str]) -> Tuple[Dict[str, Any], set[str]]:
    removed_tool_ids: set[str] = set()
    tools = body.get("tools") or []
    body["tools"] = [tool for tool in tools if tool.get("name") in allowed]

    new_messages: List[Dict[str, Any]] = []
    for message in body.get("messages") or []:
        content = message.get("content")
        if not isinstance(content, list):
            new_messages.append(message)
            continue
        new_blocks: List[Any] = []
        for block in content:
            if not isinstance(block, dict):
                new_blocks.append(block)
                continue
            block_type = block.get("type")
            if block_type == "tool_use" and block.get("name") not in allowed:
                if block.get("id"):
                    removed_tool_ids.add(str(block["id"]))
                continue
            if block_type == "tool_result" and block.get("tool_use_id") in removed_tool_ids:
                continue
            new_blocks.append(block)
        if new_blocks:
            message = deepcopy(message)
            message["content"] = new_blocks
            new_messages.append(message)
    body["messages"] = new_messages

    tool_choice = body.get("tool_choice")
    if isinstance(tool_choice, dict):
        tool_type = tool_choice.get("type")
        if tool_type == "tool" and tool_choice.get("name") not in allowed:
            body["tool_choice"] = {"type": "auto"} if body.get("tools") else {"type": "none"}
        elif tool_type in {"any", "auto"} and not body.get("tools"):
            body["tool_choice"] = {"type": "none"}
    elif body.get("tools") == []:
        body["tool_choice"] = {"type": "none"}
    return body, removed_tool_ids


def trim_history(body: Dict[str, Any], keep_pairs: int) -> Dict[str, Any]:
    if keep_pairs <= 0:
        body["messages"] = []
        return body
    messages = body.get("messages") or []
    user_turn_indices = [
        index
        for index, message in enumerate(messages)
        if message.get("role") == "user" and message_contains_human_text(message)
    ]
    if len(user_turn_indices) <= keep_pairs:
        return body
    start_index = user_turn_indices[-keep_pairs]
    body["messages"] = messages[start_index:]
    return body


def message_contains_human_text(message: Dict[str, Any]) -> bool:
    content = message.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and str(block.get("text", "")).strip():
                return True
    return False


def anthropic_to_openai_payload(
    body: Dict[str, Any],
    target: ModelTarget,
    removed_tool_ids: set[str],
) -> Tuple[Dict[str, Any], int]:
    messages: List[Dict[str, Any]] = []

    system_message = convert_system_to_openai_message(body.get("system"))
    if system_message:
        messages.append(system_message)

    for message in body.get("messages") or []:
        messages.extend(convert_anthropic_message(message, removed_tool_ids))

    openai_payload: Dict[str, Any] = {
        "model": target.upstream_model,
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }

    max_tokens = body.get("max_tokens")
    if max_tokens is not None:
        openai_payload["max_tokens"] = max_tokens

    if body.get("temperature") is not None:
        openai_payload["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        openai_payload["top_p"] = body["top_p"]
    if body.get("stop_sequences"):
        openai_payload["stop"] = body["stop_sequences"]

    tools = convert_tools(body.get("tools") or [])
    if tools:
        openai_payload["tools"] = tools
        openai_payload["parallel_tool_calls"] = False
        tool_choice = convert_tool_choice(body.get("tool_choice"), tools)
        if tool_choice is not None:
            openai_payload["tool_choice"] = tool_choice
    elif body.get("tool_choice"):
        openai_payload["tool_choice"] = "none"

    metadata = body.get("metadata") or {}
    if metadata.get("user_id"):
        openai_payload["user"] = str(metadata["user_id"])

    openai_payload.update(target.extra_body)
    input_tokens_est = TOKEN_ESTIMATOR.count_openai_chat_payload(openai_payload, target.upstream_model)
    return openai_payload, input_tokens_est


def convert_system_to_openai_message(system: Any) -> Optional[Dict[str, Any]]:
    if system is None:
        return None
    if isinstance(system, str):
        return {"role": "system", "content": system}
    if isinstance(system, list):
        parts: List[Dict[str, Any]] = []
        for block in system:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                parts.append({"type": "text", "text": str(block.get("text", ""))})
        if not parts:
            return None
        return {"role": "system", "content": parts if len(parts) > 1 else parts[0]["text"]}
    return {"role": "system", "content": flatten_text(system)}


def convert_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    converted = []
    for tool in tools:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    return converted


def convert_tool_choice(tool_choice: Any, tools: List[Dict[str, Any]]) -> Any:
    if not tool_choice:
        return "auto" if tools else None
    if isinstance(tool_choice, str):
        mapping = {"auto": "auto", "none": "none", "any": "required"}
        return mapping.get(tool_choice, tool_choice)
    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        if choice_type == "auto":
            return "auto"
        if choice_type == "none":
            return "none"
        if choice_type == "any":
            return "required"
        if choice_type == "tool":
            return {
                "type": "function",
                "function": {"name": tool_choice.get("name")},
            }
    return "auto" if tools else None


def convert_anthropic_message(message: Dict[str, Any], removed_tool_ids: set[str]) -> List[Dict[str, Any]]:
    role = message.get("role")
    content = message.get("content")

    if role == "assistant":
        return [convert_assistant_message(content, removed_tool_ids)]
    if role == "user":
        return convert_user_message(content, removed_tool_ids)
    if role == "system":
        return [{"role": "system", "content": flatten_text(content)}]
    return [{"role": role or "user", "content": flatten_text(content)}]


def convert_assistant_message(content: Any, removed_tool_ids: set[str]) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant"}
    if isinstance(content, str):
        message["content"] = content
        return message

    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    for block in content or []:
        if not isinstance(block, dict):
            text_parts.append(str(block))
            continue
        block_type = block.get("type")
        if block_type == "text":
            text_parts.append(str(block.get("text", "")))
        elif block_type == "tool_use":
            if block.get("id") in removed_tool_ids:
                continue
            tool_calls.append(
                {
                    "id": block.get("id") or gen_id("toolu"),
                    "type": "function",
                    "function": {
                        "name": block.get("name", "unknown_tool"),
                        "arguments": json_dumps(block.get("input", {})),
                    },
                }
            )
        elif block_type == "thinking":
            continue
        else:
            text_parts.append(flatten_text(block))

    message["content"] = "\n".join(part for part in text_parts if part) or None
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def convert_user_message(content: Any, removed_tool_ids: set[str]) -> List[Dict[str, Any]]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]

    messages: List[Dict[str, Any]] = []
    pending_parts: List[Dict[str, Any]] = []

    def flush_pending() -> None:
        nonlocal pending_parts
        if not pending_parts:
            return
        if len(pending_parts) == 1 and pending_parts[0].get("type") == "text":
            messages.append({"role": "user", "content": pending_parts[0]["text"]})
        else:
            messages.append({"role": "user", "content": deepcopy(pending_parts)})
        pending_parts = []

    for block in content or []:
        if not isinstance(block, dict):
            pending_parts.append({"type": "text", "text": str(block)})
            continue
        block_type = block.get("type")
        if block_type == "tool_result":
            if block.get("tool_use_id") in removed_tool_ids:
                continue
            flush_pending()
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id") or gen_id("toolu"),
                    "content": serialize_tool_result_content(block.get("content")),
                }
            )
        elif block_type == "text":
            pending_parts.append({"type": "text", "text": str(block.get("text", ""))})
        elif block_type == "image":
            image_url = anthropic_image_block_to_openai(block)
            if image_url:
                pending_parts.append(image_url)
        elif block_type == "document":
            pending_parts.append(
                {
                    "type": "text",
                    "text": "[document content omitted by adapter: upstream /v1/chat/completions usually does not accept Anthropic document blocks directly]",
                }
            )
        else:
            pending_parts.append({"type": "text", "text": flatten_text(block)})

    flush_pending()
    return messages


def anthropic_image_block_to_openai(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    source = block.get("source") or {}
    source_type = source.get("type")
    if source_type == "base64" and source.get("media_type") and source.get("data"):
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:{source['media_type']};base64,{source['data']}"
            },
        }
    if source_type == "url" and source.get("url"):
        return {"type": "image_url", "image_url": {"url": source["url"]}}
    return None


def serialize_tool_result_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
            else:
                text_parts.append(flatten_text(item))
        return "\n".join(part for part in text_parts if part)
    if content is None:
        return ""
    if isinstance(content, (dict, list)):
        return json_dumps(content)
    return str(content)


def openai_response_to_anthropic(
    upstream_json: Dict[str, Any],
    requested_model: str,
    input_tokens_est: int,
) -> Dict[str, Any]:
    choices = upstream_json.get("choices") or []
    if not choices:
        raise ValueError("Upstream response does not contain choices")
    choice = choices[0]
    message = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")
    usage = upstream_json.get("usage") or {}

    content_blocks: List[Dict[str, Any]] = []
    content = message.get("content")
    if isinstance(content, str) and content:
        content_blocks.append({"type": "text", "text": content})
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                content_blocks.append({"type": "text", "text": str(item.get("text", ""))})
            elif item:
                content_blocks.append({"type": "text", "text": flatten_text(item)})

    for tool_call in message.get("tool_calls") or []:
        function = tool_call.get("function") or {}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": tool_call.get("id") or gen_id("toolu"),
                "name": function.get("name", "unknown_tool"),
                "input": safe_json_loads(function.get("arguments") or "{}"),
            }
        )

    input_tokens = int(coalesce(usage.get("prompt_tokens"), input_tokens_est, default=0))
    output_tokens = int(
        coalesce(
            usage.get("completion_tokens"),
            estimate_output_tokens(
                requested_model,
                text=flatten_text(content),
                tool_calls=message.get("tool_calls") or [],
            ),
            default=0,
        )
    )

    return {
        "id": upstream_json.get("id") or gen_id("msg"),
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": map_finish_reason(finish_reason, content_blocks),
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }


# ---------------------------
# Token count and status mapping
# ---------------------------

def estimate_output_tokens(model: str, text: str, tool_calls: List[Any]) -> int:
    tool_blob = json_dumps(tool_calls) if tool_calls else ""
    return TOKEN_ESTIMATOR.count_text(text + tool_blob, model)


def estimate_token_count(
    anthropic_body: Dict[str, Any],
    openai_payload: Dict[str, Any],
    target: ModelTarget,
    input_tokens_est: int,
) -> int:
    strategy = (CONFIG.token_count.strategy or "estimate").lower()
    if strategy == "estimate":
        return input_tokens_est
    if strategy == "anthropic_text":
        system_text = flatten_text(anthropic_body.get("system"))
        message_text = flatten_text(anthropic_body.get("messages"))
        tool_text = flatten_text(anthropic_body.get("tools"))
        return TOKEN_ESTIMATOR.count_text(system_text + "\n" + message_text + "\n" + tool_text, target.upstream_model)
    return TOKEN_ESTIMATOR.count_openai_chat_payload(openai_payload, target.upstream_model)


def map_finish_reason(reason: Optional[str], content_blocks: Optional[List[Dict[str, Any]]] = None) -> str:
    if reason == "length":
        return "max_tokens"
    if reason == "tool_calls":
        return "tool_use"
    if reason == "stop":
        return "end_turn"
    if content_blocks and any(block.get("type") == "tool_use" for block in content_blocks):
        return "tool_use"
    return "end_turn"


def map_status_to_anthropic_error(status_code: int) -> str:
    if status_code == 400:
        return "invalid_request_error"
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 413:
        return "request_too_large"
    if status_code == 429:
        return "rate_limit_error"
    return "api_error"


def compute_backoff_seconds(attempt: int) -> float:
    base = CONFIG.openai.retry_backoff_seconds * (2 ** attempt)
    base = min(base, CONFIG.openai.retry_backoff_max_seconds)
    jitter = random.uniform(0, max(CONFIG.openai.retry_jitter_seconds, 0.0))
    return base + jitter


def anthropic_error_response(message: str, error_type: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "type": "error",
            "error": {
                "type": error_type,
                "message": message,
            },
        },
    )


if __name__ == "__main__":
    import uvicorn

    config_path = Path(DEFAULT_CONFIG_PATH)
    print(f"Using config: {config_path.resolve()}")
    uvicorn.run(
        "app:app",
        host=CONFIG.server.host,
        port=CONFIG.server.port,
        reload=False,
        log_level=CONFIG.server.log_level.lower(),
    )
