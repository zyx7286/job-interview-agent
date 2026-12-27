"""LLM 调用层：Provider 抽象 + OpenAI 兼容实现（默认 DeepSeek）。

设计目标：
- 上层（Agent / Service）只依赖 LLMProvider 协议，不关心底层是哪家模型；
- 以后要接 Claude，只需新增一个实现类并在 get_provider 里注册；
- 支持普通调用、流式调用、工具调用（function calling）与 token 用量统计。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

from openai import AsyncOpenAI

from app.config import settings


# ---------- 数据结构 ----------
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # 原始 JSON 字符串，由执行方负责解析与校验


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""


@dataclass
class StreamEvent:
    """流式事件：token 增量 / 工具调用 / 结束。"""

    type: str  # "token" | "tool_calls" | "done"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


class LLMProvider(Protocol):
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResponse: ...

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]: ...


# ---------- OpenAI 兼容实现（DeepSeek / 通义 / OpenAI 等） ----------
class OpenAICompatibleProvider:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        disable_thinking: bool = True,
    ):
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY 未配置。请在项目根目录创建 .env（参考 .env.example）并填入你的 API Key。"
            )
        self.model = model
        self._is_zhipu = "bigmodel.cn" in base_url
        self._disable_thinking = disable_thinking
        # 内部重试交给上层统一处理，避免 SDK 短时间连续重试放大限流
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=1
        )

    def _extra_body(self) -> dict[str, Any] | None:
        """智谱较新模型：关闭思考模式，减少 token 消耗和响应时间，降低触发限流的概率。

        老模型（如 glm-4-flash-250414）不支持 thinking 参数，不能传。
        """
        if not (self._is_zhipu and self._disable_thinking):
            return None
        m = self.model.lower()
        if m.startswith(("glm-4.5", "glm-4.6", "glm-4.7", "glm-5")):
            return {"thinking": {"type": "disabled"}}
        return None

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        params: dict[str, Any] = {
            "model": kwargs.pop("model", self.model),
            "messages": messages,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = kwargs.pop("tool_choice", "auto")
        params.update(kwargs)
        extra = self._extra_body()
        if extra:
            params["extra_body"] = {**extra, **(params.get("extra_body") or {})}

        resp = await self._client.chat.completions.create(**params)
        choice = resp.choices[0]
        msg = choice.message

        tool_calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments or "{}",
                )
            )

        usage = {}
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }

        return LLMResponse(
            content=msg.content or "",
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=choice.finish_reason or "",
        )

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        params: dict[str, Any] = {
            "model": kwargs.pop("model", self.model),
            "messages": messages,
            "stream": True,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = kwargs.pop("tool_choice", "auto")
        params.update(kwargs)
        extra = self._extra_body()
        if extra:
            params["extra_body"] = {**extra, **(params.get("extra_body") or {})}

        # 按 index 累积流式返回的工具调用分片
        pending: dict[int, dict[str, str]] = {}
        usage: dict[str, int] = {}

        stream = await self._client.chat.completions.create(**params)
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            if delta.content:
                yield StreamEvent(type="token", text=delta.content)

            for tc in delta.tool_calls or []:
                slot = pending.setdefault(
                    tc.index, {"id": "", "name": "", "arguments": ""}
                )
                if tc.id:
                    slot["id"] = tc.id
                if tc.function:
                    if tc.function.name:
                        slot["name"] += tc.function.name
                    if tc.function.arguments:
                        slot["arguments"] += tc.function.arguments

        tool_calls = [
            ToolCall(id=slot["id"], name=slot["name"], arguments=slot["arguments"] or "{}")
            for _, slot in sorted(pending.items())
        ]
        if tool_calls:
            yield StreamEvent(type="tool_calls", tool_calls=tool_calls)
        yield StreamEvent(type="done", usage=usage)


# ---------- 工厂 ----------
_provider: LLMProvider | None = None


def get_provider() -> LLMProvider:
    """按配置创建并缓存 Provider 实例。"""
    global _provider
    if _provider is None:
        if settings.llm_provider == "openai_compatible":
            _provider = OpenAICompatibleProvider(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                timeout=settings.llm_timeout_seconds,
                disable_thinking=settings.llm_disable_thinking,
            )
        else:
            raise RuntimeError(f"暂不支持的 LLM_PROVIDER: {settings.llm_provider}")
    return _provider


def is_rate_limit_error(exc: Exception) -> bool:
    """判断异常是否属于限流 / 访问量过大（429）。"""
    if getattr(exc, "status_code", None) == 429:
        return True
    text = str(exc)
    return "429" in text or "速率限制" in text or "访问量过大" in text


def is_timeout_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    return "timeout" in name or "timed out" in str(exc).lower()


def is_retryable_error(exc: Exception) -> bool:
    """判断异常是否值得重试：限流、超时、连接类错误才重试；
    401/403/400 这类参数或鉴权错误重试没有意义，应立即报错。"""
    if is_rate_limit_error(exc) or is_timeout_error(exc):
        return True
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        "connection" in name
        or "connect" in text
        or "network" in text
        or "remoteprotocol" in name
        or "网络" in text
        or "连接" in text
        or "超时" in text
    )


def friendly_llm_error(exc: Exception) -> str:
    """把底层异常转成给用户看的中文提示。"""
    if is_rate_limit_error(exc):
        return "模型服务繁忙（访问量过大），请稍后再试"
    if is_timeout_error(exc):
        return "模型响应超时，请稍后再试"
    return f"LLM 调用失败：{exc}"


def parse_tool_arguments(raw: str) -> dict[str, Any]:
    """安全解析工具参数：解析失败返回空字典，由调用方决定如何处理。"""
    try:
        data = json.loads(raw) if raw else {}
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}
