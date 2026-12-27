"""结构化解析公共逻辑：LLM 输出 JSON 的清洗、校验、失败重试。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.llm.client import (
    LLMProvider,
    friendly_llm_error,
    get_provider,
    is_rate_limit_error,
    is_retryable_error,
)

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

# 模型返回限流/繁忙（429）时，重试前的等待秒数（依次递增）
RATE_LIMIT_WAITS = (10.0, 20.0)

_is_rate_limit = is_rate_limit_error


def _friendly_call_error(exc: Exception) -> str:
    return friendly_llm_error(exc)


class StructuredParseError(RuntimeError):
    """结构化解析失败（LLM 调用失败或输出始终不合法）。"""


def strip_code_fence(raw: str) -> str:
    """去掉模型可能包裹的 ```json ... ``` 代码块。"""
    s = raw.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else s


def parse_json_object(raw: str) -> dict[str, Any]:
    data = json.loads(strip_code_fence(raw))
    if not isinstance(data, dict):
        raise ValueError("模型返回的不是 JSON 对象")
    return data


async def parse_with_llm(
    text: str,
    *,
    system_prompt: str,
    schema_cls: type[M],
    provider: LLMProvider | None = None,
    max_retries: int = 2,
    content_label: str = "内容",
) -> M:
    """调用 LLM 把文本解析成 schema_cls 对应的结构化对象。

    输出不是合法 JSON 或不符合 Schema 时，把错误信息反馈给模型重试，
    最多重试 max_retries 次；仍失败则抛 StructuredParseError。
    """
    provider = provider or get_provider()
    schema = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"JSON Schema：\n{schema}\n\n{content_label}：\n{text}"},
    ]

    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            response = await provider.complete(messages)
        except Exception as e:
            last_error = _friendly_call_error(e)
            logger.warning(
                "%s 第 %d 次调用失败：%s",
                schema_cls.__name__,
                attempt + 1,
                _friendly_call_error(e),
            )
            if attempt < max_retries and is_retryable_error(e):
                # 限流时等久一点再试；其他可重试异常短暂等待
                wait = (
                    RATE_LIMIT_WAITS[min(attempt, len(RATE_LIMIT_WAITS) - 1)]
                    if _is_rate_limit(e)
                    else 0.5 * (attempt + 1)
                )
                await asyncio.sleep(wait)
                continue
            if not is_retryable_error(e):
                break  # 不可重试的错误（如鉴权失败），立即报错
            continue

        try:
            data = parse_json_object(response.content)
            return schema_cls.model_validate(data)
        except (json.JSONDecodeError, ValueError, ValidationError) as e:
            last_error = str(e)
            logger.warning("%s 第 %d 次输出不合法：%s", schema_cls.__name__, attempt + 1, e)
            if attempt < max_retries:
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "上面的输出不是合法 JSON 或不符合 Schema，"
                            f"错误信息：{e}。请重新只输出一个符合 Schema 的 JSON 对象。"
                        ),
                    }
                )

    raise StructuredParseError(
        f"{schema_cls.__name__} 解析失败（已重试 {max_retries} 次）：{last_error}"
    )
