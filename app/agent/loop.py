"""ReAct 循环：思考（调 LLM）→ 行动（执行工具）→ 观察（工具结果回填）→ 直到给出最终回答。

对外接口：
- run_agent(messages, ctx, provider=None, max_iterations=6) -> AsyncIterator[AgentEvent]
- to_sse(event) -> str            把事件格式化成 SSE 文本（供后续接口使用）
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from app.agent.tools import ToolContext, ToolError, execute_tool, tool_schemas
from app.llm.client import (
    LLMProvider,
    ToolCall,
    friendly_llm_error,
    get_provider,
    is_retryable_error,
    parse_tool_arguments,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 6
# 模型调用失败（限流 / 超时 / 网络）时，重试前的等待秒数
LLM_RETRY_WAITS = (10.0, 20.0)


@dataclass
class AgentEvent:
    """Agent 执行过程中产出的事件，供上层转成 SSE 或做断言。"""

    type: str  # "token" | "tool_call" | "tool_result" | "done" | "error"
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)


def to_sse(event: AgentEvent) -> str:
    """把事件序列化成 SSE 格式（text/event-stream）。"""
    payload = {"type": event.type}
    if event.text:
        payload["text"] = event.text
    payload.update(event.data)
    return f"event: {event.type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _assistant_message(content: str, tool_calls: list[ToolCall]) -> dict[str, Any]:
    """构造 OpenAI 格式的 assistant 消息（带工具调用）。"""
    return {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in tool_calls
        ],
    }


def _tool_message(tool_call_id: str, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": json.dumps(result, ensure_ascii=False),
    }


async def run_agent(
    messages: list[dict[str, Any]],
    ctx: ToolContext,
    provider: LLMProvider | None = None,
    tools: list[dict[str, Any]] | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> AsyncIterator[AgentEvent]:
    """执行 ReAct 循环并逐步产出事件。

    messages 只在函数内部被复制、追加，不会修改调用方传入的列表。
    """
    provider = provider or get_provider()
    schemas = tools if tools is not None else tool_schemas()
    history: list[dict[str, Any]] = [dict(m) for m in messages]

    for iteration in range(1, max_iterations + 1):
        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        # 1. 思考：调用 LLM（流式）；失败（限流/超时）自动等待重试
        for attempt in range(len(LLM_RETRY_WAITS) + 1):
            content_parts = []
            tool_calls = []
            started = False
            try:
                async for ev in provider.stream(history, tools=schemas):
                    if ev.type == "token" and ev.text:
                        started = True
                        content_parts.append(ev.text)
                        yield AgentEvent(type="token", text=ev.text)
                    elif ev.type == "tool_calls":
                        tool_calls.extend(ev.tool_calls)
                    elif ev.type == "done":
                        break
                break  # 本轮 LLM 调用成功
            except Exception as e:
                friendly = friendly_llm_error(e)
                can_retry = (
                    (not started)
                    and attempt < len(LLM_RETRY_WAITS)
                    and is_retryable_error(e)
                )
                if can_retry:
                    wait = LLM_RETRY_WAITS[attempt]
                    logger.warning(
                        "第 %d 轮调用 LLM 失败（%s），%.0f 秒后重试",
                        iteration,
                        friendly,
                        wait,
                    )
                    yield AgentEvent(
                        type="retry",
                        data={"wait_seconds": wait, "message": friendly, "iteration": iteration},
                    )
                    await asyncio.sleep(wait)
                    continue
                logger.exception("第 %d 轮调用 LLM 失败", iteration)
                yield AgentEvent(
                    type="error",
                    data={"error": friendly, "iteration": iteration},
                )
                return

        content = "".join(content_parts)

        # 2. 没有工具调用 → 最终回答，结束
        if not tool_calls:
            yield AgentEvent(
                type="done",
                data={"iterations": iteration, "content": content},
            )
            return

        # 3. 行动：逐个执行工具，结果回填到消息历史
        history.append(_assistant_message(content, tool_calls))
        for tc in tool_calls:
            args = parse_tool_arguments(tc.arguments)
            yield AgentEvent(
                type="tool_call",
                data={"id": tc.id, "name": tc.name, "arguments": args},
            )
            try:
                result = await execute_tool(tc.name, args, ctx)
                ok, payload = True, result
            except ToolError as e:
                ok, payload = False, {"error": str(e)}
            except Exception as e:  # 工具内部未预期异常，同样回传给模型，避免整个循环崩掉
                logger.exception("工具 %s 执行异常", tc.name)
                ok, payload = False, {"error": f"工具执行异常：{e}"}

            yield AgentEvent(
                type="tool_result",
                data={"id": tc.id, "name": tc.name, "ok": ok, "result": payload},
            )
            history.append(_tool_message(tc.id, payload))

    # 4. 超过最大轮数
    logger.warning("Agent 达到最大推理轮数 %d", max_iterations)
    yield AgentEvent(
        type="error",
        data={"error": f"已达到最大推理轮数（{max_iterations}），已停止", "iteration": max_iterations},
    )
