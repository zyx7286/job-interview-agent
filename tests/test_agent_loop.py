import asyncio
import json

from app.agent.loop import AgentEvent, run_agent, to_sse
from app.agent.tools import ToolContext
from app.llm.client import StreamEvent, ToolCall
from app.schemas import BasicInfo, ResumeData

RESUME_TEXT = "使用 Redis 实现分布式锁，解决重复下单问题"


def _ctx(provider=None):
    return ToolContext(
        resume=ResumeData(basic=BasicInfo(name="张三"), skills=["Redis"]),
        resume_text=RESUME_TEXT,
        jd_text="要求熟悉 Redis",
        provider=provider,
    )


class ScriptedProvider:
    """按脚本逐轮返回流式事件，并记录每次调用时看到的 messages。"""

    def __init__(self, scripts):
        self.scripts = scripts
        self.calls = []

    async def stream(self, messages, tools=None, **kwargs):
        idx = len(self.calls)
        self.calls.append(
            {
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "tools": tools,
            }
        )
        script = self.scripts[min(idx, len(self.scripts) - 1)]
        for ev in script:
            yield ev

    async def complete(self, messages, tools=None, **kwargs):  # pragma: no cover
        raise NotImplementedError


async def _collect(gen):
    return [ev async for ev in gen]


def _text_events(text):
    return [StreamEvent(type="token", text=ch) for ch in text] + [StreamEvent(type="done")]


# ---------- 基本流程 ----------
def test_direct_answer_without_tools():
    provider = ScriptedProvider([_text_events("你好，我是面试官")])
    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "开始"}], _ctx(), provider=provider)))

    assert [e.type for e in events][-1] == "done"
    assert "".join(e.text for e in events if e.type == "token") == "你好，我是面试官"
    assert not any(e.type == "tool_call" for e in events)
    assert len(provider.calls) == 1
    # 第一次调用时就把工具 schema 传给了模型
    tool_names = {t["function"]["name"] for t in provider.calls[0]["tools"]}
    assert {"search_text", "get_resume_section", "score_answer", "save_note", "search_questions"} <= tool_names


def test_tool_call_then_final_answer():
    provider = ScriptedProvider(
        [
            [StreamEvent(type="tool_calls", tool_calls=[ToolCall(id="call_1", name="search_text", arguments='{"query":"Redis 分布式锁","source":"resume"}')]), StreamEvent(type="done")],
            _text_events("根据你的简历，你用过 Redis 分布式锁。"),
        ]
    )

    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "讲讲 Redis"}], _ctx(), provider=provider)))

    types = [e.type for e in events]
    assert types.count("tool_call") == 1
    assert types.count("tool_result") == 1
    assert types[-1] == "done"

    call_ev = next(e for e in events if e.type == "tool_call")
    assert call_ev.data == {"id": "call_1", "name": "search_text", "arguments": {"query": "Redis 分布式锁", "source": "resume"}}

    result_ev = next(e for e in events if e.type == "tool_result")
    assert result_ev.data["ok"] is True
    assert result_ev.data["result"]["results"]

    done_ev = events[-1]
    assert done_ev.data["iterations"] == 2
    assert "分布式锁" in done_ev.data["content"]

    # 第二次调用时：历史里应有 assistant(tool_calls) + role=tool 的消息
    msgs = provider.calls[1]["messages"]
    assert msgs[-2]["role"] == "assistant" and msgs[-2]["tool_calls"][0]["function"]["name"] == "search_text"
    assert msgs[-1]["role"] == "tool" and msgs[-1]["tool_call_id"] == "call_1"
    assert "分布式锁" in msgs[-1]["content"]
    assert len(provider.calls) == 2


def test_multiple_tool_calls_in_one_turn():
    provider = ScriptedProvider(
        [
            [
                StreamEvent(
                    type="tool_calls",
                    tool_calls=[
                        ToolCall(id="c1", name="get_resume_section", arguments='{"section":"skills"}'),
                        ToolCall(id="c2", name="save_note", arguments='{"note":"Redis 熟练"}'),
                    ],
                ),
                StreamEvent(type="done"),
            ],
            _text_events("好的"),
        ]
    )
    ctx = _ctx()
    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "开始"}], ctx, provider=provider)))
    assert [e.type for e in events].count("tool_call") == 2
    assert [e.type for e in events].count("tool_result") == 2
    assert ctx.notes == [{"category": "weakness", "note": "Redis 熟练"}]


# ---------- 异常与边界 ----------
def test_tool_error_is_fed_back_and_loop_continues():
    provider = ScriptedProvider(
        [
            [StreamEvent(type="tool_calls", tool_calls=[ToolCall(id="c1", name="get_resume_section", arguments='{"section":"hobbies"}')]), StreamEvent(type="done")],
            _text_events("换个方式回答"),
        ]
    )
    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "x"}], _ctx(), provider=provider)))

    result_ev = next(e for e in events if e.type == "tool_result")
    assert result_ev.data["ok"] is False
    assert "section 不合法" in result_ev.data["result"]["error"]
    assert events[-1].type == "done"
    # 错误信息被回传给了模型
    tool_msg = provider.calls[1]["messages"][-1]
    assert "section 不合法" in tool_msg["content"]


def test_unknown_tool_and_bad_arguments_are_handled():
    provider = ScriptedProvider(
        [
            [
                StreamEvent(
                    type="tool_calls",
                    tool_calls=[
                        ToolCall(id="c1", name="no_such_tool", arguments="{}"),
                        ToolCall(id="c2", name="search_text", arguments="not-json"),
                    ],
                ),
                StreamEvent(type="done"),
            ],
            _text_events("结束"),
        ]
    )
    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "x"}], _ctx(), provider=provider)))
    results = [e for e in events if e.type == "tool_result"]
    assert all(r.data["ok"] is False for r in results)
    assert "未知工具" in results[0].data["result"]["error"]
    assert events[-1].type == "done"


def test_max_iterations_stops_loop():
    loop_script = [
        StreamEvent(type="tool_calls", tool_calls=[ToolCall(id="c", name="get_resume_section", arguments='{"section":"skills"}')]),
        StreamEvent(type="done"),
    ]
    provider = ScriptedProvider([loop_script])
    events = asyncio.run(
        _collect(run_agent([{"role": "user", "content": "x"}], _ctx(), provider=provider, max_iterations=3))
    )
    assert len(provider.calls) == 3
    assert events[-1].type == "error"
    assert "最大推理轮数" in events[-1].data["error"]


def test_llm_exception_yields_error_event(monkeypatch):
    import app.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "LLM_RETRY_WAITS", (0.0, 0.0))

    class BoomProvider:
        async def stream(self, messages, tools=None, **kwargs):
            raise RuntimeError("网络断了")
            yield  # pragma: no cover

        async def complete(self, messages, tools=None, **kwargs):  # pragma: no cover
            raise NotImplementedError

    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "x"}], _ctx(), provider=BoomProvider())))
    assert [e.type for e in events].count("retry") == 2
    assert events[-1].type == "error"
    assert "网络断了" in events[-1].data["error"]


def test_original_messages_not_mutated():
    provider = ScriptedProvider(
        [
            [StreamEvent(type="tool_calls", tool_calls=[ToolCall(id="c1", name="save_note", arguments='{"note":"n"}')]), StreamEvent(type="done")],
            _text_events("完成"),
        ]
    )
    messages = [{"role": "user", "content": "开始"}]
    asyncio.run(_collect(run_agent(messages, _ctx(), provider=provider)))
    assert messages == [{"role": "user", "content": "开始"}]


# ---------- SSE 序列化 ----------
def test_retry_on_rate_limit_then_success(monkeypatch):
    import app.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "LLM_RETRY_WAITS", (0.0, 0.0))

    class FlakyProvider:
        def __init__(self):
            self.calls = 0

        async def stream(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Error code: 429 - 速率限制")
            for ev in _text_events("重试成功"):
                yield ev

        async def complete(self, messages, tools=None, **kwargs):  # pragma: no cover
            raise NotImplementedError

    provider = FlakyProvider()
    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "x"}], _ctx(), provider=provider)))
    types = [e.type for e in events]
    assert types[0] == "retry"
    assert "模型服务繁忙" in events[0].data["message"]
    assert types[-1] == "done"
    assert provider.calls == 2
    assert "".join(e.text for e in events if e.type == "token") == "重试成功"


def test_no_retry_after_tokens_started():
    class PartialFailProvider:
        def __init__(self):
            self.calls = 0

        async def stream(self, messages, tools=None, **kwargs):
            self.calls += 1
            yield StreamEvent(type="token", text="已经开始输出")
            raise RuntimeError("连接中断")

        async def complete(self, messages, tools=None, **kwargs):  # pragma: no cover
            raise NotImplementedError

    provider = PartialFailProvider()
    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "x"}], _ctx(), provider=provider)))
    assert events[-1].type == "error"
    assert provider.calls == 1  # 已经流出了文字就不再重试，避免重复内容


def test_to_sse():
    s = to_sse(AgentEvent(type="token", text="你好"))
    assert s.startswith("event: token\ndata: ")
    payload = json.loads(s.split("data: ", 1)[1].strip())
    assert payload == {"type": "token", "text": "你好"}
    assert s.endswith("\n\n")

    s2 = to_sse(AgentEvent(type="tool_call", data={"id": "c1", "name": "search_text", "arguments": {"query": "x"}}))
    assert "event: tool_call" in s2
    assert json.loads(s2.split("data: ", 1)[1].strip())["name"] == "search_text"


def test_non_retryable_error_fails_fast(monkeypatch):
    """401 鉴权失败这类错误重试没有意义，应立即报错而不是等待 30 秒。"""
    import app.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "LLM_RETRY_WAITS", (10.0, 20.0))  # 若误重试，测试会明显变慢/事件数不对

    class AuthError(Exception):
        status_code = 401

    class BadKeyProvider:
        def __init__(self):
            self.calls = 0

        async def stream(self, messages, tools=None, **kwargs):
            self.calls += 1
            raise AuthError("Error code: 401 - Invalid API key")
            yield  # pragma: no cover

        async def complete(self, messages, tools=None, **kwargs):  # pragma: no cover
            raise NotImplementedError

    provider = BadKeyProvider()
    events = asyncio.run(_collect(run_agent([{"role": "user", "content": "x"}], _ctx(), provider=provider)))
    assert provider.calls == 1
    assert [e.type for e in events] == ["error"]
