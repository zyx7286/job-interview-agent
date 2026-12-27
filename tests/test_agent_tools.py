import asyncio
import json

import pytest

from app.agent.tools import (
    ToolContext,
    ToolError,
    execute_tool,
    get_resume_section,
    save_note,
    score_answer,
    search_text,
    tool_schemas,
)
from app.llm.client import LLMResponse
from app.schemas import BasicInfo, JobRequirements, Project, ResumeData

RESUME_TEXT = """## 实习经历
**某某科技有限公司** 后端开发实习生 2025-07 ~ 2025-09
- 参与订单服务重构，将同步扣减库存改为基于 RabbitMQ 的异步处理，接口平均响应时间从 320ms 降到 90ms
- 使用 Redis 实现分布式锁，解决重复下单问题，线上重复订单量下降约 80%

## 技能
- 语言：Python、Java、SQL
- 中间件：Redis、RabbitMQ、MySQL"""

JD_TEXT = """## 任职要求
1. 熟悉 Python 或 Java 至少一门语言
2. 熟悉 Redis，了解常见缓存使用场景
3. 了解消息队列（RabbitMQ / Kafka 等）的基本原理与使用"""


def _ctx(provider=None):
    return ToolContext(
        resume=ResumeData(
            basic=BasicInfo(name="张三"),
            projects=[Project(name="校园二手交易平台", tech_stack=["Python", "Redis"])],
            skills=["Python", "Redis"],
        ),
        resume_text=RESUME_TEXT,
        jd=JobRequirements(title="后端开发实习生", skills_required=["Redis", "Kafka"]),
        jd_text=JD_TEXT,
        provider=provider,
    )


class FakeProvider:
    def __init__(self, content):
        self.content = content
        self.last_messages = None

    async def complete(self, messages, tools=None, **kwargs):
        self.last_messages = messages
        return LLMResponse(content=self.content)

    async def stream(self, messages, tools=None, **kwargs):  # pragma: no cover
        raise NotImplementedError
        yield


# ---------- schema ----------
def test_tool_schemas():
    schemas = tool_schemas()
    names = {s["function"]["name"] for s in schemas}
    assert names == {"search_text", "get_resume_section", "score_answer", "save_note", "search_questions"}
    for s in schemas:
        assert s["type"] == "function"
        fn = s["function"]
        assert fn["description"]
        assert fn["parameters"]["type"] == "object"
        assert fn["parameters"]["required"]


# ---------- search_text ----------
def test_search_text_finds_resume_snippet():
    ctx = _ctx()
    result = asyncio.run(search_text({"query": "Redis 分布式锁", "source": "resume"}, ctx))
    assert result["results"], "应命中 Redis 分布式锁相关句子"
    assert any("分布式锁" in r["text"] for r in result["results"])
    assert all(r["source"] == "resume" for r in result["results"])


def test_search_text_finds_jd_and_respects_source():
    ctx = _ctx()
    res_jd = asyncio.run(search_text({"query": "Kafka"}, ctx))  # 默认 all
    sources = {r["source"] for r in res_jd["results"]}
    assert "jd" in sources and "resume" not in sources

    res_only_resume = asyncio.run(search_text({"query": "Kafka", "source": "resume"}, ctx))
    assert res_only_resume["results"] == []


def test_search_text_english_case_insensitive_and_top_k():
    ctx = _ctx()
    result = asyncio.run(search_text({"query": "rabbitmq", "source": "resume", "top_k": 1}, ctx))
    assert len(result["results"]) == 1
    assert "RabbitMQ" in result["results"][0]["text"]


def test_search_text_validation():
    ctx = _ctx()
    with pytest.raises(ToolError):
        asyncio.run(search_text({"query": ""}, ctx))
    with pytest.raises(ToolError):
        asyncio.run(search_text({"query": "x", "source": "other"}, ctx))
    with pytest.raises(ToolError):
        asyncio.run(search_text({"query": "x", "top_k": "abc"}, ctx))


# ---------- get_resume_section ----------
def test_get_resume_section():
    ctx = _ctx()
    res = asyncio.run(get_resume_section({"section": "projects"}, ctx))
    assert res["projects"][0]["name"] == "校园二手交易平台"

    all_res = asyncio.run(get_resume_section({"section": "all"}, ctx))
    assert all_res["basic"]["name"] == "张三"


def test_get_resume_section_invalid():
    ctx = _ctx()
    with pytest.raises(ToolError) as e:
        asyncio.run(get_resume_section({"section": "hobbies"}, ctx))
    assert "section 不合法" in str(e.value)

    empty_ctx = ToolContext()
    with pytest.raises(ToolError):
        asyncio.run(get_resume_section({"section": "skills"}, empty_ctx))


# ---------- score_answer ----------
def test_score_answer_success_and_records_score():
    payload = {
        "score": 78,
        "strengths": ["提到了异步解耦的收益"],
        "weaknesses": ["没有说明消息丢失如何处理"],
        "feedback": "可以补充可靠投递与幂等设计。",
    }
    provider = FakeProvider(json.dumps(payload, ensure_ascii=False))
    ctx = _ctx(provider=provider)

    res = asyncio.run(
        score_answer(
            {"question": "为什么用消息队列？", "answer": "因为要异步处理。", "criteria": "解耦、削峰、异步"},
            ctx,
        )
    )
    assert res["score"] == 78
    assert res["strengths"] == ["提到了异步解耦的收益"]
    assert len(ctx.scores) == 1 and ctx.scores[0]["question"] == "为什么用消息队列？"

    user_msg = provider.last_messages[1]["content"]
    assert "为什么用消息队列？" in user_msg
    assert "因为要异步处理。" in user_msg
    assert "解耦、削峰、异步" in user_msg


def test_score_answer_invalid_output_raises_tool_error(monkeypatch):
    import app.parsers.common as common

    monkeypatch.setattr(common, "RATE_LIMIT_WAITS", (0.0, 0.0))
    ctx = _ctx(provider=FakeProvider("不是 JSON"))
    with pytest.raises(ToolError) as e:
        asyncio.run(score_answer({"question": "q", "answer": "a"}, ctx))
    assert "回答评分失败" in str(e.value)
    assert ctx.scores == []


def test_score_answer_missing_args():
    ctx = _ctx(provider=FakeProvider("{}"))
    with pytest.raises(ToolError):
        asyncio.run(score_answer({"question": "q"}, ctx))


# ---------- save_note ----------
def test_save_note():
    ctx = _ctx()
    res = asyncio.run(save_note({"note": "Kafka 不熟悉", "category": "weakness"}, ctx))
    assert res["saved"] is True and res["total_notes"] == 1
    asyncio.run(save_note({"note": "Redis 讲得好", "category": "strength"}, ctx))
    assert [n["category"] for n in ctx.notes] == ["weakness", "strength"]

    with pytest.raises(ToolError):
        asyncio.run(save_note({"note": ""}, ctx))
    with pytest.raises(ToolError):
        asyncio.run(save_note({"note": "x", "category": "bad"}, ctx))


# ---------- 统一执行 ----------
def test_execute_tool_dispatch():
    ctx = _ctx()
    res = asyncio.run(execute_tool("get_resume_section", {"section": "skills"}, ctx))
    assert res == {"skills": ["Python", "Redis"]}

    with pytest.raises(ToolError) as e:
        asyncio.run(execute_tool("no_such_tool", {}, ctx))
    assert "未知工具" in str(e.value)

    with pytest.raises(ToolError):
        asyncio.run(execute_tool("search_text", "not-a-dict", ctx))
