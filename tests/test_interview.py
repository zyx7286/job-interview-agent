import asyncio

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.agent.loop import AgentEvent
from app.db.models import (
    Evaluation,
    Interview,
    InterviewMessage,
    InterviewNote,
    JobDescription,
    Resume,
)
from app.db.session import get_db
from app.main import app
from app.schemas import JobRequirements, ResumeData
from app.services import interview_service
from app.services.interview_service import InterviewError, create_interview, stream_turn


# ---------- 测试数据 ----------
def _seed(db):
    resume = Resume(
        filename="张三.md",
        raw_text="熟悉 Python、Redis，使用 Redis 实现分布式锁",
        structured=ResumeData(skills=["Python", "Redis"]).model_dump(),
    )
    jd = JobDescription(
        title="后端开发实习生",
        raw_text="要求熟悉 Python、Redis、Kafka",
        requirements=JobRequirements(title="后端开发实习生", skills_required=["Python", "Redis", "Kafka"]).model_dump(),
    )
    db.add_all([resume, jd])
    db.commit()
    return resume, jd


def _fake_run_agent(handler):
    async def fake(messages, ctx, provider=None, **kwargs):
        async for ev in handler(messages, ctx):
            yield ev

    return fake


OPENING_HANDLER = lambda messages, ctx: _aiter(
    [
        AgentEvent(type="token", text="你好，先做个自我介绍吧"),
        AgentEvent(type="done", data={"iterations": 1, "content": "你好，先做个自我介绍吧"}),
    ]
)


async def _aiter(items):
    for i in items:
        yield i


TURN_HANDLER = lambda messages, ctx: _turn_aiter(ctx)


async def _turn_aiter(ctx):
    # 模拟 score_answer 与 save_note 工具被调用后的上下文变化
    ctx.scores.append(
        {
            "question": "讲讲 Redis 分布式锁",
            "answer": "我用 Redis 做过分布式锁",
            "score": 82,
            "strengths": ["有实践经验"],
            "weaknesses": ["没讲过期和续期"],
            "feedback": "补充锁过期与看门狗机制",
        }
    )
    ctx.notes.append({"category": "weakness", "note": "分布式锁细节不熟"})
    yield AgentEvent(type="tool_call", data={"id": "c1", "name": "score_answer", "arguments": {"question": "讲讲 Redis 分布式锁"}})
    yield AgentEvent(type="tool_result", data={"id": "c1", "name": "score_answer", "ok": True, "result": {"score": 82}})
    yield AgentEvent(type="token", text="回答得不错，")
    yield AgentEvent(type="token", text="但锁续期要补充。")
    yield AgentEvent(type="done", data={"iterations": 1, "content": "回答得不错，但锁续期要补充。"})


# ---------- 创建面试 ----------
def test_create_interview_saves_opening(db_session, monkeypatch):
    resume, jd = _seed(db_session)
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(OPENING_HANDLER))

    interview, first_q = asyncio.run(create_interview(db_session, resume.id, jd.id))
    assert interview.id is not None and first_q == "你好，先做个自我介绍吧"

    msgs = interview_service.list_messages(db_session, interview.id)
    assert [(m.role, m.content) for m in msgs] == [("assistant", "你好，先做个自我介绍吧")]


def test_create_interview_uses_final_content_only(db_session, monkeypatch):
    """多轮工具调用时，中间轮的文字不应拼进 first_question。"""
    resume, jd = _seed(db_session)

    async def multi_iter_handler(messages, ctx):
        yield AgentEvent(type="token", text="（中间思考文字）")
        yield AgentEvent(type="tool_call", data={"id": "c1", "name": "save_note", "arguments": {}})
        yield AgentEvent(type="token", text="请先做个自我介绍。")
        yield AgentEvent(type="done", data={"iterations": 2, "content": "请先做个自我介绍。"})

    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(multi_iter_handler))
    interview, first_q = asyncio.run(create_interview(db_session, resume.id, jd.id))
    assert first_q == "请先做个自我介绍。"
    saved = interview_service.list_messages(db_session, interview.id)
    assert [m.content for m in saved] == ["请先做个自我介绍。"]


def test_create_interview_missing_resume_or_jd(db_session, monkeypatch):
    resume, jd = _seed(db_session)
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(OPENING_HANDLER))
    with pytest.raises(InterviewError) as e:
        asyncio.run(create_interview(db_session, 999, jd.id))
    assert "简历不存在" in str(e.value)
    with pytest.raises(InterviewError):
        asyncio.run(create_interview(db_session, resume.id, 999))


def test_create_interview_rolls_back_when_llm_fails(db_session, monkeypatch):
    resume, jd = _seed(db_session)

    async def err_handler(messages, ctx):
        yield AgentEvent(type="error", data={"error": "模型服务繁忙"})

    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(err_handler))
    with pytest.raises(InterviewError) as e:
        asyncio.run(create_interview(db_session, resume.id, jd.id))
    assert "模型服务繁忙" in str(e.value)
    # 不应留下空的面试会话
    assert db_session.scalars(select(Interview)).all() == []


# ---------- 一轮对话 ----------
def test_stream_turn_persists_everything(db_session, monkeypatch):
    resume, jd = _seed(db_session)
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(OPENING_HANDLER))
    interview, _ = asyncio.run(create_interview(db_session, resume.id, jd.id))

    seen_messages = {}

    async def handler(messages, ctx):
        seen_messages["messages"] = messages
        seen_messages["ctx"] = ctx
        async for ev in _turn_aiter(ctx):
            yield ev

    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(handler))
    events = asyncio.run(_collect(stream_turn(db_session, interview.id, "我用 Redis 做过分布式锁")))

    assert [e.type for e in events] == ["tool_call", "tool_result", "token", "token", "done"]
    assert events[-1].data["content"] == "回答得不错，但锁续期要补充。"

    # 传给模型的 messages：system + 开场白(assistant) + 本轮 user
    msgs = seen_messages["messages"]
    assert msgs[0]["role"] == "system" and "面试官" in msgs[0]["content"]
    assert msgs[1]["role"] == "assistant" and "自我介绍" in msgs[1]["content"]
    assert msgs[2]["role"] == "user" and msgs[2]["content"] == "我用 Redis 做过分布式锁"
    # 上下文里带上了简历原文
    assert "分布式锁" in seen_messages["ctx"].resume_text

    # 持久化：2 条 user/assistant 追加 + 开场白 = 4 条消息
    saved = interview_service.list_messages(db_session, interview.id)
    assert [(m.role, m.content) for m in saved] == [
        ("assistant", "你好，先做个自我介绍吧"),
        ("user", "我用 Redis 做过分布式锁"),
        ("assistant", "回答得不错，但锁续期要补充。"),
    ]
    assistant_trace = saved[-1].trace
    assert assistant_trace and assistant_trace[0]["name"] == "score_answer"

    evals = interview_service.list_evaluations(db_session, interview.id)
    assert len(evals) == 1
    assert evals[0].score == 82
    assert evals[0].answer == "我用 Redis 做过分布式锁"
    assert evals[0].weaknesses == ["没讲过期和续期"]

    notes = interview_service.list_notes(db_session, interview.id)
    assert [(n.category, n.note) for n in notes] == [("weakness", "分布式锁细节不熟")]


def test_second_turn_loads_existing_notes_and_history(db_session, monkeypatch):
    resume, jd = _seed(db_session)
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(OPENING_HANDLER))
    interview, _ = asyncio.run(create_interview(db_session, resume.id, jd.id))

    calls = []

    async def handler(messages, ctx):
        calls.append({"messages": messages, "notes_at_start": list(ctx.notes)})
        idx = len(calls)
        ctx.notes.append({"category": "weakness", "note": f"第{idx}轮薄弱点"})
        yield AgentEvent(type="token", text=f"第{idx}轮回答")
        yield AgentEvent(type="done", data={"iterations": 1, "content": f"第{idx}轮回答"})

    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(handler))

    asyncio.run(_collect(stream_turn(db_session, interview.id, "第一轮回答")))
    asyncio.run(_collect(stream_turn(db_session, interview.id, "第二轮回答")))

    # 第二轮开始时上下文应已有第一轮的笔记
    assert calls[1]["notes_at_start"] == [{"category": "weakness", "note": "第1轮薄弱点"}]
    # 历史消息按顺序累积：开场白、user1、assistant1、user2
    roles = [m["role"] for m in calls[1]["messages"]]
    assert roles == ["system", "assistant", "user", "assistant", "user"]
    assert calls[1]["messages"][-1]["content"] == "第二轮回答"

    # 笔记不重复写入
    notes = interview_service.list_notes(db_session, interview.id)
    assert [n.note for n in notes] == ["第1轮薄弱点", "第2轮薄弱点"]
    assert len(interview_service.list_messages(db_session, interview.id)) == 5


def test_stream_turn_validation(db_session):
    with pytest.raises(InterviewError):
        asyncio.run(_collect(stream_turn(db_session, 999, "你好")))
    resume, jd = _seed(db_session)
    interview = Interview(resume_id=resume.id, jd_id=jd.id)
    db_session.add(interview)
    db_session.commit()
    with pytest.raises(InterviewError) as e:
        asyncio.run(_collect(stream_turn(db_session, interview.id, "   ")))
    assert "不能为空" in str(e.value)


async def _collect(gen):
    return [ev async for ev in gen]


# ---------- 接口 ----------
@pytest.fixture()
def client(db_session):
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_interview_api_flow(db_session, client, monkeypatch):
    resume, jd = _seed(db_session)
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(OPENING_HANDLER))

    resp = client.post("/api/interviews", json={"resume_id": resume.id, "jd_id": jd.id})
    assert resp.status_code == 200
    body = resp.json()
    iid = body["id"]
    assert body["first_question"] == "你好，先做个自我介绍吧"

    # 列表
    lst = client.get("/api/interviews").json()
    assert len(lst) == 1 and lst[0]["id"] == iid

    # 发送消息（SSE）
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(TURN_HANDLER))
    sse = client.post(f"/api/interviews/{iid}/messages", json={"content": "我用 Redis 做过分布式锁"})
    assert sse.status_code == 200
    assert "text/event-stream" in sse.headers["content-type"]
    text = sse.text
    assert "event: tool_call" in text
    assert "event: token" in text
    assert "event: done" in text
    assert '"text": "回答得不错，' in text or "回答得不错" in text

    # 详情里能看到消息、评分、笔记
    detail = client.get(f"/api/interviews/{iid}").json()
    assert detail["status"] == "active"
    assert len(detail["messages"]) == 3
    assert detail["messages"][1]["role"] == "user"
    assert detail["messages"][2]["trace"][0]["name"] == "score_answer"
    assert len(detail["evaluations"]) == 1 and detail["evaluations"][0]["score"] == 82
    assert detail["notes"][0]["note"] == "分布式锁细节不熟"


def test_interview_api_errors(db_session, client, monkeypatch):
    # 创建时简历不存在
    resume, jd = _seed(db_session)
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(OPENING_HANDLER))
    resp = client.post("/api/interviews", json={"resume_id": 999, "jd_id": jd.id})
    assert resp.status_code == 400
    assert "简历不存在" in resp.json()["detail"]

    # 对不存在的会话发消息 → 404
    resp = client.post("/api/interviews/999/messages", json={"content": "hi"})
    assert resp.status_code == 404
    assert resp.json()["detail"] == "面试会话不存在"

    # 空消息 → 422 中文报错
    resp = client.post("/api/interviews/999/messages", json={"content": ""})
    assert resp.status_code == 422
    assert "content" in resp.json()["detail"]

    # 删除
    interview = client.post("/api/interviews", json={"resume_id": resume.id, "jd_id": jd.id}).json()
    assert client.delete(f"/api/interviews/{interview['id']}").status_code == 200
    assert client.get(f"/api/interviews/{interview['id']}").status_code == 404
