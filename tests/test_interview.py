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
        ctx.scores.append({"question": "q", "answer": "a", "score": 70 + idx, "strengths": [], "weaknesses": [], "feedback": ""})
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


# ---------- 面试报告 ----------
def _seed_interview_with_evals(db_session):
    resume, jd = _seed(db_session)
    interview = Interview(resume_id=resume.id, jd_id=jd.id, status="active")
    db_session.add(interview)
    db_session.commit()
    db_session.add_all(
        [
            Evaluation(interview_id=interview.id, question="Q1", answer="A1", score=78, strengths=["s1"], weaknesses=["w1"], feedback="f1"),
            Evaluation(interview_id=interview.id, question="Q2", answer="A2", score=85, strengths=["s2"], weaknesses=["w2"], feedback="f2"),
            InterviewNote(interview_id=interview.id, category="weakness", note="细节不熟"),
        ]
    )
    db_session.commit()
    return interview


def _fake_report_llm(calls, readiness="基本可以"):
    from app.schemas import InterviewReportLlm

    async def fake_parse_with_llm(text, *, system_prompt, schema_cls, provider=None, max_retries=2, content_label=""):
        calls.append({"text": text, "schema_cls": schema_cls})
        return InterviewReportLlm(
            overall_comment="整体表现不错，细节待加强。",
            readiness=readiness,
            strengths=["项目经验贴合"],
            weaknesses=["量化不足"],
            action_plan=["补充数据指标"],
        )

    return fake_parse_with_llm


def test_build_report_aggregates_scores(db_session, monkeypatch):
    interview = _seed_interview_with_evals(db_session)
    calls = []
    monkeypatch.setattr(interview_service, "parse_with_llm", _fake_report_llm(calls, "基本可以"))

    report = asyncio.run(interview_service.build_report(db_session, interview.id))

    assert report.overall_score == round((78 + 85) / 2)  # 82
    assert report.evaluation_count == 2
    assert report.round_scores == [78, 85]
    assert report.readiness == "基本可以"
    assert report.overall_comment == "整体表现不错，细节待加强。"
    assert report.strengths == ["项目经验贴合"]
    assert report.action_plan == ["补充数据指标"]

    # 给模型的材料里应包含各轮问答、分数和笔记
    material = calls[0]["text"]
    assert "Q1" in material and "A2" in material and "细节不熟" in material and "85" in material


def test_build_report_normalizes_invalid_readiness(db_session, monkeypatch):
    interview = _seed_interview_with_evals(db_session)
    calls = []
    monkeypatch.setattr(interview_service, "parse_with_llm", _fake_report_llm(calls, "非常优秀"))  # 不在允许值里

    report = asyncio.run(interview_service.build_report(db_session, interview.id))
    assert report.readiness == "准备充分"  # 平均分 82 >= 80，兜底归类


def test_build_report_requires_evaluations(db_session):
    resume, jd = _seed(db_session)
    interview = Interview(resume_id=resume.id, jd_id=jd.id)
    db_session.add(interview)
    db_session.commit()
    with pytest.raises(InterviewError) as e:
        asyncio.run(interview_service.build_report(db_session, interview.id))
    assert "还没有回答评分记录" in str(e.value)

    with pytest.raises(InterviewError) as e2:
        asyncio.run(interview_service.build_report(db_session, 999))
    assert "面试会话不存在" in str(e2.value)


def test_report_api(db_session, client, monkeypatch):
    interview = _seed_interview_with_evals(db_session)
    calls = []
    monkeypatch.setattr(interview_service, "parse_with_llm", _fake_report_llm(calls))

    resp = client.get(f"/api/interviews/{interview.id}/report")
    assert resp.status_code == 200
    body = resp.json()
    assert body["interview_id"] == interview.id
    assert body["overall_score"] == 82
    assert body["readiness"] == "基本可以"
    assert body["round_scores"] == [78, 85]
    assert body["action_plan"] == ["补充数据指标"]

    assert client.get("/api/interviews/999/report").status_code == 404


def test_report_api_without_evaluations(db_session, client):
    resume, jd = _seed(db_session)
    interview = Interview(resume_id=resume.id, jd_id=jd.id)
    db_session.add(interview)
    db_session.commit()
    resp = client.get(f"/api/interviews/{interview.id}/report")
    assert resp.status_code == 400
    assert "还没有回答评分记录" in resp.json()["detail"]


# ---------- 模型漏打分时的自动补评 ----------
def test_turn_auto_scores_when_model_forgets(db_session, monkeypatch):
    resume, jd = _seed(db_session)
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(OPENING_HANDLER))
    interview, _ = asyncio.run(create_interview(db_session, resume.id, jd.id))

    async def lazy_handler(messages, ctx):
        # 模拟模型只输出文字、忘记调用 score_answer
        yield AgentEvent(type="token", text="谢谢你的回答")
        yield AgentEvent(type="done", data={"iterations": 1, "content": "谢谢你的回答"})

    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(lazy_handler))

    calls = []

    async def fake_score_answer(args, ctx):
        calls.append(args)
        rec = {
            "question": args["question"],
            "answer": args["answer"],
            "score": 70,
            "strengths": [],
            "weaknesses": [],
            "feedback": "自动补评",
        }
        ctx.scores.append(rec)
        return rec

    monkeypatch.setattr(interview_service, "score_answer", fake_score_answer)

    asyncio.run(_collect(stream_turn(db_session, interview.id, "这是我的回答")))

    assert len(calls) == 1 and calls[0]["answer"] == "这是我的回答"
    assert "自我介绍" in calls[0]["question"]  # 取的是面试官刚才说的话
    evals = interview_service.list_evaluations(db_session, interview.id)
    assert len(evals) == 1 and evals[0].score == 70 and evals[0].answer == "这是我的回答"
    last_msg = interview_service.list_messages(db_session, interview.id)[-1]
    assert any(t.get("id") == "auto_score" for t in (last_msg.trace or []))


def test_closing_message_is_not_auto_scored(db_session, monkeypatch):
    resume, jd = _seed(db_session)
    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(OPENING_HANDLER))
    interview, _ = asyncio.run(create_interview(db_session, resume.id, jd.id))

    async def closing_handler(messages, ctx):
        yield AgentEvent(type="token", text="好的，面试到此结束")
        yield AgentEvent(type="done", data={"iterations": 1, "content": "好的，面试到此结束"})

    monkeypatch.setattr(interview_service, "run_agent", _fake_run_agent(closing_handler))

    called = []

    async def fake_score_answer(args, ctx):  # pragma: no cover - 不应被调用
        called.append(args)
        raise AssertionError("结束面试不应触发打分")

    monkeypatch.setattr(interview_service, "score_answer", fake_score_answer)

    asyncio.run(_collect(stream_turn(db_session, interview.id, "结束面试")))
    assert called == []
    assert interview_service.list_evaluations(db_session, interview.id) == []


# ---------- 历史消息截断 ----------
def test_history_messages_are_capped(db_session):
    resume, jd = _seed(db_session)
    interview = Interview(resume_id=resume.id, jd_id=jd.id)
    db_session.add(interview)
    db_session.commit()
    for i in range(60):
        db_session.add(
            InterviewMessage(
                interview_id=interview.id,
                role="user" if i % 2 == 0 else "assistant",
                content=f"消息{i}",
            )
        )
    db_session.commit()
    history = interview_service._history_messages(db_session, interview.id)
    assert len(history) == interview_service.MAX_HISTORY_MESSAGES == 40
    assert history[-1]["content"] == "消息59"
    assert history[0]["content"] == "消息20"
