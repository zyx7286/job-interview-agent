"""模拟面试业务层：创建会话、SSE 流式对话、消息/评分/笔记持久化。"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.loop import AgentEvent, run_agent
from app.agent.prompts import (
    MAX_TRACE_ITEMS,
    OPENING_USER_MESSAGE,
    build_interviewer_prompt,
)
from app.agent.tools import ToolContext
from app.db.models import (
    Evaluation,
    Interview,
    InterviewMessage,
    InterviewNote,
    JobDescription,
    Resume,
)
from app.llm.client import LLMProvider
from app.schemas import JobRequirements, ResumeData

logger = logging.getLogger(__name__)


class InterviewError(RuntimeError):
    """面试会话创建/对话失败。"""


# ---------- 查询 ----------
def get_interview(db: Session, interview_id: int) -> Interview | None:
    return db.get(Interview, interview_id)


def list_interviews(db: Session) -> list[Interview]:
    stmt = select(Interview).order_by(Interview.created_at.desc(), Interview.id.desc())
    return list(db.scalars(stmt))


def list_messages(db: Session, interview_id: int) -> list[InterviewMessage]:
    stmt = (
        select(InterviewMessage)
        .where(InterviewMessage.interview_id == interview_id)
        .order_by(InterviewMessage.id.asc())
    )
    return list(db.scalars(stmt))


def list_evaluations(db: Session, interview_id: int) -> list[Evaluation]:
    stmt = (
        select(Evaluation)
        .where(Evaluation.interview_id == interview_id)
        .order_by(Evaluation.id.asc())
    )
    return list(db.scalars(stmt))


def list_notes(db: Session, interview_id: int) -> list[InterviewNote]:
    stmt = (
        select(InterviewNote)
        .where(InterviewNote.interview_id == interview_id)
        .order_by(InterviewNote.id.asc())
    )
    return list(db.scalars(stmt))


def delete_interview(db: Session, interview_id: int) -> bool:
    interview = db.get(Interview, interview_id)
    if interview is None:
        return False
    for model in (InterviewMessage, InterviewNote, Evaluation):
        for row in db.scalars(select(model).where(model.interview_id == interview_id)):
            db.delete(row)
    db.delete(interview)
    db.commit()
    return True


# ---------- 内部工具 ----------
def _build_context(
    resume: Resume, jd: JobDescription, provider: LLMProvider | None
) -> ToolContext:
    return ToolContext(
        resume=ResumeData.model_validate(resume.structured),
        resume_text=resume.raw_text,
        jd=JobRequirements.model_validate(jd.requirements),
        jd_text=jd.raw_text,
        provider=provider,
    )


def _history_messages(db: Session, interview_id: int) -> list[dict[str, Any]]:
    """把已持久化的 user/assistant 消息转成 LLM 对话历史（只取有文字的）。"""
    out: list[dict[str, Any]] = []
    for m in list_messages(db, interview_id):
        if m.role in ("user", "assistant") and m.content.strip():
            out.append({"role": m.role, "content": m.content})
    return out


def _persist_turn_side_effects(
    db: Session,
    interview_id: int,
    ctx: ToolContext,
    existing_notes_count: int,
) -> None:
    """把本轮工具产生的笔记、评分写入数据库。"""
    for n in ctx.notes[existing_notes_count:]:
        db.add(
            InterviewNote(
                interview_id=interview_id,
                category=n.get("category", "weakness"),
                note=n.get("note", ""),
            )
        )
    for s in ctx.scores:
        db.add(
            Evaluation(
                interview_id=interview_id,
                question=s.get("question", ""),
                answer=s.get("answer", ""),
                score=int(s.get("score", 0)),
                strengths=s.get("strengths", []),
                weaknesses=s.get("weaknesses", []),
                feedback=s.get("feedback", ""),
            )
        )
    db.commit()


# ---------- 创建面试 ----------
async def create_interview(
    db: Session,
    resume_id: int,
    jd_id: int,
    provider: LLMProvider | None = None,
) -> tuple[Interview, str]:
    """创建面试会话，并让面试官生成开场白 + 第一个问题。"""
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise InterviewError("简历不存在")
    jd = db.get(JobDescription, jd_id)
    if jd is None:
        raise InterviewError("JD 不存在")

    interview = Interview(resume_id=resume_id, jd_id=jd_id, status="active")
    db.add(interview)
    db.commit()
    db.refresh(interview)

    ctx = _build_context(resume, jd, provider)
    messages = [
        {"role": "system", "content": build_interviewer_prompt(ctx.resume, ctx.jd)},
        {"role": "user", "content": OPENING_USER_MESSAGE},
    ]

    content = ""
    error = ""
    try:
        # 开场白不需要查简历、打分、记笔记，禁用工具，一次模型调用即可
        async for ev in run_agent(messages, ctx, provider=provider, tools=[]):
            if ev.type == "done":
                # 只取最终回答（最后一轮的输出），避免把中间轮的过渡文字重复拼接
                content = ev.data.get("content", "")
            elif ev.type == "error":
                error = ev.data.get("error", "生成开场问题失败")
                break
    except Exception as e:  # pragma: no cover - 防御
        logger.exception("创建面试时生成开场白失败")
        error = f"生成开场问题失败：{e}"

    if error or not content.strip():
        # 生成失败：回滚会话，避免留下空面试
        db.delete(interview)
        db.commit()
        raise InterviewError(error or "面试官没有生成开场问题，请稍后重试")

    db.add(InterviewMessage(interview_id=interview.id, role="assistant", content=content))
    db.commit()
    _persist_turn_side_effects(db, interview.id, ctx, existing_notes_count=0)
    return interview, content


# ---------- 一轮对话（流式） ----------
async def stream_turn(
    db: Session,
    interview_id: int,
    user_text: str,
    provider: LLMProvider | None = None,
) -> AsyncIterator[AgentEvent]:
    """处理候选人一条消息：落库 → 跑 ReAct 循环并逐步产出事件 → 落库回答/评分/笔记。"""
    interview = db.get(Interview, interview_id)
    if interview is None:
        raise InterviewError("面试会话不存在")
    user_text = (user_text or "").strip()
    if not user_text:
        raise InterviewError("消息内容不能为空")

    resume = db.get(Resume, interview.resume_id)
    jd = db.get(JobDescription, interview.jd_id)
    if resume is None or jd is None:
        raise InterviewError("面试关联的简历或 JD 已不存在")

    # 已有笔记加载进上下文，本轮新增的笔记从 existing_count 之后开始算
    existing_notes = [
        {"category": n.category, "note": n.note} for n in list_notes(db, interview_id)
    ]
    existing_count = len(existing_notes)
    ctx = _build_context(resume, jd, provider)
    ctx.notes = existing_notes

    # 1. 先保存候选人消息
    db.add(InterviewMessage(interview_id=interview_id, role="user", content=user_text))
    db.commit()

    # 2. 组装上下文：系统提示词 + 历史对话（含刚保存的这条）
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_interviewer_prompt(ctx.resume, ctx.jd)}
    ] + _history_messages(db, interview_id)

    # 3. 跑 ReAct 循环，边跑边产出事件
    streamed_text = ""
    final_content = ""
    trace: list[dict[str, Any]] = []
    error = ""
    async for ev in run_agent(messages, ctx, provider=provider):
        if ev.type == "token":
            streamed_text += ev.text
        elif ev.type == "done":
            # 最终回答取 done 事件里的内容（只含最后一轮输出）
            final_content = ev.data.get("content", "")
        elif ev.type == "tool_call":
            trace.append({"type": "tool_call", **ev.data})
        elif ev.type == "tool_result":
            trace.append(
                {
                    "type": "tool_result",
                    "id": ev.data.get("id"),
                    "name": ev.data.get("name"),
                    "ok": ev.data.get("ok"),
                }
            )
        elif ev.type == "error":
            error = ev.data.get("error", "模型调用失败")
        yield ev

    if not final_content:
        final_content = streamed_text

    # 4. 落库：助手回答（含工具轨迹）、本轮笔记与评分
    if final_content.strip() or trace:
        db.add(
            InterviewMessage(
                interview_id=interview_id,
                role="assistant",
                content=final_content,
                trace=trace[:MAX_TRACE_ITEMS] or None,
            )
        )
        db.commit()
    _persist_turn_side_effects(db, interview_id, ctx, existing_count)

    if error:
        logger.warning("面试 %s 本轮以错误结束：%s", interview_id, error)
