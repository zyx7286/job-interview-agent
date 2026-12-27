"""模拟面试接口：创建会话、SSE 对话、查看详情。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.agent.loop import AgentEvent, to_sse
from app.db.session import get_db
from app.schemas import InterviewReport
from app.services import interview_service
from app.services.interview_service import InterviewError

router = APIRouter(prefix="/api/interviews", tags=["模拟面试"])


class InterviewCreateIn(BaseModel):
    model_config = ConfigDict(title="创建面试请求")

    resume_id: int = Field(title="简历编号")
    jd_id: int = Field(title="JD 编号")


class InterviewCreatedOut(BaseModel):
    model_config = ConfigDict(title="面试会话（含开场问题）")

    id: int = Field(title="面试编号")
    resume_id: int = Field(title="简历编号")
    jd_id: int = Field(title="JD 编号")
    status: str = Field(title="状态", description="active 进行中 / finished 已结束")
    first_question: str = Field(title="面试官开场白与第一个问题")
    created_at: datetime = Field(title="创建时间")


class InterviewListItem(BaseModel):
    model_config = ConfigDict(title="面试列表项")

    id: int = Field(title="面试编号")
    resume_id: int = Field(title="简历编号")
    jd_id: int = Field(title="JD 编号")
    status: str = Field(title="状态")
    created_at: datetime = Field(title="创建时间")


class MessageIn(BaseModel):
    model_config = ConfigDict(title="发送面试消息")

    content: str = Field(min_length=1, title="消息内容", description="候选人（用户）说的话")


class MessageOut(BaseModel):
    model_config = ConfigDict(title="面试消息")

    id: int = Field(title="消息编号")
    role: str = Field(title="角色", description="user 候选人 / assistant 面试官")
    content: str = Field(title="内容")
    trace: list[dict[str, Any]] | None = Field(None, title="工具调用轨迹")
    created_at: datetime = Field(title="时间")


class EvaluationOut(BaseModel):
    model_config = ConfigDict(title="回答评分")

    id: int = Field(title="评分编号")
    question: str = Field(title="面试问题")
    answer: str = Field(title="候选人回答")
    score: int = Field(title="得分")
    strengths: list[str] = Field(default_factory=list, title="亮点")
    weaknesses: list[str] = Field(default_factory=list, title="不足")
    feedback: str = Field(title="点评")
    created_at: datetime = Field(title="时间")


class NoteOut(BaseModel):
    model_config = ConfigDict(title="面试笔记")

    id: int = Field(title="笔记编号")
    category: str = Field(title="类别", description="weakness 薄弱点 / strength 亮点 / other 其他")
    note: str = Field(title="内容")
    created_at: datetime = Field(title="时间")


class InterviewDetailOut(BaseModel):
    model_config = ConfigDict(title="面试详情")

    id: int = Field(title="面试编号")
    resume_id: int = Field(title="简历编号")
    jd_id: int = Field(title="JD 编号")
    status: str = Field(title="状态")
    created_at: datetime = Field(title="创建时间")
    messages: list[MessageOut] = Field(default_factory=list, title="对话消息")
    evaluations: list[EvaluationOut] = Field(default_factory=list, title="每轮评分")
    notes: list[NoteOut] = Field(default_factory=list, title="薄弱点/亮点笔记")


@router.post(
    "",
    response_model=InterviewCreatedOut,
    summary="创建模拟面试",
    description="关联一份简历和一个 JD，创建面试会话并由面试官生成开场白和第一个问题（需要调用一次模型，稍慢）。",
)
async def create_interview(payload: InterviewCreateIn, db: Session = Depends(get_db)):
    try:
        interview, first_question = await interview_service.create_interview(
            db, payload.resume_id, payload.jd_id
        )
    except InterviewError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return InterviewCreatedOut(
        id=interview.id,
        resume_id=interview.resume_id,
        jd_id=interview.jd_id,
        status=interview.status,
        first_question=first_question,
        created_at=interview.created_at,
    )


@router.get("", response_model=list[InterviewListItem], summary="面试列表")
def list_interviews(db: Session = Depends(get_db)):
    return [
        InterviewListItem(
            id=i.id,
            resume_id=i.resume_id,
            jd_id=i.jd_id,
            status=i.status,
            created_at=i.created_at,
        )
        for i in interview_service.list_interviews(db)
    ]


@router.get("/{interview_id}", response_model=InterviewDetailOut, summary="面试详情")
def get_interview(interview_id: int, db: Session = Depends(get_db)):
    interview = interview_service.get_interview(db, interview_id)
    if interview is None:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    return InterviewDetailOut(
        id=interview.id,
        resume_id=interview.resume_id,
        jd_id=interview.jd_id,
        status=interview.status,
        created_at=interview.created_at,
        messages=[
            MessageOut(
                id=m.id, role=m.role, content=m.content, trace=m.trace, created_at=m.created_at
            )
            for m in interview_service.list_messages(db, interview_id)
        ],
        evaluations=[
            EvaluationOut(
                id=e.id,
                question=e.question,
                answer=e.answer,
                score=e.score,
                strengths=e.strengths or [],
                weaknesses=e.weaknesses or [],
                feedback=e.feedback,
                created_at=e.created_at,
            )
            for e in interview_service.list_evaluations(db, interview_id)
        ],
        notes=[
            NoteOut(id=n.id, category=n.category, note=n.note, created_at=n.created_at)
            for n in interview_service.list_notes(db, interview_id)
        ],
    )


@router.get(
    "/{interview_id}/report",
    response_model=InterviewReport,
    summary="生成面试报告",
    description="汇总本场所有回答评分和笔记，由模型生成总体评语、优势、不足与改进计划（需要调用一次模型，稍慢）。",
)
async def get_report(interview_id: int, db: Session = Depends(get_db)):
    try:
        return await interview_service.build_report(db, interview_id)
    except InterviewError as e:
        if str(e) == "面试会话不存在":
            raise HTTPException(status_code=404, detail=str(e)) from e
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.delete("/{interview_id}", summary="删除面试会话")
def delete_interview(interview_id: int, db: Session = Depends(get_db)):
    if not interview_service.delete_interview(db, interview_id):
        raise HTTPException(status_code=404, detail="面试会话不存在")
    return {"ok": True}


@router.post(
    "/{interview_id}/messages",
    summary="发送面试消息（流式）",
    description=(
        "候选人发送一条回答，返回 SSE 事件流：\n\n"
        "- `event: token`：面试官输出文字增量\n"
        "- `event: tool_call`：面试官调用了工具（含工具名与参数）\n"
        "- `event: tool_result`：工具执行结果（ok 是否成功）\n"
        "- `event: done`：本轮结束（含 iterations）\n"
        "- `event: error`：出错（含 error 描述）\n\n"
        "本轮产生的回答、评分和笔记会自动保存，可通过详情接口查看。"
    ),
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def send_message(
    interview_id: int,
    payload: MessageIn,
    db: Session = Depends(get_db),
):
    if interview_service.get_interview(db, interview_id) is None:
        raise HTTPException(status_code=404, detail="面试会话不存在")

    async def event_stream():
        try:
            async for ev in interview_service.stream_turn(db, interview_id, payload.content):
                yield to_sse(ev)
        except InterviewError as e:
            yield to_sse(AgentEvent(type="error", data={"error": str(e)}))
        except Exception as e:  # pragma: no cover - 防御，保证 SSE 有结束事件
            yield to_sse(AgentEvent(type="error", data={"error": f"服务器内部错误：{e}"}))

    return StreamingResponse(event_stream(), media_type="text/event-stream")
