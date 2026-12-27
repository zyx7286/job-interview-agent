"""岗位 JD 相关接口：创建、列表、详情、删除。"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db.models import JobDescription
from app.db.session import get_db
from app.parsers.jd_parser import JdParseError
from app.schemas import JobRequirements
from app.services import job_service

router = APIRouter(prefix="/api/jds", tags=["岗位 JD"])


class JdIn(BaseModel):
    model_config = ConfigDict(title="创建岗位 JD")

    raw_text: str = Field(min_length=1, title="JD 原文", description="岗位 JD 原文")
    title: str = Field("", title="岗位标题", description="可选，不填则自动提取")


class JdListItem(BaseModel):
    model_config = ConfigDict(title="JD 列表项")

    id: int = Field(title="JD 编号", description="JD ID")
    title: str = Field(title="岗位标题")
    created_at: datetime = Field(title="创建时间")


class JdOut(BaseModel):
    model_config = ConfigDict(title="JD 详情")

    id: int = Field(title="JD 编号", description="JD ID")
    title: str = Field(title="岗位标题")
    raw_text: str = Field(title="JD 原文")
    requirements: JobRequirements = Field(title="岗位要求", description="解析后的岗位要求")
    created_at: datetime = Field(title="创建时间")


def _to_out(jd: JobDescription) -> JdOut:
    return JdOut(
        id=jd.id,
        title=jd.title,
        raw_text=jd.raw_text,
        requirements=JobRequirements.model_validate(jd.requirements),
        created_at=jd.created_at,
    )


@router.post(
    "",
    response_model=JdOut,
    summary="创建岗位 JD",
    description="粘贴 JD 原文，自动解析出技能要求、加分项、职责、年限与学历要求并入库。",
)
async def create_jd(payload: JdIn, db: Session = Depends(get_db)):
    try:
        jd = await job_service.create_jd(db, payload.raw_text, title=payload.title)
    except JdParseError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _to_out(jd)


@router.post(
    "/raw",
    response_model=JdOut,
    summary="粘贴 JD 原文创建（推荐）",
    description="直接以纯文本提交 JD 原文，无需 JSON 转义；自动解析出岗位要求并入库。",
)
async def create_jd_raw(
    raw_text: str = Body(..., media_type="text/plain", title="JD 原文", description="岗位 JD 原文"),
    db: Session = Depends(get_db),
):
    try:
        jd = await job_service.create_jd(db, raw_text)
    except JdParseError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _to_out(jd)


@router.get("", response_model=list[JdListItem], summary="JD 列表")
def list_jds(db: Session = Depends(get_db)):
    """按创建时间倒序返回已录入的岗位 JD。"""
    return [
        JdListItem(id=j.id, title=j.title, created_at=j.created_at)
        for j in job_service.list_jds(db)
    ]


@router.get("/{jd_id}", response_model=JdOut, summary="JD 详情")
def get_jd(jd_id: int, db: Session = Depends(get_db)):
    jd = job_service.get_jd(db, jd_id)
    if jd is None:
        raise HTTPException(status_code=404, detail="JD 不存在")
    return _to_out(jd)


@router.delete("/{jd_id}", summary="删除 JD")
def delete_jd(jd_id: int, db: Session = Depends(get_db)):
    if not job_service.delete_jd(db, jd_id):
        raise HTTPException(status_code=404, detail="JD 不存在")
    return {"ok": True}
