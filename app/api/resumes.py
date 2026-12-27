"""简历相关接口：上传、文本创建、列表、详情、删除。"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db.models import Resume
from app.db.session import get_db
from app.parsers.resume_parser import ResumeParseError
from app.schemas import ResumeData
from app.services import resume_service

router = APIRouter(prefix="/api/resumes", tags=["简历"])


class ResumeTextIn(BaseModel):
    model_config = ConfigDict(title="提交简历文本")

    text: str = Field(min_length=1, title="简历内容", description="简历纯文本内容")
    filename: str = Field("(text)", title="文件名", description="文件名（仅用于展示）")


class ResumeListItem(BaseModel):
    model_config = ConfigDict(title="简历列表项")

    id: int = Field(title="简历编号", description="简历 ID")
    filename: str = Field(title="文件名")
    candidate_name: str = Field("", title="候选人姓名")
    created_at: datetime = Field(title="创建时间")


class ResumeOut(BaseModel):
    model_config = ConfigDict(title="简历详情")

    id: int = Field(title="简历编号", description="简历 ID")
    filename: str = Field(title="文件名")
    candidate_name: str = Field("", title="候选人姓名")
    raw_text: str = Field(title="简历原文")
    structured: ResumeData = Field(title="结构化简历", description="解析后的结构化简历")
    created_at: datetime = Field(title="创建时间")


def _candidate_name(resume: Resume) -> str:
    return str((resume.structured or {}).get("basic", {}).get("name", ""))


def _to_out(resume: Resume) -> ResumeOut:
    return ResumeOut(
        id=resume.id,
        filename=resume.filename,
        candidate_name=_candidate_name(resume),
        raw_text=resume.raw_text,
        structured=ResumeData.model_validate(resume.structured),
        created_at=resume.created_at,
    )


@router.post(
    "/upload",
    response_model=ResumeOut,
    summary="上传简历文件",
    description="上传 .txt / .md / .pdf 简历文件，自动解析为结构化数据并入库。",
)
async def upload_resume(
    file: UploadFile = File(..., description="简历文件（.txt / .md / .pdf）"),
    db: Session = Depends(get_db),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="文件为空")
    try:
        resume = await resume_service.create_resume_from_bytes(
            db, file.filename or "resume.txt", content
        )
    except ResumeParseError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _to_out(resume)


@router.post(
    "",
    response_model=ResumeOut,
    summary="提交简历文本",
    description="直接以 JSON 提交简历纯文本，解析为结构化数据并入库。",
)
async def create_resume_text(payload: ResumeTextIn, db: Session = Depends(get_db)):
    try:
        resume = await resume_service.create_resume_from_text(
            db, payload.text, filename=payload.filename
        )
    except ResumeParseError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _to_out(resume)


@router.get("", response_model=list[ResumeListItem], summary="简历列表")
def list_resumes(db: Session = Depends(get_db)):
    """按创建时间倒序返回已录入的简历。"""
    return [
        ResumeListItem(
            id=r.id,
            filename=r.filename,
            candidate_name=_candidate_name(r),
            created_at=r.created_at,
        )
        for r in resume_service.list_resumes(db)
    ]


@router.get("/{resume_id}", response_model=ResumeOut, summary="简历详情")
def get_resume(resume_id: int, db: Session = Depends(get_db)):
    resume = resume_service.get_resume(db, resume_id)
    if resume is None:
        raise HTTPException(status_code=404, detail="简历不存在")
    return _to_out(resume)


@router.delete("/{resume_id}", summary="删除简历")
def delete_resume(resume_id: int, db: Session = Depends(get_db)):
    if not resume_service.delete_resume(db, resume_id):
        raise HTTPException(status_code=404, detail="简历不存在")
    return {"ok": True}
