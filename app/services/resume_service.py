"""简历业务层：上传 -> 提取文本 -> LLM 解析 -> 入库。"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Resume
from app.parsers.resume_parser import ResumeParseError, extract_text, parse_resume


async def create_resume_from_bytes(db: Session, filename: str, content: bytes) -> Resume:
    """从上传文件的字节内容创建简历。"""
    text = extract_text(filename, content)
    return await create_resume_from_text(db, text, filename=filename)


async def create_resume_from_text(db: Session, text: str, filename: str = "(text)") -> Resume:
    """从纯文本创建简历。"""
    text = text.strip()
    if not text:
        raise ResumeParseError("简历文本为空")

    data = await parse_resume(text)
    resume = Resume(filename=filename, raw_text=text, structured=data.model_dump())
    db.add(resume)
    db.commit()
    db.refresh(resume)
    return resume


def get_resume(db: Session, resume_id: int) -> Resume | None:
    return db.get(Resume, resume_id)


def list_resumes(db: Session) -> list[Resume]:
    stmt = select(Resume).order_by(Resume.created_at.desc(), Resume.id.desc())
    return list(db.scalars(stmt))


def delete_resume(db: Session, resume_id: int) -> bool:
    resume = db.get(Resume, resume_id)
    if resume is None:
        return False
    db.delete(resume)
    db.commit()
    return True
