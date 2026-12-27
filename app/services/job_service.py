"""岗位 JD 业务层：粘贴文本 -> LLM 解析要求 -> 入库。"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import JobDescription
from app.parsers.jd_parser import JdParseError, parse_jd


async def create_jd(db: Session, raw_text: str, title: str = "") -> JobDescription:
    raw_text = raw_text.strip()
    if not raw_text:
        raise JdParseError("JD 文本为空")

    data = await parse_jd(raw_text)

    # 标题优先级：用户传入 > 模型提取 > 原文第一行
    final_title = title.strip() or data.title.strip()
    if not final_title:
        final_title = raw_text.splitlines()[0][:50]

    jd = JobDescription(title=final_title, raw_text=raw_text, requirements=data.model_dump())
    db.add(jd)
    db.commit()
    db.refresh(jd)
    return jd


def get_jd(db: Session, jd_id: int) -> JobDescription | None:
    return db.get(JobDescription, jd_id)


def list_jds(db: Session) -> list[JobDescription]:
    stmt = select(JobDescription).order_by(JobDescription.created_at.desc(), JobDescription.id.desc())
    return list(db.scalars(stmt))


def delete_jd(db: Session, jd_id: int) -> bool:
    jd = db.get(JobDescription, jd_id)
    if jd is None:
        return False
    db.delete(jd)
    db.commit()
    return True
