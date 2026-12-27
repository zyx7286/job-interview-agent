"""匹配分析接口：简历 + JD -> 匹配度报告。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas import (
    EvidencePoint,
    JobRequirements,
    MatchResult,
    ResumeData,
    SkillCoverage,
    Suggestion,
)
from app.services import job_service, match_service, resume_service
from app.services.match_service import MatchError

router = APIRouter(prefix="/api", tags=["匹配分析"])


class MatchIn(BaseModel):
    model_config = ConfigDict(title="匹配分析请求")

    resume_id: int = Field(title="简历编号")
    jd_id: int = Field(title="JD 编号")


class MatchOut(BaseModel):
    model_config = ConfigDict(title="匹配分析结果")

    resume_id: int = Field(title="简历编号")
    jd_id: int = Field(title="JD 编号")
    final_score: int = Field(title="综合得分", description="规则分 40% + 模型分 60%")
    rule_score: int = Field(title="规则分", description="必备技能覆盖率 × 100")
    llm_score: int = Field(title="模型分")
    coverage: SkillCoverage = Field(title="技能覆盖率")
    summary: str = Field(title="总体评价")
    matched: list[EvidencePoint] = Field(default_factory=list, title="匹配点")
    gaps: list[EvidencePoint] = Field(default_factory=list, title="缺口")
    suggestions: list[Suggestion] = Field(default_factory=list, title="改写建议")


@router.post(
    "/match",
    response_model=MatchOut,
    summary="匹配分析",
    description="根据简历编号和 JD 编号，计算技能覆盖率并由模型给出优势、缺口与改写建议。",
)
async def match_resume_to_jd(payload: MatchIn, db: Session = Depends(get_db)):
    resume = resume_service.get_resume(db, payload.resume_id)
    if resume is None:
        raise HTTPException(status_code=404, detail="简历不存在")
    jd = job_service.get_jd(db, payload.jd_id)
    if jd is None:
        raise HTTPException(status_code=404, detail="JD 不存在")

    try:
        result: MatchResult = await match_service.analyze_match(
            ResumeData.model_validate(resume.structured),
            JobRequirements.model_validate(jd.requirements),
            resume_text=resume.raw_text,
            jd_text=jd.raw_text,
        )
    except MatchError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return MatchOut(
        resume_id=resume.id,
        jd_id=jd.id,
        final_score=result.final_score,
        rule_score=result.rule_score,
        llm_score=result.llm_score,
        coverage=result.coverage,
        summary=result.summary,
        matched=result.matched,
        gaps=result.gaps,
        suggestions=result.suggestions,
    )
