"""核心数据模型：简历、岗位 JD 等结构化数据。"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class BasicInfo(BaseModel):
    model_config = ConfigDict(title="基本信息")

    name: str = Field("", title="姓名")
    phone: str = Field("", title="电话")
    email: str = Field("", title="邮箱")
    location: str = Field("", title="所在城市")
    summary: str = Field("", title="个人简介", description="个人简介 / 求职意向")


class Education(BaseModel):
    model_config = ConfigDict(title="教育经历")

    school: str = Field("", title="学校")
    major: str = Field("", title="专业")
    degree: str = Field("", title="学历")
    start_date: str = Field("", title="入学时间")
    end_date: str = Field("", title="毕业时间")
    highlights: list[str] = Field(default_factory=list, title="亮点")


class Experience(BaseModel):
    model_config = ConfigDict(title="工作/实习经历")

    company: str = Field("", title="公司")
    role: str = Field("", title="职位")
    start_date: str = Field("", title="开始时间")
    end_date: str = Field("", title="结束时间")
    description: str = Field("", title="经历描述")
    highlights: list[str] = Field(default_factory=list, title="要点")


class Project(BaseModel):
    model_config = ConfigDict(title="项目经历")

    name: str = Field("", title="项目名称")
    role: str = Field("", title="角色")
    start_date: str = Field("", title="开始时间")
    end_date: str = Field("", title="结束时间")
    tech_stack: list[str] = Field(default_factory=list, title="技术栈")
    description: str = Field("", title="项目描述")
    highlights: list[str] = Field(default_factory=list, title="要点")


class ResumeData(BaseModel):
    model_config = ConfigDict(title="结构化简历")

    basic: BasicInfo = Field(default_factory=BasicInfo, title="基本信息")
    education: list[Education] = Field(default_factory=list, title="教育经历")
    experience: list[Experience] = Field(default_factory=list, title="工作/实习经历")
    projects: list[Project] = Field(default_factory=list, title="项目经历")
    skills: list[str] = Field(default_factory=list, title="技能清单")
    certificates: list[str] = Field(default_factory=list, title="证书")
    self_evaluation: str = Field("", title="自我评价")


class JobRequirements(BaseModel):
    model_config = ConfigDict(title="岗位要求")

    title: str = Field("", title="岗位名称")
    company: str = Field("", title="公司名称", description="原文未写明则留空")
    location: str = Field("", title="工作地点")
    education: str = Field("", title="学历要求")
    years_experience: str = Field("", title="工作年限", description="如 '3年以上'、'不限'")
    skills_required: list[str] = Field(default_factory=list, title="必备技能", description="明确要求的硬技能")
    skills_preferred: list[str] = Field(default_factory=list, title="加分技能", description="加分项 / 优先条件")
    responsibilities: list[str] = Field(default_factory=list, title="工作职责", description="工作职责要点")
    other_requirements: list[str] = Field(default_factory=list, title="其他要求")


class EvidencePoint(BaseModel):
    model_config = ConfigDict(title="要点（带依据）")

    point: str = Field(title="要点", description="结论性描述")
    evidence: str = Field(title="依据", description="引用简历或 JD 原文中的片段")


class Suggestion(BaseModel):
    model_config = ConfigDict(title="改进建议")

    target: str = Field(title="针对对象", description="针对哪条岗位要求或简历的哪一部分")
    suggestion: str = Field(title="建议内容", description="具体、可执行的改写或补充建议")
    evidence: str = Field("", title="依据", description="相关原文片段（可选）")


class SkillCoverage(BaseModel):
    model_config = ConfigDict(title="技能覆盖率（规则计算）")

    required_total: int = Field(title="必备技能总数")
    required_matched: list[str] = Field(default_factory=list, title="已具备的必备技能")
    required_missing: list[str] = Field(default_factory=list, title="缺失的必备技能")
    preferred_total: int = Field(title="加分技能总数")
    preferred_matched: list[str] = Field(default_factory=list, title="已具备的加分技能")
    preferred_missing: list[str] = Field(default_factory=list, title="缺失的加分技能")
    required_coverage: float = Field(title="必备技能覆盖率", description="0~1，没有必备技能时记为 1")
    preferred_coverage: float = Field(title="加分技能覆盖率", description="0~1，没有加分技能时记为 1")


class LlmMatchAnalysis(BaseModel):
    model_config = ConfigDict(title="匹配分析（模型输出）")

    score: int = Field(ge=0, le=100, title="模型评分", description="0-100 的综合评分")
    summary: str = Field(title="总体评价")
    matched: list[EvidencePoint] = Field(default_factory=list, title="匹配点")
    gaps: list[EvidencePoint] = Field(default_factory=list, title="缺口")
    suggestions: list[Suggestion] = Field(default_factory=list, title="改写建议")


class MatchResult(BaseModel):
    model_config = ConfigDict(title="匹配分析结果")

    final_score: int = Field(title="综合得分", description="规则分 40% + 模型分 60%")
    rule_score: int = Field(title="规则分", description="必备技能覆盖率 × 100")
    llm_score: int = Field(title="模型分")
    coverage: SkillCoverage = Field(title="技能覆盖率")
    summary: str = Field(title="总体评价")
    matched: list[EvidencePoint] = Field(default_factory=list, title="匹配点")
    gaps: list[EvidencePoint] = Field(default_factory=list, title="缺口")
    suggestions: list[Suggestion] = Field(default_factory=list, title="改写建议")


class AnswerScore(BaseModel):
    model_config = ConfigDict(title="回答评分")

    score: int = Field(ge=0, le=100, title="得分", description="0-100")
    strengths: list[str] = Field(default_factory=list, title="亮点")
    weaknesses: list[str] = Field(default_factory=list, title="不足")
    feedback: str = Field(title="点评", description="给候选人的具体改进建议")


class InterviewReportLlm(BaseModel):
    model_config = ConfigDict(title="面试总评（模型输出）")

    overall_comment: str = Field(title="总体评语", description="2~4 句话的总体评价")
    readiness: str = Field(title="面试准备度", description="只能从 准备充分 / 基本可以 / 还需加强 中选一个")
    strengths: list[str] = Field(default_factory=list, title="优势", description="综合各轮表现，3~5 条")
    weaknesses: list[str] = Field(default_factory=list, title="不足", description="综合各轮表现，3~5 条")
    action_plan: list[str] = Field(default_factory=list, title="改进计划", description="按优先级排序的具体可执行建议，3~5 条")


class InterviewReport(BaseModel):
    model_config = ConfigDict(title="面试报告")

    interview_id: int = Field(title="面试编号")
    resume_id: int = Field(title="简历编号")
    jd_id: int = Field(title="JD 编号")
    status: str = Field(title="状态")
    overall_score: int = Field(title="综合得分", description="各轮评分的平均值（四舍五入）")
    evaluation_count: int = Field(title="已评轮数")
    round_scores: list[int] = Field(default_factory=list, title="各轮得分", description="按时间顺序")
    readiness: str = Field(title="面试准备度", description="准备充分 / 基本可以 / 还需加强")
    overall_comment: str = Field(title="总体评语")
    strengths: list[str] = Field(default_factory=list, title="优势")
    weaknesses: list[str] = Field(default_factory=list, title="不足")
    action_plan: list[str] = Field(default_factory=list, title="改进计划")


def resume_json_schema() -> dict:
    """给 LLM 看的 JSON Schema（去掉 pydantic 的元信息，保持简洁）。"""
    return ResumeData.model_json_schema()
