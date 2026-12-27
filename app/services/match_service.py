"""匹配分析：规则计算技能覆盖率 + LLM 定性分析，加权得出综合分。"""

from __future__ import annotations

import json
import logging
import re

from app.llm.client import LLMProvider
from app.parsers.common import StructuredParseError, parse_with_llm
from app.schemas import (
    JobRequirements,
    LlmMatchAnalysis,
    MatchResult,
    ResumeData,
    SkillCoverage,
)

logger = logging.getLogger(__name__)

RULE_WEIGHT = 0.4
LLM_WEIGHT = 0.6


class MatchError(RuntimeError):
    """匹配分析失败。"""


# ---------- 1. 规则：技能覆盖率 ----------
def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def _skill_in_text(skill: str, haystack_norm: str, haystack_raw: str) -> bool:
    """判断技能是否出现在简历中。

    - 纯 ASCII 技能（如 Java）用词边界匹配，避免 Java 命中 JavaScript；
    - 含中文技能（如 消息队列）用子串匹配。
    """
    if not skill.strip():
        return False
    if skill.isascii():
        tokens = skill.strip().split()
        if not tokens:
            return False
        # 词与词之间允许 0 个或多个空白：既匹配 "spring boot" 也匹配 "SpringBoot"
        body = r"\s*".join(re.escape(t) for t in tokens)
        pattern = r"(?<![a-zA-Z0-9+#])" + body + r"(?![a-zA-Z0-9+#])"
        return re.search(pattern, haystack_raw, flags=re.IGNORECASE) is not None
    return _normalize(skill) in haystack_norm


def compute_skill_coverage(
    resume: ResumeData,
    jd: JobRequirements,
    resume_text: str = "",
) -> SkillCoverage:
    skills_text = " ".join(resume.skills)
    raw = f"{skills_text}\n{resume_text}"
    haystack_norm = _normalize(raw)

    def split(skills: list[str]) -> tuple[list[str], list[str]]:
        matched, missing = [], []
        seen: set[str] = set()
        for s in skills:
            key = _normalize(s)
            if not key or key in seen:
                continue
            seen.add(key)
            (matched if _skill_in_text(s, haystack_norm, raw) else missing).append(s)
        return matched, missing

    req_matched, req_missing = split(jd.skills_required)
    pref_matched, pref_missing = split(jd.skills_preferred)

    req_total = len(req_matched) + len(req_missing)
    pref_total = len(pref_matched) + len(pref_missing)
    req_cov = len(req_matched) / req_total if req_total else 1.0
    pref_cov = len(pref_matched) / pref_total if pref_total else 1.0

    return SkillCoverage(
        required_total=req_total,
        required_matched=req_matched,
        required_missing=req_missing,
        preferred_total=pref_total,
        preferred_matched=pref_matched,
        preferred_missing=pref_missing,
        required_coverage=round(req_cov, 4),
        preferred_coverage=round(pref_cov, 4),
    )


# ---------- 2. LLM：定性分析 ----------
_SYSTEM_PROMPT = """你是一名资深招聘顾问，负责评估候选人与岗位的匹配度。请根据给出的规则统计、结构化简历、结构化岗位要求和原文，输出一个 JSON 对象。

要求：
1. 只输出一个合法的 JSON 对象，不要输出任何解释、Markdown 代码块或多余文字。
2. 严格遵循给定的 JSON Schema，字段缺失时用空字符串 "" 或空数组 []。
3. 禁止编造：matched 和 gaps 中的每一条 evidence，都必须引用简历或 JD 中的原文片段（可截取关键句），不得虚构候选人的经历、技能或数字。
4. score 为 0~100 的综合评分，综合考虑：必备技能覆盖情况（参考规则统计）、经历与岗位职责的相关性、项目经验、学历与年限等。不要简单等于技能覆盖率。
5. matched 列出 3~6 条匹配要点；gaps 列出 2~5 条缺失或薄弱的点（没有明显缺口时可以少列，但 evidence 要说明判断依据）；suggestions 给出 2~5 条具体、可执行的简历改写或补充建议，target 指明针对哪条岗位要求或简历的哪一部分。
6. 全部使用简体中文。"""


def _build_user_content(
    resume: ResumeData,
    jd: JobRequirements,
    coverage: SkillCoverage,
    resume_text: str,
    jd_text: str,
) -> str:
    return (
        "【规则统计：技能覆盖率】\n"
        f"{coverage.model_dump_json()}\n\n"
        "【结构化简历】\n"
        f"{resume.model_dump_json()}\n\n"
        "【结构化岗位要求】\n"
        f"{jd.model_dump_json()}\n\n"
        "【简历原文】\n"
        f"{resume_text or '（未提供）'}\n\n"
        "【岗位 JD 原文】\n"
        f"{jd_text or '（未提供）'}"
    )


async def analyze_match(
    resume: ResumeData,
    jd: JobRequirements,
    resume_text: str = "",
    jd_text: str = "",
    provider: LLMProvider | None = None,
    max_retries: int = 2,
) -> MatchResult:
    """规则分 + 模型分加权得出最终匹配结果。"""
    coverage = compute_skill_coverage(resume, jd, resume_text)
    rule_score = round(coverage.required_coverage * 100)

    try:
        analysis: LlmMatchAnalysis = await parse_with_llm(
            _build_user_content(resume, jd, coverage, resume_text, jd_text),
            system_prompt=_SYSTEM_PROMPT,
            schema_cls=LlmMatchAnalysis,
            provider=provider,
            max_retries=max_retries,
            content_label="待分析材料",
        )
    except StructuredParseError as e:
        raise MatchError(f"匹配分析失败：{e}") from e

    final_score = round(RULE_WEIGHT * rule_score + LLM_WEIGHT * analysis.score)

    return MatchResult(
        final_score=final_score,
        rule_score=rule_score,
        llm_score=analysis.score,
        coverage=coverage,
        summary=analysis.summary,
        matched=analysis.matched,
        gaps=analysis.gaps,
        suggestions=analysis.suggestions,
    )
