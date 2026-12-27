"""模拟面试 Agent 的工具集。

四个工具：
- search_text        在简历 / JD 原文中检索相关片段
- get_resume_section 读取简历的某一结构化部分
- score_answer       对候选人一轮回答打分（调用 LLM）
- save_note          记录本次面试暴露的薄弱点 / 亮点

对外接口：
- tool_schemas() -> list[dict]                  OpenAI function calling 格式
- execute_tool(name, arguments, ctx) -> dict    统一执行入口，返回结果字典
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.llm.client import LLMProvider
from app.parsers.common import StructuredParseError, parse_with_llm
from app.schemas import AnswerScore, JobRequirements, ResumeData

logger = logging.getLogger(__name__)


class ToolError(RuntimeError):
    """工具参数不合法或执行失败。"""


@dataclass
class ToolContext:
    """一次面试会话内工具共享的数据。"""

    resume: ResumeData | None = None
    resume_text: str = ""
    jd: JobRequirements | None = None
    jd_text: str = ""
    provider: LLMProvider | None = None
    notes: list[dict[str, str]] = field(default_factory=list)
    scores: list[dict[str, Any]] = field(default_factory=list)


# ---------- 工具定义（给 LLM 看的 schema） ----------
def tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_text",
                "description": "在候选人的简历原文或岗位 JD 原文中检索包含关键词的句子片段，用于核实原文内容、引用依据。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索关键词或短语，例如 'Redis 分布式锁'、'Kafka'"},
                        "source": {
                            "type": "string",
                            "enum": ["all", "resume", "jd"],
                            "description": "检索范围：all=简历和 JD，resume=只查简历，jd=只查 JD",
                        },
                        "top_k": {"type": "integer", "description": "返回的片段数量，1~5，默认 3"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_resume_section",
                "description": "读取候选人结构化简历中的某一部分内容，例如教育经历、实习经历、项目经历、技能。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section": {
                            "type": "string",
                            "enum": [
                                "basic",
                                "education",
                                "experience",
                                "projects",
                                "skills",
                                "certificates",
                                "self_evaluation",
                                "all",
                            ],
                            "description": "要读取的部分：basic 基本信息 / education 教育经历 / experience 实习或工作经历 / projects 项目经历 / skills 技能 / certificates 证书 / self_evaluation 自我评价 / all 全部",
                        }
                    },
                    "required": ["section"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "score_answer",
                "description": "对候选人的一轮面试回答进行评分（0-100），给出亮点、不足和改进建议。每轮回答结束后调用一次。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "面试官提出的问题"},
                        "answer": {"type": "string", "description": "候选人的原始回答"},
                        "criteria": {
                            "type": "string",
                            "description": "评分要点 / 参考答案要点（可选，越具体评分越准确）",
                        },
                    },
                    "required": ["question", "answer"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "save_note",
                "description": "记录本次面试暴露的薄弱点、亮点或待办，供最后生成面试报告使用。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "note": {"type": "string", "description": "要记录的简短结论"},
                        "category": {
                            "type": "string",
                            "enum": ["weakness", "strength", "other"],
                            "description": "类别：weakness 薄弱点 / strength 亮点 / other 其他",
                        },
                    },
                    "required": ["note"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_questions",
                "description": "从面试题库中检索与主题相关的题目、评分要点和参考答案。出题和调用 score_answer 打分前，应先检索相关题目；把返回的 key_points 作为评分要点 criteria，参考 answer_outline 判断回答质量。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索内容，例如 'Redis 缓存一致性'、'消息队列 幂等'"},
                        "top_k": {"type": "integer", "description": "返回题目数量，1~5，默认 3"},
                        "job_tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选：岗位方向标签过滤，例如 ['后端']；不传则不过滤",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
    ]


# ---------- 1. search_text ----------
_SENTENCE_SPLIT = re.compile(r"[\n\r。！？；!?;]+")
_CN_CHUNK = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9+#._-]*")


def _query_terms(query: str) -> list[str]:
    """把查询拆成检索词：英文单词 + 中文二元组（兼顾子串匹配）。"""
    terms: list[str] = []
    for w in _ASCII_WORD.findall(query):
        w = w.lower()
        # 同时加入完整的英文短语词和其部分，便于 "spring boot" 命中 "springboot"
        terms.append(w.replace(" ", ""))
    for chunk in _CN_CHUNK.findall(query):
        if len(chunk) <= 2:
            terms.append(chunk)
        else:
            terms.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    # 去重并保序
    seen: set[str] = set()
    out = []
    for t in terms:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _segments(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _search_in(text: str, query: str, top_k: int) -> list[dict[str, Any]]:
    terms = _query_terms(query)
    if not terms or not text:
        return []
    scored: list[tuple[int, int, str]] = []
    for seg in _segments(text):
        hay = seg.lower()
        score = sum(1 for t in terms if t in hay)
        if score > 0:
            scored.append((score, len(seg), seg))
    # 命中词越多越靠前；同分时短句优先（信息密度高）
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [
        {"text": seg, "score": score} for score, _len, seg in scored[:top_k]
    ]


async def search_text(arguments: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    query = str(arguments.get("query") or "").strip()
    if not query:
        raise ToolError("search_text 缺少 query 参数")
    source = arguments.get("source", "all")
    if source not in ("all", "resume", "jd"):
        raise ToolError("source 只能是 all / resume / jd")
    try:
        top_k = int(arguments.get("top_k", 3))
    except (TypeError, ValueError) as e:
        raise ToolError("top_k 必须是整数") from e
    top_k = max(1, min(5, top_k))

    results: list[dict[str, Any]] = []
    if source in ("all", "resume"):
        for r in _search_in(ctx.resume_text, query, top_k):
            results.append({"source": "resume", **r})
    if source in ("all", "jd"):
        for r in _search_in(ctx.jd_text, query, top_k):
            results.append({"source": "jd", **r})
    results.sort(key=lambda x: (-x["score"], len(x["text"])))
    results = results[:top_k]
    return {"query": query, "results": results}


# ---------- 2. get_resume_section ----------
_SECTIONS = {
    "basic",
    "education",
    "experience",
    "projects",
    "skills",
    "certificates",
    "self_evaluation",
    "all",
}


async def get_resume_section(arguments: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    section = str(arguments.get("section") or "").strip()
    if section not in _SECTIONS:
        raise ToolError(
            "section 不合法，可选值：" + " / ".join(sorted(_SECTIONS))
        )
    if ctx.resume is None:
        raise ToolError("当前会话没有绑定简历")
    data = ctx.resume.model_dump()
    if section == "all":
        return data
    return {section: data[section]}


# ---------- 3. score_answer ----------
_SCORE_SYSTEM_PROMPT = """你是一名经验丰富的技术面试官，负责评估候选人对面试问题的回答。请输出一个 JSON 对象。

要求：
1. 只输出一个合法的 JSON 对象，不要输出任何解释、Markdown 代码块或多余文字。
2. 严格遵循给定的 JSON Schema：score 为 0~100 的整数；strengths 列出回答的亮点；weaknesses 列出不足或错误；feedback 给出具体、可操作的改进建议。
3. 评分维度：与问题的相关性、技术准确性、逻辑清晰度、是否有具体例子或数据支撑、表达是否简洁。
4. 如果提供了"评分要点"，请以要点作为主要依据逐条对照；回答中存在事实性错误时应明显扣分。
5. 如果回答过于简短、答非所问或明显是"不知道"，score 应低于 40，并在 weaknesses 中明确指出。
6. 全部使用简体中文。"""


async def score_answer(arguments: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    question = str(arguments.get("question") or "").strip()
    answer = str(arguments.get("answer") or "").strip()
    criteria = str(arguments.get("criteria") or "").strip()
    if not question or not answer:
        raise ToolError("score_answer 需要同时提供 question 和 answer")

    content = (
        f"【面试问题】\n{question}\n\n"
        f"【候选人回答】\n{answer}\n\n"
        f"【评分要点】\n{criteria or '（未提供，请按通用标准评分）'}"
    )
    try:
        result: AnswerScore = await parse_with_llm(
            content,
            system_prompt=_SCORE_SYSTEM_PROMPT,
            schema_cls=AnswerScore,
            provider=ctx.provider,
            max_retries=2,
            content_label="待评分材料",
        )
    except StructuredParseError as e:
        raise ToolError(f"回答评分失败：{e}") from e

    record = {"question": question, "answer": answer, **result.model_dump()}
    ctx.scores.append(record)
    return record


# ---------- 4. save_note ----------
_NOTE_CATEGORIES = ("weakness", "strength", "other")


async def save_note(arguments: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    note = str(arguments.get("note") or "").strip()
    if not note:
        raise ToolError("save_note 缺少 note 参数")
    category = arguments.get("category", "weakness")
    if category not in _NOTE_CATEGORIES:
        raise ToolError("category 只能是 weakness / strength / other")
    item = {"category": category, "note": note}
    ctx.notes.append(item)
    return {"saved": True, "note": item, "total_notes": len(ctx.notes)}


# ---------- 5. search_questions（题库 RAG 检索） ----------
async def search_questions(arguments: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    query = str(arguments.get("query") or "").strip()
    if not query:
        raise ToolError("search_questions 缺少 query 参数")
    try:
        top_k = int(arguments.get("top_k", 3))
    except (TypeError, ValueError) as e:
        raise ToolError("top_k 必须是整数") from e
    top_k = max(1, min(5, top_k))

    job_tags = arguments.get("job_tags")
    if job_tags is not None:
        if not isinstance(job_tags, list) or not all(isinstance(t, str) for t in job_tags):
            raise ToolError("job_tags 必须是字符串数组")
        job_tags = [t.strip() for t in job_tags if t.strip()] or None

    try:
        from app.rag.pipeline import get_retriever

        retriever = get_retriever()
    except Exception as e:
        raise ToolError(f"题库检索器不可用：{e}") from e

    results = retriever.search(query, top_k=top_k, job_tags=job_tags)
    return {
        "query": query,
        "results": [
            {
                "id": r["id"],
                "question": r.get("question", ""),
                "category": r.get("category", ""),
                "difficulty": r.get("difficulty", ""),
                "key_points": r.get("key_points", []),
                "answer_outline": r.get("answer_outline", ""),
                "score": r.get("score", 0.0),
            }
            for r in results
        ],
    }


# ---------- 统一执行入口 ----------
_TOOL_FUNCS = {
    "search_text": search_text,
    "get_resume_section": get_resume_section,
    "score_answer": score_answer,
    "save_note": save_note,
    "search_questions": search_questions,
}


async def execute_tool(name: str, arguments: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """按工具名分发给对应实现。参数错误抛 ToolError。"""
    func = _TOOL_FUNCS.get(name)
    if func is None:
        raise ToolError(f"未知工具：{name}")
    if not isinstance(arguments, dict):
        raise ToolError("工具参数必须是 JSON 对象")
    return await func(arguments, ctx)
