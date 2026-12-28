import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.db.models import JobDescription, Resume
from app.db.session import get_db
from app.main import app
from app.schemas import JobRequirements, LlmMatchAnalysis, ResumeData
from app.services import match_service
from app.services.match_service import MatchError, analyze_match, compute_skill_coverage


def _resume(skills, text=""):
    return ResumeData(skills=skills), text


def _jd(required, preferred=None):
    return JobRequirements(
        title="后端开发实习生",
        skills_required=required,
        skills_preferred=preferred or [],
    )


def _fake_analysis(score=80):
    return LlmMatchAnalysis(
        score=score,
        summary="整体匹配度较高",
        matched=[{"point": "熟悉 Python 后端开发", "evidence": "技术栈：Python、FastAPI"}],
        gaps=[{"point": "缺少 Kafka 经验", "evidence": "了解消息队列（RabbitMQ / Kafka 等）"}],
        suggestions=[
            {"target": "消息队列", "suggestion": "补充 Kafka 相关项目或学习经历", "evidence": "了解消息队列"}
        ],
    )


# ---------- 规则：技能覆盖率 ----------
def test_skill_coverage_basic():
    resume, text = _resume(["Python", "Redis", "FastAPI"], "熟悉 Python 与 Redis")
    jd = _jd(["Python", "Redis", "Kafka"], ["Docker", "Linux"])
    cov = compute_skill_coverage(resume, jd, text)

    assert cov.required_total == 3
    assert set(cov.required_matched) == {"Python", "Redis"}
    assert cov.required_missing == ["Kafka"]
    assert cov.required_coverage == pytest.approx(2 / 3, abs=1e-3)
    assert cov.preferred_matched == []
    assert set(cov.preferred_missing) == {"Docker", "Linux"}
    assert cov.preferred_coverage == 0.0


def test_skill_coverage_word_boundary_avoids_false_positive():
    """简历里只有 JavaScript，不应命中 Java。"""
    resume, text = _resume(["JavaScript"], "熟悉 JavaScript 前端开发")
    jd = _jd(["Java"])
    cov = compute_skill_coverage(resume, jd, text)
    assert cov.required_missing == ["Java"]
    assert cov.required_coverage == 0.0


def test_skill_coverage_case_and_space_insensitive():
    resume, text = _resume(["SpringBoot"], "")
    jd = _jd(["spring boot"])
    cov = compute_skill_coverage(resume, jd, text)
    assert cov.required_matched == ["spring boot"]


def test_skill_coverage_chinese_skill_matches_raw_text():
    resume, text = _resume([], "做过消息队列相关的项目，了解分布式锁")
    jd = _jd(["消息队列", "分布式锁"])
    cov = compute_skill_coverage(resume, jd, text)
    assert cov.required_coverage == 1.0


def test_skill_coverage_no_required_skills_is_full():
    resume, text = _resume([], "")
    cov = compute_skill_coverage(resume, _jd([]), text)
    assert cov.required_total == 0
    assert cov.required_coverage == 1.0


def test_skill_coverage_dedupes_jd_skills():
    resume, text = _resume(["Python"], "")
    cov = compute_skill_coverage(resume, _jd(["Python", "python", "PYTHON"]), text)
    assert cov.required_total == 1
    assert cov.required_matched == ["Python"]


# ---------- 服务：加权综合分 ----------
class FakeProvider:
    def __init__(self, content: str):
        self.content = content
        self.last_messages = None

    async def complete(self, messages, tools=None, **kwargs):
        from app.llm.client import LLMResponse

        self.last_messages = messages
        return LLMResponse(content=self.content)

    async def stream(self, messages, tools=None, **kwargs):  # pragma: no cover
        raise NotImplementedError
        yield


def test_analyze_match_weighted_score():
    resume, text = _resume(["Python", "Redis"], "熟悉 Python 与 Redis")
    jd = _jd(["Python", "Redis", "Kafka"])  # 规则分 = 2/3 -> 67
    provider = FakeProvider(_fake_analysis(score=80).model_dump_json())

    result = asyncio.run(analyze_match(resume, jd, text, "JD 原文", provider=provider))

    assert result.rule_score == 67
    assert result.llm_score == 80
    # round(0.4*67 + 0.6*80) = round(26.8 + 48) = 75
    assert result.final_score == 75
    assert result.summary == "整体匹配度较高"
    assert len(result.matched) == 1 and len(result.gaps) == 1 and len(result.suggestions) == 1

    # 提示词里应带给模型：规则统计、结构化数据、原文
    user_msg = provider.last_messages[1]["content"]
    assert "规则统计" in user_msg
    assert "JD 原文" in user_msg
    assert "Kafka" in user_msg


def test_analyze_match_raises_on_bad_llm_output():
    resume, text = _resume(["Python"], "")
    provider = FakeProvider("不是 JSON")
    with pytest.raises(MatchError):
        asyncio.run(analyze_match(resume, _jd(["Python"]), text, "", provider=provider, max_retries=0))


# ---------- 接口 ----------
@pytest.fixture()
def client(db_session):
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_match_api(db_session, client, monkeypatch):
    resume = Resume(
        filename="张三.md",
        raw_text="熟悉 Python 与 Redis",
        structured=ResumeData(skills=["Python", "Redis"]).model_dump(),
    )
    jd = JobDescription(
        title="后端开发实习生",
        raw_text="要求熟悉 Python、Redis、Kafka",
        requirements=_jd(["Python", "Redis", "Kafka"]).model_dump(),
    )
    db_session.add_all([resume, jd])
    db_session.commit()

    async def fake_analyze_match(resume_data, jd_req, resume_text="", jd_text="", provider=None, **kwargs):
        from app.schemas import EvidencePoint, MatchResult

        return MatchResult(
            final_score=75,
            rule_score=67,
            llm_score=80,
            coverage=compute_skill_coverage(resume_data, jd_req, resume_text),
            summary="整体匹配度较高",
            matched=[EvidencePoint(point="熟悉 Python", evidence="熟悉 Python 与 Redis")],
            gaps=[EvidencePoint(point="缺少 Kafka", evidence="要求熟悉 Kafka")],
            suggestions=[],
        )

    monkeypatch.setattr(match_service, "analyze_match", fake_analyze_match)

    resp = client.post("/api/match", json={"resume_id": resume.id, "jd_id": jd.id})
    assert resp.status_code == 200
    body = resp.json()
    assert body["resume_id"] == resume.id and body["jd_id"] == jd.id
    assert body["final_score"] == 75
    assert body["coverage"]["required_missing"] == ["Kafka"]


def test_match_api_not_found(db_session, client):
    resp = client.post("/api/match", json={"resume_id": 1, "jd_id": 1})
    assert resp.status_code == 404
    assert resp.json()["detail"] == "简历不存在"


# ---------- 兼容 JD 把技能写成一句话 ----------
def test_skill_coverage_handles_phrase_style_skills():
    """大模型解析 JD 时有时会输出带括号/“或”的整句要求，规则层应能正确命中。"""
    resume, text = _resume(
        ["Python", "Java", "MySQL", "Redis", "RabbitMQ", "Linux", "Git"],
        "做过消息队列相关项目，编写了 30 多个单元测试，主修数据结构等课程",
    )
    jd = _jd(
        [
            "Python 或 Java 至少一门语言",
            "数据结构与算法",
            "MySQL（索引、事务与 SQL 优化）",
            "Redis",
            "消息队列（RabbitMQ / Kafka 等）",
            "Linux 常用命令",
            "Git 工作流",
            "单元测试",
        ]
    )
    cov = compute_skill_coverage(resume, jd, text)
    assert cov.required_coverage == 1.0, cov.required_missing
    assert cov.required_missing == []


def test_skill_variants_still_respect_boundaries():
    resume, text = _resume(["JavaScript"], "熟悉 JavaScript")
    cov = compute_skill_coverage(resume, _jd(["Java", "Java 或 Go 至少一门语言"]), text)
    assert cov.required_coverage == 0.0
