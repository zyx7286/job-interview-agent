import asyncio

import pytest

from app.parsers.jd_parser import JdParseError
from app.parsers.resume_parser import ResumeParseError
from app.schemas import BasicInfo, JobRequirements, ResumeData
from app.services import job_service, resume_service


def _fake_resume(text):
    return ResumeData(basic=BasicInfo(name="张三"))


def _fake_jd(text):
    return JobRequirements(title="后端开发实习生", skills_required=["Python"])


def test_create_resume_from_text(db_session, monkeypatch):
    async def fake_parse_resume(text):
        return _fake_resume(text)

    monkeypatch.setattr(resume_service, "parse_resume", fake_parse_resume)

    resume = asyncio.run(resume_service.create_resume_from_text(db_session, "  简历内容  ", "a.md"))
    assert resume.id is not None
    assert resume.raw_text == "简历内容"
    assert resume.structured["basic"]["name"] == "张三"
    assert resume_service.get_resume(db_session, resume.id).filename == "a.md"


def test_create_resume_from_bytes_unsupported_type(db_session):
    with pytest.raises(ResumeParseError):
        asyncio.run(resume_service.create_resume_from_bytes(db_session, "a.docx", b"x"))


def test_create_resume_empty_text(db_session):
    with pytest.raises(ResumeParseError):
        asyncio.run(resume_service.create_resume_from_text(db_session, "   "))


def test_list_and_delete_resume(db_session, monkeypatch):
    async def fake_parse_resume(text):
        return _fake_resume(text)

    monkeypatch.setattr(resume_service, "parse_resume", fake_parse_resume)
    r1 = asyncio.run(resume_service.create_resume_from_text(db_session, "内容1"))
    r2 = asyncio.run(resume_service.create_resume_from_text(db_session, "内容2"))

    ids = [r.id for r in resume_service.list_resumes(db_session)]
    assert set(ids) == {r1.id, r2.id}
    assert resume_service.delete_resume(db_session, r1.id) is True
    assert resume_service.delete_resume(db_session, r1.id) is False
    assert resume_service.get_resume(db_session, r1.id) is None


def test_create_jd_title_fallback(db_session, monkeypatch):
    async def fake_parse_jd(text):
        return JobRequirements(title="")

    monkeypatch.setattr(job_service, "parse_jd", fake_parse_jd)
    jd = asyncio.run(job_service.create_jd(db_session, "第一行标题\n\n岗位职责..."))
    assert jd.title == "第一行标题"
    assert jd.requirements["skills_required"] == []


def test_create_jd_uses_explicit_title(db_session, monkeypatch):
    async def fake_parse_jd(text):
        return _fake_jd(text)

    monkeypatch.setattr(job_service, "parse_jd", fake_parse_jd)
    jd = asyncio.run(job_service.create_jd(db_session, "JD 内容", title="我起的标题"))
    assert jd.title == "我起的标题"


def test_create_jd_empty_text(db_session):
    with pytest.raises(JdParseError):
        asyncio.run(job_service.create_jd(db_session, "   "))
