import pytest
from fastapi.testclient import TestClient

from app.db.session import get_db
from app.main import app
from app.schemas import BasicInfo, JobRequirements, ResumeData
from app.services import job_service, resume_service


@pytest.fixture()
def client(db_session):
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture()
def fake_parsers(monkeypatch):
    async def fake_parse_resume(text):
        return ResumeData(basic=BasicInfo(name="张三"), skills=["Python"])

    async def fake_parse_jd(text):
        return JobRequirements(title="后端开发实习生", skills_required=["Python"])

    monkeypatch.setattr(resume_service, "parse_resume", fake_parse_resume)
    monkeypatch.setattr(job_service, "parse_jd", fake_parse_jd)


def test_resume_text_crud(client, fake_parsers):
    # 创建
    resp = client.post("/api/resumes", json={"text": "张三的简历内容", "filename": "张三.md"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == 1
    assert body["candidate_name"] == "张三"
    assert body["structured"]["skills"] == ["Python"]

    # 列表
    lst = client.get("/api/resumes")
    assert lst.status_code == 200
    assert len(lst.json()) == 1 and lst.json()[0]["candidate_name"] == "张三"

    # 详情
    detail = client.get("/api/resumes/1")
    assert detail.status_code == 200
    assert detail.json()["raw_text"] == "张三的简历内容"

    # 删除
    assert client.delete("/api/resumes/1").status_code == 200
    assert client.get("/api/resumes/1").status_code == 404
    assert client.delete("/api/resumes/1").status_code == 404


def test_resume_upload_txt(client, fake_parsers):
    files = {"file": ("张三.txt", "张三的简历内容".encode("utf-8"), "text/plain")}
    resp = client.post("/api/resumes/upload", files=files)
    assert resp.status_code == 200
    assert resp.json()["filename"] == "张三.txt"


def test_resume_upload_unsupported_type(client, fake_parsers):
    files = {"file": ("张三.docx", b"whatever", "application/octet-stream")}
    resp = client.post("/api/resumes/upload", files=files)
    assert resp.status_code == 400
    assert "不支持的文件类型" in resp.json()["detail"]


def test_resume_upload_empty_file(client, fake_parsers):
    files = {"file": ("empty.txt", b"", "text/plain")}
    resp = client.post("/api/resumes/upload", files=files)
    assert resp.status_code == 400


def test_jd_crud(client, fake_parsers):
    resp = client.post("/api/jds", json={"raw_text": "后端实习 JD 内容"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == 1
    assert body["title"] == "后端开发实习生"
    assert body["requirements"]["skills_required"] == ["Python"]

    assert len(client.get("/api/jds").json()) == 1
    assert client.get("/api/jds/1").status_code == 200
    assert client.delete("/api/jds/1").status_code == 200
    assert client.get("/api/jds/1").status_code == 404


def test_jd_raw_plain_text(client, fake_parsers):
    jd_text = "# 后端开发实习生\n\n岗位职责：\n1. 写后端代码\n"
    resp = client.post(
        "/api/jds/raw",
        content=jd_text.encode("utf-8"),
        headers={"Content-Type": "text/plain; charset=utf-8"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["title"] == "后端开发实习生"
    assert body["raw_text"] == jd_text.strip()
    assert body["requirements"]["skills_required"] == ["Python"]


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
