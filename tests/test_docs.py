import pytest
from fastapi.testclient import TestClient

from app.db.session import get_db
from app.main import app


@pytest.fixture()
def client(db_session):
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_chinese_docs_page(client):
    resp = client.get("/docs")
    assert resp.status_code == 200
    html = resp.text
    assert "求职助手 Agent · 接口文档" in html
    assert "发送请求" in html
    # 中文页面里不应再出现 Swagger 的英文按钮
    assert "Try it out" not in html
    assert "swagger-ui" not in html


def test_openapi_tags_and_titles_are_chinese(client):
    spec = client.get("/openapi.json").json()
    tag_names = {t["name"] for t in spec.get("tags", [])}
    assert {"默认", "简历", "岗位 JD"} <= tag_names

    resume_schema = spec["components"]["schemas"]["ResumeTextIn"]
    assert resume_schema["title"] == "提交简历文本"
    assert resume_schema["properties"]["text"]["title"] == "简历内容"
    assert resume_schema["properties"]["text"]["description"] == "简历纯文本内容"

    op = spec["paths"]["/api/resumes"]["post"]
    assert op["summary"] == "提交简历文本"
    assert op["tags"] == ["简历"]
