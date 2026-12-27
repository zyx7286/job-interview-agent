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


def test_frontend_index_is_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "求职助手 Agent" in html
    assert "上传并解析简历" in html
    assert "解析并保存 JD" in html
    assert "开始匹配分析" in html


def test_interview_page_is_served(client):
    resp = client.get("/interview.html")
    assert resp.status_code == 200
    html = resp.text
    assert "模拟面试" in html
    assert "开始面试" in html
    assert "生成面试报告" in html
    assert "调用工具" in html


def test_index_links_to_interview_page(client):
    assert "/interview.html" in client.get("/").text


def test_api_still_takes_priority_over_static(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/docs").status_code == 200
