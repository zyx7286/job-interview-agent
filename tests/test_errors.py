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


def test_validation_error_is_chinese(client):
    resp = client.post("/api/resumes", json={})
    assert resp.status_code == 422
    body = resp.json()
    assert "缺少必填字段" in body["detail"]
    assert body["errors"][0]["field"] == "text"
    assert body["errors"][0]["message"] == "缺少必填字段"


def test_validation_min_length_is_chinese(client):
    resp = client.post("/api/jds", json={"raw_text": ""})
    assert resp.status_code == 422
    body = resp.json()
    assert "长度不能少于 1 个字符" in body["detail"]


def test_invalid_json_body_is_chinese(client):
    resp = client.post(
        "/api/resumes",
        content=b"{not json",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert "请求体不是合法的 JSON" in body["detail"]
    assert body["errors"][0]["field"] == "请求体"


def test_default_404_and_405_are_chinese(client):
    resp = client.get("/api/no-such-route")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "接口不存在"

    resp = client.post("/api/health")
    assert resp.status_code == 405
    assert resp.json()["detail"] == "不支持该请求方法"


def test_custom_404_detail_is_preserved(client):
    resp = client.get("/api/resumes/999")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "简历不存在"
