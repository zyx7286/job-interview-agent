import asyncio
import json

import pytest

from app.llm.client import LLMResponse
from app.parsers.resume_parser import (
    ResumeParseError,
    _strip_code_fence,
    extract_text,
    parse_resume,
)
from app.schemas import ResumeData

VALID_JSON = {
    "basic": {
        "name": "张三",
        "phone": "138-0000-0000",
        "email": "zhangsan@example.com",
        "location": "杭州",
        "summary": "后端开发实习生",
    },
    "education": [
        {
            "school": "某某大学",
            "major": "计算机科学与技术",
            "degree": "本科",
            "start_date": "2022-09",
            "end_date": "2026-06",
            "highlights": ["GPA 3.6/4.0"],
        }
    ],
    "experience": [],
    "projects": [
        {
            "name": "校园二手交易平台",
            "role": "后端负责人",
            "start_date": "2024-03",
            "end_date": "2024-06",
            "tech_stack": ["Python", "FastAPI"],
            "description": "",
            "highlights": ["引入 Redis 缓存，QPS 从 200 提升到 800"],
        }
    ],
    "skills": ["Python", "FastAPI", "Redis"],
    "certificates": ["CET-6"],
    "self_evaluation": "",
}


class FakeProvider:
    """按预先给定的响应序列返回，模拟 LLM。"""

    def __init__(self, contents: list[str]):
        self.contents = contents
        self.calls = 0
        self.last_messages = None

    async def complete(self, messages, tools=None, **kwargs):
        self.last_messages = messages
        content = self.contents[min(self.calls, len(self.contents) - 1)]
        self.calls += 1
        return LLMResponse(content=content, usage={"total_tokens": 1})

    async def stream(self, messages, tools=None, **kwargs):  # pragma: no cover
        raise NotImplementedError
        yield


# ---------- 文本提取 ----------
def test_extract_text_markdown():
    text = extract_text("resume.md", "# 张三\n\nPython 开发".encode("utf-8"))
    assert "张三" in text and "Python 开发" in text


def test_extract_text_utf8_bom_and_gbk():
    assert extract_text("a.txt", "\ufeff你好".encode("utf-8")) == "你好"
    assert extract_text("a.txt", "你好".encode("gbk")) == "你好"


def test_extract_text_unsupported_type():
    with pytest.raises(ResumeParseError):
        extract_text("resume.docx", b"whatever")


def test_extract_text_empty():
    with pytest.raises(ResumeParseError):
        extract_text("resume.txt", b"   \n  ")


# ---------- 工具函数 ----------
def test_strip_code_fence():
    assert _strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert _strip_code_fence('{"a": 1}') == '{"a": 1}'


# ---------- LLM 解析 ----------
def test_parse_resume_valid():
    provider = FakeProvider([json.dumps(VALID_JSON, ensure_ascii=False)])
    result = asyncio.run(parse_resume("简历文本", provider=provider))
    assert isinstance(result, ResumeData)
    assert result.basic.name == "张三"
    assert result.projects[0].tech_stack == ["Python", "FastAPI"]
    assert provider.calls == 1
    # 用户消息里应包含简历原文和 Schema
    assert "简历文本" in provider.last_messages[1]["content"]


def test_parse_resume_with_code_fence():
    provider = FakeProvider(["```json\n" + json.dumps(VALID_JSON, ensure_ascii=False) + "\n```"])
    result = asyncio.run(parse_resume("简历文本", provider=provider))
    assert result.basic.name == "张三"


def test_parse_resume_retries_on_invalid_json_then_succeeds():
    provider = FakeProvider(
        [
            "这不是 JSON",
            json.dumps(VALID_JSON, ensure_ascii=False),
        ]
    )
    result = asyncio.run(parse_resume("简历文本", provider=provider, max_retries=2))
    assert result.basic.name == "张三"
    assert provider.calls == 2


def test_parse_resume_raises_after_retries_exhausted():
    provider = FakeProvider(["不是 JSON", "还是不是 JSON", "依然不是 JSON"])
    with pytest.raises(ResumeParseError):
        asyncio.run(parse_resume("简历文本", provider=provider, max_retries=2))
    assert provider.calls == 3


class RateLimitError(Exception):
    status_code = 429


def test_parse_resume_retries_on_rate_limit(monkeypatch):
    import app.parsers.common as common

    monkeypatch.setattr(common, "RATE_LIMIT_WAITS", (0.0, 0.0))

    class FlakyProvider(FakeProvider):
        async def complete(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RateLimitError("Error code: 429 - 访问量过大")
            return LLMResponse(content=json.dumps(VALID_JSON, ensure_ascii=False))

    provider = FlakyProvider([])
    result = asyncio.run(parse_resume("简历文本", provider=provider, max_retries=2))
    assert result.basic.name == "张三"
    assert provider.calls == 2


def test_parse_resume_rate_limit_message_is_friendly(monkeypatch):
    import app.parsers.common as common

    monkeypatch.setattr(common, "RATE_LIMIT_WAITS", (0.0, 0.0))

    class AlwaysBusyProvider(FakeProvider):
        async def complete(self, messages, tools=None, **kwargs):
            self.calls += 1
            raise RateLimitError("Error code: 429 - 访问量过大")

    provider = AlwaysBusyProvider([])
    with pytest.raises(ResumeParseError) as exc_info:
        asyncio.run(parse_resume("简历文本", provider=provider, max_retries=1))
    assert "模型服务繁忙" in str(exc_info.value)


def test_parse_resume_tolerates_missing_fields():
    """模型漏字段时应使用默认值，而不是解析失败。"""
    provider = FakeProvider([json.dumps({"basic": {"name": "李四"}}, ensure_ascii=False)])
    result = asyncio.run(parse_resume("简历文本", provider=provider))
    assert result.basic.name == "李四"
    assert result.projects == []
    assert result.skills == []


def test_non_retryable_llm_error_is_not_retried(monkeypatch):
    import app.parsers.common as common

    class AuthError(Exception):
        status_code = 401

    class BadKeyProvider(FakeProvider):
        async def complete(self, messages, tools=None, **kwargs):
            self.calls += 1
            raise AuthError("Error code: 401 - Invalid API key")

    provider = BadKeyProvider([])
    with pytest.raises(ResumeParseError):
        asyncio.run(parse_resume("简历文本", provider=provider, max_retries=3))
    assert provider.calls == 1  # 鉴权错误不重试
