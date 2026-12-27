"""简历解析：文本提取（TXT/MD/PDF）+ LLM 结构化解析。

对外接口：
- extract_text(filename, content) -> str
- parse_resume(text, provider=None, max_retries=2) -> ResumeData

用法（本地实测）：
    python -m app.parsers.resume_parser testdata/sample_resume.md
"""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

from app.llm.client import LLMProvider
from app.parsers.common import (
    StructuredParseError,
    parse_with_llm,
    strip_code_fence as _strip_code_fence,  # 兼容旧引用/测试
)
from app.schemas import ResumeData

logger = logging.getLogger(__name__)


class ResumeParseError(StructuredParseError):
    """简历解析失败（文本提取失败或模型输出始终不合法）。"""


# ---------- 1. 文本提取 ----------
def extract_text(filename: str, content: bytes) -> str:
    """按文件后缀提取纯文本。支持 .txt / .md / .pdf。"""
    suffix = Path(filename).suffix.lower()

    if suffix in {".pdf"}:
        try:
            from pypdf import PdfReader
        except ImportError as e:  # pragma: no cover
            raise ResumeParseError("缺少 pypdf，请先 pip install -r requirements.txt") from e
        try:
            reader = PdfReader(io.BytesIO(content))
            pages = [(page.extract_text() or "") for page in reader.pages]
        except Exception as e:
            raise ResumeParseError(f"PDF 解析失败：{e}") from e
        text = "\n".join(pages)

    elif suffix in {".txt", ".md", ".markdown"}:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("gbk", errors="replace")

    else:
        raise ResumeParseError(f"不支持的文件类型：{suffix or '(无后缀)'}，目前支持 .txt / .md / .pdf")

    text = text.strip()
    if not text:
        raise ResumeParseError("未能从文件中提取到任何文本（可能是扫描版 PDF 或空文件）")
    return text


# ---------- 2. LLM 结构化解析 ----------
_SYSTEM_PROMPT = """你是一名严谨的简历信息提取器。请把用户提供的简历文本解析为一个 JSON 对象。

要求：
1. 只输出一个合法的 JSON 对象，不要输出任何解释、Markdown 代码块或多余文字。
2. 严格遵循给定的 JSON Schema，字段缺失时用空字符串 "" 或空数组 []，不要省略字段。
3. 不要编造简历中不存在的信息。原文没有写的经历、技能、日期，一律留空。
4. 日期尽量规范为 "YYYY-MM"；只有年份写 "YYYY"；"至今" 写 "present"。
5. highlights 放每段经历/项目中的关键成果或职责要点（尽量保留原文措辞和数字）。
6. skills 字段列出所有提到的技能/技术名词，去重。"""


async def parse_resume(
    text: str,
    provider: LLMProvider | None = None,
    max_retries: int = 2,
) -> ResumeData:
    """调用 LLM 把简历文本解析为 ResumeData。"""
    try:
        return await parse_with_llm(
            text,
            system_prompt=_SYSTEM_PROMPT,
            schema_cls=ResumeData,
            provider=provider,
            max_retries=max_retries,
            content_label="简历文本",
        )
    except StructuredParseError as e:
        raise ResumeParseError(str(e)) from e


# ---------- 3. 命令行实测 ----------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) < 2:
        print("用法：python -m app.parsers.resume_parser <简历文件路径>")
        raise SystemExit(1)

    path = Path(sys.argv[1])
    import asyncio

    raw_text = extract_text(path.name, path.read_bytes())
    result = asyncio.run(parse_resume(raw_text))
    print(result.model_dump_json(indent=2))
