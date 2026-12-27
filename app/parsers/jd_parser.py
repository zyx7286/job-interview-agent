"""JD（岗位描述）解析：文本 -> JobRequirements 结构化要求。

用法（本地实测）：
    python -m app.parsers.jd_parser testdata/sample_jd.md
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from app.llm.client import LLMProvider
from app.parsers.common import StructuredParseError, parse_with_llm
from app.schemas import JobRequirements

logger = logging.getLogger(__name__)


class JdParseError(StructuredParseError):
    """JD 解析失败。"""


_SYSTEM_PROMPT = """你是一名严谨的招聘信息分析助手。请把用户提供的岗位 JD 文本解析为一个 JSON 对象。

要求：
1. 只输出一个合法的 JSON 对象，不要输出任何解释、Markdown 代码块或多余文字。
2. 严格遵循给定的 JSON Schema，字段缺失时用空字符串 "" 或空数组 []，不要省略字段。
3. 不要编造 JD 中不存在的信息。
4. skills_required 放明确要求的硬技能（编程语言、框架、中间件、工具等）；skills_preferred 放"优先/加分/熟悉者优先"类要求。
5. responsibilities 提取工作职责要点，尽量保留原文措辞。
6. years_experience 写成如 "3年以上"、"1-3年"、"不限"；education 写成如 "本科及以上"、"硕士"。
7. title、company、location 原文未写明时留空。"""


async def parse_jd(
    text: str,
    provider: LLMProvider | None = None,
    max_retries: int = 2,
) -> JobRequirements:
    """调用 LLM 把 JD 文本解析为 JobRequirements。"""
    try:
        return await parse_with_llm(
            text,
            system_prompt=_SYSTEM_PROMPT,
            schema_cls=JobRequirements,
            provider=provider,
            max_retries=max_retries,
            content_label="岗位 JD 文本",
        )
    except StructuredParseError as e:
        raise JdParseError(str(e)) from e


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) < 2:
        print("用法：python -m app.parsers.jd_parser <JD 文件路径>")
        raise SystemExit(1)

    path = Path(sys.argv[1])
    import asyncio

    raw_text = path.read_text(encoding="utf-8-sig")
    result = asyncio.run(parse_jd(raw_text))
    print(result.model_dump_json(indent=2))
