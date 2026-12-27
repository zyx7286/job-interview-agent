"""RAG 单例入口：加载题库、创建 Embedder + VectorStore + Retriever（懒加载并缓存）。"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_question_bank(path: str | None = None) -> list[dict[str, Any]]:
    """读取 jsonl 题库，每行一条。"""
    p = _resolve(path or settings.question_bank_path)
    records: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


@lru_cache(maxsize=1)
def get_retriever():
    """首次调用时加载模型和向量库（需要几秒），之后复用。"""
    from app.rag.embedder import Embedder
    from app.rag.retriever import QuestionRetriever
    from app.rag.vector_store import VectorStore

    records = load_question_bank()
    embedder = Embedder()
    store = VectorStore()
    if store.count() == 0:
        logger.warning("题库向量索引为空，请先运行：python -m scripts.ingest_questions")

    reranker = None
    if settings.reranker_enabled:
        try:
            from app.rag.reranker import Reranker

            reranker = Reranker()
        except Exception as e:  # 重排模型不可用时不影响基础检索
            logger.warning("重排模型加载失败，将使用混合检索：%s", e)

    logger.info(
        "题库检索器就绪：%s 条题目，向量库 %s 条，重排=%s",
        len(records),
        store.count(),
        "开" if reranker else "关",
    )
    return QuestionRetriever(
        records,
        embedder=embedder,
        vector_store=store,
        reranker=reranker,
        reranker_weight=settings.reranker_weight,
        reranker_candidates=settings.reranker_candidates,
    )


def reset_retriever_cache() -> None:
    get_retriever.cache_clear()
