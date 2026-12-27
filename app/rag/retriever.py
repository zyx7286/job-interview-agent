"""混合检索：向量检索 + BM25，加权融合，支持按岗位标签过滤。"""

from __future__ import annotations

import logging
from typing import Any

from app.rag.bm25 import BM25Index
from app.rag.vector_store import doc_text

logger = logging.getLogger(__name__)

DEFAULT_VECTOR_WEIGHT = 0.6
DEFAULT_BM25_WEIGHT = 0.4


def _tag_ok(record: dict[str, Any], job_tags: list[str] | None) -> bool:
    """岗位标签过滤：命中任一目标标签，或题目属于通用类。"""
    if not job_tags:
        return True
    tags = set(record.get("job_tags") or [])
    return bool(tags & set(job_tags)) or ("通用" in tags)


class QuestionRetriever:
    """面试题库检索器。

    - bm25 永远可用（纯内存，无需依赖）
    - embedder + vector_store 可选：可用时参与混合检索，不可用时自动退回 BM25
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        embedder: Any | None = None,
        vector_store: Any | None = None,
        vector_weight: float = DEFAULT_VECTOR_WEIGHT,
        bm25_weight: float = DEFAULT_BM25_WEIGHT,
        reranker: Any | None = None,
        reranker_weight: float = 0.5,
        reranker_candidates: int = 8,
    ):
        self.records: dict[str, dict[str, Any]] = {r["id"]: r for r in records}
        self.bm25 = BM25Index()
        self.bm25.build([(r["id"], doc_text(r)) for r in records])
        self.embedder = embedder
        self.vector_store = vector_store
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.reranker = reranker
        self.reranker_weight = reranker_weight
        self.reranker_candidates = reranker_candidates

    def _vector_scores(self, query: str, job_tags: list[str] | None, pool: int) -> dict[str, float]:
        if self.embedder is None or self.vector_store is None:
            return {}
        try:
            qvec = self.embedder.encode([query])[0]
            items = self.vector_store.search(qvec, top_k=pool)
        except Exception as e:  # 向量检索失败时退回 BM25，不整体报错
            logger.warning("向量检索失败，退回 BM25：%s", e)
            return {}
        scores: dict[str, float] = {}
        for it in items:
            record = it.get("record") or self.records.get(it["id"])
            if record and _tag_ok(record, job_tags) and it["id"] in self.records:
                scores[it["id"]] = float(it["score"])
        return scores

    def search(
        self,
        query: str,
        top_k: int = 3,
        job_tags: list[str] | None = None,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """mode: hybrid（默认，带重排）| hybrid_rerank | hybrid_no_rerank | bm25 | vector。

        返回带分数的记录列表。hybrid 模式下若配置了 reranker，会对融合后的前若干候选二次精排。
        """
        if not query.strip():
            return []
        pool = max(top_k * 5, 20)
        base_mode = "hybrid" if mode in ("hybrid", "hybrid_rerank", "hybrid_no_rerank") else mode
        want_rerank = mode in ("hybrid", "hybrid_rerank") or (
            mode == "hybrid" and self.reranker is not None
        )

        v_scores: dict[str, float] = {}
        if base_mode in ("hybrid", "vector"):
            v_scores = self._vector_scores(query, job_tags, pool)

        b_scores: dict[str, float] = {}
        if base_mode in ("hybrid", "bm25") or not v_scores:
            raw = self.bm25.scores(query)
            raw = {i: s for i, s in raw.items() if i in self.records and _tag_ok(self.records[i], job_tags)}
            if raw:
                max_b = max(raw.values()) or 1.0
                b_scores = {i: s / max_b for i, s in raw.items()}

        ids = set(v_scores) | set(b_scores)
        if base_mode == "vector":
            ids = set(v_scores)
        elif base_mode == "bm25":
            ids = set(b_scores)

        combined: list[dict[str, Any]] = []
        for doc_id in ids:
            v = v_scores.get(doc_id, 0.0)
            b = b_scores.get(doc_id, 0.0)
            if base_mode == "vector":
                score = v
            elif base_mode == "bm25":
                score = b
            else:
                score = self.vector_weight * v + self.bm25_weight * b
            if score <= 0:
                continue
            record = dict(self.records[doc_id])
            record.update(
                {
                    "score": round(score, 4),
                    "vector_score": round(v, 4),
                    "bm25_score": round(b, 4),
                    "rerank_score": 0.0,
                }
            )
            combined.append(record)

        combined.sort(key=lambda r: (-r["score"], r["id"]))

        # 重排序：只对前 reranker_candidates 个候选做「查询+题目」交叉编码打分
        if want_rerank and self.reranker is not None and combined:
            candidates = combined[: self.reranker_candidates]
            try:
                r_scores = self.reranker.score(query, [doc_text(r) for r in candidates])
                for r, rs in zip(candidates, r_scores):
                    r["rerank_score"] = round(float(rs), 4)
                    r["base_score"] = r["score"]
                    r["score"] = round(
                        (1 - self.reranker_weight) * r["score"] + self.reranker_weight * float(rs),
                        4,
                    )
                candidates.sort(key=lambda r: (-r["score"], r["id"]))
                combined = candidates
            except Exception as e:  # 重排失败退回融合排序，不影响召回
                logger.warning("重排失败，退回混合检索排序：%s", e)

        return combined[:top_k]
