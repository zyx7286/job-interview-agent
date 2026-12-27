"""向量库封装：ChromaDB 本地持久化。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def doc_text(record: dict[str, Any]) -> str:
    """用于向量化和 BM25 的文本：题目 + 评分要点 + 参考答案。"""
    key_points = "；".join(record.get("key_points") or [])
    return f"{record.get('question', '')}\n评分要点：{key_points}\n参考答案：{record.get('answer_outline', '')}"


class VectorStore:
    """ChromaDB 持久化集合。"""

    def __init__(self, collection_name: str = "questions", persist_dir: str | None = None):
        import chromadb

        path = Path(persist_dir or "data/chroma")
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.collection_name = collection_name

    def reset(self) -> None:
        """清空并重建集合（重新导入时使用）。"""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, records: list[dict[str, Any]], embeddings: list[list[float]]) -> int:
        if not records:
            return 0
        ids = [r["id"] for r in records]
        documents = [doc_text(r) for r in records]
        metadatas = [
            {
                "category": r.get("category", ""),
                "difficulty": r.get("difficulty", ""),
                "job_tags": ",".join(r.get("job_tags") or []),
                "record": json.dumps(r, ensure_ascii=False),
            }
            for r in records
        ]
        self.collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        return len(ids)

    def count(self) -> int:
        return int(self.collection.count())

    def search(self, query_embedding: list[float], top_k: int = 10) -> list[dict[str, Any]]:
        """返回 [{id, score, record}]，score 为余弦相似度（0~1，越大越相关）。"""
        if self.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
            include=["metadatas", "distances"],
        )
        out: list[dict[str, Any]] = []
        ids = res.get("ids", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for doc_id, meta, dist in zip(ids, metas, dists):
            try:
                record = json.loads(meta.get("record", "{}"))
            except Exception:
                record = {"id": doc_id}
            out.append({"id": doc_id, "score": max(0.0, 1.0 - float(dist)), "record": record})
        return out
