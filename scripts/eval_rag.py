"""RAG 检索评测：对比纯 BM25、纯向量、混合检索的 Recall@3 与 MRR@5。

用法：
    python -m scripts.eval_rag
    python -m scripts.eval_rag --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.embedder import Embedder  # noqa: E402
from app.rag.pipeline import load_question_bank  # noqa: E402
from app.rag.reranker import Reranker  # noqa: E402
from app.rag.retriever import QuestionRetriever  # noqa: E402
from app.rag.vector_store import VectorStore  # noqa: E402


def load_eval_set(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def evaluate(retriever: QuestionRetriever, eval_items: list[dict], mode: str) -> dict:
    hits_at_3 = 0
    mrr = 0.0
    t0 = time.perf_counter()
    for item in eval_items:
        expected = set(item["expected_ids"])
        results = retriever.search(item["query"], top_k=5, mode=mode)
        ids = [r["id"] for r in results]
        if any(i in expected for i in ids[:3]):
            hits_at_3 += 1
        for rank, doc_id in enumerate(ids, start=1):
            if doc_id in expected:
                mrr += 1.0 / rank
                break
    elapsed = (time.perf_counter() - t0) * 1000 / max(len(eval_items), 1)
    n = len(eval_items)
    return {
        "mode": mode,
        "recall@3": hits_at_3 / n if n else 0.0,
        "mrr@5": mrr / n if n else 0.0,
        "avg_ms": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 检索评测")
    parser.add_argument("--device", default=None, help="cuda / cpu，默认自动")
    parser.add_argument("--eval", default="testdata/rag_eval.jsonl")
    parser.add_argument("--no-rerank", action="store_true", help="跳过重排模型")
    args = parser.parse_args()

    records = load_question_bank()
    eval_items = load_eval_set(PROJECT_ROOT / args.eval)
    embedder = Embedder(device=args.device)
    store = VectorStore()
    if store.count() == 0:
        print("向量库为空，请先运行：python -m scripts.ingest_questions")
        raise SystemExit(1)

    reranker = None
    if not args.no_rerank:
        reranker = Reranker(device=embedder.device)
    retriever = QuestionRetriever(
        records, embedder=embedder, vector_store=store, reranker=reranker
    )
    print(f"题库 {len(records)} 条，评测集 {len(eval_items)} 条，设备 {embedder.device}，重排={'开' if reranker else '关'}\n")
    print(f"{'模式':<18}{'Recall@3':>10}{'MRR@5':>10}{'平均耗时(ms)':>14}")
    print("-" * 54)
    modes = ["bm25", "vector", "hybrid_no_rerank"]
    if reranker:
        modes.append("hybrid_rerank")
    for mode in modes:
        r = evaluate(retriever, eval_items, mode)
        print(f"{mode:<18}{r['recall@3']:>10.1%}{r['mrr@5']:>10.3f}{r['avg_ms']:>14.1f}")

    # 明细（最终使用的模式），便于检查哪些查询没命中
    final_mode = "hybrid_rerank" if reranker else "hybrid_no_rerank"
    misses = []
    for item in eval_items:
        res = retriever.search(item["query"], top_k=3, mode=final_mode)
        ids = [r["id"] for r in res]
        if not (set(ids) & set(item["expected_ids"])):
            misses.append((item["query"], item["expected_ids"], ids))
    if misses:
        print(f"\n{final_mode} 未命中 {len(misses)} 条：")
        for q, exp, got in misses:
            print(f"  - {q}\n    期望 {exp}，实际 {got}")


if __name__ == "__main__":
    main()
