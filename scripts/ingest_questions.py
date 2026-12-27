"""把面试题库向量化并写入 ChromaDB。

用法：
    python -m scripts.ingest_questions              # 自动选择 cuda / cpu
    python -m scripts.ingest_questions --device cpu
    python -m scripts.ingest_questions --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402
from app.rag.embedder import Embedder  # noqa: E402
from app.rag.pipeline import load_question_bank  # noqa: E402
from app.rag.vector_store import VectorStore, doc_text  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="导入面试题库到向量库")
    parser.add_argument("--device", default=None, help="cuda / cpu，默认自动")
    parser.add_argument("--bank", default=None, help="题库 jsonl 路径，默认 settings.question_bank_path")
    args = parser.parse_args()

    records = load_question_bank(args.bank)
    print(f"读取题库：{len(records)} 条")

    t0 = time.perf_counter()
    embedder = Embedder(device=args.device)
    print(f"使用设备：{embedder.device}，模型：{embedder.model_name}")

    texts = [doc_text(r) for r in records]
    t1 = time.perf_counter()
    embeddings = embedder.encode(texts)
    t2 = time.perf_counter()
    print(f"向量化完成：{len(embeddings)} 条，维度 {len(embeddings[0])}，耗时 {t2 - t1:.2f}s")

    store = VectorStore()
    store.reset()
    added = store.add(records, embeddings)
    t3 = time.perf_counter()
    print(f"写入向量库完成：{added} 条（{settings.chroma_dir}），耗时 {t3 - t2:.2f}s，总计 {t3 - t0:.2f}s")


if __name__ == "__main__":
    main()
