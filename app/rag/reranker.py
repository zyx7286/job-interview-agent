"""重排序（Reranker）：对召回候选做「查询 + 题目」交叉编码打分，提升前几名准确率。"""

from __future__ import annotations

import logging
import os

from app.config import settings

logger = logging.getLogger(__name__)


class Reranker:
    """基于 sentence-transformers CrossEncoder 的本地重排序模型（默认 bge-reranker-base）。"""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from sentence_transformers import CrossEncoder

        from app.rag.embedder import resolve_device

        self.model_name = model_name or settings.reranker_model
        self.device = resolve_device(device)
        logger.info("加载 reranker 模型 %s (device=%s)", self.model_name, self.device)
        try:
            self.model = CrossEncoder(self.model_name, device=self.device)
        except Exception as e:
            logger.warning("在线加载 reranker 失败（%s），改用本地缓存", e)
            self.model = CrossEncoder(self.model_name, device=self.device, local_files_only=True)

    def score(self, query: str, texts: list[str]) -> list[float]:
        """返回每条文本与查询的相关性分数（越大越相关，已归一化到 0~1）。"""
        if not texts:
            return []
        raw = self.model.predict([(query, t) for t in texts], show_progress_bar=False)
        scores = [float(x) for x in raw]
        # 部分模型输出 logits，统一做 sigmoid 映射到 0~1；单调变换不改变排序
        if any(s < 0 or s > 1 for s in scores):
            import math

            scores = [1.0 / (1.0 + math.exp(-s)) for s in scores]
        return scores
