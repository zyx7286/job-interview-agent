"""向量化封装：sentence-transformers 加载 bge-small-zh-v1.5（本地，可走 GPU）。"""

from __future__ import annotations

import logging
import os

from app.config import settings

logger = logging.getLogger(__name__)


def resolve_device(device: str | None = None) -> str:
    """auto 时优先用 CUDA，没有可用 GPU 则退回 CPU。"""
    device = (device or settings.embedding_device or "auto").lower()
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover
        return "cpu"


class Embedder:
    """sentence-transformers 的轻量封装（延迟导入，避免单元测试加载 torch）。"""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        # 国内网络直连 HuggingFace 经常失败，默认走镜像；已设置则尊重用户配置
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self.device = resolve_device(device)
        logger.info("加载 embedding 模型 %s (device=%s)", self.model_name, self.device)
        try:
            self.model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as e:
            # 镜像限流或断网时，若模型已下载过就直接用本地缓存
            logger.warning("在线加载模型失败（%s），改用本地缓存", e)
            self.model = SentenceTransformer(
                self.model_name, device=self.device, local_files_only=True
            )

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return [v.tolist() for v in vecs]
