"""轻量 BM25 实现（无第三方依赖）。

中文按二元组分词（兼容子串匹配），英文按单词分词并转小写。
"""

from __future__ import annotations

import math
import re
from collections import Counter

_ASCII_WORD = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9+#._-]*")
_CN_CHUNK = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens: list[str] = []
    for w in _ASCII_WORD.findall(text):
        tokens.append(w)
    for chunk in _CN_CHUNK.findall(text):
        if len(chunk) == 1:
            tokens.append(chunk)
        else:
            tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return tokens


class BM25Index:
    """Okapi BM25。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_tokens: list[Counter] = []
        self.doc_lens: list[int] = []
        self.df: Counter = Counter()
        self.avgdl: float = 0.0
        self.n: int = 0

    def build(self, docs: list[tuple[str, str]]) -> None:
        """docs: [(id, text), ...]"""
        self.doc_ids = []
        self.doc_tokens = []
        self.doc_lens = []
        self.df = Counter()
        for doc_id, text in docs:
            toks = tokenize(text)
            self.doc_ids.append(doc_id)
            self.doc_tokens.append(Counter(toks))
            self.doc_lens.append(len(toks))
            for t in set(toks):
                self.df[t] += 1
        self.n = len(docs)
        self.avgdl = (sum(self.doc_lens) / self.n) if self.n else 0.0

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[str, float]:
        """返回 {doc_id: score}，只包含有命中的文档。"""
        q_tokens = tokenize(query)
        if not q_tokens or not self.n:
            return {}
        result: dict[str, float] = {}
        for i, doc_id in enumerate(self.doc_ids):
            tf_map = self.doc_tokens[i]
            dl = self.doc_lens[i]
            score = 0.0
            for t in q_tokens:
                tf = tf_map.get(t, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                score += self._idf(t) * tf * (self.k1 + 1) / denom
            if score > 0:
                result[doc_id] = score
        return result

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        sc = self.scores(query)
        ranked = sorted(sc.items(), key=lambda x: -x[1])
        return ranked[:top_k]
