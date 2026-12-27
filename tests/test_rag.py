import asyncio

import pytest

from app.agent.tools import ToolContext, ToolError, search_questions
from app.rag.bm25 import BM25Index, tokenize
from app.rag.pipeline import load_question_bank
from app.rag.retriever import QuestionRetriever


@pytest.fixture(scope="module")
def bank():
    return load_question_bank()


@pytest.fixture(scope="module")
def bm25_retriever(bank):
    return QuestionRetriever(bank)  # 不传 embedder/vector_store，只用 BM25


# ---------- 分词与 BM25 ----------
def test_tokenize_mixed():
    toks = tokenize("Redis 缓存穿透 MySQL")
    assert "redis" in toks and "mysql" in toks
    assert "缓存" in toks and "存穿" in toks and "穿透" in toks


def test_bm25_index_basic():
    idx = BM25Index()
    idx.build([("a", "Redis 缓存穿透布隆过滤器"), ("b", "MySQL 索引 B+ 树"), ("c", "Python GIL 多线程")])
    res = idx.search("缓存穿透怎么办")
    assert res and res[0][0] == "a"
    assert idx.search("不存在的词xyz") == []


# ---------- 题库加载 ----------
def test_load_question_bank(bank):
    assert len(bank) >= 140
    ids = {r["id"] for r in bank}
    assert {"redis_001", "mysql_001", "system_design_001"} <= ids


# ---------- 纯 BM25 检索 ----------
def test_bm25_retrieval_hits_expected(bm25_retriever):
    res = bm25_retriever.search("缓存穿透、击穿、雪崩的区别和解决方法", top_k=3, mode="bm25")
    assert res and res[0]["id"] == "redis_002"
    assert res[0]["key_points"]


def test_job_tags_filter(bm25_retriever):
    # 只查前端岗位时，不应返回纯后端/数据库题
    res = bm25_retriever.search("缓存穿透 雪崩", top_k=5, job_tags=["前端"], mode="bm25")
    for r in res:
        assert "前端" in r["job_tags"] or "通用" in r["job_tags"]

    # 通用类题目（行为面试）对任何岗位都可见
    res2 = bm25_retriever.search("自我介绍怎么说", top_k=3, job_tags=["前端"], mode="bm25")
    assert any(r["id"] == "behavior_002" for r in res2)


def test_empty_query_returns_empty(bm25_retriever):
    assert bm25_retriever.search("   ") == []


# ---------- 混合检索融合 ----------
class _FakeEmbedder:
    def __init__(self, fail=False):
        self.fail = fail

    def encode(self, texts):
        if self.fail:
            raise RuntimeError("模型加载失败")
        return [[0.1, 0.2, 0.3]]


class _FakeVectorStore:
    def __init__(self, items):
        self.items = items

    def search(self, query_embedding, top_k=10):
        return self.items[:top_k]


def test_hybrid_fusion_weights():
    records = [
        {"id": "A", "question": "Redis 分布式锁实现", "job_tags": ["后端"], "key_points": [], "answer_outline": ""},
        {"id": "B", "question": "缓存穿透", "job_tags": ["后端"], "key_points": [], "answer_outline": ""},
    ]
    embedder = _FakeEmbedder()
    store = _FakeVectorStore([{"id": "A", "score": 0.9, "record": records[0]}])
    retriever = QuestionRetriever(records, embedder=embedder, vector_store=store)

    res = retriever.search("缓存穿透", top_k=2, mode="hybrid")
    by_id = {r["id"]: r for r in res}
    # A 只有向量分 0.9 -> 0.6*0.9 = 0.54；B 只有 BM25 分（归一化后 1.0）-> 0.4*1.0 = 0.4
    assert by_id["A"]["score"] == pytest.approx(0.54, abs=1e-3)
    assert by_id["B"]["score"] == pytest.approx(0.4, abs=1e-3)
    assert res[0]["id"] == "A"


def test_hybrid_falls_back_to_bm25_when_vector_fails(bank):
    records = [r for r in bank if r["id"] in {"redis_002", "mysql_001"}]
    retriever = QuestionRetriever(
        records,
        embedder=_FakeEmbedder(fail=True),
        vector_store=_FakeVectorStore([]),
    )
    res = retriever.search("缓存穿透", top_k=3, mode="hybrid")
    assert res and res[0]["id"] == "redis_002"
    assert res[0]["vector_score"] == 0.0


def test_mode_vector_only_uses_vector_scores():
    records = [{"id": "A", "question": "x", "job_tags": ["后端"], "key_points": [], "answer_outline": ""}]
    store = _FakeVectorStore([{"id": "A", "score": 0.8, "record": records[0]}])
    retriever = QuestionRetriever(records, embedder=_FakeEmbedder(), vector_store=store)
    res = retriever.search("完全不同", top_k=2, mode="vector")
    assert len(res) == 1 and res[0]["id"] == "A" and res[0]["score"] == pytest.approx(0.8, abs=1e-3)


# ---------- Agent 工具 search_questions ----------
def test_search_questions_tool(bank, bm25_retriever, monkeypatch):
    import app.rag.pipeline as pipeline

    monkeypatch.setattr(pipeline, "get_retriever", lambda: bm25_retriever)

    out = asyncio.run(search_questions({"query": "Redis 分布式锁怎么实现", "top_k": 2}, ToolContext()))
    assert out["query"] == "Redis 分布式锁怎么实现"
    assert 1 <= len(out["results"]) <= 2
    assert out["results"][0]["id"] == "redis_006"
    assert out["results"][0]["key_points"]
    assert "answer_outline" in out["results"][0]


def test_search_questions_tool_validation(monkeypatch):
    import app.rag.pipeline as pipeline

    monkeypatch.setattr(pipeline, "get_retriever", lambda: QuestionRetriever(load_question_bank()))
    ctx = ToolContext()
    with pytest.raises(ToolError):
        asyncio.run(search_questions({"query": " "}, ctx))
    with pytest.raises(ToolError):
        asyncio.run(search_questions({"query": "x", "top_k": "abc"}, ctx))
    with pytest.raises(ToolError):
        asyncio.run(search_questions({"query": "x", "job_tags": "后端"}, ctx))
    with pytest.raises(ToolError):
        asyncio.run(search_questions({"query": "x", "job_tags": [1, 2]}, ctx))


def test_search_questions_tool_retriever_unavailable(monkeypatch):
    import app.rag.pipeline as pipeline

    def boom():
        raise RuntimeError("向量库损坏")

    monkeypatch.setattr(pipeline, "get_retriever", boom)
    with pytest.raises(ToolError) as e:
        asyncio.run(search_questions({"query": "x"}, ToolContext()))
    assert "题库检索器不可用" in str(e.value)


# ---------- 重排序 ----------
class _FakeReranker:
    def __init__(self, score_map, fail=False):
        self.score_map = score_map
        self.fail = fail
        self.calls = []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        if self.fail:
            raise RuntimeError("模型挂了")
        return [self.score_map.get(t.split("\n")[0], 0.0) for t in texts]


def test_rerank_reorders_candidates():
    records = [
        {"id": "A", "question": "缓存穿透", "job_tags": ["后端"], "key_points": [], "answer_outline": "布隆过滤器"},
        {"id": "B", "question": "缓存雪崩", "job_tags": ["后端"], "key_points": [], "answer_outline": "过期时间加随机"},
    ]
    reranker = _FakeReranker({"缓存穿透": 0.1, "缓存雪崩": 0.9})
    r = QuestionRetriever(records, reranker=reranker, reranker_weight=0.5)

    no_rerank = r.search("缓存穿透 缓存雪崩 缓存", top_k=2, mode="hybrid_no_rerank")
    assert no_rerank[0]["id"] == "A"  # 关键词更贴近“穿透”

    reranked = r.search("缓存穿透 缓存雪崩 缓存", top_k=2, mode="hybrid_rerank")
    assert reranked[0]["id"] == "B"  # 重排后 B 反超
    assert reranked[0]["rerank_score"] == 0.9
    assert "base_score" in reranked[0]
    assert reranker.calls


def test_rerank_failure_falls_back():
    records = [
        {"id": "A", "question": "缓存穿透", "job_tags": ["后端"], "key_points": [], "answer_outline": ""},
        {"id": "B", "question": "Redis 分布式锁", "job_tags": ["后端"], "key_points": [], "answer_outline": ""},
    ]
    reranker = _FakeReranker({}, fail=True)
    r = QuestionRetriever(records, reranker=reranker)
    res = r.search("缓存穿透", top_k=2, mode="hybrid_rerank")
    assert res and res[0]["id"] == "A"  # 重排出错仍返回混合检索结果
