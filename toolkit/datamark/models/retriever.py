# -*- coding: utf-8 -*-
"""BM25 检索器（标准库实现，供 RAG 金丝雀实验使用）。

教材 2.4.2 的推理时数据集水印把「金丝雀文档」放进检索库，检测时用秘密问题
检索 top-k，再观察模型回答是否包含虚构事实。为了让读者在没有向量数据库的
环境里也能复现，这里实现一个经典 BM25：

    score(q, d) = Σ_{t ∈ q} IDF(t) · f(t,d)·(k1+1) / (f(t,d) + k1·(1-b+b·|d|/avgdl))

其中 ``IDF(t) = ln(1 + (N - n_t + 0.5)/(n_t + 0.5))``，``k1 = 1.5``、``b = 0.75``。
参数都是教学默认值，读者可以在 ``configs/rag_canary.json`` 里调整 top_k。
"""

from __future__ import annotations

import math
from collections import Counter

from ..corpus import tokenize


class BM25Retriever:
    """轻量 BM25 检索器。

    :param docs: 文档列表，每条 ``{"doc_id": ..., "text": ...}``。
    :param k1: 词频饱和参数。
    :param b: 文档长度归一化参数。
    """

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.k1 = float(k1)
        self.b = float(b)
        self._tokens: list[list[str]] = [tokenize(d["text"]) for d in self.docs]
        self._lengths = [len(toks) for toks in self._tokens]
        self._avgdl = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        self._tf: list[Counter] = [Counter(toks) for toks in self._tokens]
        self._df: Counter = Counter()
        for toks in self._tokens:
            for tok in set(toks):
                self._df[tok] += 1
        self._n = len(self.docs)

    def _idf(self, token: str) -> float:
        df = self._df.get(token, 0)
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def score(self, query: str, doc_index: int) -> float:
        """返回查询对某文档（按索引）的 BM25 分数。"""
        q_tokens = tokenize(query)
        if not q_tokens:
            return 0.0
        tf = self._tf[doc_index]
        dl = self._lengths[doc_index] or 1
        total = 0.0
        for tok in q_tokens:
            f = tf.get(tok, 0)
            if f == 0:
                continue
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / (self._avgdl or 1.0))
            total += self._idf(tok) * f * (self.k1 + 1.0) / denom
        return total

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """返回 top-k 文档（按分数降序，附 ``score`` 字段）。

        分数相同时按文档原始顺序排序，保证确定性。
        """
        scored = [(self.score(query, i), i) for i in range(self._n)]
        scored.sort(key=lambda item: (-item[0], item[1]))
        results = []
        for sc, i in scored[: max(1, int(top_k))]:
            doc = dict(self.docs[i])
            doc["score"] = round(sc, 6)
            results.append(doc)
        return results

    def hit(self, query: str, target_doc_id: str, top_k: int = 3) -> bool:
        """目标文档是否出现在 top-k 检索结果中。"""
        return any(d["doc_id"] == target_doc_id for d in self.search(query, top_k=top_k))
