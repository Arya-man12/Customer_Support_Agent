from __future__ import annotations

import os
from typing import List

from rank_bm25 import BM25Okapi


class CrossEncoderReranker:
    """Optional semantic reranker using sentence-transformers cross-encoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None
        self._available = False
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name)
            self._available = True
        except Exception:
            pass

    @property
    def available(self) -> bool:
        return self._available

    def rerank(self, query: str, candidates: List[dict]) -> List[dict]:
        if not self._available or not candidates:
            return candidates

        pairs = [
            (query, candidate.get("content", ""))
            for candidate in candidates
        ]
        scores = self._model.predict(pairs, show_progress_bar=False)

        reranked = []
        for candidate, score in zip(candidates, scores):
            reranked.append(
                {
                    **candidate,
                    "score": float(score),
                    "rerank_score": float(score),
                }
            )

        reranked.sort(key=lambda item: item["score"], reverse=True)
        return reranked


class PolicyRetriever:
    def __init__(self, policies, reranker_model: str | None = None):
        self.policies = policies
        self.corpus = [policy["content"] for policy in policies]
        self.bm25 = BM25Okapi([doc.lower().split() for doc in self.corpus])
        self.reranker = CrossEncoderReranker(
            reranker_model or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def retrieve(self, query, top_n=3) -> tuple[List[dict], float]:
        candidate_k = max(top_n * 4, top_n)
        normalized_query = query.lower().split()
        scores = self.bm25.get_scores(normalized_query)

        top_indices = sorted(
            range(len(scores)), key=lambda idx: scores[idx], reverse=True
        )[:candidate_k]

        candidates = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            policy = self.policies[idx]
            candidates.append(
                {
                    "title": policy["title"],
                    "content": policy["content"],
                    "score": float(scores[idx]),
                    "retrieval_score": float(scores[idx]),
                    "policy_id": idx,
                }
            )

        if not candidates:
            return [], 0.0

        reranked = self.reranker.rerank(query, candidates)

        if not reranked:
            return [], 0.0

        docs = []
        seen = set()
        for item in reranked:
            pid = item["policy_id"]
            if pid in seen:
                continue
            seen.add(pid)
            docs.append({"title": item["title"], "content": item["content"]})
            if len(docs) == top_n:
                break

        best_score = reranked[0]["score"] if reranked else 0.0
        return docs, float(best_score)

