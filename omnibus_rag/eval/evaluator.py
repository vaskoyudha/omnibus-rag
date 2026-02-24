"""
Retrieval evaluator for omnibus-rag.

Provides RetrievalEvaluator which runs offline evaluation of a retriever
against a golden QA dataset and returns a comprehensive metrics report.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .metrics import compute_ndcg, compute_reciprocal_rank, compute_recall_at_k, compute_mrr


RECALL_K_VALUES = [1, 3, 5, 10]
NDCG_K_VALUES = [5, 10]


@dataclass
class QueryResult:
    """Evaluation result for a single query."""

    query_id: str
    question: str
    expected_regulations: list[str]
    retrieved_citations: list[str]
    reciprocal_rank: float
    recall_at: dict[int, float] = field(default_factory=dict)
    ndcg_at: dict[int, float] = field(default_factory=dict)
    first_relevant_rank: int | None = None
    category: str = "factual"
    latency_ms: float = 0.0


@dataclass
class EvalReport:
    """Aggregated evaluation report."""

    model_name: str
    num_queries: int
    mrr: float
    hit_rate: float
    recall_at: dict[int, float]
    ndcg_at: dict[int, float]
    per_query: list[QueryResult]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "num_queries": self.num_queries,
            "mrr": self.mrr,
            "hit_rate": self.hit_rate,
            "recall_at": self.recall_at,
            "ndcg_at": self.ndcg_at,
            "elapsed_seconds": self.elapsed_seconds,
        }


@runtime_checkable
class RetrieverProtocol(Protocol):
    """Protocol for retrievers compatible with RetrievalEvaluator."""

    def hybrid_search(self, query: str, top_k: int = 10) -> list[Any]: ...


class RetrievalEvaluator:
    """
    Offline retrieval evaluator.

    Runs evaluation of a retriever against a golden QA dataset and
    returns MRR, Recall@K, NDCG@K, and per-query results.

    Example::

        from omnibus_rag.eval import RetrievalEvaluator

        golden_qa = [
            {
                "query_id": "q1",
                "question": "Apa syarat mendirikan PT?",
                "expected_regulations": ["UU 40/2007"],
                "category": "corporate",
            },
        ]
        evaluator = RetrievalEvaluator(retriever=my_retriever, model_name="my-model")
        report = evaluator.evaluate(golden_qa, top_k=10)
        print(f"MRR: {report.mrr:.3f}, Recall@5: {report.recall_at[5]:.3f}")
    """

    def __init__(
        self,
        retriever: RetrieverProtocol,
        model_name: str = "unknown",
        recall_k_values: list[int] | None = None,
        ndcg_k_values: list[int] | None = None,
    ):
        """
        Initialize the evaluator.

        Args:
            retriever: Any object with a ``hybrid_search(query, top_k)`` method.
            model_name: Name of the model/configuration being evaluated.
            recall_k_values: Cutoff values for Recall@K (default: [1, 3, 5, 10]).
            ndcg_k_values: Cutoff values for NDCG@K (default: [5, 10]).
        """
        self.retriever = retriever
        self.model_name = model_name
        self.recall_k_values = recall_k_values or RECALL_K_VALUES
        self.ndcg_k_values = ndcg_k_values or NDCG_K_VALUES

    def _is_relevant(self, citation: str, expected_regulations: list[str]) -> bool:
        """Check if a citation matches any expected regulation (partial match)."""
        citation_lower = citation.lower()
        for reg in expected_regulations:
            if reg.lower() in citation_lower or citation_lower in reg.lower():
                return True
        return False

    def evaluate(
        self,
        golden_qa: list[dict[str, Any]],
        top_k: int = 10,
    ) -> EvalReport:
        """
        Run evaluation over the golden QA dataset.

        Args:
            golden_qa: List of dicts, each with keys:
                - ``query_id`` (str): Unique query identifier.
                - ``question`` (str): The search query text.
                - ``expected_regulations`` (list[str]): Expected regulation keys,
                  e.g. ``["UU 40/2007", "PP 5/2021"]``.
                - ``category`` (str, optional): Query category for breakdown.
            top_k: Number of results to retrieve per query.

        Returns:
            EvalReport with aggregated and per-query metrics.
        """
        start_time = time.time()
        per_query: list[QueryResult] = []

        max_k = max(self.recall_k_values + self.ndcg_k_values + [top_k])

        for item in golden_qa:
            query_id = item.get("query_id", "unknown")
            question = item["question"]
            expected = item.get("expected_regulations", [])
            category = item.get("category", "factual")

            t0 = time.time()
            try:
                results = self.retriever.hybrid_search(question, top_k=max_k)
            except Exception:
                results = []
            latency_ms = (time.time() - t0) * 1000

            # Build relevance list (binary: 1 if citation matches expected)
            citations = []
            for r in results:
                if hasattr(r, "citation"):
                    citations.append(r.citation)
                elif isinstance(r, dict):
                    citations.append(r.get("citation", ""))
                else:
                    citations.append(str(r))

            ranked_relevance = [
                1 if self._is_relevant(c, expected) else 0
                for c in citations
            ]

            rr = compute_reciprocal_rank(ranked_relevance)
            recall_at = {k: compute_recall_at_k(ranked_relevance, k) for k in self.recall_k_values}
            ndcg_at = {k: compute_ndcg(ranked_relevance, k) for k in self.ndcg_k_values}

            # Find first relevant rank
            first_relevant_rank = None
            for i, rel in enumerate(ranked_relevance):
                if rel == 1:
                    first_relevant_rank = i + 1
                    break

            per_query.append(QueryResult(
                query_id=query_id,
                question=question,
                expected_regulations=expected,
                retrieved_citations=citations[:top_k],
                reciprocal_rank=rr,
                recall_at=recall_at,
                ndcg_at=ndcg_at,
                first_relevant_rank=first_relevant_rank,
                category=category,
                latency_ms=latency_ms,
            ))

        # Aggregate metrics
        mrr = compute_mrr([r.reciprocal_rank for r in per_query])
        hit_rate = (
            sum(1 for r in per_query if r.recall_at.get(1, 0) > 0) / len(per_query)
            if per_query else 0.0
        )
        recall_at = {}
        for k in self.recall_k_values:
            vals = [r.recall_at.get(k, 0.0) for r in per_query]
            recall_at[k] = sum(vals) / len(vals) if vals else 0.0
        ndcg_at = {}
        for k in self.ndcg_k_values:
            vals = [r.ndcg_at.get(k, 0.0) for r in per_query]
            ndcg_at[k] = sum(vals) / len(vals) if vals else 0.0

        elapsed = time.time() - start_time
        return EvalReport(
            model_name=self.model_name,
            num_queries=len(per_query),
            mrr=mrr,
            hit_rate=hit_rate,
            recall_at=recall_at,
            ndcg_at=ndcg_at,
            per_query=per_query,
            elapsed_seconds=elapsed,
        )
