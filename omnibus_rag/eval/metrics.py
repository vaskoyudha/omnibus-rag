"""
Retrieval evaluation metrics for Indonesian Legal RAG.

Pure functions for computing standard IR metrics:
- NDCG@K (Normalized Discounted Cumulative Gain)
- MRR (Mean Reciprocal Rank)
- Recall@K
"""

from __future__ import annotations

import math


def compute_ndcg(ranked_relevance: list[int], k: int) -> float:
    """
    Compute NDCG@K with binary relevance.

    Args:
        ranked_relevance: List of binary relevance labels (1=relevant, 0=not)
                          in ranked order (index 0 = rank 1).
        k: Number of top positions to evaluate.

    Returns:
        NDCG@K score in [0, 1]. Returns 0.0 if no relevant documents exist.
    """
    ranked_relevance = ranked_relevance[:k]

    # DCG: sum of rel_i / log2(i + 2) for i in [0..k-1]
    dcg = 0.0
    for i, rel in enumerate(ranked_relevance):
        dcg += rel / math.log2(i + 2)

    # Ideal DCG: sort relevance descending, compute same formula
    ideal_relevance = sorted(ranked_relevance, reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_relevance):
        idcg += rel / math.log2(i + 2)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def compute_reciprocal_rank(ranked_relevance: list[int]) -> float:
    """
    Compute reciprocal rank for a single query.

    Args:
        ranked_relevance: Binary relevance list in ranked order (1=relevant, 0=not).

    Returns:
        1 / rank_of_first_relevant, or 0.0 if none found.
    """
    for i, rel in enumerate(ranked_relevance):
        if rel == 1:
            return 1.0 / (i + 1)
    return 0.0


def compute_mrr(reciprocal_ranks: list[float]) -> float:
    """
    Compute Mean Reciprocal Rank over a set of queries.

    Args:
        reciprocal_ranks: List of reciprocal rank values (one per query).

    Returns:
        MRR score in [0, 1].
    """
    if not reciprocal_ranks:
        return 0.0
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def compute_recall_at_k(ranked_relevance: list[int], k: int) -> float:
    """
    Compute Recall@K (binary hit rate).

    Returns 1.0 if any relevant document appears in the top-K results, else 0.0.

    Args:
        ranked_relevance: Binary relevance list in ranked order.
        k: Cutoff position.

    Returns:
        1.0 if hit in top-K, 0.0 otherwise.
    """
    return 1.0 if any(r == 1 for r in ranked_relevance[:k]) else 0.0
