"""Retrieval evaluation metrics and framework."""

from .dataset import GoldenDataset, JsonGoldenDataset, QAPair
from .evaluator import EvalReport, QueryResult, RetrievalEvaluator
from .metrics import compute_mrr, compute_ndcg, compute_recall_at_k

__all__ = [
    "GoldenDataset",
    "JsonGoldenDataset",
    "QAPair",
    "RetrievalEvaluator",
    "EvalReport",
    "QueryResult",
    "compute_mrr",
    "compute_ndcg",
    "compute_recall_at_k",
]
