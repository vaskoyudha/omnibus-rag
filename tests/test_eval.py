"""Tests for omnibus_rag.eval — metric functions, dataset, and evaluator."""

import json
import math
import tempfile
from pathlib import Path

import pytest

from omnibus_rag.eval.metrics import (
    compute_mrr,
    compute_ndcg,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from omnibus_rag.eval.dataset import JsonGoldenDataset, QAPair
from omnibus_rag.eval.evaluator import RetrievalEvaluator, EvalReport, QueryResult


# ── compute_ndcg ─────────────────────────────────────────────────────────


class TestComputeNDCG:
    def test_perfect_ranking(self):
        # Relevant doc at rank 1 — should be 1.0
        assert compute_ndcg([1, 0, 0, 0], k=4) == 1.0

    def test_no_relevant_docs(self):
        assert compute_ndcg([0, 0, 0, 0], k=4) == 0.0

    def test_all_relevant(self):
        assert compute_ndcg([1, 1, 1, 1], k=4) == 1.0

    def test_imperfect_ranking(self):
        # Relevant at rank 2 only — should be < 1.0
        ndcg = compute_ndcg([0, 1, 0, 0], k=4)
        assert 0.0 < ndcg < 1.0

    def test_k_truncation(self):
        # Only look at first 2 — relevant doc at rank 3 shouldn't count
        ndcg = compute_ndcg([0, 0, 1, 0], k=2)
        assert ndcg == 0.0

    def test_empty_list(self):
        assert compute_ndcg([], k=5) == 0.0

    def test_k_larger_than_list(self):
        # Should handle gracefully
        ndcg = compute_ndcg([1, 0], k=10)
        assert ndcg == 1.0


# ── compute_reciprocal_rank ──────────────────────────────────────────────


class TestComputeReciprocalRank:
    def test_first_rank(self):
        assert compute_reciprocal_rank([1, 0, 0]) == 1.0

    def test_second_rank(self):
        assert compute_reciprocal_rank([0, 1, 0]) == 0.5

    def test_no_relevant(self):
        assert compute_reciprocal_rank([0, 0, 0]) == 0.0

    def test_empty(self):
        assert compute_reciprocal_rank([]) == 0.0


# ── compute_mrr ──────────────────────────────────────────────────────────


class TestComputeMRR:
    def test_basic(self):
        # Three queries: rank 1, rank 2, miss
        mrr = compute_mrr([1.0, 0.5, 0.0])
        assert abs(mrr - 0.5) < 1e-9

    def test_all_rank_one(self):
        assert compute_mrr([1.0, 1.0, 1.0]) == 1.0

    def test_empty(self):
        assert compute_mrr([]) == 0.0

    def test_single(self):
        assert compute_mrr([0.333]) == pytest.approx(0.333)


# ── compute_recall_at_k ─────────────────────────────────────────────────


class TestComputeRecallAtK:
    def test_hit_at_rank_1(self):
        assert compute_recall_at_k([1, 0, 0], k=1) == 1.0

    def test_miss_at_rank_1(self):
        assert compute_recall_at_k([0, 1, 0], k=1) == 0.0

    def test_hit_within_k(self):
        assert compute_recall_at_k([0, 0, 1, 0], k=3) == 1.0

    def test_empty(self):
        assert compute_recall_at_k([], k=5) == 0.0

    def test_no_relevant(self):
        assert compute_recall_at_k([0, 0, 0], k=3) == 0.0


# ── QAPair ───────────────────────────────────────────────────────────────


class TestQAPair:
    def test_creation(self):
        pair = QAPair(
            question="Apa syarat PT?",
            expected_regulations=["UU 40/2007"],
            category="corporate",
            query_id="q1",
        )
        assert pair.question == "Apa syarat PT?"
        assert pair.category == "corporate"

    def test_defaults(self):
        pair = QAPair(question="Test?", expected_regulations=["UU 1/2000"])
        assert pair.category == "factual"
        assert pair.query_id == ""
        assert pair.metadata == {}


# ── JsonGoldenDataset ────────────────────────────────────────────────────


class TestJsonGoldenDataset:
    def test_from_json(self, tmp_path):
        data = [
            {
                "question": "Apa itu PT?",
                "expected_regulations": ["UU 40/2007"],
                "category": "corporate",
            },
            {
                "question": "Syarat NIB?",
                "expected_regulations": ["PP 5/2021"],
            },
        ]
        path = tmp_path / "golden.json"
        path.write_text(json.dumps(data), encoding="utf-8")

        ds = JsonGoldenDataset.from_json(path)
        assert len(ds) == 2
        pairs = list(ds)
        assert pairs[0].question == "Apa itu PT?"
        assert pairs[1].category == "factual"  # default

    def test_from_json_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            JsonGoldenDataset.from_json(tmp_path / "nonexistent.json")

    def test_iter_protocol(self):
        pairs = [
            QAPair(question="Q1", expected_regulations=["R1"]),
            QAPair(question="Q2", expected_regulations=["R2"]),
        ]
        ds = JsonGoldenDataset(pairs=pairs)
        collected = [p for p in ds]
        assert len(collected) == 2


# ── RetrievalEvaluator ──────────────────────────────────────────────────


class TestRetrievalEvaluator:
    def test_evaluate_basic(self):
        """Full pipeline: dataset -> evaluator -> report."""

        class FakeRetriever:
            def hybrid_search(self, query: str, top_k: int = 10):
                # Always returns one relevant citation at rank 2
                return [
                    type("R", (), {"citation": "PP 5/2021"})(),
                    type("R", (), {"citation": "UU 40/2007"})(),
                    type("R", (), {"citation": "Perpres 10/2021"})(),
                ]

        golden = [
            {
                "query_id": "q1",
                "question": "Apa syarat PT?",
                "expected_regulations": ["UU 40/2007"],
            },
        ]

        evaluator = RetrievalEvaluator(
            retriever=FakeRetriever(),
            model_name="test-model",
        )
        report = evaluator.evaluate(golden, top_k=5)

        assert report.num_queries == 1
        assert report.mrr > 0.0
        assert isinstance(report.recall_at, dict)
        assert isinstance(report.ndcg_at, dict)

    def test_evaluate_empty_dataset(self):
        class FakeRetriever:
            def hybrid_search(self, query: str, top_k: int = 10):
                return []

        evaluator = RetrievalEvaluator(retriever=FakeRetriever())
        report = evaluator.evaluate([], top_k=5)
        assert report.num_queries == 0
        assert report.mrr == 0.0

    def test_report_to_dict(self):
        class FakeRetriever:
            def hybrid_search(self, query: str, top_k: int = 10):
                return [type("R", (), {"citation": "UU 1/2000"})()]

        evaluator = RetrievalEvaluator(
            retriever=FakeRetriever(),
            model_name="test",
        )
        report = evaluator.evaluate(
            [{"query_id": "q1", "question": "Q?", "expected_regulations": ["UU 1/2000"]}],
        )
        d = report.to_dict()
        assert "mrr" in d
        assert "model_name" in d
