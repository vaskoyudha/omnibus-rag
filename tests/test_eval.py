"""Tests for omnibus_rag.eval — metric functions, dataset, and evaluator."""

import json

import pytest

from omnibus_rag.eval.metrics import (
    compute_mrr,
    compute_ndcg,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from omnibus_rag.eval.dataset import JsonGoldenDataset, QAPair
from omnibus_rag.eval.evaluator import RetrievalEvaluator, EvalReport


# ── compute_ndcg ─────────────────────────────────────────────────────────


class TestComputeNDCG:
    def test_perfect_ranking_k5(self):
        """NDCG@5 == 1.0 when the only relevant doc is at rank 1."""
        assert compute_ndcg([1, 0, 0, 0, 0], k=5) == 1.0

    def test_no_relevant_docs_k5(self):
        """NDCG@5 == 0.0 when no documents are relevant."""
        assert compute_ndcg([0, 0, 0, 0, 0], k=5) == 0.0

    def test_imperfect_ranking_k5(self):
        """NDCG@5 is between 0 and 1 when relevant doc is not at rank 1."""
        score = compute_ndcg([0, 1, 0, 0, 0], k=5)
        assert 0.0 < score < 1.0

    def test_all_relevant(self):
        """NDCG@5 == 1.0 when all docs are relevant (ideal == actual)."""
        assert compute_ndcg([1, 1, 1, 1, 1], k=5) == 1.0

    def test_k_truncation(self):
        """NDCG respects the k parameter — ignores docs beyond k."""
        score = compute_ndcg([0, 0, 0, 0, 0, 1], k=5)
        assert score == 0.0

    def test_empty_list(self):
        assert compute_ndcg([], k=5) == 0.0

    def test_k_larger_than_list(self):
        ndcg = compute_ndcg([1, 0], k=10)
        assert ndcg == 1.0


# ── compute_reciprocal_rank ──────────────────────────────────────────────


class TestComputeReciprocalRank:
    def test_first_rank(self):
        assert compute_reciprocal_rank([1, 0, 0]) == 1.0

    def test_second_rank(self):
        """RR == 0.5 when first relevant doc is at rank 2."""
        assert compute_reciprocal_rank([0, 1, 0]) == 0.5

    def test_no_relevant(self):
        """RR == 0.0 when no docs are relevant."""
        assert compute_reciprocal_rank([0, 0, 0]) == 0.0

    def test_third_rank(self):
        assert compute_reciprocal_rank([0, 0, 1]) == pytest.approx(1.0 / 3.0)

    def test_empty(self):
        assert compute_reciprocal_rank([]) == 0.0


# ── compute_mrr ──────────────────────────────────────────────────────────


class TestComputeMRR:
    def test_mixed_values(self):
        """MRR of [1.0, 0.5, 0.0] == 0.5."""
        assert compute_mrr([1.0, 0.5, 0.0]) == pytest.approx(0.5, rel=1e-3)

    def test_empty(self):
        """MRR == 0.0 for an empty list."""
        assert compute_mrr([]) == 0.0

    def test_all_perfect(self):
        assert compute_mrr([1.0, 1.0, 1.0]) == pytest.approx(1.0)

    def test_single(self):
        assert compute_mrr([0.333]) == pytest.approx(0.333)


# ── compute_recall_at_k ─────────────────────────────────────────────────


class TestComputeRecallAtK:
    def test_miss_at_k1(self):
        """Recall@1 == 0.0 when first doc is not relevant."""
        assert compute_recall_at_k([0, 1, 0], k=1) == 0.0

    def test_hit_at_k2(self):
        """Recall@2 == 1.0 when a relevant doc appears within top 2."""
        assert compute_recall_at_k([0, 1, 0], k=2) == 1.0

    def test_hit_at_first(self):
        assert compute_recall_at_k([1, 0, 0], k=1) == 1.0

    def test_no_relevant(self):
        assert compute_recall_at_k([0, 0, 0, 0, 0], k=5) == 0.0

    def test_empty(self):
        assert compute_recall_at_k([], k=5) == 0.0

    def test_k_beyond_list_length(self):
        assert compute_recall_at_k([0, 1, 0], k=10) == 1.0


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
        collected = list(ds)
        assert len(collected) == 2


# ── RetrievalEvaluator ──────────────────────────────────────────────────


class TestRetrievalEvaluator:
    def test_evaluate_basic(self):
        """Full pipeline: dataset -> evaluator -> report."""

        class FakeRetriever:
            def hybrid_search(self, query: str, top_k: int = 10):
                # Returns relevant citation at rank 2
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
        assert "recall_at" in d
        assert "ndcg_at" in d
