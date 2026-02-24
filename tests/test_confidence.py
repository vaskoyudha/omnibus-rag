"""Tests for omnibus_rag.confidence — scorer and refusal gate."""

from dataclasses import dataclass
from typing import Any

import pytest

from omnibus_rag.confidence.models import ConfidenceScore, ValidationResult
from omnibus_rag.confidence.scorer import ConfidenceScorer
from omnibus_rag.confidence.refusal import RefusalGate, DEFAULT_REFUSAL_MESSAGE


# ── Helpers ──────────────────────────────────────────────────────────────


@dataclass
class FakeResult:
    """Minimal search result satisfying HasScoreAndMetadata."""

    score: float
    metadata: dict[str, Any]


# ── ConfidenceScore ──────────────────────────────────────────────────────


class TestConfidenceScore:
    def test_creation(self):
        cs = ConfidenceScore(numeric=0.75, label="tinggi", top_score=0.9, avg_score=0.7)
        assert cs.numeric == 0.75
        assert cs.label == "tinggi"

    def test_to_dict_keys(self):
        cs = ConfidenceScore(numeric=0.85, label="tinggi", top_score=0.033, avg_score=0.020)
        d = cs.to_dict()
        assert set(d.keys()) == {"numeric", "label", "top_score", "avg_score"}

    def test_to_dict_values(self):
        cs = ConfidenceScore(numeric=0.1234, label="rendah", top_score=0.2, avg_score=0.1)
        d = cs.to_dict()
        assert d["numeric"] == 0.1234
        assert d["label"] == "rendah"
        assert isinstance(d["top_score"], float)
        assert isinstance(d["avg_score"], float)


# ── ValidationResult ─────────────────────────────────────────────────────


class TestValidationResult:
    def test_to_dict_keys(self):
        vr = ValidationResult(is_valid=True, citation_coverage=0.85)
        d = vr.to_dict()
        expected_keys = {
            "is_valid",
            "citation_coverage",
            "warnings",
            "hallucination_risk",
            "missing_citations",
            "grounding_score",
            "ungrounded_claims",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_defaults(self):
        vr = ValidationResult(is_valid=False, citation_coverage=0.0)
        d = vr.to_dict()
        assert d["is_valid"] is False
        assert d["citation_coverage"] == 0.0
        assert d["warnings"] == []
        assert d["hallucination_risk"] == "low"
        assert d["missing_citations"] == []
        assert d["grounding_score"] is None
        assert d["ungrounded_claims"] == []

    def test_to_dict_with_values(self):
        vr = ValidationResult(
            is_valid=False,
            citation_coverage=0.3,
            warnings=["Low coverage"],
            hallucination_risk="high",
            grounding_score=0.4,
            ungrounded_claims=["claim1"],
        )
        d = vr.to_dict()
        assert d["is_valid"] is False
        assert d["hallucination_risk"] == "high"
        assert d["grounding_score"] == 0.4
        assert len(d["ungrounded_claims"]) == 1


# ── ConfidenceScorer ─────────────────────────────────────────────────────


class TestConfidenceScorer:
    def setup_method(self):
        self.scorer = ConfidenceScorer(rrf_k=60)

    def test_empty_results(self):
        """Empty results list returns numeric == 0.0 with label 'tidak ada'."""
        cs = self.scorer.score([])
        assert cs.numeric == 0.0
        assert cs.label == "tidak ada"
        assert cs.top_score == 0.0
        assert cs.avg_score == 0.0

    def test_high_confidence_results(self):
        """High RRF scores yield confidence label 'tinggi' or 'sedang' with numeric > 0.5."""
        # RRF max ≈ 2/(60+1) ≈ 0.0328
        rrf_max = 2 / 61
        results = [
            FakeResult(score=rrf_max * 0.95, metadata={"jenis_dokumen": "UU"}),
            FakeResult(score=rrf_max * 0.80, metadata={"jenis_dokumen": "UU"}),
            FakeResult(score=rrf_max * 0.70, metadata={"jenis_dokumen": "PP"}),
            FakeResult(score=rrf_max * 0.60, metadata={"jenis_dokumen": "PP"}),
        ]
        cs = self.scorer.score(results)
        assert cs.numeric > 0.5
        assert cs.label in ("tinggi", "sedang")

    def test_low_confidence_results(self):
        """Very low RRF scores yield confidence numeric < 0.5."""
        results = [
            FakeResult(score=0.001, metadata={"jenis_dokumen": "Perda"}),
        ]
        cs = self.scorer.score(results)
        assert cs.numeric < 0.5
        assert cs.label in ("rendah", "sedang")

    def test_authority_weight_effect(self):
        rrf_max = 2 / 61
        base_score = rrf_max * 0.5

        uu_results = [
            FakeResult(score=base_score, metadata={"jenis_dokumen": "UU"}),
            FakeResult(score=base_score * 0.8, metadata={"jenis_dokumen": "UU"}),
        ]
        perda_results = [
            FakeResult(score=base_score, metadata={"jenis_dokumen": "Perda"}),
            FakeResult(score=base_score * 0.8, metadata={"jenis_dokumen": "Perda"}),
        ]
        cs_uu = self.scorer.score(uu_results)
        cs_perda = self.scorer.score(perda_results)
        # UU should score >= Perda due to authority weight
        assert cs_uu.numeric >= cs_perda.numeric

    def test_score_range(self):
        """Confidence should always be in [0, 1]."""
        rrf_max = 2 / 61
        results = [
            FakeResult(score=rrf_max, metadata={"jenis_dokumen": "UU"}),
        ]
        cs = self.scorer.score(results)
        assert 0.0 <= cs.numeric <= 1.0


# ── RefusalGate ──────────────────────────────────────────────────────────


class TestRefusalGate:
    def test_should_refuse_below_threshold(self):
        """should_refuse() returns True when confidence is below threshold."""
        gate = RefusalGate(threshold=0.30)
        cs = ConfidenceScore(numeric=0.20, label="rendah", top_score=0.1, avg_score=0.1)
        assert gate.should_refuse(cs) is True

    def test_should_not_refuse_above_threshold(self):
        """should_refuse() returns False when confidence is above threshold."""
        gate = RefusalGate(threshold=0.30)
        cs = ConfidenceScore(numeric=0.50, label="sedang", top_score=0.5, avg_score=0.4)
        assert gate.should_refuse(cs) is False

    def test_exact_threshold_passes(self):
        """should_refuse() returns False when confidence equals threshold (not strictly less)."""
        gate = RefusalGate(threshold=0.30)
        cs = ConfidenceScore(numeric=0.30, label="rendah", top_score=0.3, avg_score=0.3)
        assert gate.should_refuse(cs) is False

    def test_check_returns_none_above_threshold(self):
        """check() returns None when confidence is above threshold."""
        gate = RefusalGate(threshold=0.30)
        cs = ConfidenceScore(numeric=0.50, label="sedang", top_score=0.5, avg_score=0.4)
        assert gate.check(cs) is None

    def test_check_returns_message_below_threshold(self):
        """check() returns a refusal string when confidence is below threshold."""
        gate = RefusalGate(threshold=0.30)
        cs = ConfidenceScore(numeric=0.20, label="rendah", top_score=0.1, avg_score=0.1)
        msg = gate.check(cs)
        assert msg is not None
        assert isinstance(msg, str)
        assert len(msg) > 0
        assert "ahli hukum" in msg

    def test_custom_refusal_message(self):
        """check() returns the custom refusal message when provided."""
        custom_msg = "Cannot answer this question."
        gate = RefusalGate(threshold=0.50, refusal_message=custom_msg)
        cs = ConfidenceScore(numeric=0.40, label="sedang", top_score=0.4, avg_score=0.3)
        msg = gate.check(cs)
        assert msg == custom_msg

    def test_invalid_threshold_above_one(self):
        """Threshold > 1.0 raises ValueError."""
        with pytest.raises(ValueError):
            RefusalGate(threshold=1.5)

    def test_invalid_threshold_below_zero(self):
        """Threshold < 0.0 raises ValueError."""
        with pytest.raises(ValueError):
            RefusalGate(threshold=-0.1)

    def test_valid_boundary_thresholds(self):
        """Threshold at exactly 0.0 and 1.0 are valid."""
        gate_zero = RefusalGate(threshold=0.0)
        assert gate_zero.threshold == 0.0
        gate_one = RefusalGate(threshold=1.0)
        assert gate_one.threshold == 1.0

    def test_default_refusal_message(self):
        gate = RefusalGate()
        assert gate.refusal_message == DEFAULT_REFUSAL_MESSAGE
