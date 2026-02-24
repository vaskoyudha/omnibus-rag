"""
Data models for confidence scoring and answer validation.

Extracted from the Omnibus Legal Compass RAG chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConfidenceScore:
    """Confidence score with numeric value and text label."""

    numeric: float  # 0.0 to 1.0
    label: str  # tinggi, sedang, rendah, tidak ada
    top_score: float  # Best retrieval score
    avg_score: float  # Average retrieval score

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric": float(round(self.numeric, 4)),
            "label": self.label,
            "top_score": float(round(self.top_score, 4)),
            "avg_score": float(round(self.avg_score, 4)),
        }


@dataclass
class ValidationResult:
    """Result of answer validation/self-reflection."""

    is_valid: bool
    citation_coverage: float  # 0.0 to 1.0
    warnings: list[str] = field(default_factory=list)
    hallucination_risk: str = "low"  # low, medium, high, refused
    missing_citations: list[int] = field(default_factory=list)
    grounding_score: float | None = None  # LLM-as-judge grounding score 0-1
    ungrounded_claims: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "citation_coverage": float(round(self.citation_coverage, 2)),
            "warnings": self.warnings,
            "hallucination_risk": self.hallucination_risk,
            "missing_citations": self.missing_citations,
            "grounding_score": self.grounding_score,
            "ungrounded_claims": self.ungrounded_claims,
        }
