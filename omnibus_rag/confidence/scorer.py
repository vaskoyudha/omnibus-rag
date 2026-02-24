"""
Multi-factor confidence scorer calibrated for RRF (Reciprocal Rank Fusion) scores.

The scorer combines four weighted factors:
1. Normalized retrieval quality (40%)
2. Document type authority hierarchy (20%)
3. Score distribution consistency (20%)
4. Number of high-quality results (20%)

Designed for hybrid search systems where scores follow RRF distributions
(k=60: max ≈ 0.033, good ≈ 0.016).
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from .models import ConfidenceScore

logger = logging.getLogger(__name__)


@runtime_checkable
class HasScoreAndMetadata(Protocol):
    """Protocol for objects with a score and metadata dict."""

    score: float
    metadata: dict


# Default authority weights for Indonesian legal document types.
DEFAULT_AUTHORITY_WEIGHTS: dict[str, float] = {
    "UU": 1.0,       # Undang-Undang (highest)
    "PP": 0.9,       # Peraturan Pemerintah
    "Perpres": 0.8,  # Peraturan Presiden
    "Permen": 0.7,   # Peraturan Menteri
    "Perda": 0.6,    # Peraturan Daerah
}


class ConfidenceScorer:
    """Assess retrieval confidence using multi-factor heuristics.

    Args:
        rrf_k: The k parameter used in RRF scoring (default 60).
        authority_weights: Mapping of document type to authority score.
            Defaults to Indonesian legal hierarchy.
        doc_type_field: Metadata field name containing the document type.
    """

    def __init__(
        self,
        rrf_k: int = 60,
        authority_weights: dict[str, float] | None = None,
        doc_type_field: str = "jenis_dokumen",
    ) -> None:
        self.rrf_k = rrf_k
        self.authority_weights = authority_weights or DEFAULT_AUTHORITY_WEIGHTS
        self.doc_type_field = doc_type_field

        # Derived RRF constants
        self.rrf_max = 2 / (rrf_k + 1)        # rank #1 in BOTH searches
        self.rrf_good = 1 / (rrf_k + 1)       # rank #1 in one search
        self.rrf_quality_threshold = self.rrf_good * 0.8  # meaningful retrieval

    def score(self, results: list[HasScoreAndMetadata]) -> ConfidenceScore:
        """Compute a multi-factor confidence score from search results.

        Args:
            results: Ordered list of search results (best first).
                Each must have ``.score`` and ``.metadata`` attributes.

        Returns:
            A :class:`ConfidenceScore` with numeric value, label,
            top_score and avg_score.
        """
        if not results:
            return ConfidenceScore(
                numeric=0.0,
                label="tidak ada",
                top_score=0.0,
                avg_score=0.0,
            )

        scores = [r.score for r in results]
        top_score = scores[0]
        avg_score = sum(scores) / len(scores)

        # Factor 1: Normalized retrieval quality (40%)
        norm_top = min(1.0, top_score / self.rrf_max)
        norm_avg = min(1.0, avg_score / self.rrf_max)
        base_score = (norm_top * 0.7) + (norm_avg * 0.3)

        # Factor 2: Document authority hierarchy (20%)
        authority_scores: list[float] = []
        for r in results[:3]:
            doc_type = r.metadata.get(self.doc_type_field, "")
            authority = self.authority_weights.get(doc_type, 0.5)
            norm_score = min(1.0, r.score / self.rrf_max)
            authority_scores.append(authority * (0.5 + 0.5 * norm_score))

        authority_factor = (
            sum(authority_scores) / len(authority_scores)
            if authority_scores
            else 0.5
        )

        # Factor 3: Score distribution consistency (20%)
        if len(scores) > 1:
            score_variance = sum((s - avg_score) ** 2 for s in scores) / len(scores)
            relative_variance = (
                score_variance / (avg_score ** 2) if avg_score > 0 else 1.0
            )
            consistency_factor = max(0.3, 1.0 - min(1.0, relative_variance * 0.5))
        else:
            consistency_factor = 0.7

        # Factor 4: Result count (20%)
        high_quality = sum(1 for s in scores if s > self.rrf_quality_threshold)
        if high_quality >= 4:
            count_factor = 1.0
        elif high_quality >= 2:
            count_factor = 0.8
        elif high_quality >= 1:
            count_factor = 0.6
        else:
            count_factor = 0.3

        # Combine
        numeric = (
            base_score * 0.40
            + authority_factor * 0.20
            + consistency_factor * 0.20
            + count_factor * 0.20
        )

        # Calibration: diminishing returns above 0.85, penalty below 0.3
        if numeric > 0.85:
            numeric = 0.85 + (numeric - 0.85) * 0.5
        elif numeric < 0.3:
            numeric = numeric * 0.8

        numeric = min(1.0, max(0.0, numeric))

        # Label
        if numeric >= 0.65:
            label = "tinggi"
        elif numeric >= 0.40:
            label = "sedang"
        else:
            label = "rendah"

        logger.debug(
            "Confidence: base=%.3f, authority=%.3f, consistency=%.3f, "
            "count=%.3f -> final=%.3f",
            base_score,
            authority_factor,
            consistency_factor,
            count_factor,
            numeric,
        )

        return ConfidenceScore(
            numeric=numeric,
            label=label,
            top_score=top_score,
            avg_score=avg_score,
        )
