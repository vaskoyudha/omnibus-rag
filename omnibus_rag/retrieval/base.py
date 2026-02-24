"""
Base types for the retrieval module.

Defines the ``SearchResult`` dataclass and ``BaseRetriever`` Protocol
used across all retriever implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass
class SearchResult:
    """Single search result with score and metadata."""

    id: int
    text: str
    citation: str
    citation_id: str
    score: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "text": self.text,
            "citation": self.citation,
            "citation_id": self.citation_id,
            "score": self.score,
            "metadata": self.metadata,
        }


@runtime_checkable
class BaseRetriever(Protocol):
    """Protocol for all retriever implementations.

    Any class that implements ``hybrid_search`` with the specified
    signature is considered a valid retriever.
    """

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Run a hybrid search and return ranked results."""
        ...
