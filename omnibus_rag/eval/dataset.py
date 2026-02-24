"""
Golden dataset protocol for retrieval evaluation.

Provides a :class:`GoldenDataset` typing protocol that any concrete
dataset implementation must satisfy, plus a lightweight JSON-file loader.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class GoldenDataset(Protocol):
    """
    Protocol describing a golden QA dataset used for retrieval evaluation.

    Implementations must expose an iterable of QA pairs, each containing
    at minimum a *question* and one or more *expected_regulations*.

    Example concrete implementation::

        @dataclass
        class MyDataset:
            pairs: list[QAPair]
            def __iter__(self):
                return iter(self.pairs)
            def __len__(self):
                return len(self.pairs)
    """

    def __iter__(self) -> Any:
        """Iterate over QA pairs."""
        ...

    def __len__(self) -> int:
        """Return the number of QA pairs."""
        ...


@dataclass
class QAPair:
    """A single question-answer pair with expected regulation references."""

    question: str
    expected_regulations: list[str]
    category: str = "factual"
    query_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class JsonGoldenDataset:
    """
    Golden QA dataset loaded from a JSON file.

    The JSON file must contain a list of objects, each with at least:
    - ``question`` (str)
    - ``expected_regulations`` (list[str])

    Optional fields: ``category``, ``query_id``, ``metadata``.

    Example JSON::

        [
          {
            "question": "Apa syarat pendirian PT?",
            "expected_regulations": ["UU 40/2007"],
            "category": "factual"
          }
        ]
    """

    pairs: list[QAPair]

    # -- Protocol compliance --------------------------------------------------

    def __iter__(self):
        return iter(self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    # -- Factory ---------------------------------------------------------------

    @classmethod
    def from_json(cls, path: str | Path) -> "JsonGoldenDataset":
        """
        Load a golden QA dataset from a JSON file.

        Args:
            path: Path to the JSON file.

        Returns:
            A populated :class:`JsonGoldenDataset`.

        Raises:
            FileNotFoundError: If *path* does not exist.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Golden QA file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw: list[dict[str, Any]] = json.load(f)

        pairs: list[QAPair] = []
        for idx, entry in enumerate(raw):
            pairs.append(
                QAPair(
                    question=entry["question"],
                    expected_regulations=entry["expected_regulations"],
                    category=entry.get("category", "factual"),
                    query_id=entry.get("query_id", f"q{idx}"),
                    metadata=entry.get("metadata", {}),
                )
            )

        return cls(pairs=pairs)
