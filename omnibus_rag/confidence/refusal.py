"""
Refusal gate — declines to answer when retrieval confidence is too low.

Prevents hallucinated answers by enforcing a minimum confidence threshold.
When confidence falls below the threshold, a polite refusal message is returned
instead of a potentially inaccurate answer.
"""

from __future__ import annotations

from .models import ConfidenceScore


# Default Indonesian-language refusal message.
DEFAULT_REFUSAL_MESSAGE = (
    "Maaf, saya tidak memiliki cukup informasi hukum untuk menjawab "
    "pertanyaan ini dengan akurat. Silakan konsultasikan dengan ahli hukum."
)


class RefusalGate:
    """Gate that refuses to answer when confidence is below *threshold*.

    Args:
        threshold: Minimum confidence numeric value to allow an answer
            (default ``0.30``).
        refusal_message: Custom refusal message. Defaults to an
            Indonesian-language notice advising the user to consult
            a legal expert.
    """

    def __init__(
        self,
        threshold: float = 0.30,
        refusal_message: str | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self.threshold = threshold
        self.refusal_message = refusal_message or DEFAULT_REFUSAL_MESSAGE

    def should_refuse(self, confidence: ConfidenceScore) -> bool:
        """Return ``True`` if the answer should be refused."""
        return confidence.numeric < self.threshold

    def check(self, confidence: ConfidenceScore) -> str | None:
        """Return the refusal message if confidence is too low, else ``None``."""
        if self.should_refuse(confidence):
            return self.refusal_message
        return None
