"""
Protocol definition for LLM clients used by the grounding verifier.

Any LLM client that implements ``generate()`` with the specified
signature can be used for grounding verification.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class BaseLLMClient(Protocol):
    """Protocol for LLM clients compatible with grounding verification.

    Implementations must provide a ``generate`` method that accepts
    a user message and an optional system message, returning the
    LLM's text response.
    """

    def generate(
        self,
        user_message: str,
        system_message: str = "",
    ) -> str:
        """Generate text from user and system messages.

        Args:
            user_message: The user/prompt message.
            system_message: Optional system instruction.

        Returns:
            The LLM's text response.
        """
        ...
