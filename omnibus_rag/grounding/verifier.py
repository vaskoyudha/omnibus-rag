"""
LLM-as-judge grounding verifier.

Sends the answer and cited sources to an LLM to evaluate whether
each claim in the answer is supported by the provided legal sources.
Returns a grounding score (0–1) and a list of ungrounded claims.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from .base import BaseLLMClient

logger = logging.getLogger(__name__)


class GroundingVerifier:
    """Verify that answer claims are grounded in cited sources.

    Uses an LLM-as-judge approach: a second LLM call evaluates
    whether each claim in the answer is supported by the source
    documents.

    Args:
        llm_client: Any object implementing :class:`BaseLLMClient`.
        max_sources: Maximum number of source citations to include
            in the verification prompt (default 5).
        max_source_chars: Maximum characters per source snippet
            (default 500).
        timeout: Timeout in seconds for the verification call
            (default 5.0).
    """

    SYSTEM_MESSAGE = (
        "Anda adalah evaluasi jawaban hukum yang objektif. "
        "Selalu respond dengan JSON yang valid."
    )

    PROMPT_TEMPLATE = """Anda adalah hakim yang mengevaluasi kualitas jawaban hukum.

Sumber hukum:
{sources_text}

Jawaban yang akan dievaluasi:
{answer}

Tugas Anda: Evaluasi setiap klaim dalam jawaban apakah didukung oleh sumber hukum di atas.

Instruksi:
1. Identifikasi klaim-klaim utama dalam jawaban
2. Untuk setiap klaim, tentukan apakah didukung oleh sumber yang diberikan
3. Jika ada klaim yang TIDAK didukung oleh sumber, cantumkan

Respons dalam format JSON:
{{
  "grounding_score": <skor 0.0-1.0 indicating percentage of claims fully supported>,
  "ungrounded_claims": [<list of claim descriptions that are not supported by sources>],
  "grounded_claims": [<list of claim descriptions that ARE supported>]
}}

JSON:"""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        max_sources: int = 5,
        max_source_chars: int = 500,
        timeout: float = 5.0,
    ) -> None:
        self.llm_client = llm_client
        self.max_sources = max_sources
        self.max_source_chars = max_source_chars
        self.timeout = timeout

    def verify(
        self,
        answer: str,
        citations: list[dict[str, Any]],
    ) -> tuple[float | None, list[str]]:
        """Verify grounding of *answer* against *citations*.

        Args:
            answer: The generated answer text.
            citations: List of citation dicts. Each should contain
                ``number`` and either ``citation`` or ``text``.

        Returns:
            Tuple of ``(grounding_score, ungrounded_claims)``.
            ``grounding_score`` is ``None`` when verification fails
            or no citations are provided.
        """
        if not citations:
            return None, ["Tidak ada sumber untuk diverifikasi"]

        # Format sources
        sources_text = "\n\n".join(
            f"[{c.get('number', i + 1)}] "
            f"{c.get('citation', c.get('text', ''))[:self.max_source_chars]}"
            for i, c in enumerate(citations[: self.max_sources])
        )

        prompt = self.PROMPT_TEMPLATE.format(
            sources_text=sources_text,
            answer=answer,
        )

        try:
            start_time = time.time()

            response = self.llm_client.generate(
                user_message=prompt,
                system_message=self.SYSTEM_MESSAGE,
            )

            elapsed = time.time() - start_time
            logger.info("Grounding verification took %.2fs", elapsed)

            # Parse JSON from response
            json_start = response.find("{")
            json_end = response.rfind("}") + 1

            if json_start >= 0 and json_end > json_start:
                json_str = response[json_start:json_end]
                result = json.loads(json_str)

                grounding_score = float(result.get("grounding_score", 0.5))
                ungrounded = result.get("ungrounded_claims", [])

                grounding_score = max(0.0, min(1.0, grounding_score))

                logger.info(
                    "Grounding score: %.2f, ungrounded claims: %d",
                    grounding_score,
                    len(ungrounded),
                )
                return grounding_score, ungrounded
            else:
                logger.warning("Could not parse JSON from grounding response")
                return None, []

        except Exception as e:
            error_type = type(e).__name__
            logger.warning(
                "Grounding verification failed (%s): %s", error_type, e
            )
            return None, []
