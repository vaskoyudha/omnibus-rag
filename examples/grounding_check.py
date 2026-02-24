"""
Grounding verification example.

Demonstrates how to use GroundingVerifier with a custom LLM client.
Uses a mock client that returns hardcoded JSON — no API key required.

The verifier uses an LLM-as-judge approach: it sends the answer and
source citations to an LLM, which evaluates whether every claim in
the answer is supported by the provided legal sources.
"""

from __future__ import annotations

from omnibus_rag.grounding.base import BaseLLMClient
from omnibus_rag.grounding.verifier import GroundingVerifier


class MockLLMClient:
    """Mock LLM that returns a hardcoded grounding evaluation.

    In production, replace this with a real client that calls
    your preferred provider (OpenAI, Anthropic, NVIDIA NIM, etc.).
    The only requirement is a ``generate(user_message, system_message)``
    method that returns a string.
    """

    def generate(
        self,
        user_message: str,
        system_message: str = "",
    ) -> str:
        """Return a hardcoded grounding verdict as JSON."""
        return (
            '{"grounding_score": 0.85, '
            '"grounded_claims": ['
            '"Pelanggaran hak cipta dikenakan sanksi pidana paling lama 4 tahun"'
            '], '
            '"ungrounded_claims": []}'
        )


class MockLLMClientWithHallucination:
    """Mock LLM that detects ungrounded claims."""

    def generate(
        self,
        user_message: str,
        system_message: str = "",
    ) -> str:
        return (
            '{"grounding_score": 0.40, '
            '"grounded_claims": ['
            '"Pelanggaran hak cipta dikenakan sanksi pidana"'
            '], '
            '"ungrounded_claims": ['
            '"Denda maksimal Rp5 miliar", '
            '"Berlaku surut sejak tahun 2015"'
            ']}'
        )


def run_verification(
    client: BaseLLMClient,
    answer: str,
    citations: list[dict[str, str]],
    label: str,
) -> None:
    """Run grounding verification and print results."""
    verifier = GroundingVerifier(llm_client=client)

    # verify() returns (grounding_score, ungrounded_claims)
    grounding_score, ungrounded_claims = verifier.verify(
        answer=answer,
        citations=citations,
    )

    print(f"=== {label} ===")
    print(f"  Answer:             {answer[:80]}...")
    print(f"  Grounding score:    {grounding_score}")
    print(f"  Ungrounded claims:  {ungrounded_claims}")

    if grounding_score is not None:
        if grounding_score >= 0.80:
            print("  Verdict:            Well-grounded by sources.")
        elif grounding_score >= 0.50:
            print("  Verdict:            Some claims lack source support.")
        else:
            print("  Verdict:            Poorly grounded — consider refusing.")
    else:
        print("  Verdict:            Verification failed (score is None).")
    print()


def main() -> None:
    answer = (
        "Berdasarkan Pasal 33 UU No. 11 Tahun 2020, setiap pelanggaran "
        "hak cipta dikenakan sanksi pidana paling lama 4 tahun."
    )
    citations = [
        {
            "number": "1",
            "citation": "UU 11/2020 Pasal 33",
            "text": (
                "Pasal 33: Setiap orang yang dengan sengaja melanggar hak "
                "cipta dipidana dengan pidana penjara paling lama 4 "
                "(empat) tahun..."
            ),
        },
        {
            "number": "2",
            "citation": "UU 11/2020 Pasal 1",
            "text": (
                "Pasal 1: Dalam Undang-Undang ini yang dimaksud dengan "
                "hak cipta adalah hak eksklusif pencipta..."
            ),
        },
    ]

    # Scenario 1: all claims grounded
    run_verification(
        client=MockLLMClient(),
        answer=answer,
        citations=citations,
        label="Well-Grounded Answer",
    )

    # Scenario 2: answer with hallucinated claims
    hallucinated_answer = (
        "Pelanggaran hak cipta dikenakan sanksi pidana. "
        "Denda maksimal Rp5 miliar. Berlaku surut sejak tahun 2015."
    )
    run_verification(
        client=MockLLMClientWithHallucination(),
        answer=hallucinated_answer,
        citations=citations,
        label="Answer With Hallucinations",
    )

    # Scenario 3: no citations provided
    print("=== No Citations ===")
    verifier = GroundingVerifier(llm_client=MockLLMClient())
    score, claims = verifier.verify(answer=answer, citations=[])
    print(f"  Grounding score:    {score}")
    print(f"  Ungrounded claims:  {claims}")
    print("  (Returns None score when no citations are available)")


if __name__ == "__main__":
    main()
