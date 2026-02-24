"""
Basic retrieval confidence scoring example.

Demonstrates:
- Creating SearchResult objects (as if returned by a retriever)
- Using ConfidenceScorer to score retrieval quality
- Using RefusalGate to decide whether to answer

No Qdrant or embeddings required — works with mock data.
"""

from omnibus_rag.retrieval.base import SearchResult
from omnibus_rag.confidence.scorer import ConfidenceScorer
from omnibus_rag.confidence.refusal import RefusalGate


def make_mock_results(
    scores: list[float],
    doc_type: str = "UU",
) -> list[SearchResult]:
    """Build fake SearchResult objects for demonstration.

    Args:
        scores: Simulated RRF relevance scores.
        doc_type: Indonesian document type used for authority scoring
            (e.g. "UU", "PP", "Perpres", "Permen").
    """
    results: list[SearchResult] = []
    for i, score in enumerate(scores):
        results.append(
            SearchResult(
                id=i + 1,
                text=f"Pasal {i + 1}: Lorem ipsum hukum Indonesia ...",
                citation=f"UU {i + 1}/2020",
                citation_id=f"uu_{i + 1}_2020",
                score=score,
                metadata={
                    "source": f"uu_{i + 1}_2020",
                    "jenis_dokumen": doc_type,
                },
            )
        )
    return results


def main() -> None:
    scorer = ConfidenceScorer()
    gate = RefusalGate(threshold=0.30)

    # ── Scenario 1: High-confidence results ──────────────────────────
    # Scores near RRF max (~0.033 for k=60) indicate strong matches
    # from both sparse and dense retrievers.
    print("=== High Confidence Scenario ===")
    results = make_mock_results(
        scores=[0.032, 0.028, 0.025, 0.020, 0.018],
        doc_type="UU",
    )
    confidence = scorer.score(results)  # type: ignore[arg-type]
    print(f"  Top score:  {confidence.top_score:.4f}")
    print(f"  Avg score:  {confidence.avg_score:.4f}")
    print(f"  Numeric:    {confidence.numeric:.4f}")
    print(f"  Label:      {confidence.label}")

    refusal = gate.check(confidence)
    print(f"  Refused:    {refusal is not None}")
    if refusal:
        print(f"  Message:    {refusal}")

    print()

    # ── Scenario 2: Low-confidence results ───────────────────────────
    # Very low RRF scores indicate poor matches — the RefusalGate
    # should refuse to answer.
    print("=== Low Confidence Scenario ===")
    results = make_mock_results(
        scores=[0.004, 0.003, 0.002],
        doc_type="Permen",
    )
    confidence = scorer.score(results)  # type: ignore[arg-type]
    print(f"  Top score:  {confidence.top_score:.4f}")
    print(f"  Avg score:  {confidence.avg_score:.4f}")
    print(f"  Numeric:    {confidence.numeric:.4f}")
    print(f"  Label:      {confidence.label}")

    refusal = gate.check(confidence)
    print(f"  Refused:    {refusal is not None}")
    if refusal:
        print(f"  Message:    {refusal}")

    print()

    # ── Scenario 3: Empty results ────────────────────────────────────
    # No documents found — always refused.
    print("=== No Results Scenario ===")
    confidence = scorer.score([])
    print(f"  Numeric:    {confidence.numeric:.4f}")
    print(f"  Label:      {confidence.label}")

    refusal = gate.check(confidence)
    print(f"  Refused:    {refusal is not None}")
    if refusal:
        print(f"  Message:    {refusal}")


if __name__ == "__main__":
    main()
