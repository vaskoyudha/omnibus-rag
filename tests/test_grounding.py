"""Tests for omnibus_rag.grounding — verifier with mock LLM."""

import json

from omnibus_rag.grounding.verifier import GroundingVerifier


# ── Mock LLM Client ─────────────────────────────────────────────────────


class MockLLMClient:
    """LLM client that returns canned JSON responses."""

    def __init__(self, response: str | None = None):
        self._response = response or json.dumps({
            "grounding_score": 0.85,
            "grounded_claims": ["PT memerlukan modal dasar Rp50 juta"],
            "ungrounded_claims": ["Proses 1 hari"],
        })
        self.last_user_message: str | None = None
        self.last_system_message: str | None = None

    def generate(self, user_message: str, system_message: str = "") -> str:
        self.last_user_message = user_message
        self.last_system_message = system_message
        return self._response


class MockLLMClientError:
    """LLM client that raises exceptions."""

    def generate(self, user_message: str, system_message: str = "") -> str:
        raise RuntimeError("LLM service unavailable")


# ── Tests ────────────────────────────────────────────────────────────────


class TestGroundingVerifier:
    def test_verify_returns_score_and_claims(self):
        client = MockLLMClient()
        verifier = GroundingVerifier(llm_client=client)
        citations = [
            {"number": 1, "citation": "UU 40/2007 Pasal 32: Modal dasar Rp50 juta"},
        ]
        score, ungrounded = verifier.verify(
            answer="PT memerlukan modal dasar Rp50 juta.",
            citations=citations,
        )
        assert score is not None
        assert 0.0 <= score <= 1.0
        assert isinstance(ungrounded, list)

    def test_verify_with_empty_citations(self):
        client = MockLLMClient()
        verifier = GroundingVerifier(llm_client=client)
        score, ungrounded = verifier.verify(answer="Some answer", citations=[])
        assert score is None
        assert len(ungrounded) > 0

    def test_verify_handles_llm_failure(self):
        client = MockLLMClientError()
        verifier = GroundingVerifier(llm_client=client)
        citations = [{"number": 1, "citation": "Source text"}]
        score, ungrounded = verifier.verify(answer="Test", citations=citations)
        assert score is None
        assert isinstance(ungrounded, list)

    def test_verify_clamps_score(self):
        """Grounding score should be clamped to [0, 1]."""
        response = json.dumps({
            "grounding_score": 1.5,
            "grounded_claims": [],
            "ungrounded_claims": [],
        })
        client = MockLLMClient(response=response)
        verifier = GroundingVerifier(llm_client=client)
        citations = [{"number": 1, "citation": "Source"}]
        score, _ = verifier.verify(answer="Answer", citations=citations)
        assert score is not None
        assert score <= 1.0

    def test_verify_bad_json(self):
        """Non-JSON LLM response should return None."""
        client = MockLLMClient(response="This is not JSON at all")
        verifier = GroundingVerifier(llm_client=client)
        citations = [{"number": 1, "citation": "Source"}]
        score, ungrounded = verifier.verify(answer="Answer", citations=citations)
        assert score is None

    def test_verify_passes_system_message(self):
        client = MockLLMClient()
        verifier = GroundingVerifier(llm_client=client)
        citations = [{"number": 1, "citation": "Source"}]
        verifier.verify(answer="Test", citations=citations)
        assert client.last_system_message is not None
        assert "evaluasi" in client.last_system_message.lower()

    def test_max_sources_limit(self):
        client = MockLLMClient()
        verifier = GroundingVerifier(llm_client=client, max_sources=2)
        citations = [
            {"number": i, "citation": f"Source {i}"} for i in range(10)
        ]
        verifier.verify(answer="Test", citations=citations)
        # The prompt should only include 2 sources
        prompt = client.last_user_message
        assert prompt is not None
        # Count [N] markers — should be at most 2
        import re
        markers = re.findall(r"\[\d+\]", prompt)
        assert len(markers) <= 2

    def test_max_source_chars_limit(self):
        client = MockLLMClient()
        verifier = GroundingVerifier(llm_client=client, max_source_chars=10)
        long_text = "A" * 1000
        citations = [{"number": 1, "citation": long_text}]
        verifier.verify(answer="Test", citations=citations)
        prompt = client.last_user_message
        assert prompt is not None
        # The source text in the prompt should be truncated
        assert long_text not in prompt
