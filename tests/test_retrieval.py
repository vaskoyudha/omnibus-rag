"""Tests for omnibus_rag.retrieval — tokenizer, SearchResult, and BaseRetriever."""

from typing import Any

from omnibus_rag.retrieval.base import BaseRetriever, SearchResult
from omnibus_rag.retrieval.tokenizer import tokenize_indonesian


# ── SearchResult ─────────────────────────────────────────────────────────


class TestSearchResult:
    """Unit tests for SearchResult dataclass."""

    def test_creation(self):
        result = SearchResult(
            id=1,
            text="Modal dasar Perseroan",
            citation="UU 40/2007 Pasal 32",
            citation_id="uu_40_2007_ps_32",
            score=0.95,
            metadata={"jenis_dokumen": "UU"},
        )
        assert result.id == 1
        assert result.score == 0.95
        assert result.citation == "UU 40/2007 Pasal 32"

    def test_to_dict(self):
        result = SearchResult(
            id=2,
            text="Test",
            citation="PP 8/2021",
            citation_id="pp_8_2021",
            score=0.5,
            metadata={"key": "value"},
        )
        d = result.to_dict()
        assert d["id"] == 2
        assert d["score"] == 0.5
        assert d["metadata"] == {"key": "value"}
        assert isinstance(d, dict)

    def test_to_dict_keys(self):
        result = SearchResult(
            id=0,
            text="",
            citation="",
            citation_id="",
            score=0.0,
            metadata={},
        )
        d = result.to_dict()
        expected_keys = {"id", "text", "citation", "citation_id", "score", "metadata"}
        assert set(d.keys()) == expected_keys

    def test_to_dict_values_match(self):
        result = SearchResult(
            id=42,
            text="some text",
            citation="PP 5/2021",
            citation_id="pp_5_2021",
            score=0.75,
            metadata={"page": 3},
        )
        d = result.to_dict()
        assert d["id"] == 42
        assert d["text"] == "some text"
        assert d["citation"] == "PP 5/2021"
        assert d["citation_id"] == "pp_5_2021"
        assert d["score"] == 0.75
        assert d["metadata"] == {"page": 3}


# ── tokenize_indonesian ─────────────────────────────────────────────────


class TestTokenizeIndonesian:
    """Unit tests for the Indonesian legal tokenizer."""

    def test_basic_tokenization(self):
        tokens = tokenize_indonesian("Pendirian perusahaan baru")
        assert "pendirian" in tokens
        assert "perusahaan" in tokens
        assert "baru" in tokens

    def test_stopword_removal(self):
        tokens = tokenize_indonesian("yang di dalam dari untuk dengan")
        # All of these are stopwords — should be empty (or only bigrams of nothing)
        unigrams = [t for t in tokens if "_" not in t]
        assert len(unigrams) == 0

    def test_removes_specific_stopwords(self):
        """Common Indonesian stopwords ('dan', 'yang', 'di') are removed."""
        tokens = tokenize_indonesian("hukum dan peraturan yang berlaku di Indonesia")
        unigrams = [t for t in tokens if "_" not in t]
        assert "dan" not in unigrams
        assert "yang" not in unigrams
        assert "di" not in unigrams

    def test_legal_abbreviation_expansion(self):
        tokens = tokenize_indonesian("PT wajib memiliki NIB")
        assert "perseroan" in tokens
        assert "terbatas" in tokens
        assert "nomor" in tokens
        assert "induk" in tokens
        assert "berusaha" in tokens

    def test_uu_abbreviation(self):
        tokens = tokenize_indonesian("UU tentang ketenagakerjaan")
        assert "undang" in tokens

    def test_bigram_generation(self):
        tokens = tokenize_indonesian("modal dasar perseroan")
        # Should contain bigrams like "modal_dasar" and "dasar_perseroan"
        bigrams = [t for t in tokens if "_" in t]
        assert len(bigrams) > 0
        assert "modal_dasar" in bigrams

    def test_short_token_filtering(self):
        tokens = tokenize_indonesian("a b c pendirian")
        unigrams = [t for t in tokens if "_" not in t]
        # Single-char tokens should be filtered
        assert "a" not in unigrams
        assert "pendirian" in unigrams

    def test_lowercase_normalization(self):
        tokens = tokenize_indonesian("PENDIRIAN Perusahaan BARU")
        assert "pendirian" in tokens
        assert "perusahaan" in tokens

    def test_empty_input(self):
        tokens = tokenize_indonesian("")
        assert tokens == []

    def test_punctuation_handling(self):
        tokens = tokenize_indonesian("Pasal 32, ayat (1): Modal dasar.")
        assert "pasal" in tokens
        assert "32" in tokens
        assert "modal" in tokens
        assert "dasar" in tokens

    def test_returns_list_of_strings(self):
        tokens = tokenize_indonesian("Undang-undang tentang hukum pidana")
        assert isinstance(tokens, list)
        assert all(isinstance(t, str) for t in tokens)
        assert len(tokens) > 0


# ── BaseRetriever protocol ───────────────────────────────────────────────


class TestBaseRetrieverProtocol:
    """Tests for BaseRetriever runtime protocol."""

    def test_class_with_hybrid_search_satisfies_protocol(self):
        """A class implementing hybrid_search satisfies BaseRetriever protocol."""

        class MyRetriever:
            def hybrid_search(
                self, query: str, top_k: int = 5, **kwargs: Any
            ) -> list[SearchResult]:
                return []

        assert isinstance(MyRetriever(), BaseRetriever)

    def test_class_without_hybrid_search_fails_protocol(self):
        """A class without hybrid_search does NOT satisfy BaseRetriever."""

        class NotARetriever:
            def search(self, query: str) -> list:
                return []

        assert not isinstance(NotARetriever(), BaseRetriever)
