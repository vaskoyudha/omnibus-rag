"""Tests for omnibus_rag.retrieval — tokenizer and SearchResult."""

from omnibus_rag.retrieval.tokenizer import tokenize_indonesian
from omnibus_rag.retrieval.base import SearchResult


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
