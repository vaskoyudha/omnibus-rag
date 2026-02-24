"""Tests for omnibus_rag.knowledge_graph — schema models and graph."""

import pytest
from pydantic import ValidationError

from omnibus_rag.knowledge_graph.schema import (
    Article,
    Chapter,
    EdgeType,
    GovernmentRegulation,
    Law,
    MinisterialRegulation,
    PresidentialRegulation,
)
from omnibus_rag.knowledge_graph.graph import LegalKnowledgeGraph


# ── Schema Models ────────────────────────────────────────────────────────


class TestLaw:
    def test_validates_with_required_fields(self):
        law = Law(
            id="uu_40_2007",
            number=40,
            year=2007,
            title="UU PT",
            about="Perseroan Terbatas",
        )
        assert law.id == "uu_40_2007"
        assert law.node_type == "law"
        assert law.status == "active"
        assert law.number == 40
        assert law.year == 2007

    def test_amended_status(self):
        law = Law(
            id="uu_13_2003",
            number=13,
            year=2003,
            title="UU Ketenagakerjaan",
            about="Ketenagakerjaan",
            status="amended",
        )
        assert law.status == "amended"

    def test_rejects_missing_required_fields(self):
        """Law model raises ValidationError when required fields are missing."""
        with pytest.raises(ValidationError):
            Law(id="uu_1_2020")  # missing number, year, title, about


class TestArticle:
    def test_validates_with_required_fields(self):
        art = Article(
            id="uu_40_2007_ps_1",
            number="1",
            full_text="Dalam undang-undang ini yang dimaksud dengan...",
            parent_regulation_id="uu_40_2007",
        )
        assert art.node_type == "article"
        assert art.parent_chapter_id is None

    def test_with_chapter_parent(self):
        art = Article(
            id="uu_40_2007_ps_1",
            number="1",
            full_text="Full text",
            parent_regulation_id="uu_40_2007",
            parent_chapter_id="uu_40_2007_bab_i",
        )
        assert art.parent_chapter_id == "uu_40_2007_bab_i"


class TestGovernmentRegulation:
    def test_creation(self):
        pp = GovernmentRegulation(
            id="pp_8_2021",
            number=8,
            year=2021,
            title="PP Modal Dasar",
            about="Modal Dasar Perseroan",
            parent_law_id="uu_40_2007",
        )
        assert pp.node_type == "government_regulation"
        assert pp.parent_law_id == "uu_40_2007"


class TestPresidentialRegulation:
    def test_creation(self):
        perpres = PresidentialRegulation(
            id="perpres_10_2021",
            number=10,
            year=2021,
            title="Perpres Investasi",
            about="Bidang Usaha Penanaman Modal",
        )
        assert perpres.node_type == "presidential_regulation"


class TestChapter:
    def test_creation(self):
        ch = Chapter(
            id="uu_40_2007_bab_i",
            number="I",
            title="Ketentuan Umum",
            parent_regulation_id="uu_40_2007",
        )
        assert ch.node_type == "chapter"
        assert ch.parent_regulation_id == "uu_40_2007"


# ── EdgeType enum ────────────────────────────────────────────────────────


class TestEdgeType:
    def test_contains(self):
        assert EdgeType.CONTAINS.value == "CONTAINS"

    def test_implements(self):
        assert EdgeType.IMPLEMENTS.value == "IMPLEMENTS"

    def test_amends(self):
        assert EdgeType.AMENDS.value == "AMENDS"

    def test_is_string_enum(self):
        for member in EdgeType:
            assert isinstance(member.value, str)


# ── LegalKnowledgeGraph ─────────────────────────────────────────────────


def _make_law(law_id: str = "uu_11_2020", number: int = 11, year: int = 2020) -> Law:
    """Helper to create a Law instance."""
    return Law(
        id=law_id,
        number=number,
        year=year,
        title=f"Law {number}/{year}",
        about=f"About law {number}",
    )


class TestLegalKnowledgeGraph:
    def setup_method(self):
        self.graph = LegalKnowledgeGraph()
        self.law = _make_law("uu_40_2007", 40, 2007)

    def test_starts_empty(self):
        """A new LegalKnowledgeGraph has zero nodes."""
        assert self.graph.graph.number_of_nodes() == 0
        assert self.graph.graph.number_of_edges() == 0

    def test_add_regulation_increases_node_count(self):
        """add_regulation() adds a node to the graph."""
        self.graph.add_regulation(self.law)
        assert self.graph.graph.number_of_nodes() == 1
        assert "uu_40_2007" in self.graph.graph.nodes

    def test_add_edge_creates_edge(self):
        """add_edge() creates a directed edge between two nodes."""
        self.graph.add_regulation(self.law)
        pp = GovernmentRegulation(
            id="pp_8_2021", number=8, year=2021,
            title="PP Modal", about="Modal",
        )
        self.graph.add_regulation(pp)
        self.graph.add_edge("pp_8_2021", "uu_40_2007", EdgeType.IMPLEMENTS)
        assert self.graph.graph.has_edge("pp_8_2021", "uu_40_2007")
        assert self.graph.graph.number_of_edges() == 1

    def test_get_regulation_returns_correct_node(self):
        """get_regulation() returns the node data dict for an existing regulation."""
        self.graph.add_regulation(self.law)
        data = self.graph.get_regulation("uu_40_2007")
        assert data is not None
        assert data["number"] == 40
        assert data["year"] == 2007
        assert data["node_type"] == "law"

    def test_get_regulation_returns_none_for_missing(self):
        """get_regulation() returns None for a non-existent node."""
        assert self.graph.get_regulation("nonexistent_id") is None

    def test_get_hierarchy_returns_children(self):
        """get_hierarchy() returns regulation with its children."""
        self.graph.add_regulation(self.law)
        art = Article(
            id="uu_40_2007_ps_32",
            number="32",
            full_text="Modal dasar...",
            parent_regulation_id="uu_40_2007",
        )
        self.graph.add_article(art)
        hierarchy = self.graph.get_hierarchy("uu_40_2007")
        assert hierarchy["number"] == 40
        assert len(hierarchy["children"]) == 1

    def test_add_article_creates_contains_edge(self):
        """add_article() creates a CONTAINS edge from parent."""
        self.graph.add_regulation(self.law)
        art = Article(
            id="uu_40_2007_ps_32",
            number="32",
            full_text="Modal dasar...",
            parent_regulation_id="uu_40_2007",
        )
        self.graph.add_article(art)
        assert self.graph.graph.has_edge("uu_40_2007", "uu_40_2007_ps_32")
        edge_data = self.graph.graph.get_edge_data("uu_40_2007", "uu_40_2007_ps_32")
        assert edge_data["edge_type"] == EdgeType.CONTAINS.value

    def test_add_chapter_creates_contains_edge(self):
        """add_chapter() creates a CONTAINS edge from parent regulation."""
        self.graph.add_regulation(self.law)
        ch = Chapter(
            id="uu_40_2007_bab_i",
            number="I",
            title="Ketentuan Umum",
            parent_regulation_id="uu_40_2007",
        )
        self.graph.add_chapter(ch)
        assert "uu_40_2007_bab_i" in self.graph.graph.nodes
        assert self.graph.graph.has_edge("uu_40_2007", "uu_40_2007_bab_i")

    def test_duplicate_regulation_does_not_crash(self):
        """Adding the same regulation twice doesn't raise an error (overwrites)."""
        self.graph.add_regulation(self.law)
        self.graph.add_regulation(self.law)
        assert self.graph.graph.number_of_nodes() == 1

    def test_get_stats(self):
        """get_stats() returns correct node and edge counts."""
        self.graph.add_regulation(_make_law("uu_11_2020", 11, 2020))
        self.graph.add_regulation(_make_law("uu_6_2023", 6, 2023))
        self.graph.add_edge("uu_6_2023", "uu_11_2020", EdgeType.AMENDS)

        stats = self.graph.get_stats()
        assert stats["total_nodes"] == 2
        assert stats["total_edges"] == 1
        assert stats["nodes_by_type"]["law"] == 2

    def test_graph_property_returns_networkx(self):
        import networkx as nx
        assert isinstance(self.graph.graph, nx.DiGraph)

    def test_multiple_regulations(self):
        self.graph.add_regulation(self.law)
        pp = GovernmentRegulation(
            id="pp_8_2021", number=8, year=2021,
            title="PP Modal", about="Modal",
        )
        self.graph.add_regulation(pp)
        assert len(self.graph.graph.nodes) == 2
