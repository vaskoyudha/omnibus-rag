"""Tests for omnibus_rag.knowledge_graph — schema models and graph."""

import pytest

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
    def test_creation(self):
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


class TestArticle:
    def test_creation(self):
        art = Article(
            id="uu_40_2007_ps_1",
            number="1",
            full_text="Dalam undang-undang ini yang dimaksud dengan...",
            parent_regulation_id="uu_40_2007",
        )
        assert art.node_type == "article"
        assert art.parent_chapter_id is None

    def test_with_chapter(self):
        art = Article(
            id="uu_40_2007_ps_1",
            number="1",
            full_text="Full text",
            parent_regulation_id="uu_40_2007",
            parent_chapter_id="uu_40_2007_bab_i",
        )
        assert art.parent_chapter_id == "uu_40_2007_bab_i"


class TestEdgeType:
    def test_all_values(self):
        assert EdgeType.CONTAINS == "CONTAINS"
        assert EdgeType.IMPLEMENTS == "IMPLEMENTS"
        assert EdgeType.AMENDS == "AMENDS"
        assert EdgeType.REFERENCES == "REFERENCES"

    def test_is_string_enum(self):
        assert isinstance(EdgeType.CONTAINS, str)


# ── LegalKnowledgeGraph ─────────────────────────────────────────────────


class TestLegalKnowledgeGraph:
    def setup_method(self):
        self.graph = LegalKnowledgeGraph()
        self.law = Law(
            id="uu_40_2007",
            number=40,
            year=2007,
            title="UU PT",
            about="Perseroan Terbatas",
        )

    def test_add_regulation(self):
        self.graph.add_regulation(self.law)
        assert "uu_40_2007" in self.graph.graph.nodes

    def test_add_chapter_creates_contains_edge(self):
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

    def test_add_article_creates_contains_edge(self):
        self.graph.add_regulation(self.law)
        art = Article(
            id="uu_40_2007_ps_32",
            number="32",
            full_text="Modal dasar...",
            parent_regulation_id="uu_40_2007",
        )
        self.graph.add_article(art)
        assert self.graph.graph.has_edge("uu_40_2007", "uu_40_2007_ps_32")

    def test_add_edge_typed(self):
        self.graph.add_regulation(self.law)
        pp = GovernmentRegulation(
            id="pp_8_2021",
            number=8,
            year=2021,
            title="PP Modal",
            about="Modal",
        )
        self.graph.add_regulation(pp)
        self.graph.add_edge("pp_8_2021", "uu_40_2007", EdgeType.IMPLEMENTS)
        assert self.graph.graph.has_edge("pp_8_2021", "uu_40_2007")

    def test_graph_property_returns_networkx(self):
        import networkx as nx
        assert isinstance(self.graph.graph, nx.DiGraph)

    def test_multiple_regulations(self):
        self.graph.add_regulation(self.law)
        pp = GovernmentRegulation(
            id="pp_8_2021",
            number=8,
            year=2021,
            title="PP Modal",
            about="Modal",
        )
        self.graph.add_regulation(pp)
        assert len(self.graph.graph.nodes) == 2
