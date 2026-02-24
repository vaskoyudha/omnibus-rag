"""
Knowledge graph usage example.
Builds a small graph of Indonesian legal documents and demonstrates
adding nodes, edges, querying hierarchy, and serialization.
"""

from omnibus_rag.knowledge_graph.graph import LegalKnowledgeGraph
from omnibus_rag.knowledge_graph.schema import (
    Article,
    Chapter,
    EdgeType,
    GovernmentRegulation,
    Law,
)


def build_sample_graph() -> LegalKnowledgeGraph:
    """Build a small Indonesian legal knowledge graph."""
    kg = LegalKnowledgeGraph()

    # ── Primary law ──────────────────────────────────────────────────
    uu = Law(
        id="uu_11_2020",
        number=11,
        year=2020,
        title="UU Cipta Kerja",
        about="Omnibus law untuk kemudahan berusaha",
        status="active",
    )
    kg.add_regulation(uu)

    # ── Chapter ──────────────────────────────────────────────────────
    bab1 = Chapter(
        id="uu_11_2020_bab_I",
        number="I",
        title="Ketentuan Umum",
        parent_regulation_id="uu_11_2020",
    )
    kg.add_chapter(bab1)  # auto-creates CONTAINS edge from uu -> bab1

    # ── Articles ─────────────────────────────────────────────────────
    pasal1 = Article(
        id="uu_11_2020_pasal_1",
        number="1",
        full_text="Dalam Undang-Undang ini yang dimaksud dengan...",
        content_summary="Definisi dan ketentuan umum",
        parent_chapter_id="uu_11_2020_bab_I",
        parent_regulation_id="uu_11_2020",
    )
    kg.add_article(pasal1)  # auto-creates CONTAINS edge from bab1 -> pasal1

    pasal33 = Article(
        id="uu_11_2020_pasal_33",
        number="33",
        full_text="Setiap pelanggaran hak cipta dipidana...",
        content_summary="Sanksi pidana pelanggaran hak cipta",
        parent_regulation_id="uu_11_2020",
    )
    kg.add_article(pasal33)  # CONTAINS edge from uu -> pasal33

    # ── Implementing regulation ──────────────────────────────────────
    pp = GovernmentRegulation(
        id="pp_71_2019",
        number=71,
        year=2019,
        title="PP Penyelenggaraan Sistem Elektronik",
        about="Tata cara penyelenggaraan sistem dan transaksi elektronik",
        parent_law_id="uu_11_2020",
    )
    kg.add_regulation(pp)
    kg.add_edge("pp_71_2019", "uu_11_2020", EdgeType.IMPLEMENTS)

    return kg


def main() -> None:
    kg = build_sample_graph()

    # ── Statistics ───────────────────────────────────────────────────
    stats = kg.get_stats()
    print("=== Graph Statistics ===")
    print(f"  Total nodes: {stats['total_nodes']}")
    print(f"  Total edges: {stats['total_edges']}")
    print(f"  Nodes by type: {stats['nodes_by_type']}")
    print(f"  Edges by type: {stats['edges_by_type']}")
    print()

    # ── Hierarchy ────────────────────────────────────────────────────
    print("=== Hierarchy of uu_11_2020 ===")
    hierarchy = kg.get_hierarchy("uu_11_2020")
    print(f"  Root: {hierarchy.get('title')}")
    for child in hierarchy.get("children", []):
        label = child.get("title") or f"Pasal {child.get('number')}"
        print(f"    └─ [{child.get('node_type')}] {label}")
        for gc in child.get("children", []):
            print(f"        └─ [{gc.get('node_type')}] Pasal {gc.get('number')}")
    print()

    print("=== Implementing regulations ===")
    for impl in kg.get_implementing_regulations("uu_11_2020"):
        print(f"  - {impl.get('id')}: {impl.get('title')}")
    print()

    print("=== Search: 'pidana' ===")
    for r in kg.search_nodes("pidana"):
        print(f"  - [{r.get('node_type')}] {r.get('id')}: "
              f"{r.get('content_summary') or r.get('title')}")

    # ── Serialization round-trip ─────────────────────────────────────
    print()
    data = kg.to_dict()
    print(f"Serialized {len(data['nodes'])} nodes, {len(data['edges'])} edges")
    kg2 = LegalKnowledgeGraph.from_dict(data)
    stats2 = kg2.get_stats()
    print(f"Restored: {stats2['total_nodes']} nodes, {stats2['total_edges']} edges")


if __name__ == "__main__":
    main()
