"""Tests for retrieval/graph_retriever.py — expand_with_graph and get_graph_seed_chunks."""
from __future__ import annotations

from unittest.mock import MagicMock

import networkx as nx
import pytest

from retrieval.graph_retriever import expand_with_graph, get_graph_seed_chunks


# ── Mock ChromaDB collection ──────────────────────────────────────────────────

def _make_collection(*clause_pairs: tuple[str, str]) -> MagicMock:
    """Return a mock ChromaDB collection that returns stub chunks for known (spec_id, clause_id) pairs."""
    col = MagicMock()

    def _get(where=None, include=None):
        # Determine which clause is being fetched
        spec_id   = ""
        clause_id = ""
        if where and "$and" in where:
            for cond in where["$and"]:
                if "spec_id" in cond:
                    spec_id = cond["spec_id"]["$eq"]
                if "clause_id" in cond:
                    clause_id = cond["clause_id"]["$eq"]

        if (spec_id, clause_id) in clause_pairs:
            cid = f"{spec_id}_{clause_id}_0"
            return {
                "ids":       [cid],
                "documents": [f"Text for {spec_id} clause {clause_id}"],
                "metadatas": [{"spec_id": spec_id, "clause_id": clause_id,
                               "clause_title": f"Clause {clause_id}", "release": "Rel-19",
                               "page": -1}],
            }
        return {"ids": [], "documents": [], "metadatas": []}

    col.get.side_effect = _get
    return col


# ── expand_with_graph — hierarchy expansion ───────────────────────────────────

def test_expand_hierarchy_fetches_parent(small_graph, seed_chunks_4_2_1):
    col = _make_collection(("29.503", "4.2"), ("29.503", "4.2.1"))
    chunks, prov = expand_with_graph(seed_chunks_4_2_1, "registration", small_graph, col)
    clause_ids = [c["clause_id"] for c in chunks]
    assert "4.2" in clause_ids, "Parent clause 4.2 should be fetched via HAS_PARENT"


def test_expand_hierarchy_distance_marking(small_graph, seed_chunks_4_2_1):
    col = _make_collection(("29.503", "4.2"))
    chunks, _ = expand_with_graph(seed_chunks_4_2_1, "registration", small_graph, col)
    seeds     = [c for c in chunks if c.get("graph_distance", 0) == 0]
    neighbors = [c for c in chunks if c.get("graph_distance", 0) == 1]
    assert len(seeds) == 1
    assert any(c["clause_id"] == "4.2" for c in neighbors)


# ── expand_with_graph — citation expansion ────────────────────────────────────

def test_expand_citation_fetches_cited_clause(small_graph, seed_chunks_4_2_1):
    # Seed is clause 4.2.1 which CITES clause 5 in 29.502
    col = _make_collection(("29.502", "5"))
    chunks, prov = expand_with_graph(seed_chunks_4_2_1, "service operations", small_graph, col)
    clause_ids = [(c["spec_id"], c["clause_id"]) for c in chunks]
    assert ("29.502", "5") in clause_ids


def test_expand_citation_provenance(small_graph, seed_chunks_4_2_1):
    col = _make_collection(("29.502", "5"))
    _, prov = expand_with_graph(seed_chunks_4_2_1, "service", small_graph, col)
    cites_prov = [p for p in prov if p["rel"] == "CITES"]
    assert len(cites_prov) >= 1


# ── expand_with_graph — entity expansion ─────────────────────────────────────

def test_expand_entity_fetches_api_clause(small_graph, seed_chunks_4_2_1):
    col = _make_collection(("29.503", "4.2.1"))
    chunks, _ = expand_with_graph(
        seed_chunks_4_2_1, "how does Nudm_UECM work", small_graph, col
    )
    # entity expansion should attempt to find DESCRIBED_IN clauses for Nudm_UECM
    assert any(c["spec_id"] == "29.503" for c in chunks)


# ── expand_with_graph — sibling expansion ────────────────────────────────────

def test_expand_sibling_fetches_sister_clause(seed_chunks_4_2_1):
    """4.2.1 and 4.2.2 are siblings; seeding 4.2.1 should also fetch 4.2.2."""
    col = _make_collection(("29.503", "4.2.2"))
    chunks, prov = expand_with_graph(seed_chunks_4_2_1, "registration", small_graph_with_siblings(), col)
    clause_ids = [c["clause_id"] for c in chunks]
    assert "4.2.2" in clause_ids


def test_expand_sibling_capped_at_two(seed_chunks_4_2_1):
    """At most 2 siblings per seed should be fetched."""
    G = _graph_with_many_siblings()
    col = _make_collection(*[(f"29.503", f"4.2.{i}") for i in range(2, 8)])
    chunks, _ = expand_with_graph(seed_chunks_4_2_1, "registration", G, col)
    sibling_chunks = [c for c in chunks if c.get("graph_rel") == "HAS_SIBLING"]
    assert len(sibling_chunks) <= 2


def small_graph_with_siblings():
    """Extend the conftest small_graph with sibling edges between 4.2.1 and 4.2.2."""
    import networkx as nx
    G = nx.MultiDiGraph()
    G.add_node("spec:29.503",        type="spec",   spec_id="29.503", release="Rel-19")
    G.add_node("clause:29.503:4.2",  type="clause", spec_id="29.503", clause_id="4.2",  clause_title="UE Ctx",  release="Rel-19")
    G.add_node("clause:29.503:4.2.1",type="clause", spec_id="29.503", clause_id="4.2.1",clause_title="Reg",    release="Rel-19")
    G.add_node("clause:29.503:4.2.2",type="clause", spec_id="29.503", clause_id="4.2.2",clause_title="Dereg",  release="Rel-19")
    G.add_edge("clause:29.503:4.2.1","clause:29.503:4.2",   rel="HAS_PARENT")
    G.add_edge("clause:29.503:4.2.2","clause:29.503:4.2",   rel="HAS_PARENT")
    G.add_edge("clause:29.503:4.2.1","clause:29.503:4.2.2", rel="HAS_SIBLING")
    G.add_edge("clause:29.503:4.2.2","clause:29.503:4.2.1", rel="HAS_SIBLING")
    return G


def _graph_with_many_siblings():
    import networkx as nx
    G = nx.MultiDiGraph()
    G.add_node("clause:29.503:4.2", type="clause", spec_id="29.503", clause_id="4.2", clause_title="P", release="Rel-19")
    nodes = [f"clause:29.503:4.2.{i}" for i in range(1, 8)]
    for n in nodes:
        cid = n.split(":")[-1]
        G.add_node(n, type="clause", spec_id="29.503", clause_id=cid, clause_title=cid, release="Rel-19")
        G.add_edge(n, "clause:29.503:4.2", rel="HAS_PARENT")
    for i, a in enumerate(nodes):
        for b in nodes[i+1:]:
            G.add_edge(a, b, rel="HAS_SIBLING")
            G.add_edge(b, a, rel="HAS_SIBLING")
    return G


# ── expand_with_graph — deduplication ────────────────────────────────────────

def test_expand_no_duplicate_chunk_ids(small_graph, seed_chunks_4_2_1):
    col = _make_collection(("29.503", "4.2.1"), ("29.503", "4.2"), ("29.502", "5"))
    chunks, _ = expand_with_graph(seed_chunks_4_2_1, "registration", small_graph, col)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "No duplicate chunk IDs"


# ── expand_with_graph — empty graph ──────────────────────────────────────────

def test_expand_empty_graph_returns_seeds():
    G = nx.MultiDiGraph()
    col = MagicMock()
    seed = [{"chunk_id": "s1", "text": "x", "score": 1.0,
             "spec_id": "29.503", "clause_id": "4", "clause_title": "T",
             "release": "Rel-19", "page": -1}]
    chunks, prov = expand_with_graph(seed, "test", G, col)
    assert len(chunks) == 1
    assert len(prov) == 0
    col.get.assert_not_called()


# ── get_graph_seed_chunks ─────────────────────────────────────────────────────

def test_seed_chunks_for_named_api(small_graph):
    col = _make_collection(("29.503", "4.2.1"))
    seeds = get_graph_seed_chunks("How does Nudm_UECM work?", small_graph, col)
    # Should find clause 4.2.1 via api → endpoint → DESCRIBED_IN
    assert any(c["clause_id"] == "4.2.1" for c in seeds)


def test_seed_chunks_empty_question(small_graph):
    col = MagicMock()
    col.get.return_value = {"ids": [], "documents": [], "metadatas": []}
    seeds = get_graph_seed_chunks("what is the meaning of life", small_graph, col)
    assert isinstance(seeds, list)


def test_seed_chunks_distance_is_zero(small_graph):
    col = _make_collection(("29.503", "4.2.1"))
    seeds = get_graph_seed_chunks("Nudm_UECM registration", small_graph, col)
    for chunk in seeds:
        assert chunk.get("graph_distance", 0) == 0, "Seed chunks must have distance=0"
